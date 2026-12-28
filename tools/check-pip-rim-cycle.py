"""両側を探索した往復の全保存点・全増分と、再平衡した追加姿勢を通して仕事を検算する。"""

from __future__ import annotations

import argparse
import json
import runpy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_field, rim_subcells

seg = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-interval.py")))
history, io, path = seg["history"], seg["io"], seg["path"]
TESTS = tuple(f"{a}_{b}" for a in ("free", "attached") for b in ("hex", "mixed", "display"))


def bundle(root, source):
    head = json.loads((root / "diagnostic.json").read_text())
    if (
        head.get("diagnostic_only") is not True
        or head["source"] != source
        or head["projected"] is not True
        or type(head.get("implicit", False)) is not bool
        or any(worker.digest(root / k) != v for k, v in head["files"].items())
    ):
        raise ValueError("履歴、保存表または区間の上界の検査方法が不一致です")
    return head


def interval_record(r):
    """下限の超過と上限未確定を区別し、各判定と表の採否を照合。"""
    flags = []
    for key in ("tendon", "support"):
        j = float(r[key + "_lower_J"])
        if not np.isfinite(j) or j <= 0:
            flags.append(key + "_J")
    worst = 0.0
    for k in TESTS:
        tag = r[k + "_status"]
        lo, hi = (float(r[k + "_" + s + "_mm"]) for s in ("lower", "upper"))
        if not np.isfinite(hi) or not 0 <= lo <= hi or tag not in ("within", "exceeded", "unresolved"):
            raise ValueError("区間での重なりの上下界が不正です")
        if tag == "within" and hi > 1.0e-6 or tag == "exceeded" and lo <= 1.0e-6:
            raise ValueError("区間の上下界と判定が不一致です")
        if tag != "within":
            flags.append(k + "_" + tag)
        worst = max(worst, hi)
    if " ".join(flags) != r["violations"] or r["covered"] != str(not flags):
        raise ValueError("接触の区間判定が不一致です")
    return not flags, worst


def coverage(folder, source, order, configuration):
    d = bundle(folder, source)
    rows = io["read"](folder / "poses.csv")
    gaps = io["read"](folder / "intervals.csv")
    if (
        d["cycle"] is not True
        or d["swept"] is not True
        or d["configuration"] != configuration
        or d["indices"] != order
        or d["tested_columns"] != configuration["bonded_columns"]
        or set(d["files"]) != {"poses.csv", "intervals.csv"}
        or d["failed_states"]
        or [int(r["step"]) for r in rows] != order
        or any(r["covered"] != "True" or r["violations"] for r in rows)
        or [(int(r["first"]), int(r["second"])) for r in gaps] != list(zip(order[:-1], order[1:], strict=True))
    ):
        raise ValueError("元の往復に未検査または不合格の姿勢があります")
    failed = [int(r["second"]) for r in gaps if not interval_record(r)[0]]
    if failed != d["failed_intervals"]:
        raise ValueError("不合格区間の一覧と元の判定が不一致です")
    return [dict(r, implicit=d.get("implicit", False)) for r in gaps], failed


def check_tree(grid, n, records):
    """分割木の欠落・重複・不合格の末端や、移動した両端を許さない。"""
    if type(n) is not int or n < 2 or n > 128 or n & (n - 1) or grid[0] != 0 or grid[-1] != n:
        raise ValueError("区間の両端または二分割の上限が不正です")
    stack = [(0, n, 0)]
    leaves = []
    for r in records:
        key = (int(r["first"]), int(r["second"]), int(r["depth"]))
        if not stack or stack.pop() != key or r["leaf"] not in ("True", "False"):
            raise ValueError("二分割の順序か区画の深さが不一致です")
        i, j, d = key
        if r["leaf"] == "True":
            if (
                not interval_record(r)[0]
                or not float(r["p1_clearance_mm"]) > 0
                or not float(r["p2_clearance_mm"]) >= -0.031
            ):
                raise ValueError("分割しても不合格の区間があります")
            leaves.append(r)
        else:
            if j - i <= 1:
                raise ValueError("分割幅が小さすぎます")
            mid = (i + j) // 2
            stack.extend(((mid, j, d + 1), (i, mid, d + 1)))
    if stack or [int(r["second"]) for r in leaves] != grid[1:]:
        raise ValueError("区間の追加姿勢と二分割の末端が一致しません")
    return leaves


def close(a, b, label):
    if not np.isfinite(float(a)) or not np.isclose(float(a), float(b), atol=2e-11, rtol=2e-10):
        raise ValueError(f"再計算と異なります {label} {a} {b}")


@dataclass
class Point:
    i: int
    x: np.ndarray
    cut: np.ndarray
    p2: np.ndarray
    wall: np.ndarray
    row: dict
    maximum: dict


class CommonWall:
    """両側の稜を追加し、接着側の投影による候補削減を解除して同じ条件で再検査する。"""

    def __init__(self, m, h, opts):
        opt = dict(opts)
        opt.pop("audit")
        opt.update(ridge_wall=True, tangent_screen=False, finite_ridges=True, transverse_support=True, bonded_fan=True)
        self.h = fold.wall_contacts(m.X, m.grid, m.mount, **opt)
        self.orig = fold.wall_indices(h, self.h)
        self.rows = {}

    def audit(self, step, state, mu, eq):
        # 追加候補の反力はゼロ。補助的な除外条件に該当する場合も、全頂点で正の離隔を要求。
        h = self.h
        force = np.zeros(len(h.ids))
        force[self.orig] = mu
        check = fold.audit_ridges(h, state.x, force)
        result = fold.check_prediction(h, state, force)
        close(result["force_N"], eq["force_N"], "稜を含む不釣合い")
        if step in self.rows:
            if self.rows[step] != (check | result):
                raise ValueError("区間端で接触の再検算が一致しません")
        else:
            self.rows[step] = check | result

    def report(self, chain):
        ids = [pt.row["step"] for pt in chain]
        if len(self.rows) != len(chain) or set(ids) != set(self.rows):
            raise ValueError("全姿勢の接触照合が必要です")
        return dict(
            previous=len(self.orig),
            total=len(self.h.ids),
            ridge_wall=True,
            tangent_screen=False,
            finite_ridges=True,
            transverse_support=True,
            bonded_fan=True,
            poses=[dict(step=i, **self.rows[i]) for i in ids],
        )


def restored(active, h, m, source, i, stamp, r, x, mu, it, step, common=None, *, verify_load=False):
    """釣り合った分割積分の自由エネルギーと反力を保存座標から再計算。"""
    p = stamp["maximum"]
    lower, upper = map(float, (r["envelope_lower_MPa"], r["envelope_upper_MPa"]))
    if (
        stamp["step"] != i
        or int(r["step"]) != i
        or it != int(r["iterations"])
        or not 0 <= it <= 32
        or not 0 <= upper - lower <= 1e-4
        or not lower >= 0
        or int(r["envelope_element"]) != p["element"]
        or not 0 < float(r["bond_min_lower_J"]) <= float(p["J"]) + 1e-10
        or not float(r["central_min_lower_J"]) > 0
        or not 0 <= float(r["envelope_force_residual_N"]) < 1.0e-9
        or not np.array_equal(x[m.bottom], m.X[m.bottom])
        or not np.array_equal(x[m.cut], m.interpolate(source[5][i])[m.cut])
    ):
        raise ValueError("分割後の姿勢、拘束、反復数または要素全域の上下界が不正です")
    close(r["angle_deg"], source[0].angles[i], "角度")
    close(r["time"], source[0].times[i], "時刻")
    close(p["shear_MPa"], lower, "応力")
    state = active.evaluate(x, tangent=False)
    eq = fold.check_prediction(h, state, mu)
    if common is not None:
        common.audit(step, state, mu, eq)
    energy = float(state.volume[:, 1].sum())
    close(energy, r["integrated_energy_N_mm"], "ひずみエネルギー")
    close(eq["force_N"], r["envelope_force_residual_N"], "自由節点の不釣合い")
    tendon, side = h.resultants(x, mu)
    wall = tendon + side
    cut = (state.internal + wall)[m.cut]
    if verify_load:
        p2 = m.check_contact(state)
        for key in ("p2_load_N", "p2_area_mm2", "p2_p95_MPa", "p2_face"):
            if p2[key] is None:
                if r[key]:
                    raise ValueError("接触なしの姿勢に面圧または順位面の記録があります")
            else:
                close(p2[key], r[key], key)
        close(cut[..., 0].sum(), r["cut_force_x_N"], "切断面の力")
        close(-side[:, 0].sum(), r["wall_force_x_N"], "壁面の力")
    summary = dict(
        step=step,
        time=float(r["time"]),
        angle_deg=float(r["angle_deg"]),
        iterations=int(it),
        force_N=eq["force_N"],
        central_min_lower_J=float(r["central_min_lower_J"]),
        bond_min_lower_J=float(r["bond_min_lower_J"]),
        lower_MPa=lower,
        upper_MPa=upper,
        element=p["element"],
        p2_p95_MPa=float(r["p2_p95_MPa"]) if r["p2_p95_MPa"] else None,
        average_MPa=float(r["integrated_support_mean_shear_MPa"]),
        integrated_energy_N_mm=energy,
        p1_clearance_mm=float(r["p1_clearance_mm"]),
        p2_clearance_mm=float(r["p2_clearance_mm"]),
    )
    # 反力のうちゼロの候補を全姿勢で保持しない。
    return Point(i, x, cut, state.contact[m.grid[0]], wall, summary, p)


def work_check(points, m, rows, d=None):
    ratios = seg["work"](points, m)
    legacy = {"cut": "work_error_N_mm", "p2": "net_work_error_N_mm", "wall": "including_wall_work_error_N_mm"}
    names = {"cut": "peak_work_fraction", "p2": "net_work_fraction", "wall": "including_wall_work_fraction"}
    for pt, r in zip(points, rows, strict=True):
        for key, value in ratios.items():
            field = key + "_work_N_mm"
            close(pt.row[field], r[field], field)
            defect = key + "_error_N_mm"
            close(pt.row[defect], r[defect if d else legacy[key]], defect)
            close(value, d["work_ratios"][key] if d else r[names[key]], key)
    if d is None:
        if not max(ratios.values()) <= 0.02:
            raise ValueError("元履歴の仕事誤差が上限を超えています")
    elif d["work_passed"] != (max(ratios.values()) <= 0.02):
        raise ValueError("分割区間の仕事の判定が一致しません")
    return ratios


def supplements(roots, source, cfg, failed):
    additions = {}
    for root in roots:
        d = bundle(root, source)
        j = d["second"]
        n = d["n"]
        keys = ("source", "first", "second", "configuration", "n")
        origin = json.loads((root / "input.json").read_text())
        expected = {"input.json", "contacts.csv", "responses.csv", "points.json", "intervals.csv"}
        expected.update(f"stamp-{i:03}.json" for i in d["indices"])
        if (
            d["configuration"] != cfg
            or d["covered"] is not True
            or j in additions
            or j - 1 != d["first"]
            or origin != {k: d[k] for k in keys}
            or set(d["files"]) != expected
            or set(d["states"]) != {str(i) for i in d["indices"]}
        ):
            raise ValueError("追加した姿勢の区間、親試行、保存一覧または判定が不正です")
        leaves = check_tree(d["indices"], n, io["read"](root / "intervals.csv"))
        additions[j] = (root, d, [dict(r, implicit=d.get("implicit", False)) for r in leaves])
    if sorted(additions) != failed:
        raise ValueError("未解決の区間か、不要な置き換えがあります")
    return additions


def segment_states(root, d, parent, m, h, active, previous, current, common=None):
    j, n = d["second"], d["n"]
    source = seg["segment"](parent, j - 1, j, n)
    rows = io["read"](root / "responses.csv")
    # 極値の記録は二分木の探索順。CSV は時刻順なので位置番号で並べてから照合する。
    stamps = sorted(json.loads((root / "points.json").read_text()), key=lambda t: t["step"])
    points = []
    for i, r, t in zip(d["indices"], rows, stamps, strict=True):
        marker = json.loads((root / f"stamp-{i:03}.json").read_text())
        signature = d["states"][str(i)]
        if (
            marker != dict(step=i, sha256=signature, method=r["method"], input=d["files"]["input.json"])
            or (r["method"] == "endpoint") != (i in (0, n))
            or r["method"] not in ("endpoint", *seg["SEEDS"])
        ):
            raise ValueError("追加した姿勢の署名が違います")
        close(r["fraction"], i / n, "位置")
        x, mu, it = path["saved"](root / f"state-{i:03}.npz", signature, m.X, len(h.ids))
        if i in (0, n):
            ref = previous if i == 0 else current
            if not np.array_equal(x, ref[0]) or not np.array_equal(mu, ref[1]) or it != ref[2]:
                raise ValueError("区間の両端の姿勢、反力または反復数が変わりました")
        points.append(restored(active, h, m, source, i, t, r, x, mu, it, j - 1 + i / n, common))
    ratios = work_check(points, m, rows, d)
    return points, ratios


def sites(m, pt, site):
    r = pt.row
    p, w = path["common"]["evaluate"](m, [pt.x], [pt.maximum, site])[0]
    for k in ("shear_MPa", "J", "axial_MPa"):
        close(p[k], pt.maximum[k], k)
    g = m.blocks[1]
    e = w["element"] - 1
    F = rim_field.evaluate_cells(g.reference[e : e + 1], pt.x[g.cells[e : e + 1]], np.asarray([w["local"]]))[2][0]
    shape = path["fibers"]["local_shape"](F, g.axis[e])
    close(shape["J"], w["J"], "固定点での体積比")
    r.update(
        fixed_MPa=w["shear_MPa"],
        fixed_element=w["element"],
        fixed_min_stretch=shape["stretches"][-1],
        **history["compare_sites"](p, w),
    )
    fields = dict(angle=r["angle_deg"], minimum_J=r["bond_min_lower_J"], maximum_element=r["element"])
    for k in (
        "step",
        "iterations",
        "force_N",
        "lower_MPa",
        "upper_MPa",
        "average_MPa",
        "fixed_MPa",
        "fixed_min_stretch",
        "fixed_element",
        "kind",
        "reference_distance_mm",
        "current_distance_mm",
    ):
        fields[k] = r[k]
    record, _, _ = history["record"](m, pt.x, dict(maximum=p, fixed=w), [4, 8], fields)
    return record


def concatenate(m, points, gaps, addons, opts, h):
    """置換しなかった区間も含め、変位の線形補間を同じ基準で再検査する。"""
    if len(points) != len(gaps) + 1 or [pt.row["step"] for pt in points] != list(range(len(points))):
        raise ValueError("元の区間が連続していません")
    chain = [points[0]]
    saved = []
    for j, (pt, row) in enumerate(zip(points[1:], gaps, strict=True), 1):
        if j in addons:
            extra, leaves = addons[j]
            chain.extend(extra[1:-1])
            saved.extend(leaves)
        else:
            saved.append(row)
        chain.append(pt)
    if not np.all(np.diff([p.row["time"] for p in chain]) > 0):
        raise ValueError("刻みが時間順に並んでいません")
    case = SimpleNamespace(angles=np.array([p.row["angle_deg"] for p in chain]))
    candidates = seg["check"]["candidates"](m, h, opts, opts["bonded_columns"])
    report = []
    for i, pt in enumerate(chain):
        pt.i = i
        if i == 0:
            continue
        prev = chain[i - 1]
        old = saved[i - 1]
        fresh = seg["interval"](m, opts, candidates, (case,), prev, pt, implicit=old["implicit"])
        if not fresh["covered"] or fresh["violations"]:
            raise ValueError("連結した区間の再検査に失敗しました")
        for key in ["tendon_lower_J", "support_lower_J"] + [
            k + "_" + b + "_mm" for k in TESTS for b in ("lower", "upper")
        ]:
            close(fresh[key], old[key], key)
        report.append(dict(first=prev.row["step"], second=pt.row["step"], implicit=old["implicit"], **fresh))
    return chain, report


def response_effects(lower, upper):
    """4 試行の再平衡後の応答差。最大値の検査幅も同じ一次式で伝播する。"""
    a, b = (np.asarray(y, float) for y in (lower, upper))
    if (
        a.shape != (4,)
        or b.shape != a.shape
        or not np.all(np.isfinite([a, b]))
        or not np.all((a >= 0) & (a <= b) & (b - a <= 1e-4))
    ):
        raise ValueError("移行なし、基質、線維、両方の応力の上下界が必要です")
    out = {}
    for field, weights in {
        "matrix_alone": (-1, 1, 0, 0),
        "fiber_alone": (-1, 0, 1, 0),
        "joint": (-1, 0, 0, 1),
        "interaction": (1, -1, -1, 1),
        "matrix_mean": (-0.5, 0.5, -0.5, 0.5),
        "fiber_mean": (-0.5, -0.5, 0.5, 0.5),
    }.items():
        w = np.array(weights)
        out[field + "_MPa"] = float(w @ a)
        out[field + "_lower_MPa"] = float(w @ np.where(w >= 0, a, b))
        out[field + "_upper_MPa"] = float(w @ np.where(w >= 0, b, a))
    close(out["matrix_mean_MPa"] + out["fiber_mean_MPa"], out["joint_MPa"], "材料変更の総和")
    return out


def original_cycle(a):
    m, h, opts, head, order, peak, cfg, frames, study = history["history"](a, with_study=True)
    if (
        not head["cycle"]
        or head["violations"]
        or not a.bonded_columns
        or set(head["files"]) != {"responses.csv", "contacts.csv", "points.json"}
        or any(worker.digest(a.history / k) != v for k, v in head["files"].items())
    ):
        raise ValueError("両側を探索した往復の検査済み履歴が必要です")
    return m, h, opts, order, peak, cfg, frames, study


def measure_extent(m, plan, x, name, peak, record, measure):
    """同じ格子・状態の応力最大点を照合し、極端に圧縮した領域の体積を挟む。"""
    prefix = dict(
        trial=f"{name}-{record['step']:03}",
        material=name,
        step=record["step"],
        time=record["time"],
        angle_deg=record["angle_deg"],
    )
    metrics = dict(peak_MPa=record["lower_MPa"], min_lower_J=record["bond_min_lower_J"])
    limits = np.array([0.05, 0.1, 0.2])
    rows, fields = measure(m, x, plan, peak, metrics, prefix, limits, 0.01)
    for i, r in enumerate(rows):
        # 最大せん断を持つ要素・位置と、体積比最小の要素は区別する。
        if r["peak_element"] != record["element"] or not np.isclose(r["peak_J"], peak["J"], rtol=2e-8, atol=2e-10):
            raise ValueError("片側の応力最大点と圧縮域の照合が不一致です")
        r["peak_s"], r["peak_width"] = fields["peak"][:2]
        for config in ("initial", "deformed"):
            lo, hi = fields[f"{config}_{i}"][record["element"] - 1]
            if not 0 <= lo <= hi <= r[config + "_upper_mm3"] + 1.0e-14:
                raise ValueError("最大位置を含む要素の圧縮域が全体を超えています")
            r[config + "_peak_lower_mm3"] = lo
            r[config + "_peak_upper_mm3"] = hi
    return rows


def material_states(a, name):
    """全姿勢で元の座標、力、共通の接触条件、仕事を再検算。途中の反力を保持しない。"""
    m, h, opts, order, peak, cfg, frames, study = original_cycle(a)
    if a.material != name or a.begin != "zero" or a.bonded_columns != 2:
        raise ValueError("ゼロから開始して接着側2列を含む材料ごとの往復が必要です")
    active = rim_subcells.expanded(m, study.plan)
    common = CommonWall(m, h, opts)
    measure = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-extent.py")))["measure"] if a.extent else None
    extents = []
    states = []
    rows = []
    for i, stamp, r, d, x, mu in frames:
        pt = restored(active, h, m, study.parent, i, stamp, r, x, mu, d["iterations"], i, common, verify_load=True)
        pt.row.update(
            p2_load_N=float(r["p2_load_N"]),
            wall_force_x_N=float(r["wall_force_x_N"]),
            cut_force_x_N=float(r["cut_force_x_N"]),
        )
        if measure:
            extents.extend(measure_extent(m, study.plan, x, name, pt.maximum, pt.row, measure))
        rows.append(r)
        states.append(pt)
        if i % 10 == 0:
            print("restore", name, i, flush=True)
    ratios = work_check(states, m, rows)
    proof = common.report(states)
    meta = dict(
        source=worker.digest(a.history / "diagnostic.json"), configuration=cfg, work_ratios=ratios, common_wall=proof
    )
    # 比較には元の時刻の変形と要素の片側の最大点だけが必要。
    data = [(pt.x, pt.row, pt.maximum) for pt in states]
    return SimpleNamespace(m=m, meta=meta, data=data, order=order, peak=peak, extents=extents)


def exchange_profile(first, s):
    """材料を替える試験では元の分布を照合し、混合後の分布は各自の材料から再計算する。"""
    solver = path["solver"]
    solver["same_mesh"](first, s)
    reference = None
    for m in (first, s):
        # 積分を替えるだけの検査と同じ許容値で、各試行の全積分点を自分の材料に照合。
        solver["same_grid"](m, m)
        g = m.blocks[1]
        initial = g.profile_at(m.profile, g.s, g.h, depth=g.depth, unblended=True)
        if reference is None:
            reference = initial
        elif initial.shape != reference.shape or not np.allclose(initial, reference, atol=1e-10, rtol=1e-10):
            raise ValueError("移行前の支持層の局所的な弾性率が異なります")


def exchange_design(cases):
    """共通の初期条件で基質と線維の移行範囲だけを切り替えた4条件を検査する。"""
    common = path["common"]
    members = []
    for s, name in zip(cases, common["names"], strict=True):
        cfg = s.meta["configuration"]
        raw = cfg["configuration"]
        settings = dict(raw["settings"], contact=raw["parameters"])
        depths = tuple(settings[k] for k in ("matrix_depth", "fiber_depth"))
        t = s.m.blocks[1].transition
        if cfg["material"] != name or depths != ((0.0, 0.0) if t is None else (t.matrix_depth, t.fiber_depth)):
            raise ValueError("履歴の材料と支持層の移行範囲が一致しません")
        members.append(((s.m, s.data[0][0], None), settings, name, None))
    inputs, _ = common["transition"]["organize"](members)
    if tuple(a[3] for a in inputs) != common["names"]:
        raise ValueError("基質と線維の移行条件が正しい順に対応していません")


def compatible(first, s):
    a, b = (t.meta["configuration"] for t in (first, s))
    if (
        first.order != s.order
        or first.peak != s.peak
        or any(a[k] != b[k] for k in ("source", "rules", "partition", "bonded_columns", "begin"))
        or first.meta["common_wall"]["total"] != s.meta["common_wall"]["total"]
    ):
        raise ValueError("履歴の時刻、共通の積分区画または接触候補が異なります")
    exchange_profile(first.m, s.m)
    for (x, u, _), (y, v, _) in zip(first.data, s.data, strict=True):
        if (
            any(u[k] != v[k] for k in ("step", "angle_deg", "time"))
            or not np.array_equal(x[first.m.cut], y[s.m.cut])
            or not np.array_equal(x[first.m.bottom], y[s.m.bottom])
        ):
            raise ValueError("切断面の境界運動、骨面または時刻が不一致です")


def exchange(a):
    """全平衡点で、材料の変更、変形場、片側の最大位置の交代を分けて再評価する。"""
    common = path["common"]
    names = common["names"]
    cases = []
    for root, name in zip(a.exchange, names, strict=True):
        cohort = material_states(SimpleNamespace(**(vars(a) | dict(history=root))), name)
        if cases:
            compatible(cases[0], cohort)
        cases.append(cohort)
    exchange_design(cases)
    tables = {k: [] for k in ("bounds", "witnesses", "effects", "fiber", "response")}
    if a.extent:
        tables["extent"] = [row for s in cases for row in s.extents]
    for step, frames in enumerate(zip(*(s.data for s in cases), strict=True)):
        motions, states, points = zip(*frames, strict=True)
        info = dict(step=step, time=states[0]["time"], angle_deg=states[0]["angle_deg"])
        if any(r["step"] != step for r in states):
            raise ValueError("先頭から連続した全時刻が必要です")
        data = [common["evaluate"](s.m, motions, points) for s in cases]
        rows, effects = common["contrasts"](data, points)
        for j, (r, q, name) in enumerate(zip(states, points, names, strict=True)):
            if any(v["shear_MPa"] > r["upper_MPa"] + 1e-8 for v in data[j][j]):
                raise ValueError("他の試行で選んだ位置で自分の応力上界を超えました")
            tables["bounds"].append(
                dict(
                    material=name,
                    **r,
                    local_u=q["local"][0],
                    local_v=q["local"][1],
                    local_w=q["local"][2],
                    stretch=q["stretch"],
                    J=q["J"],
                )
            )
        tables["witnesses"].extend(info | r for r in rows)
        tables["effects"].extend(info | r for r in effects)
        lookup = {(r["motion"], r["material"], r["station"]): r for r in rows}
        for j in (2, 3):
            _, terms = path["fibers"]["split"](cases[j].m, motions, points, j - 2, j, lookup)
            tables["fiber"].append(info | terms)
        numbers = response_effects([r["lower_MPa"] for r in states], [r["upper_MPa"] for r in states])
        tables["response"].append(info | numbers)
    a.out.mkdir(parents=True)
    files = {}
    for key, rows in tables.items():
        loc = a.out / (key + ".csv")
        io["write"](loc, rows)
        files[loc.name] = worker.digest(loc)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            common_steps=cases[0].order,
            histories={k: s.meta for k, s in zip(names, cases, strict=True)},
            files=files,
        ),
    )
    print("compared", len(cases), len(tables["response"]), len(tables["witnesses"]), flush=True)


def run(a):
    m, h, opts, order, peak, cfg, frames, study = original_cycle(a)
    src = worker.digest(a.history / "diagnostic.json")
    gaps, failed = coverage(a.coverage, src, order, cfg)
    extra = supplements(a.segments, src, cfg, failed)
    active = rim_subcells.expanded(m, study.plan)
    common = CommonWall(m, h, opts) if a.common_wall else None
    site = study.points[path["common"]["names"].index(a.material)]
    rows = []
    points = []
    add = {}
    provenance = {}
    last = None
    for i, stamp, r, d, x, mu in frames:
        current = (x, mu, d["iterations"])
        pt = restored(active, h, m, study.parent, i, stamp, r, *current, i, common)
        rows.append(r)
        points.append(pt)
        print("restored", i, pt.row["force_N"], flush=True)
        if i in extra:
            root, meta, leaves = extra[i]
            local, ratios = segment_states(root, meta, study.parent, m, h, active, last, current, common)
            add[i] = local, leaves
            provenance[str(i)] = dict(
                digest=worker.digest(root / "diagnostic.json"),
                parts=len(leaves),
                work_ratios=ratios,
                work_passed=max(ratios.values()) <= 0.02,
            )
        last = current
    original = work_check(points, m, rows)
    chain, report = concatenate(m, points, gaps, add, opts, h)
    updated = seg["work"](chain, m)
    field = [sites(m, pt, site) for pt in chain]
    for pt, r in zip(points, rows, strict=True):
        close(pt.row["fixed_MPa"], r["fixed_shear_MPa"], "元の姿勢での固定点")
        close(pt.row["fixed_min_stretch"], r["fixed_min_stretch"], "元の姿勢での主伸長比")
    extra_checks = dict(common_wall=common.report(chain)) if common is not None else {}
    a.out.mkdir(parents=True)
    io["write"](a.out / "cycle.csv", [p.row for p in chain])
    io["write"](a.out / "intervals.csv", report)
    jobs.save(a.out / "field.json", dict(reference=history["surface"](m, m.X), frames=field))
    files = {p.name: worker.digest(p) for p in a.out.iterdir()}
    passed = max(updated.values()) <= 0.02
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            source=src,
            configuration=cfg,
            coverage=worker.digest(a.coverage / "diagnostic.json"),
            segments=provenance,
            indices=[p.row["step"] for p in chain],
            peak=peak,
            cycle=True,
            original_work_ratios=original,
            work_ratios=updated,
            work_passed=passed,
            swept=True,
            projected=True,
            orders=[4, 8],
            **extra_checks,
            files=files,
        ),
    )
    print("checked", len(chain), len(report), original, updated, passed)
    if not passed:
        raise ValueError("追加した姿勢を含む全往復の仕事誤差が上限を超えています")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path)
    p.add_argument("--coverage", type=Path)
    p.add_argument(
        "--exchange",
        nargs=4,
        type=Path,
        metavar=("PLAIN", "MATRIX", "FIBER", "BOTH"),
        help="無負荷からの4履歴で材料と最大点を入替えて比較",
    )
    p.add_argument("--extent", action="store_true", help="--exchange の保存姿勢で支持層の圧縮域を測る")
    p.add_argument("--segments", nargs="*", type=Path, default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--common-wall", action="store_true", help="両側で同じ稜・面の候補にそろえ、投影による候補除外を取り消して検算"
    )
    a = p.parse_args()
    if len(a.case) != 4 or a.out.exists():
        p.error("4組の材料と未使用の出力先を指定してください")
    if a.extent and not a.exchange:
        p.error("--extent には --exchange が必要です")
    if a.exchange:
        if a.history or a.coverage or a.segments or a.common_wall:
            p.error("材料変更の比較と姿勢間の接触の照合は別々に実行してください")
        exchange(a)
    elif not a.history or not a.coverage:
        p.error("元の履歴と姿勢間の検査結果を指定してください")
    else:
        run(a)


if __name__ == "__main__":
    main()
