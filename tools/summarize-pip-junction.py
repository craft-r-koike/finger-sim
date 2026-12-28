"""切断面の運動と局所の支持を交差させた 2 × 2 試験を整合性検査し、応答を分解する。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import junction, transfer
from fingersim.fem.pip.interphase import Bond
from fingersim.fem.pip.study import plan

QUANTITIES = (
    "rim_min_J",
    "rim_max_shear_MPa",
    "rim_max_axial_MPa",
    "rim_mean_axial_MPa",
    "near_mean_axial_MPa",
    "site_force_x_N",
    "site_force_z_N",
    "site_moment_y_N_mm",
    "site_rim_z_N",
    "site_quarter_z_N",
    "cut_work_N_mm",
)
SUPPORT = (
    "support_min_J",
    "support_max_shear_MPa",
    "support_energy_N_mm",
    "support_first_eighth_W_fraction",
    "support_min_J_s",
    "support_min_J_depth",
    "support_min_J_h_mm",
)


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    if not keys:
        raise ValueError(f"空の集計です {path}")
    with path.open("x", newline="") as fp:
        w = csv.DictWriter(fp, keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def close(a, b, k):
    if np.shape(a) != np.shape(b) or not np.isfinite(a).all() or not np.allclose(a, b, atol=2e-11, rtol=2e-10):
        raise ValueError(f"{k} の照合に失敗しました")


def series(rows, k):
    return np.array([float(r[k]) for r in rows])


def vector(rows, pattern):
    return np.stack([series(rows, pattern.format(k)) for k in "xyz"], axis=1)


def control(case, rows, source, old):
    """同じ切断面、支持、層数で FEBio の別解と比較。標準条件のときだけ照合する。"""
    data = old[source["xplt_sha256"], case.name]
    if not data or any(r["parent_id"] != source["parent"] for r in data):
        raise ValueError("別の親の運動または別の切断境界です")
    close(series(rows, "angle_deg"), series(data, "angle_deg"), "FEBio の姿勢")
    if (
        any(r["phase"] != s["phase"] for r, s in zip(rows, data, strict=True))
        or len({r["xplt_sha256"] for r in data}) != 1
    ):
        raise ValueError("切り出した立体の向きか一次出力が変わっています")
    out = dict(febio_xplt_sha256=data[0]["xplt_sha256"])

    def diff(a, b):
        return float(abs(series(rows, a) - series(data, b)).max())

    for k, unit in [("force", "N"), ("moment", "N_mm")]:
        pattern = "cut_" + k + "_{}_" + unit
        out[k + "_difference_" + unit] = float(
            np.linalg.norm(vector(rows, pattern) - vector(data, pattern), axis=1).max()
        )
    out.update(
        work_difference_N_mm=diff("cut_work_N_mm", "cut_work_N_mm"),
        min_J_difference=diff("rim_min_J", "minimum_J"),
        shear_difference_MPa=diff("rim_max_shear_MPa", "peak_shear_MPa"),
        axial_difference_MPa=diff("rim_mean_axial_MPa", "mean_axial_MPa"),
    )
    if case.support:
        out["support_J_difference"] = diff("support_min_J", "bond_min_J")
        out["support_U_difference_N_mm"] = diff("support_energy_N_mm", "bond_energy_N_mm")
    # 独立実装の照合。P02 の収束検査は別に FEBio の各局所立体に対して行う。
    if (
        out["force_difference_N"] > 0.001
        or out["moment_difference_N_mm"] > 0.01
        or out["work_difference_N_mm"] > 0.001
        or max(out["shear_difference_MPa"], out["axial_difference_MPa"]) > 0.001
        or max(out.get("support_J_difference", 0), out["min_J_difference"]) > 0.0001
        or out.get("support_U_difference_N_mm", 0) > 0.001
    ):
        raise ValueError(f"同一条件での別実装と一致しません {out}")
    return out


def verify(path, old, cases):
    meta = json.loads((path / "source.json").read_text())
    source = meta["parent"]
    case = Bond(**meta["case"])
    parent = cases[source["parent"]]
    label = meta["profile"]
    n = meta.get("support_resolution", 8)
    parent_n = source.get("support_resolution", 8)
    if not (
        type(n) is int
        and n in (8, 128, 2048)
        and (n == 8 or case.support)
        and parent_n == parent.support_resolution
        and source["matched"]
        and source["parent_status"] == "completed"
        and source["contact_load_N"] == 0
        and parent.support_layers == source["parent_support"]
        and case.stride == source["stride"] == 4 >> parent.level
        and case.cells <= source["columns"]
        and parent.section_order == 4
        and parent.layers == 2
        and parent.central_mount == "footprint"
        and parent.support_layers in (0, 2)
        and label in junction.PROFILES
        and (case.support or label == "uniform")
    ):
        raise ValueError("対象外の支持条件または接触する境界です")
    if meta["hashes"] != {n: worker.digest(path / n) for n in ("junction.csv", "fields.npz")}:
        raise ValueError("局所変位または応力の出典が異なります")
    rows = read(path / "junction.csv")
    close(series(rows, "step"), np.arange(len(parent.times)), "順序")
    close(series(rows, "time"), parent.times, "時刻")
    close(series(rows, "angle_deg"), parent.angles, "角度")
    turn = parent.angles.argmax()
    for i, row in enumerate(rows):
        phase = "preload" if i < parent.preload else "flexion" if i <= turn else "extension"
        if row["phase"] != phase:
            raise ValueError("局所試験の屈伸の方向が不一致です")
    matched = case.support == parent.support_layers and label == "uniform" and case.modulus in (0, 6) and n == parent_n
    if meta["matched"] != matched:
        raise ValueError("再現対照の指定が異なります")
    checks = control(case, rows, source, old) if matched else {}
    sam = slice(parent.preload, None)
    k = 4 // case.stride
    with np.load(path / "fields.npz", allow_pickle=False) as d:
        p = d["positions"]
        grid = d["grid"]
        mount = d["mount"]
        if grid.shape != (case.layers + 1, k * 12 + 1, (case.cells // 4 + 8) * k + 1) or mount.shape != (
            case.support + 1,
            k * 12 + 1,
            k * 8 + 1,
        ):
            raise ValueError("局所試験の材料分割が不一致です")
        close(p[0], d["reference"], "基準姿勢")
        close(p[:, mount[0]], np.broadcast_to(p[0, mount[0]], (len(p), *mount.shape[1:], 3)), "支持底面")
        close(mount[-1], grid[0, :, -1 - k * 8 :], "共有面")
        force = d["cut_force"]
        close(force.sum((1, 2)), vector(rows, "cut_force_{}_N"), "切断面の合力")
        work, residual, ratio = transfer.energy_work(force, p[:, grid[:, :, 0]], series(rows, "energy_N_mm"))
        close(work, series(rows, "cut_work_N_mm"), "切断面の仕事")
        close(residual, series(rows, "work_error_N_mm"), "仕事とエネルギーの収支")
        close(ratio, meta["errors"]["peak_work_fraction"], "収支の残差率")
        close(d["site_force"].sum(1), vector(rows, "site_force_{}_N"), "付着部の合力")
        close(d["site_force"][:, 0, 2], series(rows, "site_rim_z_N"), "停止縁の力")
        close(d["central_min_J"].min((1, 2)), series(rows, "tendon_min_J"), "中央索の最小体積比")
        close(
            d["central_min_J"][:, :, -9 * k : -8 * k].min((1, 2)), series(rows, "rim_min_J"), "付着縁近位の最小体積比"
        )
        close(
            d["central_max_shear_MPa"][:, :, -9 * k : -8 * k].max((1, 2)),
            series(rows, "rim_max_shear_MPa"),
            "付着縁近位のせん断応力",
        )
        total = d["central_energy_N_mm"].sum((1, 2))
        if case.support:
            from fingersim.fem.pip.support import support_base

            expected = support_base(p[0, mount[-1]], n)
            if not np.allclose(p[0, mount[0]], expected, rtol=0, atol=1e-10):
                raise ValueError("指定の CT 分割で再構成した支持面に一致しません")
            close(series(rows, "support_mean_E_MPa"), np.full(len(rows), case.modulus), "体積平均弾性率")
            close(d["support_min_J"].min((1, 2)), series(rows, "support_min_J"), "支持層の最小体積比")
            u = d["support_energy_N_mm"]
            close(u.sum((1, 2)), series(rows, "support_energy_N_mm"), "支持層の蓄積エネルギー")
            close(
                u[sam, :, :k].sum((1, 2)) / u[sam].sum((1, 2)),
                series(rows[sam], "support_first_eighth_W_fraction"),
                "近位 1/8 のエネルギー",
            )
            total += u.sum((1, 2))
        close(total, series(rows, "energy_N_mm"), "全体の蓄積エネルギー")
        # 全幅・全厚の極値とエネルギーを長手 1 列ずつ表示する。
        traces = {}
        for key in ("central", "support") if case.support else ("central",):
            for name, op in (("min_J", np.min), ("energy_N_mm", np.sum), ("max_shear_MPa", np.max)):
                field = key + "_" + name
                traces[field] = np.round(op(d[field][sam], axis=1), 9).tolist()
        import hashlib

        def digest(a):
            return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()

        initial = digest(p[0, grid])
        boundary = digest(p[:, grid[:, :, 0]])
    metrics = {name: series(rows[sam], name).tolist() for name in QUANTITIES + (SUPPORT if case.support else ())}
    observations = {n: float(rows[turn][n]) for n in metrics}
    info = dict(
        parent=parent.key,
        parent_xplt=source["xplt_sha256"],
        parent_support=parent.support_layers,
        support_resolution=n,
        parent_resolution=parent_n,
        level=parent.level,
        profile=label,
        **meta["case"],
        matched=matched,
        passed=not meta["violations"],
        violations=" ".join(meta["violations"]),
        initial=initial,
        boundary=boundary,
        csv_sha256=meta["hashes"]["junction.csv"],
        fields_sha256=meta["hashes"]["fields.npz"],
    )
    trial = info | meta["errors"] | checks | observations
    return trial, dict(**info, values=metrics, traces=traces)


def decompose(aa, ab, ba, bb):
    """親の運動が a/b、局所支持が a/b の全四通り。変更の二順序を等重みで集計。"""
    mount = ((ab - aa) + (bb - ba)) / 2
    end = ((ba - aa) + (bb - ab)) / 2
    interaction = bb - ab - ba + aa
    close(mount + end, bb - aa, "支持と端面の分解")
    return mount, end, interaction


def crossed(runs, angles):
    index = defaultdict(dict)
    parents = {}
    for i, q in enumerate(runs):
        ref = q["level"], q["parent_support"]
        if parents.setdefault(ref, (q["parent"], q["parent_xplt"])) != (q["parent"], q["parent_xplt"]):
            raise ValueError("同じ境界条件で異なる親試験が使われています")
        if q.get("support_resolution", 8) != 8 or q.get("parent_resolution", 8) != 8:
            raise ValueError("CT 投影の分割数を変えた試験は別に集計してください")
        if q["profile"] != "uniform" or q["support"] not in (0, 2) or q["modulus"] not in (0, 6):
            continue
        key = q["level"], q["cells"], q["layers"]
        j = q["parent_support"], q["support"]
        if j in index[key]:
            raise ValueError("二重に集計されています")
        index[key][j] = i
    records = []
    groups = []
    for (level, cells, layers), values in sorted(index.items()):
        if len(values) != 4:
            raise ValueError(f"支持と端面の四通りが揃っていません {level} {cells} {layers}")
        ids = [values[p] for p in ((0, 0), (0, 2), (2, 0), (2, 2))]
        aa, ab, ba, bb = seq = [runs[i] for i in ids]
        if (
            len({q["initial"] for q in seq}) != 1
            or aa["boundary"] != ab["boundary"]
            or ba["boundary"] != bb["boundary"]
        ):
            raise ValueError("支持法の交換時に初期形状または変位境界が変わりました")
        group = dict(level=level, cells=cells, layers=layers, passed=all(q["passed"] for q in seq))
        groups.append(group | dict(ids=ids))
        for key in QUANTITIES:
            a, b, c, d = matrix = [np.array(q["values"][key]) for q in seq]
            mount, end, inter = decompose(*matrix)
            for i, angle in enumerate(angles):
                records.append(
                    dict(
                        **group,
                        direct_parent=aa["parent"],
                        elastic_parent=bb["parent"],
                        quantity=key,
                        phase="flexion" if i <= np.argmax(angles) else "extension",
                        angle_deg=angle,
                        direct_direct=a[i],
                        direct_elastic=b[i],
                        elastic_direct=c[i],
                        elastic_elastic=d[i],
                        effect_local_support=mount[i],
                        effect_cut_motion=end[i],
                        total=d[i] - a[i],
                        interaction=inter[i],
                    )
                )
    return records, groups


def add_volumes(entries, path, trial, payload, case):
    root = trial["parent"], path.name
    for name in ("central", "rim", "support"):
        if name == "support" and not trial["support"]:
            continue
        rows = entries.pop((*root, name), [])
        if len(rows) != len(case.times) or any(
            r["fields_sha256"] != trial["fields_sha256"]
            or int(r.get("support_resolution", 8)) != trial.get("support_resolution", 8)
            or int(r["step"]) != i
            or float(r["angle_deg"]) != float(case.angles[i])
            or any(r[k] != str(trial[k]) for k in ("profile", "layers", "support", "stride", "cells"))
            for i, r in enumerate(rows)
        ):
            raise ValueError("体積比と局所試験の組み合わせが不正です")
        lower, upper, g = (series(rows, k) for k in ("lower_J", "upper_J", "gauss_J"))
        if (
            not np.isfinite([lower, upper, g]).all()
            or np.any(lower > upper)
            or np.max(upper - lower) > 1.001e-8
            or np.any(lower > g + 1.0e-10)
        ):
            raise ValueError("体積比の上下界が不整合です")
        values = payload["values"]
        if name != "central":
            close(g[case.preload :], np.array(values[name + "_min_J"]), "積分点での体積比")
        for key, arr in (
            ("full_min_J", upper),
            ("full_depth", series(rows, "depth")),
            ("full_row", series(rows, "row") + series(rows, "v")),
            ("full_column", series(rows, "from_rim")),
        ):
            label = name + "_" + key
            values[label] = arr[case.preload :].tolist()
            trial[label] = float(arr[np.argmax(case.angles)])
        trial[name + "_all_positive"] = bool(lower.min() > 0)
        trial[name + "_full_lower_J"] = float(lower.min())
        trial[name + "_max_bound_width"] = float(np.max(upper - lower))


def fit_crossed(runs, angles):
    """同一支持層の CT 適合格子だけを変えた 3×3。非一様材は標準の端面運動で比較する。"""
    levels = (8, 128, 2048)
    by_law = defaultdict(dict)
    controls = defaultdict(dict)
    sources = {}
    for i, q in enumerate(runs):
        u, v = q["parent_resolution"], q["support_resolution"]
        identity = q["parent"], q["parent_xplt"]
        if (
            q["level"] != 0
            or q["cells"] != 96
            or q["modulus"] != 6
            or not q["support"]
            or q["parent_support"] != 2
            or u not in levels
            or v not in levels
            or sources.setdefault(u, identity) != identity
        ):
            raise ValueError("CT 適合格子の対照と親の条件が一致しません")
        if u == 8:
            key = q["layers"], q["support"], q["profile"]
            by_law[key][v] = i
        if q["support"] == 2 and q["profile"] == "uniform":
            controls[q["layers"]][u, v] = i
        elif u != 8:
            raise ValueError("材料分布や層数を変えた条件では標準の端面運動を使ってください")
    for ids in by_law.values():
        if set(ids) != set(levels) or len({(runs[i]["initial"], runs[i]["boundary"]) for i in ids.values()}) != 1:
            raise ValueError("端面運動を固定した 3 水準の CT 適合格子が揃っていません")
    if not controls:
        raise ValueError("一様材の対照がありません")
    records = []
    groups = []
    for layers, grid in sorted(controls.items()):
        if len(grid) != 9 or len({runs[i]["initial"] for i in grid.values()}) != 1:
            raise ValueError("親と局所の適合格子 9 通りで同じ中央索の形状が必要です")
        for u in levels:
            if len({runs[grid[u, v]]["boundary"] for v in levels}) != 1:
                raise ValueError("局所の適合格子を変えたときに切断面の運動も変わっています")
        for f, t in ((8, 128), (128, 2048), (8, 2048)):
            ids = [grid[p] for p in ((f, f), (f, t), (t, f), (t, t))]
            seq = [runs[i] for i in ids]
            info = dict(layers=layers, first=f, second=t, passed=all(q["passed"] for q in seq))
            groups.append(info | dict(ids=ids))
            for name in QUANTITIES + SUPPORT + ("central_full_min_J", "support_full_min_J", "rim_full_min_J"):
                values = [np.array(q["values"][name]) for q in seq]
                if any(d.shape != np.shape(angles) or not np.isfinite(d).all() for d in values):
                    raise ValueError("適合格子の局所応答が未定義です")
                local, remote, interaction = decompose(*values)
                for i, angle in enumerate(angles):
                    records.append(
                        dict(
                            **info,
                            phase="flexion" if i <= np.argmax(angles) else "extension",
                            angle_deg=angle,
                            quantity=name,
                            aa=values[0][i],
                            ab=values[1][i],
                            ba=values[2][i],
                            bb=values[3][i],
                            local=local[i],
                            cut_motion=remote[i],
                            interaction=interaction[i],
                            total=values[3][i] - values[0][i],
                        )
                    )
    return records, groups


def run(a):
    cases = {c.key: c for c in plan("fitting" if a.fitting else "support").values()}
    if a.fitting and not a.volume:
        raise ValueError("支持面適合の比較では全要素の体積比の検査が必要です")
    old = defaultdict(list)
    for file in a.matched:
        for r in read(file):
            if r["region"] == "rim" and r["mandatory"] == "1":
                old[r["parent_xplt_sha256"], r["name"]].append(r)
    rows = []
    runs = []
    seen = set()
    volume = defaultdict(lambda: defaultdict(list))
    if a.volume:
        for row in read(a.volume):
            key = row["parent"], row["trial"], int(row.get("support_resolution", 8))
            volume[key][row["part"]].append(row)
    for path in a.inputs:
        trial, payload = verify(path, old, cases)
        if a.volume:
            root = trial["parent"], path.name
            parts = volume.pop((*root, trial["support_resolution"]), {})
            local = {(*root, part): data for part, data in parts.items()}
            add_volumes(local, path, trial, payload, cases[trial["parent"]])
            if local:
                raise ValueError("未使用の体積比があります")
        key = tuple(
            trial[k] for k in ("parent", "layers", "support", "modulus", "cells", "profile", "support_resolution")
        )
        if key in seen:
            raise ValueError(f"重複した試行 {path}")
        seen.add(key)
        rows.append(trial)
        runs.append(payload)
    if volume:
        raise ValueError("局所試験に対応しない体積比があります")
    c = cases[rows[0]["parent"]]
    angles = c.angles[c.preload :]
    records, groups = (fit_crossed if a.fitting else crossed)(runs, angles)
    a.out.mkdir(exist_ok=False, parents=True)
    write(a.out / "junction-trials.csv", rows)
    write(a.out / "junction-effects.csv", records)
    (a.out / "junction.json").write_text(
        json.dumps(dict(samples=runs, groups=groups, angles=angles.tolist()), allow_nan=False, separators=(",", ":"))
    )
    print(
        len(rows), "trials", sum(r["matched"] for r in rows), "controls", sum(not r["passed"] for r in rows), "rejected"
    )
    print(len(groups), "groups", len(records), "measurements")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--matched", type=Path, nargs="+", required=True)
    p.add_argument("--fitting", action="store_true", help="支持面の CT 適合格子を親と局所で独立に変えた 3 × 3")
    p.add_argument("--volume", type=Path, help="check-pip-volume.py による全要素内の体積比")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
