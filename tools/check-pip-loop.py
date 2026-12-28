"""掌側 4 組織を同時に解いた往復。全 4 接触と P02 の立体の全観測量を再構成する。"""

from __future__ import annotations

import argparse
import itertools
import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np

from fingersim.fem import jobs
from fingersim.fem.pip import comparison as grading
from fingersim.fem.pip import constitutive, mechanics
from fingersim.fem.pip.metrics import weighted_slip
from fingersim.fem.pip.pressure import localized_pressure, pressure_interval
from fingersim.fem.pip.pressure_split import dimensions, joint_effects
from fingersim.fem.solid import Solid

audit = runpy.run_path(str(Path(__file__).with_name("summarize-pip-coupled.py")))
tendons = ("fdp", "fds_radial", "fds_ulnar")
norm = np.linalg.norm


def lengths(p, transverse):
    """各 HEX8 の相対する辺の中点を結ぶ材料線。厚さ、幅、長手の順。"""
    mid = 0.5 * (p[:-1] + p[1:])
    if transverse:
        diff = np.diff(mid, axis=1)
        return (diff[:, :, :-1] + diff[:, :, 1:]) * 0.5
    diff = np.diff(mid, axis=2)
    return (diff[:, :-1] + diff[:, 1:]) * 0.5


def measure_material(z, name, state):
    ids = z.grid[name]
    y = state.x[ids]
    X = z.X[ids]
    transverse = name == "a3"
    mat = constitutive.domain_material(z.d, name)[-1]
    cells, grad, dv, axis, *_ = z.bodies[name]
    sigma, w = constitutive.element_values(grad, dv, (state.x - z.X)[cells], axis, *mat)
    if not np.allclose(w, state.volume[z.domains[name], 1], atol=1e-10, rtol=1e-10):
        raise ValueError(f"{name} の要素ごとのひずみエネルギーが一致しません")
    mid = X[len(X) // 2, :, :, 0]
    center = (mid[1:, 1:] + mid[:-1, 1:] + mid[1:, :-1] + mid[:-1, :-1]) / 4
    weights = dv.sum(1)
    if not transverse:
        weights *= np.broadcast_to(abs(center) <= 3, np.subtract(ids.shape, 1)).ravel()
    if not weights.sum() > 0:
        raise ValueError("評価する腱の領域が空です")
    lines = lengths(y, transverse).reshape(-1, 3)
    base = lengths(X, transverse).reshape(-1, 3)
    s = norm(lines, axis=1)
    strain = s / norm(base, axis=1) - 1
    unit = lines / s[:, None]
    axial = np.sum(mechanics.project(sigma, unit) * unit, axis=1)
    return float(np.average(strain, weights=weights)), float(np.average(axial, weights=weights))


def section(y, angle, loads, name, samples=slice(None)):
    """近位断片の内力の合力。外力と接触力に加え各節点の負の慣性力を含む。"""
    markers = y[:, samples]
    line = markers[len(y) // 2, markers.shape[1] // 2]
    j, u, ok = mechanics.crossings(line[None], np.array([0.5 * angle]))
    k = int(j[0])
    a = float(u[0])
    loc = (1 - a) * line[k] + a * line[k + 1]
    valid = bool(ok[0]) and (name == "fdp" or loc[1] * (1 if name == "fds_radial" else -1) > 0)
    if not valid:
        raise ValueError(f"{name} が指定断面の想定した側を一度だけ通過していません")
    ratio = np.clip(k + a - np.arange(len(line)) + 0.5, 0, 1)
    F = -np.einsum("ijkc,k->c", loads, ratio)
    M = -np.einsum("ijkc,k->c", np.cross(y, loads), ratio)
    tangent = (markers[:, :, k + 1] - markers[:, :, k]).mean((0, 1))
    if not norm(tangent) > 0:
        raise ValueError("切断面の接線が退化しました")
    return F, M, F @ tangent / norm(tangent), line


class Measure:
    """各状態を変位から再計算する際に呼ばれる。合否や親の接触出力を観測値に混ぜない。"""

    def __init__(self):
        self.frames = []
        self.lines = {k: [] for k in tendons}
        self.paths = {k: [] for k in audit["keys"]}

    def __call__(self, z, trial, i, state, row, pairs):
        if not z.whole or len(self.frames) != i:
            raise ValueError("全 4 組織を自由にした全時刻の履歴が必要です")
        x = state.x
        d = trial.deck
        force = audit["api"]["supported_forces"](z, state)
        force[z.loaded, 0] = state.pull
        # 基準配置からの A3 弧長を各層面で別々にとる。
        body = Solid(np.stack([z.X[z.grid["a3"]], x[z.grid["a3"]]]), None)
        lengths = {}
        mechanics.pulley_lengths(lengths, body, body.mid)
        frame = {k: v[1] for k, v in lengths.items()}
        if abs(frame["a3_strain"] - row["a3_strain"]) > 1e-12:
            raise ValueError("A3 の長さが一致しません")
        angle = d.angles[i]
        p = force[z.bone]
        moment = np.cross(x[z.bone], p).sum(0)[1]
        for part in z.bodies:
            ids = z.grid[part]
            strain, stress = measure_material(z, part, state)
            frame[part + "_fiber_strain"] = strain
            frame[part + "_axial_MPa"] = stress
            if part == "a3":
                mount = ids[:, [0, -1], :].ravel()
                shift = mechanics.plate_derivative(x[mount][None], np.array([angle]), d.case.plate_travel)[0]
                m = np.sum(shift * force[mount])
            else:
                mount = ids[:, :, -1].ravel()
                m = np.cross(x[mount], force[mount]).sum(0)[1]
                flds = -(state.contact[ids] + state.inertia[ids])
                flds[:, :, 0] += force[ids[:, :, 0]]
                F, M, T, line = section(x[ids], angle, flds, part, z.section_nodes(part))
                self.lines[part].append(line[:, 0])
                frame[part + "_tension_N"] = T
                for vec, key, unit in ((F, "force", "N"), (M, "moment", "N_mm")):
                    frame.update({f"{part}_section_{key}_{a}_{unit}": v for a, v in zip("xyz", vec, strict=True)})
            frame[part + "_holding_N_mm"] = m
            moment += m
        frame["holding_N_mm"] = moment
        for values in pairs:
            name = values["contact"]
            p = state.pairs[name]
            # 合接触力は摩擦を含むベクトル和のノルム。法線荷重の総和と区別する。
            body_nodes = z.bone if name == "fds_p2" else z.grid["fdp"].ravel()
            frame[name + "_resultant_N"] = norm(p[body_nodes].sum(0))
            for key, source in (("normal_N", "load_N"), ("area_mm2", "area_mm2"), ("p95_MPa", "p95_MPa")):
                frame[name + "_" + key] = values[source]
            if name == "fds_p2":
                continue
            slip = state.travel[name]
            if np.any(state.pressure[name][:, 6] > d.case.mu * slip[:, 0] + 1e-8):
                raise ValueError("摩擦散逸が仕事の上限を超えました")
            self.paths[name].append(slip.sum(0))
        self.frames.append(frame)

    def results(self, d, record):
        if len(self.frames) != len(d.times) or not record.info["cycle"]:
            raise ValueError("予荷重から伸展端までの記録が必要です")
        first = d.base_indices[d.case.preload]
        series = {k: np.asarray([f[k] for f in self.frames], float) for k in self.frames[0]}
        series["angle_deg"] = d.angles
        for k, steps in self.paths.items():
            for j, key in enumerate(("slip_mm", "slip_x_mm")):
                _, series[k + "_" + key] = weighted_slip(np.stack(steps)[:, j : j + 1], series[k + "_normal_N"], first)
        for k, lines in self.lines.items():
            for station, u in zip(mechanics.STATIONS, mechanics.station_travel(np.stack(lines), first), strict=True):
                series[f"{k}_travel_p{station}_mm"] = u
        for p in mechanics.STATIONS:
            key = f"_travel_p{p}_mm"
            series["fdp_minus_fds" + key] = (
                series["fdp" + key] - (series["fds_radial" + key] + series["fds_ulnar" + key]) / 2
            )
        for src, dst in (
            ("work_N_mm", "external_work_N_mm"),
            ("elastic_N_mm", "elastic_energy_N_mm"),
            ("loss_N_mm", "friction_loss_N_mm"),
        ):
            y = np.array([r[src] for r in record.history])
            series[dst] = y.cumsum() if src == "loss_N_mm" else y
        if any(not np.isfinite(v).all() for k, v in series.items() if not k.endswith("_p95_MPa")):
            raise ValueError("観測量が不正です")
        return series


def observation(d, series, accepted):
    where = d.base_indices[d.case.preload :]
    return grading.Observation(
        d.case,
        dict(status="completed" if accepted else "rejected"),
        d.angles[where],
        {k: v[where] for k, v in series.items()},
    )


def checks(d, first, second, axis, left, right):
    points, groups, curves = grading.curve_set(left, right, *grading.criteria(d.case, True))
    valid = left.row["status"] == right.row["status"] == "completed"
    rows = []
    for k, v in curves.items():
        extra = {j: t for j, t in v.items() if j != "errors"}
        if not valid:
            extra["ok"] = None
        rows.append(
            dict(first_id=first, second_id=second, axis=axis, valid=valid, points=len(points), quantity=k, **extra)
        )
    result = dict(inputs_accepted=valid, curves=curves)
    return rows, result, valid and all(groups.values())


def compatible(first, second):
    a, b = audit["parameters"](first.info), audit["parameters"](second.info)
    if any(first.info[k] != second.info[k] for k in ("parent", "xplt", "steps", "input", "cycle")):
        raise ValueError("別の親立体または異なる境界運動です")
    keys = audit["changed_axes"](a, b)
    # 同じ親立体で全4組織の厚みを同倍率で増やしたときだけを1軸として照合する。
    parts = {"a3_t", "fdp_t", "fds_t"}
    if parts.issubset(keys) and not set(keys) - parts - {"layer_axis"}:
        if all(len({q[k] for k in parts}) == 1 for q in (a, b)) and (
            a["layer_axis"] == b["layer_axis"] or min(a["a3_t"], b["a3_t"]) == 1
        ):
            return "all_layers_" + (a if a["a3_t"] > b["a3_t"] else b)["layer_axis"], a["a3_t"], b["a3_t"]
    if len(keys) != 1:
        return None
    return keys[0], a[keys[0]], b[keys[0]]


def compare_records(d, reference, records):
    rows = []
    lookup = {}
    triples = []
    for name, (record, obs) in records.items():
        a, _, ok = checks(
            d, name, reference.case.key, "reproduce" if record.trial["control"] else "baseline", obs, reference
        )
        record.trial["reproduction_ok"] = ok if record.trial["control"] else None
        rows.extend(a)
    for a, b in itertools.combinations(records, 2):
        left, obs1 = records[a]
        right, obs2 = records[b]
        axis = compatible(left, right)
        if not axis:
            continue
        var, lo, hi = axis
        if audit["reverse_comparison"](var, lo, hi):
            lo, hi = hi, lo
            a, b = b, a
            obs1, obs2 = obs2, obs1
        samples, result, _ = checks(d, a, b, var, obs1, obs2)
        rows.extend(samples)
        if hi == 2 * lo:
            lookup[a, b, var] = result
    for (a, b, k), first in lookup.items():
        for (m, n, var), second in lookup.items():
            if m == b and var == k:
                outcome = grading.trend(first, second)
                triples.append(
                    dict(
                        coarse=a, medium=b, fine=n, axis=k, ok=outcome["ok"], violations=" ".join(outcome["violations"])
                    )
                )
    return rows, triples


def align_case(parent, candidate, params):
    """格子または法線係数だけを変えた対照。荷重・組織・摩擦・時刻を保つ。"""
    if params.get("tie_sections", "none") != "none":
        raise ValueError("断面の補間拘束がある試行を独立自由度の立体に照合できません")
    if params.get("curved", "none") != "none":
        raise ValueError("初期断面の補間が別の試行を同じ格子の照合に使えません")
    if parent.paired_contact:
        if params.get("fds_spacing") == "registered":
            n = params["sf"][1]
            if not (
                parent.position_correction
                and parent.contact_tangent == "full"
                and parent.fds_edge_factor == 1
                and n in (2, 4, 8, 16)
                and params["anchor"] == "all"
                and params["cycle"]
                and params["scale"] == 1
                and params["order"] == parent.section_order
                and "release" not in params
                and all(params.get(k, "parent") == "parent" for k in ("fdp_axis", "layer_axis"))
                and tuple(params["af"]) == tuple(params["ff"]) == (1, 1, 1)
                and tuple(params["sf"]) == (1, n, 1)
                and candidate == replace(parent, fds_edge_factor=n)
            ):
                raise ValueError("両面積分と外縁再登録の照合条件が異なります")
            return
        n = params["af"][0]
        scale = params["scale"]
        if not (
            parent.position_correction
            and parent.contact_tangent == "full"
            and n in (1, 2, 4, 8, 16)
            and params["anchor"] == "all"
            and params["cycle"]
            and params["order"] == parent.section_order
            and (scale == 1 or (n == 1 and scale in (0.5, 2.0, 4.0, 8.0)))
            and params.get("fds_spacing", "uniform") == "uniform"
            and params.get("fdp_axis", "parent") == "parent"
            and "release" not in params
            and all(tuple(params[k]) == (n, 1, 1) for k in ("af", "ff", "sf"))
            and candidate == replace(parent, solid_layers=n * parent.layers, penalty=parent.penalty * scale)
        ):
            raise ValueError("両面の立体照合では全組織の厚みか法線係数だけを同じ倍率にしてください")
        return
    if (
        params["anchor"] != "all"
        or params["order"] != parent.section_order
        or params["scale"] != 1
        or tuple(params["af"]) != (1, 1, 1)
        or not params["cycle"]
    ):
        raise ValueError("FDP 面内細分の立体との照合には同じペナルティ・積分次数の全往復が必要です")
    if params.get("fds_spacing") == "registered":
        n = params["sf"][1]
        if (
            tuple(params["sf"]) != (1, n, 1)
            or n not in (2, 4, 8, 16)
            or tuple(params["ff"]) != (1, 1, 1)
            or parent.fds_edge_factor != 1
            or candidate != replace(parent, fds_edge_factor=n)
        ):
            raise ValueError("登録済みの FDS 以外に照合条件の差があります")
        return
    if tuple(params["sf"]) != (1, 1, 1) or params.get("fds_spacing", "uniform") != "uniform":
        raise ValueError("FDP の照合では FDS を固定してください")
    t, w, along = params["ff"]
    if (
        t != 1
        or (w, along) == (1, 1)
        or parent.fdp_width_factor != 1
        or parent.fdp_length_factor != 1
        or parent.fdp_section != "mesh"
    ):
        raise ValueError("親と照合先の FDP 分割が不正です")
    expected = replace(parent, fdp_width_factor=w, fdp_length_factor=along, fdp_section="facets" if w > 1 else "mesh")
    if candidate != expected:
        raise ValueError("照合先で FDP 以外の設定、または初期形状の決め方が異なります")


def reference_match(z, target):
    d = target.deck
    if (
        not np.array_equal(z.d.times, d.times)
        or not np.array_equal(z.d.angles, d.angles)
        or not np.array_equal(z.d.forces, d.forces)
        or not np.array_equal(z.d.base_indices, d.base_indices)
        or list(z.d.contacts) != list(d.contacts)
    ):
        raise ValueError("FEBio と独立解の時刻・荷重・接触の対応が不一致です")
    ref = 0.0
    delta = 0.0
    count = 0
    for name, ids in z.grid.items():
        sheet = d.sheets[name]
        p = z.X[ids]
        if sheet.reference.shape != p.shape or sheet.nodes.shape != ids.shape:
            raise ValueError("照合先の格子の大きさが一致しません")
        ref = max(ref, float(np.max(abs(sheet.reference - p))))
        direction = 1 if name == "a3" else 2
        a = audit["api"]["material_axis"](sheet.reference, (1, 1, 1), direction)
        b = z.bodies[name][3]
        angular = 2 * np.degrees(np.arcsin(np.clip(norm(a - b, axis=-1) / 2, 0, 1)))
        delta = max(delta, float(angular.max()))
        count += int(np.sum(angular > 1e-7))
    if ref > 2e-10 or not np.isfinite(delta):
        raise ValueError("照合先で初期形状が異なります")
    inherited_layers = getattr(z, "layer_axis", "parent") == "parent" and any(v[0] > 1 for v in z.factors.values())
    if count and not inherited_layers and (z.fdp_axis == "grid" or z.factors["fdp"][1] == 1):
        raise ValueError("線維方向を揃えた条件で材料軸が一致しません")
    return dict(reference_max_mm=ref, axis_max_deg=delta, changed_axes=count)


def matched_rank(a, f, A, F):
    """各立体で P95 を担う面と、相手が選んだ面の圧力を共通の面番号で残す。"""
    if a.shape != A.shape or F.shape != f.shape:
        raise ValueError("接触面の枚数が照合先の FEBio と異なります")
    ranks = (pressure_interval(a, f), pressure_interval(A, F))
    ids = [r["face_id"] if r else None for r in ranks]
    result = dict(
        max_area_mm2=abs(a - A).max(),
        max_load_N=abs(f - F).max(),
        face_change=ids[0] != ids[1],
        active_change=(ids[0] is None) != (ids[1] is None),
    )
    for (tag, area, load), rank, other in zip((("local", a, f), ("febio", A, F)), ranks, ids[::-1], strict=True):
        result[tag + "_face"] = rank["face_id"] if rank else None
        for name in ("p95_MPa", "distance_to_low_mm2", "distance_to_high_mm2"):
            result[tag + "_" + name] = rank[name] if rank else None
        result[tag + "_on_other_face_MPa"] = load[other - 1] / area[other - 1] if other and area[other - 1] else None
    return result


def matched_step(z, target, state, i, trial):
    """各状態の節点変位と接触面ごとの面積・分担荷重を照合。面の順序を保持する。"""
    fields = target.fields
    d = target.deck
    item = dict(trial=trial, target=d.case.key, index=i, time_s=d.times[i], angle_deg=d.angles[i])
    u = fields["displacement", 0][i]
    for name, ids in z.grid.items():
        diff = (state.x[ids] - z.X[ids]) - u[d.sheets[name].nodes - 1]
        if d.case.position_correction:
            diff -= fields["fs position correction", 0][i, d.sheets[name].nodes - 1]
        item[name + "_u_max_mm"] = norm(diff, axis=-1).max()

    def compare(key, group, table, paths=None):
        A, F = (fields["fs " + k, group][i, :, 0].astype(float) for k in ("contact area", "normal load"))
        a, f = table[:, :2].T
        item.update({key + "_" + name: v for name, v in matched_rank(a, f, A, F).items()})
        if paths is not None:
            for title, column, local in (
                ("peak overlap", "peak_gap_mm", table[:, 2]),
                ("normal slip", "slip_N_mm", paths[:, 0]),
                ("friction loss", "loss_N_mm", table[:, 6]),
                ("shear load", "shear_N", table[:, 5]),
            ):
                actual = fields["fs " + title, group][i, :, 0]
                if local.shape != actual.shape or not np.isfinite(actual).all():
                    raise ValueError("接触面に対応する滑走・摩擦の出力が不正です")
                item[key + "_max_" + column] = abs(local - actual).max()
            if d.case.slip_x:
                # paths はその面から見た相手の相対運動。XPLT は記録面自身の運動。
                item[key + "_max_slip_x_N_mm"] = abs(paths[:, 1] + fields["fs normal slip x", group][i, :, 0]).max()

    for key, group in z.groups.items():
        paired = d.case.paired_contact and key != "fds_p2"
        compare(key, group, state.pressure[key], state.travel[key] if paired else None)
        if paired:
            table, paths = state.secondary[key]
            compare(key + "_secondary", group + 1, table, paths)
    return item


def factorial(records, axis):
    """A3、FDP、FDS両枝をそれぞれ1倍か2倍で解いた全組合せ。"""
    if axis not in dimensions or len(records) != 8:
        raise ValueError("同じ方向で細分した8通りの全往復が必要です")
    _, ref = next(iter(records.values()))
    base = next(iter(records.values()))[0].info
    lookup = {}
    for name, (r, obs) in records.items():
        src = r.info
        params = audit["parameters"](src)
        choices = [params[k] for k in dimensions[axis]]
        if (
            any(src[k] != base[k] for k in ("parent", "xplt", "steps", "input", "cycle"))
            or src["cycle"] is not True
            or not r.trial["accepted"]
            or params["fdp_axis"] != "parent"
            or params["layer_axis"] != "parent"
            or params["fds_spacing"] != "uniform"
            or params["curved"] != "none"
            or params["anchor"] != "all"
            or "release" in src
            or not np.array_equal(ref.angles, obs.angles)
            or ref.case != obs.case
            or params["scale"] != 1
            or params["order"] != ref.case.section_order
            or any(params[k] != 1 for k in audit["axes"][:9] if k not in dimensions[axis])
            or any(x not in (1, 2) for x in choices)
        ):
            raise ValueError("他の条件を変えず、親と同じ境界で検算済みの全往復を指定してください")
        index = sum(1 << i for i, x in enumerate(choices) if x == 2)
        if index in lookup:
            raise ValueError("異なる細分条件を指定してください")
        lookup[index] = name
    return [lookup[i] for i in range(8)]


SECTION_AXES = {
    "fdp-section": ("section", "penalty"),
    "a3-section": ("section", "penalty"),
    "both-sections": ("fdp", "a3"),
    "both-sections-penalty": ("fdp", "a3", "penalty"),
    "both-ties": ("fdp_tied", "a3_tied"),
    "both-sections-tied": ("fdp", "a3", "both_tied"),
    "both-sections-ties": ("fdp", "a3", "fdp_tied", "a3_tied"),
}


def section_factorial(records, axis):
    """同一格子で断面補間の有無を組織ごとに替え、必要なら接触係数も交差する。"""
    if axis not in SECTION_AXES or len(records) != 2 ** len(SECTION_AXES[axis]):
        raise ValueError("指定した断面形状と係数の全組合せが必要です")
    pair = axis.startswith("both-")
    tissue = axis.split("-")[0]
    keys = ("fdp_w", "a3_c") if pair else ("fdp_w" if tissue == "fdp" else "a3_c",)
    shapes = ("none", "fdp", "a3", "both") if pair else ("none", tissue)
    reference, initial = next(iter(records.values()))
    params = audit["parameters"](reference.info)
    tie_masks = (
        ("none", "both")
        if axis == "both-sections-tied"
        else (shapes if "fdp_tied" in SECTION_AXES[axis] else (params["tie_sections"],))
    )
    if axis == "both-ties":
        shapes = (params["curved"],)
    if any(params[k] <= 1 for k in keys) or any(params[k] != 1 for k in audit["axes"][:9] if k not in keys):
        raise ValueError("指定した組織の幅だけを細分してください")
    if (
        params["anchor"] != "all"
        or params["fdp_axis"] != "parent"
        or params["layer_axis"] != "parent"
        or params["fds_spacing"] != "uniform"
        or params["order"] != initial.case.section_order
    ):
        raise ValueError("親立体の積分と材料をそろえ、全組織が可動な条件に限ります")
    lookup = {}
    for name, (r, obs) in records.items():
        p = audit["parameters"](r.info)
        if (
            any(r.info[k] != reference.info[k] for k in ("parent", "xplt", "steps", "input", "cycle"))
            or not np.array_equal(initial.angles, obs.angles)
            or initial.case != obs.case
            or not r.trial["accepted"]
            or r.info["cycle"] is not True
            or "release" in r.info
            or any(p[k] != v for k, v in params.items() if k not in ("curved", "scale", "tie_sections"))
            or p["tie_sections"] not in tie_masks
            or p["curved"] not in shapes
            or p["scale"] not in (1, 2)
            or ("penalty" not in SECTION_AXES[axis] and p["scale"] != params["scale"])
        ):
            raise ValueError("同じ往復のまま指定した補間と係数だけを変えてください")
        index = shapes.index(p["curved"]) + len(shapes) * tie_masks.index(p["tie_sections"])
        if "penalty" in SECTION_AXES[axis] and p["scale"] == 2:
            index += len(shapes)
        if index in lookup:
            raise ValueError("補間と接触係数の組合せが重複しています")
        lookup[index] = name
    return [lookup[i] for i in range(len(records))]


def interaction(d, records, axis):
    if axis in SECTION_AXES:
        ids = section_factorial(records, axis)
        labels = SECTION_AXES[axis]
    else:
        ids = factorial(records, axis)
        labels = ("a3", "fdp", "fds")
    samples = [records[k][1] for k in ids]
    # 端点を従来の曲線差の定義でも測る。主判定用の一因子比較には混ぜない。
    summary, _, _ = checks(d, ids[0], ids[-1], "joint_" + axis, samples[0], samples[-1])
    index = {r["quantity"]: r for r in summary}
    tests, pairs = grading.criteria(d.case, True)
    fields = [k for k in tests if k in samples[0].series]
    fields.extend(k + "_" + m for k in pairs for m in ("area_mm2", "normal_N"))
    items = []
    for q in fields:
        y = np.stack([s.series[q] for s in samples])
        diff = abs(y[-1] - y[0])
        peak = np.nanargmax(diff) if np.isfinite(diff).any() else None
        if q in index and (
            index[q]["defined"] != (peak is not None) or peak is not None and index[q]["max_abs"] != diff[peak]
        ):
            raise ValueError("共通角度の曲線差に不一致があります")
        for j, ((phase, angle), k) in enumerate(samples[0].samples.items()):
            if j != k:
                raise ValueError("往復の順序が不正です")
            row = joint_effects(y[:, j], q, names=labels)
            items.append(
                dict(
                    axis=axis,
                    quantity=q,
                    pose=j,
                    phase="extension" if phase else "flexion",
                    angle_deg=angle,
                    peak=(j == peak),
                    **row,
                )
            )
    return ids, summary, items


def scale_rows(a, b, low, high, key, comparison):
    """全ての指定姿勢で再積算し、P02 の最大差・順位面・非接触を元の曲線と照合する。"""
    source, target = (x.by_pair(key) for x in (a, b))
    if not source or len(source) != len(target) or len(source) != comparison["points"]:
        raise ValueError("接触の全指定姿勢が必要です")
    rows = []
    for x, y in zip(source, target, strict=True):
        if any(x[k] != y[k] for k in ("index", "phase", "angle_deg")):
            raise ValueError("係数の比較で時刻が異なります")
        i = x["index"]
        result = localized_pressure(low[i], high[i])
        for tag, r in (("first", x), ("second", y)):
            for col in ("face_id", "p95_MPa", "area_mm2", "load_N", "effective_mm2"):
                name = "normal_N" if col == "load_N" else col
                actual = result[tag + "_" + name]
                expected = r[col]
                if actual is None or expected is None:
                    if actual is not expected:
                        raise ValueError("接触の有無が再現できません")
                elif not np.isclose(actual, expected, rtol=1e-10, atol=1e-13):
                    raise ValueError("接触面ごとの再集計が一致しません " + col)
        rows.append(
            dict(
                first=a.name,
                second=b.name,
                low=a.info["scale"],
                high=b.info["scale"],
                contact=key,
                index=i,
                phase=x["phase"],
                angle_deg=x["angle_deg"],
                peak=False,
                valid=comparison["valid"],
                **result,
            )
        )
    mismatch = sum((r["first_face_id"] is None) != (r["second_face_id"] is None) for r in rows)
    valid = [r for r in rows if r["defined"]]
    if mismatch != comparison["unmatched"] or bool(valid) != comparison["defined"]:
        raise ValueError("接触開始・消失の時刻が曲線と一致しません")
    if valid:
        best = max(valid, key=lambda r: abs(r["delta_MPa"]))
        if (
            not np.isclose(abs(best["delta_MPa"]), comparison["max_abs"], rtol=1e-10, atol=1e-13)
            or best["angle_deg"] != comparison["angle_deg"]
            or best["phase"] != comparison["branch"]
        ):
            raise ValueError("P95 の曲線差または最大差の姿勢が一致しません")
        best["peak"] = True
        best.update(
            curve_relative=comparison["relative"], curve_limit_MPa=comparison["limit"], curve_ok=comparison["ok"]
        )
    return rows


def scale_decomposition(runs, records, curves):
    folders = {p.name: p for p in runs}
    ordered = sorted((r for r, _ in records.values()), key=lambda r: r.info["scale"])
    if len(ordered) < 2 or len(ordered) != len(folders):
        raise ValueError("接触係数が異なる複数の試験が必要です")
    results = []
    for a, b in itertools.pairwise(ordered):
        if compatible(a, b) != ("scale", a.info["scale"], b.info["scale"]) or b.info["scale"] != 2 * a.info["scale"]:
            raise ValueError("同じ格子と運動で接触係数だけを順に 2 倍にしてください")
        files = []
        for r in (a, b):
            d = folders[r.name]
            saved = d / "audit.json"
            table = d / "contact.npz"
            if (
                audit["worker"].digest(saved) != r.trial["source"]
                or audit["worker"].digest(table) != audit["json"].loads(saved.read_text())["hashes"]["contact.npz"]
            ):
                raise ValueError("接触力の履歴が再検査後に変更されました")
            files.append(table)
        with np.load(files[0], allow_pickle=False) as first, np.load(files[1], allow_pickle=False) as second:
            for key in audit["api"]["CONTACT_PAIRS"]:
                (item,) = (
                    v
                    for v in curves
                    if v["first_id"] == a.name
                    and v["second_id"] == b.name
                    and v["axis"] == "scale"
                    and v["quantity"] == key + "_p95_MPa"
                )
                results.extend(scale_rows(a, b, first[key], second[key], key, item))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument(
        "--target",
        action="append",
        nargs=2,
        metavar=("RUN", "JOB"),
        default=[],
        help="FDP・FDS の面内分割または全組織の厚みをそろえた FEBio 立体を試行名ごとに指定",
    )
    p.add_argument(
        "--interaction",
        choices=(*dimensions, *SECTION_AXES),
        help="3組織の細分、または同一格子での FDP・A3 の断面補間、補間拘束、接触係数の 4・8・16 条件で交互作用を調べる",
    )
    p.add_argument(
        "--pressure-scale",
        action="store_true",
        help="同じ分割で接触係数を2倍ずつ変え、面圧差を前後の両方の順位面から分ける",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    source = audit["pulley"]["reference"](args.parent, coupled=True)
    trial = source[0]
    d = trial.deck
    targets = dict(args.target)
    if len(targets) != len(args.target) or not set(targets) <= {p.name for p in args.runs}:
        p.error("照合先に重複した試行名または未指定の試行名があります")
    cases = {str(args.parent): trial}
    correspondences = []
    matches = []
    matched_conditions = {}
    seen = set()
    records = {}
    frames = []
    for folder in args.runs:
        m = Measure()
        job = targets.get(folder.name)
        target = None
        if job is not None:
            if job not in cases:
                cases[job] = audit["pulley"]["reference"](Path(job), coupled=True)[0]
            target = cases[job]
            info = audit["json"].loads((folder / "input.json").read_text())
            align_case(d.case, target.deck.case, info)

        def replay(z, trial, i, state, row, pairs, measure=m, run=folder.name, dest=target):
            measure(z, trial, i, state, row, pairs)
            if dest is not None:
                if i == 0:
                    matched_conditions[run] = dict(
                        target=dest.deck.case.key, target_xplt=dest.row["xplt_sha256"], **reference_match(z, dest)
                    )
                correspondences.append(matched_step(z, dest, state, i, run))

        record = audit["inspect"](folder, source, observer=replay)
        key = tuple(audit["parameters"](record.info).values())
        if key in seen or folder.name in records:
            raise ValueError("条件または試行名の重複")
        seen.add(key)
        series = m.results(d, record)
        for i, r in enumerate(record.history):
            values = {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in series.items()}
            frames.append(
                dict(
                    trial=folder.name,
                    index=i,
                    time_s=r["time_s"],
                    phase=r["phase"],
                    prescribed=r["prescribed"],
                    **values,
                )
            )
        records[folder.name] = (record, observation(d, series, record.trial["accepted"]))
        print(folder.name, len(m.frames), record.trial["failures"] or "ok", flush=True)
        if job is not None:
            best = matched_conditions[folder.name]
            axis = "target" if best["changed_axes"] == 0 else "target_axes_differ"
            record.trial.update(best)
            sample, _, agrees = checks(
                d,
                folder.name,
                target.deck.case.key,
                axis,
                records[folder.name][1],
                grading.Observation.from_trial(target),
            )
            matches.extend(sample)
            record.trial["target_curves_ok"] = agrees
    curves, triples = compare_records(d, grading.Observation.from_trial(trial), records)
    curves.extend(matches)
    mixed = interaction(d, records, args.interaction) if args.interaction else None
    scale_rows_all = scale_decomposition(args.runs, records, curves) if args.pressure_scale else []
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    audit["write"](out / "loop-history.csv", frames)
    audit["write"](out / "loop-trials.csv", [r.trial for r, _ in records.values()])
    audit["write"](out / "loop-curves.csv", curves)
    extra = {}
    if mixed:
        ids, comparison, effects_at_poses = mixed
        extra["interaction"] = dict(axis=args.interaction, trials=ids)
        audit["write"](out / "loop-endpoints.csv", comparison)
        audit["write"](out / "loop-interaction.csv", effects_at_poses)
    if scale_rows_all:
        audit["write"](out / "loop-scale.csv", scale_rows_all)
        audit["write"](out / "loop-scale-peaks.csv", [r for r in scale_rows_all if r["peak"]])
    if correspondences:
        audit["write"](out / "loop-target.csv", correspondences)
    if triples:
        audit["write"](out / "loop-trends.csv", triples)
    files = {path.name: audit["worker"].digest(path) for path in sorted(out.glob("*.csv"))}
    jobs.save(
        out / "loop.json",
        dict(
            parent=d.case.key,
            xplt=trial.row["xplt_sha256"],
            files=files,
            targets=matched_conditions,
            **extra,
            trials={n: r.trial["source"] for n, (r, _) in records.items()},
        ),
    )
    problems = [m["quantity"] for m in curves if m["axis"] in ("reproduce", "target") and not m["ok"]]
    print(len(records), "trials", len(curves), "metrics", len(triples), "trends", "control failures", problems)
    if problems or any(not r.trial["accepted"] for r, _ in records.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
