"""追加の原因切り分けの表。指定角で P02 と同じ曲線差を用い、本判定の時系列は変更しない。"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import criteria, curve, numerical_axis, trend
from fingersim.fem.pip.localization import load_comparison
from fingersim.fem.pip.metrics import overlap_limit
from fingersim.fem.pip.model import PipCase, baselines, make_pip
from fingersim.fem.pip.pressure import (
    check_surface_axis,
    mean_pressure_effects,
    motion_key,
    motion_values,
    sampling_series,
)
from fingersim.fem.pip.refinement import pressure
from fingersim.fem.pip.study import plan


def load(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(path, records):
    rows = list(records)
    if not rows:
        raise ValueError(f"{path} の集計値がありません")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def column(rows, key):
    return np.array([float(r[key]) if r[key] not in (None, "") else np.nan for r in rows])


def sample(rows):
    return [(int(row["phase"] == "extension"), float(row["angle_deg"])) for row in rows]


def index(points, measure):
    return points.index((int(measure["branch"] == "extension"), measure["angle_deg"]))


def local_pairs(paths):
    """切断面の位置変更では応力だけを比較。層数の変更では合力等も共通原点で比較。"""
    tests = criteria(PipCase(), True)[0]
    quantities = {
        "force_N": ("central_section_force_N", [f"cut_force_{a}_N" for a in "xyz"]),
        "moment_N_mm": ("central_section_moment_N_mm", [f"cut_moment_{a}_N_mm" for a in "xyz"]),
        "work_N_mm": ("external_work_N_mm", ["cut_work_N_mm"]),
        "energy_N_mm": ("elastic_energy_N_mm", ["strain_energy_N_mm"]),
        "axial_MPa": ("central_axial_MPa", ["distal_axial_MPa"]),
    }
    cohorts = {}
    for path in paths:
        sets = defaultdict(list)
        for row in load(path):
            if row["phase"] != "preload":
                sets[row["name"]].append(row)
        rows = sets["hex2"]
        cells = int(rows[0]["length_cells"])
        run = "cycle" if any(p for p, _ in sample(rows)) else "flex30"
        poses = sample(rows)
        c = baselines()[0]
        expected = [(int(t > c.angles.argmax()), float(c.angles[t])) for t in range(c.preload, len(c.angles))]
        if run == "flex30":
            expected = expected[: expected.index((0, 30.0)) + 1]
        if poses != expected or any(sample(items) != poses for items in sets.values()):
            raise ValueError(f"{path} の必須姿勢が揃っていません")
        if (run, cells) in cohorts:
            raise ValueError("局所試験の重複")
        cohorts[run, cells] = sets

    def compare(a, b, boundary):
        points = sample(a)
        if points != sample(b):
            raise ValueError("領域間で角度が一致しません")
        curves = {}
        for quantity, (key, fields) in quantities.items():
            if boundary and quantity != "axial_MPa":
                continue
            left, right = [np.stack([column(rows, k) for k in fields], axis=-1) for rows in (a, b)]
            if not np.isfinite(left).all() or not np.isfinite(right).all():
                raise ValueError("局所の比較値が非有限です")
            curves[quantity] = curve(
                left[:, 0] if len(fields) == 1 else left,
                right[:, 0] if len(fields) == 1 else right,
                *tests[key],
                points,
            )
        valid = all(float(row["peak_balance_fraction"]) <= 0.02 for rows in (a, b) for row in rows)
        return dict(curves=curves, inputs_accepted=valid)

    def series(run, axis, items, labels):
        pairs = [compare(a, b, axis == "length") for a, b in pairwise(items)]
        test = trend(*pairs) if len(pairs) == 2 else None
        for i, pair in enumerate(pairs):
            for key, v in pair["curves"].items():
                yield dict(
                    run=run,
                    axis=axis,
                    first=labels[i],
                    second=labels[i + 1],
                    quantity=key,
                    balance_ok=pair["inputs_accepted"],
                    max_abs=v["max_abs"],
                    reference_peak=v["reference_peak"],
                    relative=v["relative"],
                    limit=v["limit"],
                    angle_deg=v["angle_deg"],
                    branch=v["branch"],
                    within_limit=v["ok"],
                    trend_quantity_ok=None if test is None else key not in test["violations"],
                    trend_all_ok=test["ok"] if test else None,
                )

    for (run, n), g in cohorts.items():
        solids = ["hex2", "hex4", "hex8"]
        yield from series(run, "layers", [g[k] for k in solids], [f"{k}_{n}" for k in solids])
        for key, rows in g.items():
            if key not in solids:
                yield from series(run, "form", [rows, g["hex8"]], [key, f"hex8_{n}"])
    if all(("cycle", n) in cohorts for n in (32, 64, 96)):
        for layer in ("hex2", "hex4", "hex8"):
            yield from series(
                "cycle",
                "length",
                [cohorts["cycle", n][layer] for n in (32, 64, 96)],
                [f"{layer}_{n}" for n in (32, 64, 96)],
            )


def concentration(paths):
    names = aliases()
    for path in paths:
        groups = defaultdict(list)
        for row in load(path):
            groups[row["tissue"]].append(row)
        for values in groups.values():
            worst = min(values, key=lambda r: float(r["J_raw"]))
            yield dict(
                name=names[worst["id"]],
                last_angle_deg=values[-1]["angle_deg"],
                peak_P1_N=max(column(values, "p1_dorsal_region_N")),
                peak_P2_N=max(column(values, "p2_dorsal_region_N")),
                **worst,
            )


def grouping(paths):
    """主面の平均範囲、投影先の分割を、変形も積分点も変えずに調べる。"""
    names = {c.key: (k, c) for k, c in pressure().items()}
    visited = set()
    for path in paths:
        rows = load(path)
        if len({(r["id"], r["xplt_sha256"]) for r in rows}) != 1:
            raise ValueError("1 ファイルに 1 試行を指定してください")
        name, case = names[rows[0]["id"]]
        expected = [
            (int(t > case.angles.argmax()), float(case.angles[t])) for t in range(case.preload, len(case.angles))
        ]
        by_pair = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if int(r["solver_points"]) != case.contact_points or int(r["common_points"]) != 4096:
                raise ValueError("固定配置の積分点数が不一致")
            by_pair[r["contact"]][int(r["factor"])].append(r)
        for pair, g in by_pair.items():
            if (name, pair) in visited:
                raise ValueError("面の分割対照の重複")
            visited.add((name, pair))
            if set(g) != {1, 2, 4} or any(sample(seq) != expected for seq in g.values()):
                raise ValueError("面の分割か保存姿勢に不足または重複があります")
            for key in ("area_mm2", "normal_N"):
                base = column(g[1], key)
                if not np.isfinite(base).all() or any(not np.array_equal(column(g[n], key), base) for n in (2, 4)):
                    raise ValueError("主面の集計範囲の変更で総面積または法線荷重が変化しました")
            tests = criteria(case, True)[0][pair + "_p95_MPa"]
            for mode, prefix in (("binned", "direct"), ("target", "target"), ("sharp", "sharp")):
                for j, k in ((1, 2), (2, 4), (1, 4)):
                    a, b = (column(g[i], mode + "_p95_MPa") for i in (j, k))
                    d = curve(a, b, *tests, expected)
                    yield dict(
                        name=name,
                        contact=pair,
                        axis=mode,
                        points=4096 if mode == "binned" else case.contact_points,
                        first=j,
                        second=k,
                        states=len(expected),
                        max_abs_MPa=d.get("max_abs"),
                        peak_MPa=d.get("reference_peak"),
                        relative=d.get("relative"),
                        phase=d.get("branch"),
                        angle_deg=d.get("angle_deg"),
                        unmatched=d["unmatched"],
                        first_MPa=d.get("first_value"),
                        second_MPa=d.get("second_value"),
                        peak_area_L1_mm2=max(max(column(g[i], prefix + "_area_L1_mm2")) for i in (j, k)),
                        peak_normal_L1_N=max(max(column(g[i], prefix + "_normal_L1_N")) for i in (j, k)),
                        xplt_sha256=rows[0]["xplt_sha256"],
                    )


def reproject(paths, folder):
    """同一配置の再積分値と、配置も変えて解いた場合の差を混ぜない。"""
    names = {c.key: k for k, c in pressure().items()}
    models = pressure()
    deck = make_pip(baselines()[1])
    groups = {}
    audit = []
    for path in paths:
        rows = load(path)
        if len({(r["id"], r["xplt_sha256"]) for r in rows}) != 1:
            raise ValueError("1 ファイルに 1 試行を指定してください")
        name = names[rows[0]["id"]]
        c = models[name]
        native = c.contact_points
        data = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if int(r["solver_points"]) != native:
                raise ValueError("求解時積分点数が不一致")
            data[r["contact"]][int(r["points"])].append(r)
        if name in groups:
            raise ValueError("再積分データの重複")
        groups[name] = data
        expected = [(int(t > c.angles.argmax()), float(c.angles[t])) for t in range(c.preload, len(c.angles))]
        for pair, cases in data.items():
            if any(sample(sampled) != expected for sampled in cases.values()):
                raise ValueError(f"{name}/{pair} の再積分の姿勢に不足または重複があります")
            limit = overlap_limit(deck, pair)
            emitted = cases[0]
            for n, values in cases.items():
                gap = column(values, "gap_mm")
                peak = int(gap.argmax())
                err = curve(
                    column(emitted, "p95_MPa"),
                    column(values, "p95_MPa"),
                    *criteria(c, False)[0][pair + "_p95_MPa"],
                    expected,
                )
                audit.append(
                    dict(
                        name=name,
                        contact=pair,
                        solver_points=native,
                        points=n,
                        states=len(values),
                        peak_gap_mm=gap[peak],
                        limit_mm=limit,
                        over_limit=int(np.count_nonzero(gap > limit)),
                        gap_phase=values[peak]["phase"],
                        gap_deg=values[peak]["angle_deg"],
                        peak_area_L1_mm2=max(column(values, "area_l1_mm2")),
                        peak_normal_L1_N=max(column(values, "normal_l1_N")),
                        peak_total_load_diff_N=max(abs(column(values, "normal_N") - column(emitted, "normal_N"))),
                        peak_area_diff_mm2=max(abs(column(values, "area_mm2") - column(emitted, "area_mm2"))),
                        p95_max_abs_MPa=err.get("max_abs"),
                        p95_unmatched=err["unmatched"],
                        xplt_sha256=values[0]["xplt_sha256"],
                    )
                )
    save(folder / "integration-audit.csv", audit)
    out = []
    for a, data in groups.items():
        c = models[a]
        if c.layers > 4:
            continue
        b = names.get(replace(c, solid_layers=2 * c.layers).key)
        if b not in groups:
            continue
        for pair, first in data.items():
            second = groups[b][pair]
            rule = criteria(c, True)[0][pair + "_p95_MPa"]
            points = sample(first[0])
            original = curve(column(first[0], "p95_MPa"), column(second[0], "p95_MPa"), *rule, points)
            if not original["defined"]:
                continue
            j = index(points, original)
            for n in sorted(first.keys() & second.keys()):
                left = column(first[n], "p95_MPa")
                right = column(second[n], "p95_MPa")
                d = curve(left, right, *rule, points)
                if not d["defined"]:
                    continue
                k = index(points, d)
                out.append(
                    dict(
                        first=a,
                        second=b,
                        contact=pair,
                        solver_points=c.contact_points,
                        points=n,
                        max_abs_MPa=d["max_abs"],
                        peak_MPa=d["reference_peak"],
                        relative=d["relative"],
                        phase=d["branch"],
                        angle_deg=d["angle_deg"],
                        unmatched=d["unmatched"],
                        face1=first[n][k]["face_id"],
                        face2=second[n][k]["face_id"],
                        original_phase=original["branch"],
                        original_deg=original["angle_deg"],
                        first_at_original_MPa=left[j] if np.isfinite(left[j]) else None,
                        second_at_original_MPa=right[j] if np.isfinite(right[j]) else None,
                    )
                )
    if out:
        save(folder / "integration-differences.csv", out)


def refinement_models():
    # 追加系列が基準の試験を引き継ぐ場合は旧名称を優先する。
    cases = {}
    for suite in (
        "paired_layers",
        "paired_margin",
        "fdp_length",
        "paired_steps",
        "section_components",
        "footprint_layers",
        "precision_controls",
        "fds_margin",
        "attachment_controls",
        "dorsal_layers",
        "volar_grading",
        "precision",
        "distortion",
        "lengths",
        "compression",
        "variation",
        "volar_layers",
        "recess",
        "paired",
        "widths",
        "enthesis",
        "fitting",
        "directions",
        "mounts",
        "edges",
        "grading",
        "grids",
        "thickness",
        "profiles",
        "support",
        "sections",
        "refinement",
    ):
        for label, case in plan(suite).items():
            if cases.setdefault(label, case) != case:
                raise ValueError(f"異なる入力に同じ試行名があります {label}")
    return cases


def aliases():
    return {v.key: k for k, v in refinement_models().items()}


def localization_summary(paths):
    """全幅、全層の停止縁の極値。90° と一往復で差が最大の姿勢を記録。"""
    names = aliases()
    cases = refinement_models()
    seen = set()
    for path in paths:
        series = load_comparison(path)
        rows = series["minimum_J"]
        row = rows[0]
        key = row["first"], row["second"]
        if key in seen:
            raise ValueError("停止縁の比較が重複しています")
        seen.add(key)
        left, right = (names[k] for k in key)
        c, d = cases[left], cases[right]
        check_surface_axis(c, d, row["axis"])
        phases = [
            "preload" if j < c.preload else "flexion" if j <= c.angles.argmax() else "extension"
            for j in range(len(c.times))
        ]
        if [r["phase"] for r in rows] != phases or not np.array_equal(column(rows, "angle_deg"), c.angles):
            raise ValueError("停止縁を比較する指定角に不足があります")
        for seq in series.values():
            moving = seq[c.preload :]
            for event, selected in (
                ("flexion_peak", seq[int(c.angles.argmax())]),
                ("largest_difference", max(moving, key=lambda r: abs(r["difference"]))),
                ("largest_field_effect", max(moving, key=lambda r: abs(r["field_change"]))),
            ):
                yield dict(
                    first_name=left,
                    second_name=right,
                    event=event,
                    **selected,
                    first_layers=c.layers,
                    second_layers=d.layers,
                    first_spacing=c.layer_spacing,
                    second_spacing=d.layer_spacing,
                    max_field_span=max(abs(r[k]) for r in moving for k in ("field_on_first", "field_on_second")),
                    max_position_span=max(
                        abs(r[k]) for r in moving for k in ("position_in_first", "position_in_second")
                    ),
                    peak_row_changes=sum(r["first_row"] != r["second_row"] for r in moving),
                    peak_column_changes=sum(r["first_column_from_rim"] != r["second_column_from_rim"] for r in moving),
                )


def equilibrium_summary(paths):
    """同じ節点集合の内力と外力。ベクトルと合力を照合してから最大残差の姿勢を選ぶ。"""
    names = aliases()
    seen = set()
    for path in paths:
        rows = load(path)
        if not rows or len({(r["id"], r["xplt_sha256"]) for r in rows}) != 1:
            raise ValueError("同じ解析・一次出力の節点力が必要です")
        trial_id = rows[0]["id"]
        if trial_id in seen:
            raise ValueError("節点力表の試行が重複しています")
        seen.add(trial_id)
        by_probe = defaultdict(list)
        for row in rows:
            by_probe[row["probe"]].append(row)
        for label, seq in sorted(by_probe.items()):
            times = [int(row["step"]) for row in seq]
            if times != sorted(set(times)):
                raise ValueError("節点力表の時間の重複または逆転")
            vectors = {}
            norms = {}
            for key in ("elastic", "inertia", "contact", "boundary", "residual", "rounding", "matrix", "fiber"):
                v = np.array([[r[f"{key}_{axis}_N"] for axis in "xyz"] for r in seq], dtype=float)
                norms[key] = np.linalg.norm(v, axis=1)
                if not np.isfinite(v).all() or not np.allclose(
                    norms[key], column(seq, key + "_N"), atol=1e-13, rtol=1e-12
                ):
                    raise ValueError("節点力の成分と大きさの不一致")
                vectors[key] = v
            v = vectors
            if not (
                np.allclose(v["elastic"], v["fiber"] + v["matrix"], atol=1e-13, rtol=1e-12)
                and np.allclose(
                    v["residual"], v["elastic"] + v["inertia"] - v["contact"] - v["boundary"], atol=1e-13, rtol=1e-12
                )
                and np.all(v["rounding"] >= 0)
            ):
                raise ValueError("節点力の内訳と残差の不一致")
            j = np.argmax(norms["residual"])
            r = seq[j]
            yield dict(
                name=names[trial_id],
                id=trial_id,
                xplt_sha256=r["xplt_sha256"],
                probe=label,
                poses=len(seq),
                residual_above_rounding=int(np.sum(norms["residual"] > norms["rounding"])),
                phase=r["phase"],
                angle_deg=r["angle_deg"],
                step=r["step"],
                face_id=r["face_id"],
                nodes=r["nodes"],
                **{key + "_N": values[j] for key, values in norms.items()},
            )


def sampling_summary(paths):
    """順位検算での面の同一性と圧力差を求め、元の値と区間 8 点値を併記する。"""
    groups = sampling_series(r for path in paths for r in load(path))
    for group in groups.values():
        original, ref = group["solver", 0], group["section", 8]
        for raw in group.values():
            p = float(raw["p95_MPa"])
            a = min(float(raw["distance_to_" + side + "_mm2"]) for side in ("low", "high"))
            yield dict(
                **raw,
                distance_mm2=a,
                area_fraction=a / float(raw["area_mm2"]),
                solver_face=original["face_id"],
                section8_face=ref["face_id"],
                matches_solver_face=raw["face_id"] == original["face_id"],
                matches_section8_face=raw["face_id"] == ref["face_id"],
                delta_solver_MPa=p - float(original["p95_MPa"]),
                delta_section8_MPa=p - float(ref["p95_MPa"]),
            )


def rank_summary(paths):
    """P95 差が最大の保存角での寄与を、再積分後の最大差とは別に集計する。"""
    names = aliases()
    cases = refinement_models()
    seen = set()
    for path in paths:
        groups = defaultdict(list)
        for row in load(path):
            groups[row["first"], row["second"], row["contact"], row["method"]].append(row)
        if len({(a, b) for a, b, _, _ in groups}) != 1:
            raise ValueError("同じ試行対の順位表が必要です")
        for key, seq in groups.items():
            a, b, contact, method = key
            first, second = cases[names[a]], cases[names[b]]
            axes = {r.get("axis", "solid_layers") for r in seq}
            if key in seen or len(axes) != 1:
                raise ValueError("順位表の重複または異なる試行条件です")
            axis = check_surface_axis(first, second, axes.pop())
            seen.add(key)
            peak = [row for row in seq if row["at_peak"] == "True"]
            if len(peak) != 1 or len({(r["first_xplt"], r["second_xplt"]) for r in seq}) != 1:
                raise ValueError("順位表の出典または最大点が不正です")
            p = peak[0]
            if len(seq) > 1:
                c = first
                target = [(int(i > c.angles.argmax()), float(c.angles[i])) for i in range(c.preload, len(c.angles))]
                if sample(seq) != target:
                    raise ValueError("順位表の姿勢の不一致です")
                x, y = (column(seq, k + "_p95_MPa") for k in ("first", "second"))
                rule = criteria(c, True)[0][contact + "_p95_MPa"]
                err = curve(x, y, *rule, target)
                if (
                    err.get("angle_deg") != float(p["angle_deg"])
                    or err["branch"] != p["phase"]
                    or not np.isclose(err["max_abs"], float(p["peak_abs_MPa"]))
                ):
                    raise ValueError("順位表と P02 の最大差の位置が異なります")
            if method == "solver" and p.get("integration_MPa"):
                value = sum(float(p[k]) for k in ("integration_MPa", "direct_stiffness_MPa", "equilibrated_shape_MPa"))
                if not np.isclose(value, float(p["signed_change_MPa"]), rtol=1e-10, atol=1e-12):
                    raise ValueError("P95 差の分解が不一致です")
            yield dict(first_name=names[a], second_name=names[b], **(p | {"axis": axis}), **mean_pressure_effects(p))


def motion_summary(paths, ranks):
    """面圧の最大差のほか、両側で接触した姿勢と分解できた姿勢の数を区別する。"""
    names, cases = aliases(), refinement_models()
    expected = {}
    for path in ranks:
        for row in load(path):
            if row["method"] == "solver":
                key = motion_key(row)
                if key in expected:
                    raise ValueError("順位表の重複です")
                expected[key] = row
    for path in paths:
        groups = defaultdict(list)
        for row in load(path):
            key = motion_key(row)
            if key not in expected:
                raise ValueError("変形分解の重複または順位表の欠落です")
            values = motion_values(row, expected.pop(key))
            groups[key[:3]].append((row, values))
        for (a, b, _), items in groups.items():
            first = cases[names[a]]
            seq = [r for r, _ in items]
            peak = [r for r in seq if r["at_peak"] == "True"]
            target = [
                (int(i > first.angles.argmax()), float(first.angles[i]))
                for i in range(first.preload, len(first.angles))
            ]
            if len(peak) != 1 or sample(seq) != target:
                raise ValueError("表面運動の分解には全指定姿勢が必要です")
            both = np.isfinite(column(seq, "first_p95_MPa")) & np.isfinite(column(seq, "second_p95_MPa"))
            valid = [values for (_, values), use in zip(items, both, strict=True) if use and values]
            summary = {}
            if valid:
                for field in valid[0]:
                    summary[field + "_largest_poses"] = sum(abs(v[field]) == max(map(abs, v.values())) for v in valid)
            yield dict(
                first_name=names[a],
                second_name=names[b],
                common_poses=both.sum(),
                resolved_poses=len(valid),
                **(peak[0] | {"axis": peak[0].get("axis", "solid_layers")}),
                **summary,
            )


def scale_summary(paths):
    """元の P95 差が最大となる姿勢を特定。区画を戻した曲線上の最大差も別に残す。"""
    names, cases, seen = aliases(), refinement_models(), set()
    for path in paths:
        groups = defaultdict(list)
        for row in load(path):
            groups[row["first"], row["second"], row["contact"]].append(row)
        if len({(a, b) for a, b, _ in groups}) != 1:
            raise ValueError("同じ試行対の面内分割表が必要です")
        for key, seq in groups.items():
            a, b, contact = key
            c, f = cases[names[a]], cases[names[b]]
            axis = numerical_axis(c, f)
            points = [(int(i > c.angles.argmax()), float(c.angles[i])) for i in range(c.preload, len(c.angles))]
            if (
                key in seen
                or axis not in ("level", "a3_refinement", "fdp_width_factor", "fdp_length_factor")
                or getattr(c, axis) >= getattr(f, axis)
                or sample(seq) != points
                or len({(r["first_xplt"], r["second_xplt"]) for r in seq}) != 1
                or any(r["axis"] != axis for r in seq)
            ):
                raise ValueError("面内分割表の重複または条件・姿勢・出典の不一致です")
            seen.add(key)
            values = {}
            rule = criteria(c, True)[0][contact + "_p95_MPa"]
            at = None
            for label, x, y in (
                ("solver", "first", "second"),
                ("integrated", "coarse_8", "fine_8"),
                ("common", "coarse_8", "grouped"),
                ("averaging", "grouped", "restricted"),
            ):
                d = curve(column(seq, x + "_MPa"), column(seq, y + "_MPa"), *rule, points)
                for name in ("relative", "max_abs", "unmatched", "angle_deg", "branch"):
                    values[label + "_" + name] = d.get(name)
                if label == "solver" and d["defined"]:
                    at = seq[index(points, d)]
            if at is None:
                raise ValueError("面内分割表に共通の接触がありません")
            yield dict(
                first_name=names[a],
                second_name=names[b],
                **values,
                peak_extra_normal_N=max(column(seq, "extra_normal_N")),
                peak_solver_extra_normal_N=max(column(seq, "solver_extra_normal_N")),
                **at,
            )


def energy_summary(paths):
    """同じ両端運動での最終姿勢。端点の傾きは仮想変形の無次元係数に対する微分。"""
    seen = set()
    for path in paths:
        groups = defaultdict(list)
        for row in load(path):
            groups[row["source"], row["target"]].append(row)
        if len(groups) != 2 or {k[1] for k in groups} != {"ans", "eas"}:
            raise ValueError("同じ両端運動での ANS と EAS の比較が必要です")
        if len({(r["source"], r["angle_deg"], r["standard_xplt_sha256"]) for g in groups.values() for r in g}) != 1:
            raise ValueError("標準シェルまたは境界運動の不一致")
        for key, seq in groups.items():
            if key in seen or len({r["target_xplt_sha256"] for r in seq}) != 1:
                raise ValueError("仮想変形の重複または出典の不一致")
            seen.add(key)
            alpha = column(seq, "alpha")
            if np.any(np.diff(alpha) <= 0) or np.any(column(seq, "J_raw") <= 0):
                raise ValueError("仮想変形の順序または体積比が不正です")
            for kind in ("direct", "normal_only", "ans"):
                values = column(seq, kind + "_N_mm")
                if not np.isfinite(values).all() or min(values) <= 0:
                    raise ValueError("仮想変形のエネルギーが不正です")
                curve = dict(zip(alpha, values, strict=True))
                slopes = {}
                for point in (0, 1):
                    for step in (0.005, 0.0025):
                        slopes[f"slope_{point}_h{int(1 / step)}_N_mm"] = (curve[point + step] - curve[point - step]) / (
                            2 * step
                        )
                yield dict(
                    source=key[0],
                    target=key[1],
                    angle_deg=seq[0]["angle_deg"],
                    strain=kind,
                    standard_N_mm=curve[0],
                    target_N_mm=curve[1],
                    relative_change=curve[1] / curve[0] - 1,
                    maximum_N_mm=max(v for a, v in curve.items() if 0 <= a <= 1),
                    **slopes,
                    standard_xplt_sha256=seq[0]["standard_xplt_sha256"],
                    target_xplt_sha256=seq[0]["target_xplt_sha256"],
                )


def replays(paths):
    runs = set()
    for path in paths:
        sets = defaultdict(list)
        for row in load(path):
            sets[row["name"]].append(row)
        if len({r["replay"] for group in sets.values() for r in group}) != 1:
            raise ValueError("異なる境界を同じファイルに混ぜないでください")
        ref = sets["eas"]
        for name, rows in sets.items():
            mode = rows[0]["replay"]
            if (mode, name) in runs or not np.array_equal(column(ref, "source_time"), column(rows, "source_time")):
                raise ValueError("再現試験の重複または負荷履歴の不一致です")
            runs.add((mode, name))
            j = column(rows, "J_raw")
            k = int(np.argmin(j))
            yield dict(
                replay=mode,
                form=name,
                states=len(rows),
                last_angle_deg=rows[-1]["angle_deg"],
                minimum_J=j[k],
                angle_at_min_deg=rows[k]["angle_deg"],
                row=rows[k]["row"],
                column=rows[k]["column"],
                **{key: rows[k][key] for key in ("J_normal", "J_ans", "E13_raw", "E13_ans", "E23_raw", "E23_ans")},
                max_displacement_error_mm=max(column(rows, "max_displacement_error_mm")),
                max_force_residual_N=max(column(rows, "force_residual_N")),
                max_moment_residual_N_mm=max(column(rows, "moment_residual_N_mm")),
                peak_balance_fraction=rows[k]["peak_balance_fraction"],
                input_sha256=rows[k]["input_sha256"],
                xplt_sha256=rows[k]["xplt_sha256"],
            )


def matched_label(parent, row):
    """同じ切断範囲・層数でも、骨の適合分割が異なる親の運動は別の境界条件。"""
    from fingersim.fem.pip.interphase import matched_cases

    choices = matched_cases(parent, [int(row["cells"])])
    fields = ("layers", "support", "modulus", "cells", "stride")
    if not any(row["name"] == c.name and all(int(row[k]) == getattr(c, k) for k in fields) for c in choices):
        raise ValueError("指定された親の支持と切断条件が一致しません")
    suffix = f"-fit{parent.support_resolution}" if parent.support_resolution != 8 else ""
    return row["name"] + suffix


def region_summary(paths, folder, *, local, matched=False):
    """領域平均・最大値と境界応答を区別する。要素ごとの極値に合否は付けない。"""
    cases = aliases()
    models = refinement_models()
    observations = {}
    overview = []
    dimensions = ["layers", "support", "modulus", "cells", "stride"] if local else ["level", "layers"]
    for path in paths:
        group = defaultdict(list)
        for row in load(path):
            if local and bool(row.get("parent_id")) != matched:
                raise ValueError("親の支持を保った試験と変更した試験を分けて指定してください")
            name = row["name"] if local else cases[row["id"]]
            if matched:
                name = matched_label(models[cases[row["parent_id"]]], row)
            group[name, row["region"]].append(row)
        for key, full in group.items():
            if key in observations or len({r["xplt_sha256"] for r in full}) != 1:
                raise ValueError("異なる計算の混入または重複があります")
            name, region = key
            rows = [r for r in full if r["phase"] != "preload" and int(r.get("mandatory", 1))]
            base = baselines()[0]
            want = [
                (int(i > base.angles.argmax()), float(base.angles[i])) for i in range(base.preload, len(base.angles))
            ]
            if sample(rows) != want:
                raise ValueError(f"{name} の往復が不完全です")
            meta = {d: int(rows[0][d]) for d in dimensions}
            stats = dict(
                name=name,
                region=region,
                **meta,
                states=len(rows),
                volume_mm3=rows[0]["volume_mm3"],
                gauss_points=rows[0]["gauss_points"],
                xplt_sha256=rows[0]["xplt_sha256"],
            )
            for k in (
                "minimum_J",
                "peak_tensile_MPa",
                "peak_compressive_MPa",
                "mean_axial_MPa",
                "mean_shear_MPa",
                "peak_shear_MPa",
                "mean_fiber_strain",
                "peak_stretch",
                "energy_N_mm",
                "peak_energy_MPa",
            ):
                values = column(full, k)
                j = int(np.argmin(values) if k in ("minimum_J", "peak_compressive_MPa") else np.argmax(values))
                stats[k] = values[j]
                if k in ("minimum_J", "peak_tensile_MPa", "peak_compressive_MPa", "peak_shear_MPa", "mean_axial_MPa"):
                    stats[k + "_phase"] = full[j]["phase"]
                    stats[k + "_angle_deg"] = full[j]["angle_deg"]
                stats[k + "_at90"] = column(rows, k)[base.angles.argmax() - base.preload]
            if local:
                if matched:
                    if len({(r["parent_id"], r["parent_xplt_sha256"]) for r in full}) != 1:
                        raise ValueError("局所の試験に異なる親の記録が混入しています")
                    stats["parent_id"] = full[0]["parent_id"]
                    meta["support_resolution"] = stats["support_resolution"] = models[
                        cases[stats["parent_id"]]
                    ].support_resolution
                    stats["parent_xplt_sha256"] = full[0]["parent_xplt_sha256"]
                    stats["cut_columns"] = meta["cells"] // meta["stride"]
                    for k, tolerance in (
                        ("max_field_difference_mm", 1e-6),
                        ("max_parent_force_error_N", 0.001),
                        ("max_parent_moment_error_N_mm", 0.01),
                    ):
                        stats[k] = max(column(full, k))
                        if meta["layers"] == 2 and not 0 <= stats[k] <= tolerance:
                            raise ValueError(f"{name} の同一離散化の照合が不一致です")
                for k in (
                    "tendon_min_J",
                    "bond_min_J",
                    "bond_min_depth_mm",
                    "bond_max_depth_mm",
                    "bond_min_offset_mm",
                    "bond_max_offset_mm",
                    "force_residual_N",
                    "moment_residual_N_mm",
                    "peak_balance_fraction",
                    "max_mount_motion_mm",
                    "cut_displacement_error_mm",
                    "p1_clearance_mm",
                    "p2_clearance_mm",
                    "proximal_edge_load_N",
                    "cut_work_N_mm",
                ):
                    if full[0].get(k):
                        stats[k] = min(column(full, k)) if "min_" in k or "clearance" in k else max(column(full, k))
                for label in ("tendon", "bond"):
                    if not full[0].get(label + "_energy_N_mm"):
                        continue
                    for quantity, index in (
                        ("stress_MPa", "peak_stress_MPa"),
                        ("energy_N_mm", "peak_element_energy_N_mm"),
                    ):
                        field = label + "_max_" + quantity.replace("_", "_error_", 1)
                        stats[field] = max(column(full, field))
                        stats[field + "_fraction"] = stats[field] / max(column(full, label + "_" + index))
                if (
                    min(stats["p1_clearance_mm"], stats["p2_clearance_mm"]) < -1e-6
                    or stats["peak_balance_fraction"] > 0.02
                ):
                    raise ValueError(f"局所試験 {name} が接触または仕事の条件を満たしません")
            else:
                stats["mount"] = rows[0]["mount"]
                meta["mount"] = stats["mount"]
                model = models[name]
                meta["support"] = stats["support"] = model.support_layers
                meta["modulus"] = stats["modulus"] = model.support_modulus
                meta["scheme"] = replace(
                    model, level=0, solid_layers=4, support_layers=2 if model.support_layers else 0
                ).key
            observations[key] = (meta, rows)
            overview.append(stats)
    stem = "matched-cut" if matched else ("attachment-layer" if local else "insertion-field")
    save(folder / (stem + "-peaks.csv"), overview)
    # 物理条件の違う組（支持層の有無や材質差）は収束判定に含めない。
    quantities = {
        "mean_axial_MPa": ("central_axial_MPa", ["mean_axial_MPa"]),
        "mean_fiber_strain": ("central_fiber_strain", ["mean_fiber_strain"]),
        "peak_tensile_MPa": (None, ["peak_tensile_MPa"]),
        "minimum_J": (None, ["minimum_J"]),
    }
    boundary = {
        "force_N": ("central_section_force_N", [("cut_force_" if local else "support_") + a + "_N" for a in "xyz"]),
        "moment_N_mm": (
            "central_section_moment_N_mm",
            [("cut_moment_" if local else "moment_") + a + "_N_mm" for a in "xyz"],
        ),
        "work_N_mm": ("external_work_N_mm", ["cut_work_N_mm" if local else "support_work_N_mm"]),
    }
    rules = criteria(PipCase(), True)[0]
    differences = []
    for (a, ra), (b, rb) in combinations(observations, 2):
        if ra != rb:
            continue
        ma, left = observations[a, ra]
        mb, right = observations[b, rb]
        keys = [k for k in ma if ma[k] != mb[k]]
        if len(keys) != 1 or keys[0] not in ("level", "layers", "stride", "support", "cells"):
            continue
        k = keys[0]
        if k == "support" and min(ma[k], mb[k]) == 0:
            continue
        if (ma[k] > mb[k]) != (k == "stride"):
            a, b, left, right = b, a, right, left
        for name, (measure, fields) in (quantities | (boundary if ra == "near" and k != "cells" else {})).items():
            x, y = [np.column_stack([column(seq, field) for field in fields]) for seq in (left, right)]
            if len(fields) == 1:
                x, y = x[:, 0], y[:, 0]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("領域の観測値が非有限です")
            v = curve(x, y, *(rules[measure] if measure else (0, 0, "diagnostic")), sample(left))
            differences.append(
                dict(
                    first=a,
                    second=b,
                    axis=k,
                    region=ra,
                    quantity=name,
                    max_abs=v["max_abs"],
                    reference_peak=v["reference_peak"],
                    relative=v["relative"],
                    phase=v["branch"],
                    angle_deg=v["angle_deg"],
                    limit=v["limit"] if measure else None,
                    within_limit=v["ok"] if measure else None,
                )
            )
    if differences:
        save(folder / (stem + "-differences.csv"), differences)
    if matched:
        triples = list(matched_trends(differences, observations))
        if triples:
            save(folder / "matched-cut-trends.csv", triples)


def matched_trends(differences, observations):
    """同じ支持を保った三段階だけで判定。領域拡大時は内部応力平均を比べる。"""
    adjacent = {}
    for row in differences:
        k = row["axis"]
        a, b, region = row["first"], row["second"], row["region"]
        if k not in ("layers", "cells") or row["within_limit"] is None:
            continue
        if k == "cells" and row["quantity"] != "mean_axial_MPa":
            continue
        meta, first = observations[a, region]
        more, second = observations[b, region]
        if first[0]["parent_xplt_sha256"] != second[0]["parent_xplt_sha256"]:
            raise ValueError("同じ切断試験の親が一致しません")
        seq = (2, 4, 8) if k == "layers" else (32, 64, 96)
        i = seq.index(meta[k])
        if i + 1 < len(seq) and more[k] == seq[i + 1]:
            key = (k, row["quantity"], region, b if not i else a)
            adjacent.setdefault(key, {})[i] = row
    for (axis, name, region, mid), pair in adjacent.items():
        if len(pair) < 2:
            continue
        verdict = trend(
            *[
                dict(inputs_accepted=True, curves={name: dict(ok=item["within_limit"], max_abs=item["max_abs"])})
                for item in (pair[0], pair[1])
            ]
        )
        yield dict(
            first=pair[0]["first"],
            middle=mid,
            last=pair[1]["second"],
            axis=axis,
            region=region,
            quantity=name,
            coarse_max_abs=pair[0]["max_abs"],
            fine_max_abs=pair[1]["max_abs"],
            coarse_relative=pair[0]["relative"],
            fine_relative=pair[1]["relative"],
            coarse_ok=pair[0]["within_limit"],
            fine_ok=pair[1]["within_limit"],
            trend_ok=verdict["ok"],
        )


def section_summary(paths, folder):
    """同じ変位場で区間積分のみを細分。別の試行間の比較にも同じ角度列を要求する。"""
    names = aliases()
    data = {}
    rows_out = []
    models = refinement_models()
    for path in paths:
        rows = load(path)
        if len({(r["id"], r["xplt_sha256"]) for r in rows}) != 1:
            raise ValueError("区間積分の出典不一致")
        name = names[rows[0]["id"]]
        c = models[name]
        points = [(int(i > c.angles.argmax()), float(c.angles[i])) for i in range(c.preload, len(c.angles))]
        if name in data:
            raise ValueError("重複した区間積分")
        data[name] = defaultdict(lambda: defaultdict(list))
        for row in rows:
            if int(row["solver_order"]) != c.section_order or (
                not c.section_order and int(row["solver_points"]) != c.contact_points
            ):
                raise ValueError("求解時の積分則と再積分データの記録が異なります")
            data[name][row["contact"]][int(row["order"])].append(row)
        for key, methods in data[name].items():
            if set(methods) != {0, 2, 4, 8} or any(sample(v) != points for v in methods.values()):
                raise ValueError("同じ形状の再積分に必要な姿勢が不足しています")
            rule = criteria(c, True)[0][key + "_p95_MPa"]
            for a, b in [(0, 2), (0, 4), (0, 8), (2, 4), (4, 8)]:
                left, right = methods[a], methods[b]
                p = curve(column(left, "p95_MPa"), column(right, "p95_MPa"), *rule, points)
                r = dict(
                    name=name,
                    contact=key,
                    states=len(points),
                    solver_points=rows[0]["solver_points"],
                    solver_order=c.section_order,
                    first_order=a,
                    second_order=b,
                    p95_error_MPa=p.get("max_abs"),
                    p95_relative=p.get("relative"),
                    p95_phase=p.get("branch"),
                    p95_angle_deg=p.get("angle_deg"),
                    p95_unmatched=p["unmatched"],
                    xplt_sha256=rows[0]["xplt_sha256"],
                )
                for quantity in ("area_mm2", "normal_N"):
                    x, y = column(left, quantity), column(right, quantity)
                    yy = np.max(abs(y))
                    r[quantity + "_difference"] = np.max(abs(x - y))
                    r[quantity + "_relative"] = r[quantity + "_difference"] / yy if yy else None
                if not a:
                    r["peak_area_l1_mm2"] = max(column(right, "area_l1_mm2"))
                    r["peak_normal_l1_N"] = max(column(right, "normal_l1_N"))
                rows_out.append(r)
    save(folder / "section-audit.csv", rows_out)
    pairs = []
    for a, b in combinations(data, 2):
        axis = numerical_axis(models[a], models[b])
        if axis not in ("solid_layers", "section_order", "contact_points", "tensor_penalty", "level"):
            continue
        if getattr(models[a], axis) > getattr(models[b], axis):
            a, b = b, a
        for key in data[a].keys() & data[b].keys():
            for n in (0, 2, 4, 8):
                left, right = data[a][key][n], data[b][key][n]
                if sample(left) != sample(right):
                    raise ValueError("比較する姿勢が不一致です")
                rule = criteria(models[a], True)[0][key + "_p95_MPa"]
                v = curve(column(left, "p95_MPa"), column(right, "p95_MPa"), *rule, sample(left))
                pairs.append(
                    dict(
                        first=a,
                        second=b,
                        axis=axis,
                        contact=key,
                        order=n,
                        max_abs_MPa=v.get("max_abs"),
                        relative=v.get("relative"),
                        limit=v.get("limit"),
                        angle_deg=v.get("angle_deg"),
                        phase=v.get("branch"),
                        unmatched=v["unmatched"],
                    )
                )
    if pairs:
        save(
            folder / "section-differences.csv",
            sorted(pairs, key=lambda r: (r["first"], r["second"], r["contact"], r["order"])),
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cuts", type=Path, nargs="+", help="check-pip-insertion の出力")
    p.add_argument(
        "--pressure", type=Path, nargs="+", help="全角度の check-pip-quadrature の出力（各試行に points=0 を含める）"
    )
    p.add_argument("--concentration", type=Path, nargs="+", help="check-pip-concentration の出力")
    p.add_argument("--subdivision", type=Path, nargs="+", help="check-pip-quadrature --subdivision の出力")
    p.add_argument("--fields", type=Path, nargs="+", help="check-pip-concentration --fields の出力")
    p.add_argument("--localization", type=Path, nargs="+", help="check-pip-localization の出力")
    p.add_argument("--layers", type=Path, nargs="+", help="check-pip-layer の出力")
    p.add_argument("--matched", type=Path, nargs="+", help="check-pip-layer --matched の出力")
    p.add_argument("--replays", type=Path, nargs="+", help="check-pip-insertion --replay の出力")
    p.add_argument("--energy", type=Path, nargs="+", help="check-pip-insertion --energy-path の出力")
    p.add_argument("--sections", type=Path, nargs="+", help="check-pip-quadrature --sections の出力")
    p.add_argument("--rank", type=Path, nargs="+", help="check-pip-rank の出力")
    p.add_argument("--margins", type=Path, nargs="+", help="check-pip-quadrature --margins の出力")
    p.add_argument("--motion", type=Path, nargs="+", help="check-pip-thickness --all-steps の出力。--rank と併用")
    p.add_argument("--scale", type=Path, nargs="+", help="check-pip-scale の出力")
    p.add_argument("--equilibrium", type=Path, nargs="+", help="check-pip-equilibrium の出力")
    args = p.parse_args()
    if args.motion and not args.rank:
        p.error("変形分解に対応する順位面の表を --rank で指定してください")
    if not (
        args.cuts
        or args.pressure
        or args.concentration
        or args.subdivision
        or args.layers
        or args.matched
        or args.fields
        or args.localization
        or args.replays
        or args.energy
        or args.sections
        or args.rank
        or args.margins
        or args.scale
        or args.equilibrium
    ):
        p.error("集計する数値表を指定してください")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.localization:
        save(args.out / "localization.csv", localization_summary(args.localization))
    if args.fields:
        region_summary(args.fields, args.out, local=False)
    if args.layers:
        region_summary(args.layers, args.out, local=True)
    if args.matched:
        region_summary(args.matched, args.out, local=True, matched=True)
    if args.replays:
        save(args.out / "replay.csv", replays(args.replays))
    if args.energy:
        save(args.out / "energy-path.csv", energy_summary(args.energy))
    if args.sections:
        section_summary(args.sections, args.out)
    if args.rank:
        save(args.out / "p95-rank.csv", rank_summary(args.rank))
    if args.margins:
        save(args.out / "p95-sampling.csv", sampling_summary(args.margins))
    if args.motion:
        save(args.out / "p95-motion.csv", motion_summary(args.motion, args.rank))
    if args.scale:
        save(args.out / "p95-scale.csv", scale_summary(args.scale))
    if args.equilibrium:
        save(args.out / "nodal-balance.csv", equilibrium_summary(args.equilibrium))
    if args.cuts:
        save(args.out / "cut-differences.csv", local_pairs(args.cuts))
    if args.pressure:
        reproject(args.pressure, args.out)
    if args.concentration:
        save(args.out / "minimum-by-region.csv", concentration(args.concentration))
    if args.subdivision:
        save(args.out / "grouping-differences.csv", grouping(args.subdivision))


if __name__ == "__main__":
    main()
