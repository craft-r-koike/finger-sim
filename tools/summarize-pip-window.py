"""骨接触を含む中央索の局所立体で、切断面の運動と局所の層数またはペナルティ倍率の効果を分ける。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from math import log
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import curve, numerical_axis, trend
from fingersim.fem.pip.pressure import mean_pressure_effects, pressure_interval
from fingersim.fem.pip.study import plan

LIMITS = {
    "p95_MPa": (0.001, "pressure"),
    "load_N": (0.001, "normal"),
    "p1_force_N": (0.001, "contact"),
    "left_force_N": (0.001, "force"),
    "right_force_N": (0.001, "force"),
    "left_moment_N_mm": (0.01, "moment"),
    "right_moment_N_mm": (0.01, "moment"),
    "left_work_N_mm": (0.001, "work"),
    "right_work_N_mm": (0.001, "work"),
    "work_N_mm": (0.001, "work"),
    "mean_axial_MPa": (0.001, "stress"),
}
SPANS = ("short", "middle", "long")


def accepted(seq):
    marks = {(row["accepted"], row["violations"]) for row in seq}
    if len(marks) != 1:
        raise ValueError("単独検査の状態が姿勢で変化しています")
    value, violations = marks.pop()
    if value not in ("True", "False") or (value == "True") == bool(violations):
        raise ValueError("単独検査の状態と棄却理由が不一致です")
    return value == "True"


def load(paths, axis="layers"):
    cases = {
        c.key: c for suite in ("grading", "support", "thickness", "sections", "fitting") for c in plan(suite).values()
    }
    groups = defaultdict(list)
    hashes = {}
    for path in paths:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if "bone_parts" in r:
                    raise ValueError("骨の形状対照は通常の局所試験に混ぜられません")
                pid = r["parent"]
                if r["parent_xplt_sha256"] != hashes.setdefault(pid, r["parent_xplt_sha256"]):
                    raise ValueError("同じ親の一次出力が一致しません")
                c = cases[pid]
                if int(r["parent_layers"]) != c.layers or r["parent_spacing"] != c.layer_spacing:
                    raise ValueError("親の厚み方向の分割が登録と異なります")
                if axis == "penalty":
                    if (
                        float(r["parent_penalty"]) != c.penalty
                        or int(r["layers"]) != c.layers
                        or r["spacing"] != c.layer_spacing
                    ):
                        raise ValueError("親のペナルティ倍率・分割と異なる入力です")
                    value = float(r["penalty"])
                    if value not in (0.5, 1, 2, 4, 8):
                        raise ValueError("未知のペナルティ倍率です")
                else:
                    if "penalty" in r or c.penalty != 1:
                        raise ValueError("ペナルティ倍率を変更した試験は --axis penalty で別に比較してください")
                    value = int(r["layers"])
                groups[pid, r["span"], value, r["spacing"]].append(r)
    for (pid, span, _, _), seq in groups.items():
        c = cases[pid]
        accepted(seq)
        if span not in SPANS or len({(r["input_sha256"], r["xplt_sha256"]) for r in seq}) != 1:
            raise ValueError("切断面の位置または一次出力が不一致です")
        if (
            [int(r["step"]) for r in seq] != list(range(len(c.times)))
            or not np.array_equal(values(seq, "angle_deg"), c.angles)
            or not np.array_equal(values(seq, "time"), c.times)
        ):
            raise ValueError("切り出し試験の指定姿勢が重複または欠落しています")
        for step, r in enumerate(seq):
            phase = "preload" if step < c.preload else "flexion" if step <= c.angles.argmax() else "extension"
            if r["phase"] != phase:
                raise ValueError("切り出し試験の往復が不一致です")
        if (pid, span, getattr(c, axis), c.layer_spacing) not in groups:
            raise ValueError("親と同じ条件での再現試験が必要です")
    return cases, groups


def values(seq, key):
    if key.endswith(("_force_N", "_moment_N_mm")):
        pattern = key.replace("_N", "_{}_N")
        return np.column_stack([values(seq, pattern.format(k)) for k in "xyz"])
    return np.array([float(r[key]) if r[key] else np.nan for r in seq])


def curves(a, b, *, parent=False):
    samples = [(int(r["phase"] == "extension"), float(r["angle_deg"])) for r in a]
    if samples != [(int(r["phase"] == "extension"), float(r["angle_deg"])) for r in b]:
        raise ValueError("比較する姿勢に差があります")
    results = {}
    for key, (floor, group) in LIMITS.items():
        if parent and key not in ("p95_MPa", "load_N"):
            continue
        x = values(a, key)
        y = values(b, ("parent_" if parent else "") + key)
        if key != "p95_MPa" and not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("接触合力・切断端の反力・領域応力に非有限値があります")
        results[key] = curve(x, y, 0.05, floor, group, samples)
    return results


def replay(cases, groups, axis="layers"):
    for (pid, span, h, space), seq in groups.items():
        c = cases[pid]
        if (h, space) != (getattr(c, axis), c.layer_spacing):
            continue
        rows = seq[c.preload :]
        same = curves(rows, rows, parent=True)
        p95 = same["p95_MPa"]
        load_error = same["load_N"]["max_abs"]
        dx = np.max(values(seq, "max_field_error_mm"))
        yield dict(
            parent=pid,
            accepted=accepted(seq),
            span=span,
            **{"parent_" + axis: h},
            parent_spacing=space,
            field_mm=dx,
            load_error_N=load_error,
            p95_error_MPa=p95["max_abs"],
            p95_relative=p95["relative"],
            missing=p95["unmatched"],
            face_changes=sum(r["face_id"] != r["parent_face_id"] for r in rows),
            reproduced=bool(dx <= 1e-6 and load_error <= 0.001 and p95["max_abs"] <= 0.001 and not p95["unmatched"]),
        )


def compare(cases, groups, reproduced):
    """同じ親に対し局所の試験条件または切り出し長だけを変えたときの差。"""
    for a, b in combinations(sorted(groups, key=lambda k: (k[0], SPANS.index(k[1]), k[2], k[3])), 2):
        if a[0] != b[0] or a[3] != b[3] or ((a[1] == b[1]) == (a[2] == b[2])):
            continue
        c = cases[a[0]]
        result = curves(groups[a][c.preload :], groups[b][c.preload :])
        yield (
            a,
            b,
            dict(
                reproduced=reproduced[a[:2]] and reproduced[b[:2]],
                inputs_accepted=reproduced[a[:2]] and reproduced[b[:2]] and accepted(groups[a]) and accepted(groups[b]),
                curves=result,
            ),
        )


def differences(pairs, axis="layers"):
    for (a, b), result in pairs.items():
        for k, row in result["curves"].items():
            yield dict(
                parent=a[0],
                spacing=a[3],
                axis=axis if a[1] == b[1] else "span",
                start_span=a[1],
                end_span=b[1],
                **{"start_" + axis: a[2], "end_" + axis: b[2]},
                quantity=k,
                reproduced=result["reproduced"],
                inputs_accepted=result["inputs_accepted"],
                **{k: v for k, v in row.items() if k != "errors"},
            )


def trends(pairs, axis="layers"):
    for (a, b), left in pairs.items():
        if a[1] != b[1] or a[2] * 2 != b[2]:
            continue
        c = (*b[:2], b[2] * 2, b[3])
        if (b, c) not in pairs:
            continue
        right = pairs[b, c]
        for key in left["curves"]:
            test = trend(
                *[
                    dict(inputs_accepted=entry["inputs_accepted"], curves={key: entry["curves"][key]})
                    for entry in (left, right)
                ]
            )
            yield dict(
                parent=a[0],
                span=a[1],
                spacing=a[3],
                **{axis: f"{a[2]}/{b[2]}/{c[2]}"},
                quantity=key,
                first_relative=left["curves"][key].get("relative"),
                second_relative=right["curves"][key].get("relative"),
                ok=test["ok"],
            )


def load_change(a, b, ratio):
    """固定した端面運動で荷重・面積・分布を別々に比較する。非接触を圧力ゼロにしない。"""
    if ratio <= 1 or not np.isfinite(ratio):
        raise ValueError("局所条件の順序が不正です")
    fields = {}
    for label, row in (("first", a), ("second", b)):
        normal, area = float(row["load_N"]), float(row["area_mm2"])
        pressure = float(row["p95_MPa"]) if row["p95_MPa"] != "" else None
        if pressure is None:
            if normal or area or row["face_id"]:
                raise ValueError("非接触時の面積・荷重・面番号が不正です")
        elif not np.isfinite([normal, area, pressure]).all() or min(normal, area, pressure) <= 0 or not row["face_id"]:
            raise ValueError("接触時の面積・荷重・圧力・面番号が不正です")
        fields.update(
            {
                label + "_normal_N": normal,
                label + "_area_mm2": area,
                label + "_p95_MPa": pressure,
                label + "_face": row["face_id"],
            }
        )
    if fields["first_p95_MPa"] is None or fields["second_p95_MPa"] is None:
        return fields
    fields.update(mean_pressure_effects(fields))
    delta = fields["second_p95_MPa"] - fields["first_p95_MPa"]
    if not np.isclose(delta, sum(v for k, v in fields.items() if k.endswith("_effect_MPa")), atol=1e-12, rtol=1e-11):
        raise ValueError("荷重・面積・分布から求めた差が元の差と一致しません")
    fields["delta_MPa"] = delta
    for name in ("normal_N", "area_mm2", "p95_MPa"):
        fields[name + "_log_slope"] = log(fields["second_" + name] / fields["first_" + name]) / log(ratio)
    return fields


def load_rows(cases, groups, pairs, axis="layers"):
    for (a, b), result in pairs.items():
        if a[1] != b[1]:
            continue
        offset = cases[a[0]].preload
        for x, y in zip(groups[a][offset:], groups[b][offset:], strict=True):
            yield dict(
                parent=a[0],
                span=a[1],
                spacing=a[3],
                axis=axis,
                start=a[2],
                end=b[2],
                phase=x["phase"],
                angle_deg=x["angle_deg"],
                reproduced=result["reproduced"],
                inputs_accepted=result["inputs_accepted"],
                **load_change(x, y, b[2] / a[2]),
            )


def contributions(a, b, c, d, parent_a, parent_b):
    """行が両端変位 A/B、列が局所立体 A/B。両順序の平均と、元の差への閉合誤差。"""
    if not np.isfinite([a, b, c, d, parent_a, parent_b]).all():
        return {}
    local = ((b - a) + (d - c)) / 2
    cuts = ((c - a) + (d - b)) / 2
    reproduction = (parent_b - d) - (parent_a - a)
    delta = parent_b - parent_a
    if not np.isclose(delta, local + cuts + reproduction, rtol=1e-11, atol=1e-12):
        raise ValueError("局所解の寄与の和が元の差と一致しません")
    return dict(
        delta_MPa=delta,
        local_MPa=local,
        cuts_MPa=cuts,
        reproduction_MPa=reproduction,
        local_at_a_MPa=b - a,
        local_at_b_MPa=d - c,
        cuts_at_a_MPa=c - a,
        cuts_at_b_MPa=d - b,
    )


def split(cases, groups, reproduced, axis="layers"):
    by_span = defaultdict(set)
    for pid, span, *_ in groups:
        by_span[span].add(pid)
    for span, parents in by_span.items():
        for first, second in combinations(sorted(parents, key=lambda pid: (getattr(cases[pid], axis), pid)), 2):
            a, b = cases[first], cases[second]
            if numerical_axis(a, b) != ("solid_layers" if axis == "layers" else axis):
                continue
            entries = [(pid, span, getattr(c, axis), c.layer_spacing) for pid in (first, second) for c in (a, b)]
            if not all(key in groups for key in entries):
                continue
            rows = [groups[key][a.preload :] for key in entries]
            valid = all(accepted(groups[key]) for key in entries)
            parent = [values(seq, "parent_p95_MPa") for seq in rows]
            if not all(np.array_equal(parent[i], parent[i + 1], equal_nan=True) for i in (0, 2)):
                raise ValueError("同じ親の面圧履歴に差があります")
            controls = [values(seq, "p95_MPa") for seq in rows]
            peak = np.nanargmax(abs(parent[3] - parent[0]))
            for i, items in enumerate(zip(*rows, strict=True)):
                v = [seq[i] for seq in controls]
                if not np.isfinite(v + [parent[0][i], parent[3][i]]).any():
                    continue
                yield dict(
                    first=first,
                    second=second,
                    span=span,
                    **{"first_" + axis: getattr(a, axis), "second_" + axis: getattr(b, axis)},
                    spacing=a.layer_spacing,
                    phase=items[0]["phase"],
                    angle_deg=items[0]["angle_deg"],
                    at_peak=i == peak,
                    reproduced=reproduced[first, span] and reproduced[second, span],
                    inputs_accepted=valid and reproduced[first, span] and reproduced[second, span],
                    first_MPa=parent[0][i],
                    second_MPa=parent[3][i],
                    **{label + "_MPa": val for label, val in zip(("aa", "ab", "ba", "bb"), v, strict=True)},
                    **{label + "_face": r["face_id"] for label, r in zip(("aa", "ab", "ba", "bb"), items, strict=True)},
                    **contributions(*v, parent[0][i], parent[3][i]),
                )


def view_frame(row, maps):
    """表示用の各面から面圧と面積を再計算し、表の値を照合する。"""
    mesh = maps[row["xplt_sha256"]]
    cells = mesh["frames"][int(row["step"])]
    ids = [c[0] for c in cells]
    columns = mesh["columns"]
    left, right = int(row["first_column"]), int(row["last_column"])
    if ids != sorted(set(ids)) or any(
        not (1 <= j <= mesh["rows"] * columns and left <= (j - 1) % columns <= right) for j in ids
    ):
        raise ValueError("接触面番号の対応が不正です")
    if any(c[3] <= 0 or c[1] <= 0 or not np.isfinite(c).all() for c in cells):
        raise ValueError("接触面の面積または荷重の異常")
    data = pressure_interval([c[1] for c in cells], [c[2] for c in cells])
    if data is not None:
        if (
            ids[data["face_id"] - 1] != int(row["face_id"])
            or not np.isclose(data["p95_MPa"], float(row["p95_MPa"]), atol=1e-11, rtol=1e-11)
            or not np.isclose(data["area_mm2"], float(row["area_mm2"]), atol=1e-11, rtol=1e-11)
            or not np.isclose(data["normal_N"], float(row["load_N"]), atol=1e-11, rtol=1e-11)
        ):
            raise ValueError("主面ごとの出力と面圧履歴の不一致")
    elif row["face_id"] or row["p95_MPa"] or float(row["area_mm2"]) or float(row["load_N"]):
        raise ValueError("非接触時に面圧が定義されています")
    return dict(
        cells=cells,
        face=int(row["face_id"]) if cells else None,
        p=float(row["p95_MPa"]) if cells else None,
        load=float(row["load_N"]),
        area=float(row["area_mm2"]),
        work=float(row["work_N_mm"]),
        stress=float(row["mean_axial_MPa"]),
    )


def viewer(cases, groups, reproduced, paths, axis="layers"):
    maps, pairs, fields = {}, [], {}
    for path in paths:
        for key, value in json.loads(path.read_text()).items():
            if key in maps:
                raise ValueError("局所立体の面圧地図が重複しています")
            maps[key] = value
    seen = set()
    for key, seq in groups.items():
        sha = seq[0]["xplt_sha256"]
        mesh = maps[sha]
        if len(mesh["frames"]) != len(seq):
            raise ValueError("主面出力の時刻が不足しています")
        fields[key] = sha
        seen.add(sha)
    if seen != set(maps):
        raise ValueError("局所立体の出力と面圧地図が一致しません")
    locations = defaultdict(list)
    for r in split(cases, groups, reproduced, axis):
        a, b, span = r["first"], r["second"], r["span"]
        if not r["reproduced"] or r["first_" + axis] * 2 != r["second_" + axis]:
            continue
        locations[a, b, span].append(r)
    results, scans = {}, []
    by_parent = defaultdict(list)
    for key, seq in groups.items():
        pid, span, _, spacing = key
        sha = fields[key]
        results[sha] = [view_frame(row, maps) for row in seq[cases[pid].preload :]]
        by_parent[pid, span, spacing].append(key)
    for (pid, span, spacing), keys in by_parent.items():
        if len(keys) < 2 or not reproduced[pid, span]:
            continue
        c = cases[pid]
        seq = groups[keys[0]][c.preload :]
        scans.append(
            dict(
                parent=pid,
                axis=axis,
                baseline=getattr(c, axis),
                span=span,
                level=c.level,
                layers=c.layers,
                spacing=spacing,
                mount=c.central_mount,
                support=c.support_layers,
                modulus=c.support_modulus,
                poses=[[row["phase"], float(row["angle_deg"])] for row in seq],
                trials=[
                    dict(
                        value=k[2],
                        id=fields[k],
                        upper=float(groups[k][0]["normal_upper_mm"]),
                        violations=groups[k][0]["violations"],
                    )
                    for k in sorted(keys)
                ],
            )
        )
    for (a, b, span), seq in locations.items():
        ca, cb = cases[a], cases[b]
        ids = [(pid, span, getattr(c, axis), c.layer_spacing) for pid in (a, b) for c in (ca, cb)]
        peak = next(r for r in seq if r["at_peak"])
        case = groups[ids[0]][ca.preload :]
        frame = next(
            j for j, row in enumerate(case) if row["phase"] == peak["phase"] and row["angle_deg"] == peak["angle_deg"]
        )
        if any(len(results[fields[k]]) != len(case) for k in ids):
            raise ValueError("局所立体の姿勢の不一致")
        pairs.append(
            dict(
                parents=[a, b],
                layers=[ca.layers, cb.layers],
                **({"penalty": [ca.penalty, cb.penalty]} if axis == "penalty" else {}),
                spacing=ca.layer_spacing,
                mount=ca.central_mount,
                support=ca.support_layers,
                modulus=ca.support_modulus,
                span=span,
                level=ca.level,
                first=int(case[0]["first_column"]),
                last=int(case[0]["last_column"]),
                columns=maps[fields[ids[0]]]["columns"],
                rows=maps[fields[ids[0]]]["rows"],
                subjects=[fields[k] for k in ids],
                violations=[groups[k][0]["violations"] for k in ids],
                peak=frame,
                relative=abs(peak["delta_MPa"]) / np.nanmax(values(groups[ids[3]][ca.preload :], "parent_p95_MPa")),
                poses=[
                    dict(
                        phase=row["phase"],
                        angle_deg=float(row["angle_deg"]),
                        parents=[float(v) if v else None for v in (row["parent_p95_MPa"], other["parent_p95_MPa"])],
                    )
                    for row, other in zip(case, groups[ids[3]][ca.preload :], strict=True)
                ],
            )
        )
    if not scans and not pairs:
        raise ValueError("表示するには、同じ端面運動で局所条件を変えた 2 試行以上が必要です")
    return dict(pairs=pairs, results=results, scans=scans)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--faces", type=Path, nargs="+", help="局所立体の面ごとの照合・表示用出力")
    parser.add_argument("--axis", choices=("layers", "penalty"), default="layers")
    args = parser.parse_args()
    cases, groups = load(args.files, args.axis)
    checks = list(replay(cases, groups, args.axis))
    reproduced = {(r["parent"], r["span"]): r["accepted"] and r["reproduced"] for r in checks}
    pairs = {(a, b): row for a, b, row in compare(cases, groups, reproduced)}
    args.out.mkdir(parents=True, exist_ok=False)
    for name, output in [
        ("replay", checks),
        ("differences", differences(pairs, args.axis)),
        ("trends", trends(pairs, args.axis)),
        ("load", load_rows(cases, groups, pairs, args.axis)),
        ("split", split(cases, groups, reproduced, args.axis)),
    ]:
        rows = list(output)
        if rows:
            with (args.out / f"window-{name}.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    if args.faces:
        data = viewer(cases, groups, reproduced, args.faces, args.axis)
        with (args.out / "window.json").open("x") as stream:
            json.dump(data, stream, separators=(",", ":"), allow_nan=False)
    if not reproduced or not all(reproduced.values()) or not all(accepted(seq) for seq in groups.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
