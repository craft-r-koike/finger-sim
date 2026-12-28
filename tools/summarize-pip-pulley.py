"""同じ FDP 運動で解き直した A3 と、同じ A3 に与える腱の運動を替えた結果を区別する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.comparison import curve, numerical_axis
from fingersim.fem.pip.mechanics import pulley_lengths
from fingersim.fem.solid import Solid

api = runpy.run_path(str(Path(__file__).with_name("check-pip-pulley.py")))
SETTING = ("width", "length", "depth", "scale", "order", "stride_width", "stride_length")
PROPERTIES = (
    "p95_MPa",
    "grouped_p95_MPa",
    "area_mm2",
    "effective_area_mm2",
    "load_N",
    "a3_strain",
    "a3_inside_strain",
    "a3_outside_strain",
    "a3_extension_mm",
    "a3_proximal_edge_strain",
    "a3_distal_edge_strain",
    "elastic_N_mm",
    "shear_N",
    "cumulative_loss_N_mm",
)


def values(data, k):
    return np.array([np.nan if r[k] in ("", None) else float(r[k]) for r in data])


def check(x, y, key):
    if np.shape(x) != np.shape(y) or not np.allclose(x, y, atol=1e-11, rtol=1e-11, equal_nan=True):
        raise ValueError(f"記録の不一致 {key}")


def properties(raw, indices):
    """一度元の主面に戻し、距離や角度によって P95 の値を補間しない。"""
    if (
        raw.ndim != 2
        or raw.shape[1] != 7
        or len(indices) != len(raw)
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or np.any(raw[raw[:, 0] == 0])
    ):
        raise ValueError("面の記録に非有限値、負値または非接触面の正の荷重があります")
    A, F, g, W, Q, S, D = raw.T
    b = [np.bincount(indices, weights=v) for v in (A, F)]
    return dict(
        **api["pressure"](A, F),
        **{"grouped_" + k: v for k, v in api["pressure"](*b).items()},
        effective_area_mm2=F.sum() ** 2 / Q.sum() if Q.sum() else 0,
        shear_N=S.sum(),
        loss_N_mm=D.sum(),
        max_solver_gap_mm=g.max(),
        penalty_N_mm=W.sum(),
    )


def settings(header):
    return {k: header[k] for k in SETTING}


@dataclass
class Trace:
    name: str
    header: dict
    audit: dict
    data: dict
    fields: dict
    info: dict
    points: list


def load(path, model):
    h = json.loads((path / "input.json").read_text())
    a = json.loads((path / "audit.json").read_text())
    with (path / "pulley.csv").open() as f:
        table = list(csv.DictReader(f))
    d = model.d
    c = d.case
    if (
        h["key"] != c.key
        or h["parent_xplt"] != model.info["files"]["solve.xplt"]
        or h["parent_input"] != model.input_digest
    ):
        raise ValueError("親の入力または一次出力に不一致があります")
    if not a["cycle"] or not table or h["steps"] != list(range(len(d.times))) or len(table) != len(d.times):
        raise ValueError("往復全体の記録が必要です")
    ix = d.base_indices[c.preload :]
    check(values(table, "time_s"), d.times, "time")
    check(values(table, "angle_deg"), d.angles, "angle")
    if [j for j, r in enumerate(table) if r["prescribed"] == "True"] != list(d.base_indices) or any(
        r["phase"] != api["classify"](d, i) or int(r["index"]) != i for i, r in enumerate(table)
    ):
        raise ValueError("屈伸の時刻または方向が異なります")
    xyz, drive, raw = [
        np.load(path / (n + ".npy"), mmap_mode="r", allow_pickle=False) for n in ("a3", "fdp", "surface")
    ]
    factors = (h["depth"], h["width"], h["length"])
    s = d.sheets["a3"]
    X = api["refine"](s.reference, factors)
    check(xyz[0], X, "A3 reference")
    ids, Y = api["driving_grid"](d.sheets["fdp"], c, h["stride_width"], h["stride_length"])
    check(drive[0], Y, "FDP reference")
    if len(xyz) != len(table) or len(drive) != len(xyz) or len(raw) != len(xyz):
        raise ValueError("記録した状態の数が一致しません")
    n, m = np.subtract(s.nodes.shape[1:], 1)
    index = np.arange(n * m).reshape(n, m).repeat(h["width"], 0).repeat(h["length"], 1).ravel()
    control = settings(h) == dict(
        width=1, length=1, depth=1, scale=1, order=c.section_order, stride_width=1, stride_length=1
    )
    if h["control"] != control:
        raise ValueError("親と同じ条件であるかの指定が一致しません")
    u = model.f["displacement", 0]
    check(
        xyz[:, :, [0, -1], :],
        np.array([api["refine"](s.reference + v[s.nodes - 1], factors)[:, [0, -1], :] for v in u]),
        "固定端",
    )
    for i, r in enumerate(table):
        check(drive[i], Y + u[i, ids], "FDP")
        check(
            float(r["max_nodal_change_mm"]),
            abs(xyz[i] - api["refine"](s.reference + u[i, s.nodes - 1], factors)).max(),
            "A3",
        )
        A, F = model.calc("fdp_a3", i, 0).T[:2]
        for k, value in api["pressure"](A, F).items():
            check(values([r], "whole_" + k)[0], value if value is not None else np.nan, "whole_" + k)
        for k, value in properties(raw[i], index).items():
            check(values([r], k)[0], value if value is not None else np.nan, k)
    if bool(a["violations"]) == a["local_checks_ok"]:
        raise ValueError("局所検査の判定と理由の不一致")
    work_fields = (
        "support_step_N_mm",
        "fdp_step_N_mm",
        "inertia_step_N_mm",
        "contact_step_N_mm",
        "loss_N_mm",
        "kinetic_N_mm",
        "elastic_N_mm",
    )
    work = api["work"]([{k: float(r[k]) for k in work_fields} for r in table])
    if work != a["work"]:
        raise ValueError("仕事の収支が一致しません")
    body = Solid(xyz, None)
    records = {}
    pulley_lengths(records, body, body.mid)
    records["cumulative_loss_N_mm"] = values(table, "loss_N_mm").cumsum()
    for k in (
        *PROPERTIES,
        "whole_p95_MPa",
        "whole_area_mm2",
        "whole_load_N",
        "face_id",
        "whole_face_id",
        "grouped_face_id",
    ):
        if k not in records:
            records[k] = values(table, k)
    info = dict(
        trial=path.name,
        key=c.key,
        **settings(h),
        control=control,
        valid=a["local_checks_ok"],
        violations=" ".join(a["violations"]),
        steps=len(table),
        work_fraction=work["peak_work_fraction"],
        max_penetration_mm=values(table, "normal_upper_mm").max(),
        min_lower_J=values(table, "min_lower_J").min(),
        face_changes=int(
            np.count_nonzero(~np.isclose(records["whole_face_id"], records["grouped_face_id"], equal_nan=True))
        ),
        parent_xplt=h["parent_xplt"],
        parent_input=h["parent_input"],
    )
    for k in (
        "max_nodal_change_mm",
        "max_face_load_change_N",
        "max_area_change_mm2",
        "support_change_N",
        "support_moment_change_N_mm",
        "solver_residual_N",
        "force_residual_N",
        "moment_residual_N_mm",
    ):
        info[k] = values(table, k).max()
    for k in ("p95_MPa", "load_N", "area_mm2"):
        ds = abs(records[k] - records["whole_" + k])
        info["max_change_" + k] = np.nanmax(ds) if np.isfinite(ds).any() else None
    for filename in ("input.json", "pulley.csv", "audit.json", "fdp.npy", "a3.npy", "surface.npy"):
        info[filename + "_sha256"] = worker.digest(path / filename)
    points = [(int(i > c.angles.argmax()), float(c.angles[i])) for i in range(c.preload, len(c.angles))]
    return Trace(
        path.name,
        h,
        a,
        {k: v[ix] for k, v in records.items()},
        dict(times=d.times, angles=d.angles, case=c),
        info,
        points,
    )


def differences(a, b):
    if a.points != b.points:
        raise ValueError("同じ屈曲・伸展姿勢が必要です")
    for k in PROPERTIES:
        group = "pressure" if k.endswith("p95_MPa") else "diagnostic"
        # 非接触時は圧力を未定義にし、片側だけの接触を別に数える。
        r = curve(a.data[k], b.data[k], 0, 0, group, a.points)
        for drop in ("ok", "limit", "group", "errors"):
            r.pop(drop, None)
        yield dict(first=a.name, second=b.name, metric=k, both_valid=a.info["valid"] and b.info["valid"], **r)


def exchange(first, second, restricted):
    """FDP の初期面は不変。細分による追加節点だけを取り除き、A3 の運動を再び解く。"""
    c, d = first.fields["case"], second.fields["case"]
    axis = numerical_axis(c, d)
    if axis not in ("fdp_width_factor", "fdp_length_factor") or getattr(c, axis) >= getattr(d, axis):
        raise ValueError("FDP の一方向だけを細分した組が必要です")
    key = "stride_width" if axis == "fdp_width_factor" else "stride_length"
    if (
        not first.info["control"]
        or not second.info["control"]
        or restricted.header["parent_xplt"] != second.header["parent_xplt"]
        or settings(restricted.header) != (settings(second.header) | {key: getattr(d, axis) // getattr(c, axis)})
        or first.points != second.points
        or first.points != restricted.points
    ):
        raise ValueError("FDP の共通節点を使った再計算が一致しません")
    same = np.array_equal(first.fields["times"], second.fields["times"])
    for k in PROPERTIES:
        a, b, t = (r.data[k] for r in (first, second, restricted))
        if k in ("load_N", "area_mm2", "p95_MPa"):
            left, right = (r.data["whole_" + k] for r in (first, second))
        else:
            left, right = a, b
        valid = np.isfinite([a, b, t, left, right]).all(axis=0)
        if not valid.any():
            continue
        peak = int(np.argmax(np.where(valid, abs(right - left), -1.0)))
        for i in np.flatnonzero(valid):
            phase, angle = first.points[i]
            change = right[i] - left[i]
            old = t[i] - a[i]
            extra = b[i] - t[i]
            error = (right[i] - b[i]) - (left[i] - a[i])
            check(old + extra + error, change, k)
            yield dict(
                first=first.name,
                second=second.name,
                reduced=restricted.name,
                axis=axis,
                all_valid=all(r.info["valid"] for r in (first, second, restricted)),
                same_times=same,
                metric=k,
                whole=k in ("load_N", "area_mm2", "p95_MPa"),
                phase="extension" if phase else "flexion",
                angle_deg=angle,
                largest=i == peak,
                common_samples=int(valid.sum()),
                first_value=left[i],
                second_value=right[i],
                first_local=a[i],
                common_only=t[i],
                second_local=b[i],
                change=change,
                common_motion=old,
                added_motion=extra,
                reproduction=error,
            )


def save(file, rows):
    if rows:
        with file.open("x", newline="") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--exchange", nargs=3, action="append", metavar=("元", "細分", "共通のみ"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tests = {}
    parents = {}
    for path in args.parents:
        inp = worker.digest(path / "input/model.feb")
        if inp in parents:
            raise ValueError("親の重複")
        parents[inp] = path
    for inp, parent in parents.items():
        paths = [v for v in args.paths if json.loads((v / "input.json").read_text())["parent_input"] == inp]
        if not paths:
            raise ValueError("親に対応する局所試験がありません")
        model = api["quad"]["Frozen"](parent)
        model.input_digest = inp
        for path in paths:
            if path.name in tests:
                raise ValueError("局所試験名の重複")
            tests[path.name] = load(path, model)
            print(path.name, tests[path.name].info["valid"], flush=True)
        del model
    if len(tests) != len(args.paths):
        raise ValueError("対応する親の一次出力がありません")
    curves = []
    history = []
    for a, b in combinations(tests.values(), 2):
        if a.points != b.points:
            continue
        if a.header["parent_xplt"] == b.header["parent_xplt"]:
            diff = [k for k in SETTING if a.header[k] != b.header[k]]
            if len(diff) != 1:
                continue
            if a.header[diff[0]] > b.header[diff[0]]:
                a, b = b, a
            axis = diff[0]
        else:
            if not (a.info["control"] and b.info["control"]):
                continue
            axis = numerical_axis(a.fields["case"], b.fields["case"])
            if not axis:
                continue
            if getattr(a.fields["case"], axis) > getattr(b.fields["case"], axis):
                a, b = b, a
        curves.extend(dict(axis=axis, **r) for r in differences(a, b))
    for t in tests.values():
        for i, (phase, angle) in enumerate(t.points):
            history.append(
                dict(
                    trial=t.name,
                    phase="extension" if phase else "flexion",
                    angle_deg=angle,
                    **{k: float(v[i]) if np.isfinite(v[i]) else None for k, v in t.data.items()},
                )
            )
    contributions = [r for names in (args.exchange or []) for r in exchange(*(tests[name] for name in names))]
    args.out.mkdir(parents=True)
    for k, data in (
        ("trials", [r.info for r in tests.values()]),
        ("curves", curves),
        ("history", history),
        ("exchange", contributions),
    ):
        save(args.out / f"pulley-{k}.csv", data)
    print(
        len(tests), "experiments", len(history), "positions", len(curves), "curves", len(contributions), "contributions"
    )


if __name__ == "__main__":
    main()
