"""共通区画で支持層の等容係数だけを替え、直接の応力変化と釣り合いの移動を検査する。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, junction, pressure_split, rim_subcells

fibers = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-fibers.py")))
common = fibers["common"]
solver, io = common["solver"], common["contact"]


def models(study, original, params, distortion):
    settings = dict(params["settings"])
    previous = settings["distortion"]
    if previous != 0.25 or distortion == previous or distortion not in junction.DISTORTION:
        raise ValueError("基準の等容係数 0.25 と異なる比較先が必要です")
    settings.pop("step")
    settings.pop("first_column")
    central, support = study.head["rules"]
    settings.update(rule=support, tendon_rule=central)
    pair = []
    for v in (previous, distortion):
        m = io["Contact"](study.parent, **(settings | {"distortion": v}))
        solver["same_grid"](original, m)
        if m.blocks[1].distortion != v or m.blocks[1].compression != original.blocks[1].compression:
            raise ValueError("圧縮と等容抵抗の設定を確認してください")
        pair.append(m)
    return pair


def effects(cube):
    a = np.asarray(cube, float)
    if a.shape != (2, 2, 2) or not np.isfinite(a).all() or np.min(a) < 0:
        raise ValueError("2種類の材料・変形・評価点が必要です")
    terms = pressure_split.path_terms(a, ("coefficient", "motion", "station"))
    delta = a[1, 1, 1] - a[0, 0, 0]
    if not np.isclose(
        delta, sum(terms[k + "_MPa"] for k in ("coefficient", "motion", "station")), atol=1e-10, rtol=1e-10
    ):
        raise ValueError("等容係数を変更したときの差の内訳が不一致です")
    return dict(
        first_MPa=a[0, 0, 0],
        second_MPa=a[1, 1, 1],
        change_MPa=delta,
        direct_at_old_MPa=a[1, 0, 0] - a[0, 0, 0],
        motion_at_old_MPa=a[1, 1, 0] - a[1, 0, 0],
        shift_at_new_MPa=a[1, 1, 1] - a[1, 1, 0],
        **terms,
    )


def stations(pair, fields, points):
    data = [common["evaluate"](m, fields, points) for m in pair]
    cube = np.empty((2, 2, 2))
    rows = []
    for law, field, k in np.ndindex(cube.shape):
        value = data[law][field][k]
        point = points[k]
        if (
            value["reference_mm"] != point["reference_mm"]
            or value["current_mm"] != data[0][field][k]["current_mm"]
            or value["J"] != data[0][field][k]["J"]
            or (law == field == k and value != point)
        ):
            raise ValueError("評価点の変形または基準応力を復元できません")
        v = pair[law].blocks[1].distortion
        cube[law, field, k] = value["shear_MPa"]
        rows.append(
            dict(
                law=v,
                motion=pair[field].blocks[1].distortion,
                station=pair[k].blocks[1].distortion,
                **{a: b for a, b in value.items() if not isinstance(b, list)},
            )
        )
    return rows, effects(cube)


def run(a):
    study = fibers["inputs"](a)
    index = common["names"].index(a.material)
    original, x, mu, params = fibers["motion"](study, index)
    pair = models(study, original, params, a.distortion)
    del original
    old, m = pair
    i = params["settings"]["step"]
    options = dict(params["parameters"])
    audit = options.pop("audit")
    h = fold.RimEdges(m.X, m.grid, m.mount, **options)
    source = m.interpolate(study.parent[5][i])
    rules = study.head["rules"]
    origin = a.study / a.material
    (record,) = io["read"](origin / "responses.csv")
    first, p = common["bounds"]["audit"](old, h, x, mu, source, i, record, rules, 1e-4, study.plan)
    if p != study.points[index]:
        raise ValueError("基準解の全域最大位置と応力の再計算が一致しません")
    for key in first:
        if key not in ("central", "support"):
            common["bounds"]["verify"](study.ranges[index], {key: first[key]})
    active = rim_subcells.expanded(m, study.plan)
    initial = fold.errors(active.evaluate(x, tangent=False), h, mu)
    print("initial", initial, flush=True)
    state, nu, log = fold._stage(
        active,
        h,
        x.copy(),
        mu.copy(),
        32,
        a.verbose,
        True,
        True,
        provisional=False,
        free_stations=True,
        follow_edges=True,
    )
    del active
    y = state.x
    steps = len(log)
    measured = solver["fixed_samples"](m, state, study.plan)
    row, contacts, witness, bad = solver["inspect"](
        study.parent, i, m, y, nu, h, state, steps, x, options | {"audit": audit}
    )
    row.update(measured)
    if bad:
        raise ValueError(f"再平衡後の検査を通過していません {bad}")
    second, q = common["bounds"]["audit"](m, h, y, nu, source, i, row, rules, 1e-4, study.plan)
    values, contrast = stations(pair, (x, y), (p, q))
    bounds = [dict(distortion=t.blocks[1].distortion, **v) for t, v in zip(pair, (first, second), strict=True)]
    dst = a.out
    dst.mkdir(parents=True)
    for name, rows in [
        ("bounds", bounds),
        ("effects", [contrast]),
        ("stations", values),
        ("responses", [row]),
        ("contacts", contacts),
        ("witnesses", witness),
    ]:
        io["write"](dst / (name + ".csv"), rows)
    np.save(dst / "positions.npy", y, allow_pickle=False)
    np.save(dst / "multipliers.npy", nu, allow_pickle=False)
    files = {f.name: worker.digest(f) for f in dst.iterdir()}
    jobs.save(
        dst / "diagnostic.json",
        dict(
            diagnostic_only=True,
            source=worker.digest(study.source),
            material=a.material,
            distortion=a.distortion,
            partition=study.signature,
            rules=rules,
            steps=steps,
            initial=initial,
            violations=bad,
            files=files,
            max_displacement_mm=float(np.linalg.norm(y - x, axis=1).max()),
            max_multiplier_N=float(np.max(abs(nu - mu), initial=0)),
            witnesses=[p, q],
        ),
    )
    print(
        "final",
        steps,
        p["shear_MPa"],
        q["shear_MPa"],
        contrast["direct_at_old_MPa"],
        contrast["motion_at_old_MPa"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", action="append", nargs=3, metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--material", choices=common["names"], required=True)
    p.add_argument("--distortion", type=float, choices=[v for v in junction.DISTORTION if v != 0.25], required=True)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    if len(a.case) != 4 or a.out.exists():
        p.error("共通区画に対応する4組と新しい出力先が必要です")
    run(a)


if __name__ == "__main__":
    main()
