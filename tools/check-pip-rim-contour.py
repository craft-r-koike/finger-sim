"""支持層の厚さ分割を固定し、壁の折れ線と曲線を標本化し直した場合を比較する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, pressure_split, rim_depth

here = Path(__file__).parent
depth = runpy.run_path(str(here / "check-pip-rim-depth.py"))
layers = depth["layers"]
jump, path, io = layers["jump"], layers["path"], layers["io"]


def same_grid(base, old, new):
    for name in ("grid", "mount", "columns", "row_coordinates", "z_mount", "z_tendon", "movable", "cut", "bottom"):
        if not np.array_equal(getattr(old, name), getattr(new, name)):
            raise ValueError("再標本化した格子の不一致 " + name)
    same = np.searchsorted(old.z_mount, base.z_mount)
    if not np.array_equal(old.z_mount[same], base.z_mount):
        raise ValueError("元の分割位置が含まれていません")
    delta = new.X - old.X
    if np.any(delta[old.grid]) or np.any(delta[old.mount[same]]) or np.any(delta[old.mount[:, :, old.old_bond[1] :]]):
        raise ValueError("元の支持層、中央索または他の列が変わっています")
    if old.profile != new.profile or old.laws != new.laws:
        raise ValueError("材料の条件が一致しません")
    for g, h in zip(old.blocks, new.blocks, strict=True):
        if not np.array_equal(g.axis, h.axis) or (g.rule, g.grade, g.compression, g.distortion) != (
            h.rule,
            h.grade,
            h.compression,
            h.distortion,
        ):
            raise ValueError("材料軸、等容・体積特性または積分則が異なります")
        if (g.transition is None) != (h.transition is None):
            raise ValueError("材料の移行が異なります")
        if g.transition is not None:
            a, b = g.transition, h.transition
            if not np.array_equal(a.axis, b.axis) or (a.matrix_depth, a.fiber_depth) != (b.matrix_depth, b.fiber_depth):
                raise ValueError("線維方向または材料の移行範囲が変わりました")
    shift = np.linalg.norm(delta, axis=-1)
    if not np.isfinite(shift).all() or not shift.max() > 0:
        raise ValueError("壁面の変更量が不正です")
    a, b = (m.blocks[1] for m in (old, new))
    return dict(
        maximum_mm=float(shift.max()),
        nodes=int((shift > 0).sum()),
        first_volume_mm3=float(a.volume.sum()),
        second_volume_mm3=float(b.volume.sum()),
        first_normalization=getattr(a.transition, "normalization", None),
        second_normalization=getattr(b.transition, "normalization", None),
    )


def crossover(models, fields, peaks):
    locations = [rim_depth.site(m, s) for m, s in zip(models, peaks, strict=True)]
    cube = np.empty((2, 2, 2))
    rows = []
    for i, j, k in np.ndindex(cube.shape):
        q, side = locations[k]
        d = rim_depth.field(models[i], fields[j], q, side)
        p = peaks[k]
        if (
            d["element"] != p["element"]
            or not d["J"] > 0
            or (i == k and not np.allclose(d["reference_mm"], p["reference_mm"], atol=1.0e-10, rtol=1.0e-10))
            or (j == k and not np.allclose(d["current_mm"], p["current_mm"], atol=1.0e-10, rtol=1.0e-10))
            or (
                i == j == k
                and not all(
                    np.isclose(d[lbl], p[lbl], rtol=1.0e-8, atol=1.0e-8)
                    for lbl in ("J", "shear_MPa", "axial_MPa", "energy_MPa")
                )
            )
        ):
            raise ValueError("基準配置、平衡位置または局所応答の不一致です")
        cube[i, j, k] = d["shear_MPa"]
        rows.append(
            dict(
                reference=i,
                current=j,
                station=k,
                element=d["element"],
                s=q[0],
                width=q[1],
                depth=q[2],
                J=d["J"],
                min_stretch=d["stretches"][-1],
                max_stretch=d["stretches"][0],
                axial_MPa=d["axial_MPa"],
                shear_MPa=d["shear_MPa"],
                energy_MPa=d["energy_MPa"],
            )
        )
    stats = pressure_split.path_statistics(cube, ("reference", "current", "position"))
    terms = stats["all_terms"]
    if not np.isclose(
        sum(terms[label + "_MPa"] for label in ("reference", "current", "position")),
        peaks[1]["shear_MPa"] - peaks[0]["shear_MPa"],
        rtol=1.0e-7,
        atol=1.0e-7,
    ):
        raise ValueError("最大点と変形を入れ替えた内訳の不一致です")
    return rows, terms


def run(a):
    base, h, opts, _, _, _, cfg, frames, study = jump["history"](a, with_study=True)
    origins = {i: (row, x) for i, _, _, row, x, _ in frames}
    del h, frames
    source = worker.digest(a.history / "diagnostic.json")
    head, src = layers["match"](a.depth, source, cfg, origins)
    i = head["step"]
    settings, old, _, plan = layers["reconstruct"](a.depth, study, base, head, origins[i][1])
    if not settings["shape_depth"] or settings["shape_depth"] != settings["tip_depth"]:
        raise ValueError("親で壁形状が固定されていません")
    x, p, before = layers["verify"](a.depth / "fine", head["fine"], src, study, old, plan, opts, False)
    new = io["Contact"](study.parent, **(settings | dict(shape_depth=0)))
    check = same_grid(base, old, new)
    print("shape", check, flush=True)
    opt = opts | dict(layers=len(new.mount) - 1)
    kw = dict(opt)
    kw.pop("audit")
    h = fold.wall_contacts(new.X, new.grid, new.mount, **kw)
    info = dict(
        src,
        source=worker.digest(a.depth / "diagnostic.json"),
        history=source,
        change=check,
        resampled_shape_depth=0,
        seed_mode=a.seed,
    )
    # 深さ試行の予測法と、この形状比較で使う予測法を区別する。
    if "predict_separation" in info:
        info["depth_predict_separation"] = info.pop("predict_separation")
    if "energy_predictor" in info:
        info["depth_energy_predictor"] = info.pop("energy_predictor")
    if a.energy_predictor:
        info["energy_predictor"] = a.energy_predictor
    if a.predict_separation:
        info["predict_separation"] = True
    a.out.mkdir(parents=True)
    jobs.save(a.out / "input.json", info)
    if a.seed == "loaded":
        root = a.depth / "fine"
        state = f"state-{i:03}.npz"
        files = json.loads((root / "diagnostic.json").read_text())["files"]
        _, mu, _ = path["saved"](root / state, files[state], new.X, len(h.ids))
    else:
        mu = np.zeros(len(h.ids))
    sig = depth["details"](study, new, h, opt, plan, x, mu, info, a.out / "resampled", a.verbose)
    del h
    y, q, after = layers["verify"](a.out / "resampled", sig, info, study, new, plan, opts, False)
    rows, terms = crossover((old, new), (x, y), (p, q))
    io["write"](a.out / "stations.csv", rows)
    io["write"](
        a.out / "summary.csv",
        [
            dict(
                step=i,
                angle_deg=head["origin"]["angle"],
                material=cfg["material"],
                factor=head["factor"],
                bone_count=rim_depth.counts(head)[0],
                tendon_count=rim_depth.counts(head)[1],
                boundary=head["boundary"],
                **check,
                **{"fixed_" + k: v for k, v in before.items()},
                **{"sampled_" + k: v for k, v in after.items()},
                delta_MPa=after["peak_MPa"] - before["peak_MPa"],
                shift_mm=np.linalg.norm(y - x, axis=1).max(),
                **terms,
            )
        ],
    )
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            **info,
            resampled=sig,
            files={name: worker.digest(a.out / name) for name in ("summary.csv", "stations.csv")},
        ),
    )
    print("checked", i, p["shear_MPa"], q["shear_MPa"], terms, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("study", type=Path)
    p.add_argument("--case", nargs=3, action="append", metavar=("BASE", "WALL", "VERIFIED"), type=Path, required=True)
    p.add_argument("--history", type=Path, required=True)
    p.add_argument("--depth", type=Path, required=True)
    p.add_argument("--seed", choices=("loaded", "free"), default="loaded")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--energy-predictor",
        choices=("delayed", "initial"),
        help="予測限定で保存エネルギーも使う。delayed は縮小を繰り返してから、initial は最初から",
    )
    p.add_argument("--predict-separation", action="store_true", help="壁を採り直した側の予測だけで四辺形の分離を調べる")
    p.add_argument("--verbose", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
