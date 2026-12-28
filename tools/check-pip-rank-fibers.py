"""中央索の層分割で材料線の向きが替わる効果を、同じ骨・端面運動・接触係数で確認する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.pressure import check_surface_axis

rt = runpy.run_path(str(Path(__file__).with_name("check-pip-rank-transfer.py")))
strip, window = rt["strip"], rt["window"]
MODES = ("edge", "parent", "middle", "depth", "material")


def directions(reference, mode):
    """HEX8 の長手の材料線。初期位置の差を補間してから単位ベクトルにする。"""
    if reference.ndim != 3 or reference.shape[1:] != (8, 3) or mode not in MODES or mode == "parent":
        raise ValueError("材料線の端点または軸の指定が不正です")
    d = reference[:, [1, 2, 5, 6]] - reference[:, [0, 3, 4, 7]]
    if mode == "edge":
        v = d[:, 0]
    elif mode == "middle":
        v = (d[:, 0] + d[:, 2]) / 2
    else:
        # 厚さだけなら従来と同じ幅方向の辺。material は幅も各積分点に合わせる。
        u, t = (0.5 + 0.5 * CORNERS[:, 1:] / np.sqrt(3)).T
        if mode == "depth":
            u = np.zeros_like(u)
        weight = np.stack(((1 - u) * (1 - t), u * (1 - t), (1 - u) * t, u * t), axis=1)
        v = weight @ d
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or np.min(length) <= 1e-12:
        raise ValueError("初期状態で長手の材料線が退化しています")
    return np.ascontiguousarray(v / length)


def verify(root, refs):
    """親の検算データと独立な8通りの平衡試験を照合する。"""
    head = json.loads((root / "diagnostic.json").read_text())
    config = json.loads((root / "input.json").read_text())
    n = len(config["steps"])
    expected = {"input.json", "parents.csv", "states.csv", "effects.csv"} | {
        f"state-{i:03}-{k}.npy" for i in config["steps"] for k in range(8)
    }
    if (
        not n
        or head["diagnostic_only"] is not True
        or head["violations"]
        or head["states"] != 8 * n
        or config["factors"] != list(rt["FACTORS"])
        or config["parents"] != [v.source for v in refs]
        or config["axis"] != "solid_layers"
        or config["order"] != 4
        or strip["locate"](refs[0].case, config["poses"]) != config["steps"]
        or set(head["files"]) != expected
        or any(worker.digest(root / k) != v for k, v in head["files"].items())
    ):
        raise ValueError("平衡試験と親の資料が一致しません")
    with (root / "states.csv").open() as f:
        rows = list(csv.DictReader(f))
    states = {(int(v["step"]), int(v["mask"])): v for v in rows}
    if len(rows) != 8 * n or set(states) != {(i, k) for i in config["steps"] for k in range(8)}:
        raise ValueError("姿勢・条件の不足または重複があります")
    return config, states


def inherit(coarse, fine):
    """細分後の子の番号でなく、元の要素に付いた材料軸をそのまま参照する。"""
    layers = coarse.grid.shape[0] - 1
    n = fine.grid.shape[0] - 1
    if n % layers or not np.array_equal(coarse.X[coarse.grid], fine.X[fine.grid[:: n // layers]]):
        raise ValueError("層分割の共通節点が一致しません")
    return np.ascontiguousarray(np.repeat(coarse.axis.reshape(layers, -1, 3), n // layers, axis=0).reshape(-1, 3))


def data(model, ref, i, left, right, q, cut, src, mask, base):
    z, log = model.solve(q, 1)
    vals = rt["evaluate"](model, z.x, ref, i, left, right, q, cut, exact=False)
    fixed = None
    if mask is not None:
        saved = np.load(src / f"state-{i:03}-{mask}.npy", allow_pickle=False)
        fixed = np.linalg.norm(z.x - saved, axis=1).max()
        if (
            int(base["mask"]) != mask
            or fixed > 1.0e-8
            or not np.allclose(
                [float(base[k]) for k in rt["FIELDS"]], [vals[k] for k in rt["FIELDS"]], rtol=0, atol=1.0e-8
            )
            or base["high_faces"] != vals["high_faces"]
            or int(base["face_id"]) != vals["face_id"]
        ):
            raise ValueError("線維方向を替える前の対照が独立再計算に一致しません")
    return z.x, dict(control_mask=mask, control_error_mm=fixed, iterations=len(log), **vals)


def variants(refs, span, k):
    """厚さだけを増やす。32層から先は各層を二等分し、元の材料位置を保存する。"""
    a, b = refs
    left, right = window["span_indices"](a, span)
    coarse = rt["build"](a, span, 4)
    fine = rt["build"](b, span, 4)
    base = coarse.axis.copy()
    # 先に親の同じ格子で定めた軸を子要素番号に展開する。
    parent = inherit(coarse, fine)
    stiffness = fine.stiffness.copy()
    coarse.stiffness = stiffness.copy()
    yield a, coarse, base, 1, 5
    coarse.axis = base
    yield b, fine, parent, 1, 7
    if k == 2:
        nxt = strip["Patch"](b.grid[:, :, left : right + 1], fine.triangles, (2, 1, 1), radius=fine.radius)
        nxt.stiffness = stiffness.copy()
        yield b, nxt, inherit(coarse, nxt), 2, None


def study(args):
    refs = [window["read_reference"](p) for p in (args.first, args.second)]
    a, b = refs
    check_surface_axis(a.case, b.case, "solid_layers")
    cfg, previous = verify(args.transfer, refs)
    if b.case.layers != 2 * a.case.layers:
        raise ValueError("同じ厚さを二等分する比較が必要です")
    src = worker.digest(args.transfer / "diagnostic.json")
    left, right = window["span_indices"](b, cfg["span"])
    dst = args.out
    dst.mkdir(parents=True, exist_ok=False)
    jobs.save(
        dst / "input.json",
        dict(
            source=src,
            diagnostic_only=True,
            configuration=cfg,
            relative_refinement=args.refine,
            ends=b.case.key,
            stiffness=b.case.key,
            modes=MODES,
        ),
    )
    rows = []
    for ref, patch, parent, factor, mask in variants(refs, cfg["span"], args.refine):
        X = patch.X[patch.cells]
        n = patch.grid.shape[0] - 1
        edge = directions(X, "edge")
        if factor == 1 and not np.array_equal(edge, patch.axis):
            raise ValueError("元の長手方向の再現に失敗しました")
        for mode in MODES:
            if mode == "parent" and ref is a:
                continue
            patch.axis = parent if mode == "parent" else directions(X, mode)
            old = edge[:, None] if patch.axis.ndim == 3 else edge
            degrees = np.rad2deg(
                np.arctan2(np.linalg.norm(np.cross(old, patch.axis), axis=-1), (old * patch.axis).sum(-1))
            )
            for i in cfg["steps"]:
                base = previous[i, 7]
                cut = float(base["cut_MPa"])
                q = strip["refine"](rt["seed"](ref, b, i, left, right), (factor, 1, 1))
                check = mask if mode == "edge" else None
                x, record = data(patch, ref, i, left, right, q, cut, args.transfer, check, previous.get((i, check)))
                pos = dst / f"state-{i:03}-{n}-{mode}.npy"
                np.save(pos, x)
                rows.append(
                    dict(
                        step=i,
                        phase=base["phase"],
                        angle_deg=float(base["angle_deg"]),
                        cut_MPa=cut,
                        layers=n,
                        mode=mode,
                        max_axis_deg=degrees.max(),
                        **record,
                    )
                )
                print(
                    i,
                    n,
                    mode,
                    record["iterations"],
                    record["face_id"],
                    record["p95_MPa"],
                    record["margin_mm2"],
                    degrees.max(),
                    flush=True,
                )
        rt["save_table"](dst / f"layers-{n}.csv", [r for r in rows if r["layers"] == n])
    rt["save_table"](dst / "states.csv", rows)
    jobs.save(
        dst / "diagnostic.json",
        dict(
            diagnostic_only=True, source=src, states=len(rows), files={p.name: worker.digest(p) for p in dst.iterdir()}
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--refine", type=int, choices=(1, 2), default=1)
    p.add_argument("--out", type=Path, required=True)
    study(p.parse_args())


if __name__ == "__main__":
    main()
