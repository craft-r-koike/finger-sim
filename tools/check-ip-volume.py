"""HEX8 の体積写像を保存時刻ごとにセル内部まで検算する。"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip.wide import WideCase, WideDeck


def lower_bound(elements):
    """単位立方体上の trilinear HEX8 写像の行列式の下界 [mm³]。

    各変数の次数は高々 2。0、1/2、1 の値を二次 Bernstein 係数に変換し、
    基底が非負で和が 1 になる性質を使う。負の下界だけから反転とは断定できない。
    """
    n = len(elements)
    coeff = np.empty((3, 3, 3, n))
    dx = np.diff(elements, axis=3).reshape(n, 2, 2, 3)
    dy = np.diff(elements, axis=2).reshape(n, 2, 2, 3)
    dz = np.diff(elements, axis=1).reshape(n, 2, 2, 3)

    def interpolate(edges):
        table = np.empty((3, 3, n, 3))
        table[::2, ::2] = edges.transpose(1, 2, 0, 3)
        table[1, ::2] = table[::2, ::2].mean(0)
        table[:, 1] = table[:, ::2].mean(1)
        return table

    x, y, z = map(interpolate, (dx, dy, dz))
    for k, j, i in itertools.product(range(3), repeat=3):
        coeff[k, j, i] = np.einsum("ij,ij->i", np.cross(x[k, j], y[k, i]), z[j, i])
    for axis in range(3):
        v = coeff.swapaxes(0, axis)
        v[1] = 2 * v[1] - 0.5 * (v[0] + v[2])
    return subdivided_bound(coeff)


def subdivided_bound(coeff, levels=6):
    """全係数が正ならそのまま採用し、判定保留のセルだけを 8 分割する。"""
    bounds = coeff.min((0, 1, 2))
    ix = (bounds <= 0) & (coeff[::2, ::2, ::2].min((0, 1, 2)) > 0)
    if levels and ix.any():
        pieces = coeff[..., ix]
        for axis in range(3):
            a, b, c = pieces.swapaxes(0, axis)
            u, v = (a + b) / 2, (b + c) / 2
            m = (u + v) / 2
            pieces = np.concatenate([np.stack([a, u, m]), np.stack([m, v, c])], axis=-1).swapaxes(0, axis)
        bounds[ix] = subdivided_bound(pieces, levels - 1).reshape(8, -1).min(0)
    return bounds


def check(positions):
    minima = []
    total = 0
    for start in range(0, len(positions), 12):
        chunk = positions[start : start + 12]
        cells = np.lib.stride_tricks.sliding_window_view(chunk, (2, 2, 2), axis=(1, 2, 3))
        cells = np.moveaxis(cells, 4, -1).reshape(-1, 2, 2, 2, 3)
        bound = lower_bound(cells)
        total += len(bound)
        minima.extend(bound.reshape(len(chunk), -1).min(1))
    return dict(
        tested=total, min_lower_mm3=float(min(minima)), state=int(np.argmin(minima)), positive=bool(min(minima) > 0)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    [(job, c, meta)] = jobs.batches(args.directory)
    if not isinstance(c, WideCase):
        raise ValueError("ip-rom の出力を指定してください")
    d = WideDeck(c)
    info = json.loads((job / "worker.json").read_bytes())
    path = job / "raw/solve.xplt"
    if (
        info["returncode"]
        or d.xml() != (job / "input/model.feb").read_bytes()
        or worker.digest(job / "input/model.feb") != meta["input_sha256"]
        or worker.digest(path) != info["files"]["solve.xplt"]
    ):
        raise ValueError("未完了の試行またはハッシュの不一致")
    t, _ = xplt.state_times(path, c.times)
    u = xplt.read(path, t, deck=d)["displacement", 0]
    checks = {k: check(s.reference + u[:, s.nodes - 1]) for k, s in d.sheets.items()}
    out = dict(
        states=len(t),
        tested=sum(v["tested"] for v in checks.values()),
        positive=all(v["positive"] for v in checks.values()),
        tissues=checks,
    )
    target = job / "results"
    target.mkdir(exist_ok=True)
    jobs.save(target / "volume-bounds.json", out)
    print(out["tested"], out["positive"], [k for k, v in checks.items() if not v["positive"]])
    return int(not out["positive"])


if __name__ == "__main__":
    raise SystemExit(main())
