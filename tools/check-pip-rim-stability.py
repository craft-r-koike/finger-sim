"""自由壁の活動拘束を保ち、支持層だけから中央索まで微小変形の範囲を広げる。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import fold
from fingersim.fem.pip import rim_stability as stability
from fingersim.fem.pip.constitutive import response

api = runpy.run_path(str(Path(__file__).with_name("check-pip-fold.py")))


def difference(model, tool, x, mu, nodes, vector, expected):
    """活動集合・乗数を保ったラグランジアンの勾配を、組立てと別に両側から差分。"""
    dx = np.zeros_like(x)
    dx[nodes] = vector.reshape(-1, 3)
    groups = []

    # 極小の節点変位を大きな全体座標に足してから引かず、
    # 要素の基準点に対する相対変位を使って勾配の段階で摂動を加える。
    def derivative(g, y, group):
        p = y[g.cells[group]]
        return (p - p[:, :1]).transpose(0, 2, 1)[:, None] @ g.grad[group]

    norm = 0.0
    for j, g in enumerate(model.blocks):
        ids = np.flatnonzero(np.any(dx[g.cells] != 0, axis=(1, 2)))
        for i in range(0, len(ids), 256):
            group = ids[i : i + 256]
            h = derivative(g, dx, group) @ np.linalg.inv(derivative(g, x, group))
            norm = max(norm, float(np.linalg.norm(h, axis=(2, 3)).max()))
            groups.append((j, group))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("摂動の尺度が不正です")

    relative = x - x[nodes[np.argmax(np.linalg.norm(dx[nodes], axis=1))]]

    def residual(delta):
        internal = np.zeros_like(dx)
        for j, a in groups:
            g = model.blocks[j]
            modulus, nu, ksi = model.laws[j]
            f = derivative(g, x, a) + delta * derivative(g, dx, a)
            # Newton 接線を使わず、Cauchy 応力を第1 Piola 応力に戻し、
            # 基準体積で仮想仕事を積分する。
            scale = g.volume[a] * np.linalg.det(f)
            if g.transition is None:
                sigma, _ = response(f, g.axis[a], modulus, nu, ksi, g.compression, g.distortion)
                scale *= model.factors[j][a]
            else:
                sigma, _ = g.transition.evaluate(f, g, model.factors[j][a], a, g.transition.fraction[a])
            piola = sigma @ np.linalg.inv(f).swapaxes(-1, -2)
            forces = g.grad[a] @ piola.swapaxes(-1, -2)
            np.add.at(internal, g.cells[a], (forces * scale[..., None, None]).sum(axis=1))
        t, w = tool.resultants(relative + delta * dx, mu)
        return (internal + t + w)[nodes].ravel()

    values = {}
    eps = min(1.0e-5, 2.0e-4 / norm)
    for k in (1, 2):
        step = eps / k
        v = (residual(step) - residual(-step)) / (2 * step)
        values[f"step{k}_mm"] = step
        values[f"relative_error{k}"] = np.linalg.norm(v - expected) / np.linalg.norm(expected)
        values[f"curvature{k}_N_mm"] = vector @ v
    if not max(values["relative_error1"], values["relative_error2"]) < 1e-4:
        raise ValueError(f"接触曲率を含む二次変分の差分検算が不一致です {values}")
    return values


def inspect(model, tool, x, mu, scope="support"):
    state = model.evaluate(x)
    force, comp = fold.errors(state, tool, mu)
    if not force < 1e-9 or not comp < 1e-10 or mu.min() < 0:
        raise ValueError("釣り合いまたは片側条件を満たしていません")
    nodes, k, m, g, z = stability.matrices(model, state, tool, mu, scope)
    v, stats = stability.minimum(z.T @ k @ z, z.T @ m @ z)
    q = z @ v
    q /= np.linalg.norm(q.reshape(-1, 3), axis=1).max()
    tilt = np.max(np.abs(g @ q), initial=0)
    if tilt > 1e-9:
        raise ValueError("接触方向に線形変位が残ります")
    expected = k @ q
    diff = difference(model, tool, x, mu, nodes, q, expected)
    reference = q @ (m @ q)
    cur = q @ expected
    if not np.isclose(cur / reference, stats["min_ratio"], rtol=1e-7, atol=1e-10):
        raise ValueError("変位方向の曲率と固有値が一致しません")
    motion = np.zeros_like(x)
    motion[nodes] = q.reshape(-1, 3)
    shift = motion[model.mount[1:-1]]
    tendon = np.linalg.norm(motion[model.grid], axis=-1)
    u, v, w = np.unravel_index(tendon.argmax(), tendon.shape)
    mag = np.linalg.norm(shift, axis=-1)
    i, j, c = np.unravel_index(mag.argmax(), mag.shape)
    wall = model.blocks[1]
    force_grad = dict(
        scope=scope,
        tendon_free=len(nodes) - model.mount[1:-1].size,
        support_peak=mag.max(),
        tendon_peak=tendon.max(),
        tendon_depth=model.blocks[0].depth_position(u) if tendon.max() > 0 else None,
        tendon_across=model.row_coordinates[v] if tendon.max() > 0 else None,
        tendon_column=model.columns[w] - model.columns[model.rim] if tendon.max() > 0 else None,
        active=len(g.indptr) - 1,
        free=len(q),
        tangent=z.shape[1],
        equilibrium_N=force,
        complement=comp,
        linear_residual=tilt,
        curvature_N_mm=cur,
        reference_N_mm=reference,
        depth=wall.depth_position(i + 1),
        across=model.row_coordinates[j],
        along=wall.position(c),
        rim_motion=float(mag[:, :, 0].max()),
    )
    return dict(**force_grad, **stats, **diff), (shift if scope == "support" else motion)


def specimen(parent, base, path):
    """対象を先に独立に検査し、面と表示三角形の全域で検査が通った解に限る。"""
    raw = json.loads((path / "source.json").read_text())
    c = raw["conditions"]
    if c["mode"] != "edges" or raw["full_cycle"] or len(raw["steps"]) != 1:
        raise ValueError("辺を含む一姿勢の局所解が必要です")
    report, _, _ = api["model"](parent, base, path, saved=True, **c)
    if report["violations"] or raw["violations"] or report["source"] != raw["source"]:
        raise ValueError("検査済みの同じ局所立体が必要です")
    source = api["api"]["read"](parent)
    model = api["Contact"](source, **api["verify"]["model_options"](report))
    kwargs = {
        k: c[k]
        for k in (
            "layers",
            "columns",
            "density",
            "edge_density",
            "shared_edge",
            "width_density",
            "side_edges",
            "fan_ridges",
            "transverse",
            "continuous_rim",
            "closing_only",
            "tendon_edges",
        )
        if k in c
    }
    tool = fold.RimEdges(model.X, model.grid, model.mount, **kwargs)
    x = np.load(path / "positions.npy", allow_pickle=False)[0]
    mu = np.load(path / "multipliers.npy", allow_pickle=False)[0]
    return report, source, model, tool, x, mu


def run(parent, base, path, scope="support"):
    report, source, model, tool, x, mu = specimen(parent, base, path)
    c = report["conditions"]
    stats, shift = inspect(model, tool, x, mu, scope)
    i = report["steps"][0]
    return dict(
        trial=path.name,
        source=worker.digest(path / "source.json"),
        parent=report["parent"],
        step=i,
        angle_deg=source[0].angles[i],
        resample_wall=report.get("resample_wall", 0),
        shape_depth=report.get("shape_depth", 0),
        matrix_depth=report.get("matrix_depth", 0),
        fiber_depth=report.get("fiber_depth", 0),
        tip=report.get("tip", 0),
        tip_depth=report.get("tip_depth", 0),
        tendon_depth=report.get("tendon_depth", 0),
        wall_depth=report.get("wall_depth", 0),
        shared_edge=c.get("shared_edge", False),
        density=c["density"],
        **stats,
    ), shift


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("--bases", type=Path, nargs="+", required=True)
    p.add_argument("--contact", type=Path, nargs="+", required=True)
    p.add_argument("--scope", choices=("support", "rim", "tendon"), default="support")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    bases = {worker.digest(d / "source.json"): d for d in args.bases}
    rows = []
    modes = {}
    args.out.mkdir(exist_ok=False, parents=True)
    for path in args.contact:
        meta = json.loads((path / "source.json").read_text())
        row, q = run(args.parent, bases[meta["source"]], path, args.scope)
        key = row["source"]
        if key in modes:
            raise ValueError("同じ解の重複があります")
        rows.append(row)
        modes[key] = q
        print(path.name, row["density"], row["active"], row["min_ratio"], row["relative_error2"], flush=True)
    api["verify"]["write"](args.out / "stability.csv", rows)
    np.savez_compressed(args.out / "modes.npz", **modes)
    print(len(rows), "states")


if __name__ == "__main__":
    main()
