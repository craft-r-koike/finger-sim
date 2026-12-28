"""支持層の細分で新設した変位を、釣り合いの位置を変えずに微小変形だけで比較する。"""

from __future__ import annotations

import argparse
import runpy
from pathlib import Path

import numpy as np
from scipy.sparse import eye

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, junction, rim_integration, rim_release, rim_stability, rim_subcells
from fingersim.fem.pip.constitutive import response

release = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-release.py")))
aligned = release["aligned"]


def ref_gradient(v, cells, gradients):
    values = v[cells]
    return (values - values[:, :1]).transpose(0, 2, 1)[:, None] @ gradients


def material_difference(model, plan, x, dx, sizes):
    """積分区画の頂点への補間と Cauchy 応力から、各摂動での内力を積分する。"""
    height = model.X[model.mount[-1], 2] - model.X[model.mount[0], 2]
    values = np.zeros((len(sizes), *x.shape))
    for j, g in enumerate(model.blocks):
        law = model.laws[j]
        mask = np.any(dx[g.cells] != 0, axis=(1, 2))
        ids = np.flatnonzero(mask[plan.element] if j else mask)
        for start in range(0, len(ids), 256):
            group = ids[start : start + 256]
            if j:
                grad, dv, xi, basis = rim_subcells.interpolate(g, plan, g.rule, group)
                group = plan.element[group]
            else:
                grad, dv, xi, basis = junction.integration(g.reference[group], g.rule)
            factor, fraction = rim_integration.sample(g, height, model.profile, group, xi, basis)
            cells = g.cells[group]
            f = ref_gradient(x, cells, grad)
            df = ref_gradient(dx, cells, grad)
            for k, delta in enumerate(sizes):
                F = f + delta * df
                jac = np.linalg.det(F)
                if not np.all(jac > 0):
                    raise ValueError("接線の差分検査で要素が反転しました")
                if fraction is None:
                    stress, _ = response(F, g.axis[group], *law, g.compression, g.distortion)
                    stress *= factor[..., None, None]
                else:
                    stress, _ = g.transition.evaluate(F, g, factor, group, fraction)
                p = (dv * jac)[..., None, None] * (stress @ np.linalg.inv(F).swapaxes(-1, -2))
                np.add.at(values[k], cells, (grad @ p.swapaxes(-1, -2)).sum(1))
    return values


def verify_tangent(model, plan, active, hinge, x, mu, nodes, q, expected):
    dx = np.zeros_like(x)
    dx[nodes] = q.reshape(-1, 3)
    large = 0.0
    for g in active.blocks:
        ids = np.flatnonzero(np.any(dx[g.cells] != 0, axis=(1, 2)))
        for i in range(0, len(ids), 256):
            part = ids[i : i + 256]
            cells, grad = g.cells[part], g.grad[part]
            d = ref_gradient(dx, cells, grad) @ np.linalg.inv(ref_gradient(x, cells, grad))
            large = max(large, np.linalg.norm(d, axis=(-1, -2)).max())
    if not (np.isfinite(large) and large > 0 and np.linalg.norm(expected) > 0):
        raise ValueError("微小変形の尺度を決められません")
    step = min(1e-5, 2e-4 / large)
    sizes = step * np.array([1.0, -1.0, 0.5, -0.5])
    result = material_difference(model, plan, x, dx, sizes)
    relative = x - x[nodes[np.argmax(np.linalg.norm(dx[nodes], axis=1))]]
    for f, s in zip(result, sizes, strict=True):
        t, w = hinge.resultants(relative + s * dx, mu)
        f += t + w
    values = dict(step_mm=step)
    for j in range(2):
        a, b = result[2 * j : 2 * j + 2]
        check = (a[nodes] - b[nodes]).ravel() / (2 * sizes[2 * j])
        err = np.linalg.norm(check - expected) / np.linalg.norm(expected)
        if not err < 1e-4:
            raise ValueError(f"変位方向の内力・接触接線と差分が不一致です {err:g}")
        values[f"relative_error{j + 1}"] = err
        values[f"curvature{j + 1}_N_mm"] = q @ check
    return values


def position(model, dx):
    support = np.linalg.norm(dx[model.mount], axis=-1)
    i, j, k = np.unravel_index(support.argmax(), support.shape)
    return dict(
        tendon_max=float(np.linalg.norm(dx[model.grid], axis=-1).max()),
        wall_max=float(support[:, :, 0].max()),
        support_max=float(support.max()),
        depth=model.blocks[1].depth_position(i),
        across=model.row_coordinates[j],
        along=model.blocks[1].position(k),
    )


def equilibrium(m, model, previous, x, mu, plan, scope, location, verbose):
    h = fold.wall_contacts(model.X, model.grid, model.mount, **m.kw)
    active = rim_subcells.expanded(model, plan)
    state = active.evaluate(x)
    check = fold.check_prediction(h, state, mu)
    fold.audit_ridges(h, x, mu)
    nodes, k, ref, g, _ = rim_stability.matrices(active, state, h, mu, scope)
    del state
    matrices = []
    data = dict(location, scope=scope, active=g.shape[0], free=len(nodes) * 3, **check)
    motions = {}
    for mode in release["MODES"] if previous is not None else ["both"]:
        if previous is None:
            transfer = eye(len(nodes) * 3, format="csr")
        else:
            ties = rim_release.Ties(previous, model, mode)
            transfer = rim_stability.incremental_space(nodes, ties)
        q, ratio = rim_stability.restricted_mode(k, ref, g, transfer)
        stats = verify_tangent(model, plan, active, h, x, mu, nodes, q, k @ q)
        dx = np.zeros_like(x)
        dx[nodes] = q.reshape(-1, 3)
        new_wall, new_interior = 0.0, 0.0
        if previous is not None:
            ties.audit(dx)
            delta = dx - rim_release.Ties(previous, model, "neither").expand(dx)
            new_wall = float(np.linalg.norm(delta[ties.wall], axis=1).max())
            new_interior = float(np.linalg.norm(delta[ties.interior], axis=1).max())
        matrices.append(
            dict(
                data,
                mode=mode,
                **ratio,
                **stats,
                **position(model, dx),
                delta_wall=new_wall,
                delta_interior=new_interior,
            )
        )
        motions[mode] = dx
        if verbose:
            print("curvature", location, mode, ratio["min_ratio"], stats["relative_error2"], flush=True)
    if previous is not None:
        coarse, *splits, fine = matrices
        for partial in splits:
            if partial["lower"] > coarse["upper"] or fine["lower"] > partial["upper"]:
                raise ValueError("可動範囲を広げたときに最低の相対剛性が上がりました")
    return matrices, motions


def run(a):
    folder = a.out
    a.out = folder / "source"
    _, levels, plans, groups, src = aligned["run"](a)
    a.out = folder
    results = []
    for role in a.roles:
        before = None
        for m, (plan, _), item in zip(levels, plans, groups[role], strict=True):
            key, _, model, x, _, _ = item
            factor = key["factor"]
            if factor in a.factors:
                loc = dict(role=role, factor=factor)
                h = fold.wall_contacts(model.X, model.grid, model.mount, **m.kw)
                mu = release["read_mu"](a.verify / str(factor) / role, x, len(h.ids), m.info["step"])
                del h
                rows, vectors = equilibrium(m, model, before, x, mu, plan, a.scope, loc, a.verbose)
                name = f"{role}-{factor}"
                np.savez(folder / (name + ".npz"), **vectors)
                aligned["io"]["write"](folder / (name + ".csv"), rows)
                results.extend(rows)
            before = model
    aligned["io"]["write"](folder / "modes.csv", results)
    files = {p.name: worker.digest(p) for p in folder.iterdir() if p.is_file()}
    jobs.save(
        folder / "diagnostic.json",
        dict(
            diagnostic_only=True,
            scope=a.scope,
            checks=len(results),
            roles=a.roles,
            factors=a.factors,
            files=files,
            verified_source=src,
            source_check=worker.digest(folder / "source" / "diagnostic.json"),
        ),
    )
    print(
        "checked",
        len(results),
        min(d["min_ratio"] for d in results),
        max(d["relative_error2"] for d in results),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    aligned["arguments"](p)
    p.add_argument("--roles", choices=aligned["KEYS"], nargs="+", default=list(aligned["KEYS"]))
    p.add_argument("--factors", choices=(2, 4, 8), type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--scope", choices=("support", "rim", "tendon"), default="support")
    a = p.parse_args()
    if (
        a.out.exists()
        or a.verify is None
        or len(a.case) != 4
        or len(a.level) != 3
        or not 0 < a.ratio < 1
        or len(set(a.roles)) != len(a.roles)
        or len(set(a.factors)) != len(a.factors)
    ):
        p.error("未使用の出力先と検査する共通区画、重複のない材料と厚さを指定してください")
    run(a)


if __name__ == "__main__":
    main()
