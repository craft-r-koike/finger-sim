"""接触滑走の運動学的な照合。FEBio の滑走出力を使わず、変位から再構成する。"""

from __future__ import annotations

import numpy as np

from .mechanics import history, norm
from .surfaces import quads


def frame(triangles):
    """相手面の材料三角形に固定した局所直交基底。"""
    e = triangles[:, 1] - triangles[:, 0]
    n = np.cross(e, triangles[:, 2] - triangles[:, 0])
    e /= norm(e, axis=1, keepdims=True)
    n /= norm(n, axis=1, keepdims=True)
    return np.stack((e, np.cross(n, e), n), axis=1)


def relative_step(centers, partner, load):
    """主面の接触要素の中心を相手面へ投影し、同じ二つの材料点を前の増分へ戻す。

    現在の相手側から見た主面の移動を返す。相手面の剛体回転と法線変位を除く。
    荷重積分はソルバと共通だが、要素内の接触位置は中央一点による近似。
    """
    import igl

    active = load > 0
    if not active.any():
        return np.zeros(2)
    points = centers[:, active]
    faces = quads(np.arange(np.prod(partner.shape[1:3])).reshape(partner.shape[1:3]))
    v = partner.reshape(2, -1, 3)
    mid = np.arange(len(faces)) + v.shape[1]
    v = np.concatenate([v, v[:, faces].mean(2)], 1)
    tri = np.vstack([np.c_[faces[:, j], faces[:, (j + 1) % 4], mid] for j in range(4)])
    _, index, nearest = igl.point_mesh_squared_distance(points[1], v[1], tri)
    corners = v[:, tri[index]]
    weights = igl.barycentric_coordinates(nearest, *corners[1].transpose(1, 0, 2))
    separation = points - np.einsum("tijk,ij->tik", corners, weights)
    old, new = map(frame, corners)
    local = np.einsum("ijk,ik->ij", new, separation[1]) - np.einsum("ijk,ik->ij", old, separation[0])
    tangent = np.einsum("ijk,ij->ik", new[:, :2], local[:, :2])
    if not np.isfinite(tangent).all():
        raise ValueError("滑走の再構成で接触面が退化しました")
    return np.average(np.column_stack((norm(tangent, axis=1), tangent[:, 0])), weights=load[active], axis=0)


def reconstruction(trial):
    """左右の FDS、A3 について、FDP の相対移動の経路長と符号付き x 成分を照合。"""
    d = trial.deck
    positions = history(d, trial.fields)
    start = d.base_indices[d.case.preload]
    turn = int(d.angles.argmax())
    for j, pair in enumerate(d.contacts):
        if pair == "fds_p2":
            continue
        pulley = pair == "fdp_a3"
        fdp = positions["fdp"][:, 0 if pulley else -1]
        other = positions["a3" if pulley else pair.removesuffix("_fdp")][:, -1 if pulley else 0]
        primary, partner = (fdp, other) if d.case.reverse else (other, fdp)
        load = trial.fields["fs normal load", 2 * j + 1][..., 0].astype(float)
        indices = quads(np.arange(primary[0, ..., 0].size).reshape(primary.shape[1:3]))
        centers = primary.reshape(len(d.times), -1, 3)[:, indices].mean(2)
        steps = np.zeros((len(d.times), 2))
        for i in range(start + 1, len(d.times)):
            step = slice(i - 1, i + 1)
            steps[i] = relative_step(centers[step], partner[step], load[i])
        if not d.case.reverse:
            steps[:, 1] *= -1
        for col, measure in enumerate(("slip", "slip_x")):
            series = trial.series[pair + "_" + measure + "_mm"]
            estimate = steps[:, col].cumsum()
            delta = abs(estimate - series)
            i = int(delta[start:].argmax() + start)
            peak = float(abs(series).max())
            yield dict(
                contact=pair,
                measure=measure,
                flexion_mm=float(series[turn]),
                reconstructed_flexion_mm=float(estimate[turn]),
                extension_mm=float(series[-1] - series[turn]),
                reconstructed_extension_mm=float(estimate[-1] - estimate[turn]),
                max_abs_mm=float(delta[i]),
                relative=float(delta[i] / peak) if peak else None,
                phase="extension" if i > turn else "flexion",
                angle_deg=float(d.angles[i]),
            )
