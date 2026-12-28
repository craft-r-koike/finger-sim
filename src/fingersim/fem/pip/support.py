"""中央索と P2 との間の仮想支持層。厚み・剛性は標本同定値ではない。"""

from __future__ import annotations

import numpy as np

from ..model import tag
from .constitutive import gradients
from .geometry import bones
from .model import DENSITY, RECESSES, Sheet

# 2° 以下の強制回転を直線補間する際の弦と円弧の差にも余裕を残す。
CLEARANCE = 0.002  # mm


def bone_side(top):
    """P2 の同一 (x, y) 上にある最背側の三角形へ投影。"""
    bottom = top.copy()
    bottom[..., 2] = bones()[1].surface(*np.moveaxis(top[..., :2], -1, 0), dorsal=True).round(11)
    if np.any(bottom[..., 2] >= top[..., 2]):
        raise ValueError("骨面と中央索が交差するため仮想層を生成できません")
    return bottom


def corners(q):
    return np.stack([q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]], axis=2)


def overlap_bound(bottom, triangles, subdivisions=8):
    """各双一次面上での CT 表面 z − 支持面 z の上界（負値はすき間）。

    三角形の重心座標と、平面を延長した時の z 差は u,v で双一次なので、
    各小区画の四隅から上下限をとれる。重心座標で交わりを否定できない
    小区画はすべて含める。ほぼ垂直な面では外接箱による上界を使う。
    """
    q = corners(bottom)
    shape = q.shape[:2]
    q = q.reshape(-1, 4, 3)
    lo, hi = q.min(1), q.max(1)
    z = np.linspace(0, 1, subdivisions + 1)
    u, v = np.meshgrid(z, z)
    H = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=-1)
    weights = corners(H).reshape(-1, 4, 4)
    tol = 1e-10
    upper = np.full(len(q), -np.inf)
    triangles = np.asarray(triangles)
    left, right = triangles.min(1), triangles.max(1)
    possible = ((left[:, :2] <= hi[:, :2].max(0) + tol) & (right[:, :2] >= lo[:, :2].min(0) - tol)).all(1)
    for tri, a, b in zip(triangles[possible], left[possible], right[possible], strict=True):
        ids = np.flatnonzero(
            ((a[:2] <= hi[:, :2] + tol) & (b[:2] >= lo[:, :2] - tol)).all(1) & (b[2] - lo[:, 2] > upper)
        )
        if not ids.size:
            continue
        edge = tri[1:] - tri[0]
        if abs(np.linalg.det(edge[:, :2])) < 1e-10:
            upper[ids] = np.maximum(upper[ids], b[2] - lo[ids, 2])
            continue
        r = q[ids] - tri[0]
        uv = r[..., :2] @ np.linalg.inv(edge[:, :2])
        bary = np.concatenate([uv, 1 - uv.sum(-1, keepdims=True)], axis=-1)
        gap = (uv @ edge[:, 2]) - r[..., 2]
        keep = (bary.max(1) >= -tol).all(1) & (gap.max(1) > upper[ids])
        if not keep.any():
            continue
        ids = ids[keep]
        w = weights[None] @ bary[keep, None]
        possible_cell = (w.max(2) >= -tol).all(-1)
        peak = (weights[None] @ gap[keep, None, :, None])[..., 0].max(2)
        val = np.where(possible_cell, peak, -np.inf).max(1)
        upper[ids] = np.maximum(upper[ids], np.minimum(val, b[2] - lo[ids, 2]))
    if not np.isfinite(upper).all():
        raise ValueError("付着域全体を CT 三角形へ投影できません")
    return upper.reshape(shape)


def refined_bound(bottom, triangles, subdivisions, *, bracket=False):
    """三角面の高さと支持面の差の上界。重心座標と高さの差の上界で 2ⁿ 格子を枝刈りする。

    四つの重み付き和に使う量は、三角形の重心座標三つと高さの差。いずれも
    支持面の (u,v) に関して双一次。区画四隅の最大値が内部の上界になる。
    bracket=True なら実際に三角形に入る点の最大値も下界として返す。
    ほぼ鉛直な三角形は上界にのみ寄与する。下界がないセルでは -inf。
    """
    if type(subdivisions) is not int or subdivisions <= 0 or subdivisions & (subdivisions - 1):
        raise ValueError("区間の分割数は 2 のべき乗に限ります")
    tol = 1e-10
    quad = corners(bottom)
    q = quad.reshape(-1, 4, 3)
    lo, hi = q.min(1), q.max(1)
    triangles = np.asarray(triangles)
    left, right = triangles.min(1), triangles.max(1)
    possible = ((left[:, :2] <= hi[:, :2].max(0) + tol) & (right[:, :2] >= lo[:, :2].min(0) - tol)).all(1)
    triangles, left, right = triangles[possible], left[possible], right[possible]
    pairs = np.ones((len(q), len(triangles)), bool)
    for j in (0, 1):
        pairs &= (lo[:, j, None] <= right[:, j] + tol) & (hi[:, j, None] + tol >= left[:, j])
    cells, faces = np.nonzero(pairs)
    edges = triangles[:, 1:] - triangles[:, :1]
    upright = np.abs(np.linalg.det(edges[..., :2])) < 1e-10
    skip = upright[faces]
    upper = np.full(len(q), -np.inf)
    lower = np.full(len(q), -np.inf)
    np.maximum.at(upper, cells[skip], right[faces[skip], 2] - lo[cells[skip], 2])
    ids, faces = cells[~skip], faces[~skip]
    offset = q[ids] - triangles[faces, :1]
    uv = offset[..., :2] @ np.linalg.inv(edges[faces, :, :2])
    gap = uv @ edges[faces, :, 2:3] - offset[..., 2:3]
    data = np.concatenate([uv, 1 - uv.sum(-1, keepdims=True), gap], axis=-1)
    if not np.isfinite(data).all():
        raise ValueError("三角面への投影が非有限値です")
    # 子区画の四隅は親の四隅・辺中点・中心。大きな配列を全分割数の二乗に比例させない。
    order = np.array([[0, 4, 8, 7], [4, 1, 5, 8], [8, 5, 2, 6], [7, 8, 6, 3]])
    parts = 1
    while ids.size:
        bound = data.max(axis=1)
        valid = (bound[:, :3] >= -tol).all(axis=1)
        # 三角形の内側にある標本は、それ以降の格子にも必ず残る。
        if bracket or parts < subdivisions:
            inside = (data[:, :, :3] >= 0).all(axis=2)
            values = np.where(inside, data[:, :, 3], -np.inf).max(1)
            np.maximum.at(lower, ids, values)
        if parts == subdivisions:
            np.maximum.at(upper, ids[valid], bound[valid, 3])
            break
        take = valid & (bound[:, 3] > lower[ids])
        ids = np.repeat(ids[take], 4)
        a = data[take]
        table = np.concatenate((a, (a + np.roll(a, -1, 1)) / 2, a.mean(1, keepdims=True)), axis=1)
        data = table[:, order].reshape(-1, 4, 4)
        parts *= 2
    np.maximum(upper, lower, out=upper)
    if not np.isfinite(upper).all():
        raise ValueError("付着域全体を CT 三角形へ投影できません")
    result = upper.reshape(quad.shape[:2])
    return (lower.reshape(result.shape), result) if bracket else result


def corner_lift(upper):
    """各面の高さ補正量を共有する節点へ最大値で伝える。"""
    lift = np.zeros((upper.shape[0] + 1, upper.shape[1] + 1))
    for i in (0, 1):
        for j in (0, 1):
            block = lift[i : i + len(upper), j : j + upper.shape[1]]
            np.maximum(block, np.maximum(upper, 0), out=block)
    return lift


def support_base(top, subdivisions=8):
    """初期の交差を除く。骨の形状はそのままで支持節点を背側に寄せる。"""
    bone = bones()[1]
    bottom = bone_side(top)
    bound = overlap_bound if subdivisions == 8 else refined_bound
    upper = bound(bottom, bone.vertices[bone.faces], subdivisions)
    bottom[..., 2] += corner_lift(upper) + CLEARANCE
    if np.any(top[..., 2] <= bottom[..., 2]):
        raise ValueError("付着層の正の厚みと骨面とのすき間を両立できません")
    return bottom.round(11)


def wall_fraction(reference, recess, *, depths=None, tangent=False):
    """骨側と腱側を残し、近位の自由壁の中間だけを遠位へ退かせる感度試験。

    各行で z 方向の初期厚み h と層座標 t を使い、XY 平面で
    4t(1-t) * recess * h だけ第 1 列の格子辺に沿って移す。
    親で決めた補間係数を全初期値に使い、面内細分では形を変えない。
    tangent は腱に近い 1/4 にのみ形を加える。連続曲線が腱の下面の
    長手辺に接し、1/4 では放物線の値と傾きに戻る。
    """
    if (
        reference.ndim != 4
        or reference.shape[-1] != 3
        or min(reference.shape[:3]) < 2
        or not np.isfinite(reference).all()
        or type(recess) not in (float, int)
        or recess not in RECESSES
        or (recess and len(reference) < 3)
    ):
        raise ValueError("付着縁の後退量または格子が不正です")
    h = reference[-1, :, 0, 2] - reference[0, :, 0, 2]
    length = np.linalg.norm(reference[:, :, 1, :2] - reference[:, :, 0, :2], axis=-1)
    if h.min() <= 0 or length.min() <= 0:
        raise ValueError("付着縁の厚さと格子間隔は正でなければなりません")
    t = np.linspace(0, 1, len(reference)) if depths is None else np.asarray(depths, float)
    if t.shape != (len(reference),) or t[0] != 0 or t[-1] != 1 or not np.all(np.diff(t) > 0):
        raise ValueError("初期の自由壁の厚さ座標が不正です")
    t = t[:, None]
    shape = 4 * t * (1 - t)
    if tangent:
        # u = 1 - t, v = sqrt(u) と置くと、v=0 の端では厚さ方向の
        # 接線成分は 0 で、面内の長手方向の接線成分は recess*h となる。
        u = 1 - t
        shape += np.sqrt(u) * np.maximum(1 - 4 * u, 0) ** 2
    part = shape * recess * h / length
    if part.max() >= 1:
        raise ValueError("自由壁の移動先が隣の格子辺を越えます")
    return part[..., None]


def lip_fraction(depths, support, proximal, recess, *, distal):
    """付着開始辺より近位の腱下面の辺に平行に移す。上側 1/4 だけを変更する。

    係数は初期の弦で求めて変形の初期値にも使う。先端で u = 1 - t を
    v² と置くと主項は ±v で、放物線状の元の壁の接線方向には依存しない。
    """
    t = np.asarray(depths, float)
    if (
        type(distal) is not bool
        or recess not in RECESSES
        or recess <= 0
        or support.ndim != 4
        or support.shape[-1] != 3
        or len(support) not in (3, 5)
        or proximal.shape != support[-1, :, 0].shape
        or not np.isfinite(proximal).all()
        or not np.isfinite(support).all()
        or t.ndim != 1
        or len(t) < 3
        or t[0] != 0
        or t[-1] != 1
        or not np.all(np.diff(t) > 0)
        or t[-2] <= 0.75
    ):
        raise ValueError("付着開始辺での接線の計算条件を確認してください")
    h = np.linalg.norm(support[-1, :, 0] - support[0, :, 0], axis=-1)
    d = np.linalg.norm(proximal - support[-1, :, 0], axis=-1)
    if min(h.min(), d.min()) <= 0:
        raise ValueError("支持の厚みと腱の長手辺が必要です")
    u = (1 - t)[:, None]
    frac = recess * np.sqrt(u) * np.maximum(1 - 4 * u, 0) ** 2 * h / d
    if frac.max() >= 1:
        raise ValueError("付着端の移動が腱の長手辺を越えます")
    return ((-1 if distal else 1) * frac)[..., None]


def move_wall(position, fraction, wall_layers=0):
    """上下面と他の列には一切触れず、親の支持層の配置を写す。"""
    out = position.copy()
    out[1:-1, :, 0] += fraction[1:-1] * (position[1:-1, :, 1] - position[1:-1, :, 0])
    # 支持層の厚さ方向の分割だけを変える対照。後退後に、旧端点の物理座標を
    # 線形補間する。補間係数だけを内挿すると、骨面に勾配がある箇所で z がずれる。
    if (
        type(wall_layers) is not int
        or wall_layers not in (0, 2, 4)
        or (wall_layers and (wall_layers >= len(out) - 1 or (len(out) - 1) % wall_layers))
    ):
        raise ValueError("自由壁の形を保つには、元の分割より多い整数倍の層が必要です")
    if wall_layers:
        step = (len(out) - 1) // wall_layers
        for i in range(1, step):
            t = i / step
            out[i::step, :, 0] = (1 - t) * out[:-1:step, :, 0] + t * out[step::step, :, 0]
    return out


def add_layer(
    d,
    tendon,
    start,
    layers,
    modulus,
    *,
    fitted,
    subdivisions=8,
    profile="uniform",
    grade="constant",
    recess=0.0,
    compression=0.0,
    distortion=0.0,
):
    """下面を P2 に固定し、上面は腱の下面と節点を共有する完全接着の HEX8。"""
    top_ids = tendon.nodes[0, :, start:]
    top = tendon.reference[0, :, start:]
    bottom = support_base(top, subdivisions) if fitted else bone_side(top)
    xyz = np.linspace(bottom, top, layers + 1).round(11)
    if recess:
        xyz = move_wall(xyz, wall_fraction(xyz, recess)).round(11)
    new = np.arange(d.n + 1, d.n + 1 + np.prod(xyz[:-1].shape[:-1])).reshape(xyz[:-1].shape[:-1])
    ids = np.concatenate([new, top_ids[None]])
    faces = np.stack([ids[:, :-1, :-1], ids[:, :-1, 1:], ids[:, 1:, 1:], ids[:, 1:, :-1]], axis=-1)
    elements = np.concatenate([faces[:-1], faces[1:]], axis=-1).reshape(-1, 8)
    mat = tag(d.mat, "material", type="neo-Hookean", id=len(d.mat) + 1, name="interface")
    tag(mat, "density", DENSITY)
    varying = profile != "uniform" or grade != "constant"
    if varying:
        tag(mat, "E", "interface_modulus", type="map")
    else:
        tag(mat, "E", modulus)
    tag(mat, "v", 0.30)
    if compression:
        tag(mat, "fs_compression", float(compression))
    if distortion:
        tag(mat, "fs_distortion", float(distortion))
    d.mesh_part("interface", xyz[:-1], ids, elements, faces.reshape(len(ids), -1, 4), "hex8", None)
    X = np.concatenate([p[0] for p in d.pieces.values()])
    if not np.allclose(xyz, X[ids - 1], rtol=0, atol=1e-10):
        raise ValueError("中央索と付着層で節点が共有されていません")
    if varying:
        from .junction import Geometry

        # 要素ごとの平均ではなく FEHex8G8 の 8 点に直接与える。支持層の共有面に
        # 追加の要素、節点、圧力、ばねを置かない。
        material = Geometry(X, elements - 1, ids - 1, grade=grade)
        values = modulus * material.profile(profile)
        data = d.root.find("MeshData")
        if data is None:
            data = tag(d.root, "MeshData")
            d.root.remove(data)
            d.root.insert(list(d.root).index(d.domains) + 1, data)
        curve = tag(
            data, "ElementData", name="interface_modulus", elem_set="interface", data_type="scalar", format="MAT_POINTS"
        )
        for i, row in enumerate(values, 1):
            tag(curve, "elem", row, lid=i)
    else:
        gradients(X[elements - 1])
    return Sheet("interface", float((top - bottom)[..., 2].min()), ids, xyz, 0)
