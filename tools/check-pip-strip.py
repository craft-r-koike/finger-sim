"""中央索の切り出し立体を同一材料・同一端面運動で細分し、姿勢ごとに独立に再平衡させる診断。"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import runpy
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import bsr_matrix
from scipy.sparse.linalg import LinearOperator, gmres, splu

from fingersim.fem.pip.bone_control import control
from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.geometry import bones
from fingersim.fem.pip.normal import bound_gap

HERE = Path(__file__).parent
window = runpy.run_path(str(HERE / "check-pip-window.py"))
quad = runpy.run_path(str(HERE / "check-pip-quadrature.py"))


@cache
def backend():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "patch.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "pip-contact-patch.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        dll = ctypes.CDLL(str(path))
    d = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    idx = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    i, val, ptr = ctypes.c_int, ctypes.c_double, ctypes.c_void_p
    dll.patch_solid.argtypes = [i, idx, d, idx, d, d, d, val, val, val, d, ptr, d]
    dll.patch_solid.restype = i
    dll.patch_solid_points.argtypes = dll.patch_solid.argtypes
    dll.patch_solid_points.restype = i
    dll.patch_solid_rule.argtypes = [i, *dll.patch_solid.argtypes]
    dll.patch_solid_rule.restype = i
    dll.patch_compression_rule.argtypes = [*dll.patch_solid_rule.argtypes[:-3], val, d, ptr, d]
    dll.patch_compression_rule.restype = i
    dll.patch_matrix_rule.argtypes = [*dll.patch_compression_rule.argtypes[:-3], val, d, ptr, d]
    dll.patch_matrix_rule.restype = i
    dll.patch_surface.argtypes = [i, idx, d, idx, i, d, i, val, d, d, ptr, d]
    dll.patch_surface.restype = None
    dll.patch_rigid.argtypes = [*dll.patch_surface.argtypes, idx]
    dll.patch_rigid.restype = None
    return dll


def refine(array, factors):
    """(厚み, 幅, 長手) の 3 方向。親要素の三重線形場を正確に保つ。"""
    x = np.asarray(array, float)
    if len(factors) != 3 or x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError("格子と分割数が不一致です")
    for axis, n in enumerate(factors):
        if axis == 1 and isinstance(n, tuple):
            if len(n) != x.shape[1] - 1:
                raise ValueError("幅方向の分割数が不一致です")
            # 幅方向の親要素ごとに分割数を選ぶ。共有する辺には常に同じ節点を置く。
            parts = [refine(x[:, j : j + 2], (1, k, 1))[:, :-1] for j, k in enumerate(n)]
            x = np.concatenate([*parts, x[:, -1:]], axis=1)
            continue
        if n not in (1, 2, 4, 8, 16, 32, 64, 128):
            raise ValueError("細分は二のべき乗で指定してください")
        if n == 1:
            continue
        # 隣接セルの平均で元の端の座標を丸めない。
        z = np.moveaxis(x, axis, 0)
        t = np.arange(1, n)[:, None, None, None] / n
        result = np.empty(((len(z) - 1) * n + 1, *z.shape[1:]))
        result[::n] = z
        for j in range(1, n):
            result[j::n] = z[:-1] * (1 - t[j - 1]) + z[1:] * t[j - 1]
        x = np.moveaxis(result, 0, axis)
    return np.ascontiguousarray(x)


def connectivity(grid):
    q = np.stack([grid[:, :-1, :-1], grid[:, :-1, 1:], grid[:, 1:, 1:], grid[:, 1:, :-1]], -1)
    cells = np.concatenate([q[:-1], q[1:]], -1)
    return cells.reshape(-1, 8), np.ascontiguousarray(q[0, ..., ::-1].reshape(-1, 4))


def separator_order(nodes):
    """長い軸の中央の 1 列を後に解く。節点の 3 成分を隣接させる。"""
    axis = int(np.argmax(nodes.shape))
    if nodes.size <= 4 or nodes.shape[axis] <= 2:
        return nodes.ravel()
    k = nodes.shape[axis] // 2
    left, middle, right = np.split(nodes, [k, k + 1], axis)
    return np.concatenate([separator_order(block) for block in (left, right, middle)])


def sparsity(cells, faces, grid, movable):
    ids = np.full(grid.size, -1, dtype=np.int32)
    ids[movable] = np.arange(len(movable))

    def pairs(conn):
        m = ids[conn].astype(np.int64)
        return np.where((m[:, :, None] >= 0) & (m[:, None, :] >= 0), m[:, :, None] * len(movable) + m[:, None, :], -1)

    pairs_a, pairs_b = pairs(cells), pairs(faces)
    keys, ix = np.unique(np.concatenate([[-1], pairs_a.ravel(), pairs_b.ravel()]), return_inverse=True)
    ix = ix[1:].astype(np.int32) - 1
    i, j = np.divmod(keys[1:], len(movable))
    start = np.cumsum(np.r_[0, np.bincount(i, minlength=len(movable))]).astype(np.int32)
    return ix[: pairs_a.size], ix[pairs_a.size :], j.astype(np.int32), start


@dataclass
class State:
    x: np.ndarray
    internal: np.ndarray
    contact: np.ndarray
    free: np.ndarray
    volume: np.ndarray
    pressure: np.ndarray
    tangent: bsr_matrix | None

    @property
    def residual(self):
        return (self.internal + self.contact)[self.free].ravel()

    def increment(self, solution):
        return solution.reshape(-1, 3)

    @property
    def error(self):
        return np.linalg.norm(self.residual)


class Patch:
    """全幅・厚さ全体を含む。両端の全節点以外は 3 自由度とも未知。"""

    def __init__(self, coarse, triangles, factors=(1, 1, 1), *, order=4, inherited=True, radius=1.2, reference=None):
        if order not in (2, 4, 8) or not 0 < radius < np.inf:
            raise ValueError("積分次数・探索半径が不正です")
        self.dll = backend()
        self.radius = radius
        self.order = order
        self.factors = factors
        self.triangles = np.ascontiguousarray(triangles, dtype=float)
        X = refine(coarse, factors)
        if reference is not None:
            # 細分点で幾何を評価し直す試験。元の端面運動、線維方向と係数を保つ。
            reference = np.ascontiguousarray(reference, dtype=float)
            if (
                not inherited
                or reference.shape != X.shape
                or not np.array_equal(reference[:, :, [0, -1]], X[:, :, [0, -1]])
                or not np.allclose(np.diff(reference, axis=0), np.diff(X, axis=0), atol=5e-15, rtol=0)
            ):
                raise ValueError("参照形状の端面または厚みが異なります")
            X = reference
        if (
            self.triangles.shape[1:] != (3, 3)
            or min(X.shape[:3]) < 2
            or X.shape[2] < 3
            or not all(np.isfinite(v).all() for v in (self.triangles, X))
        ):
            raise ValueError("三角形と立体の参照位置が不正です")
        self.shape = X.shape
        self.X = X.reshape(-1, 3)
        grid = self.grid = np.arange(len(self.X), dtype=np.int32).reshape(X.shape[:3])
        cells, faces = connectivity(grid)
        self.cells, self.faces = cells, faces
        self.nested = grid.size > 10000
        self.movable = separator_order(grid[:, :, 1:-1]) if self.nested else grid[:, :, 1:-1].ravel()
        self.k_solid, self.k_face, self.col, self.row = sparsity(cells, faces, grid, self.movable)
        self.grad, self.dv = map(np.ascontiguousarray, gradients(self.X[cells]))
        axes = [np.repeat(np.arange(size - 1), n) for size, n in zip(coarse.shape[:3], factors, strict=True)]
        self.owner = np.column_stack([v.ravel() for v in np.meshgrid(*axes, indexing="ij")])
        self.parent = np.ravel_multi_index(self.owner.T, np.subtract(coarse.shape[:3], 1))
        if inherited:
            # 同じ材料軸を使い、小要素ごとに線維を定義し直さない。
            d = np.diff(coarse, axis=2)[:-1, :-1].reshape(-1, 3)[self.parent]
        else:
            d = self.X[cells[:, 1]] - self.X[cells[:, 0]]
        self.axis = np.ascontiguousarray(d / np.linalg.norm(d, axis=1, keepdims=True))
        E, nu, self.ksi = 6.0, 0.3, 144.0
        self.mu, self.lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        # 接触面の基準面積と体積。親の基準係数を継承するか、各小要素で再算定。
        base = coarse if inherited else X
        ids = np.arange(np.prod(base.shape[:3]), dtype=np.int32).reshape(base.shape[:3])
        solids, surfaces = connectivity(ids[:2])
        volumes = gradients(base.reshape(-1, 3)[solids])[1].sum(1)
        coeff = quad["stiffness"](base.reshape(-1, 3)[surfaces], 4, 21 * E / (len(base) - 1), volumes, True)
        self.stiffness = np.ascontiguousarray(coeff[self.parent[: len(faces)]] if inherited else coeff)
        self.parent_surface = self.parent[: len(faces)]

    def evaluate(self, x, multiplier=1.0, *, tangent=True, solid_only=False):
        x = np.ascontiguousarray(x, dtype=float).reshape(-1, 3)
        if x.shape != self.X.shape or not np.isfinite(x).all() or not 0 < multiplier < np.inf:
            raise ValueError("立体の節点または倍率の不一致です")
        internal, contact = np.zeros_like(x), np.zeros_like(x)
        volume = np.zeros((len(self.cells), 3))
        surface = np.zeros((len(self.faces), 5))
        entries = np.zeros((len(self.col), 3, 3)) if tangent else None
        matrix = entries.ctypes.data if tangent else None
        if self.axis.shape == (len(self.cells), 3):
            solid = self.dll.patch_solid
        elif self.axis.shape == (len(self.cells), 8, 3):
            if not np.allclose(np.linalg.norm(self.axis, axis=-1), 1.0, atol=1e-12, rtol=0):
                raise ValueError("全積分点に有限の単位線維方向が必要です")
            solid = self.dll.patch_solid_points
        else:
            raise ValueError("要素数または積分点数が線維方向の数と一致しません")
        err = solid(
            len(self.cells),
            self.cells,
            x,
            self.k_solid,
            self.grad,
            self.dv,
            self.axis,
            self.mu,
            self.lam,
            self.ksi,
            internal,
            matrix,
            volume,
        )
        if err:
            raise FloatingPointError("体積比が非正または線維ひずみが過大です")
        if not solid_only:
            self.dll.patch_surface(
                len(self.faces),
                self.faces,
                x,
                self.k_face,
                len(self.triangles),
                self.triangles,
                self.order,
                self.radius,
                self.stiffness * multiplier,
                contact,
                matrix,
                surface,
            )
        n = len(self.movable) * 3
        K = bsr_matrix((entries, self.col, self.row), shape=(n, n)) if tangent else None
        return State(x, internal, contact, self.movable, volume, surface, K)

    def solve(self, initial, multiplier, *, tol=1e-9, maxit=35):
        x = np.ascontiguousarray(initial, dtype=float).reshape(-1, 3)
        accepted = []
        lu = None
        for _ in range(maxit + 1):
            state = self.evaluate(x, multiplier)
            err = state.error
            if err < tol:
                return state, accepted
            if len(accepted) == maxit:
                break
            # 大きい立体では前回の LU を前処理だけに使う。現配置の接線での
            # 線形残差が基準に達しなければ完全に分解し直す。
            rhs = -state.residual
            if self.nested and lu is not None:
                pre = LinearOperator(state.tangent.shape, matvec=lu.solve, dtype=float)
                dx, failed = gmres(state.tangent, rhs, M=pre, rtol=1e-9, restart=10, maxiter=1)
                del pre
                if failed:
                    lu = None
            if lu is None:
                lu = splu(
                    state.tangent.tocsc(),
                    permc_spec=getattr(self, "ordering", "NATURAL" if self.nested else "MMD_AT_PLUS_A"),
                )
                dx = lu.solve(rhs)
            pred = np.linalg.norm(state.tangent @ dx.ravel() + state.residual)
            dx = state.increment(dx)
            # 次の反復の接線を組む前に、この配置だけに属する行列と応答を解放する。
            del state
            if not np.isfinite(pred) or pred > 1e-7 * err:
                raise RuntimeError("線形化した釣り合いの残差が過大です")
            if not self.nested:
                lu = None
            for j in range(14):
                t = 2.0 ** (-j)
                y = x.copy()
                y[self.movable] += dx * t
                try:
                    trial = self.evaluate(y, multiplier, tangent=False)
                except FloatingPointError:
                    continue
                if trial.error < (1 - 1e-4 * t) * err:
                    accepted.append((err, t))
                    x = y
                    break
            else:
                raise RuntimeError(f"Newton 方向で残差を下げられません {err:g} N")
        raise RuntimeError(f"Newton 法が収束しません {err:g} N")


def axial(patch, state, level):
    """体積・ひずみエネルギーを別の実装で照合。元の材料列 27～55 の線維応力を測る。"""
    from fingersim.fem.pip.constitutive import regional_fields, response

    width = (patch.grid.shape[2] - 1) // patch.factors[2]
    r = patch.owner[:, 2] - width // 2
    mask = (r >= -15 * 2**level) & (r < 14 * 2**level)
    if not mask.any():
        raise ValueError("応力を照合する範囲がありません")
    axial = total = 0.0
    for j in range(0, len(patch.cells), 1536):
        sl = slice(j, j + 1536)
        F = (state.x - patch.X)[patch.cells[sl]].transpose(0, 2, 1)[:, None] @ patch.grad[sl] + np.eye(3)
        S, W = response(F, patch.axis[sl], 6.0, 0.3, 144.0)
        dv = patch.dv[sl]
        if not np.allclose((W * dv).sum(1), state.volume[sl, 1], atol=1e-11, rtol=1e-10) or not np.allclose(
            np.linalg.det(F).min(axis=1), state.volume[sl, 0], atol=1e-11, rtol=1e-10
        ):
            raise ValueError("体積比・弾性エネルギーの再計算が一致しません")
        if mask[sl].any():
            z = next(regional_fields(F, patch.axis[sl], S, W, dv, {"center": mask[sl]}))
            axial += z["mean_axial_MPa"] * z["volume_mm3"]
            total += z["volume_mm3"]
    return axial / total


def measure(patch, state, ref, i, first, seed, *, inserted=None):
    from fingersim.fem.pip.geometry import rotate

    angle = float(ref.case.angles[i] if inserted is None else inserted[1])
    p2 = bones()[1]
    lower = state.x[patch.faces]
    gap = bound_gap(lower, patch.triangles, 0.031, patch.radius)
    other = bound_gap(lower, rotate(p2.vertices, angle)[p2.faces], 0.031, patch.radius)
    if other["state"] != "within" or other["lower_mm"] > 1e-9 or other["upper_mm"] > 0.000051:
        raise ValueError("切り出した中央索が中節骨に接触する可能性があります")
    width = patch.grid.shape[2] - 1
    pressure = state.pressure
    if pressure[:, 1].reshape(-1, width)[:, [0, -1]].any():
        raise ValueError("両端に接触が生じています")
    stats = window["face_metrics"]
    area, load, peak, potential, squared = pressure.T
    levels = ref.load.shape[2]
    n = patch.factors[2]
    own = stats(area.reshape(-1, width), load.reshape(-1, width), first * n, levels * n)
    size = int(patch.parent_surface.max()) + 1
    mapped = [
        np.bincount(patch.parent_surface, weights=v, minlength=size).reshape(-1, width // n) for v in (area, load)
    ]
    coarse = stats(*mapped, first, levels)
    # 自動細分でしか存在しない時刻には、親の指定姿勢の数値を流用しない。
    whole = stats(ref.area[i], ref.load[i], 0, levels) if inserted is None else {}
    phase = "preload" if i < ref.case.preload else "flexion" if i <= ref.case.angles.argmax() else "extension"
    result = dict(
        step=i if inserted is None else None,
        phase=phase,
        angle_deg=angle,
        time=ref.case.times[i] if inserted is None else inserted[0],
        **own,
        **{"parent_" + k: v for k, v in whole.items()},
        **{"grouped_" + k: v for k, v in coarse.items()},
        effective_area_mm2=load.sum() ** 2 / squared.sum() if load.sum() else 0,
        normal_lower_mm=gap["lower_mm"],
        normal_upper_mm=gap["upper_mm"],
        p2_upper_mm=other["upper_mm"],
        normal_status=gap["state"],
        solver_peak_mm=peak.max(),
        penalty_N_mm=potential.sum(),
        solver_error_N=state.error,
        minimum_J=state.volume[:, 0].min(),
        elastic_N_mm=state.volume[:, 1].sum(),
        mean_axial_MPa=axial(patch, state, ref.case.level),
        max_field_error_mm=np.abs(state.x - seed.reshape(-1, 3)).max(),
    )
    net = -state.contact.sum(0)
    moment = -np.cross(state.x, state.contact).sum(0)
    result.update({f"p1_force_{k}_N": v for k, v in zip("xyz", -net, strict=True)})
    forces = []
    ends = patch.grid[:, :, [0, -1]].transpose(2, 0, 1).reshape(2, -1)
    for name, idx in zip(("left", "right"), ends, strict=True):
        if not np.array_equal(state.x[idx], seed.reshape(-1, 3)[idx]):
            raise ValueError("境界条件の不一致")
        reaction = state.internal[idx] + state.contact[idx]
        forces.append(reaction)
        F = reaction.sum(0)
        M = np.cross(state.x[idx], reaction).sum(0)
        net += F
        moment += M
        for j, k in enumerate("xyz"):
            result[f"{name}_force_{k}_N"] = F[j]
            result[f"{name}_moment_{k}_N_mm"] = M[j]
    result["force_residual_N"] = np.linalg.norm(net)
    result["moment_residual_N_mm"] = np.linalg.norm(moment)
    if result["force_residual_N"] > 0.01 or result["moment_residual_N_mm"] > 0.04:
        raise ValueError("反力・モーメントの残差が基準を超えています")
    return result, np.array(forces)


def history(d, meshes, positions, reactions, rows):
    from fingersim.fem.pip.mechanics import work_steps
    from fingersim.fem.pip.surfaces import penetration, swept

    if len(rows) != len(d.times):
        raise ValueError("指定時刻が不足しています")
    work = np.zeros(len(rows))
    variation = 0.0
    for k, (name, j) in enumerate([("left", 0), ("right", -1)]):
        current = positions[:, :, :, j].reshape(len(rows), -1, 3)
        inc = work_steps(reactions[:, k], current)
        variation += abs(inc).sum()
        cumulative = np.r_[0.0, inc.cumsum()]
        work += cumulative
        for r, w in zip(rows, cumulative, strict=True):
            r[name + "_work_N_mm"] = w
    energy = np.array([r["elastic_N_mm"] for r in rows])
    delta = work - energy + energy[0]
    ratio = np.max(abs(delta)) / variation
    surface, depth, _ = penetration(d, {"central": positions}, bone_meshes=meshes)
    swept_mid = swept(d, {"central": positions}, bone_meshes=meshes)
    gaps = [
        dict(
            step=r["step"],
            group="p1_dorsal__central",
            angle_deg=r["angle_deg"],
            limit_mm=0.031,
            solver_peak_mm=r["solver_peak_mm"],
            lower_mm=r["normal_lower_mm"],
            upper_mm=r["normal_upper_mm"],
            state=r["normal_status"],
        )
        for r in rows
    ]
    audit = window["local_checks"](gaps, surface, swept_mid, ratio)
    for j, r in enumerate(rows):
        r.update(
            accepted=audit["accepted"],
            violations=audit["violations"],
            work_N_mm=work[j],
            work_variation_N_mm=variation,
            work_residual_N_mm=delta[j],
            peak_work_fraction=ratio,
            surface_depth_mm=depth[j],
        )
    return dict(checks=audit, surface=surface, swept=swept_mid, peak_work_fraction=ratio)


def locate(c, poses):
    if not poses:
        return list(range(len(c.times)))
    requested = set(poses)
    steps = []
    for i, t in enumerate(c.angles):
        if i < c.preload:
            continue
        key = ("f" if i <= c.angles.argmax() else "e") + f"{t:g}"
        if key in requested:
            steps.append(i)
            requested.remove(key)
    if requested:
        raise ValueError("未登録の屈伸姿勢です")
    return steps


def run(args):
    from fingersim.fem.pip.constitutive import material

    ref = window["read_reference"](args.parent)
    c = ref.case
    if c.layer_spacing != "uniform" or c.mu != 0:
        raise ValueError("無摩擦・厚さ等分の中央索が必要です")
    first, end = window["span_indices"](ref, args.span)
    coarse = ref.grid[:, :, first : end + 1]
    d, _ = window["build"](ref, args.span, c.layers, "uniform")
    if (
        material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or not c.tensor_penalty
        or c.contact_points != 4
        or float(d.contact[0].findtext("penalty")) != 21 / c.layers
    ):
        raise ValueError("材料または法線係数の登録の不一致")
    if args.parts == 1 and args.pn:
        raise ValueError("三次補間には 2 分割以上が必要です")
    meshes = None
    if args.parts > 1:
        from fingersim.fem.pip.bone_control import check_intersections

        selected = control(args.parts, args.pn)
        meshes = (selected.bone, bones()[1])
        check_intersections(selected.bone)
    bone = (meshes or bones())[0]
    factors = (args.depth, args.width, args.length)
    patch = Patch(
        coarse,
        bone.vertices[bone.faces],
        factors,
        order=args.order,
        radius=float(d.contact[0].findtext("search_radius")),
        inherited=not args.rebuild,
    )
    steps = locate(c, args.poses)
    multipliers = sorted(set(args.penalties), key=lambda k: (k < 1, k))
    if len(multipliers) != len(args.penalties):
        raise ValueError("同一倍率の試験が重複しています")
    base = dict(
        parent=c.key,
        parent_xplt_sha256=ref.source["xplt_sha256"],
        span=args.span,
        depth=args.depth,
        width=args.width,
        length=args.length,
        order=args.order,
        bone_parts=args.parts,
        pn=args.pn,
        material="rebuilt" if args.rebuild else "inherited",
    )
    rows = {k: [] for k in multipliers}
    args.out.mkdir(parents=True, exist_ok=False)
    positions = {}
    forces = {k: [] for k in multipliers}
    for k in multipliers:
        positions[k] = np.lib.format.open_memmap(
            args.out / f"positions-{k:g}.npy", mode="w+", dtype=np.float64, shape=(len(steps), *patch.shape)
        )
    with (args.out / "source.json").open("x") as f:
        json.dump(
            dict(conditions=base, grid=patch.shape, penalties=multipliers, steps=steps, parent=ref.source), f, indent=2
        )
    for idx, i in enumerate(steps):
        seed = refine(coarse + ref.displacement[i, :, :, first : end + 1], factors)
        x = seed
        for k in multipliers:
            if k < 1:
                x = positions[1][idx] if 1 in multipliers else seed
            state, path = patch.solve(x, k)
            r, force = measure(patch, state, ref, i, first, seed)
            rows[k].append(dict(**base, penalty=k, iterations=len(path), **r))
            forces[k].append(force)
            positions[k][idx] = state.x.reshape(patch.shape)
            if i >= c.preload and ("f" if i <= c.angles.argmax() else "e") + f"{c.angles[i]:g}" in args.maps:
                np.savez_compressed(
                    args.out / f"face-{i}-{k:g}.npz",
                    metrics=state.pressure,
                    stiffness=patch.stiffness * k,
                    contact=state.contact,
                )
            x = state.x
            del state
        print(i, c.angles[i], *[f"{k:g}={rows[k][-1]['p95_MPa']}" for k in multipliers], flush=True)
    audits = {}
    for k in multipliers:
        positions[k].flush()
        if not args.poses:
            audits[k] = history(d, meshes, positions[k], np.array(forces[k]), rows[k])
            print(k, audits[k]["checks"], flush=True)
        else:
            for r in rows[k]:
                r.update(accepted=False, violations="snapshots_only")
        np.save(args.out / f"reactions-{k:g}.npy", np.array(forces[k]))
    with (args.out / "strip.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, list(rows[multipliers[0]][0]), lineterminator="\n")
        writer.writeheader()
        for k in sorted(rows):
            writer.writerows(rows[k])
    with (args.out / "audit.json").open("x") as f:
        json.dump(audits, f, ensure_ascii=False, indent=2, allow_nan=False, default=lambda v: v.item())
    if any(not a["checks"]["accepted"] for a in audits.values()):
        raise SystemExit("単独検査の棄却があります。原因診断専用です")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--span", choices=tuple(window["SPANS"]), default="middle")
    for key in ("depth", "width", "length"):
        p.add_argument("--" + key, type=int, choices=(1, 2, 4, 8, 16), default=1)
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--penalties", type=float, choices=(0.5, 1, 2, 4, 8), nargs="+", default=[1.0, 2.0, 4.0, 8.0])
    p.add_argument("--parts", type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--pn", type=float, choices=(0, 0.5, 1), default=0.0)
    p.add_argument("--rebuild", action="store_true", help="小要素の辺から線維方向を作り直し、法線係数も再計算")
    p.add_argument("--poses", nargs="+", help="f66 e66 などに限定。往復の合格判定はしない")
    p.add_argument("--maps", nargs="+", default=["f27", "f45", "f66", "f75", "f77", "f90", "e66"])
    run(p.parse_args())


if __name__ == "__main__":
    main()
