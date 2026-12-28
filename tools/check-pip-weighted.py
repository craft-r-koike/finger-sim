"""中央索局所立体の接触圧を未知数にした対照。主面 Q1 の重み付き隙間を非貫入条件とする。"""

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
from scipy.sparse import bmat, coo_matrix
from scipy.sparse.linalg import splu

HERE = Path(__file__).parent
strip = runpy.run_path(str(HERE / "check-pip-strip.py"))
window = strip["window"]


@cache
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "weak.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "pip-weighted-contact.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(lib)).patch_weighted
    f = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    i = ctypes.c_int
    fn.argtypes = [i, i, ids, f, i, f, i, ctypes.c_double, f, f, ctypes.c_void_p, f]
    fn.restype = None
    return fn


@dataclass
class Mixed:
    body: object
    area: np.ndarray
    gap: np.ndarray
    traction: np.ndarray
    uncovered: np.ndarray
    law: np.ndarray
    active: np.ndarray
    measures: np.ndarray
    normal: object
    grad: object

    @property
    def error(self):
        return np.hypot(self.body.error, np.linalg.norm(self.law * self.area))

    @property
    def settled(self):
        return (
            self.body.error < 1e-9
            and np.max(abs(self.law)) < 1.0e-8
            and np.max(self.gap) < 1.0e-9
            and np.all(self.traction >= 0)
            and np.array_equal(self.active, self.traction > 0)
        )


class Weak(strip["Patch"]):
    """符号は g > 0 が圧縮、p ≥ 0。アルゴリズム係数 c は活動集合の判定だけに使う。"""

    integration_kernel = staticmethod(kernel)

    def __init__(self, *args, full_pivot=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.integrate = self.integration_kernel()
        self.count = self.grid[0].size
        m = np.full(len(self.X), -1, dtype=np.int32)
        m[self.movable] = np.arange(len(self.movable))
        self.outside = m[: self.count] < 0
        # 隣接ブロックを分離し、圧力自由度を同じ節点の変位の直後に置く。
        # 末尾に未定乗数だけをまとめると接触域全体が密なブロックになる。
        self.full_pivot = full_pivot
        order = m[strip["separator_order"](self.grid[:, :, 1:-1])]
        self.priority = np.argsort(order)
        self.dof = self.priority[m[: self.count]]
        # K_up と dG/du の疎行列添字。節点変位と面圧は別の自由度。
        i, j = np.broadcast_arrays(self.faces[:, :, None, None], self.faces[:, None, :, None])
        self.ix = (3 * m[i] + np.arange(3)).ravel()
        self.iy = np.repeat(j.ravel(), 3)
        self.free_pairs = self.k_face >= 0

    def evaluate_mixed(self, x, p, c, *, tangent=True):
        s = super().evaluate(x, solid_only=True, tangent=tangent)
        p = np.ascontiguousarray(p, dtype=float)
        if p.shape != (self.count,) or not np.isfinite(p).all() or not 0 < c < np.inf:
            raise ValueError("法線圧力または活動集合の係数が不正です")
        out = np.zeros((len(self.faces), 32))
        needed = np.empty(self.count)
        local = np.zeros((len(self.faces), 4, 4, 15)) if tangent else None
        self.integrate(
            len(self.faces),
            self.count,
            self.faces,
            s.x,
            len(self.triangles),
            self.triangles,
            self.order,
            self.radius,
            p,
            out,
            local.ctypes.data if tangent else None,
            needed,
        )
        if not np.isfinite(out).all():
            raise FloatingPointError("重み付き接触面の反転")

        def total(q):
            return np.bincount(self.faces.ravel(), q.ravel(), minlength=self.count)

        area, G, uncovered = map(total, [out[:, 8:12], out[:, 12:16], out[:, 28:32]])
        g = np.full(self.count, -self.radius)
        valid = needed.astype(bool)
        if np.any(area[valid] <= 0):
            raise FloatingPointError("重み付き面積がゼロです")
        g[valid] = G[valid] / area[valid]
        s.contact[: self.count] = np.stack([total(out[:, 16 + k : 28 : 3]) for k in range(3)], axis=1)
        active = p + c * g > 0
        law = p - np.maximum(p + c * g, 0)
        B = D = None
        if tangent:
            valid = self.free_pairs
            np.add.at(s.tangent.data, self.k_face[valid], local[..., :9].reshape(-1, 3, 3)[valid])

            def assemble(entries):
                take = self.ix >= 0
                return coo_matrix(
                    (entries.ravel()[take], (self.ix[take], self.iy[take])), shape=(s.tangent.shape[0], self.count)
                ).tocsc()

            B = assemble(local[..., 9:12])
            D = assemble(local[..., 12:15].swapaxes(1, 2)).T
        return Mixed(s, area, g, p, uncovered, law, active, out[:, :8], B, D)

    def direction(self, s):
        active = s.active
        if np.any(active & self.outside):
            raise RuntimeError("切断面に接触の未定乗数が現れました")
        # 非活動点の増分は -p。活動点では面積で割る前の G = 0 を線形化する。
        B = s.normal[:, active]
        D = s.grad[active, :]
        f = s.body.internal[self.movable].ravel() + B @ s.traction[active]
        rhs = -np.r_[f, (s.area * s.gap)[active]]
        K = bmat([[s.body.tangent.tocsc(), B], [D.tocsc(), None]], format="csc")
        step = self.linear(K, rhs, active)
        move = step[: len(f)].reshape(-1, 3)
        new = np.zeros_like(s.traction)
        new[active] = s.traction[active] + step[len(f) :]
        return move, new

    def linear(self, K, rhs, active):
        """連立方程式自体は変えず、消去順のみ選ぶ。元の順序と単位で残差を検算する。"""
        limit = 1e-7 * np.linalg.norm(rhs) + 1e-14
        if self.nested or not self.full_pivot:
            ids = (3 * self.priority[:, None] + np.arange(3)).ravel()
            order = np.argsort(np.r_[ids, 3 * self.dof[active] + 2.5])
            a = K[:, order][order, :]
            step = np.empty_like(rhs)
            # 圧力の対角は変位を先に消去した後に生じる。対角が小さい場合は
            # ピボットを選び直す。不安定なら通常の列内最大ピボットに戻す。
            for threshold in [1.0] if self.full_pivot else [1.0e-6, 1.0]:
                try:
                    lu = splu(a, permc_spec="NATURAL", diag_pivot_thresh=threshold)
                    step[order] = lu.solve(rhs[order])
                    del lu
                except RuntimeError:
                    continue
                if np.isfinite(step).all() and np.linalg.norm(K @ step - rhs) <= limit:
                    return step
        else:
            step = splu(K, permc_spec="MMD_AT_PLUS_A").solve(rhs)
            if np.isfinite(step).all() and np.linalg.norm(K @ step - rhs) <= limit:
                return step
        raise RuntimeError("変位・面圧の連立式が不整合です")

    def mixed_solve(self, initial, c, *, p0=None, maxit=50, trace=False):
        x = np.ascontiguousarray(initial, dtype=float).reshape(-1, 3)
        p = np.zeros(self.count) if p0 is None else p0.copy()
        path = []
        s = self.evaluate_mixed(x, p, c)
        for _ in range(maxit + 1):
            if trace:
                print(
                    len(path),
                    round(s.error, 10),
                    round(s.body.error, 10),
                    s.active.sum(),
                    p.min(),
                    p.max(),
                    s.gap.max(),
                    flush=True,
                )
            if s.settled:
                if np.any(s.uncovered[s.active] > 1.0e-12):
                    raise ValueError("活動する圧力の支持域に未投影領域があります")
                return s, path
            if len(path) >= maxit:
                break
            dx, target = self.direction(s)
            for j in range(13):
                a = 2.0 ** (-j)
                y = x.copy()
                y[self.movable] += a * dx
                q = (1 - a) * p + a * target
                try:
                    s2 = self.evaluate_mixed(y, q, c)
                except FloatingPointError:
                    continue
                if s2.error <= (1 - 1e-4 * a) * s.error or s2.settled:
                    path.append((s.error, int(s.active.sum()), a))
                    p, x, s = q, y, s2
                    break
            else:
                raise RuntimeError(f"混合接触の探索が停止しました {s.error:.4g}")
        raise RuntimeError("混合接触が収束しません")


def result(s, ref, patch, i, first, seed):
    if not s.settled or s.measures[:, 6].any():
        raise ValueError("接触の境界または釣り合いを確認できません")
    # 圧縮側・離隔側も含む支持域全体。正の圧力がある面積の削除はしない。
    s.body.pressure[:, :3] = s.measures[:, :3]
    s.body.pressure[:, 4] = s.measures[:, 3]
    data, forces = strip["measure"](patch, s.body, ref, i, first, seed)
    del data["penalty_N_mm"]
    mean = s.gap[s.active]
    load = s.measures[:, 1].sum()
    if not np.isclose(s.area @ s.traction, load, atol=1e-11, rtol=1e-11):
        raise ValueError("節点の未定乗数と面の法線荷重の不一致")
    return dict(
        **data,
        lambda_max_MPa=s.traction.max(),
        active_nodes=int(s.active.sum()),
        max_active_mean_gap_mm=np.max(np.abs(mean), initial=0.0),
        max_weighted_penetration_mm=np.max(s.gap, initial=0.0),
        kkt_error_MPa=np.max(np.abs(s.law)),
        integrated_complementarity_N_mm=np.dot(s.area * s.gap, s.traction),
        local_complementarity_N_mm=s.measures[:, 4].sum(),
        loaded_open_side_N=s.measures[:, 5].sum(),
        loaded_open_fraction=s.measures[:, 5].sum() / load if load else None,
        weighted_abs_gap_mm=s.measures[:, 4].sum() / load if load else None,
        loaded_open_peak_mm=s.measures[:, 7].max(),
    ), forces


def experiment(args, *, patch_type=Weak, evaluate=result, name="weighted", extra=None):
    from fingersim.fem.pip.constitutive import material
    from fingersim.fem.pip.geometry import bones

    ref = window["read_reference"](args.parent)
    c = ref.case
    first, end = window["span_indices"](ref, "middle")
    d, _ = window["build"](ref, "middle", c.layers, "uniform")
    if (
        material(d.mat.find("material[@name='central']")) != (0, 1, (6, 0.3, 144))
        or c.layer_spacing != "uniform"
        or c.mu != 0
        or not args.constant > 0
    ):
        raise ValueError("試験条件の不一致")
    surface = bones()[0]
    meshes = None
    if args.parts > 1:
        from fingersim.fem.pip.bone_control import check_intersections, control

        surface = control(args.parts, 1.0).bone
        check_intersections(surface)
        meshes = surface, bones()[1]
    coarse = ref.grid[:, :, first : end + 1]
    factors = (args.depth, args.width, args.length)
    options = {} if extra is None else extra
    patch = patch_type(
        coarse,
        surface.vertices[surface.faces],
        factors,
        order=args.order,
        full_pivot=args.full_pivot,
        radius=float(d.contact[0].findtext("search_radius")),
        **options,
    )
    steps = strip["locate"](c, args.poses)
    args.out.mkdir(parents=True, exist_ok=False)
    model = dict(
        parent=c.key,
        parent_xplt_sha256=ref.source["xplt_sha256"],
        depth=args.depth,
        width=args.width,
        length=args.length,
        constant_MPa_mm=args.constant,
        bone_parts=args.parts,
        order=args.order,
        **options,
    )
    with (args.out / "source.json").open("x") as f:
        json.dump(
            dict(model=model, steps=steps, parent=ref.source, grid=patch.shape, full_pivot=args.full_pivot), f, indent=2
        )
    states = np.lib.format.open_memmap(
        args.out / "positions.npy", mode="w+", dtype=np.float64, shape=(len(steps), *patch.shape)
    )
    rows = []
    supports = []
    for ix, i in enumerate(steps):
        seed = strip["refine"](coarse + ref.displacement[i, :, :, first : end + 1], factors)
        file = args.out / f"state-{i}.npz"
        try:
            s, path = patch.mixed_solve(seed, args.constant)
            r, force = evaluate(s, ref, patch, i, first, seed)
        except (ValueError, FloatingPointError, RuntimeError) as err:
            print("failed", i, str(err), flush=True)
            rows.append(dict(**model, step=i, angle_deg=c.angles[i], solved=False, failure=str(err)))
            continue
        states[ix] = s.body.x.reshape(patch.shape)
        detail = dict(gap=s.gap) if name == "weighted" else dict(projection_error=s.law)
        np.savez_compressed(file, traction=s.traction, **detail, area=s.area, measures=s.measures, iterations=path)
        supports.append(force)
        rows.append(dict(**model, **r, solved=True, failure="", iterations=len(path)))
        print(i, c.angles[i], len(path), r["p95_MPa"], r["normal_upper_mm"], r["weighted_abs_gap_mm"], flush=True)
    audit = {}
    states.flush()
    if len(supports) == len(rows) and not args.poses:
        np.save(args.out / "reactions.npy", np.array(supports))
        audit = strip["history"](d, meshes, states, np.array(supports), rows)
        for r in rows:
            r["local_checks_passed"] = r.pop("accepted")
        print(audit["checks"], flush=True)
    with (args.out / f"{name}.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (args.out / "audit.json").open("x") as f:
        json.dump(audit, f, allow_nan=False, indent=2, default=lambda v: v.item())
    if len(supports) != len(rows) or (audit and not audit["checks"]["accepted"]):
        raise SystemExit("未収束または棄却例があります。診断専用です")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    for name in ("depth", "width", "length"):
        p.add_argument("--" + name, type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument(
        "--constant",
        type=float,
        choices=(100, 200, 400),
        default=200.0,
        help="活動集合を選ぶ係数。圧力を定めるペナルティ剛性とは異なる",
    )
    p.add_argument(
        "--parts", type=int, choices=(1, 2, 4, 8), default=1, help="1 は元の骨、2 以上は三次補間した対照骨の分割数"
    )
    p.add_argument("--poses", nargs="+", help="調べる姿勢を限定。全往復の検査は行わない")
    p.add_argument("--full-pivot", action="store_true", help="全反復で列内の最大ピボットを使う対照")
    experiment(p.parse_args())


if __name__ == "__main__":
    main()
