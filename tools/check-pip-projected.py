"""正部を取る位置を替え、圧力と隙間の局所的な相補条件を検算する接触対照。"""

from __future__ import annotations

import argparse
import ctypes
import os
import runpy
import subprocess
import tempfile
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, coo_matrix

HERE = Path(__file__).parent
weighted = runpy.run_path(str(HERE / "check-pip-weighted.py"))
strip = weighted["strip"]


@cache
def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "augmented.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "pip-projected-contact.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        fun = ctypes.CDLL(str(path)).patch_projected
    f = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    i, d = ctypes.c_int, ctypes.c_double
    fun.argtypes = [i, ids, f, i, f, i, d, f, d, i, f, ctypes.c_void_p]
    fun.restype = None
    return fun


@dataclass
class State:
    body: object
    area: np.ndarray
    residual: np.ndarray
    traction: np.ndarray
    measures: np.ndarray
    tangent: object
    constant: float

    @property
    def law(self):
        return self.residual / self.area

    @property
    def error(self):
        return np.hypot(self.body.error, np.linalg.norm(self.residual))

    @property
    def settled(self):
        return self.error < 1e-9 and np.max(abs(self.law)) < 1e-8


class Projected(weighted["Weak"]):
    """変位に加えて主面の全節点で符号付きの補助変数を解く。作用する面圧だけを非負にする。"""

    integration_kernel = staticmethod(kernel)

    def __init__(self, *args, lumped=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lumped = lumped
        self.all_dofs = np.ones(self.count, dtype=bool)
        self.rows, self.cols = [a.ravel() for a in np.broadcast_arrays(self.faces[:, :, None], self.faces[:, None, :])]

    def evaluate_mixed(self, x, p, c, *, tangent=True):
        body = self.evaluate(x, solid_only=True, tangent=tangent)
        p = np.ascontiguousarray(p, dtype=float)
        if p.shape != (self.count,) or not np.isfinite(p).all() or not 0 < c < np.inf:
            raise ValueError("未定乗数または増強係数が不正です")
        out = np.zeros((len(self.faces), 32))
        patch = np.zeros((len(self.faces), 4, 4, 16)) if tangent else None
        self.integrate(
            len(self.faces),
            self.faces,
            body.x,
            len(self.triangles),
            self.triangles,
            self.order,
            self.radius,
            p,
            c,
            int(self.lumped),
            out,
            patch.ctypes.data if tangent else None,
        )

        def total(arr):
            return np.bincount(self.faces.ravel(), arr.ravel(), minlength=self.count)

        area = total(out[:, 8:12])
        if not np.isfinite(out).all() or np.any(area <= 0):
            raise FloatingPointError("主面が不正です")
        residual = total(out[:, 12:16])
        body.contact[: self.count] = np.stack([total(out[:, 16 + j : 28 : 3]) for j in range(3)], axis=1)
        measures = np.column_stack([out[:, :8], out[:, 28:32]])
        body.pressure[:, :3] = measures[:, :3]
        body.pressure[:, 4] = measures[:, 3]
        K = None
        if tangent:
            take = self.free_pairs
            np.add.at(body.tangent.data, self.k_face[take], patch[..., :9].reshape(-1, 3, 3)[take])

            def assemble(a):
                free = self.ix >= 0
                return coo_matrix(
                    (a.ravel()[free], (self.ix[free], self.iy[free])), shape=(body.tangent.shape[0], self.count)
                ).tocsc()

            B = assemble(patch[..., 9:12])
            D = assemble(patch[..., 12:15].swapaxes(1, 2)).T
            M = coo_matrix((patch[..., 15].ravel(), (self.rows, self.cols)), shape=(self.count, self.count)).tocsc()
            K = bmat([[body.tangent, B], [D, M]], format="csc")
            K.eliminate_zeros()
        return State(body, area, residual, p, measures, K, c)

    def mixed_solve(self, initial, c, *, p0=None, maxit=50, trace=False):
        x = np.ascontiguousarray(initial, dtype=float).reshape(-1, 3)
        p = np.zeros(self.count) if p0 is None else p0.copy()
        path = []
        for _ in range(maxit + 1):
            s = self.evaluate_mixed(x, p, c)
            if trace:
                print(len(path), s.error, s.body.error, np.max(abs(s.law)), p.min(), p.max(), flush=True)
            if s.settled:
                if p.max() >= c * self.radius:
                    raise ValueError("圧力の探索範囲が不足しています")
                return s, path
            if len(path) >= maxit:
                break
            rhs = -np.r_[s.body.residual, s.residual]
            step = self.linear(s.tangent, rhs, self.all_dofs)
            dx = step[: -self.count].reshape(-1, 3)
            dp = step[-self.count :]
            for j in range(15):
                f = 2.0**-j
                y = x.copy()
                y[self.movable] += f * dx
                q = p + f * dp
                try:
                    trial = self.evaluate_mixed(y, q, c, tangent=False)
                except FloatingPointError:
                    continue
                if trial.error <= (1 - 1e-4 * f) * s.error or trial.settled:
                    path.append((s.error, int((s.measures[:, 1] > 0).sum()), f))
                    x, p = y, q
                    break
            else:
                raise RuntimeError(f"正部の積分後の釣り合いが停滞しました {s.error:.6g} N")
        raise RuntimeError(f"変位・圧力の反復を打ち切りました {s.error:.6g} N")


def result(s, ref, patch, i, first, seed):
    if not s.settled:
        raise ValueError("変位・圧力の釣り合いが未達です")
    data, forces = strip["measure"](patch, s.body, ref, i, first, seed)
    del data["penalty_N_mm"]
    m = s.measures
    load = m[:, 1].sum()
    # 釣り合いと独立に、定数と補助圧力を試験関数として射影恒等式を確認。
    area_error = m[:, 11].sum() - load
    l2 = (s.area @ s.traction**2) if patch.lumped else m[:, 10].sum()
    projection = l2 - m[:, 9].sum()
    product = m[:, 3].sum() - m[:, 9].sum() - s.constant * m[:, 8].sum()
    if not np.allclose(
        [area_error, projection, product], [s.residual.sum(), s.traction @ s.residual, 0], atol=2e-10, rtol=1e-11
    ):
        raise ValueError(f"圧力の積分恒等式が不一致です {area_error}, {projection}, {product}")
    return dict(
        **data,
        lambda_min_MPa=s.traction.min(),
        lambda_max_MPa=s.traction.max(),
        peak_sample_pressure_MPa=m[:, 6].max(),
        projection_error_MPa=np.max(abs(s.law)),
        projection_error_N=np.linalg.norm(s.residual),
        constant_test_N=area_error,
        multiplier_test_N2_mm2=projection,
        product_error_N2_mm2=product,
        integrated_complementarity_N_mm=m[:, 8].sum(),
        local_complementarity_N_mm=m[:, 4].sum(),
        loaded_open_side_N=m[:, 5].sum(),
        loaded_open_fraction=m[:, 5].sum() / load if load else None,
        weighted_abs_gap_mm=m[:, 4].sum() / load if load else None,
        loaded_open_peak_mm=m[:, 7].max(),
    ), forces


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    for k in ("width", "depth", "length", "parts"):
        p.add_argument("--" + k, type=int, choices=(1, 2, 4, 8), default=1)
    p.add_argument("--order", type=int, choices=(2, 4, 8), default=4)
    p.add_argument(
        "--constant", type=float, choices=(25, 50, 100, 200, 400, 800, 1600, 3200), default=200, help="増強係数 MPa/mm"
    )
    p.add_argument("--poses", nargs="+")
    p.add_argument("--full-pivot", action="store_true")
    p.add_argument("--lumped", action="store_true", help="乗数の質量行列を行和で対角化する対照")
    args = p.parse_args()
    weighted["experiment"](args, patch_type=Projected, evaluate=result, name="projected", extra={"lumped": args.lumped})


if __name__ == "__main__":
    main()
