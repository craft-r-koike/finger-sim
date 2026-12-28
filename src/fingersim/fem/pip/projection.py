"""両端変位を与えた中央索の局所試験。共変ひずみの補間だけを入れ替えて再平衡する。

FEBio 本体や EAS の内部変数を使わない。接触や外部荷重のないシェルの静解析に限る。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded
from scipy.sparse import coo_matrix

from .insertion import CORNERS

# 自然座標 r は長手、s は幅、t は厚さ。C の非対角は工学せん断に換算しない。
ROW, COL = np.array(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))).T
MULT = np.where(ROW == COL, 1, 2)
GAUSS = tuple(product((0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)), repeat=3))


def derivatives(p):
    a = np.where(CORNERS, p, 1 - np.asarray(p))
    return (2 * CORNERS - 1) * a[:, [1, 2, 0]] * a[:, [2, 0, 1]]


def projectors(p, projected):
    """共変計量 6 成分の二次形式 M。射影する tt、rt、st だけを指定する。"""

    def basis(r, s, t=0.5):
        d = derivatives((r, s, t)).T
        return d[ROW, :, None] * d[COL, None, :]

    if not set(projected) <= {"tt", "rt", "st"}:
        raise ValueError("置換できる成分は tt・rt・st です")
    r, s, t = p
    M = basis(r, s, t)
    if "tt" in projected:
        M[2] = sum((r if i else 1 - r) * (s if j else 1 - s) * basis(i, j)[2] for i, j in product((0, 1), repeat=2))
    if "rt" in projected:
        M[4] = (1 - s) * basis(0.5, 0)[4] + s * basis(0.5, 1)[4]
    if "st" in projected:
        M[5] = (1 - r) * basis(0, 0.5)[5] + r * basis(1, 0.5)[5]
    return (M + M.swapaxes(-2, -1)) / 2


def metric(A):
    return A.swapaxes(-2, -1) @ A


def unique(A):
    return A[..., ROW, COL]


def quadratic(x, M):
    """各セルの節点位置 x に関する計量とその一次微分。"""
    B = (M.reshape(48, 8) @ x).reshape(-1, 6, 24)
    h = (B @ x.reshape(-1, 24, 1))[..., 0]
    return h, 2 * B


@dataclass
class State:
    xyz: np.ndarray
    energy: float
    forces: np.ndarray
    residual: float
    geometric_j: float
    effective_j: float
    tangent: object
    iterations: int = 0


class Strip:
    """厚みの上下に 3 自由度ずつ。拘束は近位と遠位の二断面の全自由度。"""

    def __init__(self, reference, constants, projected=()):
        if (
            reference.ndim != 4
            or reference.shape[0] != 2
            or reference.shape[-1] != 3
            or min(reference.shape[1:3]) < 2
            or reference.shape[2] < 3
        ):
            raise ValueError("局所シェルの表裏と自由節点が必要です")
        self.reference = np.array(reference, dtype=float)
        self.E, self.nu, self.ksi = constants
        if not (self.E > 0 and -1 < self.nu < 0.5 and self.ksi >= 0 and np.all(np.isfinite(constants))):
            raise ValueError("局所シェルの材料定数が不正です")
        self.projected = frozenset(projected)
        n = reference.size // 3
        ids = np.arange(n).reshape(reference.shape[:-1])
        self.cells = np.stack(
            [ids[k, j : j + ids.shape[1] - 1, i : i + ids.shape[2] - 1] for i, j, k in CORNERS], -1
        ).reshape(-1, 8)
        self.free = np.ones(reference.shape, bool)
        self.free[:, :, [0, -1]] = False
        dofs = np.full(reference.shape, -1, dtype=int)
        dofs[self.free] = np.arange(self.free.sum())
        # 上下の節点を隣り合わせて帯幅を減らす。節点力や返す接線は元の節点順。
        self.order = dofs[:, :, 1:-1].transpose(1, 2, 0, 3).ravel()
        self.inverse = np.argsort(self.order)
        self.dofs = dofs.reshape(-1, 3)[self.cells].reshape(-1, 24)
        self.selected = (self.dofs[:, :, None] >= 0) & (self.dofs[:, None, :] >= 0)
        self.rows = np.broadcast_to(self.dofs[:, :, None], self.selected.shape)[self.selected]
        self.cols = np.broadcast_to(self.dofs[:, None, :], self.selected.shape)[self.selected]
        X = self.reference.reshape(-1, 3)[self.cells]
        axis = X[:, 5] - X[:, 4]
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        self.rules = []
        for point in GAUSS:
            d = derivatives(point)
            G = X.swapaxes(1, 2) @ d
            jac = np.linalg.det(G)
            if not np.all(jac > 0):
                raise ValueError("局所シェルの基準体積が正ではありません")
            inv = np.linalg.inv(G)
            A = unique(inv @ inv.swapaxes(-2, -1))
            a = (inv @ axis[:, :, None])[..., 0]
            fiber = a[:, ROW] * a[:, COL]
            M = projectors(point, self.projected)
            diff = unique(metric(G)) - quadratic(X, M)[0]
            self.rules.append((d, jac, A, fiber, M, diff))

    def evaluate(self, grid, *, tangent=True):
        """W の変位勾配と Hessian を組み立てる。受容状態では節点配置の反転も禁止。"""
        grid = np.asarray(grid, dtype=float)
        if grid.shape != self.reference.shape or not np.isfinite(grid).all():
            raise ValueError("局所シェルの節点配置が不正です")
        x = grid.reshape(-1, 3)[self.cells]
        mu = self.E / (2 * (1 + self.nu))
        lam = 2 * mu * self.nu / (1 - 2 * self.nu)
        jmin, actual, energy = np.inf, np.inf, 0.0
        force = np.zeros((len(x), 24))
        if tangent:
            K = np.zeros((len(x), 24, 24))
        for d, jac, A, fiber, M, diff in self.rules:
            actual = min(actual, np.min(np.linalg.det(x.swapaxes(-2, -1) @ d) / jac))
            if actual <= 0:
                raise ValueError("節点幾何で局所シェルの反転")
            values, B = quadratic(x, M)
            h = values + diff
            H = np.empty((len(x), 3, 3))
            H[:, ROW, COL] = H[:, COL, ROW] = h
            det = np.linalg.det(H)
            if not np.all((det > 0) & (H[:, 0, 0] > 0) & (h[:, 0] * h[:, 1] > h[:, 3] ** 2)):
                raise ValueError("補間後の計量が正定値ではありません")
            Q = np.linalg.inv(H)
            volume = np.sqrt(det) / jac
            jmin = min(jmin, volume.min())
            ln = np.log(volume)
            q = np.maximum(np.sum(fiber * h * MULT, 1) - 1, 0.0)
            w = mu * (0.5 * (np.sum(A * h * MULT, 1) - 3) - ln) + 0.5 * lam * ln**2 + self.ksi / 3 * np.expm1(q**3)
            energy += jac @ w / 8
            alpha = 0.5 * (lam * ln - mu)
            scale = self.ksi * np.exp(q**3)
            g = (0.5 * mu * A + alpha[:, None] * unique(Q) + (scale * q**2)[:, None] * fiber) * (
                jac[:, None] * MULT / 8
            )
            force += (g[:, None, :] @ B)[:, 0]
            if not tangent:
                continue
            # 計量の二階微分（幾何剛性）と、W の計量に対する二階微分を別々に加える。
            geo = 2 * (g @ M.reshape(6, 64)).reshape(-1, 8, 8)
            for i in range(3):
                K[:, i::3, i::3] += geo
            beta = scale * (2 * q + 3 * q**4)
            a = unique(Q)
            D = lam / 4 * (a[:, :, None] * a[:, None, :]) + beta[:, None, None] * (
                fiber[:, :, None] * fiber[:, None, :]
            )
            D -= (alpha / 2)[:, None, None] * (
                Q[:, ROW[:, None], ROW] * Q[:, COL[:, None], COL] + Q[:, ROW[:, None], COL] * Q[:, COL[:, None], ROW]
            )
            D *= (jac[:, None, None] / 8) * (MULT[:, None] * MULT[None, :])
            K += B.swapaxes(1, 2) @ (D @ B)
        if not np.isfinite(energy) or not np.isfinite(force).all():
            raise ValueError("局所シェルのエネルギーまたは力が非有限です")
        assembled = np.zeros(grid.shape)
        np.add.at(assembled.reshape(-1, 3), self.cells, force.reshape(-1, 8, 3))
        residual = np.linalg.norm(assembled[self.free])
        matrix = None
        if tangent:
            matrix = coo_matrix((K[self.selected], (self.rows, self.cols)), shape=(self.free.sum(),) * 2).tocsc()
        return State(grid, float(energy), assembled, float(residual), float(actual), float(jmin), matrix)

    def factor(self, state, *, shift=0.0):
        """自由節点の Hessian。安定性を調べるときは非正定値を例外として返す。"""
        K = state.tangent.tocoo()
        i, j = self.inverse[K.row], self.inverse[K.col]
        keep = i >= j
        offsets = i[keep] - j[keep]
        a = np.zeros((offsets.max() + 1, len(self.order)), order="F")
        a[offsets, j[keep]] = K.data[keep]
        a[0] += shift
        return cholesky_banded(a, lower=True, overwrite_ab=True)

    def descent(self, state, rhs):
        """不定値なら探索方向の計算だけ対角を増す。評価するエネルギー・力は常に元の式。"""
        scale = max(abs(state.tangent.diagonal()))
        for h in (0.0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0):
            try:
                factor = self.factor(state, shift=scale * h)
            except np.linalg.LinAlgError:
                continue
            return cho_solve_banded((factor, True), rhs[self.order])[self.inverse]
        raise RuntimeError("エネルギーの降下方向が決まりません")

    def solve(self, start, *, tolerance=1.0e-9, max_steps=65):
        """自由節点のポテンシャルで直線探索し、力の残差だけで収束判定する。"""
        state = self.evaluate(start)
        for it in range(max_steps + 1):
            state.iterations = it
            if state.residual <= tolerance:
                return state
            if it == max_steps:
                break
            rhs = -state.forces[self.free]
            change = self.descent(state, rhs)
            drop = rhs @ change
            for h in 2.0 ** (-np.arange(15)):
                trial = state.xyz.copy()
                trial[self.free] += h * change
                try:
                    with np.errstate(over="raise", invalid="raise"):
                        candidate = self.evaluate(trial, tangent=False)
                except (ValueError, FloatingPointError):
                    continue
                # 減少が丸めの範囲に入ったら、残差が減るステップに限る。
                gain = state.energy - candidate.energy
                if gain >= 1.0e-4 * h * drop or (gain > -1.0e-13 and candidate.residual < state.residual):
                    state = self.evaluate(trial)
                    break
            else:
                raise RuntimeError(f"局所シェルの直線探索が未収束です {state.residual:.6g} N")
        raise RuntimeError(f"局所シェルの反復が未収束です {state.residual:.6g} N")

    def advance(self, previous, ends, *, bisections=8):
        """既知の運動は両端だけ。収束しない場合は両端変位を二分して載荷する。"""
        if previous.shape != self.reference.shape or ends.shape != previous[:, :, [0, -1]].shape:
            raise ValueError("直前の節点配置と両端の形状が整合しません")
        old = previous[:, :, [0, -1]]
        delta = ends - old
        s = np.linspace(0.0, 1.0, previous.shape[2])[:, None]
        x = previous + delta[:, :, :1] * (1 - s) + delta[:, :, 1:] * s
        x[:, :, [0, -1]] = ends
        try:
            return self.solve(x), 0
        except (ValueError, RuntimeError):
            if bisections <= 0:
                raise
        middle, a = self.advance(previous, (old + ends) / 2, bisections=bisections - 1)
        last, b = self.advance(middle.xyz, ends, bisections=bisections - 1)
        return last, 1 + a + b
