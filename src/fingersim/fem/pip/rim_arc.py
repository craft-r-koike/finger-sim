"""補間ばねの解放時に荷重係数が折り返す平衡枝を、割線を用いた弧長法で追う。

係数を含む各点は初期値を得るための予備問題。ばねのない元の釣り合いは
別に解く。対象は角度一定での予測であり、動的な経路や安定性は判定しない。
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import splu

from . import fold


@dataclass(frozen=True)
class Arc:
    start: np.ndarray
    rate: float
    movable: np.ndarray
    tangent: np.ndarray
    coefficient: float
    step: float
    scale: float

    @classmethod
    def secant(cls, old, x, k0, k, free, step, scale=0.1):
        """補間係数 k (N/mm) に scale (mm²/N) を掛け、長さで進行量を指定する。"""
        if (
            not np.isfinite([k0, k, step, scale]).all()
            or min(k0, k, step, scale) <= 0
            or old.shape != x.shape
            or x.ndim != 2
            or x.shape[1] != 3
            or np.ndim(free) != 1
            or not len(free)
            or np.min(free) < 0
            or np.max(free) >= len(x)
        ):
            raise ValueError("割線の2配置、補間係数と予測刻みを確認してください")
        u = (x - old)[free].ravel()
        b = (k - k0) * scale
        size = np.hypot(np.linalg.norm(u), b)
        if not np.isfinite(size) or size <= 0:
            raise ValueError("割線の長さが不正です")
        return cls(x, k, np.asarray(free), u / size, b * scale / size, step, scale)

    def residual(self, y, k):
        return float(
            self.step - self.tangent @ (y - self.start)[self.movable].ravel() - self.coefficient * (k - self.rate)
        )

    def verify(self, y, k):
        error = self.residual(y, k)
        if not k > 0 or not abs(error) < 1.0e-11 or not np.isfinite((k, error)).all():
            raise ValueError("予測解が割線への投影条件を満たしません")
        dist = np.hypot(np.linalg.norm((y - self.start)[self.movable]), self.scale * (k - self.rate))
        return dict(arc_mm=self.step, secant_error_mm=error, distance_mm=dist)

    def correct(self, K, G, residual, load, gap, offset, nested):
        """接触条件と割線の式を残し、変位だけを疎行列で消去する。"""
        if K.shape != (len(load), len(load)) or G.shape != (len(gap), len(load)):
            raise ValueError("接線の大きさが拘束と合いません")
        basis = np.column_stack((-residual, -load, G.T.toarray()))
        lu = splu(K.tocsc(), permc_spec="NATURAL" if nested else "MMD_AT_PLUS_A")
        Q = lu.solve(basis)
        mat = np.vstack([G @ Q, self.tangent @ Q])
        mat[-1, 1] += self.coefficient
        rhs = np.r_[-gap, offset] - mat[:, 0]
        z = np.linalg.solve(mat[:, 1:], rhs)
        dx = Q[:, 0] + Q[:, 1:] @ z
        error = K @ dx + residual + z[0] * load - G.T @ z[1:]
        if (
            not np.isfinite(dx).all()
            or not np.isfinite(z).all()
            or np.linalg.norm(error) > 1e-8 * max(1e-4, np.linalg.norm(residual), np.linalg.norm(z[1:]))
            or np.max(abs(G @ dx + gap), initial=0) > 1e-10
            or abs(self.tangent @ dx + self.coefficient * z[0] - offset) > 1e-11
        ):
            raise ArithmeticError("弧長予測で力と接触の線形化が一致しません")
        return dx, z[0], z[1:]

    def solve(self, model, hinge, initial, *, verbose=False):
        if not np.array_equal(self.movable, model.movable) or not np.isfinite(initial).all() or np.any(initial < 0):
            raise ValueError("弧長予測の自由度または圧縮反力が不正です")
        mu = initial.copy()
        loaded = np.flatnonzero(mu)
        k = self.rate
        y = self.start.copy()
        history = []
        for j in range(33):
            model.rate = k
            s = model.evaluate(y)
            y = s.x
            offset = self.residual(y, k)
            gap = hinge.gaps(y)
            valid = hinge.eligible(y)
            f, r = fold.errors(s, hinge, mu)
            record = dict(
                iteration=j,
                stiffness_N_mm=k,
                secant_error_mm=offset,
                force_N=f,
                complementarity=r,
                active=loaded.tolist(),
            )
            history.append(record)
            if verbose:
                print("arc", record, flush=True)
            if abs(offset) < 1e-11 and fold.balanced_contact(f, valid, gap, mu):
                fold.check_prediction(hinge, s, mu)
                return s, mu, j, history
            if j == 32 or np.any(~valid[loaded]):
                break
            K, G = fold.linear_system(s, hinge, mu, rows_to_use=loaded)
            load = (model.offset.T @ (model.offset @ y))[self.movable].ravel()
            dx, dk, nu = self.correct(K, G, s.residual, load, gap[loaded], offset, model.nested)
            if not k + dk > 0 or np.linalg.norm(dx) > self.step * 6:
                raise RuntimeError("弧長予測の係数または移動量が範囲を外れました")
            k += dk
            y = y.copy()
            y[self.movable] += dx.reshape(-1, 3)
            mu.fill(0)
            # 除荷した接触は次回、活動集合から外す。停止判定では全候補に戻る。
            mu[loaded] = np.maximum(nu, 0)
            g = hinge.gaps(y)
            valid = hinge.eligible(y)
            if np.any(~valid[mu > 0]):
                break
            loaded = np.flatnonzero(valid & ((mu > 0) | (g < -1.0e-10)))
        raise RuntimeError("補間係数を含む割線の予測で全接触の釣り合いが得られません")


class ArcWork:
    """固定姿勢での補間ばねの仕事を、集計時の再評価から求める。

    ばねの節点力の台形積分と、係数 k に共役な量 Q=||D x||²/2 による
    -∫k dQ は有限刻みでは異なる。いずれも真の変形エネルギーと区別する。
    """

    def __init__(self):
        self.previous = None
        self.rows = []

    def add(self, stage, k, D, state, contact):
        if not 0 <= k < np.inf:
            raise ValueError("補間ばねの係数が不正です")
        x = state.x
        d = D @ x
        q = 0.5 * float(np.sum(d**2))
        force = -k * (D.T @ d)
        energy = float(state.volume[:, 1].sum() + state.pressure[:, 3].sum())
        if (
            contact.shape != x.shape
            or not np.isfinite((q, energy)).all()
            or not np.isfinite(contact).all()
            or not np.isfinite(force).all()
        ):
            raise ValueError("弧長経路の仕事に必要なエネルギーまたは力が不正です")
        if self.previous is not None:
            i, old, a, u, b, v, f, c = self.previous
            if stage != i + 1 or old == 0 or u.shape != x.shape or v.shape != d.shape:
                raise ValueError("補間ばねの経路が連続していません")
            du = x - u
            nodal = 0.5 * np.sum((force + f) * du)
            conjugate = -0.5 * (old + k) * (q - b)
            gap = -0.25 * (k - old) * np.sum((d - v) ** 2)
            if not np.isclose(nodal - conjugate, gap, atol=1e-14, rtol=1e-9):
                raise ValueError("節点力の仕事と補間ずれの変化が一致しません")
            # 壁の反力は連続経路では仕事をしない。有限刻みの近似値も残す。
            wall = 0.5 * np.sum((contact + c) * du)
            self.rows.append(
                dict(
                    first_stage=i,
                    last_stage=stage,
                    k0_N_mm=old,
                    k1_N_mm=k,
                    q0_mm2=b,
                    q1_mm2=q,
                    delta_energy_N_mm=energy - a,
                    spring_work_N_mm=nodal,
                    conjugate_work_N_mm=conjugate,
                    wall_work_N_mm=wall,
                    difference_N_mm=energy - a - nodal - wall,
                )
            )
        self.previous = (stage, k, energy, x.copy(), q, d, force, contact.copy())
