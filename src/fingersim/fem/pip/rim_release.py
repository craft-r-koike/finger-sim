"""支持層の厚さ分割で増えた節点のうち、自由壁とそれ以外を別々に解放する。"""

from __future__ import annotations

from copy import copy

import numpy as np
from scipy.sparse import csr_matrix, eye, kron

from . import rim_depth


class Ties:
    """拘束のない節点は元の番号を保ち、従属点の変位と力を互いに転置の写像で移す。

    体積と幾何判定は全面で細分したまま。壁を拘束する場合、法線と接触候補を
    粗い壁のまま保ち、新しい辺の効果と内部の自由度を分ける。
    """

    def __init__(self, before, after, release):
        if release not in ("neither", "wall", "interior", "both"):
            raise ValueError("自由壁とその奥の追加節点を区別してください")
        self.mode = release
        self.release_wall = release in ("wall", "both")
        self.release_interior = release in ("interior", "both")
        z, w = before.z_mount, after.z_mount
        k, a, _ = rim_depth.intervals(z, w)
        self.shared = np.searchsorted(w, z)
        added = np.flatnonzero(a > 0)
        if not len(added) or after.mount.shape[1] < 2 or after.mount.shape[2] < 2:
            raise ValueError("厚さの追加節点と壁の奥の共通節点が必要です")
        ref = rim_depth.prolong(before, after, before.X)
        if np.max(np.abs(ref - after.X)) > 1e-11:
            raise ValueError("新旧の基準配置が一致しません")
        self.added = added
        self.old = after.mount[self.shared]
        self.new = after.mount[added]
        self.wall = self.new[:, :, 0].ravel()
        self.interior = self.new[:, :, 1:].ravel()
        self.mount = after.mount if self.release_wall else self.old
        self.depths = w if self.release_wall else z
        self.bound = (np.arange(after.mount.shape[2]) == 0) & (not self.release_wall)
        self.bound[1:] = not self.release_interior
        select = np.broadcast_to(self.bound, self.new.shape)
        self.slaves = self.new[select]
        self.parents = np.column_stack([self.old[k[added] + j][select] for j in (0, 1)])
        fraction = np.broadcast_to(a[added, None, None], self.new.shape)[select]
        self.weights = np.column_stack([1 - fraction, fraction])
        n = len(after.X)
        self.all_free = np.asarray(after.movable)
        if not (
            np.unique(self.all_free).size == len(self.all_free)
            and np.isin(self.slaves, self.all_free).all()
            and not np.isin(self.parents, self.slaves).any()
            and not np.isin(after.grid, self.slaves).any()
            and np.unique(self.new).size == self.new.size
        ):
            raise ValueError("従属節点が重複しているか、他の拘束と重なっています")
        self.free = self.all_free[~np.isin(self.all_free, self.slaves)]
        # 全節点のうち、従属列はゼロ。固定自由度の寄与は位置や反力で省略しない。
        kept = np.delete(np.arange(n), self.slaves)
        rows = np.r_[kept, np.repeat(self.slaves, 2)]
        cols = np.r_[kept, self.parents.ravel()]
        data = np.r_[np.ones(len(kept)), self.weights.ravel()]
        self.P = csr_matrix((data, (rows, cols)), shape=(n, n))
        self.D = kron(self.P[self.all_free][:, self.free], eye(3), format="csr")

    def expand(self, x):
        if x.shape != (self.P.shape[0], 3) or not np.isfinite(x).all():
            raise ValueError("節点数または位置が不正です")
        return self.P @ x

    def audit(self, x):
        error = np.max(np.abs(self.expand(x) - x))
        if error > 1e-12:
            raise ValueError("従属節点が元の写像から外れました")
        return float(error)

    def forces(self, internal):
        return self.P.T @ internal

    def condense(self, raw):
        if not np.array_equal(raw.free, self.all_free) or np.any(raw.contact[self.slaves]):
            raise ValueError("体積自由度または中節骨の接触条件が異なります")
        self.audit(raw.x)
        s = copy(raw)
        s.free = self.free
        s.before_ties = raw.internal
        s.internal = self.forces(raw.internal)
        if raw.tangent is not None:
            s.tangent = self.D.T @ (raw.tangent @ self.D)
        return s

    def check_forces(self, state, independent):
        """独立積分は補間前後の両方で照合し、従属点で打ち消す誤差を見逃さない。"""
        if not np.array_equal(state.free, self.free) or independent.shape != state.internal.shape:
            raise ValueError("解放の自由度または独立積分の節点数に不一致があります")
        a = np.linalg.norm(state.before_ties - independent)
        b = np.linalg.norm(state.internal - self.forces(independent))
        if not (a < 1.0e-9 and b < 1.0e-9):
            raise ValueError(f"拘束前または拘束後の内力に不一致があります ({a:g}, {b:g}) N")
        return dict(tie_raw_error_N=float(a), tie_reduced_error_N=float(b))

    def reactions(self, raw):
        """拘束力と、その節点合力・モーメント・仕事の検算。"""
        self.audit(raw.x)
        f = self.forces(raw.internal) - raw.internal
        force = float(np.linalg.norm(f.sum(0)))
        moment = float(np.linalg.norm(np.cross(raw.x, f).sum(0)))
        virtual = float(np.linalg.norm(self.forces(f)))
        if max(force, moment, virtual) > 1e-10:
            raise ValueError("補間拘束の力、モーメントまたは仮想仕事が一致しません")
        return dict(
            tied_nodes=len(self.slaves),
            tie_force_error_N=force,
            tie_moment_error_N_mm=moment,
            tie_projected_error_N=virtual,
            tie_reaction_norm_N=float(np.linalg.norm(f[self.slaves])),
            tie_reaction_max_N=float(np.linalg.norm(f[self.slaves], axis=1).max(initial=0)),
        )

    def check_wall(self, contact):
        if np.isin(contact.ids, self.slaves).any():
            raise ValueError("接触に従属節点が使われています")
        # 接触位置の材料座標は、候補を組み立てた壁の厚さ格子で求める。
        contact.contact_depths = self.depths

    def model(self, full):
        return Reduced(full, self)


class Reduced:
    def __init__(self, full, ties):
        self.full = full
        self.ties = ties
        self.movable = ties.free
        self.nested = full.nested

    def evaluate(self, x, *, tangent=True):
        return self.ties.condense(self.full.evaluate(self.ties.expand(x), tangent=tangent))


class ReleasePredictor:
    """内部の補間拘束に必要だった力を段階的に除くための予備問題。

    中間点の力は初期配置で計算した死荷重。真の平衡解や反力の評価には使わない。
    """

    def __init__(self, model, locked, x):
        if model.ties.mode != "interior" or locked.mode != "neither":
            raise ValueError("壁の離散化が同じ内部解放にだけ使用できます")
        if not np.array_equal(model.ties.old, locked.old) or not np.array_equal(model.ties.new, locked.new):
            raise ValueError("予測用の補間と解放する格子が異なります")
        locked.audit(x)
        self.model = model
        self.origin = x.copy()
        self.nested = model.nested
        self.movable = model.movable
        s = model.evaluate(x, tangent=False)
        self.bias = locked.forces(s.internal) - s.internal
        if (
            np.any(self.bias[model.ties.slaves])
            or np.linalg.norm(locked.forces(self.bias)) > 1e-10
            or np.linalg.norm(self.bias.sum(0)) > 1e-10
            or np.linalg.norm(np.cross(x, self.bias).sum(0)) > 1e-10
            or not np.isfinite(self.bias).all()
        ):
            raise ValueError("補間拘束の予測力が初期位置で釣り合いません")
        self.share = 1.0

    def predictor_potential(self, x):
        return float(self.share * np.sum(self.bias * (x - self.origin)))

    def evaluate(self, x, *, tangent=True):
        if not 0 < self.share <= 1:
            raise ValueError("予測問題は拘束力の残る中間点に限ります")
        s = self.model.evaluate(x, tangent=tangent)
        s.internal = s.internal + self.share * self.bias
        return s


class ElasticRelease:
    """補間から外れた内部節点とその親に、距離に比例する一対の力を与える予備問題。

    予測中も壁の接触条件は変えない。罰則項を外した本来の式で最終解を求める。
    """

    def __init__(self, model, locked, x):
        ties = model.ties
        if ties.mode != "interior" or locked.mode != "neither":
            raise ValueError("壁の離散化が同じ内部解放にだけ使用できます")
        if not np.array_equal(ties.old, locked.old) or not np.array_equal(ties.new, locked.new):
            raise ValueError("予測用の補間と解放する格子が異なります")
        locked.audit(x)
        self.model = model
        self.nested = model.nested
        self.movable = model.movable
        self.offset = (ties.P - locked.P)[ties.interior].tocsr()
        if np.any(self.offset[:, ties.slaves].data) or not np.allclose(
            self.offset @ np.ones(len(x)), 0, rtol=0, atol=2e-15
        ):
            raise ValueError("補間との差に未解放の点が含まれるか、並進でばね長が変わります")
        D = self.offset[:, self.movable]
        self.stiffness = kron(D.T @ D, eye(3), format="csr")
        self.rate = None

    def predictor_potential(self, x):
        return float(0.5 * self.rate * np.sum((self.offset @ x) ** 2))

    def evaluate(self, x, *, tangent=True):
        if self.rate is None or not (np.isfinite(self.rate) and self.rate > 0):
            raise ValueError("予測問題には正の補間ばね係数が必要です")
        s = self.model.evaluate(x, tangent=tangent)
        s.internal = s.internal + self.rate * (self.offset.T @ (self.offset @ s.x))
        if tangent:
            s.tangent = s.tangent + self.rate * self.stiffness
        return s


def interior_start(model, initial, *, verbose=False):
    """元の全節点を固定し、新設した内部節点の内力だけを釣り合わせる予備問題。"""
    from scipy.sparse.linalg import splu

    ties = model.ties
    if ties.mode != "interior":
        raise ValueError("壁を粗い格子に保つ解放試験に限ります")
    ties.audit(initial)
    active = ties.interior
    fixed = np.ones(len(initial), bool)
    fixed[active] = False
    local = np.full(len(initial), -1, dtype=int)
    local[model.movable] = np.arange(len(model.movable))
    if np.any(local[active] < 0):
        raise ValueError("内部節点に拘束点があります")
    ids = (3 * local[active, None] + np.arange(3)).ravel()
    x = initial.copy()
    steps = []
    for j in range(33):
        s = model.evaluate(x)
        if not np.array_equal(s.x[fixed], initial[fixed]) or np.any(s.contact[active]):
            raise ValueError("内部の再平衡で接触または共有節点が変化しました")
        f = s.internal[active].ravel()
        norm = float(np.linalg.norm(f))
        value = float(s.volume[:, 1].sum())
        if not np.isfinite((norm, value)).all():
            raise ValueError("内部の再平衡で内力または仕事が非有限です")
        if verbose:
            print("interior", j, norm, value, flush=True)
        if norm < 1e-9:
            return s.x, dict(steps=steps, residual_N=norm, energy_N_mm=value)
        if j == 32:
            break
        K = s.tangent.tocsr()[ids][:, ids].tocsc()
        del s
        accepted = False
        for shift in (0.0, 0.003, 0.03, 0.3, 3.0, 30.0):
            A = K + eye(len(f), format="csc") * shift if shift else K
            try:
                direction = splu(A).solve(-f)
            except RuntimeError:
                continue
            slope = float(direction @ f)
            if not np.isfinite(slope) or slope >= 0:
                continue
            for p in range(14):
                scale = 2.0 ** (-p)
                y = x.copy()
                y[active] += scale * direction.reshape(-1, 3)
                try:
                    z = model.evaluate(y, tangent=False)
                except FloatingPointError:
                    continue
                dv = float(z.volume[:, 1].sum()) - value
                fn = float(np.linalg.norm(z.internal[active]))
                if np.isfinite((dv, fn)).all() and (
                    dv <= 1e-4 * scale * slope
                    or (dv <= 32 * np.spacing(abs(value)) and fn < norm * (1.0 - 1e-4 * scale))
                ):
                    x = y
                    steps.append(dict(force_N=norm, damping=shift, scale=scale, change_N_mm=dv))
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            raise RuntimeError("内部節点だけを動かしてエネルギーが下がる方向を決められません")
    raise RuntimeError("内部節点が 32 回で釣り合いません")
