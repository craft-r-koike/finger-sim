"""FDP 幅細分の解空間だけを変える対照。節点の番号は可動列内。

厚さの第0面 (A3側)、第1面 (内部)、第2面 (FDS側) それぞれについて、
幅の奇数行を左右の偶数行の中点とするか独立に解く。変位の適合条件
だけを課し、ペナルティやばねの力は足さない。単位 mm, N。
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, eye, kron

from .pressure_split import effects as effects


class WidthTies:
    """全節点への増分の延長 P と、仮想仕事で定まる力の制限 Pᵀ。"""

    def __init__(self, fdp, size, release):
        if (
            type(release) is not int
            or not 0 <= release <= 7
            or fdp.ndim != 3
            or fdp.shape[0] != 3
            or fdp.shape[1] < 3
            or not fdp.shape[1] % 2
            or not fdp.shape[2]
            or fdp.dtype.kind not in "iu"
            or fdp.min() < 0
            or fdp.max() >= size
            or np.unique(fdp).size != fdp.size
        ):
            raise ValueError("幅細分の自由度または解放する面の指定が不正です")
        self.release = release
        bound = fdp[[i for i in range(3) if not release & (1 << i)]]
        self.mid = bound[:, 1::2].ravel()
        self.lo = bound[:, :-1:2].ravel()
        self.hi = bound[:, 2::2].ravel()
        keep = np.ones(size, bool)
        keep[self.mid] = False
        self.root = np.flatnonzero(keep)
        index = np.cumsum(keep) - 1
        weights = np.r_[np.ones(len(self.root)), np.full(2 * len(self.mid), 0.5)]
        rows = np.concatenate([self.root, self.mid, self.mid])
        cols = index[np.concatenate([self.root, self.lo, self.hi])]
        self.interpolation = csr_matrix((weights, (rows, cols)), shape=(size, len(self.root)))
        self.P = kron(self.interpolation, eye(3), format="csr")

    def restriction_error(self, x):
        return x[self.mid] - 0.5 * (x[self.lo] + x[self.hi])

    def force(self, residual):
        """中点の残差から必要な拘束力を直接復元。親節点の寄与は共有端で合算する。"""
        f = residual.reshape(-1, 3)
        q = np.zeros_like(f)
        q[self.mid] = f[self.mid]
        for edge in (self.lo, self.hi):
            np.add.at(q, edge, -0.5 * f[self.mid])
        return q

    def checks(self, x, residual, old, previous):
        """保存変位・力から適合・釣合・拘束力の仕事を独立に点検。"""

        def peak(a):
            return np.linalg.norm(a, axis=1).max(initial=0.0)

        f = residual.reshape(-1, 3)
        q = self.force(f)
        balance = f - q
        work = 0.0
        if previous is not None:
            # 全中点の和で相殺されないよう、3節点ごとの絶対値を足す。
            dq = 0.5 * (f[self.mid] + previous.reshape(-1, 3)[self.mid])
            work = abs(np.sum(dq * self.restriction_error(x - old), axis=1)).sum()
        return dict(
            tie_gap_mm=peak(self.restriction_error(x)),
            tie_peak_N=peak(q),
            tie_force_N=np.linalg.norm(q.sum(0)),
            tie_moment_N_mm=np.linalg.norm(np.cross(x, q).sum(0)),
            tie_work_N_mm=work,
            full_balance_N=np.linalg.norm(balance),
        )


class SectionTies:
    """断面の追加点を同じ補間で動かす立体の対照。端の支持反力も復元する。

    C は全座標に対する適合条件。P は規定変位を除いた増分の写像。
    A3 の幅端は動く規定点なので、P で消えた端の力も Cᵀ には含める。
    """

    def __init__(self, sections, movable, count, *, driven=None):
        m = np.asarray(movable)
        if (
            m.ndim != 1
            or m.dtype.kind not in "iu"
            or not len(m)
            or m.min() < 0
            or m.max() >= count
            or len(np.unique(m)) != len(m)
            or not sections
        ):
            raise ValueError("全節点への可動節点の対応が不正です")
        free = np.full(count, -1, dtype=int)
        free[m] = np.arange(len(m))
        parents = []
        children = []
        values = []
        seen = np.zeros(count, dtype=bool)
        for grid, stride, operation in sections:
            g = np.asarray(grid)
            A = np.asarray(operation, dtype=float)
            if (
                g.ndim != 3
                or g.dtype.kind not in "iu"
                or not g.size
                or g.min() < 0
                or g.max() >= count
                or np.unique(g).size != g.size
                or seen[g].any()
                or type(stride) is not int
                or stride < 2
                or g.shape[1] < 3
                or (g.shape[1] - 1) % stride
                or A.shape != (g.shape[1], (g.shape[1] - 1) // stride + 1)
                or not np.isfinite(A).all()
                or not np.array_equal(A[::stride], np.eye(A.shape[1]))
                or not np.allclose(A.sum(axis=1), 1, rtol=0, atol=2e-14)
            ):
                raise ValueError("断面の分割または補間行列が不正です")
            seen[g] = True
            # 各層・長手位置は別々に補間する。負の係数もそのまま使う。
            add = np.flatnonzero(np.arange(g.shape[1]) % stride != 0)
            i, j = np.nonzero(A[add])
            children.append(g[:, add[i], :].ravel())
            parents.append(g[:, stride * j, :].ravel())
            values.append(np.broadcast_to(A[add[i], j][None, :, None], (g.shape[0], len(i), g.shape[2])).ravel())
        ids = np.concatenate(children)
        nodes, eq = np.unique(ids, return_inverse=True)
        if not len(nodes) or np.any(free[nodes] < 0):
            raise ValueError("断面の従属点は可動節点に限ります")
        self.nodes = nodes
        self.movable = m
        self.mid = free[nodes]
        keep = np.ones(len(m), bool)
        keep[self.mid] = False
        self.root = np.flatnonzero(keep)
        eye_rows = np.arange(len(nodes))
        self.C = csr_matrix(
            (
                np.r_[np.ones(len(nodes)), -np.concatenate(values)],
                (np.r_[eye_rows, eq.ravel()], np.r_[nodes, np.concatenate(parents)]),
            ),
            shape=(len(nodes), count),
        )
        # 既知の変位成分に関する列を消すのは増分方向だけ。
        cm = self.C[:, m]
        select = csr_matrix((np.ones(len(nodes)), (self.mid, eye_rows)), shape=(len(m), len(nodes)))
        prolong = (eye(len(m), format="csr") - select @ cm)[:, self.root]
        if abs((cm @ prolong).data).max(initial=0) > 1e-13 or np.max(abs(self.C @ np.ones(count))) > 1e-13:
            raise ValueError("補間条件が増分または剛体並進を保ちません")
        self.P = kron(prolong, eye(3), format="csr")
        self.driven = np.empty(0, dtype=int)
        if driven is not None:
            # 長手細分の補間では、親節点が荷重端にもある。そこでは x だけが
            # 未知。既知 y,z の増分を内点に伝えず、荷重端自身の単位行は保持。
            ids = np.asarray(driven)
            if (
                ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or not ids.size
                or ids.min() < 0
                or ids.max() >= count
                or len(np.unique(ids)) != len(ids)
                or free[ids].min() < 0
                or not keep[free[ids]].all()
            ):
                raise ValueError("荷重端は独立な可動節点だけで指定してください")
            self.driven = free[ids]
            known = np.zeros((len(m), 3), bool)
            known[self.driven, 1:] = True
            q = self.P.tocoo()
            use = ~known[self.root].ravel()[q.col] | known.ravel()[q.row]
            self.P = csr_matrix((q.data[use], (q.row[use], q.col[use])), shape=q.shape)
            if self.P[:, known[self.root].ravel()].nnz != 2 * len(ids):
                raise ValueError("荷重端の既知変位が内部増分に混入しています")

    def force(self, residual):
        return self.C.T @ residual.reshape(-1, 3)[self.mid]

    def checks(self, x, residual, old, previous):
        f = residual.reshape(-1, 3)
        q = self.force(f)
        gap = self.C @ x
        balance = f - q[self.movable]
        # 規定された y,z に作用する補間力は支持反力に戻す。
        balance[self.driven, 1:] = 0.0
        work = 0.0
        if previous is not None:
            average = 0.5 * (f[self.mid] + previous.reshape(-1, 3)[self.mid])
            work = np.abs(np.sum(average * (self.C @ (x - old)), axis=1)).sum()
        return dict(
            tie_gap_mm=np.linalg.norm(gap, axis=1).max(),
            tie_peak_N=np.linalg.norm(q, axis=1).max(),
            tie_force_N=np.linalg.norm(q.sum(0)),
            tie_moment_N_mm=np.linalg.norm(np.cross(x, q).sum(0)),
            tie_work_N_mm=work,
            full_balance_N=np.linalg.norm(balance),
        )
