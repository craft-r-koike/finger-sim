"""FEBio の連続膜入力で独立に変位を積分する補助計算。FEBio 実行結果とは混ぜない。"""

import ctypes as ct
import os

import igl
import numpy as np
import scipy.sparse as sp

from fingersim.fem.pip.constitutive import gradients, material
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.surfaces import boundary

lib = ct.CDLL(os.environ["FINGERSIM_CONTACT_KERNEL"])
ptr = ct.c_void_p
lib.internal.argtypes = [ct.c_int, ct.c_int] + [ptr] * 9
lib.internal.restype = ct.c_double
lib.solve.argtypes = [ct.c_int] + [ptr] * 5
lib.solve.restype = ct.c_int


def newton(K, rhs):
    K = sp.triu(K, format="csr")
    K.sum_duplicates()
    K.sort_indices()
    if K.indices.dtype != np.int32 or K.indptr.dtype != np.int32 or K.data.dtype != np.float64:
        raise ValueError("PARDISO の配列型が不正です")
    rhs = np.ascontiguousarray(rhs)
    ans = np.empty_like(rhs)
    rc = lib.solve(
        len(rhs), K.indptr.ctypes.data, K.indices.ctypes.data, K.data.ctypes.data, rhs.ctypes.data, ans.ctypes.data
    )
    if rc != 0 or not np.isfinite(ans).all():
        raise ValueError(f"PARDISO {rc}")
    return ans


class System:
    def __init__(self, d, K, inside_surface=True):
        """骨の回転2自由度と伸筋の把持部1自由度も未知量。軟部の全自由節点を残す。"""
        if not np.isfinite(K) or K <= 0:
            raise ValueError("接触係数が不正です")
        self.deck = d
        self.K = K
        self.x0 = X = np.vstack([v[0] for v in d.pieces.values()])
        self.n = len(X)
        self.ax = d.dip_axis
        mass = np.zeros(self.n)
        C = []
        prop = []
        self.ranges = {}
        start = 0
        for name in d.sheets:
            group = d.mesh.find(f"Elements[@name='{name}']")
            ids = np.array([e.text.split(",") for e in group], np.int32) - 1
            mat = d.mat.find(f"material[@name='{name}']")
            info = np.zeros((len(ids), 10))
            if name == "sheath":
                E = np.tile(d.pulley_e.ravel(), 2)
                v = 0.30
                for j in range(2):
                    info[:, 2 + 4 * j] = np.tile(d.pulley_ksi[..., j].ravel(), 2)
                    info[:, 3 + 4 * j : 6 + 4 * j] = np.tile(d.pulley_axes[..., j, :].reshape(-1, 3), (2, 1))
            else:
                a, b, (E, v, k) = material(mat)
                axis = X[ids[:, b]] - X[ids[:, a]]
                info[:, 2] = k
                info[:, 3:6] = axis / np.linalg.norm(axis, axis=1)[:, None]
            info[:, 0] = E / (2 * (1 + v))
            info[:, 1] = E * v / ((1 + v) * (1 - 2 * v))
            self.ranges[name] = slice(start, start + len(ids))
            start += len(ids)
            C.append(ids)
            prop.append(info)
        self.conn = np.vstack(C)
        self.prop = np.vstack(prop)
        self.G, self.vol = [np.ascontiguousarray(q) for q in gradients(X[self.conn])]
        self.state = np.zeros((len(self.conn), 2))
        idxs = np.unique(self.conn[:, :, None].astype(np.int64) * self.n + self.conn[:, None, :], return_inverse=True)
        shape, ind = idxs
        self.offsets = ind.astype(np.int32)
        self.h = np.zeros((len(shape), 3, 3))
        self.H = sp.bsr_matrix(
            (
                self.h,
                (shape % self.n).astype(np.int32),
                np.searchsorted(shape, self.n * np.arange(self.n + 1)).astype(np.int32),
            ),
            shape=(3 * self.n, 3 * self.n),
        )
        np.add.at(mass, self.conn, (self.vol.sum(1) * 1.1e-9 / 8)[:, None])
        allowed = np.ones_like(X, dtype=bool)
        blocks = {}
        blocks["carriage"] = np.union1d(d.sheets["edc"].nodes[:, :, 0], d.pieces["carriage"][1]) - 1
        for name, ids in d.bone_ids.items():
            blocks[name] = np.union1d(ids, np.concatenate(d.anchors[name])) - 1
            v, _, tri = d.pieces[name]
            tri = tri - 1
            a, b, c = X[tri].transpose(1, 0, 2)
            volumes = abs(np.einsum("fi,fi->f", np.cross(a, b), c).sum() / 6)
            mass[ids - 1] += volumes * 1.8e-9 / len(ids)
        for nodes in blocks.values():
            allowed[nodes] = False
        self.blocks = blocks
        self.mass = mass
        groups = {row.get("name"): np.fromstring(row.text, dtype=int, sep=",") - 1 for row in d.mesh.findall("NodeSet")}
        for bc in d.bc:
            typ = bc.get("type")
            if typ == "rigid":
                continue
            if typ == "zero displacement":
                for j, ax in enumerate("xyz"):
                    if bc.findtext(ax + "_dof") == "1":
                        allowed[groups[bc.get("node_set")], j] = False
            elif typ == "prescribed displacement":
                if float(bc.findtext("value")) != 0:
                    raise ValueError("非ゼロの変位入力には対応しません")
                allowed[groups[bc.get("node_set")], "xyz".index(bc.findtext("dof"))] = False
            else:
                raise ValueError(typ)
        self.free = np.flatnonzero(allowed.ravel())
        self.nq = len(self.free) + 3
        self.ws = d.grips
        self.sources = {}
        self.contactlist = []
        for key, (name, other) in d.pairs.items():
            reverse = inside_surface and name == "sheath"
            if reverse:
                name, other = other, name
            q = d.contacts[key][int(reverse)][0].reshape(-1, 4) - 1
            a, b, c, e = X[q].transpose(1, 0, 2)
            area = 0.5 * np.linalg.norm(np.cross(c - a, e - b), axis=1)
            if other not in self.sources:
                if other == "sheath":
                    ids = d.sheets[other].nodes[-1].ravel() - 1
                    grid = np.arange(len(ids)).reshape(d.sheets[other].nodes.shape[1:])
                    quad = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]), axis=-1).reshape(
                        -1, 4
                    )
                    f = np.vstack((quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]))
                elif other in d.bone_ids:
                    ids = d.bone_ids[other] - 1
                    f = d.pieces[other][2] - ids[0] - 1
                else:
                    sheet = d.sheets[other]
                    used, quad, _, _ = boundary(sheet.nodes.shape)
                    ids = sheet.nodes.ravel()[used] - 1
                    f = np.vstack([quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]])
                self.sources[other] = (ids, f, [])
            k = (
                self.K
                if reverse or name == "sheath"
                else 5.0
                if other == "fdp"
                else 15.0
                if other not in d.bone_ids
                else 25.0
            )
            self.sources[other][2].append((q, k * area, len(self.contactlist)))
            self.contactlist.append(key)
        self.impacts = {
            k: (
                i,
                f,
                np.vstack([q for q, _, _ in source]),
                np.hstack([a for _, a, _ in source]),
                np.hstack([np.full(len(q), j) for q, _, j in source]),
            )
            for k, (i, f, source) in self.sources.items()
        }
        self.drag = np.array([d.drive.damping, d.drive.dip_damping, 0.0])
        self.q0 = np.zeros(self.nq)

    def material(self, x, build):
        if x.dtype != np.float64 or x.shape != self.x0.shape or not x.flags.c_contiguous:
            raise ValueError("節点座標の型または形状が不正です")
        deriv = np.zeros_like(x)
        if build:
            self.h.fill(0)
        energy = lib.internal(
            len(self.conn),
            self.n,
            *[a.ctypes.data for a in (self.conn, self.offsets, self.G, self.vol, self.prop, x, deriv)],
            self.h.ctypes.data if build else None,
            self.state.ctypes.data,
        )
        return energy, deriv

    def pose(self, q, build=False):
        # 骨と付着部の剛体変位を復元し、仮想仕事を自由度へ戻すヤコビアンを組む。
        a, b, grip = q[-3:]
        ax = self.ax
        x = self.x0.copy()
        x.ravel()[self.free] += q[:-3]
        p2, p3, edc = [self.blocks[k] for k in ("p2", "p3", "carriage")]
        x[edc, 0] += grip
        x[p2] = rotate(x[p2], np.rad2deg(a))
        pivot = rotate(ax, np.rad2deg(a))
        x[p3] = rotate(x[p3] - ax, np.rad2deg(a + b)) + pivot
        if not build:
            return x
        ids = np.r_[p2, p3]
        R = [self.free, 3 * edc]
        C = [np.arange(len(self.free)), np.full(len(edc), self.nq - 1)]
        V = [np.ones(len(self.free)), np.ones(len(edc))]
        for i, p, t in ((ids, x[ids], 3), (p3, x[p3] - pivot, 2)):
            R.extend([3 * i, 3 * i + 2])
            C.extend([np.full(len(i), self.nq - t)] * 2)
            V.extend([p[:, 2], -p[:, 0]])
        P = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(3 * self.n, self.nq))
        return x, P

    def contact(self, x):
        # 基準面積で重み付けした四角形中心の片側接触。反力は最近接三角形の3節点にも戻す。
        masks = []
        keys = []
        values = []
        gaps = []
        weight = []
        for name, (target, faces, quads, w, index) in self.impacts.items():
            v = x[target]
            centers = x[quads].mean(1)
            inside = (
                np.arange(len(centers))
                if name == "sheath"
                else np.flatnonzero(((centers >= v.min(0)) & (centers <= v.max(0))).all(1))
            )
            if not len(inside):
                continue
            y = centers[inside]
            distance, tri, closest, normal = igl.signed_distance(y, v, faces, igl.SIGNED_DISTANCE_TYPE_PSEUDONORMAL)
            ok = distance < 0
            if name == "sheath":
                ny, nx = self.deck.sheets["sheath"].nodes.shape[1:]
                uv = igl.barycentric_coordinates(closest, *v[faces[tri]].transpose(1, 0, 2))
                at = faces[tri]
                station = (uv * (at % nx)).sum(1)
                side = (uv * (at // nx)).sum(1)
                ok &= (station > 1e-6) & (station < nx - 1 - 1e-6) & (side > 1e-6) & (side < ny - 1 - 1e-6)
            elif np.any(ok):
                winding = igl.winding_number(v, faces, y[ok])
                ok[ok] = abs(winding) > 0.5
            if not np.any(ok):
                continue
            ix = inside[ok]
            triangles = target[faces[tri[ok]]]
            points = closest[ok]
            c = centers[ix] - points
            gap = np.linalg.norm(c, axis=1)
            norm = -c / np.maximum(1e-15, gap[:, None])
            bary = igl.barycentric_coordinates(points, *x[triangles].transpose(1, 0, 2))
            masks.append(np.c_[quads[ix], triangles])
            keys.extend(index[ix])
            weight.extend(w[ix])
            gaps.extend(-gap)
            values.append(np.c_[np.full((len(ix), 4), 0.25), -bary][:, :, None] * norm[:, None, :])
        g = np.array(gaps)
        i = np.vstack(masks) if masks else np.empty((0, 7), int)
        cols = (3 * i[..., None] + np.arange(3)).ravel()
        vals = np.concatenate(values).ravel() if values else np.zeros(0)
        B = sp.csr_matrix((vals, cols, np.arange(0, 21 * (len(i) + 1), 21)), shape=(len(g), 3 * self.n))
        return B, g, np.array(weight), np.array(keys, int)

    def loads(self, t):
        force = np.zeros((self.n, 3))
        for (ids, _bottom, w), load in zip(self.ws, t[:2], strict=True):
            force[ids - 1, 0] += w * load
        return force

    def step(self, q, prev, h, loads, max_iter, predict=False):
        """後退差分の増分ポテンシャルを有限回修正する。残差は更新後に別途測る。"""
        q0 = q.copy()
        x0 = self.pose(q)
        pred = 2 * x0 - self.pose(prev)
        mass = (self.mass / h**2)[:, None]
        external = self.loads(loads)
        C = self.drag / h
        if predict:
            guess = 2 * q0 - prev
            if np.isfinite(self.material(self.pose(guess), False)[0]):
                q = guess

        def dynamic(x, q):
            return (
                0.5 * ((q[-3:] - q0[-3:]) ** 2 @ C + np.sum((x - pred) ** 2 * mass))
                + loads[2] * q[-1]
                + np.einsum("ij,ij->", x - self.x0, external)
            )

        for it in range(max_iter):
            x, P = self.pose(q, True)
            W, F = self.material(x, True)
            if not np.isfinite(W):
                raise ValueError("element failure")
            B, g, w, idx = self.contact(x)
            energy = W + dynamic(x, q) + 0.5 * (g * g @ w)
            grad = P.T @ ((F + mass * (x - pred) + external).ravel() + B.T @ (w * g))
            grad[-3:] += C * (q[-3:] - q0[-3:])
            grad[-1] += loads[2]
            Bp = B @ P
            K = P.T @ (self.H @ P) + P.T @ P.multiply(np.repeat(mass, 3, axis=0)) + Bp.T @ Bp.multiply(w[:, None])
            diag = K.diagonal()
            diag[-3:] += C
            K.setdiag(diag + 1e-10)
            dq = newton(K, -grad)
            dec = -dq @ grad
            step = 1.0
            while step > 1e-10:
                q1 = q + step * dq
                x1 = self.pose(q1)
                Wa, _ = self.material(x1, False)
                contact = np.minimum(g + B @ (x1 - x).ravel(), 0)
                if Wa + dynamic(x1, q1) + 0.5 * (contact * contact @ w) <= energy - 1e-4 * step * dec + 1e-12:
                    break
                step *= 0.5
            if step <= 1e-10:
                raise ValueError("下降方向の探索が失敗しました")
            if dec < 1e-8 and max(abs(grad)) < 1e-4:
                break
            q = q1
            if (
                it >= 1
                and step == 1
                and ((predict and dec < 5e-7 and max(abs(grad)) < 0.002) or (not predict and dec < 5e-5))
            ):
                break
        return q, it + 1
