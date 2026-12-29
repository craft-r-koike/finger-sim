"""元の連続膜から始める、接触障壁と体積障壁を含む独立の陰解法。"""

import argparse
import ctypes as ct
import json
import sys
import time
from pathlib import Path

import ipctk as ip
import numpy as np
import scipy.sparse as sp

from fingersim.fem import worker
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.seam import surface_map
from fingersim.fem.pip.surfaces import boundary
from fingersim.fem.pip.wide import WideCase, WideDeck

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "penetration"))
from implicit import System, lib, newton, ptr  # noqa: E402

lib.safe_internal.argtypes = [ct.c_int, ct.c_int] + [ptr] * 9 + [ct.c_bool, ptr, ptr, ct.c_double, ct.c_double]
lib.safe_internal.restype = ct.c_double
lib.indefinite.argtypes = [ct.c_int] + [ptr] * 5
lib.indefinite.restype = ct.c_int


def exterior(d):
    """共有する完全な内部面だけを取り除き、線でつながる接合は残す。"""
    panels = []
    for sh in d.sheets.values():
        ids = sh.nodes - 1
        used, q, *_ = boundary(ids.shape)
        panels.append(ids.ravel()[used[q]])
    all_quads = np.vstack(panels)
    _, first, rev, counts = np.unique(
        np.sort(all_quads, axis=1), axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    doubles = all_quads[counts[rev.ravel()] == 2]
    order = np.argsort(rev.ravel()[counts[rev.ravel()] == 2], kind="stable")
    sorted_faces = doubles[order]
    q = sorted_faces[np.arange(len(order))[:, None], (np.argmin(sorted_faces, axis=1)[:, None] + np.arange(4)) % 4]
    if counts.max() > 2 or not np.array_equal(q[::2], q[1::2][:, [0, 3, 2, 1]]):
        raise ValueError("内部共有面が不正です")
    P, _, f = surface_map(all_quads[first[counts == 1]], d.n)
    bones = np.vstack([d.pieces[key][2] - 1 for key in ("p1", "p2", "p3")])
    bids, rev = np.unique(bones, return_inverse=True)
    f = np.vstack([f, rev.reshape(-1, 3) + P.shape[0]]).astype(np.int32)
    P = sp.vstack(
        [P, sp.csr_matrix((np.ones(len(bids)), (np.arange(len(bids)), bids)), shape=(len(bids), d.n))], format="csr"
    )
    edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
    e = np.unique(np.sort(edges, axis=1), axis=0)
    return P, e, f


def indefinite(K, rhs):
    a = sp.triu(K, format="csr")
    a.sum_duplicates()
    a.sort_indices()
    if a.indptr.dtype != np.int32 or a.indices.dtype != np.int32 or a.data.dtype != np.float64:
        raise ValueError("PARDISO 配列が不正です")
    b = np.ascontiguousarray(rhs)
    x = np.empty_like(b)
    if (
        lib.indefinite(len(b), *[p.ctypes.data for p in (a.indptr, a.indices, a.data, b, x)])
        or not np.isfinite(x).all()
    ):
        raise ValueError("PARDISO failed")
    return x


def corner_det(X):
    a = np.arange(8)
    return np.einsum("...i,...i->...", np.cross(X[:, a ^ 1] - X, X[:, a ^ 3] - X), X[:, a ^ 4] - X)


class Contact:
    def __init__(self, s, dist, k, threads):
        if ip.__version__ != "1.6.2":
            raise ValueError("ipctk==1.6.2 is required")
        ip.set_num_threads(threads)
        self.P, self.edges, self.faces = exterior(s.deck)
        self.Q = sp.kron(self.P, sp.eye(3), format="csr")
        self.dist = dist
        self.b = ip.BarrierPotential(dist, k, True)
        v = self.points(s.x0)
        self.mesh = ip.CollisionMesh(v, self.edges, self.faces)
        self.mesh.init_adjacencies()
        if ip.has_intersections(self.mesh, v):
            raise ValueError("初期交差があります")
        if len(self.collisions(v)):
            raise ValueError("初期隙間より障壁の範囲が大きくなっています")

    def points(self, x):
        return np.asfortranarray(self.P @ x)

    def collisions(self, v):
        c = ip.NormalCollisions()
        c.use_area_weighting = True
        c.build(self.mesh, v, self.dist)
        return c

    def step(self, a, b):
        return ip.compute_collision_free_stepsize(self.mesh, a, b)

    def eval(self, v, mode):
        c = self.collisions(v)
        if not len(c):
            return 0.0, None, None, 0, None
        sep = float(np.sqrt(c.compute_minimum_distance(self.mesh, v)))
        e = self.b(c, self.mesh, v)
        if mode == "energy":
            return e, None, None, len(c), sep
        force = self.P.T @ self.b.gradient(c, self.mesh, v).reshape(-1, 3)
        H = None
        if mode != "force":
            psd = ip.PSDProjectionMethod
            H = self.Q.T @ self.b.hessian(c, self.mesh, v, psd.CLAMP if mode == "project" else psd.NONE) @ self.Q
        if not (0 < sep <= self.dist and np.isfinite(e) and np.isfinite(force).all()):
            raise ValueError("接触障壁の計算が不正です")
        return e, force, H, len(c), sep


class Envelope(Contact):
    """四辺形のねじれに対応する、鞘と屈筋腱の追加接触。"""

    def __init__(self, s, dist, k):
        from envelope import envelope_mesh

        self.mesh, self.P, self.edges, self.faces, self.is_sheath = envelope_mesh(
            s, getattr(s.opts, "envelope_divide", False)
        )
        self.dist = dist
        self.Q = sp.kron(self.P, sp.eye(3), format="csr")
        self.b = ip.BarrierPotential(dist, k, True)
        v = self.points(s.x0)
        if ip.has_intersections(self.mesh, v) or len(self.collisions(v)):
            raise ValueError("補助面の初期交差または初期荷重を検出しました")


class Model(System):
    def __init__(self, d, opts):
        super().__init__(d, 42.0)
        self.opts = opts
        self.ipc = Contact(self, opts.distance, opts.stiffness, opts.threads)
        self.envelope = Envelope(self, opts.envelope, opts.envelope_k) if getattr(opts, "envelope", 0) > 0 else None
        self.surfaces = [self.ipc] + ([self.envelope] if self.envelope else [])
        self.refdet = np.ascontiguousarray(corner_det(self.x0[self.conn]))
        self.corner = np.zeros_like(self.state)
        self.watched = [np.unique(d.sheets[k].nodes) - 1 for k in ("sheath", "fdp", "fds", "fds_radial", "fds_ulnar")]
        self.p2, self.p3 = [d.bone_ids[key] - 1 for key in ("p2", "p3")]

    def elastic(self, x, mode):
        force = np.zeros_like(x)
        build = mode not in ("energy", "force")
        if build:
            self.h.fill(0)
        energy = lib.safe_internal(
            len(self.conn),
            self.n,
            *[v.ctypes.data for v in (self.conn, self.offsets, self.G, self.vol, self.prop, x, force)],
            self.h.ctypes.data if build else None,
            self.state.ctypes.data,
            mode == "project",
            self.refdet.ctypes.data,
            self.corner.ctypes.data,
            self.opts.corner,
            self.opts.bulk,
        )
        return energy, force

    def measured(self, x):
        a = measured_angles(self.x0[self.p2], (x - self.x0)[None, self.p2])
        b, _, err = measured_dip(self.x0[self.p3], (x - self.x0)[None, self.p3], a, axis=self.ax)
        if err[0] > 2e-5:
            raise ValueError("関節軸が離れています")
        return float(a[0]), float(b[0])

    def force_at(self, t):
        # 最大荷重を保持する長さは試行前に固定。角度による切り替えはない。
        source = t if t <= 0.132 else max(0.132, t - self.opts.hold_ms * 0.001)
        return np.array([np.interp(source, self.deck.drive.times, v) for v in self.deck.drive.loads.T])

    def surface_points(self, x):
        return [mesh.points(x) for mesh in self.surfaces]

    def free_step(self, a, b):
        return min(m.step(v0, v1) for m, v0, v1 in zip(self.surfaces, a, b, strict=True))

    def contact_response(self, vertices, mode):
        E, F, H, n, sep = self.ipc.eval(vertices[0], mode)
        if self.envelope:
            e, f, h, count, gap = self.envelope.eval(vertices[1], mode)
            E += e
            n += count
            if gap is not None:
                sep = gap if sep is None else min(sep, gap)
            if f is not None:
                F = F + f if F is not None else f
            if h is not None:
                H = H + h if H is not None else h
        return E, F, H, n, sep

    def step_data(self, q0, old, h, h0, t):
        self.qprev = q0
        self.xprev = x = self.pose(q0)
        self.start = self.surface_points(x)
        self.target = x + h / h0 * (x - self.pose(old))
        self.inertia = (self.mass / h**2)[:, None]
        self.c = self.drag / h
        self.tendons = self.force_at(t)
        self.ext = self.loads(self.tendons)

    def energy(self, q, x):
        return (
            0.5 * ((q[-3:] - self.qprev[-3:]) ** 2 @ self.c + np.sum((x - self.target) ** 2 * self.inertia))
            + self.tendons[2] * q[-1]
            + np.einsum("ij,ij->", x - self.x0, self.ext)
        )

    def evaluate(self, q, mode):
        x, P = self.pose(q, True)
        v = self.surface_points(x)
        W, grad = self.elastic(x, mode)
        if not np.isfinite(W):
            raise ValueError("体積不正")
        E, F, H, n, sep = self.contact_response(v, mode)
        total = W + E + self.energy(q, x)
        reaction = np.zeros(5)
        balance = 0.0
        if n:
            grad += F
            reaction = np.array([np.linalg.norm(F[ids].sum(0)) for ids in self.watched])
            balance = float(np.linalg.norm(F.sum(0)))
        grad += self.inertia * (x - self.target) + self.ext
        r = P.T @ grad.ravel()
        r[-3:] += self.c * (q[-3:] - self.qprev[-3:])
        r[-1] += self.tendons[2]
        info = dict(
            energy_Nmm=W,
            contact_Nmm=E,
            corner_Nmm=self.corner[:, 1].sum(),
            min_corner_J=self.corner[:, 0].min(),
            min_gauss_J=self.state[:, 1].min(),
            min_gap_mm=sep,
            contact_count=n,
            max_residual_N=abs(r[:-3]).max(),
            pip_residual_Nmm=r[-3],
            dip_residual_Nmm=r[-2],
            edc_residual_N=r[-1],
            net_contact_N=balance,
            **{
                key + "_reaction_N": val
                for key, val in zip(("sheath", "fdp", "fds", "fds_radial", "fds_ulnar"), reaction, strict=True)
            },
        )
        if mode == "force":
            return info
        stiffness = self.H @ P + P.multiply(np.repeat(self.inertia, 3, axis=0))
        if H is not None:
            stiffness += H @ P
        K = (P.T @ stiffness).tocsr()
        diag = K.diagonal()
        diag[-3:] += self.c
        K.setdiag(diag)
        if mode != "project":
            # 回転自由度への写像の二階微分を加える。
            i2, i3 = self.blocks["p2"], self.blocks["p3"]
            pivot = x[i3[0]] - rotate_relative(self.x0[i3[0]] - self.ax, q[-3] + q[-2])
            aa = -np.sum(grad[i2, ::2] * x[i2, ::2]) - np.sum(grad[i3, ::2] * x[i3, ::2])
            ab = -np.sum(grad[i3, ::2] * (x[i3] - pivot)[:, ::2])
            K[-3, -3] += aa
            K[-3, -2] += ab
            K[-2, -3] += ab
            K[-2, -2] += ab
        return total, r, K, v, info

    def search(self, q, v, dq, energy, slope):
        a = 1.0
        while a > 1e-8:
            trial = q + a * dq
            x = self.pose(trial)
            W, _ = self.elastic(x, "energy")
            if not np.isfinite(W):
                a *= 0.5
                continue
            end = self.surface_points(x)
            safe = self.free_step(v, end)
            if safe < 1:
                a *= min(0.9, safe * self.opts.search_guard)
                continue
            potential = self.contact_response(end, "energy")[0]
            if W + self.energy(trial, x) + potential <= energy + 1e-4 * a * slope + 2e-12:
                return trial, a
            a *= 0.5
        return q, 0.0

    def increment(self, q0, old, h, h0, t):
        self.step_data(q0, old, h, h0, t)
        q = q0.copy()
        if h0 > 0:
            predict = (q0 - old) * (h / h0)
            scale = 1.0
            while scale > 0.08:
                guess = q0 + scale * predict
                x = self.pose(guess)
                if not np.isfinite(self.elastic(x, "energy")[0]):
                    scale *= 0.5
                    continue
                safe = self.free_step(self.start, self.surface_points(x))
                if safe >= 1:
                    q = guess
                    break
                # Keep a fraction of the initial gap if the extrapolation
                # would cause a collision. This only changes the first guess.
                scale *= min(safe * self.opts.predict_guard, 0.9)
        project = False
        for it in range(self.opts.max_iter):
            mode = "project" if project else "exact"
            e, r, K, v, info = self.evaluate(q, mode)
            peak = np.max(abs(r))
            if not np.isfinite(peak):
                break
            if peak < self.opts.tol:
                end = self.surface_points(self.pose(q))
                if self.free_step(self.start, end) < 1:
                    print("CCD rejected interval", t, it, flush=True)
                    break
                return q, dict(info, iterations=it + 1)
            try:
                dq = newton(K, -r) if project else indefinite(K, -r)
            except ValueError:
                if project:
                    break
                project = True
                continue
            slope = r @ dq
            # At a saddle point H dq = -r can yield an uphill direction.
            # Its opposite then has negative slope AND negative curvature.
            # Limit that trial step in physical space and still enforce
            # the same energy line search and continuous collision check.
            reversed_step = self.opts.escape and not project and slope > 0
            if reversed_step:
                limit = max(abs(dq).max(), 30 * abs(dq[-3:-1]).max())
                dq *= -min(20.0, 0.04 / limit)
                slope = r @ dq
                mode = "negative"
            if slope >= 0 or not np.isfinite(slope):
                if project:
                    break
                project = True
                continue
            upd, a = self.search(q, v, dq, e, slope)
            if self.opts.verbose or it % 20 == 19:
                print(
                    f"  {t * 1000:10.5f} {it:3d} {mode[0]} {peak:.3g} {slope:.4g} {a:.5f} {info['contact_count']} {info['min_corner_J']:.3g} {info['min_gap_mm']}",
                    flush=True,
                )
            if a < 1e-8 and project:
                break
            project = (a < 0.01 or reversed_step) and not project
            q = upd
        return None, None


def rotate_relative(p, t):
    return np.array([np.cos(t) * p[0] + np.sin(t) * p[2], p[1], -np.sin(t) * p[0] + np.cos(t) * p[2]])


def build(opts):
    d = WideDeck(WideCase(sheath="full"))
    return Model(d, opts)


def run(opts):
    out = opts.output
    s = build(opts)
    data = s.deck.xml()
    out.mkdir(parents=True, exist_ok=opts.resume)
    if opts.resume:
        prev = json.loads((out / "settings.json").read_bytes())
        if data != (out / "model.feb").read_bytes():
            raise ValueError("input changed")
        for k in ("corner", "bulk", "distance", "stiffness", "hold_ms", "tol", "dt_ms"):
            if prev[k] != vars(opts)[k]:
                raise ValueError(k)
        if opts.min_ms > prev["min_ms"]:
            raise ValueError("再開時に最小刻みを粗くすることはできません")
        if prev.get("envelope", 0.0) != opts.envelope or (opts.envelope and prev["envelope_k"] != opts.envelope_k):
            raise ValueError("再開時に補助接触の設定を変更できません")
        if prev.get("envelope_divide", False) != opts.envelope_divide:
            raise ValueError("再開時に補助面の分割を変更できません")
    else:
        (out / "model.feb").write_bytes(data)
        (out / "settings.json").write_text(json.dumps(vars(opts), default=str, indent=2), encoding="utf8")
    print("model", worker.digest(out / "model.feb"), s.nq, s.ipc.faces.shape, flush=True)
    clock = time.perf_counter()
    hist = out / "steps.jsonl"
    if not opts.resume:
        hist.touch(exist_ok=False)
    rows = [json.loads(line) for line in hist.read_text().splitlines()]
    hmax = opts.dt_ms * 0.001
    q = s.q0.copy()
    old = q
    h0 = h = hmax
    t = 0
    i = len(rows)
    if i:
        q = np.load(out / f"{i:05d}.npy")
        if i >= 2:
            old = np.load(out / f"{i - 1:05d}.npy")
        h0 = rows[-1]["dt_s"]
        h = min(h0, hmax)
        t = rows[-1]["time_s"]
        checkpoint = out / "restart.json"
        if checkpoint.is_file():
            info = json.loads(checkpoint.read_bytes())
            if i == info["step"]:
                if t != info["accepted_time_s"] or not 0 < info["next_dt_s"] <= hmax:
                    raise ValueError("復元した増分の開始時刻または刻みが不正です")
                h = info["next_dt_s"]
        if t >= opts.stop_ms * 0.001:
            raise ValueError("再開時刻が終了時刻以降です")
        # 許容残差・物性・荷重時刻は引き継ぐ。刻みの下限や探索法の履歴を保存。
        settings = {k: v for k, v in vars(opts).items() if k not in ("output", "verbose", "resume")}
        with (out / "resume.jsonl").open("a", encoding="utf8") as fp:
            print(json.dumps(dict(after_step=i, after_s=t, settings=settings)), file=fp)
    while t < opts.stop_ms * 0.001 - 1e-12:
        h = min(h, hmax, opts.stop_ms * 0.001 - t)
        result, info = s.increment(q, old, h, h0, t + h)
        if result is None:
            print("cutback", t, h, flush=True)
            h *= 0.5
            if h < opts.min_ms * 0.001 - 1e-12:
                raise ArithmeticError("step too small")
            continue
        old, q = q, result
        t += h
        i += 1
        x = s.pose(q)
        a, b = s.measured(x)
        f = s.tendons
        record = dict(time_s=t, dt_s=h, pip_deg=a, dip_deg=b, fdp_N=f[0], fds_N=2 * f[1], edc_N=f[2], **info)
        np.save(out / f"{i:05d}.npy", q)
        with hist.open("a") as fp:
            print(json.dumps(record, allow_nan=False), file=fp)
        print(
            f"{time.perf_counter() - clock:8.2f}s {i:04d} t={1000 * t:8.4f} dt={1000 * h:6.4f} PIP={a:7.3f} DIP={b:7.3f} it={info['iterations']:3d} c={info['contact_count']:5d} J={info['min_corner_J']:.3f} gap={info['min_gap_mm']}",
            flush=True,
        )
        h0 = h
        if info["iterations"] < 18:
            h = min(hmax, h * 1.5)
        elif info["iterations"] > 48:
            h = max(opts.min_ms * 0.001, h * 0.7)
    print("finished", t, i)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stop-ms", type=float, default=210)
    parser.add_argument("--dt-ms", type=float, default=1.5)
    parser.add_argument("--hold-ms", type=float, default=90)
    parser.add_argument("--min-ms", type=float, default=0.015625)
    parser.add_argument("--tol", type=float, default=1.0e-5)
    parser.add_argument("--distance", type=float, default=0.015)
    parser.add_argument("--stiffness", type=float, default=0.03)
    parser.add_argument("--envelope", type=float, default=0.0, help="両対角線の補助接触の範囲 [mm]。0 で無効")
    parser.add_argument("--envelope-k", type=float, default=0.01)
    parser.add_argument("--envelope-divide", action="store_true", help="双一次面を縦横2分割してから補助接触を適用")
    parser.add_argument("--bulk", type=float, default=0.5)
    parser.add_argument("--corner", type=float, default=0.45)
    parser.add_argument("--max-iter", type=int, default=70)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--predict-guard", type=float, default=1.0)
    parser.add_argument("--search-guard", type=float, default=1.0)
    parser.add_argument("--escape", action="store_true", help="負曲率が見つかったときも下降方向を試す")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    if not 0 < opts.min_ms <= opts.dt_ms <= 3 or not 0 < opts.stop_ms <= 600:
        parser.error("時間範囲または時間刻みが不正です")
    if (
        not 0 < opts.tol <= 1.0e-5
        or not 0 < opts.predict_guard <= 1
        or not 0 < opts.search_guard <= 1
        or opts.max_iter < 1
    ):
        parser.error("収束条件または予測比が不正です")
    if not 0 <= opts.hold_ms <= 360 or not 0 < opts.corner < 1 or not 0 < opts.bulk < np.inf:
        parser.error("保持時間または体積障壁の係数が不正です")
    if (
        not 0 <= opts.envelope <= opts.distance
        or not 0 < opts.envelope_k < np.inf
        or (opts.envelope_divide and not opts.envelope)
    ):
        parser.error("補助接触の範囲または係数が不正です")
    return opts


if __name__ == "__main__":
    run(arguments())
