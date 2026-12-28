"""横支靱帯が側索と重なる前後を、全 6 組織と共通把持部を含めて再平衡する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.linalg import norm
from scipy.sparse import bsr_matrix, csr_matrix
from scipy.sparse.linalg import splu, spsolve_triangular

from fingersim.fem import jobs, worker, xplt
from fingersim.fem.pip import constitutive, volume
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.model import PipCase, make_pip, mounting_path
from fingersim.fem.pip.seam import Barrier, BarrierState

coupled = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled.py")))
strip = coupled["strip"]
quad = coupled["pulley"]["quad"]


def direction(K, residual, reflect=False):
    """対称な接線でのみ負のピボットの符号を探索方向の計算中に反転する。

    P K Pᵀ = L D Lᵀ。u_j = Pᵀ L⁻ᵀ e_j とすると、通常の Newton 方向の
    うち d_j < 0 の係数だけ -u_jᵀ r/d_j から +u_jᵀ r/d_j に変わる。
    探索、収束判定、保存には補正しない内力とエネルギーを用いる。
    """
    opts = dict(diag_pivot_thresh=0.0, options={"SymmetricMode": True}) if reflect else {}
    lu = splu(K, permc_spec="MMD_AT_PLUS_A", **opts)
    step = lu.solve(-residual)
    if not np.isfinite(step).all() or norm(K @ step + residual) > 1e-7 * norm(residual):
        raise RuntimeError("Newton 方程式の残差超過")
    if not reflect:
        return step, 0
    if not np.array_equal(lu.perm_r, lu.perm_c) or norm((K - K.T).data) > 1e-11 * norm(K.data):
        raise RuntimeError("対称分解の条件を満たしません")
    diagonal = lu.U.diagonal()
    negative = np.flatnonzero(diagonal < 0)
    # 逆行列を作らず、必要な列だけを小さい束で解く。
    if negative.size:
        lower = lu.L
        for a in range(0, len(negative), 8):
            ids = negative[a : a + 8]
            eye = np.zeros((len(diagonal), len(ids)))
            eye[ids, np.arange(len(ids))] = 1
            u = spsolve_triangular(lower.T, eye, lower=False, unit_diagonal=True)[lu.perm_c]
            form = u.T @ (K @ u)
            if not np.allclose(form, np.diag(diagonal[ids]), rtol=1e-6, atol=1e-8) or (np.diag(form) >= 0).any():
                raise RuntimeError("負の曲率を照合できません")
            step += u @ (2.0 * (u.T @ residual) / diagonal[ids])
    if not np.isfinite(step).all() or not step @ residual < 0:
        raise RuntimeError("降下方向を決定できません")
    return step, int(len(negative))


def carriage(nfree, ngrip):
    """全近位把持点に同じ x 並進を与え、試験力は還元した 1 成分に一度だけ与える。"""
    if nfree < 1 or ngrip < 1:
        raise ValueError("内部の節点と把持点が必要です")
    k = 3 * nfree
    rows = np.r_[np.arange(k), k + 3 * np.arange(ngrip)]
    cols = np.minimum(rows, k)
    return csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(k + 3 * ngrip, k + 1))


@dataclass
class State:
    x: np.ndarray
    residual: np.ndarray
    tangent: object
    stress_force: np.ndarray
    bone_force: np.ndarray
    barrier: BarrierState
    obstacle: BarrierState
    table: dict
    solid: np.ndarray

    @property
    def error(self):
        return norm(self.residual)


class Dorsal:
    def __init__(self, d, *, distance=0.0, stiffness=1.0, bone_distance=0.0, bone_stiffness=1.0, improved=False):
        self.d = d
        c = d.case
        if (
            c.volar
            or not c.layers
            or c.dynamic
            or c.reverse
            or not c.section_order
            or not c.tensor_penalty
            or c.support_layers
            or c.variant not in ("central-release", "intact")
            or set(d.contacts) != {"p1_dorsal", "p2_dorsal"}
            or c.mu
            or c.contact_points != 4
        ):
            raise ValueError("支持層なし、無摩擦の背側立体と断面積分が必要です")
        self.lib = strip["backend"]()
        self.X = np.vstack([a[0] for a in d.pieces.values()])
        self.grid = g = {k: s.nodes - 1 for k, s in d.sheets.items()}
        self.aux = d.pieces["carriage"][1] - 1
        self.legacy_aux = None
        self.grip = np.concatenate([g[k][:, :, 0].ravel() for k in ("central", "band_radial", "band_ulnar")])
        self.fixed = np.concatenate([(v[0] - 1).ravel() for v in d.supports])
        self.tissue = np.unique(np.concatenate([v.ravel() for v in g.values()]))
        if len(np.unique(np.r_[self.grip, self.fixed])) != len(self.grip) + len(self.fixed):
            raise ValueError("固定点と把持点は分離してください")
        self.free = np.setdiff1d(self.tissue, np.r_[self.grip, self.fixed])
        self.movable = np.r_[self.free, self.grip]
        self.P = carriage(len(self.free), len(self.grip))
        self.indices = (3 * self.movable[:, None] + np.arange(3)).ravel()
        self.groups = []
        cells = []
        volumes = []
        modulus = []
        surface = []
        for k, s in d.sheets.items():
            conn, f = strip["connectivity"](g[k].astype(np.int32))
            i, j, law = constitutive.domain_material(d, k)
            if len(law) != 3:
                raise ValueError("基質と引張線維を持つ一定物性の組織を指定してください")
            E, v, ksi = law
            axis = self.X[conn[:, j]] - self.X[conn[:, i]]
            axis /= norm(axis, axis=1, keepdims=True)
            grad, dv = map(np.ascontiguousarray, constitutive.gradients(self.X[conn]))
            cells.append(conn)
            surface.append(f)
            group = (
                k,
                conn,
                grad,
                dv,
                np.ascontiguousarray(axis),
                E / (2 * (1 + v)),
                E * v / ((1 + v) * (1 - 2 * v)),
                ksi,
            )
            self.groups.append(group)
            volumes.append(dv[: len(f)].sum(1))
            modulus.append(np.full(len(f), E))
            if not np.array_equal(self.X[g[k]], s.reference.round(11)):
                raise ValueError(f"{k} の共有節点と初期形状が不一致です")
        self.cells = np.vstack(cells)
        self.faces = np.vstack(surface)
        self.base = volume.determinants(self.X[self.cells])[0]
        self.index, self.bidx, self.col, self.row = strip["sparsity"](
            self.cells, self.faces, np.arange(len(self.X)), self.movable
        )
        self.index = self.index.reshape(-1, 64)
        self.bones = {}
        self.bone = np.concatenate([ids - 1 for ids in d.bone_ids.values()])
        for i, (key, ((a, top), (b, reverse))) in enumerate(d.contacts.items()):
            if (
                top
                or reverse
                or not np.array_equal(a.reshape(-1, 4) - 1, self.faces)
                or b.shape[-1] != 3
                or d.contact[i].findtext("auto_penalty") != "1"
                or d.contact[i].findtext("laugon") != "0"
            ):
                raise ValueError("骨接触の面または接触条件が異なります")
            scale = float(d.contact[i].findtext("penalty"))
            kn = quad["stiffness"](
                self.X[self.faces], 4, np.concatenate(modulus) * scale, np.concatenate(volumes), True
            )
            self.bones[key] = (
                np.ascontiguousarray(b.reshape(-1, 3) - 1, dtype=np.int32),
                float(d.contact[i].findtext("search_radius")),
                kn,
            )
        if (
            not (
                0 <= distance < np.inf
                and 0 <= bone_distance < np.inf
                and 0 < stiffness < np.inf
                and 0 < bone_stiffness < np.inf
            )
            or (not distance and (improved or stiffness != 1 or bone_distance))
            or not bone_distance
            and bone_stiffness != 1
        ):
            raise ValueError("接触距離、剛性の組合せが不正です")
        self.barrier = Barrier(self.X, list(g.values()), distance, stiffness, improved=improved) if distance else None
        self.obstacle = None
        if bone_distance:
            tri = np.vstack([s[0] for s in self.bones.values()])
            self.obstacle = Barrier(
                self.X, list(g.values()), bone_distance, bone_stiffness, obstacle=tri, improved=improved
            )
        self.collisions = [b for b in (self.barrier, self.obstacle) if b is not None]
        self._supports = []
        for ids, bottom, points, fraction, axes in d.supports:
            if bottom or axes != "xyz":
                raise ValueError("立体で全並進を指定した支持部が必要です")
            times, angles = c.mount_knots
            delta = mounting_path(points[None], angles[:, None], fraction, c.plate_travel) - points
            self._supports.append((ids - 1, delta.round(11)))
        self.load = 0.0

    def sync_carriage(self, x):
        # 剛体表示用の三節点には自由度も荷重も追加しない。
        x[self.aux] = self.X[self.aux] + np.array([x[self.grip[0], 0] - self.X[self.grip[0], 0], 0.0, 0.0])

    def prescribe(self, x, t):
        c = self.d.case
        times = c.mount_knots[0]
        if not times[0] <= t <= times[-1]:
            raise ValueError("指定時刻が負荷区間の外です")
        self.load = float(np.interp(t, c.times, c.forces))
        angle = np.interp(t, c.times, c.angles)
        i = min(len(times) - 2, max(0, np.searchsorted(times, t) - 1))
        f = (t - times[i]) / (times[i + 1] - times[i])
        for ids, du in self._supports:
            x[ids] = self.X[ids] + (1 - f) * du[i] + f * du[i + 1]
        x[self.bone] = self.X[self.bone]
        ids = self.d.bone_ids["p2"] - 1
        x[ids] = rotate(self.X[ids], angle)
        x[self.grip] = self.X[self.grip] + np.array([np.mean(x[self.grip, 0] - self.X[self.grip, 0]), 0.0, 0.0])
        self.sync_carriage(x)
        return angle

    def evaluate(self, x, *, tangent=True, project=False):
        x = np.ascontiguousarray(x, dtype=float)
        if x.shape != self.X.shape or not np.isfinite(x).all():
            raise FloatingPointError("有限な節点座標が必要です")
        entries = np.zeros((len(self.col), 3, 3)) if tangent else None
        K = entries.ctypes.data if tangent else None
        elastic = np.zeros_like(x)
        stats = np.zeros((len(self.cells), 3))
        i = 0
        for name, conn, grad, dv, axis, mu, lam, ksi in self.groups:
            stop = i + len(conn)
            err = self.lib.patch_solid(
                len(conn), conn, x, self.index[i:stop], grad, dv, axis, mu, lam, ksi, elastic, K, stats[i:stop]
            )
            if err:
                raise FloatingPointError(f"{name} の非正の体積比または過大な線維伸び")
            i = stop
        contact = np.zeros_like(x)
        tables = {}
        obstacle = BarrierState(0.0, np.zeros_like(x), None, 0, None)
        if self.obstacle:
            obstacle = self.obstacle.evaluate(x, tangent=tangent, project=project)
            contact = obstacle.force
        else:
            for name, (tri, radius, kn) in self.bones.items():
                f, table = coupled["rigid_contact"](
                    self.lib, self.faces, tri, x, self.bidx, self.d.case.section_order, radius, kn, entries
                )
                tables[name] = table
                contact += f
        barrier = (
            self.barrier.evaluate(x, tangent=tangent, project=project)
            if self.barrier
            else BarrierState(0.0, np.zeros_like(x), None, 0, None)
        )
        force = (elastic + contact + barrier.force)[self.movable]
        residual = self.P.T @ force.ravel()
        residual[-1] += self.load
        tangent_matrix = None
        if tangent:
            size = len(self.movable) * 3
            H = bsr_matrix((entries, self.col, self.row), shape=(size, size)).tocsr()
            for active in (barrier, obstacle):
                if active.tangent is not None:
                    H = H + active.tangent.tocsr()[self.indices][:, self.indices]
            tangent_matrix = (self.P.T @ H @ self.P).tocsc()
        return State(x, residual, tangent_matrix, elastic, contact, barrier, obstacle, tables, stats)

    def max_step(self, x, y):
        return min((b.max_step(x, y) for b in self.collisions), default=1.0)

    def intersects(self, x):
        return any(b.intersects(x) for b in self.collisions)

    def potential(self, s):
        """保存性のある接触を両方に指定したときだけ全ポテンシャルを使う。"""
        if not self.obstacle:
            raise ValueError("元の骨接触は変形する主面の法線に従い、保存力を仮定できません")
        grip = s.x[self.grip[0], 0] - self.X[self.grip[0], 0]
        return s.solid[:, 1].sum() + s.barrier.energy + s.obstacle.energy + self.load * grip

    def equilibrium(
        self, seed, t, previous=None, *, verbose=False, maxit=32, potential=False, trust=1.0, reflect=False
    ):
        if not 0 < trust <= np.inf or (potential and not self.obstacle) or (reflect and not potential):
            raise ValueError("探索の長さ、またはポテンシャルの設定を確認してください")
        x = seed.copy()
        self.prescribe(x, t)
        if previous is not None and self.max_step(previous, x) < 1:
            raise Cutback("予測変位に交差")
        if self.intersects(x):
            raise Cutback("初期値に交差")
        it = 0
        self.reflected = 0
        while True:
            s = self.evaluate(x)
            if verbose:
                print("iter", it, t, s.error, s.barrier.count, s.barrier.separation, flush=True)
            if s.error < 1e-9:
                if self.intersects(x) or previous is not None and self.max_step(previous, x) < 1:
                    raise Cutback("収束解または直前の保存解との間に交差")
                self.sync_carriage(s.x)
                return s, it
            if it >= maxit:
                raise Cutback(f"反復上限、残差 {s.error:.8g} N")
            it += 1
            for project in [False, True] if s.barrier.count or s.obstacle.count else [False]:
                K = self.evaluate(x, project=True).tangent if project else s.tangent
                try:
                    step, negative = direction(K, s.residual, reflect)
                except RuntimeError:
                    continue
                if verbose and negative:
                    print("reflect", it, t, negative, flush=True)
                dx = (self.P @ step).reshape(-1, 3)
                y = x.copy()
                # 遠すぎる試行点では全稜が掃引候補になる。探索範囲だけを制限する。
                limit = min(1.0, trust / max(float(norm(dx, axis=1).max()), 1e-15))
                y[self.movable] += limit * dx
                cap = limit * self.max_step(x, y)
                slope = s.residual @ step
                if cap <= 0:
                    continue
                for cut in range(16):
                    scale = cap * 2.0 ** (-cut)
                    y[self.movable] = x[self.movable] + scale * dx
                    try:
                        test = self.evaluate(y, tangent=False)
                    except FloatingPointError:
                        continue
                    descent = test.error < s.error * (1 - 1e-4 * scale)
                    if potential:
                        value = self.potential(s)
                        change = self.potential(test) - value
                        tol = 1e-13 * max(1.0, abs(value))
                        descent = (slope < 0 and change < min(-tol, 1e-4 * scale * slope)) or (
                            descent and change <= tol
                        )
                    if descent:
                        self.reflected += int(negative > 0)
                        x = y
                        break
                else:
                    continue
                break
            else:
                raise Cutback(f"残差が減少しません {s.error:.8g} N")


class Cutback(RuntimeError):
    pass


def source(folder):
    meta = json.loads((folder / "case.json").read_text())
    case = PipCase(**meta["case"])
    jobs.verify_registration(folder, meta)
    raw = folder / "raw" / "solve.xplt"
    worker_data = json.loads((folder / "worker.json").read_text())
    d = make_pip(case)
    if (
        worker.digest(folder / "input/model.feb") != meta["input_sha256"]
        or (folder / "input/model.feb").read_bytes() != d.xml()
        or worker.digest(raw) != worker_data["files"]["solve.xplt"]
    ):
        raise ValueError("入力または立体の変位記録が一致しません")
    ts = xplt.saved_times(raw)
    fields = xplt.read(raw, ts, deck=d)
    if ts[0] != 0 or not np.all(np.diff(ts) > 0) or ts[-1] > case.times[-1] + 1e-6:
        raise ValueError("不正な保存時刻です")
    return d, dict(case=case.key, input=meta["input_sha256"], xplt=worker_data["files"]["solve.xplt"]), ts, fields


def secant(c, t0, t1, t2):
    """規定の角度や荷重の勾配が変わるところでも同じ材料点の変位を予測。"""
    times = np.array([t0, t1, t2])
    if not (np.diff(times) > 0).all():
        raise ValueError("予測に使う時刻が不正です")
    for field in (c.angles, c.forces):
        a, b = np.diff(np.interp(times, c.times, field))
        if a or b:
            return float(np.clip(b / a, -2.0, 2.0)) if a else 0.0
    return 0.0


def run(a):
    d, src, ts, f = source(a.parent)
    c = d.case
    start = a.start
    end = a.end if a.end is not None else len(c.times) - 1
    if not 0 <= start < end < len(c.times) or c.times[start] > ts[-1] or a.substeps < 1:
        raise ValueError("試行範囲を確認してください")
    more = dict(bone_distance=a.bone_distance, bone_stiffness=a.bone_stiffness, improved=a.improved)
    m = Dorsal(d, distance=a.distance, stiffness=a.stiffness, **more)
    src.update(more)
    src.update(
        predictor="controls",
        carriage="translated",
        potential=a.potential,
        reflect=a.reflect,
        trust=a.trust,
        distance=a.distance,
        stiffness=a.stiffness,
        start=start,
        end=end,
        substeps=a.substeps,
        ipctk=m.barrier.ip.__version__ if m.barrier else None,
    )
    a.out.mkdir(parents=True)
    jobs.save(a.out / "source.json", src)
    u = f["displacement", 0]
    if not np.isfinite(u).all():
        raise ValueError("元の保存位置が不正です")
    frames = {float(t): i for i, t in enumerate(ts)}
    t = c.times[start]
    if t not in frames:
        raise ValueError("開始時刻の保存点がありません")
    # 切り出した試験では開始状態だけに FEBio の変位を使う。
    # 以後は直前の状態と既知の支持・負荷だけで予測する。
    state, count = m.equilibrium(
        m.X + u[frames[t]], t, verbose=a.verbose, potential=a.potential, trust=a.trust, reflect=a.reflect
    )
    last = None
    steps = []

    def save(state, t, count, cutbacks):
        x = state.x
        entry = dict(
            index=len(steps),
            reflected=m.reflected,
            time=float(t),
            angle_deg=float(np.interp(t, c.times, c.angles)),
            newton=count,
            cutbacks=cutbacks,
            error_N=state.error,
            barrier_terms=state.barrier.count,
            separation_mm=state.barrier.separation,
            barrier_N_mm=state.barrier.energy,
            barrier_half_l1_N=0.5 * norm(state.barrier.force, axis=-1).sum(),
            min_gp_J=state.solid[:, 0].min(),
            elastic_N_mm=state.solid[:, 1].sum(),
            grip_dx_mm=x[m.grip[0], 0] - m.X[m.grip[0], 0],
            febio_max_mm=np.max(abs((x - m.X - u[frames[t]])[m.tissue])) if t in frames else None,
        )
        for key, tab in state.table.items():
            entry[key + "_normal_N"] = tab[:, 1].sum()
            entry[key + "_max_gap_mm"] = tab[:, 2].max()
        if m.obstacle:
            entry.update(
                bone_terms=state.obstacle.count,
                bone_separation_mm=state.obstacle.separation,
                bone_barrier_N_mm=state.obstacle.energy,
            )
            for key, ids in d.bone_ids.items():
                entry[key + "_resultant_N"] = norm(state.bone_force[ids - 1].sum(0))
        path = a.out / f"frame-{len(steps):05d}.npy"
        np.save(path, x, allow_pickle=False)
        entry["sha256"] = worker.digest(path)
        steps.append(entry)
        with (a.out / "steps.csv").open("a", newline="") as out:
            w = csv.DictWriter(out, list(entry), lineterminator="\n")
            if len(steps) == 1:
                w.writeheader()
            w.writerow(entry)
        print(
            "saved",
            len(steps) - 1,
            float(t),
            entry["angle_deg"],
            count,
            f"{state.error:.3g}",
            state.barrier.count,
            state.barrier.separation,
            entry["febio_max_mm"],
            flush=True,
        )

    save(state, t, count, 0)
    for i in range(start, end):
        targets = list(np.linspace(c.times[i], c.times[i + 1], a.substeps + 1)[1:][::-1])
        cuts = 0
        while targets:
            q = targets.pop()
            trial = state.x.copy()
            if last is not None:
                trial[m.movable] += secant(c, last[0], t, q) * (state.x[m.movable] - last[1][m.movable])
            try:
                new, count = m.equilibrium(
                    trial, q, state.x, verbose=a.verbose, potential=a.potential, trust=a.trust, reflect=a.reflect
                )
            except (Cutback, FloatingPointError) as err:
                print("retry", float(t), float(q), str(err), flush=True)
                if q - t <= (c.times[i + 1] - c.times[i]) / 4096:
                    raise
                targets.extend([q, (t + q) / 2])
                cuts += 1
                continue
            last = (t, state.x)
            state, t = new, q
            save(state, t, count, cuts)
            cuts = 0
    jobs.save(
        a.out / "complete.json",
        dict(steps=len(steps), source=worker.digest(a.out / "source.json"), history=worker.digest(a.out / "steps.csv")),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0, help="入力の必須保存点から開始する部分的な診断用")
    p.add_argument("--end", type=int)
    p.add_argument("--distance", type=float, default=0.0, help="軟部組織の接触距離 [mm]。0 は追加の接触なし")
    p.add_argument("--stiffness", type=float, default=1.0)
    p.add_argument("--bone-distance", type=float, default=0.0, help="骨と組織の接触距離 [mm]。0 は元の骨接触")
    p.add_argument("--bone-stiffness", type=float, default=1.0)
    p.add_argument("--improved", action="store_true", help="接触積分の最大値近似を切り替える")
    p.add_argument("--potential", action="store_true", help="両接触が保存性を持つ場合の探索")
    p.add_argument("--reflect", action="store_true", help="ポテンシャルの負の曲率を使う探索")
    p.add_argument("--trust", type=float, default=1.0, help="Newton 方向の試行変位上限 [mm]")
    p.add_argument("--substeps", type=int, choices=(1, 2, 4, 8, 16))
    p.set_defaults(substeps=1)
    p.add_argument("--verbose", action="store_true")
    a = p.parse_args()
    run(a)


if __name__ == "__main__":
    main()
