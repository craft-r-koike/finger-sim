"""A3 の立体だけを解き、FDP から伝わる運動と A3 自身の分割を切り分ける。

FDP の材料面と A3 の付着両端を全体解から駆動する。局所では A3 全域を解く。
各姿勢の直前の変位・速度は全体解にそろえ、履歴全体を解く場合と分ける。
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import runpy
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix

from fingersim.fem import jobs
from fingersim.fem.pip import constitutive, normal
from fingersim.fem.pip.model import DENSITY, PipCase
from fingersim.fem.pip.pressure import pressure_interval

HERE = Path(__file__).resolve().parent
strip = runpy.run_path(str(HERE / "check-pip-strip.py"))
quad = strip["quad"]
refine = strip["refine"]
C = constitutive.CORNERS
SHAPE = np.prod(1 + C[:, None] * C / np.sqrt(3), -1) / 8


@cache
def kernel(*, coupled=False, paired=False):
    if paired and not coupled:
        raise ValueError("双方向の面積分には両面の接線を使います")
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "pulley.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "pip-pulley.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        dll = ctypes.CDLL(str(lib))
        fn = dll.paired_coupled_contact if paired else dll.coupled_contact if coupled else dll.pulley_contact
    idx = np.ctypeslib.ndpointer("int32", flags="C_CONTIGUOUS")
    ptr = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    i, f = ctypes.c_int, ctypes.c_double
    if coupled:
        fn.argtypes = [i, idx, i, idx, ptr, ptr, i, f, ptr, f, f, idx, ptr, ptr, i, idx, ctypes.c_void_p, ptr] + (
            [ptr, ptr, ptr] if paired else []
        )
        fn.restype = i
        return fn
    fn.argtypes = [i, idx, i, idx, ptr, ptr, ptr, ptr, i, f, ptr, f, f, idx, ptr, ptr, ctypes.c_void_p, ptr]
    fn.restype = None
    return fn


def quads(nodes, reverse=False):
    if nodes.ndim != 2 or min(nodes.shape) < 2:
        raise ValueError("面の格子が必要です")
    a = np.stack([nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, 1:], nodes[1:, :-1]], -1).reshape(-1, 4)
    return np.ascontiguousarray(a[:, ::-1] if reverse else a, dtype=np.int32)


def predictor(x, v, dt):
    """一般化 α 法で 2a(new)−a(old) = 2(x(new)−x(old)−v(old) Δt)/Δt²。"""
    if not 0 < dt < np.inf:
        raise ValueError("時刻が増加していません")
    return x + v * dt


def update(x_new, x, v, a, dt):
    acc = (x_new - predictor(x, v, dt)) / (dt * dt) + 0.5 * a
    return v + dt * (1.5 * acc - 0.5 * a), acc


def mass(cells, dv, n):
    """整合質量。1 成分の自由度に対応する行列。"""
    local = DENSITY * np.einsum("eg,gi,gj->eij", dv, SHAPE, SHAPE)
    rows = np.broadcast_to(cells[:, :, None], local.shape)
    cols = np.broadcast_to(cells[:, None, :], local.shape)
    return coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(n, n)).tocsr(), local


class Pulley(strip["Patch"]):
    """基準形状・材料軸・親面ごとの法線係数を保つ細分。付着端は周方向の両端。"""

    def __init__(self, reference, eps, factors=(1, 1, 1), *, order=4, radius=1.2, mu=0.04, reg=0.12):
        if (
            reference.ndim != 4
            or reference.shape[-1] != 3
            or min(reference.shape[:3]) < 2
            or reference.shape[1] < 3
            or not np.isfinite(reference).all()
            or order not in (2, 4, 8)
            or not 0 < radius < np.inf
            or not 0 <= mu < np.inf
            or not 0 < reg < np.inf
        ):
            raise ValueError("A3 の基準形状または接触条件が不正です")
        coarse_shape = np.subtract(reference.shape[1:3], 1)
        if eps.shape != (np.prod(coarse_shape),) or not np.isfinite(eps).all() or eps.min() <= 0:
            raise ValueError("A3 の面ごとの法線係数が必要です")
        self.dll = strip["backend"]()
        self.kn, self.friction, self.reg, self.radius, self.order = eps, mu, reg, radius, order
        self.factors = factors
        X = refine(reference, factors)
        self.shape = X.shape
        self.X = X.reshape(-1, 3)
        grid = self.grid = np.arange(len(self.X), dtype=np.int32).reshape(X.shape[:-1])
        self.cells = strip["connectivity"](grid)[0]
        self.faces = quads(grid[-1])
        self.nested = grid.size > 10000
        nodes = grid[:, 1:-1, :]
        self.movable = strip["separator_order"](nodes) if self.nested else nodes.ravel()
        self.k_solid, self.k_face, self.col, self.row = strip["sparsity"](self.cells, self.faces, grid, self.movable)
        self.grad, self.dv = map(np.ascontiguousarray, constitutive.gradients(self.X[self.cells]))
        self.M, local = mass(self.cells, self.dv, len(self.X))
        mapped = self.k_solid.ravel()
        active = mapped >= 0
        self.mass_entries = np.bincount(mapped[active], weights=local.ravel()[active], minlength=len(self.col))
        # 線維は親 HEX8 の節点 1→4。子の個数や形状で変えない。
        axes = [np.repeat(np.arange(s - 1), k) for s, k in zip(reference.shape[:3], factors, strict=True)]
        indices = np.meshgrid(*axes, indexing="ij")
        d = np.diff(reference, axis=1)[:-1, :, :-1][tuple(indices)].reshape(-1, 3)
        self.axis = np.ascontiguousarray(d / np.linalg.norm(d, axis=1, keepdims=True))
        self.parent = np.ravel_multi_index(tuple(q[-1].ravel() for q in indices[1:]), coarse_shape)
        self.stiffness = np.ascontiguousarray(eps[self.parent], dtype=float)
        E, nu, self.ksi = 12.0, 0.3, 160.0
        self.mu, self.lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        self.step = None

    def drive(self, x_prev, v_prev, y, y_prev, dt):
        if (
            x_prev.shape != self.shape
            or v_prev.shape != self.shape
            or not np.isfinite([x_prev, v_prev]).all()
            or y.shape != y_prev.shape
            or y.ndim != 3
            or y.shape[-1] != 3
            or not np.isfinite([y, y_prev]).all()
        ):
            raise ValueError("増分開始時の状態か腱の駆動面が不正です")
        predict = predictor(x_prev, v_prev, dt)
        self.step = dt
        self.prev, self.predict, self.y, self.yprev = (
            np.ascontiguousarray(value, dtype=float).reshape(-1, 3) for value in (x_prev, predict, y, y_prev)
        )
        self.other = quads(np.arange(len(self.y)).reshape(y.shape[:2]), True)

    def evaluate(self, x, multiplier=1.0, *, tangent=True):
        if self.step is None:
            raise ValueError("直前の状態と FDP の運動が必要です")
        x = np.ascontiguousarray(x, dtype=float).reshape(-1, 3)
        if x.shape != self.X.shape or not np.isfinite(x).all() or not 0 < multiplier < np.inf:
            raise ValueError("位置または係数倍率が不正です")
        solid = np.zeros_like(x)
        contact = np.zeros_like(x)
        fdp = np.zeros_like(self.y)
        volume = np.zeros((len(self.cells), 3))
        surface = np.zeros((len(self.faces), 7))
        entries = np.zeros((len(self.col), 3, 3)) if tangent else None
        matrix = entries.ctypes.data if tangent else None
        err = self.dll.patch_solid(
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
            solid,
            matrix,
            volume,
        )
        if err:
            raise FloatingPointError("体積比が非正または線維ひずみが過大です")
        kernel()(
            len(self.faces),
            self.faces,
            len(self.other),
            self.other,
            x,
            self.prev,
            self.y,
            self.yprev,
            self.order,
            self.radius,
            self.stiffness * multiplier,
            self.friction,
            self.reg * self.step,
            self.k_face,
            contact,
            fdp,
            matrix,
            surface,
        )
        if not np.isfinite(contact).all() or not np.isfinite(surface).all():
            raise FloatingPointError("接触計算の不正値")
        inertia = (self.M @ (x - self.predict)) * (2 / self.step**2)
        K = None
        if tangent:
            diagonal = np.arange(3)
            entries[:, diagonal, diagonal] += self.mass_entries[:, None] * (2 / self.step**2)
            n = len(self.movable) * 3
            K = bsr_matrix((entries, self.col, self.row), shape=(n, n))
        result = strip["State"](x, solid + inertia, contact, self.movable, volume, surface, K)
        result.inertia = inertia
        result.fdp = fdp
        return result


def reference(job, *, coupled=False):
    meta = json.loads((job / "case.json").read_text())
    c = PipCase(**meta["case"])
    paired = c.paired_contact and c.nominal_penalty and c.contact_tangent == "full" and c.position_correction
    if (
        not (c.volar and c.layers and c.dynamic and c.section_order)
        or c.sheath_scale != 1
        or not (c.tensor_penalty or (coupled and paired))
        or c.reverse
    ):
        raise ValueError("掌側の基準 A3 と区間積分、両面の場合は補正位置と完全な接線を使う連成試験が必要です")
    jobs.verify_registration(job, meta)
    trial = jobs.read_trial(job, c, meta)
    if trial.fields and "normal_gap" not in trial.checks:
        normal.inspect_trial(trial)
    if trial.row["status"] != "completed":
        raise ValueError("親の全体モデルが単独検査を通過していません")
    d = trial.deck
    if paired:
        from types import SimpleNamespace

        checker = runpy.run_path(str(HERE / "check-pip-paired.py"))
        info = json.loads((job / "worker.json").read_text())
        checker["check_hash"](info, True)
        checker["coordinates"](SimpleNamespace(d=d, f=trial.fields, info=info))
    s = d.sheets["a3"]
    j = list(d.contacts).index("fdp_a3")
    ((a, _), (b, _)) = d.contacts["fdp_a3"]
    if (
        constitutive.domain_material(d, "a3") != (0, 3, (12.0, 0.3, 160.0))
        or not np.array_equal(a, s.surface())
        or not np.array_equal(b, d.sheets["fdp"].surface(True))
    ):
        raise ValueError("A3 の材料軸または接触面が一致しません")
    spec = d.contact[j]
    if spec.findtext("auto_penalty") == "0":
        eps = np.full(a.size // 4, float(spec.findtext("penalty")))
    else:
        q = quads(np.arange(np.prod(s.nodes.shape[1:])).reshape(s.nodes.shape[1:]))
        top = s.reference[-1].reshape(-1, 3)[q]
        bottom = s.reference[-2].reshape(-1, 3)[q]
        volume = constitutive.gradients(np.concatenate([bottom, top], axis=1))[1].sum(1)
        eps = quad["stiffness"](top, 4, 12 * float(spec.findtext("penalty")), volume, True)
    if c.mu != float(spec.findtext("fric_coeff")) or c.contact_points != 4:
        raise ValueError("摩擦係数または基準積分の不一致")
    return trial, eps, float(spec.findtext("search_radius")), 2 * j + 1


def driving_grid(s, c, width, length):
    """元からある線を保ち、細分して追加された FDP 節点だけを省く。"""
    if (
        width not in (1, 2, 4, 8, 16)
        or length not in (1, 2, 4, 8, 16)
        or (width > 1 and c.fdp_section != "facets")
        or c.fdp_width_factor % width
        or c.fdp_length_factor % length
    ):
        raise ValueError("同じ初期形状の FDP を得られる細分だけを戻してください")
    ref = s.reference
    indices = (slice(None), slice(None, None, width), slice(None, None, length))
    if not np.allclose(refine(ref[indices], (1, width, length)), ref, rtol=0, atol=2e-11):
        raise ValueError("FDP の基準面が変化しています")
    return s.nodes[indices] - 1, ref[indices]


def classify(d, i):
    c = d.case
    if d.times[i] < c.times[c.preload]:
        return "preload"
    return "flexion" if d.times[i] <= c.times[c.angles.argmax()] else "extension"


def pressure(a, f):
    rank = pressure_interval(a, f)
    return dict(area_mm2=a.sum(), load_N=f.sum(), p95_MPa=rank and rank["p95_MPa"], face_id=rank and rank["face_id"])


def summarize(patch, trial, state, i, surface_index, seed, velocity, iteration):
    from fingersim.fem.pip.volume import bound, determinants

    d, f = trial.deck, trial.fields
    area, load, peak, potential, square, shear, loss = state.pressure.T

    def original(key):
        return f["fs " + key, surface_index][i, :, 0].astype(float)

    A, F = original("contact area"), original("normal load")
    a, b = [np.bincount(patch.parent, weights=u, minlength=len(A)) for u in (area, load)]
    if not np.allclose([a.sum(), b.sum()], [area.sum(), load.sum()], rtol=1e-12, atol=1e-13):
        raise ValueError("A3 の親面に戻した荷重または面積の不一致")
    gp = normal.bound_gap(state.x[patch.faces], patch.y[patch.other], 0.0165, patch.radius)
    det, dv = determinants(state.x[patch.cells])
    J = bound(patch.coeffs, det)
    np.testing.assert_allclose((dv / patch.dv).min(1), state.volume[:, 0], rtol=1e-10, atol=1e-12)
    ends = patch.grid[:, [0, -1], :].ravel()
    supports = state.internal[ends] + state.contact[ends]
    knots = d.sheets["a3"].nodes[:, [0, -1], :].ravel() - 1
    parent_force = -f["reaction forces", 0][i, knots].astype(float)
    parent_ends = seed[:: patch.factors[0], :, :: patch.factors[2]][:, [0, -1]].reshape(-1, 3)
    net = supports.sum(0) - state.inertia.sum(0) - state.contact.sum(0)
    moment = np.cross(state.x[ends], supports).sum(0) - np.cross(state.x, state.inertia + state.contact).sum(0)
    speed = velocity.reshape(-1, 3)
    normal_sum = load.sum()
    if not np.array_equal(seed.reshape(-1, 3)[ends], state.x[ends]):
        raise ValueError("A3 の固定端と規定の運動が一致しません")
    r = dict(
        index=i,
        phase=classify(d, i),
        angle_deg=float(d.angles[i]),
        time_s=d.times[i],
        prescribed=i in d.base_indices,
        **pressure(area, load),
        **{"grouped_" + k: v for k, v in pressure(a, b).items()},
        **{"whole_" + k: v for k, v in pressure(A, F).items()},
        effective_area_mm2=(normal_sum**2 / square.sum()) if normal_sum else 0,
        shear_N=shear.sum(),
        loss_N_mm=loss.sum(),
        parent_shear_N=original("shear load").sum(),
        parent_loss_N_mm=original("friction loss").sum(),
        elastic_N_mm=state.volume[:, 1].sum(),
        penalty_N_mm=potential.sum(),
        kinetic_N_mm=0.5 * np.sum(speed * (patch.M @ speed)),
        min_gauss_J=state.volume[:, 0].min(),
        min_lower_J=J.lower,
        min_upper_J=J.upper,
        normal_status=gp["state"],
        max_solver_gap_mm=peak.max(),
        normal_lower_mm=gp["lower_mm"],
        normal_upper_mm=gp["upper_mm"],
        max_nodal_change_mm=abs(state.x - seed.reshape(-1, 3)).max(),
        max_area_change_mm2=abs(A - a).max(),
        max_face_load_change_N=abs(F - b).max(),
        support_change_N=np.linalg.norm(parent_force.sum(0) - supports.sum(0)),
        support_moment_change_N_mm=np.linalg.norm(
            np.cross(seed.reshape(-1, 3)[ends], supports).sum(0) - np.cross(parent_ends, parent_force).sum(0)
        ),
        iterations=iteration,
        solver_residual_N=state.error,
        force_residual_N=np.linalg.norm(net),
        moment_residual_N_mm=np.linalg.norm(moment),
        pair_residual_N=np.linalg.norm(state.contact.sum(0) + state.fdp.sum(0)),
    )
    return r, supports


def reaction_work(state, old, ends):
    a = state.internal[ends] + state.contact[ends]
    b = old.internal[ends] + old.contact[ends]
    shift = state.x - old.x
    return (
        0.5 * np.sum((a + b) * shift[ends]),
        0.5 * np.sum((state.contact + old.contact) * shift),
        0.5 * np.sum((state.inertia + old.inertia) * shift),
    )


def work(rows, *, external_drive=True):
    """仕事は全体と同じ規約。ペナルティ蓄積分は別記し、合否から差し引かない。"""

    def array(name):
        return np.array([r[name] for r in rows])

    drive = array("fdp_step_N_mm") if external_drive else 0.0
    step = array("support_step_N_mm") + drive
    total = step.cumsum()
    variation = float(abs(step).sum())
    energy = array("elastic_N_mm") + array("kinetic_N_mm")
    residual = total - (energy - energy[0]) - array("loss_N_mm").cumsum()
    inertial = array("inertia_step_N_mm").cumsum() - array("kinetic_N_mm") + rows[0]["kinetic_N_mm"]
    contact = (drive + array("contact_step_N_mm") - array("loss_N_mm")).cumsum()
    for i, r in enumerate(rows):
        r.update(
            work_N_mm=total[i],
            residual_N_mm=residual[i],
            inertial_defect_N_mm=inertial[i],
            contact_defect_N_mm=contact[i],
        )
    peak = float(abs(residual).max())
    return dict(
        variation_N_mm=variation,
        peak_work_error_N_mm=peak,
        peak_work_fraction=peak / variation if variation else None,
        limit_N_mm=max(1e-7, 0.02 * variation),
        ok=bool(peak <= max(1e-7, 0.02 * variation)),
    )


def audit(rows, trial, x, y, cycle):
    from types import SimpleNamespace

    from fingersim.fem.pip.surfaces import penetration, swept

    d = trial.deck
    if cycle:
        w = work(rows)
    else:
        w = None
    selected = [r["index"] for r in rows]
    surfaces = dict(a3=x, fdp=y)
    # 両 FDS の位置も残し、局所の変更で新しい接触相手が生じていないか検査する。
    for key in ("fds_radial", "fds_ulnar"):
        sheet = d.sheets[key]
        surfaces[key] = sheet.reference + trial.fields["displacement", 0][
            np.ix_(selected, (sheet.nodes - 1).ravel())
        ].reshape(len(rows), *sheet.reference.shape)
    loc = SimpleNamespace(
        case=d.case, sheets=d.sheets, deformable=d.deformable, times=d.times[selected], angles=d.angles[selected]
    )
    outer, _, _ = penetration(loc, surfaces)
    between = swept(loc, surfaces) if cycle else None
    failures = []
    for key, ok in (
        ("J", min(r["min_lower_J"] for r in rows) > 0),
        ("surface", outer["ok"]),
        ("swept", not cycle or between["ok"]),
        ("work", not cycle or w["ok"]),
        (
            "normal_gap",
            all(
                r["normal_status"] == "within" and max(r["normal_upper_mm"], r["max_solver_gap_mm"]) <= 0.0165
                for r in rows
            ),
        ),
        ("force", max(r["force_residual_N"] for r in rows) <= 0.01 * d.case.load),
        ("moment", max(r["moment_residual_N_mm"] for r in rows) <= 0.04 * d.case.load),
        ("contact", max(r["pair_residual_N"] for r in rows) <= 1e-9),
    ):
        if not ok:
            failures.append(key)
    return dict(local_checks_ok=not failures, violations=failures, cycle=cycle, work=w, surface=outer, swept=between)


def run(args):
    trial, eps, radius, index = reference(args.parent)
    d, f = trial.deck, trial.fields
    c = d.case
    s = d.sheets["a3"]
    ids, Y = driving_grid(d.sheets["fdp"], c, args.stride_width, args.stride_length)
    faces = f["displacement", 0]
    factors = args.depth, args.width, args.length
    order = args.order or c.section_order
    patch = Pulley(s.reference, eps, factors, order=order, radius=radius, mu=c.mu, reg=c.regularization)
    from fingersim.fem.pip.volume import determinants

    patch.coeffs = determinants(patch.X[patch.cells])[0]
    cycle = not args.poses
    steps = list(range(len(d.times))) if cycle else list(map(int, d.base_indices[strip["locate"](c, args.poses)]))
    args.out.mkdir(parents=True, exist_ok=False)
    base = dict(
        key=c.key,
        parent_input=trial.row["input_sha256"],
        parent_xplt=trial.row["xplt_sha256"],
        stride_width=args.stride_width,
        stride_length=args.stride_length,
        depth=args.depth,
        width=args.width,
        length=args.length,
        order=order,
        scale=args.scale,
        steps=steps,
        control=(
            order == c.section_order
            and args.scale == 1
            and args.stride_width == args.stride_length == 1
            and factors == (1, 1, 1)
        ),
    )
    jobs.save(args.out / "input.json", base)
    shape = (len(steps), *patch.shape)
    pos = np.lib.format.open_memmap(args.out / "a3.npy", mode="w+", dtype=float, shape=shape)
    drive = np.lib.format.open_memmap(args.out / "fdp.npy", mode="w+", dtype=float, shape=(len(steps), *Y.shape))
    table = np.zeros((len(steps), len(patch.faces), 7))
    rows = []
    previous = None
    v = a = np.zeros_like(s.reference)
    prev = s.reference
    old_y = Y
    ends = patch.grid[:, [0, -1], :].ravel()
    for i in range(steps[-1] + 1):
        y = Y + faces[i, ids]
        seed = s.reference + faces[i, s.nodes - 1]
        dt = d.times[i] - d.times[i - 1] if i else d.times[1] - d.times[0]
        if i in steps:
            j = len(rows)
            t = refine(seed, factors)
            start = prev if cycle else refine(prev, factors)
            vel = v if cycle else refine(v, factors)
            acc = a if cycle else refine(a, factors)
            if not i:
                start = patch.X.reshape(patch.shape)
                vel = acc = np.zeros(patch.shape)
            patch.drive(start, vel, y[0], old_y[0], dt)
            if not i:
                if np.any(seed != s.reference):
                    raise ValueError("初期状態で変位が非零")
                state = patch.evaluate(start, args.scale, tangent=False)
                if state.error > 1e-9:
                    raise ValueError("初期状態が釣り合っていません")
                history = []
            else:
                state, history = patch.solve(t, args.scale)
            pos[j], drive[j], table[j] = state.x.reshape(patch.shape), y, state.pressure
            new_v, new_a = update(pos[j], start, vel, acc, dt)
            r, _ = summarize(patch, trial, state, i, index, t, new_v, len(history))
            if cycle:
                if i:
                    ws, wc, wi = reaction_work(state, previous, ends)
                    wf = 0.5 * np.sum((state.fdp + previous.fdp) * (y[0] - old_y[0]).reshape(-1, 3))
                else:
                    ws = wc = wi = wf = 0.0
                r.update(support_step_N_mm=ws, contact_step_N_mm=wc, inertia_step_N_mm=wi, fdp_step_N_mm=wf)
                state.tangent = None
                previous = state
                v, a, prev = new_v, new_a, pos[j]
            rows.append(r)
            print(
                i,
                len(history),
                r["p95_MPa"],
                r["whole_p95_MPa"],
                r["max_nodal_change_mm"],
                r["normal_status"],
                flush=True,
            )
        if not cycle:
            v, a = update(seed, prev, v, a, dt)
            prev = seed
        old_y = y
    pos.flush()
    drive.flush()
    np.save(args.out / "surface.npy", table)
    status = audit(rows, trial, pos, drive, cycle)
    with (args.out / "pulley.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    jobs.save(args.out / "audit.json", status)
    print(len(rows), "states", status["violations"], status["work"], flush=True)
    if not status["local_checks_ok"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--poses", nargs="+", help="指定姿勢だけを、直前の親モデルの履歴から解く。省略時は A3 の全増分を解く"
    )
    for name, help_text in (
        ("depth", "A3 の厚さ方向の細分倍率"),
        ("width", "A3 の周方向の細分倍率"),
        ("length", "A3 の指の長手方向の細分倍率"),
        ("stride-width", "FDP の幅方向に残す節点列の間隔（細分数の約数）"),
        ("stride-length", "FDP の長手方向に残す節点列の間隔（細分数の約数）"),
    ):
        p.add_argument("--" + name, type=int, choices=(1, 2, 4, 8, 16), default=1, help=help_text)
    p.add_argument("--order", type=int, choices=(2, 4, 8))
    p.add_argument("--scale", type=float, choices=(0.5, 1, 2, 4, 8), default=1.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
