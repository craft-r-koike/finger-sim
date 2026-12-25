"""合成試験の独立な照合。表示の平均化前の面・要素値で判定する。"""

from __future__ import annotations

import math

import numpy as np

from .model import CONTACT_TESTS


def strip_stress(stretch, fibers):
    """F = diag(λ, 1, 1) の neo-Hookean 基質と引張線維。単位 MPa。"""
    s = np.maximum(stretch**2 - 1, 0)
    matrix = ((stretch**2 - 1) / 2.6 + (0.3 / 0.52) * np.log(stretch)) / stretch
    return matrix + (4 * stretch * s * np.exp(s**2) if fibers else 0.0)


def areas(x):
    """平面の四辺形 [面, 頂点, 成分] の現在面積。"""
    return np.linalg.norm(np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]), axis=1) / 2


def check_deck(d, a):
    c = d.case
    if c.test in CONTACT_TESTS:
        from .contact_metrics import ContactChecks

        return ContactChecks(d, a).run()
    xyz, ids, faces = d.pieces["strip"]
    ids = ids - 1
    nt = len(c.times)
    nx, ny = c.shape
    n = nx * ny * max(1, c.layers)
    values, checks, series = {}, {}, {}

    def field(name, domain, rows, width):
        v = a.get((name, domain))
        if v is None or v.shape != (nt, rows, width) or not np.isfinite(v).all():
            raise ValueError(f"出力の不足または形状違い {name}, domain {domain}")
        return v.astype(float)

    def check(key, value, target, tol):
        err = float(np.max(np.abs(np.asarray(value) - target)))
        if not math.isfinite(err):
            raise ValueError(f"nonfinite {key}")
        checks[key] = {"max_abs_error": err, "tolerance": float(tol), "ok": bool(err <= tol)}

    u = field("displacement", 0, d.n, 3)
    reaction = field("reaction forces", 0, d.n, 3)
    stress = field("stress", 1, n, 6)
    strain = field("Lagrange strain", 1, n, 6)
    pos = xyz + u[:, : len(xyz)]
    top = pos[:, ids[-1]]
    if c.layers:
        bottom = pos[:, ids[0]]
    else:
        ub = field("shell displacement", 0, d.n, 3)
        bottom = xyz[ids[0]] + ub[:, ids[0]]
        bottom[:, :, :, 2] += c.thickness if c.variant.startswith("bottom") else -c.thickness
        for side in ("top", "bottom"):
            for name in ("strain", "stress"):
                field(f"shell {side} {name}", 1, n, 6)

    if c.test == "F01":
        transverse = c.variant.endswith(("matrix", "transverse"))
        end = {"unloaded": 0.0, "compression": -1.0}.get(c.variant.split("-")[-1], 1.0)
        stride = 1 if c.variant == "raw-extension" else 2
        lam = 1 + end * np.ceil(np.arange(nt) / stride) / 4 / 20
        sigma = strip_stress(lam, not transverse)
        # 標準の reaction forces は表面節点の xyz のみ。均質・上下対称な F01とF03 に限る。
        factor = 1 if c.layers else 2
        fx = -factor * reaction[:, ids[:, :, -1].ravel(), 0].sum(axis=1)
        area = 2.0
        hold = np.arange(0, nt, stride)
        reference = sigma[hold]
        for i in hold:
            for name in ["stress"] if c.layers else ["stress", "shell top stress", "shell bottom stress"]:
                check(f"{name}_{i}_MPa", a[name, 1][i, :, 0], sigma[i], max(1e-5, abs(sigma[i]) * 0.01))
            check(f"force_{i}_N", fx[i], area * sigma[i], max(1e-5, abs(area * sigma[i]) * 0.01))
        check("end_displacement_mm", top[:, :, -1, 0], 20 * lam[:, None], 1e-5)
        check("homogeneous_strain", strain[:, :, 0], (lam[:, None] ** 2 - 1) / 2, 1e-5)
        mass = areas(xyz[faces[0] - 1]).sum() * d.case.thickness * d.case.density * 1000
        check("mass_kg", mass, 4e-5, 4e-8)
        values.update(
            mass_kg=mass,
            stress_MPa=stress[-1, :, 0].mean(),
            force_N=fx[-1],
            raw_peak_stress_error_MPa=np.max(abs(stress[:, :, 0] - sigma[:, None])),
            hold_peak_stress_error_MPa=np.max(abs(stress[hold, :, 0] - reference[:, None])),
        )
        series.update(
            holding_N=fx,
            stress_xx_MPa=stress[:, :, 0].mean(axis=1),
            stretch=lam,
            equilibrium_sample=(np.arange(nt) % stride == 0).astype(int),
        )
    elif c.test == "F02":
        directors = top - bottom
        angle = np.arctan2(directors[..., 0], directors[..., 2]).mean(axis=1)
        interior = slice(nx // 4, nx - nx // 4)
        curvature = np.diff(angle, axis=1)[:, interior] / (20 / nx)
        check("curvature_per_mm", curvature[-1], 0.001, 0.00003)
        for side, sign in (("top", 1), ("bottom", -1)):
            e = a["shell " + side + " strain", 1][:, :, 0].reshape(nt, ny, nx)[:, :, interior]
            expected = sign * 0.001 * c.thickness / 2
            check(side + "_strain", e[-1], expected, abs(expected) * 0.03)
            series[side + "_strain"] = e.mean(axis=(1, 2))
        series["curvature_per_mm"] = curvature.mean(axis=1)
        values["curvature_per_mm"] = curvature[-1].mean()
        values["bending_rigidity_N_mm2"] = (c.thickness / 0.5) ** 3 / 24000 / values["curvature_per_mm"]
    elif c.test == "F03":
        fx = -2 * reaction[:, :, 0].sum(axis=1)
        target = {"static": 0.0, "standard": 0.0004, "double": 0.0008}[c.variant]
        check("constant_acceleration_N", fx[nt // 2 :], target, abs(target) * 0.02 if target else 1e-7)
        check("imposed_translation_mm", u[:, :, 0], 5000 * c.times[:, None] ** 2, 1e-6)
        check("rigid_strain", strain, 0.0, 1e-6)
        values["force_N"] = fx[nt // 2 :].mean()
        values["startup_peak_error_N"] = np.max(np.abs(fx[1 : nt // 2] - target))
        series["steady_sample"] = (np.arange(nt) >= nt // 2).astype(int)
        series["holding_N"] = fx
    else:
        fc = field("contact force", 1, 1, 3)[:, 0]
        force = np.abs(fc[:, 2])
        series.update(normal_N=force, tangential_N=fc[:, 0])
        gap = field("contact gap", 1, nx * ny, 1)[:, :, 0]
        pressure = field("contact pressure", 1, nx * ny, 1)[:, :, 0]
        for i in range(1, 2 * len(d.surface_pairs) + 1, 2):
            f1 = field("contact force", i, 1, 3)[:, 0]
            f2 = field("contact force", i + 1, 1, 3)[:, 0]
            check(f"action_reaction_{i}_N", f1 + f2, 0.0, max(force.max() * 0.01, 1e-8))
            check(
                f"penetration_{i}_mm",
                np.maximum(field("contact gap", i, nx * ny, 1), 0),
                0.0,
                min(0.05, 0.05 * c.thickness),
            )
        check("nonnegative_pressure_MPa", np.minimum(pressure, 0), 0.0, 1e-6)
        values.update(peak_normal_N=force.max(), max_penetration_mm=max(0.0, gap.max()))
        if c.test == "F04":
            native = c.variant == "native-bottom"
            low = native or c.variant.startswith("bottom")
            contact = np.flatnonzero(force > 1e-5)
            if len(contact) == 0:
                raise ValueError("接触未検出")
            travel = abs(u[:, len(xyz), 2])
            onset = travel[contact[0]]
            target = 0.0 if c.variant.endswith("thick") else 0.1
            check("onset_mm", onset, target, 0.01)
            check("separated_N", force[travel <= target + 1e-7], 0.0, 1e-5)
            check(
                "loaded_face_displacement_mm",
                (ub if native else u)[:, : len(xyz), 2],
                (1 if low else -1) * np.maximum(0, travel - target)[:, None],
                0.001,
            )
            check("contact_direction_N", fc[:, 2], (1 if low else -1) * force, 1e-5)
            values.update(onset_mm=onset, release_mm=travel[contact[-1]])
            series["plate_travel_mm"] = travel
        if c.variant == "press":
            check("peak_load_N", force.max(), 1.0, 0.01)
            check("frictionless_N", fc[:, 0], 0.0, 0.001)
            check("returned_N", force[-1], 0.0, 0.001)
        elif c.test in {"F05", "speed"}:
            # 対向する面が相対的に動いていること自体も検査する。
            slide = u[:, ids[-1].ravel(), 0].mean(axis=1) - u[:, len(xyz) :, 0].mean(axis=1)
            friction_work = np.cumsum(np.diff(slide, prepend=slide[0]) * fc[:, 0])
            series.update(relative_slide_mm=slide, friction_work_N_mm=friction_work)
            forward = (c.times / c.times[-1] > 0.35) & (c.times / c.times[-1] < 0.60)
            reverse = c.times / c.times[-1] > 0.75
            mu = 0.0 if c.variant.endswith("free") else 0.1
            values.update(
                steady_normal_N=force[forward].mean(),
                forward_N=fc[forward, 0].mean(),
                reverse_N=fc[reverse, 0].mean(),
                friction_work_N_mm=friction_work[-1],
            )
            phases = [(forward, 1)] if c.variant == "glide" else [(forward, 1), (reverse, -1)]
            for idx, (mask, sign) in enumerate(phases):
                check(f"normal_{idx}_N", force[mask], 1.0, 0.01)
                check(f"sliding_{idx}_N", fc[mask, 0], sign * mu, 0.005 if mu else 0.001)
                check(f"slip_direction_{idx}", np.sign(np.diff(slide[mask])), -sign, 0.0)
            check("positive_friction_work_N_mm", max(0.0, friction_work[-1]), 0.0, 1e-8)
        if c.test == "F06":
            # 変形後の実面積で面圧を集計。シェルは上面、ソリッドは厚さ全層を保存。
            w = areas(pos[-1, faces[-1] - 1])
            p = pressure[-1]
            order = np.argsort(p)
            p95 = p[order][np.searchsorted(np.cumsum(w[order]), 0.95 * sum(w))]
            check("pressure_integral_N", p @ w, force[-1], 0.01 * force[-1])
            if c.layers:
                check("two_plate_balance_N", fc + field("contact force", 3, 1, 3)[:, 0], 0.0, 0.01 * force[-1])
            width = top[:, -1, nx // 2, 1] - top[:, 0, nx // 2, 1]
            thickness = (top - bottom)[:, ny // 2, nx // 2, 2]
            check("central_thickness_mm", thickness[-1], 0.45, 0.0005)
            if force[-1] <= 0 or p95 <= 0:
                raise ValueError("圧縮時の反力なし")
            layers = stress[-1, :, 2].reshape(-1, ny, nx)
            values.update(
                force_N=force[-1],
                width_mm=width[-1],
                thickness_mm=thickness[-1],
                pressure_p95_MPa=p95,
                through_thickness_MPa=layers.mean(axis=(1, 2)).tolist(),
            )
            series.update(width_mm=width, thickness_mm=thickness)
    return values, checks, series


def cross_checks(rows):
    """項目間の比と収束を検査。単一メッシュだけで収束を宣言しない。"""
    metrics = {(r["test"], r["variant"], r["level"]): r["metrics"] for r in rows if r["status"] == "completed"}
    out = {}

    def limit(k, value, target, tol):
        out[k] = {"value": value, "target": target, "tolerance": tol, "ok": bool(abs(value - target) <= tol)}

    for level in range(3):

        def pair(test, a, b, key, level=level):
            entries = [metrics.get((test, v, level)) for v in (a, b)]
            return [i[key] for i in entries] if all(entries) else None

        for kind in ("shell", "solid"):
            stress = pair("F01", kind + "-extension", kind + "-matrix", "stress_MPa")
            if stress:
                limit(f"F01_{kind}_fiber_MPa_{level}", stress[0] - stress[1], 0.435046783624, 0.00435047)
        rigidity = pair("F02", "single", "double", "bending_rigidity_N_mm2")
        if rigidity and rigidity[0]:
            limit(f"F02_rigidity_ratio_{level}", rigidity[1] / rigidity[0], 8.0, 0.4)
        inertia = pair("F03", "standard", "double", "force_N")
        if inertia and inertia[0]:
            limit(f"F03_inertia_ratio_{level}", inertia[1] / inertia[0], 2.0, 0.04)
        for side in ("top", "bottom"):
            onset = pair("F04", side, side + "-thick", "onset_mm")
            if onset:
                limit(f"F04_{side}_shift_mm_{level}", onset[0] - onset[1], 0.1, 0.01)
    for level in (1, 2):
        coarse = metrics.get(("F06", "solid", level - 1))
        fine = metrics.get(("F06", "solid", level))
        if coarse and fine:
            for k in ("force_N", "width_mm", "thickness_mm", "pressure_p95_MPa"):
                limit(
                    f"F06_{k}_{level}", coarse[k], fine[k], abs(fine[k]) * (0.05 if k == "pressure_p95_MPa" else 0.03)
                )
    return out
