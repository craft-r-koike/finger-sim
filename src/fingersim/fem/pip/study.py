"""PIP の荷重対照・立体照合・収束実験を一つの再現可能なバッチにする。"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import jobs
from . import REFINEMENT_SUITES, SUITES, constitutive, excursion, pressure, refinement, work
from .comparison import Observation, evaluate
from .mechanics import STATIONS, history
from .model import STOPS, PipCase, baselines
from .sliding import reconstruction
from .surfaces import bone_clearance, overlay_clearance
from .viewer import packet, write_html

RELEASE_CONTROLS = ("dorsal_15", "central_free_15", "triangle_free", "transverse_free")


def plan(suite="cycle") -> dict[str, PipCase]:
    if suite not in SUITES:
        raise ValueError("未知の PIP 試験群")
    if suite == "insertion":
        return refinement.insertion()
    if suite == "pressure":
        return refinement.pressure()
    if suite == "refinement":
        return refinement.pressure() | refinement.insertion()
    if suite == "sections":
        return refinement.sections()
    if suite == "support":
        return refinement.support()
    if suite == "profiles":
        return refinement.profiles()
    if suite == "attachment_controls":
        return refinement.attachment_controls()
    if suite == "dorsal_layers":
        return refinement.dorsal_layers()
    if suite == "section_components":
        return refinement.section_components()
    if suite == "paired_steps":
        return refinement.paired_steps()
    if suite == "fdp_length":
        return refinement.fdp_length()
    if suite == "footprint_layers":
        return refinement.footprint_layers()
    if suite == "volar_grading":
        return refinement.volar_grading()
    if suite == "volar_layers":
        return refinement.volar_layers()
    if suite == "thickness":
        return refinement.thickness()
    if suite == "grids":
        return refinement.grids()
    if suite == "grading":
        return refinement.grading()
    if suite == "edges":
        return refinement.edges()
    if suite == "fitting":
        return refinement.fitting()
    if suite == "enthesis":
        return refinement.enthesis()
    if suite == "fds_margin":
        return refinement.fds_margin()
    if suite == "lengths":
        return refinement.lengths()
    if suite == "widths":
        return refinement.widths()
    if suite == "variation":
        return refinement.variation()
    if suite == "paired":
        return refinement.paired()
    if suite == "distortion":
        return refinement.distortion()
    if suite == "paired_margin":
        return refinement.paired_margin()
    if suite == "paired_layers":
        return refinement.paired_layers()
    if suite == "precision_controls":
        return refinement.precision_controls()
    if suite == "precision":
        return refinement.precision()
    if suite == "compression":
        return refinement.compression()
    if suite == "recess":
        return refinement.recess()
    if suite == "directions":
        return refinement.directions()
    if suite == "mounts":
        return refinement.mounts()
    d, v = baselines()
    small = {"dorsal_15": replace(d, angle=15), "volar_15": PipCase(variant="flexors", angle=15)}
    if suite == "small":
        return small
    slip = {
        "volar_dx": replace(v, slip_x=True),
        "volar_low_dx": replace(v, load=0.5, slip_x=True),
        "volar_stiff_dx": replace(v, penalty=2, slip_x=True),
        "volar_stiff_shell_dx": replace(v, penalty=2, solid_layers=0, slip_x=True),
    }
    if suite == "slip":
        return slip
    cases = {
        "volar": v,
        "volar_low": replace(v, load=0.5),
        "volar_four": replace(v, solid_layers=4),
        "volar_stiff": replace(v, penalty=2),
        "volar_stiff_shell": replace(v, penalty=2, solid_layers=0),
        "volar_low_shell": replace(v, load=0.5, solid_layers=0),
        "dorsal": d,
        "dorsal_two": replace(d, solid_layers=2),
        "dorsal_one_degree": replace(d, increment=1),
    }
    if suite == "cycle":
        return cases
    cases.update(small)
    cases.update(slip)
    for prefix, c in (("dorsal", d), ("volar", v)):
        cases.update(
            {
                prefix + "_medium": replace(c, level=1),
                prefix + "_fine": replace(c, level=2),
                prefix + "_bone_medium": replace(c, bone_level=1),
                prefix + "_bone_fine": replace(c, bone_level=2),
                prefix + "_half_degree": replace(c, increment=0.5),
                prefix + "_soft": replace(c, penalty=0.5),
                prefix + "_reverse": replace(c, reverse=True),
                prefix + "_eight": replace(c, solid_layers=8),
                prefix + "_long": replace(c, solid_layers=2, extension=4),
                prefix + "_proximal": replace(c, shift=-0.25),
                prefix + "_distal": replace(c, shift=0.25),
            }
        )
    cases.update(
        dorsal_four=replace(d, solid_layers=4),
        dorsal_cosine_medium=replace(d, level=1, central_grid="cosine"),
        dorsal_cosine_fine=replace(d, level=2, central_grid="cosine"),
        dorsal_uniform=replace(d, central_grid="uniform"),
        dorsal_uniform_medium=replace(d, level=1, central_grid="uniform"),
        dorsal_uniform_fine=replace(d, level=2, central_grid="uniform"),
        dorsal_stiff=replace(d, penalty=2),
        dorsal_reverse_medium=replace(d, reverse=True, bone_level=1),
        dorsal_reverse_two=replace(d, reverse=True, solid_layers=2),
        dorsal_reverse_soft=replace(d, reverse=True, penalty=0.5),
        central_free=replace(d, variant="central-release"),
        central_free_two=replace(d, variant="central-release", solid_layers=2),
        central_free_stiff=replace(d, variant="central-release", penalty=2),
        central_free_medium=replace(d, variant="central-release", level=1),
        # 90° の途中結果を使わず、新しい無荷重状態から小角度の往復も求める。
        central_free_15=replace(d, variant="central-release", angle=15),
        central_free_15_medium=replace(d, variant="central-release", angle=15, level=1),
        dorsal_15_medium=replace(d, angle=15, level=1),
        triangle_free=replace(d, variant="triangle-release"),
        transverse_free=replace(d, variant="transverse-release"),
        volar_shell=replace(v, solid_layers=0),
        volar_shell_medium=replace(v, solid_layers=0, level=1),
        volar_low_medium=replace(v, load=0.5, level=1),
        volar_area=replace(v, traction="area"),
        volar_area_low=replace(v, traction="area", load=0.5),
        volar_compliant_a3=replace(v, sheath_scale=0.5),
        volar_stiff_a3=replace(v, sheath_scale=2),
        volar_compliant_a3_penalty2=replace(v, sheath_scale=0.5, penalty=2),
        volar_stiff_a3_penalty2=replace(v, sheath_scale=2, penalty=2),
        volar_low_fds=replace(v, fds_load=0.175),
        volar_low_both=replace(v, fds_load=0.175, load=0.5),
        volar_static_two=replace(v, dynamic=False, mu=0),
        volar_static=PipCase(variant="flexors"),
        volar_two_degrees=replace(v, increment=2),
        volar_no_friction=replace(v, mu=0),
        volar_stiff_low=replace(v, penalty=2, load=0.5),
        volar_stiff_low_shell=replace(v, penalty=2, load=0.5, solid_layers=0),
        volar_stiff_four=replace(v, penalty=2, solid_layers=4),
        volar_stiff_eight=replace(v, penalty=2, solid_layers=8),
        volar_low_four=replace(v, load=0.5, solid_layers=4),
        volar_low_eight=replace(v, load=0.5, solid_layers=8),
        volar_mid_load=replace(v, load=0.75),
        volar_plate_minus=replace(v, plate_travel=3.05),
        volar_plate_plus=replace(v, plate_travel=3.55),
    )
    # 切離後も同じ形状・支持条件で全軟部の立体化を検査する。
    for name in RELEASE_CONTROLS:
        for suffix, layers in (("two", 2), ("four", 4), ("eight", 8)):
            cases[f"{name}_{suffix}"] = replace(cases[name], solid_layers=layers)
    # 厚さだけを変える対照では、停止縁に同じ骨断面の近似と同じ余裕を使う。
    for profile in ("fitted", "qian"):
        for name in ("dorsal", "dorsal_15", "central_free_15"):
            base = replace(cases[name], extensor_profile=profile)
            key = f"{name}_{profile}"
            cases[key] = base
            cases[key + "_two"] = replace(base, solid_layers=2)
            if name == "dorsal":
                cases[key + "_four"] = replace(base, solid_layers=4)
                cases[key + "_eight"] = replace(base, solid_layers=8)
                cases[key + "_medium"] = replace(base, level=1)
                cases[key + "_fine"] = replace(base, level=2)
    # 標本平均の厚さで停止解除後も検査する。15° では両形式で、荷重を
    # 立ち上げる間の刻みも半減した対照を作る。90° はシェルと 4 層を用いる。
    cases["central_free_qian"] = replace(cases["central_free"], extensor_profile="qian")
    cases["central_free_qian_four"] = replace(cases["central_free_qian"], solid_layers=4)
    for name in ("dorsal", "central_free"):
        for suffix in ("_qian", "_15_qian", "_15_qian_two"):
            key = name + suffix
            cases[key + "_one_degree"] = replace(cases[key], increment=1)
    return cases


def manifest(suite):
    return {"format": 1, "suite": suite, "cases": {k: c.key for k, c in plan(suite).items()}}


def prepare(directory: Path, suite: str):
    jobs.prepare(directory, list(plan(suite).values()))
    jobs.save(directory / "pip-input.json", manifest(suite))


def _write(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary(name, obs):
    c, r = obs.case, obs.row
    m = r.get("metrics", {})
    continuous = r.get("normal_gap", {})
    worst = continuous.get("worst", {})
    last = r.get("last_geometry", {})
    first = last.get("first_excess", {})
    pair = min(first, key=lambda k: first[k]["step"], default=None)
    event = first.get(pair, {})
    work = m.get("work_variation_N_mm")
    return dict(
        name=name,
        id=c.key,
        variant=c.variant,
        extensor_profile=c.extensor_profile if not c.volar else None,
        target_angle_deg=c.angle,
        status=r["status"],
        reason=r.get("reason") or "|".join(r.get("violations", [])),
        status_before_normal_bound=continuous.get("prior_status"),
        normal_exceeded=continuous.get("exceeded"),
        normal_unresolved=continuous.get("unresolved"),
        normal_worst_pair=worst.get("contact"),
        normal_worst_tissue=worst.get("tissue"),
        normal_worst_phase=worst.get("phase"),
        normal_worst_deg=worst.get("angle_deg"),
        normal_lower_mm=worst.get("lower_mm"),
        normal_upper_mm=worst.get("upper_mm"),
        normal_limit_mm=worst.get("limit_mm"),
        normal_max_fraction_upper=continuous.get("max_fraction_upper"),
        last_phase=r.get("last_phase"),
        last_angle_deg=last.get("angle_deg", r.get("last_angle_deg")),
        last_pair=last.get("pair"),
        last_overlap_mm=last.get("overlap_mm"),
        last_limit_mm=last.get("limit_mm"),
        last_minimum_volume_ratio=last.get("minimum_volume_ratio"),
        last_minimum_tissue=last.get("tissue"),
        last_minimum_layer_row_column=last.get("layer_row_column"),
        first_excess_pair=pair,
        first_excess_phase=event.get("phase"),
        first_excess_previous_deg=event.get("previous_angle_deg"),
        first_excess_angle_deg=event.get("angle_deg"),
        first_excess_mm=event.get("mm"),
        first_excess_limit_mm=event.get("limit_mm"),
        nodes=r.get("nodes"),
        elements=r.get("elements"),
        peak_equations=r.get("peak_equations"),
        threads=r.get("threads"),
        solve_s=r.get("solve_s"),
        linear_s=r.get("linear_s"),
        io_s=r.get("io_s"),
        process_s=r.get("process_s"),
        worker_s=r.get("worker_s"),
        physical_s=r.get("physical_s"),
        process_rtf=r.get("process_rtf"),
        peak_rss_bytes=r.get("peak_rss_bytes"),
        raw_bytes=r.get("raw_bytes"),
        steps=r.get("steps", last.get("converged_steps")),
        extra_steps=r.get("extra_steps"),
        retries=r.get("retries"),
        iterations=r.get("iterations"),
        reformations=r.get("reformations"),
        peak_equilibrium_norm_N=r.get("peak_equilibrium_norm_N"),
        load_N=c.load,
        fds_load_per_slip_N=c.fds_load if c.volar else None,
        traction=c.traction if c.volar else None,
        signed_projection=c.slip_x,
        central_grid=c.central_grid if not c.volar else None,
        central_shell=c.central_shell if not c.volar and not c.layers else None,
        peripheral_shell=c.peripheral_shell if not c.volar and not c.layers else None,
        central_mount=c.central_mount if not c.volar and c.variant != "central-release" else None,
        contact_points=None if c.section_order else c.contact_points,
        section_order=c.section_order,
        support_layers=c.support_layers or None,
        **({"support_resolution": c.support_resolution} if c.support_layers else {}),
        **({"support_profile": c.support_profile, "support_grade": c.support_grade} if c.support_layers else {}),
        **({"support_recess": c.support_recess} if c.support_layers else {}),
        **({"support_compression": c.support_compression} if c.support_compression else {}),
        **({"support_distortion": c.support_distortion} if c.support_distortion else {}),
        support_modulus_MPa=c.support_modulus or None,
        tensor_penalty=c.tensor_penalty,
        nominal_penalty=c.nominal_penalty,
        paired_contact=c.paired_contact,
        **({"contact_tangent": c.contact_tangent} if c.paired_contact else {}),
        **({"position_correction": True} if c.position_correction else {}),
        fdp_width_factor=c.fdp_width_factor if c.volar else None,
        **({"fdp_length_factor": c.fdp_length_factor} if c.fdp_length_factor != 1 else {}),
        a3_refinement=c.a3_refinement if c.volar else None,
        fdp_section=c.fdp_section if c.volar else None,
        fds_edges=c.fds_edges if c.volar else None,
        **({"fds_edge_factor": c.fds_edge_factor} if c.fds_edge_factor != 1 else {}),
        volar_grid=c.volar_grid if c.volar else None,
        layer_spacing=c.layer_spacing if c.layers else None,
        **({"mount_substeps": c.mount_substeps} if c.mount_substeps != 1 else {}),
        sheath_scale=c.sheath_scale if c.volar else None,
        increment_deg=c.increment,
        solid_layers=c.layers,
        level=c.level,
        bone_level=c.bone_level,
        mu=c.mu,
        dynamic=c.dynamic,
        penalty=c.penalty,
        reverse=c.reverse,
        shift_mm=c.shift,
        extension_mm=c.extension,
        plate_travel_mm=c.plate_travel,
        work_error_fraction=m["max_work_error_N_mm"] / work if work else None,
        **{
            k: m.get(k)
            for k in (
                "minimum_volume_ratio",
                "max_overlap_fraction",
                "force_residual_N",
                "moment_residual_N_mm",
                "peak_abs_holding_N_mm",
                "peak_double_contact_nodes",
                "double_contact_cycle_states",
                "fds_radial_fdp_flexion_slip_mm",
                "fds_radial_fdp_extension_slip_mm",
                "fds_radial_fdp_cycle_slip_mm",
                "fds_ulnar_fdp_flexion_slip_mm",
                "fds_ulnar_fdp_extension_slip_mm",
                "fds_ulnar_fdp_cycle_slip_mm",
                "fdp_a3_cycle_slip_mm",
                "fds_radial_fdp_slip_x_flexion_mm",
                "fds_radial_fdp_slip_x_extension_mm",
                "fds_ulnar_fdp_slip_x_flexion_mm",
                "fds_ulnar_fdp_slip_x_extension_mm",
                "fdp_a3_slip_x_flexion_mm",
                "fdp_a3_slip_x_extension_mm",
                "fdp_a3_peak_load_N",
                "friction_N_mm",
                "a3_extension_mm_peak",
                "a3_extension_mm_peak_phase",
                "a3_extension_mm_peak_angle_deg",
                "a3_strain_peak",
                "a3_centerline_extension_mm_peak",
                "a3_index_mean_extension_mm_peak",
            )
        },
        input_sha256=r.get("input_sha256"),
        registration_sha256=r.get("registration_sha256"),
        xplt_sha256=r.get("xplt_sha256"),
        binary_sha256=r.get("binary_sha256"),
        contact_patch_sha256=r.get("contact_patch_sha256"),
        **{
            k: r[k]
            for k in ("visibility_patch_sha256", "visibility_header_sha256", "contact16_patch_sha256")
            if r.get(k)
        },
        quadrature_patch_sha256=r.get("quadrature_patch_sha256"),
        lattice_patch_sha256=r.get("lattice_patch_sha256"),
        section_patch_sha256=r.get("section_patch_sha256"),
        paired_patch_sha256=r.get("paired_patch_sha256"),
        **({"precision_patch_sha256": r.get("precision_patch_sha256")} if c.position_correction else {}),
        **(
            {"compression_patch_sha256": r.get("compression_patch_sha256")}
            if c.support_compression or c.support_distortion
            else {}
        ),
        **({"distortion_patch_sha256": r.get("distortion_patch_sha256")} if c.support_distortion else {}),
        **(
            {k: r.get(k) for k in ("variation_patch_sha256", "variation_header_sha256")}
            if c.contact_tangent != "standard"
            else {}
        ),
        section_header_sha256=r.get("section_header_sha256"),
    )


def stops(name, obs, *, all_angles=False):
    if not obs.series:
        return
    fields = (
        "holding_N_mm",
        "central_tension_N",
        "interface_motion_mm",
        "interface_minimum_volume_ratio",
        "interface_energy_N_mm",
        "band_radial_tension_N",
        "band_ulnar_tension_N",
        "band_radial_fiber_strain",
        "band_ulnar_fiber_strain",
        "band_radial_section_y_mm",
        "band_radial_section_z_mm",
        "band_ulnar_section_y_mm",
        "band_ulnar_section_z_mm",
        "p1_dorsal_resultant_N",
        "p2_dorsal_resultant_N",
        "p1_dorsal_area_mm2",
        "p2_dorsal_area_mm2",
        "fdp_tension_N",
        "fds_radial_tension_N",
        "fds_ulnar_tension_N",
        "fdp_excursion_mm",
        "fds_radial_excursion_mm",
        "fds_ulnar_excursion_mm",
        *(f"{t}_travel_p{p}_mm" for p in STATIONS for t in ("fdp", "fds_radial", "fds_ulnar")),
        *(f"fdp_minus_fds_p{p}_mm" for p in STATIONS),
        "fdp_marker_offset_mm",
        "fds_radial_marker_offset_mm",
        "fds_ulnar_marker_offset_mm",
        "fds_radial_fdp_slip_mm",
        "fds_ulnar_fdp_slip_mm",
        "fdp_a3_slip_mm",
        "fds_radial_fdp_slip_x_mm",
        "fds_ulnar_fdp_slip_x_mm",
        "fdp_a3_slip_x_mm",
        "fdp_a3_normal_N",
        "fdp_double_contact_nodes",
        "fdp_a3_area_mm2",
        "fds_radial_fdp_normal_N",
        "fds_ulnar_fdp_normal_N",
        "a3_extension_mm",
        "a3_strain",
        "a3_centerline_extension_mm",
        "a3_proximal_edge_extension_mm",
        "a3_distal_edge_extension_mm",
        "external_work_N_mm",
        "kinetic_N_mm",
        "elastic_energy_N_mm",
        "fds_radial_fdp_friction_N_mm",
        "fds_ulnar_fdp_friction_N_mm",
        "fdp_a3_friction_N_mm",
        "friction_loss_N_mm",
        "energy_residual_N_mm",
        "inertial_work_defect_N_mm",
    )
    for (branch, angle), i in obs.samples.items():
        if all_angles or angle in STOPS:
            yield dict(
                name=name,
                status=obs.row["status"],
                phase="extension" if branch else "flexion",
                angle_deg=angle,
                **{k: obs.series[k][i] for k in fields if k in obs.series},
            )


def layer_rows(name, obs, layers):
    if not layers:
        return
    for (branch, angle), i in obs.samples.items():
        for j, fraction in enumerate(layers["volume_fraction"]):
            yield dict(
                name=name,
                phase="extension" if branch else "flexion",
                angle_deg=angle,
                solid_layers=obs.case.layers,
                layer_from_outside=j + 1 if obs.case.layers else None,
                reference_volume_fraction=fraction,
                circumferential_stress_MPa=layers["stress_MPa"][j][i],
                circumferential_strain=layers["strain"][j][i],
            )


def contact_rows(trial):
    if trial.fields is None:
        return
    metrics = trial.row["metrics"]
    for contact in trial.deck.contacts:
        check = trial.checks[contact + "_contact"]
        start = check["onset_deg"]
        yield dict(
            status=trial.row["status"],
            contact=contact,
            contact_ok=check["ok"],
            flexion_from_deg=(start["flexion"] or [None, None])[0],
            flexion_to_deg=(start["flexion"] or [None, None])[1],
            extension_from_deg=(start["extension"] or [None, None])[0],
            extension_to_deg=(start["extension"] or [None, None])[1],
            peak_normal_N=metrics[contact + "_peak_load_N"],
            peak_area_mm2=metrics[contact + "_peak_area_mm2"],
            peak_integration_pressure_MPa=metrics[contact + "_peak_pressure_MPa"],
            peak_overlap_mm=check["peak_overlap_mm"],
            residual_N=check["residual_N"],
        )


def response_rows(records):
    """単独検査を通過し、計算設定の等しい掌側の対照だけを同じ角度・枝で比較。"""
    axes = {"load", "fds_load", "mu", "sheath_scale", "plate_travel", "shift", "traction", "dynamic"}
    valid = [(n, o) for n, o in records.items() if o.case.volar and o.row["status"] == "completed"]
    for (first, a), (second, b) in combinations(valid, 2):
        x, y = asdict(a.case), asdict(b.case)
        factors = [k for k in x if x[k] != y[k]]
        if len(factors) != 1 or factors[0] not in axes:
            continue
        axis = factors[0]
        if x[axis] > y[axis]:
            first, second, a, b, x, y = second, first, b, a, y, x
        if not np.array_equal(a.angles, b.angles):
            raise ValueError("対照の保存角度が異なります")
        tip = int(a.angles.argmax())
        left, right = a.series["a3_extension_mm"], b.series["a3_extension_mm"]
        delta = right - left
        peak = int(np.argmax(abs(delta)))
        yield dict(
            first=first,
            second=second,
            axis=axis,
            first_value=x[axis],
            second_value=y[axis],
            first_a3_peak_mm=left.max(),
            second_a3_peak_mm=right.max(),
            delta_a3_peak_mm=right.max() - left.max(),
            delta_a3_start_mm=delta[0],
            delta_a3_turn_mm=delta[tip],
            delta_a3_end_mm=delta[-1],
            largest_a3_delta_mm=delta[peak],
            angle_deg=a.angles[peak],
            phase="extension" if peak > tip else "flexion",
            **{
                "delta_" + pair + "_cycle_slip_mm": b.series[pair + "_slip_mm"][-1] - a.series[pair + "_slip_mm"][-1]
                for pair in ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3")
            },
        )


def compare_rows(data, names):
    for p in data["pairs"]:
        base = dict(
            first=names[p["first"]],
            second=names[p["second"]],
            axis=p["axis"],
            inputs_accepted=p["inputs_accepted"],
            diagnostic_only=p["diagnostic_only"],
            pair_pass=p["ok"],
        )
        if "curves" not in p:
            yield dict(**base, reason=p["reason"])
        for k, q in p.get("curves", {}).items():
            yield dict(
                **base,
                quantity=k,
                **{
                    field: q.get(field)
                    for field in (
                        "group",
                        "ok",
                        "defined",
                        "max_abs",
                        "reference_peak",
                        "relative",
                        "limit",
                        "angle_deg",
                        "branch",
                        "unmatched",
                        "first_value",
                        "second_value",
                        "first_normal_N",
                        "second_normal_N",
                        "first_area_mm2",
                        "second_area_mm2",
                    )
                },
                first_onset=q.get("first"),
                second_onset=q.get("second"),
                unmatched_angles=q.get("angles_deg"),
                reversal_samples=q.get("reversals"),
            )


def collect(directory: Path, out: Path, *, fields=False):
    """改変済みの CSV は読み込まず、毎回 XPLT とログを再検査して集計する。"""
    spec = json.loads((directory / "pip-input.json").read_text("utf8"))
    suite = spec["suite"]
    entries = list(jobs.batches(directory))
    if spec != manifest(suite) or [c.key for _, c, _ in entries] != list(manifest(suite)["cases"].values()):
        raise ValueError("PIP の実験計画とバッチが一致しません")
    out.mkdir(parents=True, exist_ok=False)
    selected = mesh_selection(suite)
    results = {}
    for name, (folder, c, meta) in zip(plan(suite), entries, strict=True):
        result = inspect_source(folder, c, meta, fields=fields, mesh=name in selected, suite=suite)
        results[c.key] = result
        print(name, result.obs.row["status"], flush=True)
    return report(suite, results, out)


def mesh_selection(suite):
    """数値は全試行で調べる。形状を埋め込む条件は読み込む前に固定する。"""
    selected = (
        set(plan("cycle"))
        | set(plan("slip"))
        | set(plan("small"))
        | {f"{name}_{suffix}" for name in RELEASE_CONTROLS for suffix in ("two", "four", "eight")}
        | {name for name, c in plan(suite).items() if c.extensor_profile != "surface" and not c.level}
        | {
            "central_free",
            "central_free_15",
            "central_free_15_medium",
            "dorsal_15_medium",
            "triangle_free",
            "transverse_free",
            "volar_mid_load",
            "volar_stiff_low",
            "volar_stiff_low_shell",
            "volar_stiff_four",
            "volar_stiff_eight",
            "volar_low_four",
            "volar_low_eight",
            "volar_shell",
            "volar_plate_minus",
            "volar_plate_plus",
            "volar_proximal",
            "volar_distal",
            "dorsal_proximal",
            "dorsal_distal",
            "dorsal_four",
            "dorsal_eight",
            "volar_eight",
            "volar_no_friction",
            "volar_compliant_a3",
            "volar_stiff_a3",
            "volar_compliant_a3_penalty2",
            "volar_stiff_a3_penalty2",
            "volar_low_fds",
            "volar_low_both",
            "volar_static_two",
        }
    )
    refine = suite in REFINEMENT_SUITES
    if refine:
        # 帰属と形状を確認できる代表例。大きな条件も数値と曲線は間引かない。
        selected = {
            name
            for name, c in plan(suite).items()
            if c.level == 0
            and (
                suite in ("thickness", "grading", "fitting", "enthesis", "recess", "compression", "distortion")
                or suite == "footprint_layers"
                or (suite == "section_components" and c.fdp_width_factor in (4, 16))
                or (suite == "sections" and c.section_order == 4 and c.layers == 4)
                or (
                    suite in ("precision_controls", "paired_layers", "paired_margin", "paired_steps")
                    and c.paired_contact
                )
                or (
                    not c.volar
                    and (
                        suite == "support" or not c.layers or c.layers == 8 or (c.section_order == 4 and c.layers == 2)
                    )
                )
                or (
                    c.volar
                    and c.contact_points in (4, 89, 625)
                    and c.fdp_width_factor == 1
                    and c.fdp_section == "mesh"
                    and c.layers in (2, 8)
                )
            )
        }
    return selected if suite == "full" or refine else set(plan(suite))


@dataclass
class Inspection:
    """一次出力を検証した際にだけ作る。同じ試行を含む複数の試験群で共有できる。"""

    obs: Observation
    view: dict
    bounds: list
    laws: list
    slip: list
    contacts: list
    work_rows: list
    faces: dict | None
    geometry: dict | None


def inspect_source(folder, c, meta, *, fields, mesh, suite):
    t = jobs.read_trial(folder, c, meta)
    o = Observation.from_trial(t)
    laws, sliding, work_rows = [], [], []
    faces = geometry = None
    if t.fields is not None:
        jobs.export(folder, t.deck, t.fields, t.series, t.checks, fields)
        laws = list(constitutive.verify(t))
        if suite in REFINEMENT_SUITES:
            work_rows = list(work.components(t))
        if c.slip_x:
            sliding = list(reconstruction(t))
        if (
            c.volar
            and c.layers in (4, 8, 16)
            and (suite in REFINEMENT_SUITES or (suite == "full" and o.row["status"] == "completed"))
        ):
            faces = pressure.samples(t)
        if c in _overlay_cases():
            ix = t.deck.base_indices[c.preload :]
            geometry = {k: x[ix] for k, x in history(t.deck, t.fields).items()}
    contacts = list(contact_rows(t))
    return Inspection(
        o, packet(t, o, include_mesh=mesh), t.normal_bounds or [], laws, sliding, contacts, work_rows, faces, geometry
    )


def _overlay_cases():
    cases = plan("cycle")
    return (cases["volar"], cases["volar_low"], cases["dorsal_one_degree"])


def report(suite, results, out):
    """検査した結果を計画の順に並べ、条件対、傾向、可視化をそろえたうえで書き出す。"""
    selected = mesh_selection(suite)
    records, packets, contacts, geometry, faces = {}, [], [], {}, {}
    sliding, laws, layers, bounds, work_rows = [], [], [], [], []
    for name, c in plan(suite).items():
        result = results[c.key]
        o = records[name] = result.obs
        if o.case != c or o.row["id"] != c.key:
            raise ValueError("検査した結果が試験計画と異なります")
        bounds.extend(dict(name=name, **r) for r in result.bounds)
        laws.extend(dict(name=name, **r) for r in result.laws)
        work_rows.extend(dict(name=name, status=o.row["status"], **r) for r in result.work_rows)
        sliding.extend(dict(name=name, status=o.row["status"], **r) for r in result.slip)
        if result.faces is not None:
            faces[c.key] = result.faces
        if name in ("dorsal_one_degree", "volar", "volar_low") and result.geometry is not None:
            geometry[name] = result.geometry
        contacts.extend(dict(name=name, **r) for r in result.contacts)
        view = result.view
        if name not in selected:
            view = {k: v for k, v in view.items() if k not in ("mesh", "sites", "pressure")}
        packets.append(view)
        layers.extend(layer_rows(name, o, view.get("layers")))
    data = evaluate(list(records.values()))
    names = {o.case.key: name for name, o in records.items()}
    data["names"] = names
    data["suite"] = suite
    data["slip_reconstruction"] = sliding
    overlays = {}
    if "dorsal_one_degree" in geometry:
        for name in ("volar", "volar_low"):
            if name in geometry:
                if not np.array_equal(records[name].angles, records["dorsal_one_degree"].angles):
                    raise ValueError("背側と掌側の角度列が一致しません")
                overlays[name] = overlay_clearance(geometry["dorsal_one_degree"], geometry[name], records[name].angles)
    data["overlay"] = overlays
    data["p01_ok"] = all(o.row["status"] == "completed" for o in records.values()) and all(
        v["ok"] for v in overlays.values()
    )
    if suite == "full":
        clearance = list(bone_clearance())
        _write(out / "bone-clearance.csv", clearance)
        data["bone_clearance"] = dict(
            ok=all(x["separated"] for x in clearance),
            samples=len(clearance),
            minimum=min(clearance, key=lambda x: x["triangle_gap_mm"]),
        )
        data["p01_ok"] &= data["bone_clearance"]["ok"]
    data["m2_ok"] = suite == "full" and data["p01_ok"] and data["full_convergence"]
    if suite == "section_components":
        from .section_components import tables

        for filename, rows in tables(records).items():
            _write(out / filename, rows)
    jobs.save(out / "p02.json", data)
    _write(out / "trials.csv", [summary(n, o) for n, o in records.items()])
    _write(out / "angles.csv", [r for n, o in records.items() for r in stops(n, o)])
    if contacts:
        _write(out / "contacts.csv", contacts)
    if bounds:
        _write(out / "normal-bounds.csv", bounds)
    if work_rows:
        _write(out / "work-components.csv", work_rows)
    if laws:
        _write(out / "constitutive.csv", laws)
    if layers:
        _write(out / "a3-layers.csv", layers)
    if sliding:
        _write(out / "slip-check.csv", sliding)
    responses = list(response_rows(records))
    if responses:
        _write(out / "responses.csv", responses)
    excursions = [dict(name=n, **v) for n, o in records.items() for v in excursion.comparison(o)]
    if excursions:
        _write(out / "excursion.csv", excursions)
    traces = [
        row
        for name in (
            "volar_low",
            "volar_mid_load",
            "volar",
            "dorsal",
            "dorsal_one_degree",
            "volar_q89_tensor_low",
            "volar_q89_tensor_mid_load",
            "volar_q89_tensor",
            "volar_q89_tensor_four",
            "volar_q89_tensor_eight",
            "volar_section4_two",
            "volar_section4_four",
            "volar_section4_eight",
            "volar_section4_low",
            "volar_section4_mid_load",
            *(
                (
                    "dorsal_two",
                    "dorsal_footprint_two",
                    "dorsal_bond_two",
                    "dorsal_bond_two_medium",
                    "dorsal_bond_two_fine",
                )
                if suite == "support"
                else ()
            ),
            *plan("slip"),
        )
        if name in records
        for row in stops(name, records[name], all_angles=True)
    ]
    if traces:
        _write(out / "traces.csv", traces)
    if data["pairs"]:
        _write(out / "differences.csv", list(compare_rows(data, names)))
    local_pressure = list(pressure.trace(data, records, faces))
    if local_pressure:
        _write(out / "p95-faces.csv", local_pressure)
    if any("mesh" in p for p in packets):
        counts = {k: sum(o.row["status"] == k for o in records.values()) for k in ("completed", "failed", "rejected")}
        write_html(
            out / "pip.html",
            list(records.values()),
            packets,
            study=dict(
                total=len(records),
                full=data["full_convergence"],
                pair_ok=data["ok"],
                suite=suite,
                scopes=data["scopes"] + data["candidate_scopes"],
                bone_clearance=data.get("bone_clearance"),
                repeats=len(data["repeats"]),
                reproduced=sum(r["ok"] for r in data["repeats"]),
                **counts,
            ),
        )
    ok = data["m2_ok"] if suite == "full" else data["p01_ok"] and (suite == "small" or data["ok"])
    print(out, "PASS" if ok else "FAIL", "P01", data["p01_ok"], "M2", data["m2_ok"])
    return ok
