"""P01 の参照配置、骨面への登録と把持条件を入力デッキと一緒に記録する。"""

from __future__ import annotations

from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import numpy as np

from . import edge_spacing
from .geometry import bones, footprints
from .model import PipDeck


def registration(d: PipDeck, gaps: dict):
    c = d.case
    sites = footprints(c.shift)
    tissues = {}
    for name, s in d.sheets.items():
        mat = d.mat.find(f"material[@name='{name}']")
        matrix, fiber = mat.findall("solid")
        tissues[name] = dict(
            thickness_mm=s.h,
            fiber_axis="transverse" if s.axis == 1 else "longitudinal",
            grid=list(s.nodes.shape),
            material=dict(
                density_t_mm3=float(mat.findtext("density")),
                matrix=matrix.get("type"),
                E_MPa=float(matrix.findtext("E")),
                nu=float(matrix.findtext("v")),
                fiber=fiber.get("type"),
                fiber_parameters={v.tag: float(v.text) for v in fiber if v.tag != "fiber"},
            ),
        )
        if c.fds_edge_factor > 1 and name.startswith("fds_"):
            tissues[name].update(
                width_coordinates=edge_spacing.knots(
                    6 * 2**c.level, c.fds_edge_factor, edge_spacing.side(name)
                ).tolist(),
                insertion_grid="additional distal columns translated to P2 surface minus 0.065 mm",
                section_rows=edge_spacing.sample_rows(c, name).tolist(),
            )
        if c.layer_spacing == "graded":
            tissues[name]["thickness_coordinates"] = c.thickness_coordinates.tolist()
        if c.volar_grid != "native":
            tissues[name]["initial_grid"] = (
                "sample L2 nodes" if c.volar_grid == "fine" else "subdivide L0 bilinear faces"
            )
            if c.volar_grid == "coarse" and name.startswith("fds_"):
                tissues[name]["insertion_grid"] = "additional distal columns translated to P2 surface minus 0.065 mm"
        if name in sites:
            site = sites[name]
            tissues[name]["footprint"] = dict(
                **asdict(site),
                dimensions_source="assumption" if site.dorsal else "PMC6535955, index finger, tables 2-3",
                location="estimated on P2",
                proximal_edge_on_bone_mm=site.grid()[:, 0].tolist(),
                attached=not (name == "central" and c.variant == "central-release"),
            )
        if c.extensor_profile != "surface" and name == "central":
            p = s.reference[-1, :, -1]
            z = bones()[1].surface(p[:, 0], p[:, 1], dorsal=True)
            tissues[name]["footprint"].update(
                profile=c.extensor_profile,
                contour="quadratic fit of 193 transverse samples of P2",
                nominal_dorsal_clearance_mm=0.12,
                max_contour_fit_error_mm=float(np.max(abs(p[:, 2] - s.h - 0.12 - z))),
            )
        if name == "central" and c.central_mount != "clamp":
            tissues[name]["footprint"].update(
                mount=c.central_mount,
                distal_cells=c.footprint_cells,
                surface_only=c.central_mount in ("edge", "footprint"),
            )
        if c.extensor_profile == "qian" and (name == "central" or name.startswith("band_")):
            tissues[name]["thickness_source"] = "PMC5034858 table 1, D and G, pooled index and middle fingers"

    if d.attachment is not None:
        b = d.attachment
        depth = (b.reference[-1] - b.reference[0])[..., 2]
        tissues["interface"] = dict(
            note="numerical sensitivity only, full bond to central, CT envelope support",
            law="neo-Hookean",
            E_MPa=c.support_modulus,
            poisson_ratio=0.3,
            layers=c.support_layers,
            **({"fit_subdivisions": c.support_resolution} if c.support_resolution != 8 else {}),
            min_depth_mm=float(depth.min()),
            max_depth_mm=float(depth.max()),
            node_id=b.nodes.tolist(),
            reference_mm=b.reference.tolist(),
        )
        if c.support_compression:
            tissues["interface"].update(
                law="neo-Hookean with modified compression below J=1",
                compression_exponent=c.support_compression,
                volume_term="lambda*(expm1(-a*ln(J))+a*ln(J))/a^2 if J<1 else lambda*ln(J)^2/2",
            )
        if c.support_distortion:
            tissues["interface"].update(
                law=tissues["interface"]["law"] + " and quadratic isochoric term",
                distortion_coefficient=c.support_distortion,
                additional_energy="mu*b*(I1*J^(-2/3)-3)^2/4",
            )
        if c.support_recess:
            tissues["interface"].update(
                proximal_wall_recess=c.support_recess,
                recess_definition="XY shift along first edge, 4t(1-t) times local initial depth times ratio",
                max_recess_mm=float(np.linalg.norm(b.reference[:, :, 0, :2] - b.reference[0, :, 0, :2], axis=-1).max()),
            )
        if c.support_profile != "uniform" or c.support_grade != "constant":
            from .constitutive import domain_material

            E = domain_material(d, "interface")[2][0]
            tissues["interface"].update(
                E_definition="reference volume mean, FEHex8G8 material point order",
                E_profile=c.support_profile,
                E_grade=c.support_grade,
                E_min_MPa=float(E.min()),
                E_max_MPa=float(E.max()),
                E_points=E.size,
            )
        tissues["central"]["footprint"]["support_through"] = "interface"
    mounts = []
    for ids, bottom, xyz, fraction, _ in d.supports:
        name = d.anchor_name(ids)
        target = "volar_plate" if fraction == 0.5 else "P2" if name in sites or name == "interface" else "distal_grip"
        mounts.append(
            dict(
                tissue=name,
                target=target,
                **({"mount_substeps": c.mount_substeps} if c.mount_substeps != 1 and fraction else {}),
                fraction=fraction,
                shell_bottom=bottom,
                node_id=ids.tolist(),
                reference_mm=xyz.tolist(),
            )
        )
    seams = []
    for a, b in combinations(d.deformable.values(), 2):
        ids = np.intersect1d(a.nodes, b.nodes)
        if len(ids):
            seams.append(dict(parts=[a.name, b.name], shared_ids=ids.tolist()))
    with np.load(Path(__file__).with_name("data") / "index.npz") as archive:
        origin = archive["origin"].tolist()
    return dict(
        format=1,
        case_id=c.key,
        axes=["distal", "radial", "dorsal"],
        bones={
            "source": "OpenHands 2024-07 mean_Index.stl (CC BY-SA 4.0)",
            "revision": "576d5908a453a51f26999f6ec6ecbfb3fba97ee6",
            "transform": "local xyz = STL zxy - origin_mm",
            "origin_mm": origin,
            "reference_triangles": {b.name: len(b.faces) for b in bones()},
            "loaded_in_solver": list(d.bone_ids),
        },
        tissues=tissues,
        mounts=mounts,
        seams=seams,
        proximal_distribution=c.traction if c.volar else "rigid carriage",
        plate_travel_mm=c.plate_travel,
        initial_load_N=0.0,
        final_proximal_load_N={"fdp": c.load, "fds_radial": c.fds_load, "fds_ulnar": c.fds_load}
        if c.volar
        else {"common_carriage": c.load},
        contacts=[
            dict(
                name=p.get("name"),
                primary="bottom" if p.findtext("shell_bottom_primary") == "1" else "front/solid",
                secondary="bottom" if p.findtext("shell_bottom_secondary") == "1" else "front/solid",
                pressure_scale=float(p.findtext("penalty")),
                **({"closed_bone": True} if p.findtext("fs_closed_bone") == "1" else {}),
                auto_penalty=bool(int(p.findtext("auto_penalty"))),
                **({"integration_weights": [0.5, 0.5]} if p.findtext("two_pass") == "1" else {}),
                friction=float(p.findtext("fric_coeff")),
            )
            for p in d.contact
        ],
        initial_min_distances_mm=gaps,
    )
