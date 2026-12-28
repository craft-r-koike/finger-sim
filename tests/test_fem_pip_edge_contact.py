"""投影先の骨の辺、位置と節点荷重の独立検査。"""

from __future__ import annotations

import numpy as np
import pytest

from fingersim.fem.pip.edge_contact import Contact, Ridges, boundary


def tetrahedron():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    ids = np.array([[0, 2, 1], [3, 1, 2], [0, 1, 3], [0, 3, 2]])
    return x, ids


def test_edge_identity_signed_turn_and_consistent_orientation():
    x, tri = tetrahedron()
    r = Ridges.from_mesh(x, tri)
    assert len(r.edges) == 6
    np.testing.assert_allclose(r.angles[r.ids[0]], [90, np.rad2deg(np.arccos(-1 / np.sqrt(3))), 90])
    assert np.all(r.angles > 0)
    assert r.ids[0, 0] == r.ids[3, 2]
    flipped = Ridges.from_mesh(x, tri[:, ::-1])
    np.testing.assert_allclose(r.angles, -flipped.angles)
    with pytest.raises(ValueError, match="閉じた"):
        Ridges.from_mesh(x, tri[1:])
    tri[0] = tri[0, ::-1]
    with pytest.raises(ValueError, match="向き"):
        Ridges.from_mesh(x, tri)


def test_boundary_distance_uses_segments_in_three_dimensions():
    q, face = tetrahedron()
    x = np.array([[0.2, 0.1, 0], [0.1, -0.2, -0.3]])
    edges, _, vertices = boundary(q[face[[0, 3]]], x)
    np.testing.assert_allclose(edges, [0.1, np.sqrt(0.14)])
    np.testing.assert_allclose(vertices, [np.sqrt(0.05), np.sqrt(0.14)])


def test_recover_paired_positions_and_force_centroid_on_closed_target():
    x, tri = tetrahedron()
    faces = np.array([[4, 5, 6, 7]])
    x = np.vstack((x, [[0, 0, 0.01], [1, 0, 0.01], [1, 1, 0.01], [0, 1, 0.01]]))
    pts = np.array([[0.2, 0.1, 0.03, 0.01, 0, 0, 0.1, 0.2], [0.12, 0.5, 0.01, 0.01, 0, 0, 0.5, 0.12]])
    ridges = Ridges.from_mesh(x, tri)
    k = np.array([50.0])
    state = Contact.project(x, faces, tri, ridges, k, pts)
    np.testing.assert_allclose(state.force.sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(np.cross(x, state.force).sum(0), 0, atol=1e-14)
    np.testing.assert_allclose(state.force[:4].sum(0), [0, 0, 0.02])
    row = state.summary(ridges)
    assert row["effective_area_mm2"] == pytest.approx(0.04)
    assert row["bone_edge_mm"] == pytest.approx(0.105)
    assert row["center_x_mm"] == pytest.approx(0.18)
    assert row["center_y_mm"] == pytest.approx(0.2)
    assert row["center_z_mm"] == 0
    assert row["convex_share"] == pytest.approx(1)
    assert row["turn_deg"] == pytest.approx(90)
    detail = list(state.edges(ridges))
    assert len(detail) == 2
    assert sum(r["load_N"] * r["bone_edge_mm"] for r in detail) == pytest.approx(0.02 * 0.105)
    pts[0, 6] += 0.1
    with pytest.raises(ValueError, match="位置"):
        Contact.project(x, faces, tri, ridges, k, pts)
    pts[0, 6] = 1.1
    with pytest.raises(ValueError, match="重み"):
        Contact.project(x, faces, tri, ridges, k, pts)


@pytest.mark.parametrize("bottom", [True, False])
@pytest.mark.parametrize("lengthwise", [True, False])
def test_material_margin_uses_the_right_pair_of_free_edges(bottom, lengthwise):
    from fingersim.fem.pip.edge_contact import material_margins

    x, y = np.meshgrid([0.0, 1, 3], [-1.0, 2, 4])
    grid = np.stack([x, y, np.ones_like(x)], -1)
    loc, margins = material_margins(
        grid, bottom, lengthwise, np.array([0, 3]), np.array([0.7, 0.4]), np.array([0.25, 0.8])
    )
    expected_y = np.array([1.25, 2.4]) if bottom else np.array([-0.25, 3.6])
    np.testing.assert_allclose(loc[:, 1], expected_y)
    np.testing.assert_allclose(loc[:, 0], [0.7, 1.8])
    if lengthwise:
        np.testing.assert_allclose(margins[:, 0], expected_y + 1)
        np.testing.assert_allclose(margins[:, 1], 4 - expected_y)
    else:
        np.testing.assert_allclose(margins[:, 0], loc[:, 0])
        np.testing.assert_allclose(margins[:, 1], 3 - loc[:, 0])


def test_fds_width_and_contact_multiplier_are_independent():
    from dataclasses import replace

    from fingersim.fem.pip.comparison import numerical_axis
    from fingersim.fem.pip.study import plan

    edges = plan("edges")
    lookup = {(c.fds_edges, c.penalty): c for c in edges.values()}
    assert len(lookup) == len(edges) == 9
    for edge in ("base", "refined", "rounded"):
        a, b, c = [lookup[edge, k] for k in (0.5, 1.0, 2.0)]
        assert numerical_axis(a, b) == numerical_axis(b, c) == "penalty"
        assert replace(lookup["base", 1], fds_edges=edge) == b
    for name, c in edges.items():
        if c.penalty == 1 or c.fds_edges == "base":
            assert plan("sections")[name] == c


def test_bone_site_projection_accumulates_true_areas_and_forces_at_all_views():
    import base64
    import runpy
    from pathlib import Path

    module = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "render-pip-sites.py"))
    diagram = module["diagram"]
    positions = module["CENTER"] + np.array([[0, 0, 0], [0, 0, 0], [0.15, 0.4, 0.6]])
    area = np.array([0.071, 0.024, 0.00041])
    force = np.array([0.03, 0.02, 0.001])
    for angle in module["ANGLES"]:
        raw = base64.b64decode(diagram(positions, area, force, angle))
        cells = np.frombuffer(raw, dtype="<f4").reshape(-1, 3)
        assert len(cells) == 2
        np.testing.assert_allclose(cells[:, 1:].sum(0, dtype=float), [force.sum(), area.sum()])
        assert cells[-1, 1] / cells[-1, 2] == pytest.approx(force[:2].sum() / area[:2].sum())
    for offset, weights, loads in (
        (0, area, force[:-1]),
        (0, area, -force),
        (np.nan, area, force),
        (0, np.zeros_like(area), force),
        (0, area, np.array([np.inf, 1, 1])),
        (50, area, force),
    ):
        with pytest.raises(ValueError, match="投影"):
            diagram(positions + offset, weights, loads, 0)


def test_check_fixed_flexor_face_separately_from_recomputed_rank():
    from fingersim.fem.pip.edge_records import ZONES, check_frame, edge_series, record

    r = dict(
        area_mm2="1",
        load_N="2",
        p95_MPa="3",
        face="15",
        samples="40",
        solver_area_mm2="1",
        solver_load_N="2",
        solver_p95_MPa="3.00001",
        solver_face="16",
    )
    for zone in ZONES:
        for name, tissue in (("primary", "a3"), ("other", "fdp")):
            prefix = f"{zone}_{name}_"
            r.update(
                {
                    prefix + "tissue": tissue,
                    prefix + "boundary_mm": "0.04" if zone == "fixed" else "0.3",
                    prefix + "cell_edge_mm": "0.01",
                    **{
                        prefix + f"within_{width}_um": str(ratio)
                        for width, ratio in [(25, 0.1), (50, 0.3), (100, 0.4), (200, 0.8)]
                    },
                }
            )
    values = record({4: r, 8: r}, "a3")
    assert values["rank"] == 16 and values["re"][8]["rank"] == 15
    assert values["re"][8]["fixed"][0][0] == 0.04
    assert values["re"][8]["p95"][0][0] == 0.3
    check_frame(dict(rank=16, p=3.00001, a=1, force=2), values)
    with pytest.raises(ValueError, match="面番号"):
        check_frame(dict(rank=15, p=3, a=1, force=2), values)
    r["face"] = "16"
    with pytest.raises(ValueError, match="同じ順位面"):
        record({4: r, 8: r}, "a3")
    r["fixed_other_within_25_um"] = "0.9"
    with pytest.raises(ValueError, match="荷重比"):
        record({4: r, 8: r}, "a3")
    r.update(id="trial", order="4", step="f84", contact="fdp_a3", angle_deg="84", xplt_sha256="original")
    with pytest.raises(ValueError, match="出典"):
        edge_series([r], {"trial": ("completed", "different")}, {})
    with pytest.raises(ValueError, match="重複"):
        edge_series([r, r], {"trial": ("completed", "original")}, {})
