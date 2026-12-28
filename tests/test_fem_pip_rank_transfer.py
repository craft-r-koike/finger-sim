"""主面の高圧側に残る面積と、端面を入れ替えた独立再平衡の対照。"""

from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("scipy")
transfer = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rank-transfer.py"))


def test_five_percent_switch_does_not_need_new_pressure_or_new_contact():
    profile = transfer["profile"]

    def area(x):
        return np.array([[0.0, 0.0], [95.0, 95.0], [x, 2 * x]])

    a, b = (profile(area(n), 1.5) for n in (5.001, 4.999))
    assert a["high_faces"] == b["high_faces"] == "3"
    assert (a["face_id"], b["face_id"]) == (3, 2)
    assert a["margin_mm2"] > 0 > b["margin_mm2"]
    assert profile(area(5.0), 1.5)["margin_mm2"] == 0.0
    assert profile(area(5.001), 2.2)["p95_MPa"] == a["p95_MPa"]
    for values, k in [(np.zeros((2, 2)), 0.5), (area(4), np.nan), (area(-1), 0.5)]:
        with pytest.raises(ValueError):
            profile(values, k)


def test_local_to_global_face_and_motion_coordinates():
    u = np.array([0.0, 0.5, 1.0])
    fine = np.array([0.0, 0.2, 0.5, 0.8, 1.0])

    def model(t, f):
        g = np.zeros((len(t), 3, 7, 3))
        return SimpleNamespace(
            displacement=g[None] + f * t[None, :, None, None, None],
            grid=g,
            case=SimpleNamespace(thickness_coordinates=t),
            load=np.zeros((1, 2, 6)),
        )

    a, b = model(u, 5), model(fine, 2)
    y = transfer["seed"](b, a, 0, 1, 5)
    assert y.shape == (5, 3, 5, 3)
    for col in [0, 1, 4]:
        assert np.allclose(y[:, :, col], (5 if col in [0, 4] else 2) * fine[:, None, None])
    p = np.zeros((8, 5))
    p[[5, 7], :2] = [[1, 2], [1, 3]]
    x = transfer["pad"](a, 1, 5, p)
    assert np.array_equal(np.flatnonzero(x[:, 0]), [8, 10])
    assert transfer["profile"](x, 2.5)["face_id"] == 11


def test_closed_factorial_and_separate_discrepancy():
    def r(v):
        return dict.fromkeys(transfer["FIELDS"], v)

    rows = [dict(mask=m, **r((m & 1) + 2 * (m >> 1 & 1) + 4 * (m >> 2) + 6 * ((m & 3) == 3))) for m in range(8)]
    parents = [r(0.1), r(13.3)]
    effects = list(transfer["effects"](rows, parents))
    assert len(effects) == 5
    for x in effects:
        assert [x[k] for k in ("ends", "mesh", "stiffness", "discrepancy")] == pytest.approx([4, 5, 4, 0.2])
        assert x["ends_min"] == 1 and x["ends_max"] == 7
    for bad in [rows[:-1], rows[::-1], [*rows[:-1], rows[0]]]:
        with pytest.raises(ValueError):
            list(transfer["effects"](bad, parents))
    rows[5]["area_mm2"] = np.nan
    with pytest.raises(ValueError):
        list(transfer["effects"](rows, parents))


fibers = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rank-fibers.py"))


def test_reference_tangent_at_cell_middle_and_exact_material_points():
    from fingersim.fem.pip.constitutive import CORNERS

    x, y, z = ((1 + CORNERS) / 2).T
    # X=(u,v+u*z/4,z-u*v/8) gives an analytic longitudinal derivative.
    ref = np.column_stack([x, y + x * z / 4, z - x * y / 8])[None]

    def unit(v):
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    axis = fibers["directions"]
    np.testing.assert_allclose(axis(ref, "edge"), [[1, 0, 0]])
    np.testing.assert_allclose(axis(ref, "middle"), unit(np.array([[1, 0.125, 0]])))
    gp = 0.5 + CORNERS / (2 * np.sqrt(3))
    rot = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
    for name in ("material", "depth"):
        val = axis(ref, name)
        d = np.column_stack([np.ones(8), gp[:, 2] / 4, -gp[:, 1] / 8 if name == "material" else np.zeros(8)])
        np.testing.assert_allclose(val[0], unit(d), atol=1.0e-14)
        np.testing.assert_allclose(axis(ref @ rot + 12, name), val @ rot, atol=1.0e-14)
    with pytest.raises(ValueError):
        axis(np.zeros_like(ref), "material")
    with pytest.raises(ValueError):
        axis(ref, "parent")


def test_child_orientation_and_parent_positions():
    t = np.linspace(0, 1, 3)
    z, y, x = np.meshgrid(t, t, t, indexing="ij")
    g = np.stack([x, y + x * z / 3, z], axis=-1)

    def model(ref):
        id = np.arange(ref.size // 3).reshape(ref.shape[:3])
        a = np.diff(ref, axis=2)[:-1, :-1].reshape(-1, 3)
        return SimpleNamespace(grid=id, X=ref.reshape(-1, 3), axis=a / np.linalg.norm(a, axis=1, keepdims=True))

    a = model(g)
    b = model(fibers["strip"]["refine"](g, (2, 1, 1)))
    p = fibers["inherit"](a, b)
    np.testing.assert_array_equal(p.reshape(4, 4, 3)[::2], a.axis.reshape(2, 4, 3))
    np.testing.assert_array_equal(p.reshape(4, 4, 3)[1::2], a.axis.reshape(2, 4, 3))
    assert np.max(abs(b.axis - p)) > 0.02
    b.X[-1, 0] += 1.0e-9
    with pytest.raises(ValueError):
        fibers["inherit"](a, b)


def test_load_centroid_on_target_and_projected_nodal_force():
    sites = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rank-sites.py"))
    u = np.linspace(0.0, 1.0, 3)
    z, y, x = np.meshgrid([0.0, 0.1], u, u, indexing="ij")
    g = np.stack([x, y, z], axis=-1)
    bone = SimpleNamespace(
        vertices=np.array([[-3.0, -3.0, 0.01], [6, -3, 0.01], [-3.0, 6.0, 0.01]]), faces=np.array([[0, 1, 2]])
    )
    patch = sites["strip"]["Patch"](g, bone.vertices[bone.faces])
    state = patch.evaluate(patch.X, tangent=False)
    call = sites["contact_sample"]
    records, proof = call(patch, patch.X, bone, state, 2, 8)
    assert [r["face"] for r in records] == [3, 4, 11, 12]
    for j, r in enumerate(records):
        assert r["position"] == pytest.approx([0.25 + 0.5 * (j % 2), 0.25 + 0.5 * (j // 2), 0.01])
        assert r["area"] == pytest.approx(0.25)
        assert r["pressure"] == pytest.approx(12.6)
    assert proof["max_nodal_N"] < 1.0e-12 and proof["samples"] > 0
    state.contact[-1, 0] += 1.0e-5
    with pytest.raises(ValueError, match="節点力"):
        call(patch, patch.X, bone, state, 2, 8)
    bone.vertices += 0.04
    with pytest.raises(ValueError, match="骨面"):
        call(patch, patch.X, bone, state, 2, 8)


def test_site_view_rechecks_face_rank_area_and_coordinates():
    show = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "render-pip-rank-sites.py"))
    geometry = dict(rows=1, width=2, columns=4, first=1, p1=[[], [[0, 1, 2]]])
    proof = dict(samples=4, projection_mm=1.0e-14, max_area_mm2=0, max_load_N=0, max_nodal_N=0)
    values = dict(
        pressure=1.0,
        rank=2,
        area=1.0,
        load=1.04,
        force=1.0e-11,
        minimum=0.8,
        upper=0.01,
        margin=-0.01,
        cut=1.5,
        high=0.04,
    )
    faces = [
        dict(
            face=i + 2,
            local=i,
            load=p * a,
            area=a,
            pressure=p,
            samples=2,
            position=[0.0, float(i), 1.0],
            triangles=[1],
            peak=0.005,
        )
        for i, (p, a) in enumerate(((1.0, 0.96), (2.0, 0.04)))
    ]
    d = dict(points=np.zeros((12, 3)), proof=proof, values=values, faces=faces)
    show["validate"](geometry, d)
    for change in (
        dict(values=values | dict(rank=3)),
        dict(values=values | dict(margin=0)),
        dict(points=np.zeros((11, 3))),
        dict(faces=[faces[1], faces[1]]),
        dict(faces=[faces[0] | dict(position=[0.0, np.nan, 0.0]), faces[1]]),
        dict(proof=proof | dict(samples=5)),
        dict(proof=proof | dict(max_nodal_N=1.0e-4)),
    ):
        with pytest.raises(ValueError):
            show["validate"](geometry, d | change)
