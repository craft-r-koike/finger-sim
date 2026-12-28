"""応力の片側極限、面力と変位の適合を混同しない。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip import junction, rim_envelope, rim_jump
from fingersim.fem.pip.constitutive import CORNERS, response


def mesh():
    z, y, x = np.indices((3, 3, 3))
    nodes = np.arange(27).reshape(3, 3, 3)
    X = np.column_stack((x.ravel(), y.ravel(), z.ravel())).astype(float)
    ids = np.stack(np.indices((2, 2, 2)), -1).reshape(8, 1, 3) + (1 + CORNERS[:, ::-1].astype(int)) // 2
    cells = np.ravel_multi_index(ids.transpose(2, 0, 1), nodes.shape)
    g = junction.Geometry(X, cells, nodes)
    return SimpleNamespace(
        X=X,
        mount=nodes,
        row_coordinates=np.array([0.0, 0.4, 1.0]),
        blocks=[None, g],
        laws=[None, (6, 0.3, 0.0)],
        profile="uniform",
    )


def measure(m, y, local=(1.0, 1.0, 1.0)):
    g = m.blocks[1]
    s = rim_envelope.witness(g, y, 6.0, m.profile, m.X[m.mount[-1], 2] - m.X[m.mount[0], 2], 0, local)
    return rim_jump.measure(m, y, s)


@pytest.mark.parametrize(
    "point,count,faces",
    [((0.3, 0.6, 0.7), 1, 0), ((0, 0, 0), 1, 0), ((0.7, 1, 0.7), 2, 1), ((0, 1, 1), 4, 4), ((1, 1, 1), 8, 12)],
)
def test_no_jump_for_constant_strain_and_distinct_one_sided_limits(point, count, faces):
    m = mesh()
    y = m.X @ np.array([[1.0, 0.1, 0.23], [0.4, 1.0, 0.0], [0.0, 0.0, 0.8]]) + 4.0
    r = measure(m, y, point)
    assert len(r["sides"]) == count and len(r["faces"]) == faces
    assert sum(a["own"] for a in r["sides"]) == 1
    for a in r["faces"]:
        assert a["traction_jump_MPa"] < 1.0e-12
        assert a["tangent_error"] < 1.0e-12
        for rule in a["quadrature"]:
            assert rule["rms_MPa"] < 1.0e-12 and rule["unsigned_N"] < 1.0e-12


def test_normal_stretch_jump_without_shear_has_known_traction_and_rotates():
    m = mesh()
    h = 0.81
    y = m.X.copy()
    y[y[:, 0] == 2, 0] = 1 + h
    F = np.diag([h, 1.0, 1.0])
    sigma = response(F[None, None], np.array([[1.0, 0, 0]]), 6.0, 0.3, 0.0)[0][0, 0]
    assert sigma[0, 0] < 0
    for rotation in (np.eye(3), np.roll(np.eye(3), 1, 0)):
        (a,) = measure(m, y @ rotation, (1, 0.5, 0.5))["faces"]
        assert a["axis"] == 0 and abs(a["shear_change_MPa"]) < 1.0e-12
        assert a["normal_change_MPa"] == pytest.approx(sigma[0, 0])
        assert a["tangential_jump_MPa"] < 1.0e-12
        assert a["gradient_change"] == pytest.approx(1 - h)
        for rule in a["quadrature"]:
            assert rule["area_mm2"] == pytest.approx(1.0)
            for k in ("net_N", "unsigned_N", "rms_MPa", "mean_MPa"):
                assert rule[k] == pytest.approx(abs(sigma[0, 0]))


def test_reject_shared_face_mismatch_in_positions_normals_or_tangents():
    identity = np.broadcast_to(np.eye(3), (2, 1, 3, 3)).copy()
    zeros = np.zeros((2, 1, 3))
    normal = zeros.copy()
    normal[:, :, 2] = 1
    for bad in range(6):
        args = [v.copy() for v in (zeros, zeros, identity, identity, normal, normal)]
        a = args[bad]
        a[(1, 0, 0, 2) if a.ndim == 4 else (1, 0, 0)] += 0.3
        if bad == 2:
            a[1, 0, 1, 0] += 0.2
        with pytest.raises(ValueError):
            rim_jump.check_pair(*args)


def test_points_on_boundary_and_nonuniform_knot_do_not_slide_between_cells():
    m = mesh()
    axes = rim_jump.knots(m)
    q, c, e, left = rim_jump.positions(axes, 2, (0.5, 0.0, 0.4))
    assert q[1] == 0.4
    np.testing.assert_array_equal(e, [0, 2])
    np.testing.assert_array_equal(left[:, 1], [True, False])
    assert len(rim_jump.positions(axes, 2, (0.5, 1.0e-11, 0.4))[2]) == 1
    for e, p in [(8, [0, 0, 0]), (0, [0, 1, np.nan]), (1, [0, 1, 1.1])]:
        with pytest.raises(ValueError):
            rim_jump.positions(axes, e, p)
    with pytest.raises(ValueError):
        rim_jump.face_points(axes, c[0], 1, 3)


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_cubic_map_includes_area_weights_and_recovers_linear_polynomials(axis):
    axes = (np.array([0.0, 1.0]),) * 3
    args = (axes, np.array([0, 0, 0]), axis, 8)
    q, w = rim_jump.face_points(*args, clustered=True)
    uniform, _ = rim_jump.face_points(*args)
    assert np.min(q) < np.min(uniform) and np.all(q[:, axis] == 1.0)
    a, b = q[:, (axis + 1) % 3], q[:, (axis + 2) % 3]
    assert w.sum() == pytest.approx(1.0)
    assert w @ (a**4 * b**2) == pytest.approx(1 / 15)
    with pytest.raises(ValueError):
        rim_jump.face_points(*args[:3], 2, clustered=True)
