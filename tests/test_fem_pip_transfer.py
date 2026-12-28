"""面付着の伝達力、剛体回転、仮想変位と切断面の仕事を節点単位で検算する。"""

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.transfer import AttachmentElements, energy_work, frame, resultants, virtual_masks


def cube():
    X = (CORNERS + 1) * 0.5
    return AttachmentElements(X, np.arange(8)[None], np.arange(8), (0, 1, (6, 0.3, 144))), X


def test_attachment_internal_force_is_the_derivative_of_stored_energy():
    d, X = cube()
    u = X @ np.array([[0.105, 0.035, 0], [0.03, -0.007, 0.01], [0.02, 0, -0.03]])
    force, W, minimum = d.elastic(u)
    assert W > 0 and minimum > 0
    np.testing.assert_allclose(force.sum(0), 0, atol=1e-13)
    np.testing.assert_allclose(np.cross(X + u, force).sum(0), 0, atol=1e-13)
    for i in range(8):
        for k in range(3):
            step = np.zeros_like(u)
            step[i, k] = 1e-6
            numerical = (d.elastic(u + step)[1] - d.elastic(u - step)[1]) / 2e-6
            assert numerical == pytest.approx(force[i, k], abs=2e-9, rel=2e-8)


def test_rigid_rotation_affects_neither_the_load_path_nor_work():
    d, X = cube()
    u = X * np.array([0.1, 0, -0.03])
    f, w, _ = d.elastic(u)
    t = np.array([0, 37, 90])
    y = rotate(X + u, t[:, None])
    r = np.array([d.elastic(pos - X)[0] for pos in y])
    restored = frame(r[:, None], t)
    np.testing.assert_allclose(restored[:, 0], np.broadcast_to(f, r.shape), atol=5e-13)
    np.testing.assert_allclose(frame(y[:, None], t)[:, 0], np.broadcast_to(X + u, y.shape), atol=1e-14)
    assert d.elastic(y[2] - X)[1] == pytest.approx(w)


def test_virtual_loads_are_exact_for_linear_taper_and_constant_surface_force():
    for pieces in [8, 16, 32]:
        x = np.linspace(0, 1.5, pieces + 1)
        m = np.zeros((1, 2, len(x), 3))
        m[..., 0] = x
        f = np.zeros_like(m)
        f[..., 0] = 1 / (2 * pieces)
        f[:, :, [0, -1], 0] *= 0.5
        f[:, :, 0, 2] = 1
        f[:, :, -1, 2] = -1
        _, _, v = resultants(f, m, np.array([0, 0, -0.1]))
        assert v["force_x_N"][0] == pytest.approx(1)
        assert v["force_z_N"][0] == 0
        assert v["z_plus_N"][0] == 2 and v["z_minus_N"][0] == -2
        assert v["moment_y_N_mm"][0] == pytest.approx(3.1)
        assert v["moment_y_from_x_N_mm"][0] == pytest.approx(0.1)
        assert v["moment_y_from_z_N_mm"][0] == pytest.approx(3)
        assert v["quarter_x_N"][0] == pytest.approx(0.125)
        assert v["eighth_x_N"][0] == pytest.approx(0.0625)
    with pytest.raises(ValueError):
        virtual_masks(12)


def test_work_is_positive_on_loading_and_zero_after_return():
    x = np.zeros((5, 2, 9, 3))
    x[..., 2] = np.array([0, 0.5, 1, 0.5, 0])[:, None, None]
    f = x * 3
    energy = 1.5 * np.sum(x * x, axis=(1, 2, 3))
    w, r, error = energy_work(f, x, energy)
    np.testing.assert_allclose(w, energy)
    assert not r.any() and error == 0
    assert energy_work(-f, x, energy)[2] == pytest.approx(1)
    with pytest.raises(ValueError):
        energy_work(0 * f, x, energy)


def test_mounted_nodes_follow_rigid_rotation_at_the_added_knots():
    from dataclasses import replace

    from fingersim.fem.pip import model
    from fingersim.fem.pip.comparison import numerical_axis
    from fingersim.fem.pip.transfer import path_error

    c = model.PipCase()
    sub = replace(c, mount_substeps=4)
    assert numerical_axis(c, sub) == "mount_substeps"
    assert "mount_substeps" not in c.input_parameters()
    assert sub.key != c.key and sub.input_parameters()["mount_substeps"] == 4
    first = int(c.preload)
    t = np.sort(np.r_[c.times, c.times[first] + np.array([0.125, 0.25, 0.5])])
    angles = np.interp(t, c.times, c.angles)
    support = np.array([[[6.0, 1.0, 2.0]]])
    expected = np.broadcast_to(support, (len(t), *support.shape))
    _, base_gap = path_error(support, expected, angles, c.mount_knots, t)
    _, fine_gap = path_error(support, expected, angles, sub.mount_knots, t)
    assert base_gap[first + 3] == pytest.approx(np.sqrt(40) * (1 - np.cos(np.deg2rad(1))))
    assert fine_gap[first + 3] < 1e-12 and fine_gap[first + 2] < 1e-12
    assert fine_gap[first + 1] == pytest.approx(np.sqrt(40) * (1 - np.cos(np.deg2rad(0.25))))
    np.testing.assert_array_equal(sub.times, c.times)
    np.testing.assert_array_equal(sub.angles, c.angles)
    np.testing.assert_array_equal(sub.forces, c.forces)
    assert len(sub.mount_knots[0]) == len(c.times) + (len(c.times) - first - 1) * 3
    for wrong in (0, False, 1.0, 3, -8, 64):
        with pytest.raises(ValueError, match="補間分割"):
            replace(c, mount_substeps=wrong)


@pytest.mark.parametrize("variant", ["intact", "flexors"])
def test_curve_points_are_checked_independently_in_xml(variant):
    import runpy
    from pathlib import Path
    from xml.etree import ElementTree as ET

    from fingersim.fem.pip.model import PipCase, make_pip
    from fingersim.fem.pip.registration import registration

    api = runpy.run_path(str(Path(__file__).parents[1] / "tools/check-pip-attachments.py"))
    c = PipCase(variant=variant, angle=15, mount_substeps=4)
    d = make_pip(c)
    table = registration(d, {})
    mesh = ET.fromstring(d.xml())
    a, dofs = api["prescribed"](mesh, 4)
    np.testing.assert_allclose(np.rad2deg(a), c.mount_knots[1], atol=1e-8, rtol=0)
    for m in table["mounts"]:
        if not m["fraction"]:
            continue
        assert m["mount_substeps"] == 4
        assert api["motion"]([m], m["target"], a, dofs, c.plate_travel) < 1e-8
    with pytest.raises((ValueError, AssertionError), match="角度"):
        api["prescribed"](mesh, 2)
