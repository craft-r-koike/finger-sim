"""PIP の材料検算。実行済みの FEBio の曲線を期待値には使わない。"""

from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem.pip.constitutive import CORNERS, element_values, gradients, material, response
from fingersim.fem.pip.mechanics import pulley_layers
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.study import layer_rows


def test_hex8_non_orthogonal_cell_volume_and_rotation():
    m = np.array([[2, 1, 0], [0, 0.5, 0.2], [0, 0, 0.1]])
    X = np.array([CORNERS @ m + [3, -7, 5]])
    grad, volume = gradients(X)
    assert volume.shape == (1, 8) and volume.sum() == pytest.approx(0.8)
    np.testing.assert_allclose(grad.sum(2), 0, atol=1e-14)
    rotation = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    u = X @ rotation + [-2, 0.7, -1] - X
    stress, energy = element_values(grad, volume, u, np.array([[0, 1, 0]]), 12, 0.3, 160)
    np.testing.assert_allclose(stress, 0, atol=1e-12)
    np.testing.assert_allclose(energy, 0, atol=1e-12)
    with pytest.raises(ValueError, match="基準"):
        gradients(-X)
    with pytest.raises(ValueError, match="変形後"):
        element_values(grad, volume, -2 * X, np.array([[0, 1, 0]]), 12, 0.3, 160)


@pytest.mark.parametrize("scale", [0.95, 1, 1.05])
def test_pip_constrained_elongation_and_transverse_control(scale):
    x = CORNERS[None] / 2
    g, v = gradients(x)
    u = x * [0, scale - 1, 0]
    values = [element_values(g, v, u, a[None], 12, 0.3, 160) for a in (np.array([0, 1, 0]), np.array([1, 0, 0]))]
    (s, w), (control, baseline) = values
    stretch = max(scale**2 - 1, 0)
    fiber = 320 * scale * stretch**2 * np.exp(stretch**3)
    np.testing.assert_allclose((s - control)[0], [0, fiber, 0, 0, 0, 0], atol=1e-12)
    assert w[0] - baseline[0] == pytest.approx(160 * np.expm1(stretch**3) / 3, abs=1e-12)
    matrix = 12 * ((scale**2 - 1) / 2.6 + (0.3 / 0.52) * np.log(scale)) / scale
    assert control[0, 1] == pytest.approx(matrix)


def test_pip_stress_is_energy_derivative_in_combined_loading():
    F = np.array([[1.04, 0.1, -0.02], [0.01, 1.02, 0], [0.08, 0.02, 0.96]])
    axis = np.array([[0.8, 0.6, 0]])

    def state(f):
        return response(f[None, None], axis, 6, 0.3, 144)

    sigma = state(F)[0][0, 0]
    dW = np.empty((3, 3))
    for i, j in np.ndindex(3, 3):
        d = np.zeros_like(F)
        d[i, j] = 1e-6
        dW[i, j] = (state(F + d)[1][0, 0] - state(F - d)[1][0, 0]) / 2e-6
    np.testing.assert_allclose(sigma, dW @ F.T / np.linalg.det(F), rtol=1e-7, atol=1e-8)


def test_pip_input_fiber_uses_local_edge_and_blocks_incompatible_laws():
    d = make_pip(PipCase(variant="flexors", solid_layers=2))
    assert material(d.mat.find("material[@name='fdp']")) == (0, 1, (6, 0.3, 144))
    mat = d.mat.find("material[@name='a3']")
    assert material(mat) == (0, 3, (12, 0.3, 160))
    mat.find("solid/beta").text = "2"
    with pytest.raises(ValueError, match="非対応"):
        material(mat)


def test_layer_projection_keeps_unloaded_volume_and_outside_order():
    # 外と内で厚さも応力も異なる。シェルの場合は全厚の代表値を一つだけ出力する。
    z, y, x = np.meshgrid([0, 1, 3], [0, 4], [0, 2], indexing="ij")
    sheet = SimpleNamespace(reference=np.stack([x, y, z], -1), nodes=np.arange(1, 13).reshape(3, 2, 2))
    u = np.zeros((5, 12, 3))
    u[3, :, 1] = 0.1 * y.ravel()
    stress = np.zeros((5, 2, 6))
    stress[3, :, 1] = [-1, 4]
    case = PipCase(variant="flexors", solid_layers=2, angle=15)
    deck = SimpleNamespace(case=case, sheets={"a3": sheet}, base_indices=np.r_[np.zeros(case.preload, int), 2, 3, 4])
    trial = SimpleNamespace(deck=deck, fields={("displacement", 0): u, ("stress", 1): stress})
    signals = dict(a3_axial_MPa=np.array([0, 7 / 3, 0]), a3_fiber_strain=np.array([0, 0.1, 0]))
    poses = {(0, 0): 0, (0, 15): 1, (1, 0): 2}
    obs = SimpleNamespace(case=case, series=signals, row=dict(status="completed"), samples=poses)
    layers = pulley_layers(trial, obs)
    np.testing.assert_allclose(layers["volume_fraction"], [1 / 3, 2 / 3])
    np.testing.assert_allclose(layers["stress_MPa"], [[0, -1, 0], [0, 4, 0]])
    np.testing.assert_allclose(layers["strain"], [[0, 0.1, 0]] * 2)
    rows = list(layer_rows("test", obs, layers))
    assert len(rows) == 6 and rows[2]["layer_from_outside"] == 1 and rows[2]["circumferential_stress_MPa"] == -1
    stress[3, 0, 1] = 1
    with pytest.raises(ValueError, match="体積平均"):
        pulley_layers(trial, obs)
    deck.case = obs.case = PipCase(variant="flexors")
    rows = list(layer_rows("test", obs, pulley_layers(trial, obs)))
    assert len(rows) == 3 and all(r["layer_from_outside"] is None for r in rows)
    obs.row["status"] = "rejected"
    assert pulley_layers(trial, obs) is None


def test_work_bounds_are_exact_for_uniform_pressure_and_bracket_partial_contact():
    from fingersim.fem.pip.work import penalty_bounds

    area = np.array([[0, 0.25], [0.5, 0.0], [0.5, 0.25]])
    gaps = np.array([[[0, 0], [0.01, 0.01]], [[0.004, 0.02], [0, 0]], [[0.02, 0.02], [0.03, 0.03]]])
    k = np.array([15.0, 20.0])
    p = gaps * k[None, :, None]
    load = p.mean(2) * area
    value = (0.5 * (p * gaps).mean(2) * area).sum(1)
    lo, hi = penalty_bounds(load, area, p.max(2), gaps.max(2))
    np.testing.assert_allclose(lo[[0, 2]], value[[0, 2]])
    np.testing.assert_allclose(hi[[0, 2]], value[[0, 2]])
    assert lo[1] < value[1] < hi[1]
    with pytest.raises(ValueError):
        penalty_bounds(load, area * 0, p.max(2), gaps.max(2))


def test_contact_work_cancels_rigid_motion_and_balances_a_penalty_spring():
    from fingersim.fem.pip.work import nodal_work

    # 2 面の相対運動に抵抗する圧縮ばね。接触面をまたぐ共通並進は仕事に寄与しない。
    g = np.array([0.0, 0.02, 0.05, 0.01, 0.0])
    u = np.zeros((5, 2, 3))
    u[:, 0, 2] = g
    f = -20 * u
    f[:, 1] = -f[:, 0]
    expected = -10 * g**2
    np.testing.assert_allclose(nodal_work(f, u), expected, atol=1e-14)
    np.testing.assert_allclose(nodal_work(f, u + np.arange(5)[:, None, None] * 2.3), expected, atol=1e-14)
