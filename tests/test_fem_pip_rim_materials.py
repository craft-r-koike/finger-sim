"""同一の初期形状と評価点を保ったまま材料と変形を交換する。"""

import runpy
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

cm = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-materials.py"))


def sample():
    # 端点を対照の順に選んだ場合に、別々の要素・材料点の値が返る例。
    def evaluate(k, i, j):
        return dict(
            element=j + 1,
            local=[0.0, 0.4, 1.0],
            reference_mm=[0, j, 0],
            current_mm=[i, j, 1],
            J=0.8 + i / 100,
            stretch=1.2 + j / 100,
            energy_MPa=k + i + j,
            axial_MPa=-2 * k + i + j,
            shear_MPa=2 * (k & 1) + 3 * (k >> 1) + 7 * i + 11 * j,
        )

    data = [[[evaluate(k, i, j) for j in range(4)] for i in range(4)] for k in range(4)]
    return data, [deepcopy(data[i][i][i]) for i in range(4)]


def test_segment_motion_fields_and_fiber_matrix_signs_are_kept_separate():
    rows, effects = cm["contrasts"](*sample())
    assert len(rows) == 64 and len(effects) == 5
    for e, expected in zip(
        effects, [(2, 0, 7, 11), (0, 3, 14, 22), (2, 3, 21, 33), (0, 3, 14, 22), (2, 0, 7, 11)], strict=True
    ):
        assert tuple(e[k + "_MPa"] for k in ("matrix", "fiber", "motion", "station")) == expected
        assert e["change_MPa"] == sum(expected)
    assert rows[0]["station"] == "plain" and rows[-1]["material"] == "both"


@pytest.mark.parametrize("key", ["element", "energy_MPa", "current_mm", "stretch", "reference_mm", "local", "J"])
def test_cross_evaluation_rejects_shifted_one_sided_witness_or_nonadditive_material(key):
    data, points = sample()
    row = data[2][1][3]
    if isinstance(row[key], list):
        row[key][0] += 0.01
    else:
        row[key] += 1
    with pytest.raises(ValueError):
        cm["contrasts"](data, points)


def test_signed_interaction_shared_over_factor_orders_and_changed_peak_detected():
    tau = np.zeros((4, 4, 4))
    tau[:, 3, :] = 16
    tau[3, 3, 3] += 8
    q = cm["partition"](tau, 0, 3)
    assert [q[k + "_MPa"] for k in ("matrix", "fiber", "motion", "station")] == [10, 10, 2, 2]
    assert q["motion_min_MPa"] == 0 and q["motion_max_MPa"] == 8
    data, points = sample()
    points[0]["shear_MPa"] += 1
    with pytest.raises(ValueError, match="最大点"):
        cm["contrasts"](data, points)
    tau[2, 2, 2] = np.nan
    with pytest.raises(ValueError):
        cm["partition"](tau, 0, 3)


def test_direct_shear_components_match_transition_stress_including_volume_scaling():
    from fingersim.fem.pip import constitutive

    rf = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-fibers.py"))
    direction = np.array([0.8, 0.6, 0.0])
    fiber = np.array([1.0, 0.0, 0.0])
    rng = np.random.default_rng(43)
    for _ in range(16):
        F = np.eye(3) + 0.1 * rng.normal(size=(3, 3))
        F[2] *= rng.uniform(0.07, 1)
        assert np.linalg.det(F) > 0
        U = F[None, None]
        s, _ = constitutive.response(U, direction[None], 6, 0.30, 0, 2, 0.25)
        t, _ = constitutive.response(U, fiber[None], 6, 0.30, 144)
        mixture = 0.23 * s + 0.77 * t
        J, L, _, shear = constitutive.gauss_components(U, direction[None], mixture)
        params = dict(support=0.23 * 6 / 2.6, matrix=0.77 * 6 / 2.6, ksi=0.77 * 144, distortion=0.25)
        v = rf["components"](F, direction, fiber, **params)
        np.testing.assert_allclose(
            [v["J"], v["axial_stretch"], v["shear_MPa"]], [J.item(), L.item(), shear.item()], rtol=1e-10, atol=1e-10
        )
        assert v["fiber_stretch"] == pytest.approx(np.linalg.norm(F @ fiber))
        if v["fiber_stretch"] <= 1:
            assert v["fiber_MPa"] == 0
    with pytest.raises(ValueError):
        rf["components"](-np.eye(3), direction, fiber, **params)


def test_distortion_motion_and_peak_shifts_are_kept_separate():
    script = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-shape.py"))
    i, j, k = np.indices((2, 2, 2))
    cube = 5 + 15 * i - 3 * j + 4 * k + 2 * i * j + 6 * i * k
    q = script["effects"](cube)
    assert q["change_MPa"] == 24
    assert q["direct_at_old_MPa"] == 15
    assert q["motion_at_old_MPa"] == -1
    assert q["shift_at_new_MPa"] == 10
    assert q["coefficient_MPa"] == 19 and q["motion_MPa"] == -2 and q["station_MPa"] == 7
    for bad in (cube[:1], -cube, np.full_like(cube, np.nan, dtype=float)):
        with pytest.raises(ValueError):
            script["effects"](bad)


def test_point_stretches_rotate_in_space_and_keep_signed_volume():
    g = runpy.run_path(str(Path(__file__).parents[1] / "tools" / "check-pip-rim-fibers.py"))["local_shape"]
    from scipy.spatial.transform import Rotation

    a, b = Rotation.from_euler("xyz", [[0.4, 0.7, -0.8], [0.8, -0.65, 0.72]]).as_matrix()
    d = [1.78, 0.94, 0.047]
    F = a @ np.diag(d) @ b.T
    s = g(F, b[:, 1])
    assert s["stretch"] == pytest.approx(d[1])
    assert s["J"] == pytest.approx(np.prod(d))
    assert s["stretches"] == pytest.approx(d)
    assert abs(b[:, 2] @ s["min_direction"]) == pytest.approx(1)
    np.testing.assert_allclose(F @ s["min_direction"], d[2] * np.array(s["min_after"]))
    assert g(a, b[:, 1])["excess"] == pytest.approx(0, abs=1e-12)
    for bad in (-F, F * 0, F * float("nan"), F[:, :2]):
        with pytest.raises(ValueError):
            g(bad, b[:, 1])
    with pytest.raises(ValueError):
        g(F, np.zeros(3))
