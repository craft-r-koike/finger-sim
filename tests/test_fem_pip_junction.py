"""支持層の材料座標、力学と切断境界の独立対照を検査する。"""

import os
import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip import interphase, junction
from fingersim.fem.pip.constitutive import CORNERS
from fingersim.fem.pip.geometry import rotate
from fingersim.fem.pip.model import make_pip
from fingersim.fem.pip.study import plan

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def wedge():
    x = (CORNERS + 1) / 2
    x[:, 2] *= 0.05 + 0.05 * x[:, 0]
    grid = np.array([[[0, 1], [3, 2]], [[4, 5], [7, 6]]])
    g = junction.Geometry(x, np.arange(8)[None], grid)
    return x, g


def test_wedge_profile_is_pointwise_and_preserves_volume_weighted_modulus():
    x, g = wedge()
    assert g.volume.sum() == pytest.approx(0.075)
    np.testing.assert_allclose(g.h, 0.05 + 0.05 * g.s)
    scale = {k: g.profile(k) for k in junction.PROFILES}
    for v in scale.values():
        assert v.min() > 0
        assert np.average(v, weights=g.volume) == pytest.approx(1)
    np.testing.assert_allclose(scale["soft_rim"] + scale["stiff_rim"], 2)
    assert np.all(scale["soft_rim"][g.s < 0.5] < 1)
    np.testing.assert_allclose(scale["proportional"] / g.h, (scale["proportional"] / g.h).mean())
    assert g.extreme(g.s, lower=True)["s"] == pytest.approx((1 - 1 / np.sqrt(3)) / 2)
    with pytest.raises(ValueError):
        g.profile("unknown")
    with pytest.raises(ValueError):
        junction.Geometry(x, np.arange(8)[None, ::-1], np.arange(8).reshape(2, 2, 2))


def test_support_compression_and_superposed_rotation_are_independent_of_mesh_orientation():
    x, g = wedge()
    deformed = x * [1, 1, 0.72]
    J, a, t, W, _ = g.field(deformed, 6, 0, g.profile("uniform"))
    np.testing.assert_allclose(J, 0.72)
    np.testing.assert_allclose(t, 0, atol=2e-14)
    assert a.max() < 0 and W.min() > 0
    factor = g.profile("soft_rim")
    j, b, s, u, _ = g.field(rotate(deformed, 63) + [0, 4, 2], 6, 0, factor)
    np.testing.assert_allclose(j, J)
    np.testing.assert_allclose(b, a * factor)
    np.testing.assert_allclose(u, W * factor)
    np.testing.assert_allclose(s, t, atol=1e-12)


def test_displacement_sampling_suite_keeps_the_original_cases_and_criteria():
    batch = runpy.run_path(str(TOOLS / "prepare-pip-refinement.py"))
    before = batch["union"](batch["WITH_EDGES"])
    all_cases = batch["union"](batch["WITH_MOUNTS"])
    assert len(before) == 259 and len(all_cases) == 264
    assert all(all_cases[k] == c for k, c in before.items())
    cases = plan("mounts")
    assert len(cases) == 8 and cases["dorsal_fine"] == plan("full")["dorsal_fine"]
    for c in cases.values():
        assert replace(c, mount_substeps=1).key in before
        assert c.times.tolist() == cases["dorsal_fine"].times.tolist()


def small_reference():
    c = plan("mounts")["dorsal_footprint_section4_two"]
    d = make_pip(c)
    geometry = d.sheets["central"].reference
    pos = np.repeat(geometry[None], len(c.times), axis=0)
    return (
        {"central": pos},
        c.angles,
        c.times,
        dict(columns=32, last_flexion_deg=90, contact_load_N=0, matched=True, stride=4, parent_support=0),
    )


@pytest.mark.skipif(shutil.which(os.getenv("CXX", "c++")) is None, reason="要 C++17")
def test_exchanged_support_has_consistent_energy_force_and_tangent():
    api = runpy.run_path(str(TOOLS / "check-pip-junction.py"))
    ref = small_reference()
    case = interphase.Bond(2, 2, 6, 32, 4)
    with pytest.raises(ValueError, match="支持条件"):
        interphase.build(ref, case)
    with pytest.raises(ValueError, match="支持のない"):
        api["Local"](ref, replace(case, support=0, modulus=0), "soft_rim")
    local = api["Local"](ref, case, "soft_rim")
    direction = np.zeros_like(local.X)
    direction[local.movable] = np.random.default_rng(7855).normal(size=(len(local.movable), 3))
    x = local.X.copy()
    x[local.movable, 0] *= 1.00005
    state = local.evaluate(x)
    eps = 1e-8
    a, b = [local.evaluate(x + v * eps * direction, tangent=False) for v in (1, -1)]
    du = (a.volume[:, 1].sum() - b.volume[:, 1].sum()) / (2 * eps)
    assert du == pytest.approx((state.internal * direction).sum(), abs=1e-7, rel=1e-6)
    expected = (a.residual - b.residual) / (2 * eps)
    actual = state.tangent @ direction[local.movable].ravel()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6
    np.testing.assert_allclose(state.internal.sum(0), 0, atol=1e-12)
    np.testing.assert_allclose(np.cross(x, state.internal).sum(0), 0, atol=1e-12)
    relaxed, _ = local.solve(x, 1)
    assert relaxed.error < 1e-9
    np.testing.assert_allclose(relaxed.x, local.X, atol=2e-8, rtol=0)
