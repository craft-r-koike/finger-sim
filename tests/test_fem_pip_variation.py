"""移動する接触縁の線積分と、内外で積分順序を入れ替えたときの投影縁の折返し。"""

import runpy
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem import worker
from fingersim.fem.pip import CONTACT_TANGENTS
from fingersim.fem.pip.comparison import Observation, evaluate, numerical_axis
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.pressure import verify_rules
from fingersim.fem.pip.study import plan
from fingersim.fem.pip.surfaces import validate_assembly

tools = Path(__file__).parents[1] / "tools"
api = runpy.run_path(str(tools / "check-pip-variation.py"))
required = pytest.mark.skipif(not shutil.which("c++"), reason="C++17 が必要です")


def test_variation_does_not_change_old_inputs_or_pass_missing_axes():
    prior = plan("paired")["volar_paired_two"]
    cases = plan("variation")
    assert len(cases) == 12 and cases["volar_paired_two"] == prior
    assert "contact_tangent" not in prior.input_parameters()
    assert prior.key == "P01-flexors-L0-hex2-e55d59d795"
    base = cases["volar_variation_two"]
    for c in cases.values():
        assert PipCase(**c.input_parameters()) == c
        if c.contact_tangent == "full":
            assert replace(c, contact_tangent="standard") in plan("paired").values()
    assert numerical_axis(prior, base) == "contact_tangent"
    report = evaluate([Observation(c, dict(status="failed"), np.empty(0), {}) for c in cases.values()])
    assert not report["ok"] and not report["full_convergence"]
    assert len(report["candidate_scopes"]) == 2
    assert all(s["required"]["level"] is None for s in report["candidate_scopes"])
    assert {r["axis"] for r in report["sweeps"]} == {"solid_layers", "penalty", "section_order"}
    for edit in (
        dict(paired_contact=False),
        dict(section_order=0),
        dict(contact_tangent=1),
        dict(contact_tangent="fixed"),
    ):
        with pytest.raises(ValueError):
            replace(base, **edit)


@pytest.mark.parametrize("kind", CONTACT_TANGENTS)
def test_variation_log_xml_assembly(kind):
    c = replace(plan("paired")["volar_paired_two"], contact_tangent=kind)
    d = make_pip(c)
    log = ""
    code = CONTACT_TANGENTS.index(kind)
    for item, (name, ((a, _), (b, _))) in zip(d.contact, d.contacts.items(), strict=True):
        if name != "fds_p2":
            if code:
                log += f"fs_variation = {code}\n"
            log += f"fs_paired_order = 4, primary = {a.size // 4}, secondary = {b.size // 4}, weights = 0.5 0.5\n"
        assert item.findtext("fs_variation", "0") == str(code if name != "fds_p2" else 0)
        log += f"fs_section_order = 4, quad4 faces = {a.size // 4}\nfs_tensor_penalty .... : no (0)\n"
    verify_rules(d, log)
    with pytest.raises(ValueError, match="接線"):
        verify_rules(d, log + "fs_variation = 1\n")
    if code:
        with pytest.raises(ValueError, match="接線"):
            verify_rules(d, log.replace(f"fs_variation = {code}", "fs_variation = 0", 1))
        d.contact[0].find("fs_variation").text = "0"
        with pytest.raises(ValueError, match="接線"):
            validate_assembly(d)


def test_variation_build_identity():
    info = {
        k + "_patch_sha256": worker.digest(tools / f"febio-4.13-{k}.patch")
        for k in ["contact", "quadrature", "lattice", "section", "paired", "variation"]
    }
    for k in ("variation", "section"):
        info[k + "_header_sha256"] = worker.digest(tools / f"febio-4.13-{k}.hpp")
    check = api["pair"]["check_hash"]
    check(info, True)
    for field in ("variation_header_sha256", "variation_patch_sha256"):
        with pytest.raises(ValueError, match="接触接線"):
            check({**info, field: ""}, True)


@required
def test_open_edges_cancel_internal_seam_and_exact_lateral_transport():
    # 2 枚で幅 0.62。右端が動くことだけが総荷重変化の原因。共有縁は含めない。
    x, prev, a, b = api["panel"]("flat")
    dx = np.zeros_like(x)
    dx[4:, 0] = 1
    bulk, edge, stats, count = api["variation"](x, prev, dx, a, b, 8, 108.0, 0, 0.001)
    assert count and np.allclose(stats[:2], [2.30, 2.30 * 0.012 * 108], atol=2e-13, rtol=0)
    assert np.linalg.norm(bulk[:4].sum(axis=0)) < 1e-12
    assert np.allclose(edge[:4].sum(axis=0), [0.0, 0.0, 0.62 * 108 * 0.012], rtol=0, atol=1e-12)
    assert np.linalg.norm(edge.sum(axis=0)) < 1e-12
    both = next(api["probe"](x, prev, dx, a, b, 8, 108.0, 0, 0.001, [2e-6]))
    assert both["bulk_error"] > 0.3 and both["full_error"] < 1e-8


@required
@pytest.mark.parametrize("kind", ["inside", "curved"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mu", [0.0, 0.04])
def test_moving_projection_matches_force_differences(kind, reverse, mu):
    x, prev, a, b = api["panel"](kind)
    if reverse:
        a, b = b, a
    dx = np.random.default_rng(240).normal(size=x.shape)
    dx /= np.linalg.norm(dx, axis=1).max()

    def run(turns, order=8):
        return next(api["probe"](x, prev, dx, a, b, order, 108.0, mu, 0.0012, [2.0e-6], turns=turns))

    fine = run(True)
    assert fine["net_N_per_mm"] < 1.0e-11
    assert fine["full_error"] < 1.0e-7
    if kind == "curved" and not reverse:
        assert run(False)["full_error"] > 2.0e-3
        assert fine["full_error"] < run(True, 4)["full_error"] < run(True, 2)["full_error"]


@required
def test_updated_quadrature_preserves_load_direction_and_area():
    x, prev, a, b = api["panel"]("curved")
    f = api["face_loads"]
    first = f(x, a, b, np.array([108.0]), 1.2, 8, True, True)
    other = f(x, b, a, np.array([108.0, 108.0]), 1.2, 8, True, True)
    assert np.allclose(first[:, :2].sum(0), other[:, :2].sum(0), rtol=1.0e-13)
    # 90° ずつ主面の添字を回しても折り返し点が残る。
    for i in (1, 2, 3):
        test = f(x, np.roll(a, i, 1), b, np.array([108.0]), 1.2, 8, True, True)
        assert np.allclose(test[:, :2], first[:, :2], rtol=0, atol=1e-12)
    bad = a.copy()
    bad[0, 0] = -1
    for left in (bad, a[:, 1:], a + 0.5):
        with pytest.raises(ValueError, match="四角形"):
            api["variation"](x, prev, x - prev, left, b, 8, 108.0, 0, 0.0012)


def test_pose_and_full_history_use_both_parts_of_saved_coordinates():
    ref = np.array([[3.9, -0.42, 20.0]])
    disp = np.array([[[1.600000054, 0.781254789, -16.11003999]], [[-0.907, -1.742885708, -5.1234567]]])
    high = disp.astype("f4")
    low = ((ref + disp) - (ref + high)).astype("f4")
    fields = {("displacement", 0): high}
    pos = api["positions"]
    np.testing.assert_array_equal(pos(ref, fields, None, 1), (ref + high)[1])
    previous, current = pos(ref, fields, low, slice(0, 2))
    for index, x in enumerate((previous, current)):
        np.testing.assert_array_equal(x, pos(ref, fields, low, index))
        np.testing.assert_allclose(x, (ref + disp)[index], rtol=0, atol=2e-14)
        assert not np.array_equal(x, (ref + high)[index])
    np.testing.assert_array_equal(high, disp.astype("f4"))
