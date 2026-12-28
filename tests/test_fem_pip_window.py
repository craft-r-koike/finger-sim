"""骨接触を含む中央索の局所試験で、境界値と面番号を保つ。"""

from __future__ import annotations

import runpy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.model import baselines, make_pip

window = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-window.py"))
summary = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "summarize-pip-window.py"))


@pytest.fixture(scope="module")
def reference():
    c = replace(
        baselines()[0],
        solid_layers=4,
        section_order=4,
        tensor_penalty=True,
        central_mount="footprint",
        support_layers=2,
        support_modulus=6,
    )
    s = make_pip(c).sheets["central"]
    u = c.angles[:, None, None, None, None] * s.reference[None] * 0.001
    source = dict(first_column=27, last_column=55, xplt_sha256="input")
    return window["Reference"](c, s.reference, u, np.zeros(0), np.zeros(0), source)


def test_displacement_at_new_points_from_original_material_coordinates():
    a = np.array([0, 0.25, 0.5, 0.75, 1])
    b = np.array([0, 0.0625, 0.5, 0.625, 0.75, 1])
    t = np.array([0.0, 0.3, 1])
    u = (t[:, None] * a**2)[..., None, None] * np.array([0, 1, -3])
    moved = window["interpolate"](u, a, b)
    np.testing.assert_array_equal(moved[:, [0, 2, 4, 5]], u[:, [0, 2, 3, 4]])
    np.testing.assert_array_equal(moved[:, 1], 0.25 * u[:, 1])
    np.testing.assert_array_equal(moved[:, 3], 0.5 * (u[:, 2] + u[:, 3]))
    for x, y in [(a[:-1], b), (a, b[::-1]), (a, np.r_[0, b]), (b, b)]:
        with pytest.raises(ValueError, match="材料座標"):
            window["interpolate"](u, x, y)


@pytest.mark.parametrize("span", ["short", "middle", "long"])
def test_window_keeps_both_bone_meshes_and_each_cut_surface(reference, span):
    d, u = window["build"](reference, span, 4, "uniform")
    a, b = window["span_indices"](reference, span)
    assert set(d.contacts) == {"p1_dorsal", "p2_dorsal"}
    assert list(d.sheets) == ["central"]
    assert not d.supports
    sheet = d.sheets["central"]
    np.testing.assert_allclose(reference.grid[:, :, a : b + 1], sheet.reference, rtol=0, atol=2e-11)
    np.testing.assert_array_equal(u, reference.displacement[:, :, :, [a, b]])
    assert len(d.bc) == 2 * (d.case.layers + 1) * 13 * 3
    assert d.xml().count(b"<fs_section_order>4</fs_section_order>") == 2
    assert d.xml().count(b"<fs_tensor_penalty>1</fs_tensor_penalty>") == 2


def test_subdivision_keeps_common_nodes_and_checks_ends(reference):
    d, motion = window["build"](reference, "middle", 8, "uniform")
    a, b = window["span_indices"](reference, "middle")
    np.testing.assert_array_equal(motion[:, ::2], reference.displacement[:, :, :, [a, b]])
    np.testing.assert_allclose(d.sheets["central"].reference[::2], reference.grid[:, :, a : b + 1], atol=2e-11)
    for change in ({"first_column": a}, {"last_column": b - 1}):
        with pytest.raises(ValueError, match="切断"):
            window["build"](replace(reference, source=reference.source | change), "middle", 4, "uniform")
    cases = window["cases"](reference, ["short"], [4, 8, 16], "uniform")
    assert list(cases) == ["short-uniform-4", "short-uniform-8", "short-uniform-16"]


def test_exchange_only_penalty_keeps_material_and_motion(reference):
    import xml.etree.ElementTree as ET

    cases = window["cases"](reference, ["middle"], [], "uniform", penalties=[0.5, 1, 2])
    assert list(cases) == ["middle-penalty-1", "middle-penalty-0p5", "middle-penalty-2"]
    source = None
    for spec in cases.values():
        d, u = window["deck"](reference, spec)
        a, b = window["span_indices"](reference, "middle")
        np.testing.assert_array_equal(u, reference.displacement[:, :, :, [a, b]])
        root = ET.fromstring(d.xml())
        terms = root.findall("Contact/contact/penalty")
        assert len(terms) == 2
        for k in terms:
            assert float(k.text) == pytest.approx(1.5 * 14.0 * spec["penalty"] / 4)
            k.text = "same"
        if source is None:
            source = ET.tostring(root)
        else:
            assert source == ET.tostring(root)
    with pytest.raises(ValueError, match="同時"):
        window["cases"](reference, ["middle"], [4, 8], "uniform", penalties=[2])


def test_weighted_quantile_returns_original_face():
    calc = window["face_metrics"]
    w = np.array([[7, 0, 10], [0, 2, 1]], dtype=float)
    p = np.array([[0.3, 0, 0.2], [0, 0.7, 1]])
    result = calc(w, p * w, 24, 88)
    assert result["face_id"] == 88 + 24 + 2
    assert result["face_area_mm2"] == 2
    assert result["p95_MPa"] == 0.7
    assert calc(w * 0, p * 0, 24, 88)["face_id"] is None
    for f in (p + 1, p - 1, p * np.nan):
        with pytest.raises(ValueError, match="面積"):
            calc(w, f, 24, 88)


def test_window_map_records_parent_face_and_actual_cell_area():
    x, y = np.meshgrid(np.arange(4) * 0.25, np.arange(3) * 0.5)
    points = np.stack((x, y, y * 0), -1)
    area = np.array([[0, 0.03, 0], [0, 0, 0.1]])
    values = window["face_map"](points, area, area * 2, 24, 88)
    np.testing.assert_allclose(values, [[26, 0.03, 0.06, 0.125], [115, 0.1, 0.2, 0.125]])
    maps = {"key": dict(columns=88, rows=2, frames=[values])}
    row = dict(
        xplt_sha256="key",
        first_column=24,
        last_column=26,
        step=0,
        face_id=115,
        p95_MPa=2,
        load_N=0.26,
        area_mm2=0.13,
        work_N_mm=0,
        mean_axial_MPa=0.3,
    )
    assert summary["view_frame"](row, maps)["face"] == 115
    with pytest.raises(ValueError, match="不一致"):
        summary["view_frame"]({**row, "face_id": 26}, maps)
    with pytest.raises(ValueError, match="接触面番号"):
        summary["view_frame"]({**row, "last_column": 25}, maps)


def test_local_change_and_remote_motion_include_interaction():
    split = summary["contributions"]
    r = split(1, 2, 5, 4, 1.01, 4.02)
    assert r["local_MPa"] == 0
    assert r["cuts_MPa"] == 3
    assert r["reproduction_MPa"] == pytest.approx(0.01)
    assert r["delta_MPa"] == pytest.approx(3.01)
    assert r["local_at_a_MPa"] == 1 and r["local_at_b_MPa"] == -1
    assert split(1, 2, np.nan, 4, 1, 4) == {}
    assert split(0, 1, 0, 1, 0, 1)["local_MPa"] == 1


def test_window_contact_load_area_distribution_and_missing_contact():
    change = summary["load_change"]
    a = dict(load_N="1.2", area_mm2="2", p95_MPa="1.1", face_id="11")
    b = dict(a, area_mm2="1", p95_MPa="2.2", face_id="3")
    r = change(a, b, 4)
    assert r["normal_effect_MPa"] == 0
    assert r["total_area_effect_MPa"] == pytest.approx(1.1)
    assert r["distribution_effect_MPa"] == pytest.approx(0)
    assert r["area_mm2_log_slope"] == -0.5
    assert r["p95_MPa_log_slope"] == 0.5
    assert r["first_face"] == "11" and r["second_face"] == "3"
    equal = change(a, dict(b, p95_MPa="1.1"), 2)
    assert equal["delta_MPa"] == 0
    assert equal["total_area_effect_MPa"] == pytest.approx(-equal["distribution_effect_MPa"])
    absent = dict(load_N="0", area_mm2="0", p95_MPa="", face_id="")
    assert "delta_MPa" not in change(a, absent, 2)
    assert "delta_MPa" not in change(absent, b, 2)
    assert "delta_MPa" not in change(absent, absent, 2)
    with pytest.raises(ValueError, match="非接触"):
        change(a, dict(absent, load_N="1"), 2)
    with pytest.raises(ValueError, match="接触時"):
        change(a, dict(b, load_N="nan"), 2)
    with pytest.raises(ValueError, match="順序"):
        change(a, b, 0.5)


def test_window_checks_require_bounded_penetration_everywhere_and_work_balance():
    check = window["local_checks"]
    gap = dict(
        state="within",
        lower_mm=0.02,
        upper_mm=0.02005,
        limit_mm=0.031,
        group="p1",
        solver_peak_mm=0.02,
        angle_deg=66,
        step=47,
    )
    good, bad = {"ok": True}, {"ok": False}
    assert check([gap], good, good, 0.02)["accepted"]
    for change, reason in [
        (dict(state="unresolved", upper_mm=1.2), "normal_gap"),
        (dict(state="exceeded", upper_mm=0.0311), "normal_gap"),
        (dict(solver_peak_mm=0.0311), "overlap"),
    ]:
        result = check([gap, gap | change], good, good, 0.02)
        assert not result["accepted"]
        assert result["violations"] == reason
    assert check([gap], bad, bad, 0.02001)["violations"] == "surface swept work"


def test_bone_control_changes_only_the_p1_surface(reference):
    build = window["deck"]
    spec = dict(layers=4, spacing="uniform", penalty=2, span="middle")
    a, u = build(reference, spec)
    b, v = build(reference, dict(spec, bone_parts=2, pn=0))
    c, w = build(reference, dict(spec, bone_parts=2, pn=1))
    np.testing.assert_array_equal(u, v)
    np.testing.assert_array_equal(u, w)
    n = len(a.pieces["p1"][0])
    for deck in (b, c):
        np.testing.assert_array_equal(deck.pieces["p1"][0][:n], a.pieces["p1"][0])
        np.testing.assert_array_equal(deck.pieces["p2"][0], a.pieces["p2"][0])
        np.testing.assert_array_equal(deck.pieces["central"][0], a.pieces["central"][0])
        assert deck.case == a.case
    assert not np.array_equal(b.pieces["p1"][0], c.pieces["p1"][0])
    np.testing.assert_array_equal(b.pieces["p1"][2], c.pieces["p1"][2])


cut = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-cut-motion.py"))


def test_cut_resolution_applies_only_to_parent(reference):
    ref = replace(reference, case=replace(reference.case, support_resolution=2048))
    old, motion = window["build"](reference, "middle", 4, "uniform")
    new, moved = window["build"](ref, "middle", 4, "uniform")
    assert old.xml() == new.xml()
    np.testing.assert_array_equal(motion, moved)
    assert ref.case.support_resolution == 2048 and new.case.support_resolution == 8
    assert not new.case.support_layers


@pytest.mark.parametrize("reverse", [False, True])
def test_cut_motion_applies_only_the_two_requested_end_states(reverse):
    x = np.arange(2 * 4 * 8 * 3, dtype=float).reshape(2, 4, 8, 3)
    y = x + np.random.default_rng(1).normal(size=x.shape)
    q = cut["initial"](x, y, 0.125, 1, reverse=reverse)
    np.testing.assert_allclose(q[:, :, 0], x[:, :, 0] + 0.125 * (y[:, :, 0] - x[:, :, 0]))
    np.testing.assert_array_equal(q[:, :, -1], y[:, :, -1])
    np.testing.assert_array_equal(q[:, :, 1:-1], (y if reverse else x)[:, :, 1:-1])
    for invalid in (np.nan, -1, 1.1):
        with pytest.raises(ValueError):
            cut["initial"](x, y, 0.5, invalid)
    with pytest.raises(ValueError):
        cut["initial"](x, y[:-1], 0, 1)


def test_cut_motion_contact_threshold_and_order_average():
    a = np.array([0.05, 0.9, 0.05, 0.0])
    f = np.array([0.09, 0.9, 0.04, 0.0])
    m, h = cut["threshold"](a, f, 1.0)
    assert m == pytest.approx(0)
    np.testing.assert_array_equal(h, [1])
    assert cut["threshold"](a, f, 0.9)[0] == pytest.approx(0.9)
    for bad in ([1, 1, 1, 1], [0, 1, -1, 0], [np.nan, 0, 0, 0]):
        with pytest.raises(ValueError):
            cut["threshold"](a, np.array(bad), 0.9)
    result = cut["split"](1, 4, 6, 10)
    assert result == dict(change=9, proximal=3.5, distal=5.5, interaction=1)
    with pytest.raises(ValueError):
        cut["split"](1, 4, np.nan, 10)
