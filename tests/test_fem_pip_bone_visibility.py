"""骨を貫通した投影と、本当に内側にある主面の区別。"""

from __future__ import annotations

import runpy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fingersim.fem.pip.bone_visibility import clearance, closed_mesh, membership, quarter
from fingersim.fem.pip.model import PipCase, make_pip
from fingersim.fem.pip.surfaces import validate_assembly

TOOLS = Path(__file__).resolve().parents[1] / "tools"
V = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
F = np.array([[0, 2, 1], [3, 1, 2], [0, 1, 3], [0, 3, 2]])
TRI = V[F]


def test_guard_is_opt_in_and_applies_to_both_bones():
    base = PipCase(level=2)
    assert base.key == "P01-intact-L2-shell-43753e1397"
    assert "closed_bone" not in base.input_parameters()
    assert PipCase(closed_bone=True).key != PipCase().key
    plain = make_pip(PipCase())
    d = make_pip(PipCase(closed_bone=True))
    tag = b"      <fs_closed_bone>1</fs_closed_bone>\n"
    assert d.xml().count(tag) == 2
    assert d.xml().replace(tag, b"") == plain.xml()
    assert {p.attrib["name"] for p in d.contact} == {"p1_dorsal", "p2_dorsal"}
    d.contact[1].find("fs_closed_bone").text = "0"
    with pytest.raises(ValueError, match="閉曲面の検査"):
        validate_assembly(d)


@pytest.mark.parametrize(
    "options",
    [dict(reverse=True), dict(mu=0.1), dict(solid_layers=2), dict(contact_points=16), dict(tensor_penalty=True)],
)
def test_guard_does_not_change_other_contact_laws(options):
    with pytest.raises(ValueError, match="閉曲面での接触検査"):
        PipCase(closed_bone=True, **options)


@pytest.mark.parametrize("bad", [TRI[1:], TRI[:, ::-1], np.concatenate([TRI, TRI[:1]]), TRI * 0])
def test_incomplete_or_reversed_mesh(bad):
    with pytest.raises(ValueError):
        closed_mesh(bad)


def patch(x, y, z, w):
    return np.array([[[[x, y, z], [x + w, y, z], [x + w, y + w, z], [x, y + w, z]]]], float)


def test_membership_and_subdivision():
    pytest.importorskip("igl")
    mesh = closed_mesh(TRI)
    x = np.array([0.17, 0.24, 0.31])
    assert membership(x, *mesh)[0]
    assert not membership(x + 1, *mesh)[0]
    assert clearance(patch(0.1, 0.1, 0.1, 0.04), *mesh)["location"] == "inside"
    q = patch(0.2, 0.2, -0.033, 0.08)
    assert clearance(q, *mesh, depth=0)["location"] == "unresolved"
    r = clearance(q, *mesh, accuracy=0.002)
    assert r["location"] == "outside"
    assert 0 < r["clearance_lower_mm"] <= 0.033 <= r["distance_upper_mm"]
    assert r["distance_upper_mm"] - r["clearance_lower_mm"] <= 0.002
    # Four exterior corners do not imply that the interior is exterior.
    cross = patch(-0.1, -0.1, 0.2, 1.25)
    assert not any(membership(p, *mesh)[0] for p in cross[0, 0])
    assert clearance(cross, *mesh, depth=3)["location"] == "unresolved"
    with pytest.raises(ValueError, match="連結"):
        clearance(np.concatenate([q, q + 2]), *mesh)


def test_bilinear_children_are_exact_for_a_twisted_surface():
    q = patch(0.1, 0.33, 0.2, 0.81).reshape(1, 4, 3)
    q[0, 3, 2] += 1.7
    sub = quarter(q)
    assert sub.shape == (4, 4, 3)
    np.testing.assert_allclose(sub[:, 2], np.broadcast_to(q.mean(1), (4, 3)))
    np.testing.assert_allclose(sub[:, 0], q[0])
    np.testing.assert_allclose(sub[:, 1], np.roll(sub[:, 3], -1, axis=0))


@pytest.mark.skipif(not shutil.which("c++"), reason="要 C++17")
def test_closed_surface_filter_matches_winding(tmp_path):
    # Project from the far exterior through a small tetrahedron, from the
    # near exterior, through an edge and from inside near an exit.
    exe = tmp_path / "filter"
    src = tmp_path / "filter.cpp"
    src.write_text("""
#include "febio-4.13-visibility.hpp"
#include <iostream>
using namespace fs_visibility;
int main() {
    std::vector<V> x={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    std::vector<Face> f={{0,2,1},{3,1,2},{0,1,3},{0,3,2}};
    std::vector<Triangle> t;
    for(const auto& face:f) t.push_back({x[face[0]],x[face[1]],x[face[2]]});
    if (!closed(f,t)) return 1;
    V p;
    while (std::cin>>p[0]>>p[1]>>p[2]) std::cout<<exterior(p,t)<<" ";
    std::swap(f[0][0],f[0][1]);
    if (closed(f,t)) return 2;
    f.pop_back();
    t.pop_back();
    if (closed(f,t)) return 3;
}
""")
    subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", str(TOOLS), str(src), "-o", str(exe)], check=True
    )
    x = np.random.default_rng(415).uniform(-0.2, 1.2, (300, 3))
    points = np.vstack(
        [[[0.11, 0.28, 0.1], [-0.002, 0.3, 0.699], [0.0011, 0.3, 0.699], [0.0009, 0.3, 0.699], [-1, 0, 0]], x]
    )
    result = subprocess.run(
        [str(exe)], input=" ".join(map(str, points.ravel())), text=True, capture_output=True, check=True
    )
    exterior = np.fromstring(result.stdout, sep=" ", dtype=int)
    np.testing.assert_array_equal(exterior, (points < 0).any(1) | (points.sum(1) > 1))


def test_integration_order_must_be_distinguishable(monkeypatch):
    api = runpy.run_path(str(TOOLS / "check-pip-shell-loading.py"))
    values = np.array([[1.0, 0.21, 0.42]])
    actual = np.array([[1.0, 0.0, 0.42, 2.0]])
    other = actual * 1.1
    monkeypatch.setitem(api["quad"], "integrate", lambda a, b, n, r: actual if n == 4 else other)
    fit = api["proof"](np.array([True]), values, TRI, values, 1.2, 4)
    assert fit["g4_area_L1_mm2"] == 0
    with pytest.raises(ValueError, match="積分則"):
        api["proof"](np.array([True]), values, TRI, values, 1.2, 16)
    monkeypatch.setitem(api["quad"], "integrate", lambda *args: actual)
    with pytest.raises(ValueError, match="積分則"):
        api["proof"](np.array([True]), values, TRI, values, 1.2, 4)


def test_outside_screen_removes_only_exterior_quadrature_points(monkeypatch):
    api = runpy.run_path(str(TOOLS / "check-pip-shell-loading.py"))
    shape = np.array([[[0.2, 0.05, 0.05], [0.2, 0.2, 0.05], [0.2, 0.2, 0.2], [0.2, 0.05, 0.2]]])
    # x=.2 なら四点とも内部。x=.7 の時は y+z>.3 の一点だけ外部。
    a = np.concatenate([shape, shape + [0.5, 0, 0], shape + [1.0, 0, 0]])
    gaps = np.arange(1.0, 5.0)
    area = 0.15**2
    raw = np.tile([area, area * gaps.mean(), 4.0, 4.0], (3, 1))
    monkeypatch.setitem(api["quad"], "integrate", lambda *args, **kwargs: (None, gaps))
    out, removed = api["screened_values"](a, TRI, 4, 1.2, raw)
    assert removed == 5
    np.testing.assert_array_equal(out[0], raw[0])
    np.testing.assert_array_equal(out[2], 0)
    rule = api["quad"]["rule"](4)
    keep = rule[:, 0] + rule[:, 1] < 4 / 3
    np.testing.assert_allclose(out[1], (area * 0.75, area / 4 * gaps[keep].sum(), gaps[keep].max(), 3))


@pytest.fixture(scope="module")
def visible():
    return runpy.run_path(str(TOOLS / "check-pip-visibility.py"))


def test_matching_solver_and_only_two_guard_lines(visible):
    a = dict(
        system="s",
        threads=2,
        exe_sha256="h",
        binary_sha256="m",
        libraries={"libfebioxml.so": "f"},
        files={"solve.xplt": "a", "solve.log": "b", "console.txt": "c"},
        returncode=1,
        linear_solver="pardiso",
        **visible["settings"](4),
    )
    tag = visible["TAG"]
    compare = visible["same_build"]
    compare(a, dict(a, files=dict(a["files"], **{"solve.log": "new"})), b"a", tag + b"a" + tag, 4)
    for data in (
        dict(threads=3),
        dict(visibility_header_sha256="missing"),
        dict(libraries={"libfebioxml.so": "v"}),
        dict(trace_patch_sha256="extra"),
        dict(timeout=True),
        dict(returncode=0),
    ):
        with pytest.raises(ValueError):
            compare(a, dict(a, **data), b"a", tag + b"a" + tag, 4)
    with pytest.raises(ValueError):
        compare(a, a, b"a", tag + b"a" + tag, 16)
    for xml in (tag + b"b" + tag, b"a" + tag, tag * 3 + b"a"):
        with pytest.raises(ValueError, match="XML"):
            compare(a, a, b"a", xml, 4)


def test_common_prefix_does_not_skip_a_retry(visible):
    x = np.arange(5.0)
    y = np.array([0.0, 1.0, 2.0, 2.5, 4.0])
    count = visible["common_steps"]
    assert count(x, y, 1) == 3
    with pytest.raises(ValueError, match="共通"):
        count(x, y, 2)
    with pytest.raises(ValueError, match="時刻"):
        count(x, np.array([0.0, 1.0, 1.0, 2.0]), 1)


def test_rejected_element_is_traced_to_the_input(visible):
    mapping = visible["shell_map"](make_pip(PipCase(level=2, closed_bone=True)))
    assert mapping[15542] == ("band_radial", 0, 181)
    log = """ fs_closed_bone interface 1 verified 4038 triangles
 fs_closed_bone interface 2 verified 2450 triangles
=== beginning time step 1 : 1 ===
 fs_closed_bone interface 1 screened 1 projections
--- converged at time : 1
=== beginning time step 2 : 1.5 ===
 fs_closed_bone interface 2 screened 1 projections
 fs_closed_bone interface 2 screened 3 projections
 * Negative jacobian was detected at element 15542 at gauss point 2 *
 * jacobian = -1.e-7 *
 * Negative jacobian detected. *
--- failed to converge at time : 1.5
"""

    def events(s, closed=True):
        return visible["events"](s, closed, mapping, [4038, 2450], [0, 1])

    steps, hits = events(log)
    assert steps[0]["p1_screened"] == 1 and steps[1]["p2_screened"] == 4
    assert not hits[0]["converged"] and hits[0]["tissue"] == "band_radial" and hits[0]["solver_gp"] == 2
    for wrong in (
        log.replace("4038", "4000"),
        log.replace("15542", "99999"),
        log.replace("2 screened", "3 screened"),
        log.replace("Negative jacobian detected.", "2 negative jacobians detected."),
    ):
        with pytest.raises(ValueError):
            events(wrong)
    with pytest.raises(ValueError, match="対照"):
        events(log[log.index("===") :], False)


def test_screened_face_is_active_when_one_point_is_inside(visible):
    point = dict(actual_rule=True, step=3, contact="p2_dorsal", face=319, inside=False, face_load_N=0.0)
    sample = dict(step=3, contact="p2_dorsal", active_faces=0)
    check = visible["check_points"]
    check([sample], [point, dict(point, actual_rule=False, inside=True)])
    on = dict(point, face_load_N=0.01)
    check([dict(sample, active_faces=1)], [on, dict(on, inside=True)])
    with pytest.raises(ValueError, match="内外"):
        check([sample], [on])
    with pytest.raises(ValueError, match="対応"):
        check([dict(sample, active_faces=1)], [])
