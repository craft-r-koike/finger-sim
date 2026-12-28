"""停止の記録と構成則からの再計算。未収束状態を受理しない。"""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import worker
from fingersim.fem.pip.constitutive import response

tool = Path(__file__).resolve().parents[1] / "tools"
api = runpy.run_path(str(tool / "check-pip-stop.py"))


def test_read_only_terminated_snapshot():
    parse = api["parse"]
    gp = "FS_GP 2 8 1 1 0 0 0 1 0 0 0 1 0 0 0 0 0 0"
    text = f"other output\nFS_STOP 1.01 nan 0.9 0.25\nFS_DOF 43 5 1 -nan 0\n{gp}\nFS_END 1\n"
    head, nodes, points = parse(text)
    assert head[0] == 1.01 and np.isnan(head[1]) and nodes[43][:2] == (5, 1)
    assert np.isnan(nodes[43][2]) and points[2, 8][0] == 1
    for broken in (
        text.replace("nan", "1"),
        text + text,
        text.replace("-nan", "0"),
        text.replace(gp, gp + "\n" + gp),
        text.replace("FS_END 1", "FS_END 0"),
        text.replace(gp, ""),
        text.replace("FS_GP 2 8", "FS_GP 2 9"),
    ):
        with pytest.raises(ValueError):
            parse(broken)


def test_fiber_overflow_distinct_from_nonpositive_determinant_and_stress():
    direction = np.array([[1.0, 0.0, 0.0]])
    F = np.tile(np.eye(3), (1, 8, 1, 1))
    F[0, 0, 0, 0] = 1.05
    law = (6.0, 0.30, 144.0)
    stress, _ = response(F, direction, *law)
    data = np.concatenate([np.linalg.det(F)[:, :, None], F.reshape(1, 8, 9), stress[:, :, *np.triu_indices(3)]], 2)
    stats = api["statistics"]
    assert stats(data, direction, law)[0]["finite_verified"] == 8
    data[0, 1, [0, 1]] = 4.0
    data[0, 1, 10] = np.inf
    data[0, 2, [0, 1]] = -1.0
    info, stretch, exponent, bad, invalid, overflow, geom = stats(data, direction, law)
    assert info["finite_verified"] == 6
    assert bad[0, 1] and overflow[0, 1] and invalid[0, 1] and stretch[0, 1] == 4 and exponent[0, 1] == 15**3
    assert geom[0, 2] and not geom[0, 1] and not overflow[0, 2]
    data[0, 7, 0] = 2
    with pytest.raises(ValueError, match="体積比"):
        stats(data, direction, law)
    data[0, 7, 0] = 1
    data[0, 7, 10] = 1.0
    with pytest.raises(ValueError, match="応力"):
        stats(data, direction, law)


def test_diagnostic_binaries_differ_only_by_instrumentation():
    trial = SimpleNamespace(row={"input_sha256": "x"})
    a = dict(
        exe_sha256="exe",
        binary_sha256="bin",
        linear_solver="pardiso",
        returncode=1,
        threads=2,
        contact_patch_sha256="c",
        quadrature_patch_sha256="q",
        lattice_patch_sha256="l",
        section_patch_sha256="s",
        section_header_sha256="h",
        libraries={"libfebiomech.so": "a", "libx.so": "x"},
        files={},
    )
    b = dict(
        a,
        trace_patch_sha256=worker.digest(tool / "febio-4.13-trace.patch"),
        libraries={"libfebiomech.so": "b", "libx.so": "x"},
    )
    source = (trial, a, [(1, 1, False, 4)], np.array([0]), {"d": np.array([1])})
    probe = (trial, b, [(1, 1, False, 2)], np.array([0]), {"d": np.array([2])})
    result = api["provenance"](source, probe)
    assert result["diagnostic_only"] and result["differing_attempts"] == [1] and result["maximum_differences"]["d"] == 1
    b["libraries"]["libx.so"] = "z"
    with pytest.raises(ValueError, match="不一致"):
        api["provenance"](source, probe)


def test_split_nonfinite_retries_by_attempt():
    record = "FS_STOP 1.0100001 nan 2 1\nFS_GP 2 8 1 1 0 0 0 1 0 0 0 1 0 0 0 0 0 0\nFS_END 1\n"
    text = (
        "===== beginning time step 5 : 1.01 =====\n"
        + record
        + "===== beginning time step 5 : 1.005 =====\n"
        + record.replace("1.0100001", "1.005")
    )
    steps = [(5, 1.01, False, 0), (5, 1.005, False, 0)]

    def capture(text, steps=steps):
        return [i for i, *_ in api["snapshots"](text, steps)]

    assert capture(text) == [1, 2]
    assert capture(text.replace(record, "")) == [2]
    for broken in (
        text + record,
        text.replace("1.005 =====", "1.01 ====="),
        text.split("FS_STOP 1.005")[0],
        record + text,
    ):
        with pytest.raises(ValueError):
            capture(broken)
    with pytest.raises(ValueError):
        capture(text, [(5, 1.01, True, 0), steps[1]])


def test_true_stress_is_finite_despite_unscaled_product_overflow():
    # exp(705) は表せても、体積比で除す前の応力は表せない。
    a = np.sqrt(1 + 705 ** (1 / 3))
    F = np.diag([a, 2.0, 2.0])
    direction = np.array([[1.0, 0, 0]])
    law = (0.5, 0.3, 0.7)
    J = np.linalg.det(F)
    exact = np.exp(705.0) * (2 * law[2] * (a * a - 1) ** 2 * a * a / J)
    sigma, _ = response(F[None, None], direction, *law[:2], 0)
    sigma[0, 0, 0, 0] += exact
    row = np.r_[J, F.ravel(), sigma[0, 0][np.triu_indices(3)]]
    data = np.tile(row, (1, 8, 1))
    checks = api["statistics"](data, direction, law)[0]
    assert checks["division_first_recovered"] == checks["finite_verified"] == 8
