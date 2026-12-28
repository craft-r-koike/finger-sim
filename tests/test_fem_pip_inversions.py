"""独立再計算の設定、負のヤコビアンの詳細と同一の保存場を検査する。"""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import worker

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools" / "check-pip-inversions.py"))


def message(n):
    return f" * Negative jacobian was detected at element {n} at gauss point 2    *\n * jacobian = -9.44e-12   *\n"


def attempt(n, t, count=0, details=True):
    log = f"===== beginning time step {n} : {t} =====\n"
    if details:
        log += "".join(message(i + 1) for i in range(count))
    if count:
        log += f" * {str(count) + ' negative jacobians' if count > 1 else 'Negative jacobian'} detected.     *\n"
    return log + f"------- {'failed to converge' if count else 'converged'} at time : {t}\n"


def test_event_history_retry_and_final():
    a = api["attempts"](attempt(1, 1) + attempt(2, 2, 2) + attempt(2, 1.5) + attempt(3, 2, 1), True)
    assert a[1] == (2, 2, False, 2, [(1, 2, -9.44e-12), (2, 2, -9.44e-12)])
    assert a[3][:4] == (3, 2, False, 1)
    deck = SimpleNamespace(
        case=SimpleNamespace(times=[0, 1, 2], angles=[0, 1, 3]),
        xml=lambda: (
            '<febio_spec><Mesh><Elements type="hex8" name="example"><elem id="1">1,2,5,4,7,8,11,10</elem><elem id="2">2,3,6,5,8,9,12,11</elem></Elements></Mesh></febio_spec>'
        ),
        deformable={"example": SimpleNamespace(nodes=np.arange(1, 13).reshape(2, 2, 3))},
    )
    hits = list(api["events"](deck, a))
    assert [(r["previous_deg"], r["target_deg"], r["column"]) for r in hits] == [(1, 3, 0), (1, 3, 1), (2, 3, 0)]
    with pytest.raises(ValueError, match="数・積分点"):
        api["attempts"](attempt(1, 1, 1, False), True)
    with pytest.raises(ValueError, match="数・積分点"):
        api["attempts"](attempt(1, 1, 1).replace("-9.44", "9.44"), True)
    with pytest.raises(ValueError, match="停止試験"):
        api["attempts"](attempt(1, 1, 2) + attempt(1, 0.5), True)
    with pytest.raises(ValueError, match="開始"):
        api["attempts"](attempt(1, 1, 1).replace("at time : 1", "at time : 2"), True)


def test_changed_equilibrium_or_settings_are_not_replay():
    stats = dict(
        threads=2,
        binary_sha256="bin",
        exe_sha256="exe",
        libraries={},
        linear_solver="pardiso",
        returncode=1,
        files={"solve.xplt": "x"},
    )
    trial = SimpleNamespace(row=dict(input_sha256="deck", last_geometry={}))
    base = trial, stats, api["attempts"](attempt(1, 1, 1, False)), np.array([0.0]), {"value": np.ones(1)}
    rerun = trial, stats, api["attempts"](attempt(1, 1, 1), True), *base[3:]
    assert api["match"](base, rerun)["same_xplt"]
    varied = (trial, stats, api["attempts"](attempt(1, 1, 2), True), *base[3:])
    with pytest.raises(ValueError, match="増分履歴"):
        api["match"](base, varied, independent=True)
    diagnostic = api["discrepancy"](base, varied)
    assert diagnostic["diagnostic_only"] and not diagnostic["counts_match"]
    assert diagnostic["differences"] == [dict(attempt=1, index=1, time=1, converged=False, original=1, diagnostic=2)]
    with pytest.raises(ValueError, match="増分履歴"):
        api["discrepancy"](base, (trial, stats, api["attempts"](attempt(1, 0.5, 2), True), *base[3:]))
    with pytest.raises(ValueError, match="保存場"):
        api["match"](base, (*rerun[:4], {"value": np.array([1 + 1e-12])}))
    with pytest.raises(ValueError, match="実行条件"):
        api["match"](base, (trial, dict(stats, threads=3), *rerun[2:]))


@pytest.mark.parametrize("extra", [True, False])
def test_worker_config_applies_only_in_diagnostic_run(monkeypatch, tmp_path, extra):
    import sys

    (tmp_path / "input").mkdir()
    (tmp_path / "input/model.feb").write_bytes(b"<model/>")
    (tmp_path / "case.json").write_text(json.dumps({"input_sha256": worker.digest(tmp_path / "input/model.feb")}))

    def run(command, **kwargs):
        assert ("-config" in command) == extra
        if extra:
            assert (kwargs["cwd"] / command[-1]).read_bytes() == worker.JACOBIAN_LOG
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(worker.platform, "platform", lambda: "test")
    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.run_one(tmp_path, sys.executable, 2, 10, log_inversions=extra)
    assert ("jacobian_log_config_sha256" in json.loads((tmp_path / "worker.json").read_text())) == extra


def test_event_match_is_per_attempt_and_keeps_multiplicities():
    rows = [dict(attempt=1, tissue="a", element=1, gauss=2), dict(attempt=1, tissue="a", element=2, gauss=3)]
    compare = api["event_agreement"]
    assert all(col["exact"] for col in compare(rows, rows[::-1]).values())
    change = compare(rows, [rows[1], rows[1]])
    assert change["tissue"]["exact"] and change["gauss"]["common"] == 1
    assert not change["element"]["exact"]
    assert compare(rows, [dict(rows[1], attempt=2)])["tissue"]["common"] == 0
    assert compare(rows, [rows[0], dict(rows[1], gauss=1)])["element"]["exact"]


def test_trial_points_are_separate_from_counts_only_in_traces():
    log = attempt(1, 1, 2).replace(message(1), message(5) + message(1))
    with pytest.raises(ValueError, match="数・積分点"):
        api["attempts"](log, True)
    row = api["attempts"](log, True, trial_points=True)[0]
    assert row[3] == 2 and len(row[4]) == 3
    for text in (log.replace(message(1), "").replace(message(2), ""), log.replace("gauss point 2", "gauss point ?")):
        with pytest.raises(ValueError, match="欠測"):
            api["attempts"](text, True, trial_points=True)
