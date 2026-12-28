"""同じ境界運動を与えた履歴について力の伝達と接触候補の交代を分ける。"""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fingersim.fem import worker

api = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/check-pip-rim-reaction.py"))


def test_reaction_exchange_preserves_force_and_checks_every_constraint():
    x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    model = SimpleNamespace(
        X=x,
        cut=np.array([2]),
        bottom=np.array([2]),
        evaluate=lambda x, tangent: SimpleNamespace(
            free=np.arange(3), residual=np.array([[1.0, 0, 0], [-1.0, 0, 0], [0.0, 0, 0]]).ravel()
        ),
    )

    def forces(x, mu):
        first, second = np.zeros_like(x), np.zeros_like(x)
        first[0, 0], second[1, 0] = -mu.sum(), mu.sum()
        return first, second

    h = SimpleNamespace(
        ids=np.array([[0, 1], [0, 1]]),
        split=1,
        resultants=forces,
        eligible=lambda x: np.ones(2, bool),
        gaps=lambda x: np.zeros(2),
        selected_gradients=lambda x, ix: np.tile([[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]], (len(ix), 1, 1)),
        station_loads=lambda x, a: [],
        locked=lambda x, a: [],
    )
    a, b = np.eye(2)
    z, _, _ = api["inspect"](model, h, (x, a), (x, b))
    assert z["switched"] == 2 and z["multiplier_max_N"] == 1.0
    assert z["nodal_delta_N"] == z["resultant_delta_N"] == z["moment_delta_N_mm"] == 0.0
    assert all(t["movable"]["nullity"] == 1 and t["cross"]["accepted"] for t in z["endpoints"])
    y = x.copy()
    y[1, 0] = 1.00001
    h.locked = lambda w, p: [1] if w[1, 0] == 1 and p[1] != 0 else []
    z, _, _ = api["inspect"](model, h, (x, a), (y, b))
    assert not z["endpoints"][0]["cross"]["accepted"] and z["endpoints"][1]["cross"]["accepted"]
    y[2, 1] += 1e-11
    with pytest.raises(ValueError, match="端面"):
        api["inspect"](model, h, (x, a), (y, b))


def test_partial_paths_require_matching_steps_and_contact_parameters(tmp_path):
    cfg = dict(begin="turn", material="plain", bonded_columns=2)
    path = tmp_path / "input.json"
    path.write_text(json.dumps(dict(cfg, begin="zero")))
    stamp = tmp_path / "step-000.json"
    step = dict(step=0, previous=worker.digest(path), sha256="file")
    stamp.write_text(json.dumps(step))

    def check(rows, config=cfg):
        return api["pairing"](tmp_path, config, SimpleNamespace(times=range(3)), 1, rows)

    assert check([0]) == {"0": "file"}
    with pytest.raises(ValueError, match="未計算"):
        check([1])
    with pytest.raises(ValueError, match="接触候補"):
        check([0], dict(cfg, bonded_columns=1))
    follow = tmp_path / "step-001.json"
    new = dict(step=1, sha256="next", previous=worker.digest(stamp), prediction="2")
    follow.write_text(json.dumps(new))
    assert check([1]) == {"1": "next"}
    follow.write_text(json.dumps(dict(new, prediction="secant")))
    with pytest.raises(ValueError, match="予測"):
        check([1])
    stamp.write_text(json.dumps(dict(step, previous="changed")))
    with pytest.raises(ValueError, match="保存順序"):
        check([0])
