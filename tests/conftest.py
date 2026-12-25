"""テスト共通のフィクスチャ（特定のテストファイルに依存しない汎用のものだけを置く）。

* ``isolated_cwd``       … 作業ディレクトリを一時ディレクトリへ移す。MuJoCo は警告（NaN 検出など）を
                            カレントディレクトリの ``MUJOCO_LOG.TXT`` に追記するので、わざと発散させる
                            テストはこれを使ってリポジトリを汚さないようにする。
* ``json_strict``        … ``json.dumps(..., allow_nan=False)`` で往復させる関数。NaN / Infinity を
                            含む値はブラウザが解釈できないので、配信データの検査に使う。
* ``engine_fingerprint`` … エンジンの「外から見える状態」をまとめて取る関数。コマンドが拒否された
                            ときに何も変わっていないことを前後比較で確かめるのに使う。
* ``rng``                … 種を固定した乱数生成器（テストの再現性のため）。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """作業ディレクトリをテスト専用の一時ディレクトリにする（MUJOCO_LOG.TXT などの置き場）。"""
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def json_strict() -> Callable[[Any], Any]:
    """厳密な JSON（NaN / Infinity を許さない）に直列化して読み戻す関数を返す。"""

    def roundtrip(obj: Any) -> Any:
        return json.loads(json.dumps(obj, allow_nan=False, ensure_ascii=False))

    return roundtrip


@pytest.fixture
def engine_fingerprint() -> Callable[[Any], dict[str, Any]]:
    """エンジンの状態の指紋（積分状態・シナリオ・エポックなど）を返す関数。

    2 つの指紋が等しければ、その間にエンジンの状態は変わっていない。
    積分状態はビット単位で比べる（NaN を含んでいても比較できるようにバイト列にする）。
    """

    def fingerprint(engine: Any) -> dict[str, Any]:
        model = engine.model
        return {
            "state": engine.state_vector().tobytes(),
            "scenario": engine.scenario.model_dump(mode="json"),
            "epoch": engine.epoch,
            "step_count": engine.step_count,
            "time": engine.time,
            "halted": engine.halted,
            "model_hash": engine.built.model_hash,
            "tendon_stiffness": model.tendon_stiffness.tobytes(),
            "tendon_damping": model.tendon_damping.tobytes(),
            "tendon_lengthspring": model.tendon_lengthspring.tobytes(),
            "eq_data": model.eq_data.tobytes(),
            "eq_active": engine.data.eq_active.tobytes(),
            "n_events": len(engine.events),
        }

    return fingerprint


@pytest.fixture
def rng() -> np.random.Generator:
    """種を固定した乱数生成器。"""
    return np.random.default_rng(20261224)
