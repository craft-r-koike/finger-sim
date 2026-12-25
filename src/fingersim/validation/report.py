"""検証結果の入れ物と、検証項目の登録・実行。

検証項目は :func:`check` で登録した独立な関数。1 項目の失敗や例外が他の項目に波及しないよう、
:func:`run_all` が項目ごとに例外を受け止めて「不合格（例外）」として記録する。
"""

from __future__ import annotations

import contextlib
import math
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import mujoco
import numpy as np

STATUSES = ("pass", "fail", "info")


def jsonable(obj: Any) -> Any:
    """NumPy の値・配列を素の Python 型へ。非有限値は JSON にできないので文字列にする。"""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else str(x)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


@dataclass
class CheckResult:
    """検証 1 項目の結果。"""

    id: str  # "V01" など
    title: str  # 項目名
    status: str  # "pass" | "fail" | "info"
    summary: str  # 主要な実測値を含む 1 行
    details: dict[str, Any] = field(default_factory=dict)  # 実測値（JSON 化できる）
    criterion: str = ""  # 適用した判定基準とその根拠
    duration_s: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "title": self.title, "status": self.status, "summary": self.summary,
            "criterion": self.criterion, "duration_s": round(self.duration_s, 3), "details": jsonable(self.details),
        }


@dataclass
class ValidationReport:
    results: list[CheckResult]
    quick: bool = False
    environment: dict[str, str] = field(default_factory=dict)
    started_utc: str = ""
    duration_s: float = 0.0
    skipped: list[str] = field(default_factory=list)  # quick 指定で実行しなかった項目の id

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.status == "pass")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == "fail")

    @property
    def info(self) -> int:
        return sum(1 for r in self.results if r.status == "info")

    def result(self, check_id: str) -> CheckResult:
        for r in self.results:
            if r.id == check_id:
                return r
        raise KeyError(check_id)

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_utc": self.started_utc, "duration_s": round(self.duration_s, 2), "quick": self.quick,
            "environment": dict(self.environment), "passed": self.passed, "failed": self.failed, "info": self.info,
            "skipped": list(self.skipped), "results": [r.as_dict() for r in self.results],
        }


@dataclass(frozen=True)
class CheckSpec:
    id: str
    title: str
    criterion: str
    func: Callable[[bool], Any]
    slow: bool = False


_REGISTRY: dict[str, CheckSpec] = {}


def check(check_id: str, title: str, criterion: str, *, slow: bool = False):
    """検証項目を登録する。関数は ``quick: bool`` を受け取り :func:`outcome` の結果を返す。"""

    def decorate(func: Callable[[bool], Any]) -> Callable[[bool], Any]:
        if check_id in _REGISTRY:
            raise ValueError(f"duplicate check id {check_id}")
        _REGISTRY[check_id] = CheckSpec(check_id, title, criterion, func, slow)
        return func

    return decorate


def outcome(status: bool | str, summary: str, **details: Any) -> dict[str, Any]:
    """検証関数の戻り値。``status`` は True/False（合否）または "info"。"""
    if isinstance(status, str):
        if status not in STATUSES:
            raise ValueError(f"unknown status {status}")
        st = status
    else:
        st = "pass" if status else "fail"
    return {"status": st, "summary": summary, "details": details}


def registered() -> list[CheckSpec]:
    return list(_REGISTRY.values())


@contextlib.contextmanager
def capture_mujoco_warnings():
    """MuJoCo の警告を一時的にリストへ集める。

    既定では MuJoCo は警告をカレントディレクトリの MUJOCO_LOG.TXT に追記する。検証では意図的に
    発散させる項目があるので、作業ディレクトリを汚さないよう実行中だけ横取りする。
    """
    messages: list[str] = []
    previous = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(lambda msg: messages.append(str(msg)))
    try:
        yield messages
    finally:
        mujoco.set_mju_user_warning(previous)


def collect_environment(attempts: int = 4) -> dict[str, str]:
    """実行環境の版情報。

    Windows の Python 3.12 では ``platform.platform()`` が WMI に問い合わせ、負荷の高いマシンでは
    時間切れになって例外（OSError / KeyError）を出すことがある。現在の ``environment_info()`` はこの例外を
    自分で受けて "unknown" を返すが、以前は例外をそのまま外へ出していた。その頃の備えとして、ここでも
    何度か試し、全て失敗したら問い合わせなしで分かる範囲の情報に切り替えて、その旨を ``note`` に残す。
    """
    from ..sim.recorder import environment_info

    error = ""
    for _ in range(attempts):
        try:
            return dict(environment_info())
        except Exception as exc:  # noqa: BLE001  （標準ライブラリ内の失敗。種類を限定できない）
            error = repr(exc)
            time.sleep(0.5)
    import sys

    from .. import __version__

    return {
        "fingersim": __version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "platform": sys.platform, "machine": "",
        "note": f"environment_info() が {attempts} 回失敗したため簡易情報で代用: {error}",
    }


def run_check(spec: CheckSpec, quick: bool) -> CheckResult:
    t0 = time.perf_counter()
    try:
        with capture_mujoco_warnings() as warnings:
            out = spec.func(quick)
        details = dict(out["details"])
        if warnings:
            details["mujoco_warnings"] = warnings[:5]
        result = CheckResult(spec.id, spec.title, out["status"], out["summary"], details, spec.criterion)
    except Exception as exc:  # 例外は「不合格」として記録し、他の項目は続行する
        tb = traceback.format_exc()
        tail = tb.strip().splitlines()[-1]
        result = CheckResult(
            spec.id, spec.title, "fail", f"例外で中断: {tail}",
            {"exception": repr(exc), "traceback_tail": tb.strip().splitlines()[-12:]}, spec.criterion,
        )
    result.duration_s = time.perf_counter() - t0
    return result


def run_all(quick: bool = False, *, only: Iterable[str] | None = None,
            progress: Callable[[CheckResult], None] | None = None) -> ValidationReport:
    """登録済みの検証を id 順に実行する。

    quick=True では ``slow`` と印を付けた項目を省き、残りも短い設定で走らせる。
    ``only`` に id を渡すとその項目だけを（slow でも）実行する。
    """
    wanted = None if only is None else set(only)
    if wanted is not None:
        unknown = wanted - set(_REGISTRY)
        if unknown:
            raise KeyError(f"unknown check id(s): {', '.join(sorted(unknown))}")
    t0 = time.perf_counter()
    report = ValidationReport(
        results=[], quick=quick, environment=collect_environment(),
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    for spec in sorted(_REGISTRY.values(), key=lambda s: s.id):
        if wanted is not None:
            if spec.id not in wanted:
                continue
        elif quick and spec.slow:
            report.skipped.append(spec.id)
            continue
        result = run_check(spec, quick)
        report.results.append(result)
        if progress is not None:
            progress(result)
    report.duration_s = time.perf_counter() - t0
    return report
