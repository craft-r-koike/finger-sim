"""物理検証スイート。

    from fingersim.validation import run_all
    report = run_all(quick=True)

各検証項目は独立な関数で、モジュールを読み込んだ時点で登録される。期待値は解析解か
:mod:`fingersim.validation.reference`（MuJoCo を使わない独立計算）から作る。
項目の一覧と判定基準・実測値は docs/validation.md を参照。
"""

from __future__ import annotations

from . import checks, checks_behavior, checks_robustness  # noqa: F401  （読み込むと検証項目が登録される）
from .report import CheckResult, ValidationReport, registered, run_all

__all__ = ["CheckResult", "ValidationReport", "check_ids", "registered", "run_all"]


def check_ids(*, quick: bool | None = None) -> list[str]:
    """登録済みの検証項目の id。quick=True なら quick 実行に含まれるものだけ、False なら slow のものだけ。"""
    specs = sorted(registered(), key=lambda s: s.id)
    if quick is None:
        return [s.id for s in specs]
    return [s.id for s in specs if s.slow != quick]
