"""物理検証スイート（fingersim.validation）のテスト。

``run_all(quick=True)`` をモジュールで 1 回だけ実行し、検証項目ごとに 1 つのテストで
「不合格でないこと」を確かめる。判定基準そのものは各検証項目の中にある（docs/validation.md 参照）。

中核コードの不具合を再現する項目が見つかったら、検証を弱めずに ``KNOWN_DEFECTS`` に登録して
``xfail(strict=True)`` で残す。不具合が直るとそのテストは「予期しない合格」で失敗するので、そのとき登録を外す
（V19 はこの手順で登録され、2026-12-24 に中核コード側で直ったので外した）。現在、登録されている項目は無い。
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable

import mujoco
import numpy as np
import pytest

import fingersim.validation as validation
from fingersim.cli import main as cli_main
from fingersim.model.build import build_model
from fingersim.model.scenario import Scenario
from fingersim.validation import CheckResult, ValidationReport, check_ids, run_all
from fingersim.validation.reference import PathError, ReferenceModel
from fingersim.validation.report import CheckSpec, capture_mujoco_warnings, jsonable, outcome, run_check

QUICK_IDS = check_ids(quick=True)
SLOW_IDS = check_ids(quick=False)

#: 中核コードの不具合を再現している検証項目 -> 理由（詳細は docs/validation.md の 4 章）。現在は無い
KNOWN_DEFECTS: dict[str, str] = {}

#: 既知の不具合ごとの「別の理由で不合格になっていないか」の確認（必ず KNOWN_DEFECTS と同じキーで登録する）。
#: CheckResult を受け取り、既知の不具合による不合格なら None、別の理由（例外、時間切れなど）ならその説明を返す。
#: xfail が無関係な故障まで「予期した失敗」として隠さないようにするためのもの。
OTHER_CAUSE: dict[str, Callable[[CheckResult], str | None]] = {}


def _params(ids: list[str]) -> list:
    out = []
    for check_id in ids:
        # raises=AssertionError: 「不合格である」という表明の失敗だけを既知の不具合として扱う。
        # それ以外の例外（下の _assert_not_failed が出す pytest.fail を含む）は、ふつうの失敗として報告される。
        marks = ([pytest.mark.xfail(strict=True, raises=AssertionError, reason=KNOWN_DEFECTS[check_id])]
                 if check_id in KNOWN_DEFECTS else [])
        out.append(pytest.param(check_id, marks=marks, id=check_id))
    return out


def _assert_not_failed(result: CheckResult) -> None:
    if result.status == "fail" and result.id in KNOWN_DEFECTS:
        other = OTHER_CAUSE[result.id](result)
        if other is not None:
            pytest.fail(f"{result.id} が既知の不具合とは別の理由で不合格: {other}", pytrace=False)
    assert result.status != "fail", f"{result.id} {result.title}: {result.summary}"


@pytest.fixture(scope="module")
def report(tmp_path_factory: pytest.TempPathFactory) -> ValidationReport:
    """検証スイート（quick）を 1 回だけ実行する。壁時計の速さは判定に使わない。"""
    # 発散させる項目があるので、万一 MuJoCo がログを書いてもリポジトリを汚さない場所で実行する
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("validation"))
        return run_all(quick=True)


# ------------------------------------------------------------------ 検証項目ごとの合否
@pytest.mark.parametrize("check_id", _params(QUICK_IDS))
def test_check(report: ValidationReport, check_id: str):
    _assert_not_failed(report.result(check_id))


@pytest.mark.slow
@pytest.mark.parametrize("check_id", _params(SLOW_IDS))
def test_slow_check(check_id: str, isolated_cwd):
    slow_report = run_all(quick=False, only=[check_id])
    _assert_not_failed(slow_report.result(check_id))


def test_known_defect_marks_do_not_hide_other_failures(monkeypatch):
    """xfail の印が、既知の不具合とは別の故障（例外など）まで「予期した失敗」にしないこと。"""
    assert set(OTHER_CAUSE) == set(KNOWN_DEFECTS)
    assert all(mark.kwargs.get("strict") and mark.kwargs.get("raises") is AssertionError
               for param in _params(sorted(KNOWN_DEFECTS)) for mark in param.marks)

    def other_cause(result: CheckResult) -> str | None:
        return f"例外: {result.details['exception']}" if "exception" in result.details else None

    monkeypatch.setitem(KNOWN_DEFECTS, "V98", "仮の不具合")
    monkeypatch.setitem(OTHER_CAUSE, "V98", other_cause)
    (param,) = _params(["V98"])
    (mark,) = param.marks
    assert mark.name == "xfail" and mark.kwargs["strict"] is True and mark.kwargs["raises"] is AssertionError

    known = CheckResult("V98", "t", "fail", "s", {"mismatches": 2}, "c")
    with pytest.raises(AssertionError):  # 既知の不具合そのもの: xfail が受け止める種類の失敗
        _assert_not_failed(known)
    crashed = CheckResult("V98", "t", "fail", "s", {"exception": "TimeoutError('x')", "traceback_tail": []}, "c")
    with pytest.raises(pytest.fail.Exception) as caught:  # AssertionError ではないので xfail に隠れない
        _assert_not_failed(crashed)
    assert not isinstance(caught.value, AssertionError)
    _assert_not_failed(CheckResult("V98", "t", "pass", "s", {}, "c"))  # 合格なら何も起きない（xfail 側が XPASS で失敗させる）
    with pytest.raises(AssertionError):  # 登録の無い項目の不合格は、そのまま失敗
        _assert_not_failed(CheckResult("V97", "t", "fail", "s", {"exception": "x"}, "c"))


# ------------------------------------------------------------------ 報告の形式（CLI との契約）
def test_all_specified_checks_are_registered():
    ids = check_ids()
    assert ids == sorted(ids) and len(ids) == len(set(ids))
    assert all(re.fullmatch(r"V\d\d", i) for i in ids)
    assert {f"V{k:02d}" for k in range(1, 16)} <= set(ids)  # 仕様で求められた V01〜V15
    assert set(QUICK_IDS) | set(SLOW_IDS) == set(ids) and not set(QUICK_IDS) & set(SLOW_IDS)
    assert set(KNOWN_DEFECTS) <= set(ids)


def test_quick_report_runs_every_quick_check_once(report: ValidationReport):
    assert [r.id for r in report.results] == QUICK_IDS
    assert report.skipped == SLOW_IDS
    assert report.quick is True


def test_result_fields(report: ValidationReport):
    for r in report.results:
        assert isinstance(r, CheckResult)
        assert r.status in {"pass", "fail", "info"}
        assert r.title and r.summary and r.criterion
        assert "\n" not in r.summary  # CLI は 1 行で表示する
        assert isinstance(r.details, dict)
    assert report.passed + report.failed + report.info == len(report.results)
    assert report.passed == sum(r.status == "pass" for r in report.results)


def test_info_is_used_only_where_there_is_no_criterion(report: ValidationReport):
    info = {r.id for r in report.results if r.status == "info"}
    assert info == {"V15", "V21", "V22"}  # 実行速度と、文献値との比較（閾値を置かない項目）


def test_only_known_defects_fail(report: ValidationReport):
    """既知の不具合以外に不合格が無いこと（不合格の内容を 1 か所で読めるようにしておく）。"""
    failed = {r.id: r.summary for r in report.results if r.status == "fail"}
    unexpected = {k: v for k, v in failed.items() if k not in KNOWN_DEFECTS}
    assert not unexpected, unexpected


def test_report_is_json_serialisable(report: ValidationReport):
    data = report.as_dict()
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)  # NaN / Infinity を含まない
    back = json.loads(text)
    assert back["passed"] == report.passed and back["failed"] == report.failed and back["info"] == report.info
    assert [r["id"] for r in back["results"]] == QUICK_IDS
    assert back["environment"]["mujoco"] == mujoco.__version__
    assert {"fingersim", "numpy", "python", "platform"} <= set(back["environment"])
    assert all(set(r) >= {"id", "title", "status", "summary", "criterion", "details"} for r in back["results"])


def test_cli_validate_prints_every_check_and_sets_exit_code(report, monkeypatch, capsys, tmp_path):
    calls = []

    def fake_run_all(quick: bool = False):
        calls.append(quick)
        return report

    monkeypatch.setattr(validation, "run_all", fake_run_all)  # スイートを二度走らせない
    out_file = tmp_path / "report.json"
    code = cli_main(["validate", "--quick", "--json", str(out_file)])
    printed = capsys.readouterr().out
    assert calls == [True]
    assert code == (0 if report.failed == 0 else 1)
    for r in report.results:
        mark = {"pass": "PASS", "fail": "FAIL", "info": "INFO"}[r.status]
        assert any(line.startswith(f"[{mark}] {r.id}") and r.title in line for line in printed.splitlines())
    assert f"{report.passed} passed, {report.failed} failed, {report.info} informational" in printed
    assert json.loads(out_file.read_text(encoding="utf-8"))["passed"] == report.passed


# ------------------------------------------------------------------ 実行の仕組み
def test_exception_in_a_check_is_reported_as_failure():
    def broken(quick: bool):
        raise RuntimeError("意図的な失敗")

    result = run_check(CheckSpec("V99", "壊れた検証", "なし", broken), quick=True)
    assert result.status == "fail"
    assert "RuntimeError" in result.summary and "意図的な失敗" in result.summary
    assert any("RuntimeError" in line for line in result.details["traceback_tail"])
    json.dumps(result.as_dict(), allow_nan=False)


def test_outcome_and_jsonable():
    assert outcome(True, "x")["status"] == "pass"
    assert outcome(False, "x")["status"] == "fail"
    assert outcome("info", "x", value=1)["details"] == {"value": 1}
    with pytest.raises(ValueError):
        outcome("maybe", "x")
    data = jsonable({"a": np.float64(1.5), "b": np.arange(3), "c": (np.bool_(True), float("nan")), 3: np.int32(7)})
    assert data == {"a": 1.5, "b": [0, 1, 2], "c": [True, "nan"], "3": 7}
    json.dumps(data, allow_nan=False)


def test_run_all_only_and_unknown_id():
    picked = run_all(quick=True, only=["V02"])
    assert [r.id for r in picked.results] == ["V02"] and picked.results[0].status == "pass"
    with pytest.raises(KeyError):
        run_all(only=["V00"])


def test_mujoco_warnings_are_captured_and_handler_restored(isolated_cwd):
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><joint/><geom size='0.1'/></body></worldbody></mujoco>")
    data = mujoco.MjData(model)
    before = mujoco.get_mju_user_warning()
    with capture_mujoco_warnings() as messages:
        data.qpos[0] = math.nan  # MuJoCo に「不正な値」の警告を出させる
        mujoco.mj_step(model, data)
    assert len(messages) == 1 and "QPOS" in messages[0]
    assert mujoco.get_mju_user_warning() is before
    assert not (isolated_cwd / "MUJOCO_LOG.TXT").exists()


# ------------------------------------------------------------------ 参照モデル（検証の物差し）自体の確認
@pytest.fixture(scope="module")
def full_reference() -> tuple[ReferenceModel, mujoco.MjModel]:
    built = build_model(Scenario.from_preset("full"))
    return ReferenceModel(built), built.model


def test_reference_cable_tension_law():
    law = ReferenceModel.cable_tension
    assert law(-1.0e-3, 1.0e4, 5.0, 3.0) == 0.0  # たるんでいれば、速度によらず 0
    assert law(1.0e-3, 1.0e4, 5.0, 0.0) == pytest.approx(10.0)  # 静止なら k·Δ
    s, d = 10.0, 5.0 * 0.4
    assert law(1.0e-3, 1.0e4, 5.0, 0.4) == pytest.approx(s * (1 + 2 * d / math.hypot(2 * s, d)))  # 伸びる向き
    assert law(1.0e-3, 1.0e4, 5.0, -0.4) == pytest.approx(s * (1 - d / math.hypot(s, d)))  # 縮む向き
    assert 0.0 <= law(1.0e-3, 1.0e4, 5.0, -1.0e9) < 1.0e-6  # 引くだけ: どれだけ速く縮んでも張力は負にならない
    assert law(1.0e-3, 1.0e4, 5.0, 1.0e9) == pytest.approx(3 * s, rel=1e-6)  # 減衰の上乗せはばね分の 2 倍まで


def test_reference_matches_mujoco_kinematics(full_reference, rng):
    ref, model = full_reference
    data = mujoco.MjData(model)
    for _ in range(5):
        q = np.zeros(ref.nv)
        q[:3] = rng.uniform(-math.pi, math.pi, 3)
        for name, info in ref.nodes.items():
            q[ref.node_slide[name]] = rng.uniform(info.lo, info.hi) - info.x0
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        assert np.abs(ref.lengths(q) - data.ten_length).max() < 1e-12


def test_reference_rejects_fairlead_inside_drum(full_reference):
    ref, _ = full_reference
    q = np.zeros(ref.nv)
    q[ref.node_slide["T"]] = ref.bone_length["mp"] - ref.nodes["T"].x0  # 結節点 T を DIP 背側ドラムの真上まで押し込む
    with pytest.raises(PathError):
        ref.lengths(q)


def test_reference_mass_matrix_matches_mujoco(full_reference, rng):
    """V20 の予測に使う質量行列（参照モデルの運動エネルギーから組み立てる）が、MuJoCo のものと一致する。"""
    ref, model = full_reference
    data = mujoco.MjData(model)
    for _ in range(3):
        q = np.zeros(ref.nv)
        q[:3] = rng.uniform(-math.pi, math.pi, 3)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        full = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, full)
        mass = ref.mass_matrix(q)
        assert np.allclose(mass, mass.T, rtol=0.0, atol=0.0)
        assert np.abs(mass - full).max() < 1.0e-12 * np.abs(full).max()


def test_bisection_measures_a_known_jump_and_nothing_on_a_continuous_path(report: ValidationReport):
    """V04 (e) の物差し（_bisect_jump）自体の確認。1 回転ごとに腱長が跳ぶ巻き付けモデルで、跳びをまたぐ区間では
    掃引で分かっている大きさを返し、連続な区間では 0 を返す。"""
    from fingersim.validation import checks

    control = report.result("V04").details["positive_control"]
    model = mujoco.MjModel.from_xml_string(checks.JUMP_CONTROL_XML)
    at = math.radians(control["sweep_jump_angles_deg"][0])  # 掃引（0.25° 刻み）で、この角度から次の点までの間に跳んだ
    step = math.radians(0.25)
    jump, where, _ = checks._bisect_jump(model, np.array([at]), np.array([at + step]), 0)
    # 掃引の値は「腱長の増分 − J·dq（台形則）」なので、跳びの前後でのアームの変化の分だけ違う（0.1 % 程度）
    assert abs(jump) * 1e3 == pytest.approx(control["jump_mm"], rel=5e-3)
    assert at < where[0] < at + step
    quiet, _, _ = checks._bisect_jump(model, np.array([at + 2 * step]), np.array([at + 3 * step]), 0)
    assert abs(quiet) < 1.0e-12


# ------------------------------------------------------------------ 検証項目の検出力（わざと壊すと不合格になること）
# 判定が「何も見ていない」ものでないことを、その判定が捕まえるはずの壊し方で確かめる。壊すのはテストの中だけ
# （monkeypatch）で、ディスク上のコードは変えない。壊した結果が、壊す前の判定なら通ってしまう値であることも合わせて見る。


def _only(check_id: str) -> CheckResult:
    return run_all(quick=True, only=[check_id]).result(check_id)


def test_v04_live_control_measures_a_real_jump(report: ValidationReport):
    live = report.result("V04").details["live_engine_control"]
    (jump,) = live["path_jump_events"]
    assert live["ok"] is True and jump["tendon"] == "terminal_tendon" and jump["step"] == live["crossing_steps"][0]
    assert jump["true_jump_mm"] < -1.0 and abs(jump["size_error_um"]) < 1.0
    assert live["path_jumps_in_snapshot"] == 1 and live["halted"] is None and live["max_tension_N"] == 0.0


@pytest.mark.parametrize("broken", ["confirm_returns_zero", "report_does_nothing", "confirm_returns_whole_step_change"])
def test_v04_live_control_fails_when_the_engine_misreports_the_jump(monkeypatch, isolated_cwd, broken):
    import fingersim.sim.engine as engine_module
    from fingersim.validation import checks

    def whole_step(model, scratch, q0, q1, tendon_ids, n=64):  # 細分せず、1 ステップ全体の長さの変化を返す
        ids = list(tendon_ids)
        scratch.qpos[:] = q0
        mujoco.mj_fwdPosition(model, scratch)
        start = scratch.ten_length[ids].copy()
        scratch.qpos[:] = q1
        mujoco.mj_fwdPosition(model, scratch)
        return scratch.ten_length[ids] - start

    if broken == "confirm_returns_zero":
        monkeypatch.setattr(engine_module, "path_discontinuity",
                            lambda model, scratch, q0, q1, tendon_ids, n=64: np.zeros(len(list(tendon_ids))))
    elif broken == "report_does_nothing":
        monkeypatch.setattr(engine_module.Engine, "_report_jumps", lambda self, candidates: None)
    else:
        monkeypatch.setattr(engine_module, "path_discontinuity", whole_step)
    live = checks._real_jump_in_engine()
    assert len(live["crossing_steps"]) == 1  # 壊したのは報告だけで、跳びそのものは起きている
    assert live["ok"] is False
    if broken == "confirm_returns_whole_step_change":  # 報告はするが、連続な変化が混ざって 1 µm 以上ずれる
        (jump,) = live["path_jump_events"]
        assert 1.0 < abs(jump["size_error_um"]) < 20.0
    else:
        assert live["path_jump_events"] == [] and live["path_jumps_in_snapshot"] == 0
        assert _only("V04").status == "fail"  # 項目全体も不合格になる（陽性対照 (a)〜(d) だけでは通ってしまう壊し方）


def test_v13_ramp_criterion_fails_when_the_ramp_is_off(monkeypatch, isolated_cwd):
    from fingersim.sim.engine import Engine, EngineConfig
    from fingersim.validation import checks_robustness

    assert checks_robustness._ramp_guarantee()["ok"] is True
    monkeypatch.setattr(checks_robustness, "make_engine",
                        lambda scenario, *, monitor=True: Engine(scenario, EngineConfig(monitor=monitor, ramp_time=0.0)))
    broken = checks_robustness._ramp_guarantee()
    assert broken["ok"] is False
    assert all(case["ramp"]["tension_at_attach_N"] > 10.0 for case in broken["cases"].values())


def test_v19_fails_when_replay_cannot_tell_records_apart(monkeypatch, isolated_cwd):
    from fingersim.validation import checks

    real = checks.replay

    def blind(run_dir, **kwargs):  # 照合の結果を捨てて、いつも「一致」と答える再生
        result = real(run_dir, **kwargs)
        result.ok = True
        result.mismatches.clear()
        return result

    monkeypatch.setattr(checks, "replay", blind)
    result = _only("V19")
    assert result.status == "fail"
    assert result.details["replay"]["ok"] is True  # 本体の照合（不一致 0 件）だけなら通ってしまう
    assert [c["replay_ok"] for c in result.details["negative_controls"].values()] == [True, True, True]


def test_v05_fails_when_the_default_integrator_is_first_order(monkeypatch, isolated_cwd):
    import fingersim.sim.engine as engine_module

    real = engine_module.build_model

    def auto_picks_discrete(scenario):
        if scenario.options.integrator == "auto":
            options = scenario.options.model_copy(update={"integrator": "discrete", "timestep": 1.0e-4})
            scenario = scenario.model_copy(update={"options": options})
        return real(scenario)

    monkeypatch.setattr(engine_module, "build_model", auto_picks_discrete)
    result = _only("V05")
    auto = result.details["results"]["auto dt=0.0002"]
    assert result.status == "fail" and auto["integrator_used"] == "discrete"
    assert 1.0e-4 < auto["rms_deg"] < 0.5  # 以前の基準（0.5°）なら通っていた大きさ


def test_v08_fails_when_every_order_agrees_on_a_wrong_equilibrium(monkeypatch, isolated_cwd):
    import fingersim.model.builder as builder

    real = builder.SpecBuilder._add_skeleton

    def shifted_com(self):  # 各節の重心が、組み立てたモデルの中でだけ 30 % 遠位にある（params は設計値のまま）
        real(self)
        for bone in ("pp", "mp", "dp"):
            self.bodies[bone].ipos = [self.p.segment(bone).com * 1.3, 0.0, 0.0]

    monkeypatch.setattr(builder.SpecBuilder, "_add_skeleton", shifted_com)
    result = _only("V08")
    assert result.status == "fail"
    # どの順番で張っても直接組み立てた場合と同じ姿勢になる（以前の判定はここまでしか見ていなかった）
    assert all(row["max_joint_diff_deg"] < 0.05 and row["max_node_diff_mm"] < 0.01 and row["same_model_hash"]
               and row["settled"] and row["halted"] is None for row in result.details["orders"].values())
    independent = result.details["independent_static_solution"]
    assert independent["converged"] is True and independent["ok"] is False and independent["max_joint_diff_deg"] > 0.05


def test_v02_fails_when_extensors_run_on_the_palmar_side(monkeypatch, isolated_cwd):
    import fingersim.model.tissues as tissues

    def palmar(builder, joint):  # 背側ドラムを、ラベルごと掌側のドラムとして作る（モデルと参照モデルは互いに整合したまま）
        geometry = builder.p.joint(joint)
        return builder.drum(f"{joint}_ext", joint, "volar", geometry.r_vol, geometry.ext_advance_deg)

    monkeypatch.setattr(tissues, "_ext_drum", palmar)
    result = _only("V02")
    assert result.status == "fail"
    details = result.details
    # モデル自身のラベルから作った期待値とは、全部一致してしまう
    assert details["drum_side_labels_ok"] is True
    assert max(details["max_err_drum_design_m"], details["max_err_closed_form_m"], details["max_err_central_difference_m"]) < 1e-6
    assert details["anatomical_sign_violations"] == ["edc@mcp", "central_slip@pip", "medial_slip@pip", "terminal_tendon@dip"]


def test_v20_fails_when_the_lock_is_softer_than_designed(monkeypatch, isolated_cwd):
    import fingersim.model.builder as builder

    monkeypatch.setattr(builder, "LOCK_SOLREF", (0.004, 1.0))  # 時定数が設計値の 2 倍: ずれは 4 倍
    result = _only("V20")
    assert result.status == "fail"
    assert result.details["max_deviation_deg"] < 0.1  # ずれの上限（0.1°）だけなら通ってしまう
    assert result.details["theory_rel_err"] == pytest.approx(3.0, rel=1e-3)


def test_v23_controls_fail_when_the_ledger_drops_a_term(monkeypatch, isolated_cwd):
    """V23 の (4)(5): 収支計が減衰の仕事・拘束の仕事を数え落とすと不合格になる（(1)〜(3) はどちらの項も 0 の運動）。"""
    import fingersim.sim.diagnostics as diagnostics
    from fingersim.validation import checks_robustness

    loads = {"edc": 3.0, "intrinsic": 1.0}
    damped = checks_robustness._damper_work_control(loads, 0.5)
    assert damped["ok"] is True and damped["independent_energy_change_J"] < -1.0e-3 and damped["rel_err"] < 1.0e-3
    lifted = checks_robustness._constraint_work_control("auto")
    assert lifted["ok"] is True and lifted["independent_energy_change_J"] > 1.0e-3 and lifted["rel_err"] < 1.0e-3

    real = diagnostics.EnergyLedger.update

    def dropping(term: str):
        def update(self, model, data, *args, **kwargs):
            real(self, model, data, *args, **kwargs)
            setattr(self, term, 0.0)

        return update

    monkeypatch.setattr(diagnostics.EnergyLedger, "update", dropping("work_damper"))
    broken = checks_robustness._damper_work_control(loads, 0.5)
    assert broken["ok"] is False and broken["rel_err"] == pytest.approx(1.0)
    assert broken["independent_energy_change_J"] == pytest.approx(damped["independent_energy_change_J"], rel=1e-9)
    monkeypatch.setattr(diagnostics.EnergyLedger, "update", dropping("work_constraint"))
    for integrator in ("auto", "discrete"):
        broken = checks_robustness._constraint_work_control(integrator)
        assert broken["ok"] is False and broken["rel_err"] > 0.9


# ------------------------------------------------------------------ 物差し（参照モデル）の独立性
# 検証の期待値を作る参照モデルが、検証される側（builder の控え・エンジンの姿勢）を写していないことの確認。


def test_solver_control_knows_the_answer_from_the_design_values():
    """ソルバの対照（_common.solver_control）: 答えは設計値の中立角で、出発点もエンジンの姿勢もそこから遠い。"""
    from fingersim.validation._common import solver_control

    control = solver_control()
    assert control["ok"] is True and control["engine_steps"] == 0
    assert control["expected_deg"] == pytest.approx([30.0, 35.0, 15.0])  # index_default の joint_rest_deg
    assert control["engine_pose_deg"] == [0.0, 0.0, 0.0] and control["start_and_engine_apart_deg"] > 10.0
    assert control["max_err_deg"] < 1.0e-4  # 判定は 1e-6 rad（5.7e-5°）


def test_reference_solver_does_not_call_mujoco_or_build_an_engine(monkeypatch, full_reference):
    """参照モデルの釣り合いソルバは NumPy だけで解く。MuJoCo の関数とエンジンを呼べなくしても、遠い点から解ける。"""
    from fingersim.sim.engine import Engine

    ref, _ = full_reference
    forces = {"edc": 8.0, "intrinsic": 2.0, "fdp": 2.0, "fds": 1.0}

    def forbidden(*args, **kwargs):
        raise AssertionError("the reference solver must not use MuJoCo or the engine")

    for name in dir(mujoco):
        if name.startswith("mj_") and callable(getattr(mujoco, name)):
            monkeypatch.setattr(mujoco, name, forbidden)
    monkeypatch.setattr(Engine, "__init__", forbidden)
    start = np.zeros(ref.nv)
    solution, info = ref.solve_equilibrium(start, list(ref.names), forces)
    assert info["converged"] is True
    joints = [ref.index[j] for j in ("mcp", "pip", "dip")]
    assert np.abs(np.degrees(solution[joints] - start[joints])).max() > 10.0  # 出発点（0°）から 10° 以上動いて着く
    total = ref.generalized_force(solution, None, forces)["total"]
    assert np.abs(total[joints]).max() < 1.0e-8  # 着いた点は釣り合い（V08 と同じ確かめ方）


def test_v08_fails_when_the_reference_solver_copies_the_engine_pose(monkeypatch, isolated_cwd):
    """参照モデルのソルバが自分では解かず、エンジンの姿勢をそのまま返すようになったら（独立性の喪失）、不合格になる。"""
    import weakref

    import fingersim.sim.engine as engine_module

    engines: list[weakref.ref] = []
    real_init = engine_module.Engine.__init__

    def recording_init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        engines.append(weakref.ref(self))

    def copy_engine(self, q0, free, muscle_forces=None, **kwargs):
        for made in reversed(engines):
            engine = made()
            if engine is not None and engine.built is self.built:
                return engine.data.qpos.copy(), {"iterations": 3, "converged": True, "residual": 0.0}
        raise AssertionError("no engine was built for this model")

    monkeypatch.setattr(engine_module.Engine, "__init__", recording_init)
    monkeypatch.setattr(ReferenceModel, "solve_equilibrium", copy_engine)
    result = _only("V08")
    assert result.status == "fail"
    independent = result.details["independent_static_solution"]
    # 写しただけなので、エンジンとの差は 0 で「収束」と申告する（姿勢の比較だけなら通ってしまう）
    assert independent["solver_reported_converged"] is True
    assert independent["max_joint_diff_deg"] == 0.0 and independent["max_node_diff_mm"] == 0.0
    # 見分けるのはソルバの対照: 進めていないエンジンの姿勢（0°）を返すので、中立角から 15° 以上外れる
    control = independent["solver_control"]
    assert control["ok"] is False and control["max_err_deg"] > 10.0 and independent["converged"] is False


def test_v16_fails_when_the_builder_makes_the_nodes_heavier_than_designed(monkeypatch, isolated_cwd):
    """builder が結節点を設計値の 2 倍の質量で作ったら（控えの NodeInfo.mass も同じだけ誤る）、不合格になる。"""
    import dataclasses

    import fingersim.model.builder as builder

    real = builder.SpecBuilder.node

    def heavy_node(self, name, *args, **kwargs):
        design = self.p
        self.p = dataclasses.replace(design, node_mass=2.0 * design.node_mass)
        try:
            return real(self, name, *args, **kwargs)
        finally:
            self.p = design

    monkeypatch.setattr(builder.SpecBuilder, "node", heavy_node)
    built = build_model(Scenario.from_preset("full"))
    body = mujoco.mj_name2id(built.model, mujoco.mjtObj.mjOBJ_BODY, "node_T")
    # モデルと builder の控えは互いに一致している（控えを読む参照モデルなら、この誤りを写してしまう）
    assert built.model.body_mass[body] == built.nodes["T"].mass == 2.0 * built.params.node_mass
    result = _only("V16")
    assert result.status == "fail"
    assert result.details["kinetic_energy_rel_err"] > 1.0e-2 and result.details["gravity_force_rel_err"] > 1.0e-2
    assert result.details["hand_rel_err"] < 1.0e-9  # 骨だけの手計算（結節点を含まない）は影響を受けない
