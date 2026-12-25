"""SimSession（シミュレーションスレッド・コマンドキュー・フレーム／イベント配信）のテスト。

方針
    * 待ち合わせは必ず「条件が成り立つまで期限付きでポーリング」する。マシンが重くても結果が
      変わらないよう、壁時計の速さ（実時間比など）そのものは検証しない。
    * tick を厳密に数える検証は「一時停止 + step」で行う（自走中の tick は外から制御できないため）。
    * コアに欠陥を見つけたら、期待する振る舞いを書いたテストを xfail(strict=True) で残す（直ったら XPASS で
      気付ける）。このファイルの分は全て直ったので、通常のテストに戻してある（末尾「かつての欠陥の再発防止」）。
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import pytest

from fingersim.model.scenario import Scenario
from fingersim.scenarios import load_scenario
from fingersim.sim.diagnostics import HealthMonitor
from fingersim.sim.engine import CommandError, Engine
from fingersim.sim.recorder import state_digest
from fingersim.sim.session import CONTROL_COMMANDS, SessionBusy, SessionConfig, SimSession

DEADLINE = 30.0  # ポーリングの期限 [s]。通常は数 ms で満たされる。重い環境でも落ちないための余裕


# --------------------------------------------------------------------------- 補助
def wait_until(pred, timeout: float = DEADLINE, what: str = "condition"):
    """``pred()`` が真になるまで待って、その値を返す。期限を過ぎたらテスト失敗。"""
    end = time.monotonic() + timeout
    while True:
        value = pred()
        if value:
            return value
        if time.monotonic() >= end:
            pytest.fail(f"{timeout:.0f} 秒待っても満たされなかった: {what}")
        time.sleep(0.002)


def strict_loads(text: str):
    """NaN / Infinity を拒否して JSON を読む（ブラウザの JSON.parse と同じ厳しさ）。"""

    def reject(token: str):
        raise ValueError(f"JSON に非有限値 {token} が含まれている")

    return json.loads(text, parse_constant=reject)


def fresh_frame(session: SimSession) -> dict:
    """この呼び出しより後に配信されたフレームを返す。

    コマンドの応答を受け取った後に呼べば、そのコマンドの結果と後処理（イベント回収など）が
    必ず反映されている（シミュレーションスレッドは「コマンド適用 -> 進行 -> 配信」を順に行うため）。
    """
    seq0 = session.latest()[0]
    wait_until(lambda: session.latest()[0] > seq0, what="新しいフレームの配信")
    return session.latest()[1]


def step_and_wait(session: SimSession, n: int) -> int:
    """一時停止中のセッションを n ステップ進め、進み終わるまで待つ。到達した tick を返す。"""
    target = session.tick + n
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick >= target, what=f"tick が {target} に達する")
    if session.tick != target:
        pytest.fail(f"step {n} で tick が {target} を超えた（{session.tick}）")
    return target


def assert_tick_frozen(session: SimSession, duration: float = 0.15) -> int:
    """tick が動いていないことを確かめる（動いていれば必ず検出でき、止まっていれば必ず通る）。"""
    tick = session.tick
    fresh_frame(session)
    end = time.monotonic() + duration
    while time.monotonic() < end:
        assert session.tick == tick
        time.sleep(0.005)
    return tick


def events_of(session: SimSession, kind: str | None = None) -> list[dict]:
    items = session.events_since(0)[1]
    return [e for e in items if kind is None or e["type"] == kind]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """MuJoCo の警告ログ（MUJOCO_LOG.TXT）などをリポジトリ直下に残さない。"""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def make_session(tmp_path):
    """セッションを作る。テスト終了時に必ず止め、スレッドが残っていないことまで確かめる。"""
    created: list[SimSession] = []

    def make(scenario: str | Scenario = "02_passive_joints", *, start: bool = True, paused: bool = True,
             runs: bool = False, **config) -> SimSession:
        sc = scenario if isinstance(scenario, Scenario) else load_scenario(scenario)
        session = SimSession(sc, config=SessionConfig(start_paused=paused, **config),
                             runs_dir=tmp_path / "runs" if runs else None)
        created.append(session)
        if start:
            session.start()
        return session

    yield make
    for session in created:
        thread = session._thread
        session.stop(timeout=DEADLINE)
        assert thread is None or not thread.is_alive(), "stop() の後もシミュレーションスレッドが残っている"


def require(condition, message: str) -> None:
    """テストの前提の確認。xfail のテストでも「期待した失敗」に紛れないよう、assert ではなく明示的に失敗させる。"""
    if not condition:
        pytest.fail(f"テストの前提が崩れている: {message}")


@pytest.fixture
def force_halt(monkeypatch):
    """呼ぶと、次のステップでエンジンに「発散を検出した」と判定させる（物理に頼らず停止の経路を通す）。"""
    trigger = threading.Event()
    original = HealthMonitor.check

    def check(self, data):
        if trigger.is_set():
            trigger.clear()
            return "forced_for_test"
        return original(self, data)

    monkeypatch.setattr(HealthMonitor, "check", check)
    return trigger.set


def inject_non_finite(monkeypatch, method: str, edit) -> None:
    """Engine.snapshot / Engine.scene の結果に非有限値を混ぜる（配信側の防御だけを取り出して調べる）。"""
    original = getattr(Engine, method)

    def patched(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        edit(out)
        return out

    monkeypatch.setattr(Engine, method, patched)


def run_dir_of(session: SimSession) -> Path:
    return Path(session.status()["run_dir"])


# --------------------------------------------------------------------------- 起動と停止
def test_start_stop_joins_thread_and_leaves_no_thread():
    before = set(threading.enumerate())
    session = SimSession(load_scenario("01_bare"), config=SessionConfig())
    assert not session.alive  # start 前
    session.start()
    thread = session._thread
    assert thread is not None and thread.is_alive()
    assert thread.name == "fingersim-sim" and thread.daemon
    assert session.alive
    wait_until(lambda: session.tick > 0, what="自走で tick が進む")

    session.stop(timeout=DEADLINE)
    assert not thread.is_alive(), "stop() はスレッドの終了を待つ（join する）"
    assert not session.alive
    leaked = [t for t in threading.enumerate() if t not in before and t.is_alive()]
    assert leaked == []


def test_start_is_idempotent(make_session):
    before = {t for t in threading.enumerate() if t.name == "fingersim-sim"}
    session = make_session(start=False)
    session.start()
    thread = session._thread
    session.start()
    assert session._thread is thread
    now = {t for t in threading.enumerate() if t.name == "fingersim-sim" and t.is_alive()}
    assert len(now - before) == 1


def test_stop_is_idempotent_and_safe_without_start(tmp_path):
    never_started = SimSession(load_scenario("01_bare"), runs_dir=tmp_path / "runs")
    never_started.stop()
    never_started.stop()
    assert not never_started.alive

    session = SimSession(load_scenario("01_bare"))
    session.start()
    session.stop(timeout=DEADLINE)
    session.stop(timeout=DEADLINE)
    assert not session.alive


def test_repeated_sessions_do_not_accumulate_threads():
    before = set(threading.enumerate())
    for _ in range(5):
        session = SimSession(load_scenario("01_bare"), config=SessionConfig(start_paused=True))
        session.start()
        session.submit({"type": "step", "n": 3}, timeout=DEADLINE)
        session.stop(timeout=DEADLINE)
    leaked = [t for t in threading.enumerate() if t not in before and t.is_alive()]
    assert leaked == []


def test_stop_closes_recorder_files(make_session):
    """Windows では開いたままのファイルは消せない。stop 後に run ディレクトリを消せること = ハンドルを残していない。"""
    session = make_session(runs=True)
    step_and_wait(session, 5)
    run = run_dir_of(session)
    assert run.is_dir()
    session.stop(timeout=DEADLINE)
    assert session._recorder.closed
    shutil.rmtree(run)
    assert not run.exists()


def test_submit_before_start_times_out_instead_of_hanging(make_session):
    session = make_session(start=False)
    with pytest.raises(TimeoutError):
        session.submit({"type": "pause"}, timeout=0.2)
    session.start()  # 起動すれば、溜まっていたコマンドも処理される
    assert session.submit({"type": "pause"}, timeout=DEADLINE) == {"paused": True, "speed": 1.0}


# --------------------------------------------------------------------------- コマンド
def test_submit_returns_the_engine_result(make_session):
    """submit() の戻り値は、エンジンがそのコマンドに返した結果そのもの（同じ手順を踏んだ別のエンジンと比べる）。"""
    session = make_session("04_full_finger", paused=True)
    reference = Engine(load_scenario("04_full_finger"))
    commands = [
        {"type": "set_muscle_force", "muscle": "edc", "force": 2.5},
        {"type": "detach", "tissue": "fds"},
        {"type": "detach", "tissue": "fds"},  # 2 回目は変化なし
        {"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 1.5},
        {"type": "lock_joint", "joint": "mcp", "deg": 10.0},
        {"type": "set_pose", "pose_deg": {"pip": 20.0}},
        {"type": "reset"},
    ]
    for command in commands:
        result = session.submit(command, timeout=DEADLINE)
        assert isinstance(result, dict)
        assert result == reference.apply(command), command
    assert session.submit(commands[0])["force"] == 2.5
    assert session.submit(commands[1]) == {"changed": False}
    assert session.scenario() == reference.scenario
    assert session.scenario().muscle_forces["edc"] == 2.5 and "fds" not in session.scenario().tissues


BAD_COMMANDS = [
    pytest.param({"type": "no_such_command"}, id="unknown-type"),
    pytest.param({}, id="no-type"),
    pytest.param({"type": 5}, id="non-string-type"),
    pytest.param(None, id="null"),
    pytest.param([1, 2], id="list"),
    pytest.param("pause", id="string"),
    pytest.param({"type": "attach", "tissue": "no_such_tissue"}, id="unknown-tissue"),
    pytest.param({"type": "attach"}, id="missing-argument"),
    pytest.param({"type": "attach", "tissue": "edc", "extra": 1}, id="unexpected-argument"),
    pytest.param({"type": "set_muscle_force", "muscle": "fdp", "force": 1.0}, id="muscle-not-attached"),
    pytest.param({"type": "set_joint_torque", "joint": "mcp", "torque": 99.0}, id="out-of-range"),
    pytest.param({"type": "set_joint_torque", "joint": "elbow", "torque": 0.1}, id="unknown-joint"),
    pytest.param({"type": "set_joint_torque", "joint": "mcp", "torque": "strong"}, id="non-numeric"),
    pytest.param({"type": "load_scenario", "scenario": {"tissues": ["nope"]}}, id="invalid-scenario"),
    pytest.param({"type": "set_speed", "speed": 100}, id="control-out-of-range"),
]


@pytest.mark.parametrize("command", BAD_COMMANDS)
def test_invalid_command_raises_command_error_and_changes_nothing(make_session, command):
    session = make_session(paused=True)
    step_and_wait(session, 3)
    digest = state_digest(session._engine)  # 一時停止中・待機中なので読み取りは安全
    scenario, epoch = session.scenario(), session.scene()[0]

    with pytest.raises(CommandError):
        session.submit(command, timeout=DEADLINE)

    fresh_frame(session)
    assert session.alive and session.crashed is None
    assert session.status()["commands_error"] == 1
    assert session.scenario() == scenario and session.scene()[0] == epoch
    assert state_digest(session._engine) == digest, "不正なコマンドで状態が変わってはならない"
    assert step_and_wait(session, 2) == 5  # その後も普通に進められる


def test_sim_keeps_running_through_a_stream_of_invalid_commands(make_session):
    session = make_session(paused=False)
    wait_until(lambda: session.tick > 0, what="自走開始")
    for i in range(20):
        with pytest.raises(CommandError):
            session.submit({"type": "attach", "tissue": f"bogus_{i}"}, timeout=DEADLINE)
    tick = session.tick
    wait_until(lambda: session.tick > tick, what="不正コマンドの後も tick が進む")
    status = session.status()
    assert status["alive"] and status["commands_error"] == 20 and status["commands_ok"] == 0
    assert session.submit({"type": "attach", "tissue": "edc"})["changed"] is True


def test_unexpected_exception_inside_a_command_is_contained(make_session, monkeypatch):
    """エンジン内部の想定外の例外は、そのコマンドだけを失敗させる（スレッドは落とさない）。"""

    def boom(self, joint, deg_s):
        raise RuntimeError("boom inside command")

    monkeypatch.setattr(Engine, "_cmd_kick", boom)
    session = make_session(paused=True)
    with pytest.raises(CommandError, match="internal error"):
        session.submit({"type": "kick", "joint": "mcp", "deg_s": 10.0}, timeout=DEADLINE)
    fresh_frame(session)
    assert session.alive and session.crashed is None
    failed = events_of(session, "command_failed")
    assert len(failed) == 1 and "boom inside command" in failed[0]["error"]
    assert failed[0]["command"]["type"] == "kick"
    assert step_and_wait(session, 4) == 4


def test_commands_queued_before_start_are_applied_in_submission_order(make_session):
    session = make_session("04_full_finger", start=False, runs=True)
    forces = [round(0.01 * (i + 1), 2) for i in range(200)]  # 1 ループの処理上限（64 個）をまたぐ数
    futures = [session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": f}) for f in forces]
    assert session.status()["queue"] == 200
    session.start()
    assert [f.result(DEADLINE)["force"] for f in futures] == forces

    fresh_frame(session)
    assert session.scenario().muscle_forces["edc"] == forces[-1], "最後に投入した指令値が残る"
    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert [r["command"]["force"] for r in rows] == forces
    assert all(r["ok"] and r["tick"] == 0 for r in rows)  # 一時停止中なので全て tick 0 のステップ境界
    assert session.status()["commands_ok"] == 200 and session.status()["queue"] == 0


def test_commands_submitted_while_running_keep_their_order(make_session):
    session = make_session("04_full_finger", paused=False, runs=True)
    wait_until(lambda: session.tick > 0, what="自走開始")
    forces = [round(0.01 * (i + 1), 2) for i in range(300)]
    futures = []
    for f in forces:
        futures.append(session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": f}))
        if len(futures) % 50 == 0:
            time.sleep(0.01)  # 何回かのループに分かれて処理されるようにする（結果には影響しない）
    assert [f.result(DEADLINE)["force"] for f in futures] == forces

    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert [r["command"]["force"] for r in rows] == forces
    ticks = [r["tick"] for r in rows]
    assert all(isinstance(t, int) for t in ticks)
    assert ticks == sorted(ticks), "適用 tick は投入順に単調非減少"
    assert ticks[-1] <= session.tick


def test_commands_from_several_threads_all_complete_in_per_thread_order(make_session):
    session = make_session("04_full_finger", paused=False, runs=True)
    muscles = ["edc", "intrinsic", "fdp", "fds"]
    count = 60
    errors: list[BaseException] = []

    def worker(muscle: str) -> None:
        try:
            for i in range(count):
                result = session.submit({"type": "set_muscle_force", "muscle": muscle, "force": 0.01 * (i + 1)},
                                        timeout=DEADLINE)
                assert result["muscle"] == muscle
        except BaseException as e:  # noqa: BLE001  スレッド内の失敗を主スレッドへ持ち帰る
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(m,)) for m in muscles]
    for t in threads:
        t.start()
    for t in threads:
        t.join(4 * DEADLINE)
        assert not t.is_alive()
    assert errors == []

    assert session.status()["commands_ok"] == count * len(muscles)
    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert len(rows) == count * len(muscles)
    for muscle in muscles:
        seen = [r["command"]["force"] for r in rows if r["command"]["muscle"] == muscle]
        assert seen == [0.01 * (i + 1) for i in range(count)]


def test_commands_apply_at_step_boundaries_without_advancing_time(make_session):
    session = make_session("02_passive_joints", paused=True)
    step_and_wait(session, 5)
    before = fresh_frame(session)
    session.submit({"type": "set_pose", "pose_deg": {"mcp": 33.0}})
    after = fresh_frame(session)
    assert after["step"] == before["step"] == 5 and after["time"] == before["time"]
    assert after["session"]["tick"] == 5
    assert after["joints"]["mcp"]["deg"] == pytest.approx(33.0, abs=1e-9)
    assert step_and_wait(session, 1) == 6


def test_full_queue_raises_session_busy(make_session):
    session = make_session(start=False, command_queue=3)  # 起動していないのでキューは減らない
    pending = [session.submit_async({"type": "pause"}) for _ in range(3)]
    assert not any(f.done() for f in pending)
    assert session.status()["queue"] == 3

    overflow = session.submit_async({"type": "pause"})
    assert overflow.done() and isinstance(overflow.exception(), SessionBusy)
    with pytest.raises(SessionBusy):
        session.submit({"type": "pause"}, timeout=DEADLINE)

    session.start()  # 溜まっていた 3 個は捨てられずに処理される
    assert [f.result(DEADLINE) for f in pending] == [{"paused": True, "speed": 1.0}] * 3
    assert session.submit({"type": "pause"}, timeout=DEADLINE)["paused"] is True


# --------------------------------------------------------------------------- 制御コマンド
def test_control_command_list_is_what_the_session_handles(make_session):
    assert set(CONTROL_COMMANDS) == {"pause", "resume", "step", "set_speed", "start_recording", "stop_recording"}
    for kind in CONTROL_COMMANDS:  # エンジンのコマンドと名前が衝突していない
        assert not hasattr(Engine, f"_cmd_{kind}")


def test_pause_freezes_tick_and_resume_continues(make_session):
    session = make_session(paused=False)
    wait_until(lambda: session.tick > 0, what="自走開始")
    assert session.submit({"type": "pause"}) == {"paused": True, "speed": 1.0}
    tick = assert_tick_frozen(session)
    frame = fresh_frame(session)
    assert frame["session"]["paused"] is True and frame["session"]["tick"] == tick
    assert session.status()["paused"] is True

    assert session.submit({"type": "resume"}) == {"paused": False, "speed": 1.0}
    wait_until(lambda: session.tick > tick, what="再開後に tick が進む")
    assert fresh_frame(session)["session"]["paused"] is False


def test_start_paused_does_not_advance(make_session):
    session = make_session(paused=True)
    assert assert_tick_frozen(session) == 0
    assert fresh_frame(session)["time"] == 0.0


@pytest.mark.parametrize("n", [1, 7, 250])
def test_step_advances_exactly_n_ticks_while_paused(make_session, n):
    session = make_session(paused=True)
    assert step_and_wait(session, n) == n
    assert assert_tick_frozen(session) == n
    frame = fresh_frame(session)
    dt = frame["diag"]["timestep"]
    assert frame["step"] == n and frame["session"]["tick"] == n
    assert frame["time"] == pytest.approx(n * dt, rel=1e-9)
    assert frame["session"]["paused"] is True

    assert step_and_wait(session, n) == 2 * n  # 続けてもう一度
    assert assert_tick_frozen(session) == 2 * n


def test_step_requests_accumulate(make_session):
    session = make_session(start=False, paused=True)
    futures = [session.submit_async({"type": "step", "n": n}) for n in (3, 4, 5)]
    session.start()
    for f in futures:
        assert f.result(DEADLINE)["paused"] is True
    wait_until(lambda: session.tick >= 12, what="3 + 4 + 5 ステップ進む")
    assert assert_tick_frozen(session) == 12


def test_step_while_running_pauses_after_exactly_n_more_ticks(make_session):
    session = make_session(paused=False)
    wait_until(lambda: session.tick > 0, what="自走開始")
    assert session.submit({"type": "step", "n": 5})["paused"] is True
    fresh_frame(session)
    control = [e for e in events_of(session, "control") if e["action"] == "step"]
    assert len(control) == 1
    target = control[0]["tick"] + 5  # イベントの tick = コマンドを受け付けた時点の tick
    wait_until(lambda: session.tick >= target, what="コマ送りの完了")
    assert assert_tick_frozen(session) == target
    assert session.paused


@pytest.mark.parametrize("n", [0, -1, 1.5, "3", True, None, 1_000_001])
def test_step_rejects_invalid_counts(make_session, n):
    session = make_session(paused=True)
    with pytest.raises(CommandError, match="step"):
        session.submit({"type": "step", "n": n})
    assert assert_tick_frozen(session) == 0


def test_step_defaults_to_one(make_session):
    session = make_session(paused=True)
    session.submit({"type": "step"})
    wait_until(lambda: session.tick >= 1, what="1 ステップ進む")
    assert assert_tick_frozen(session) == 1


def test_set_speed_is_validated_and_reported(make_session):
    session = make_session(paused=False)
    assert session.submit({"type": "set_speed", "speed": 0.5}) == {"paused": False, "speed": 0.5}
    assert fresh_frame(session)["session"]["speed"] == 0.5
    assert session.status()["speed"] == 0.5
    assert session.submit({"type": "set_speed", "speed": 4})["speed"] == 4.0
    assert isinstance(session.speed, float)
    for bad in (0, 0.001, 4.01, -1, "fast", True, None, float("nan")):
        with pytest.raises(CommandError, match="set_speed"):
            session.submit({"type": "set_speed", "speed": bad})
    with pytest.raises(CommandError, match="set_speed"):
        session.submit({"type": "set_speed"})
    assert session.speed == 4.0, "拒否された値で速度が変わってはならない"
    tick = session.tick
    wait_until(lambda: session.tick > tick, what="速度変更後も進む")


def test_control_commands_emit_control_events_in_order(make_session):
    session = make_session(paused=True)
    actions = ["pause", "set_speed", "resume", "pause", "step", "stop_recording"]
    for action in actions:
        command = {"type": action}
        if action == "set_speed":
            command["speed"] = 2.0
        session.submit(command, timeout=DEADLINE)
    fresh_frame(session)
    control = events_of(session, "control")
    assert [e["action"] for e in control] == actions
    assert all({"seq", "tick", "step", "time"} <= set(e) for e in control)


def test_control_commands_do_not_change_physics(make_session):
    """pause / set_speed / step の刻み方が違っても、同じ tick なら積分状態はビット単位で同じ。"""
    plain = make_session("04_full_finger", paused=True)
    step_and_wait(plain, 300)

    fussy = make_session("04_full_finger", paused=True)
    for n, speed in ((1, 0.25), (99, 4.0), (57, 1.0), (143, 0.01)):
        fussy.submit({"type": "set_speed", "speed": speed})
        fussy.submit({"type": "pause"})
        step_and_wait(fussy, n)
    assert fussy.tick == plain.tick == 300

    plain.stop(timeout=DEADLINE)
    fussy.stop(timeout=DEADLINE)
    assert state_digest(fussy._engine) == state_digest(plain._engine)


def test_free_running_matches_stepping_in_one_go(make_session):
    """自走（細切れの進行）で到達した状態は、同じ tick 数を 1 回で進めたエンジンとビット単位で一致する。"""
    session = make_session("04_full_finger", paused=False)
    wait_until(lambda: session.tick >= 500, what="自走で 500 tick 以上進む")
    session.submit({"type": "pause"})
    tick = assert_tick_frozen(session)
    session.stop(timeout=DEADLINE)

    reference = Engine(load_scenario("04_full_finger"))
    assert reference.step(tick) == tick
    assert state_digest(session._engine) == state_digest(reference)


# --------------------------------------------------------------------------- フレームとシーン
FRAME_KEYS = {"epoch", "step", "time", "joints", "nodes", "strings", "muscles", "energy", "diag", "body_pos",
              "body_quat", "paths", "session"}
SESSION_KEYS = {"tick", "paused", "speed", "realtime_factor", "step_rate", "load", "recording"}


def test_latest_returns_frame_and_matching_json(make_session):
    session = make_session("04_full_finger", paused=False)
    seq, frame, text = session.latest()
    assert seq >= 1, "起動直後から 1 枚目のフレームがある"
    assert set(frame) == FRAME_KEYS and set(frame["session"]) == SESSION_KEYS
    assert strict_loads(text) == frame
    assert set(frame["joints"]) == {"mcp", "pip", "dip"}
    assert set(frame["muscles"]) == {"edc", "intrinsic", "fdp", "fds"}
    assert set(frame["paths"]) <= set(frame["strings"])
    assert frame["session"]["recording"] is False


def test_frame_sequence_increases_while_running_and_while_paused(make_session):
    session = make_session(paused=False)
    seen = [session.latest()[0]]
    for _ in range(5):
        wait_until(lambda: session.latest()[0] > seen[-1], what="自走中のフレーム配信")
        seen.append(session.latest()[0])
    session.submit({"type": "pause"})
    for _ in range(5):  # 一時停止中も配信は続く（UI が状態を表示し続けられる）
        wait_until(lambda: session.latest()[0] > seen[-1], what="一時停止中のフレーム配信")
        seen.append(session.latest()[0])
    assert seen == sorted(set(seen))
    assert session.status()["frames"] >= seen[-1]


def test_frames_of_a_running_session_are_strict_json_and_time_ordered(make_session):
    session = make_session("04_full_finger", paused=False)
    last_seq, times, ticks = 0, [], []
    for _ in range(40):
        wait_until(lambda seen=last_seq: session.latest()[0] > seen, what="次のフレーム")
        last_seq, _, text = session.latest()
        frame = strict_loads(text)  # NaN / Infinity があればここで失敗する
        assert "NaN" not in text and "Infinity" not in text
        times.append(frame["time"])
        ticks.append(frame["session"]["tick"])
    assert times == sorted(times) and ticks == sorted(ticks)
    assert ticks[-1] > ticks[0], "自走中は tick が進む"


def test_scene_contents_and_epoch(make_session):
    session = make_session("04_full_finger")
    epoch, scene, text = session.scene()
    assert epoch == 0 and scene["epoch"] == 0
    assert strict_loads(text) == scene
    assert {"model_hash", "tissues", "integrator", "timestep", "scenario", "bodies", "geoms", "sites", "strings",
            "joints", "nodes", "muscles"} <= set(scene)
    assert scene["joints"] == ["mcp", "pip", "dip"]
    assert scene["tissues"] == session.scenario().tissues
    assert Scenario.model_validate(scene["scenario"]) == session.scenario()
    assert {m["name"] for m in scene["muscles"]} == {"edc", "intrinsic", "fdp", "fds"}
    assert {n["name"] for n in scene["nodes"]} == {"H", "B", "T"}


def test_scene_epoch_advances_only_when_the_model_is_rebuilt(make_session):
    session = make_session("02_passive_joints")

    def epoch_after(command: dict) -> int:
        session.submit(command, timeout=DEADLINE)
        frame = fresh_frame(session)
        epoch, scene, _ = session.scene()
        assert frame["epoch"] == epoch == scene["epoch"]
        return epoch

    assert epoch_after({"type": "pause"}) == 0
    assert epoch_after({"type": "attach", "tissue": "edc"}) == 1
    assert session.scene()[1]["tissues"][-1] == "edc"
    assert epoch_after({"type": "set_muscle_force", "muscle": "edc", "force": 1.0}) == 1  # 作り直さない
    assert epoch_after({"type": "attach", "tissue": "edc"}) == 1  # 既に付いている -> 変化なし
    assert epoch_after({"type": "detach", "tissue": "edc"}) == 2
    assert epoch_after({"type": "reset"}) == 3
    assert epoch_after({"type": "load_scenario", "scenario": {"name": "x", "tissues": ["joint_viscosity"]}}) == 4
    assert session.scenario().name == "x"


def test_view_stays_consistent_while_the_model_is_rebuilt(make_session):
    """view() の (エポック, シーン, フレーム) は常に同一時点のもの。作り直しの最中に読んでも食い違わない。"""
    session = make_session("02_passive_joints", paused=False)
    stop = threading.Event()
    problems: list[str] = []
    seen_epochs: list[int] = []
    scenes: dict[int, set[str]] = {}

    def reader() -> None:
        try:
            while not stop.is_set():
                epoch, scene_json, _, frame_json = session.view()
                frame = json.loads(frame_json)
                if frame["epoch"] != epoch:
                    problems.append(f"frame epoch {frame['epoch']} != scene epoch {epoch}")
                if epoch not in scenes:
                    scene = json.loads(scene_json)
                    if scene["epoch"] != epoch:
                        problems.append(f"scene json epoch {scene['epoch']} != {epoch}")
                    scenes[epoch] = {s["name"] for s in scene["strings"]}
                if set(frame["strings"]) != scenes[epoch]:
                    problems.append(f"epoch {epoch}: frame strings do not match the scene")
                if not seen_epochs or seen_epochs[-1] != epoch:
                    seen_epochs.append(epoch)
                time.sleep(0.0005)  # シミュレーションスレッドに GIL を譲る
        except BaseException as e:  # noqa: BLE001
            problems.append(repr(e))

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        rebuilds = 0
        for _ in range(3):
            for tissue in ("edc", "central_slip"):
                session.submit({"type": "attach", "tissue": tissue}, timeout=DEADLINE)
                rebuilds += 1
            for tissue in ("edc", "central_slip"):
                session.submit({"type": "detach", "tissue": tissue}, timeout=DEADLINE)
                rebuilds += 1
        wait_until(lambda: session.scene()[0] == rebuilds, what="最後の作り直しが配信される")
        wait_until(lambda: bool(seen_epochs) and seen_epochs[-1] == rebuilds, what="読み手が最後のエポックを見る")
    finally:
        stop.set()
        thread.join(DEADLINE)
    assert not thread.is_alive()
    assert problems == []
    assert seen_epochs == sorted(seen_epochs), "エポックは後戻りしない"
    # latest() と scene() を別々に呼んでも、落ち着いた状態では一致している
    assert session.latest()[1]["epoch"] == session.scene()[0] == rebuilds


# --------------------------------------------------------------------------- イベント
def test_events_have_contiguous_increasing_sequence_numbers(make_session):
    session = make_session(paused=True)
    for _ in range(40):
        session.submit({"type": "set_speed", "speed": 1.0})
    session.submit({"type": "attach", "tissue": "edc"})
    step_and_wait(session, 10)
    fresh_frame(session)

    last, items = session.events_since(0)
    seqs = [e["seq"] for e in items]
    assert seqs == list(range(1, last + 1)), "通し番号は 1 から連続（取りこぼしなし）"
    assert last == session.status()["events"]
    assert len([e for e in items if e["type"] == "control"]) == 41  # set_speed 40 回 + step
    ticks = [e["tick"] for e in items]
    assert ticks == sorted(ticks)
    assert all(isinstance(e["type"], str) for e in items)


def test_events_since_returns_only_newer_events(make_session):
    session = make_session(paused=True)
    for _ in range(10):
        session.submit({"type": "pause"})
    fresh_frame(session)
    last, items = session.events_since(0)
    assert last >= 11  # pause 10 回 + 初期構築

    for since in (0, 1, last // 2, last - 1):
        newest, newer = session.events_since(since)
        assert newest == last
        assert [e["seq"] for e in newer] == list(range(since + 1, last + 1))
    assert session.events_since(last) == (last, [])
    assert session.events_since(1 << 62) == (last, [])

    session.submit({"type": "resume"})
    fresh_frame(session)
    newest, newer = session.events_since(last)
    assert newest == last + 1 and [e["seq"] for e in newer] == [last + 1]
    assert newer[0]["type"] == "control" and newer[0]["action"] == "resume"


def test_event_buffer_drops_oldest_and_the_gap_is_detectable(make_session):
    session = make_session(paused=True, event_buffer=10)
    for _ in range(35):
        session.submit({"type": "pause"})
    fresh_frame(session)
    last, items = session.events_since(0)
    assert last == 36  # pause 35 回 + 初期構築。番号は捨てた分も含めて数える
    assert [e["seq"] for e in items] == list(range(27, 37)), "保持上限の 10 個だけが、連続した番号で残る"
    assert items[0]["seq"] > 0 + 1, "要求した番号の直後から始まっていない = 取りこぼしを検出できる"


def test_polling_reader_sees_every_event_exactly_once(make_session):
    session = make_session(paused=False)
    stop = threading.Event()
    collected: list[dict] = []

    def poller() -> None:
        last = 0
        while True:
            finished = stop.is_set()  # 止める合図の後、もう 1 回だけ読む
            last_now, items = session.events_since(last)
            collected.extend(items)
            last = last_now
            if finished:
                return
            time.sleep(0.001)

    thread = threading.Thread(target=poller)
    thread.start()
    try:
        for i in range(100):
            session.submit({"type": "set_speed", "speed": 1.0 + (i % 3)}, timeout=DEADLINE)
        fresh_frame(session)
    finally:
        final_last = session.events_since(1 << 62)[0]
        stop.set()
        thread.join(DEADLINE)
    assert not thread.is_alive()
    seqs = [e["seq"] for e in collected]
    assert seqs[: final_last] == list(range(1, final_last + 1)), "順序どおり・重複なし・欠落なし"
    assert len([e for e in collected if e["type"] == "control"]) == 100


def test_model_changes_are_reported_as_events(make_session):
    session = make_session("02_passive_joints", paused=True)
    session.submit({"type": "attach", "tissue": "edc"})
    session.submit({"type": "detach", "tissue": "volar_plate_dip"})
    session.submit({"type": "reset"})
    session.submit({"type": "load_scenario", "scenario": load_scenario("01_bare").model_dump(mode="json")})
    fresh_frame(session)

    items = [e for e in events_of(session) if e["type"] in ("built", "rebuilt", "reset")]
    assert [e["type"] for e in items] == ["built", "rebuilt", "rebuilt", "reset", "built"]
    assert [e["epoch"] for e in items] == [0, 1, 2, 3, 4]
    assert items[1]["added"] == ["edc"] and items[1]["removed"] == []
    assert items[2]["added"] == [] and items[2]["removed"] == ["volar_plate_dip"]
    assert items[4]["tissues"] == []
    assert all(len(e["model_hash"]) == 64 for e in items)
    assert items[0]["model_hash"] != items[1]["model_hash"]


# --------------------------------------------------------------------------- 発散による停止
def test_halted_engine_keeps_the_session_alive_and_reset_recovers(make_session, force_halt):
    session = make_session("04_full_finger", paused=False)
    wait_until(lambda: session.tick > 0, what="自走開始")
    force_halt()
    wait_until(lambda: session.latest()[1]["diag"]["halted"], what="停止の検出")

    frame = fresh_frame(session)
    assert frame["diag"]["halted"] == "forced_for_test"
    strict_loads(session.latest()[2])
    assert session.alive and session.crashed is None, "エンジンが止まってもスレッドは生きている"
    halted_tick = assert_tick_frozen(session)
    assert frame["session"]["tick"] == halted_tick and frame["step"] == halted_tick, "止まったステップは数えない"
    halted = events_of(session, "halted")
    assert len(halted) == 1 and halted[0]["reason"] == "forced_for_test"

    # 停止中もコマンドは受け付ける。ただし自動では再開しない（resume でも、モデルを作り直しても）
    session.submit({"type": "set_muscle_force", "muscle": "edc", "force": 1.0})
    session.submit({"type": "resume"})
    session.submit({"type": "detach", "tissue": "fds"})
    session.submit({"type": "step", "n": 5})
    assert fresh_frame(session)["diag"]["halted"] == "forced_for_test"
    assert assert_tick_frozen(session) == halted_tick

    session.submit({"type": "reset"})
    session.submit({"type": "resume"})
    wait_until(lambda: session.tick > halted_tick + 100, what="リセット後に再び進む")  # tick は通算で続く
    frame = fresh_frame(session)
    assert frame["diag"]["halted"] is None and 0.0 < frame["time"]
    assert frame["step"] < frame["session"]["tick"], "エンジンのステップ数はリセットで 0 に戻り、tick は戻らない"
    assert len(events_of(session, "halted")) == 1, "停止イベントは 1 回だけ"
    assert session.alive


def test_load_scenario_also_recovers_from_a_halt(make_session, force_halt):
    session = make_session("04_full_finger", paused=True)
    step_and_wait(session, 10)
    force_halt()
    session.submit({"type": "step", "n": 5})
    wait_until(lambda: session.latest()[1]["diag"]["halted"], what="停止の検出")
    assert assert_tick_frozen(session) == 10

    session.submit({"type": "load_scenario", "scenario": load_scenario("02_passive_joints").model_dump(mode="json")})
    assert fresh_frame(session)["diag"]["halted"] is None
    assert step_and_wait(session, 20) == 30
    assert fresh_frame(session)["step"] == 20


def test_real_divergence_halts_without_killing_the_session(make_session):
    """本物の発散（硬い系に粗い刻みの陽解法）でも同じ経路で止まり、設定を戻して reset すれば復帰する。"""
    session = make_session("04_full_finger", paused=False)
    wait_until(lambda: session.tick > 0, what="自走開始")
    try:
        session.submit({"type": "set_options", "integrator": "RK4", "timestep": 0.005})
    except CommandError as e:
        # 黙って飛ばすと「本物の発散」の経路が誰にも気づかれずに未検証になるので、前提が変わったら失敗させる
        pytest.fail(f"テストの前提が崩れている: 不安定な積分設定が拒否された（{e}）。発散させる別の方法に書き換えること")
    mark = session.tick
    wait_until(lambda: session.latest()[1]["diag"]["halted"] or session.tick > mark + 2000, what="発散の検出")
    frame = fresh_frame(session)
    if not frame["diag"]["halted"]:
        pytest.fail("テストの前提が崩れている: この設定（RK4・刻み 5 ms）で発散しなくなった。発散させる別の方法に書き換えること")
    strict_loads(session.latest()[2])  # 停止中のフレームに発散した値を載せない
    assert session.alive and session.crashed is None
    halted_tick = assert_tick_frozen(session)

    session.submit({"type": "set_options", "integrator": "auto", "timestep": 0.0002})
    assert fresh_frame(session)["diag"]["halted"], "設定を直しただけでは再開しない"
    session.submit({"type": "reset"})
    wait_until(lambda: session.tick > halted_tick + 100, what="リセット後に再び進む")
    assert fresh_frame(session)["diag"]["halted"] is None


def test_frame_json_stays_strict_when_the_engine_reports_non_finite_values(make_session, monkeypatch):
    """エンジンが非有限値を返しても、配信する JSON には NaN / Infinity を載せない（null に置き換える）。"""

    def poison(frame: dict) -> None:
        frame["energy"]["residual"] = float("nan")
        frame["energy"]["potential"] = float("inf")
        frame["joints"]["mcp"]["deg"] = float("-inf")
        frame["body_pos"][0] = float("nan")  # リストの中も
        frame.setdefault("paths", {})["poison"] = [0.0, float("nan")]

    inject_non_finite(monkeypatch, "snapshot", poison)
    session = make_session("04_full_finger", paused=False)
    last_seq = 0
    for _ in range(5):
        wait_until(lambda seen=last_seq: session.latest()[0] > seen, what="次のフレーム")
        last_seq, frame, text = session.latest()
        assert "NaN" not in text and "Infinity" not in text
        assert strict_loads(text) == frame, "辞書と JSON は同じ内容（どちらも null に置換済み）"
        assert frame["energy"]["residual"] is None and frame["energy"]["potential"] is None
        assert frame["joints"]["mcp"]["deg"] is None and frame["body_pos"][0] is None
        assert frame["paths"]["poison"] == [0.0, None]
        assert isinstance(frame["joints"]["pip"]["deg"], float), "有限値はそのまま"
    assert session.alive


# --------------------------------------------------------------------------- 状態表示
STATUS_KEYS = {"alive", "crashed", "paused", "speed", "tick", "realtime_factor", "step_rate", "load", "run_id",
               "run_dir", "recording", "trajectory_rows", "queue", "commands_ok", "commands_error", "frames",
               "overruns", "builds", "events", "lag_dropped"}


def test_status_fields_without_recording(make_session):
    session = make_session(paused=True)
    status = session.status()
    assert set(status) == STATUS_KEYS
    json.dumps(status, allow_nan=False)  # そのまま JSON にできる
    assert status["alive"] is True and status["crashed"] is None
    assert status["paused"] is True and status["speed"] == 1.0 and status["tick"] == 0
    assert status["run_id"] is None and status["run_dir"] is None
    assert status["recording"] is False and status["trajectory_rows"] == 0
    assert status["queue"] == 0 and status["commands_ok"] == 0 and status["commands_error"] == 0

    session.submit({"type": "pause"})
    with pytest.raises(CommandError):
        session.submit({"type": "bogus"})
    step_and_wait(session, 12)
    status = session.status()
    assert status["commands_ok"] == 2 and status["commands_error"] == 1 and status["tick"] == 12
    assert status["frames"] >= 1


def test_status_fields_with_recording(make_session):
    session = make_session(paused=True, runs=True)
    status = session.status()
    assert set(status) == STATUS_KEYS
    run = Path(status["run_dir"])
    assert run.is_dir() and run.name == status["run_id"]
    session.submit({"type": "start_recording"})
    assert session.status()["recording"] is True
    assert fresh_frame(session)["session"]["recording"] is True
    session.submit({"type": "stop_recording"})
    assert session.status()["recording"] is False


def test_status_rates_are_reported_while_running(make_session):
    session = make_session(paused=False)
    # 値の大きさは環境次第なので検証しない。約 0.5 秒ごとに更新され、進んでいれば正になることだけを見る
    wait_until(lambda: session.status()["step_rate"] > 0 and session.status()["realtime_factor"] > 0,
               what="実時間比とステップ率の更新")
    status = session.status()
    assert 0.0 <= status["load"]
    assert status["lag_dropped"] >= 0.0 and status["overruns"] >= 0


# --------------------------------------------------------------------------- 想定外の例外（スレッドの異常終了）
def test_crashed_event_is_published_before_the_crash_becomes_visible(make_session, monkeypatch):
    """``session.crashed`` を見てからイベントを読む側が、crashed イベントを取りこぼさない順序で公開する。

    逆の順序だと、``crashed`` が見えた直後にイベントを読んでも、まだ crashed イベントが無い瞬間がある
    （全テストを並べて走らせたとき、その隙間で 1 件落ちた）。
    """
    def boom(self, n=1):
        raise RuntimeError("boom in step")

    monkeypatch.setattr(Engine, "step", boom)
    session = make_session(start=False, paused=True)
    seen: list[str | None] = []
    push = session._push_events

    def spy(events):
        if any(ev.get("type") == "crashed" for ev in events):
            seen.append(session.crashed)  # イベントを出す時点で、状態としてはまだ公開していないこと
        return push(events)

    monkeypatch.setattr(session, "_push_events", spy)
    session.submit_async({"type": "step", "n": 1})
    session.start()
    wait_until(lambda: session.crashed is not None, what="異常終了の検出")
    assert seen == [None]
    assert len(events_of(session, "crashed")) == 1  # crashed が見えた時点で、もう読める
    session._thread.join(DEADLINE)


def test_crash_in_the_simulation_loop_is_contained(make_session, monkeypatch):
    def boom(self, n=1):
        raise RuntimeError("boom in step")

    monkeypatch.setattr(Engine, "step", boom)
    session = make_session(start=False, paused=True, runs=True)
    # step は後続コマンドに対する区切り: 受け付けた時点で応答を返し、進め終えるまで次のコマンドを取り出さない。
    # その step の実行中に例外が起きるので、後ろの 69 個は全て「未処理のまま残ったコマンド」になる。
    futures = [session.submit_async({"type": "step", "n": 1})]
    futures += [session.submit_async({"type": "pause"}) for _ in range(69)]
    session.start()
    thread = session._thread

    wait_until(lambda: session.crashed is not None, what="異常終了の検出")
    thread.join(DEADLINE)
    assert not thread.is_alive()
    assert "boom in step" in session.crashed
    assert session.alive is False
    status = session.status()
    assert status["alive"] is False and "boom in step" in status["crashed"]

    assert futures[0].result(DEADLINE)["paused"] is True  # step 自体は受け付け済み
    for pending in futures[1:]:  # 残りは時間切れまで待たされず、理由つきで失敗する
        with pytest.raises(RuntimeError, match="crashed"):
            pending.result(DEADLINE)

    late = session.submit_async({"type": "pause"})  # 以後のコマンドは待たせずに失敗させる
    assert late.done() and isinstance(late.exception(), RuntimeError)
    with pytest.raises(RuntimeError, match="crashed"):
        session.submit({"type": "pause"}, timeout=DEADLINE)

    crashed = events_of(session, "crashed")
    assert len(crashed) == 1 and "boom in step" in crashed[0]["detail"]
    assert session._recorder.closed, "異常終了時も記録ファイルは閉じる"
    session.latest()  # 最後のフレームは読める
    session.stop(timeout=DEADLINE)  # 異常終了後の stop も安全


# --------------------------------------------------------------------------- かつての欠陥の再発防止
# 以下は、凍結済みコアに見つけた欠陥に対して「期待する振る舞い」を書いておいたテスト。コアが直ったので通常のテストに
# 戻してある（各テストの説明が、直る前の振る舞い）。
def test_oversized_non_object_command_is_rejected_without_killing_the_sim(make_session):
    """以前: 20,000 文字を超える dict でないコマンド（文字列・配列）を記録ありのセッションに投げると、拒否の記録中に
    AttributeError が出てシミュレーションスレッドごと落ちた。"""
    session = make_session(paused=True, runs=True)
    future = session.submit_async("x" * 30_000)
    wait_until(lambda: future.done() or session.crashed is not None, what="コマンドの処理")
    assert session.crashed is None
    assert isinstance(future.exception(timeout=DEADLINE), CommandError)
    assert session.alive


def test_oversized_object_command_is_rejected_and_logged_truncated(make_session):
    """上のテストの対照: dict であれば巨大なコマンドも正しく拒否され、記録は切り詰められる。"""
    session = make_session(paused=True, runs=True)
    with pytest.raises(CommandError):
        session.submit({"type": "attach", "tissue": "x" * 30_000}, timeout=DEADLINE)
    fresh_frame(session)
    assert session.alive
    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert rows == [{"tick": 0, "command": {"type": "attach", "truncated": True}, "ok": False,
                     "error": rows[0]["error"]}]


def test_initial_build_is_counted_once(make_session):
    """以前: 初期構築を二重に数えていた（生成時に 1、最初の 'built' イベントの回収でもう 1）。"""
    session = make_session(paused=True)
    assert session.status()["builds"] == 1
    session.submit({"type": "pause"})
    fresh_frame(session)  # 初期イベントの回収が終わるまで待つ
    require(events_of(session, "built"), "初期構築のイベントが回収済みであること")
    assert session.status()["builds"] == 1
    session.submit({"type": "attach", "tissue": "edc"})
    fresh_frame(session)
    assert session.status()["builds"] == 2


def test_each_rebuild_increments_the_build_counter_by_one(make_session):
    """上のテストの対照: 増分としては作り直し 1 回につき 1 だけ増える。"""
    session = make_session(paused=True)
    session.submit({"type": "pause"})
    fresh_frame(session)
    base = session.status()["builds"]
    for i, command in enumerate(({"type": "attach", "tissue": "edc"}, {"type": "reset"},
                                 {"type": "detach", "tissue": "edc"},
                                 {"type": "load_scenario", "scenario": {"tissues": []}}), start=1):
        session.submit(command)
        fresh_frame(session)
        assert session.status()["builds"] == base + i
    session.submit({"type": "set_joint_torque", "joint": "mcp", "torque": 0.01})
    session.submit({"type": "pause"})
    fresh_frame(session)
    assert session.status()["builds"] == base + 4, "作り直さないコマンドでは増えない"


def test_step_is_a_barrier_for_the_commands_that_follow_it(make_session):
    """以前: step は「後で n ステップ進める」予約でしかなく、続けて送ったコマンドが進む前の tick で適用された
    （到着間隔しだいで tick 0 にも tick 5 にもなり、スクリプト実験の結果が不定だった）。"""
    session = make_session("04_full_finger", start=False, paused=True, runs=True)
    first = session.submit_async({"type": "step", "n": 5})
    second = session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0})
    session.start()
    first.result(DEADLINE)
    second.result(DEADLINE)
    wait_until(lambda: session.tick >= 5, what="5 ステップ進む")
    fresh_frame(session)
    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert [r["tick"] for r in rows] == [5], "投入順どおりなら、筋力変更は 5 ステップ進んだ後に適用される"


def test_long_step_does_not_block_other_commands(make_session):
    """以前: 長いコマ送りは最後まで一気に実行され、その間は pause も停止要求も効かず、フレームも配られなかった。"""
    n = 40_000
    session = make_session("01_bare", paused=True, checkpoint_interval=100)
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick > 0, what="コマ送りの開始")
    session.submit({"type": "pause"}, timeout=10 * DEADLINE)
    assert session.tick < n, "コマ送りの途中でも pause が受け付けられるはず"


def test_events_are_numbered_in_the_order_they_happened(make_session):
    """以前: 制御イベント（control）は即座に、エンジンのイベント（built / rebuilt）はループの最後にまとめて番号が
    振られ、「attach → pause」の順に適用してもイベント列では pause が先になった。"""
    session = make_session("02_passive_joints", start=False, paused=True)
    futures = [session.submit_async({"type": "attach", "tissue": "edc"}), session.submit_async({"type": "pause"})]
    session.start()
    for f in futures:
        f.result(DEADLINE)
    fresh_frame(session)
    kinds = [(e["type"], e.get("action")) for e in events_of(session)]
    assert kinds[:3] == [("built", None), ("rebuilt", None), ("control", "pause")]


def test_scene_json_stays_strict_when_the_engine_reports_non_finite_values(make_session, monkeypatch):
    """以前: シーンの JSON は素の json.dumps で作られ、非有限値が 1 つでも入ると NaN / Infinity がそのまま配信された。
    シナリオ側の入力検査で非有限値は入らないので、エンジンの戻り値に混ぜて確かめる。"""
    inject_non_finite(monkeypatch, "scene", lambda scene: scene.update(omega_max_worst=float("inf")))
    session = make_session("02_passive_joints", paused=True)
    text = session.scene()[2]
    assert "Infinity" not in text and "NaN" not in text
    strict_loads(text)


@pytest.mark.parametrize("command", [
    pytest.param({"type": "set_options", "gravity": [0.0, 0.0, float("-inf")]}, id="gravity-inf"),
    pytest.param({"type": "set_options", "gravity": [float("nan"), 0.0, 0.0]}, id="gravity-nan"),
    pytest.param({"type": "load_scenario", "scenario": {"tissues": ["edc"], "muscle_forces": {"edc": float("inf")}}},
                 id="muscle-force-inf"),
    pytest.param({"type": "set_muscle_force", "muscle": "edc", "force": float("nan")}, id="muscle-force-nan"),
])
def test_non_finite_numbers_in_commands_never_reach_the_published_json(make_session, command):
    """非有限値を含むコマンドは拒否されるか、受理されても配信される JSON（シーン・フレーム）は厳密なまま。"""
    session = make_session("04_full_finger", paused=True)
    try:
        session.submit(command, timeout=DEADLINE)
    except CommandError:
        pass
    fresh_frame(session)
    _, scene_json, _, frame_json = session.view()
    strict_loads(scene_json)
    strict_loads(frame_json)
    assert session.alive


# --------------------------------------------------------------------------- クライアントの入力で計算を止めない
@pytest.mark.parametrize(("command", "logged"), [
    pytest.param(["x" * 30_000], {"type": "<list>", "truncated": True}, id="big-list"),
    pytest.param("x" * 30_000, {"type": "<str>", "truncated": True}, id="big-string"),
    pytest.param({"type": "x" * 30_000}, {"type": "x" * 64, "truncated": True}, id="huge-type"),
    pytest.param({"type": "attach", "tissue": "\ud800"}, {"type": "attach", "unencodable": True},
                 id="surrogate-in-a-rejected-command"),
    pytest.param({"type": "kick", "joint": "mcp", "deg_s": 1.0, "note": "\udfff"},
                 {"type": "kick", "unencodable": True}, id="surrogate-in-a-valid-command"),
    pytest.param({"type": "load_scenario", "scenario": {"name": "a\ud800b", "tissues": []}},
                 {"type": "load_scenario", "unencodable": True}, id="surrogate-in-a-scenario-name"),
    pytest.param({"type": "set_muscle_force", "muscle": "edc", "force": 1.0, "extra": {1, 2}},
                 {"type": "set_muscle_force", "unserializable": True}, id="not-json"),
    pytest.param(None, None, id="none"),
    pytest.param(12345, 12345, id="number"),
])
def test_malformed_command_never_kills_a_recording_session(make_session, command, logged):
    """以前: 拒否したコマンドを記録に書くところで例外（dict でない入力の AttributeError、対になっていない
    サロゲートの UnicodeEncodeError）が漏れ、シミュレーションスレッドごと落ちた。サロゲートを含むコマンドが
    エンジンに受理された場合は、状態を変えた後で落ちた。今は適用する前に断り、記録には読める形の控えを残す。"""
    session = make_session("04_full_finger", paused=True, runs=True)
    before = session.scenario()
    future = session.submit_async(command)
    wait_until(lambda: future.done() or session.crashed is not None, what="コマンドの処理")
    assert session.crashed is None
    assert isinstance(future.exception(timeout=DEADLINE), CommandError)
    assert session.scenario() == before, "断ったコマンドは状態を変えない"
    assert step_and_wait(session, 3) == 3 and session.alive
    run = run_dir_of(session)
    session.stop(timeout=DEADLINE)
    text = (run / "commands.jsonl").read_bytes().decode("utf-8")  # どんな入力でも UTF-8 の 1 行になる
    rows = [json.loads(line) for line in text.splitlines()]
    assert len(rows) == 1 and rows[0]["ok"] is False and rows[0]["tick"] == 0 and rows[0]["error"]
    assert rows[0]["command"] == logged
    assert len(text) < 3000, "巨大な入力をそのまま記録しない"


def test_command_error_text_is_bounded(make_session):
    """拒否の理由に入力がそのまま入る場合でも、返す文面・記録する文面は 2,000 文字で切る。"""
    session = make_session(paused=True, runs=True)
    with pytest.raises(CommandError) as info:
        session.submit({"type": "attach", "tissue": "x" * 10_000}, timeout=DEADLINE)
    assert "unknown tissue" in str(info.value) and len(str(info.value)) <= 2000 and str(info.value).endswith("…")
    fresh_frame(session)
    row = read_jsonl(run_dir_of(session) / "commands.jsonl")[0]
    assert row["error"] == str(info.value) and row["command"]["tissue"] == "x" * 10_000


def test_failed_command_event_is_sanitised(make_session, monkeypatch):
    """以前: 想定外の例外で失敗したコマンドは、内容がそのまま command_failed イベントに入った
    （NaN があるとイベント列が厳密な JSON でなくなり、巨大な入力は全クライアントへそのまま配られた）。"""
    def boom(self, command):
        raise RuntimeError("boom " + "x" * 5000)

    session = make_session(paused=True, runs=True)
    with monkeypatch.context() as patch:
        patch.setattr(Engine, "apply", boom)
        for command in ({"type": "kick", "joint": "mcp", "deg_s": float("nan"), "big": float("inf")},
                        {"type": "kick", "blob": "y" * 30_000}):
            with pytest.raises(CommandError, match="internal error") as info:
                session.submit(command, timeout=DEADLINE)
            assert len(str(info.value)) < 600
    assert session.alive and session.status()["commands_error"] == 2
    failed = events_of(session, "command_failed")
    assert [e["command"] for e in failed] == [{"type": "kick", "joint": "mcp", "deg_s": None, "big": None},
                                              {"type": "kick", "truncated": True}]
    assert all(e["error"].startswith("RuntimeError('boom ") and len(e["error"]) <= 500 for e in failed)
    strict_loads(json.dumps(events_of(session), allow_nan=False))
    fresh_frame(session)
    rows = [e for e in read_jsonl(run_dir_of(session) / "events.jsonl") if e["type"] == "command_failed"]
    assert [e["command"] for e in rows] == [e["command"] for e in failed]
    assert read_jsonl(run_dir_of(session) / "commands.jsonl") == [], "適用も拒否もしていないので、コマンドの行は無い"


def test_session_stops_when_an_applied_command_cannot_be_recorded(make_session, monkeypatch):
    """記録に書けないときの扱い。拒否したコマンドの控えが書けないだけなら計算は続ける。エンジンに適用した
    コマンドを書けなかった場合は止まる（黙って続けると、再生しても再現しない記録ができあがる）。"""
    session = make_session("04_full_finger", paused=True, runs=True)
    thread = session._thread

    def disk_full(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session._recorder, "command", disk_full)
    with pytest.raises(CommandError, match="no_such_tissue"):
        session.submit({"type": "attach", "tissue": "no_such_tissue"}, timeout=DEADLINE)
    assert step_and_wait(session, 2) == 2 and session.alive

    applied = session.submit_async({"type": "kick", "joint": "mcp", "deg_s": 5.0})
    queued = session.submit_async({"type": "pause"})
    for future in (applied, queued):
        with pytest.raises(RuntimeError, match="crashed"):
            future.result(DEADLINE)
    thread.join(DEADLINE)
    assert not thread.is_alive() and "RecordingError" in session.crashed
    assert session._recorder.closed


# --------------------------------------------------------------------------- コマ送り（step）の区切りと打ち切り
def test_commands_and_steps_interleave_exactly_in_submission_order(make_session):
    """まとめて送ったスクリプト（進める・操作する・進める…）は、1 つずつ応答を待って送った場合と同じ tick で
    適用される。以前は、step の後ろのコマンドが「進む前」に適用された。"""
    kick = {"type": "kick", "joint": "dip", "deg_s": 200.0}
    force = {"type": "set_muscle_force", "muscle": "edc", "force": 7.0}
    detach = {"type": "detach", "tissue": "orl"}
    script = [{"type": "step", "n": 5}, kick, {"type": "step", "n": 7}, force, {"type": "step", "n": 3}, detach,
              {"type": "step", "n": 4}]
    session = make_session("04_full_finger", start=False, paused=True, runs=True)
    futures = [session.submit_async(command) for command in script]
    session.start()
    for future in futures:
        future.result(DEADLINE)
    wait_until(lambda: session.tick == 19, what="全ての step が終わる")
    fresh_frame(session)
    rows = read_jsonl(run_dir_of(session) / "commands.jsonl")
    assert [(r["tick"], r["command"]["type"]) for r in rows] == [(5, "kick"), (12, "set_muscle_force"), (15, "detach")]

    reference = Engine(load_scenario("04_full_finger"))  # 同じ手順を 1 つのエンジンで順に実行したもの
    for command in script:
        if command["type"] == "step":
            reference.step(command["n"])
        else:
            reference.apply(command)
    assert state_digest(session._engine) == state_digest(reference)


def test_long_step_publishes_frames_and_can_be_stopped(make_session):
    """以前: step n は n ステップを 1 かたまりで実行した。その間フレームは配られず、stop() も効かなかった
    （stop() は時間切れで戻り、スレッドは走り続けた）。"""
    n = 1_000_000
    session = make_session("01_bare", paused=True)
    thread = session._thread
    seq0 = session.latest()[0]
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.latest()[0] >= seq0 + 5, what="コマ送りの途中のフレーム配信")
    frame = session.latest()[1]
    assert 0 < frame["session"]["tick"] < n, "途中の状態が配られている"
    assert session.status()["paused"] is True
    assert session.stop(timeout=DEADLINE) is True, "コマ送りの途中でも止められる"
    assert not thread.is_alive() and session.tick < n


def test_pause_cancels_the_rest_of_a_running_step(make_session):
    """コマ送りの途中の pause は「残りを打ち切って止める」。後ろに並んだコマンドは、その後で順に適用される。"""
    n = 1_000_000
    session = make_session("04_full_finger", paused=True)
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick > 0, what="コマ送りの開始")
    pause = session.submit_async({"type": "pause"})
    force = session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0})
    assert pause.result(DEADLINE)["paused"] is True and force.result(DEADLINE)["force"] == 7.0
    tick = assert_tick_frozen(session)
    assert 0 < tick < n and session._pending_steps == 0
    assert step_and_wait(session, 3) == tick + 3, "打ち切った残りは持ち越さない"


def test_command_behind_a_running_step_waits_for_it(make_session):
    """pause 以外のコマンドは、進行中のコマ送りを打ち切らない（コマ送りが終わってから適用される）。"""
    session = make_session("04_full_finger", paused=True, runs=True)
    session.submit({"type": "step", "n": 3000}, timeout=DEADLINE)
    force = session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0})
    pause = session.submit_async({"type": "pause"})  # 先頭ではないので、打ち切りの合図にならない
    force.result(DEADLINE)
    pause.result(DEADLINE)
    assert session.tick == 3000
    fresh_frame(session)
    assert [r["tick"] for r in read_jsonl(run_dir_of(session) / "commands.jsonl")] == [3000]


def test_pause_behind_a_cancelled_command_still_cancels_a_running_step(make_session):
    """取り消し済みのコマンドは、pause が「先頭」に来るのを妨げない。

    以前: 長いコマ送りの後ろで時間切れになった（= 取り消された）コマンドが 1 つあると、その後の pause は
    先頭に来られず、コマ送りを最後まで止められなかった（100 万ステップなら数分間）。
    """
    n = 1_000_000
    session = make_session("04_full_finger", paused=True)
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick > 0, what="コマ送りの開始")
    timed_out = session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0})
    assert timed_out.cancel(), "待つ側が時間切れで取り消した状況（サーバの COMMAND_TIMEOUT と同じ）"
    pause = session.submit_async({"type": "pause"})
    assert pause.result(DEADLINE)["paused"] is True
    tick = assert_tick_frozen(session)
    assert 0 < tick < n and session._pending_steps == 0
    assert session.scenario().muscle_forces.get("edc") != 7.0, "取り消したコマンドは適用されない"


def test_cancelled_commands_do_not_keep_the_queue_full(make_session):
    """取り消し済みのコマンドは、キューの席を塞がない。

    以前: 長いコマ送りの後ろで時間切れになったコマンドがキューを埋めると（取り出しはコマ送りが終わるまで
    止まっている）、pause まで「キューが満杯」で断られ、コマ送りを止める手段が無くなった。
    """
    n, size = 1_000_000, 8
    session = make_session("04_full_finger", paused=True, command_queue=size)
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick > 0, what="コマ送りの開始")
    waiting = [session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0}) for _ in range(size)]
    assert session.status()["queue"] == size
    refused = session.submit_async({"type": "pause"})
    assert isinstance(refused.exception(DEADLINE), SessionBusy), "待っているコマンドで満杯なら、これまでどおり断る"
    assert all(f.cancel() for f in waiting), "待つ側が時間切れで取り消した状況（サーバの COMMAND_TIMEOUT と同じ）"
    pause = session.submit_async({"type": "pause"})
    assert pause.result(DEADLINE)["paused"] is True
    tick = assert_tick_frozen(session)
    assert 0 < tick < n and session.status()["queue"] == 0
    assert session.scenario().muscle_forces.get("edc") != 7.0, "取り消したコマンドは適用されない"


def test_dropping_cancelled_commands_keeps_the_order_of_the_rest(make_session):
    """満杯のキューから取り消し済みの分を取り除いても、残りのコマンドは投入した順に適用される。"""
    session = make_session(start=False, runs=True, command_queue=6)
    torques = [0.001 * (i + 1) for i in range(6)]
    futures = [session.submit_async({"type": "set_joint_torque", "joint": "mcp", "torque": t}) for t in torques]
    assert futures[1].cancel() and futures[4].cancel()
    extra = session.submit_async({"type": "set_joint_torque", "joint": "mcp", "torque": 0.5})
    assert not extra.done() and session.status()["queue"] == 5, "取り消し済みの 2 つの席が空き、新しいコマンドが入る"
    session.start()
    for future in (futures[0], futures[2], futures[3], futures[5], extra):
        future.result(DEADLINE)
    rows = read_jsonl(Path(session.status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["torque"] for r in rows] == [torques[0], torques[2], torques[3], torques[5], 0.5]


# --------------------------------------------------------------------------- 停止と、受け付けたコマンドの後始末
def test_submit_after_stop_fails_at_once(make_session):
    """以前: stop() の後に投入したコマンドは誰にも処理されず、待つ側は時間切れまで待たされた。"""
    session = make_session(paused=True)
    assert session.stop(timeout=DEADLINE) is True
    future = session.submit_async({"type": "pause"})
    assert future.done() and isinstance(future.exception(), RuntimeError)
    assert "stopped" in str(future.exception())
    with pytest.raises(RuntimeError, match="stopped"):
        session.submit({"type": "pause"}, timeout=DEADLINE)
    assert session.status()["queue"] == 0
    session.start()  # 止めたセッションは再開しない
    assert session._thread is None and not session.alive


def test_commands_left_in_the_queue_at_stop_are_answered(make_session):
    never_started = make_session(start=False, paused=True)
    futures = [never_started.submit_async({"type": "pause"}) for _ in range(5)]
    assert never_started.stop(timeout=DEADLINE) is True
    for future in futures:
        assert future.done() and "stopped" in str(future.exception())

    running = make_session("01_bare", paused=True)
    running.submit({"type": "step", "n": 1_000_000}, timeout=DEADLINE)
    wait_until(lambda: running.tick > 0, what="コマ送りの開始")
    futures = [running.submit_async({"type": "set_speed", "speed": 2.0}) for _ in range(5)]
    assert running.stop(timeout=DEADLINE) is True
    for future in futures:  # コマ送りの後ろで待っていたコマンドは、適用されずに失敗として返る
        with pytest.raises(RuntimeError, match="stopped"):
            future.result(DEADLINE)
    assert running.speed == 1.0 and running.status()["queue"] == 0


def test_cancelled_command_is_skipped_and_never_applied(make_session):
    session = make_session("04_full_finger", start=False, paused=True)
    cancelled = session.submit_async({"type": "set_muscle_force", "muscle": "edc", "force": 7.0})
    kept = session.submit_async({"type": "set_muscle_force", "muscle": "fdp", "force": 2.0})
    assert cancelled.cancel()
    session.start()
    assert kept.result(DEADLINE)["force"] == 2.0
    fresh_frame(session)
    forces = session.scenario().muscle_forces
    assert forces["fdp"] == 2.0 and forces["edc"] == load_scenario("04_full_finger").muscle_forces["edc"]
    assert session.status()["commands_ok"] == 1


def test_cancelled_commands_in_the_queue_do_not_block_the_cleanup(make_session, monkeypatch):
    """以前: 後始末（残ったコマンドを失敗として返す処理）は、取り消し済みの Future に出会うと InvalidStateError で
    止まり、その後ろのコマンドが答えの無いまま残った（応答の期限切れで取り消されたコマンドがあると起きる）。"""
    never_started = make_session(start=False, paused=True)
    futures = [never_started.submit_async({"type": "pause"}) for _ in range(4)]
    assert futures[0].cancel() and futures[2].cancel()
    assert never_started.stop(timeout=DEADLINE) is True
    assert all(f.done() for f in futures) and never_started.status()["queue"] == 0
    assert "stopped" in str(futures[1].exception()) and "stopped" in str(futures[3].exception())

    def boom(self, n=1):
        raise RuntimeError("boom in step")

    monkeypatch.setattr(Engine, "step", boom)
    crashing = make_session(start=False, paused=True)
    futures = [crashing.submit_async({"type": "step", "n": 1})]
    futures += [crashing.submit_async({"type": "pause"}) for _ in range(4)]
    assert futures[1].cancel() and futures[3].cancel()
    crashing.start()
    thread = crashing._thread
    wait_until(lambda: crashing.crashed is not None, what="異常終了の検出")
    thread.join(DEADLINE)
    assert all(f.done() for f in futures) and crashing.status()["queue"] == 0
    for future in (futures[2], futures[4]):
        with pytest.raises(RuntimeError, match="crashed"):
            future.result(DEADLINE)


def test_stop_that_times_out_leaves_the_run_open_until_the_thread_ends(make_session, monkeypatch):
    """以前: stop() は、時間内にスレッドが止まらなくても実行記録を閉じた。走り続けているスレッドは、
    閉じたファイルへの書き込みで落ちた。今は False を返し、記録はスレッドが終わるときに閉じる。"""
    entered, gate = threading.Event(), threading.Event()
    real_step = Engine.step

    def slow_step(self, n=1):
        entered.set()
        assert gate.wait(4 * DEADLINE), "テストが門を開けなかった"
        return real_step(self, n)

    session = make_session("01_bare", paused=True, runs=True, checkpoint_interval=1000)
    thread, run = session._thread, run_dir_of(session)
    monkeypatch.setattr(Engine, "step", slow_step)
    try:
        session.submit({"type": "step", "n": 10}, timeout=DEADLINE)
        wait_until(entered.is_set, what="ステップの開始")
        assert session.stop(timeout=0.2) is False
        assert thread.is_alive() and session._thread is thread
        assert not session._recorder.closed, "走っているスレッドが使っている記録は閉じない"
        refused = session.submit_async({"type": "pause"})
        assert refused.done() and "stopped" in str(refused.exception())
    finally:
        gate.set()
    assert session.stop(timeout=DEADLINE) is True, "もう一度呼べば、続きを待てる"
    assert not thread.is_alive() and session.crashed is None and session._recorder.closed
    rows = read_jsonl(run / "checkpoints.jsonl")  # 最後まで正常に閉じられている（最終チェックポイントがある）
    assert len(rows) == 1 and rows[0]["final"] is True and rows[0]["tick"] == session.tick > 0


# --------------------------------------------------------------------------- 設定の検査・初期イベント・シーンの更新
@pytest.mark.parametrize(("field", "value"), [
    ("frame_hz", 0), ("frame_hz", -1.0), ("frame_hz", float("nan")), ("frame_hz", float("inf")), ("frame_hz", 5000),
    ("frame_hz", "60"), ("frame_hz", True), ("trajectory_hz", 0), ("trajectory_hz", float("inf")), ("slice_wall", 0),
    ("chunk_sim", 0), ("chunk_sim", float("nan")), ("max_lag", -1), ("max_lag", float("nan")), ("event_buffer", 0),
    ("command_queue", 0), ("checkpoint_interval", 0), ("checkpoint_interval", 1.5), ("checkpoint_interval", True),
])
def test_session_config_is_validated_before_anything_starts(tmp_path, field, value):
    """以前: frame_hz = 0 などはそのまま受け取り、開始直後に計算スレッドが ZeroDivisionError で落ちた。"""
    with pytest.raises(ValueError, match=field):
        SimSession(load_scenario("01_bare"), config=SessionConfig(**{field: value}), runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists(), "設定が不正なら、記録も作り始めない"


def test_session_config_accepts_the_edges_of_the_ranges():
    SessionConfig(frame_hz=1000, trajectory_hz=0.5, max_lag=0, event_buffer=1, command_queue=1,
                  checkpoint_interval=1).validate()
    SessionConfig().validate()


def test_initial_build_event_is_visible_before_the_first_command(make_session):
    """以前: エンジンの最初の 'built' イベント（積分設定や警告が載る）は、最初のコマンドかステップまで回収されず、
    一時停止で起動したサーバではイベント列にも記録にも現れなかった。"""
    session = make_session(start=False, paused=True, runs=True)
    built = events_of(session)
    assert [e["type"] for e in built] == ["built"] and built[0]["seq"] == 1 and built[0]["tick"] == 0
    assert session.status()["builds"] == 1 and session.status()["events"] == 1
    assert [e["type"] for e in read_jsonl(run_dir_of(session) / "events.jsonl")] == ["built"]
    session.start()
    assert_tick_frozen(session)
    assert [e["type"] for e in events_of(session)] == ["built"], "開始しても重ねて出ない"


def test_scene_follows_scenario_changes_that_do_not_rebuild_the_model(make_session):
    """以前: シーンはエポックが変わったときにしか作り直されず、筋力などを変えても scene.scenario が古いままだった。"""
    session = make_session("04_full_finger", paused=True)
    epoch0, scene0, _ = session.scene()
    session.submit({"type": "set_muscle_force", "muscle": "edc", "force": 3.5}, timeout=DEADLINE)
    fresh_frame(session)
    epoch, scene, text = session.scene()
    assert epoch == epoch0, "モデルは作り直していない"
    assert scene0["scenario"]["muscle_forces"]["edc"] != 3.5
    assert scene["scenario"]["muscle_forces"]["edc"] == 3.5
    assert scene["scenario"] == session.scenario().model_dump(mode="json")
    assert strict_loads(text)["scenario"] == scene["scenario"]


def test_scene_and_frame_follow_a_model_hash_that_changes_without_a_rebuild(make_session):
    """保持角の駆動が目標に届くと、エンジンはエポックを変えずにモデルの識別子を取り直す。

    以前: シーンはエポックかシナリオが変わったときにしか作り直されず、駆動の途中で取った識別子が残った
    （到達した後のモデルは、いまのシナリオから作り直したものと同じなのに、識別子だけが違って見えた）。
    """
    from fingersim.model.build import build_model

    session = make_session("04_full_finger", paused=True)
    session.submit({"type": "lock_joint", "joint": "pip", "deg": 20.0}, timeout=DEADLINE)
    session.submit({"type": "lock_joint", "joint": "pip", "deg": 60.0, "rate_deg_s": 3600.0}, timeout=DEADLINE)
    fresh_frame(session)
    epoch0, driving, _ = session.scene()
    settled = build_model(session.scenario()).model_hash
    assert driving["model_hash"] != settled, "前提: 駆動の途中の識別子は、到達後のものと違う"
    session.submit({"type": "step", "n": 200}, timeout=DEADLINE)  # 40° を 3600°/s で: 約 111 ステップ
    wait_until(lambda: events_of(session, "lock_reached"), what="保持角の到達")
    frame = fresh_frame(session)
    epoch, scene, text = session.scene()
    assert epoch == epoch0, "モデルは作り直していない"
    assert scene["model_hash"] == settled
    assert strict_loads(text)["model_hash"] == settled
    assert frame["diag"]["model_hash"] == settled, "接続中のクライアントは、フレームでいまの識別子を受け取る"


def test_crash_text_is_always_encodable(make_session, monkeypatch):
    """異常終了の文言（例外のメッセージ）に単独のサロゲートが入っていても、状態を UTF-8 の JSON にできる。

    以前は文言がそのまま ``crashed`` に入り、それを返す /readyz と /api/v1/status が 500 になった。
    """
    def boom(self, n=1):
        raise RuntimeError("bad text \ud800 in step")

    monkeypatch.setattr(Engine, "step", boom)
    session = make_session(paused=False)
    wait_until(lambda: session.crashed is not None, what="異常終了の検出")
    assert session.crashed == "RuntimeError: bad text \\ud800 in step"
    status = session.status()
    assert json.loads(json.dumps(status, ensure_ascii=False).encode("utf-8"))["crashed"] == session.crashed
    _, events = session.events_since(0)
    assert events[-1]["type"] == "crashed" and events[-1]["detail"] == session.crashed
    assert "\ud800" in session.crash_traceback, "元の文言はトレースバックに残る（応答には出さない）"
