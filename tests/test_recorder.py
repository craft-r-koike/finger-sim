"""実行記録（run ディレクトリ）と再生（replay）による再現性検証のテスト。

方針
    * コマンドを適用する tick を正確に決めたい検証は「一時停止 + step」で記録を作る
      （:func:`record_script`）。自走中の記録は tick が成り行きになるので、別のテストで扱う。
    * 改ざん検出は、1 度だけ作った手本の記録（モジュール共有）を写して書き換える。
    * コアに欠陥を見つけたら、期待する振る舞いを書いたテストを xfail(strict=True) で残す。このファイルの分は
      全て直ったので、通常のテストに戻してある（末尾「かつての欠陥の再発防止」）。
    * 記録形式 2 では、チェックポイントの行が「それまでに適用したコマンド数」（commands）を持ち、記録を閉じる
      ときに最終チェックポイント（final）が加わる。形式 1（どちらも無い）の読み方は、手本の記録から作った
      旧形式の写し（:func:`legacy_copy`）で確かめる。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import platform
import re
import shutil
import sys
import time
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

import fingersim
from fingersim.model.build import build_model
from fingersim.model.scenario import Scenario
from fingersim.scenarios import load_scenario
from fingersim.sim import recorder as recorder_module
from fingersim.sim.diagnostics import HealthMonitor
from fingersim.sim.engine import CommandError, Engine, EngineConfig
from fingersim.sim.recorder import (
    DEFAULT_CHECKPOINT_INTERVAL,
    RUN_FORMAT,
    ReplayResult,
    RunRecorder,
    environment_info,
    replay,
    state_digest,
)
from fingersim.sim.session import SessionConfig, SimSession

DEADLINE = 30.0  # ポーリングの期限 [s]
RUN_FILES = {"manifest.json", "scenario.yaml", "model.xml", "commands.jsonl", "events.jsonl", "checkpoints.jsonl"}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------- 補助
def wait_until(pred, timeout: float = DEADLINE, what: str = "condition"):
    end = time.monotonic() + timeout
    while True:
        value = pred()
        if value:
            return value
        if time.monotonic() >= end:
            pytest.fail(f"{timeout:.0f} 秒待っても満たされなかった: {what}")
        time.sleep(0.002)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    path.write_bytes(text.encode("utf-8"))


def fresh_frame(session: SimSession) -> dict:
    """この呼び出しより後に配信されたフレーム（直前のコマンドの後処理まで終わっている）。"""
    seq0 = session.latest()[0]
    wait_until(lambda: session.latest()[0] > seq0, what="新しいフレームの配信")
    return session.latest()[1]


def step_and_wait(session: SimSession, n: int) -> int:
    """一時停止中のセッションを n ステップ進め、進み終わるまで待つ。"""
    target = session.tick + n
    session.submit({"type": "step", "n": n}, timeout=DEADLINE)
    wait_until(lambda: session.tick >= target or session.latest()[1]["diag"]["halted"] or session.crashed,
               what=f"tick が {target} に達する")
    if session.crashed is not None or session.tick != target:
        pytest.fail(f"step {n}: tick {session.tick} で止まった（目標 {target}、"
                    f"halted={session.latest()[1]['diag']['halted']}、crashed={session.crashed}）")
    return target


def open_session(base: Path, scenario: str | Scenario = "04_full_finger", *, paused: bool = True,
                 engine_config: EngineConfig | None = None, **config) -> SimSession:
    sc = scenario if isinstance(scenario, Scenario) else load_scenario(scenario)
    session = SimSession(sc, config=SessionConfig(start_paused=paused, **config), engine_config=engine_config,
                         runs_dir=base)
    session.start()
    return session


def close_session(session: SimSession) -> Path:
    run = Path(session.status()["run_dir"])
    thread = session._thread
    session.stop(timeout=DEADLINE)
    assert thread is None or not thread.is_alive()
    return run


def record_script(base: Path, scenario: str | Scenario, script: list, *, checkpoint_interval: int = 64,
                  allow_commands_on_checkpoints: bool = False, **kwargs) -> Path:
    """一時停止した記録ありセッションで ``script`` を順に実行し、止めてから run ディレクトリを返す。

    ``script`` の要素: 整数 n（n ステップ進める）またはコマンド（dict）。不正なコマンドは拒否されたまま進む。
    """
    session = open_session(base, scenario, checkpoint_interval=checkpoint_interval, **kwargs)
    try:
        for item in script:
            if isinstance(item, int):
                step_and_wait(session, item)
            else:
                try:
                    session.submit(item, timeout=DEADLINE)
                except CommandError:
                    pass
        fresh_frame(session)
    finally:
        run = close_session(session)
    if not allow_commands_on_checkpoints:
        # 台本の確認: 同じ tick の中の順序（チェックポイントが先かコマンドが先か）に依る検証は、専用のテスト
        # （allow_commands_on_checkpoints=True）だけで行う。ほかの台本は順序に依らないようにしておく
        collisions = [r["tick"] for r in read_jsonl(run / "commands.jsonl")
                      if r["ok"] and r["tick"] > 0 and r["tick"] % checkpoint_interval == 0]
        if collisions:
            pytest.fail(f"台本の誤り: チェックポイントと同じ tick {collisions} にコマンドがある")
    return run


def assert_replay_ok(run: Path) -> ReplayResult:
    result = replay(run)
    assert result.ok, result.as_dict()
    assert result.mismatches == []
    commands = read_jsonl(run / "commands.jsonl")
    checkpoints = read_jsonl(run / "checkpoints.jsonl")
    assert result.commands == len([c for c in commands if c["ok"]])
    assert result.checkpoints == len(checkpoints)
    last = max([c["tick"] for c in commands if c["ok"]] + [c["tick"] for c in checkpoints], default=0)
    assert result.ticks == last
    assert result.run_dir == str(run)
    return result


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """MuJoCo の警告ログ（MUJOCO_LOG.TXT）などをリポジトリ直下に残さない。"""
    monkeypatch.chdir(tmp_path)


#: 手本の記録の台本（64 tick ごとのチェックポイントと重ならない tick でコマンドを打つ）
BASE_SCRIPT = [
    30, {"type": "set_muscle_force", "muscle": "edc", "force": 6.0},
    45, {"type": "kick", "joint": "dip", "deg_s": 300.0},
    50, {"type": "detach", "tissue": "orl"},
    140, {"type": "set_joint_torque", "joint": "pip", "torque": 0.02},
    200,
]
BASE_INTERVAL = 64
BASE_TICKS = 465


@pytest.fixture(scope="module")
def base_run(tmp_path_factory) -> Path:
    """改ざんテストの手本にする記録（読み取り専用。書き換えるテストは :func:`run_copy` を使う）。"""
    base = tmp_path_factory.mktemp("base")
    with pytest.MonkeyPatch.context() as patch:  # 関数単位の _isolated_cwd より先に動くので、ここでも移動しておく
        patch.chdir(base)
        run = record_script(base, "04_full_finger", BASE_SCRIPT, checkpoint_interval=BASE_INTERVAL)
        assert_replay_ok(run)
    return run


@pytest.fixture
def run_copy(base_run, tmp_path) -> Path:
    target = tmp_path / "copy" / base_run.name
    shutil.copytree(base_run, target)
    return target


# --------------------------------------------------------------------------- run ディレクトリの構成
def test_run_directory_layout(tmp_path):
    session = open_session(tmp_path / "runs")
    try:
        status = session.status()
        run = Path(status["run_dir"])
        assert run.parent == tmp_path / "runs" and run.name == status["run_id"]
        # 開始時点で一式そろっている。時系列（trajectory.jsonl）は記録を開始するまで作らない
        assert {p.name for p in run.iterdir()} == RUN_FILES
        assert re.fullmatch(r"\d{8}-\d{6}-[a-z0-9_-]+-[0-9a-f]{6}", run.name), run.name
        step_and_wait(session, 10)
    finally:
        assert close_session(session) == run
    assert {p.name for p in run.iterdir()} == RUN_FILES
    for name in ("commands.jsonl", "events.jsonl", "checkpoints.jsonl"):
        data = (run / name).read_bytes()
        assert b"\r" not in data, f"{name}: 改行は OS に依らず LF"
        for line in data.decode("utf-8").splitlines():
            json.loads(line)


def test_manifest_fields(tmp_path):
    scenario = load_scenario("04_full_finger")
    session = open_session(tmp_path, scenario, checkpoint_interval=128,
                           engine_config=EngineConfig(ramp_time=0.05, monitor=False))
    run = close_session(session)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["format"] == RUN_FORMAT == 2
    assert manifest["run_id"] == run.name
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", manifest["created_utc"])
    assert manifest["environment"] == environment_info()
    assert manifest["environment"] == {
        "fingersim": fingersim.__version__, "mujoco": mujoco.__version__, "numpy": np.__version__,
        "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
    }
    digest = hashlib.sha256(scenario.model_dump_json().encode("utf-8")).hexdigest()
    assert manifest["scenario_sha256"] == digest
    assert run.name.endswith(digest[:6])
    assert manifest["model_hash"] == build_model(scenario).model_hash
    assert SHA256.match(manifest["model_hash"])
    assert manifest["checkpoint_interval"] == 128
    # 再生に要るエンジン設定は全項目を残す（落とした項目は再生側が既定値で走ってしまう）
    assert manifest["engine_config"] == dataclasses.asdict(EngineConfig(ramp_time=0.05, monitor=False))
    assert set(manifest["engine_config"]) == {f.name for f in dataclasses.fields(EngineConfig)}


def test_default_checkpoint_interval_is_recorded(tmp_path):
    session = SimSession(load_scenario("01_bare"), runs_dir=tmp_path)
    run = Path(session.status()["run_dir"])
    session.stop()
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["checkpoint_interval"] == DEFAULT_CHECKPOINT_INTERVAL == SessionConfig().checkpoint_interval


def test_scenario_and_model_snapshots_reproduce_the_start_state(tmp_path):
    scenario = load_scenario("05_mallet_finger")  # 日本語の名前・説明、組織の調整値を含む
    run = record_script(tmp_path, scenario, [5, {"type": "detach", "tissue": "fds"}, 5])
    # 途中でモデルを変えても、保存されているのは「開始時」のシナリオとモデル
    assert Scenario.from_yaml(run / "scenario.yaml") == scenario
    assert "槌指" in (run / "scenario.yaml").read_text(encoding="utf-8")
    built = build_model(scenario)
    model = mujoco.MjModel.from_xml_path(str(run / "model.xml"))  # 他のツールでそのまま開ける
    assert (model.nq, model.nv, model.ntendon, model.nu) == (built.model.nq, built.model.nv, built.model.ntendon,
                                                             built.model.nu)
    assert model.opt.timestep == built.model.opt.timestep
    assert model.opt.integrator == built.model.opt.integrator


def test_run_id_is_ascii_even_for_a_japanese_scenario_name(tmp_path):
    scenario = Scenario(name="槌指（テスト）／ run", tissues=[])
    session = SimSession(scenario, runs_dir=tmp_path)
    run_id = session.status()["run_id"]
    session.stop()
    assert run_id.isascii() and re.fullmatch(r"\d{8}-\d{6}-[a-z0-9_-]+-[0-9a-f]{6}", run_id)
    assert (tmp_path / run_id / "manifest.json").is_file()


@pytest.mark.parametrize(("name", "slug"), [
    ("04 全組織（屈筋と伸筋の釣り合い）", "04"),
    ("My Run_1", "my-run_1"),
    ("全組織", "run"),
    ("", "run"),
    ("../../etc/passwd", "etc-passwd"),
    ("a" * 100, "a" * 32),
])
def test_slug_is_a_safe_directory_name(name, slug):
    assert recorder_module._slug(name) == slug


# --------------------------------------------------------------------------- コマンドとイベントの記録
def test_commands_jsonl_records_tick_command_and_ok(tmp_path):
    first = {"type": "set_muscle_force", "muscle": "edc", "force": 6.0}
    second = {"type": "attach", "tissue": "fds"}  # 既に付いている -> 変化なしだが「適用されたコマンド」
    third = {"type": "kick", "joint": "mcp", "deg_s": 100.0}
    run = record_script(tmp_path, "04_full_finger", [first, 30, second, 25, third, 10])
    assert read_jsonl(run / "commands.jsonl") == [
        {"tick": 0, "command": first, "ok": True},
        {"tick": 30, "command": second, "ok": True},
        {"tick": 55, "command": third, "ok": True},
    ]


def test_rejected_commands_are_logged_with_the_reason_and_not_replayed(tmp_path):
    good = {"type": "kick", "joint": "pip", "deg_s": 150.0}
    bad = [
        {"type": "attach", "tissue": "no_such_tissue"},
        {"type": "set_joint_torque", "joint": "mcp", "torque": 999.0},
        {"type": "no_such_command"},
        {"type": "step", "n": 0},  # 制御コマンドでも、拒否されたものは残す
        None,
    ]
    run = record_script(tmp_path, "04_full_finger", [20, bad[0], bad[1], good, 30, bad[2], bad[3], bad[4], 30])
    rows = read_jsonl(run / "commands.jsonl")
    assert [(r["tick"], r["ok"]) for r in rows] == [(20, False), (20, False), (20, True), (50, False), (50, False),
                                                    (50, False)]
    rejected = [r for r in rows if not r["ok"]]
    assert [r["command"] for r in rejected] == bad
    assert all(isinstance(r["error"], str) and r["error"] for r in rejected)
    assert "error" not in rows[2]

    result = assert_replay_ok(run)
    assert result.commands == 1, "再生するのは適用されたコマンドだけ"


def test_accepted_control_commands_are_not_in_commands_jsonl(tmp_path):
    """pause / step / set_speed などは物理に影響しないので、再生対象のコマンド列には入れない（イベントには残る）。"""
    run = record_script(tmp_path, "02_passive_joints", [
        {"type": "pause"}, {"type": "set_speed", "speed": 2.0}, 10, {"type": "start_recording"},
        {"type": "stop_recording"}, {"type": "resume"}, {"type": "pause"}])
    assert read_jsonl(run / "commands.jsonl") == []
    control = [e["action"] for e in read_jsonl(run / "events.jsonl") if e["type"] == "control"]
    assert control == ["pause", "set_speed", "step", "start_recording", "stop_recording", "resume", "pause"]


def test_events_jsonl_matches_the_session_event_stream(tmp_path):
    session = open_session(tmp_path, "02_passive_joints", checkpoint_interval=64)
    try:
        session.submit({"type": "attach", "tissue": "edc"})
        step_and_wait(session, 40)
        session.submit({"type": "detach", "tissue": "edc"})
        session.submit({"type": "reset"})
        step_and_wait(session, 40)
        fresh_frame(session)
        last, items = session.events_since(0)
    finally:
        run = close_session(session)
    rows = read_jsonl(run / "events.jsonl")
    assert len(rows) == last == len(items)
    delivered = json.loads(json.dumps(items))  # タプルなど JSON で表せない型の違いをならす
    assert rows == [{k: v for k, v in e.items() if k != "seq"} for e in delivered], "順序も内容も配信と同じ"
    assert [r["type"] for r in rows if r["type"] in ("built", "rebuilt", "reset")] == ["built", "rebuilt", "rebuilt",
                                                                                         "reset"]
    assert all(isinstance(r["tick"], int) for r in rows)


# --------------------------------------------------------------------------- チェックポイント
def test_checkpoints_are_taken_at_exact_multiples_of_the_interval(tmp_path):
    # 刻み方がばらばらでも、境界をまたぐ step でも、必ず 64 の倍数ちょうどで取る
    run = record_script(tmp_path, "04_full_finger", [10, 100, 37, 1, 200, 63, 1], checkpoint_interval=64)
    rows = read_jsonl(run / "checkpoints.jsonl")
    assert [r["tick"] for r in rows] == [64, 128, 192, 256, 320, 384, 412]  # 合計 412 tick。最後は閉じるときの分
    assert [bool(r.get("final")) for r in rows] == [False] * 6 + [True]
    # 実際の刻みは、積分法 "auto" の判断でシナリオの指定値より細かくなり得る（指定値ではなく、組み立てたモデルの値で照合する）
    scenario = load_scenario("04_full_finger")
    dt = build_model(scenario).timestep
    assert 0.0 < dt <= scenario.options.timestep
    for r in rows:
        assert set(r) - {"final"} == {"tick", "epoch", "step", "time", "sha256", "commands"}
        assert r["commands"] == 0  # コマンドを 1 つも打っていない
        assert SHA256.match(r["sha256"])
        assert r["epoch"] == 0 and r["step"] == r["tick"]
        assert r["time"] == pytest.approx(r["tick"] * dt, rel=1e-9)
    assert len({r["sha256"] for r in rows}) == len(rows)


def test_checkpoint_ticks_keep_counting_across_reset_and_rebuild(tmp_path):
    run = record_script(tmp_path, "04_full_finger", [
        70, {"type": "reset"}, 100, {"type": "detach", "tissue": "fds"}, 60], checkpoint_interval=50)
    rows = read_jsonl(run / "checkpoints.jsonl")
    assert [r["tick"] for r in rows] == [50, 100, 150, 200, 230]  # tick は通算（リセットでも戻らない）
    assert [r["step"] for r in rows] == [50, 30, 80, 130, 160]  # エンジンのステップ数はリセットで 0 に戻る
    assert [r["epoch"] for r in rows] == [0, 1, 1, 2, 2]
    assert [r["commands"] for r in rows] == [0, 1, 1, 2, 2]  # その時点までに適用したコマンドの数（70: reset、170: detach）
    assert [bool(r.get("final")) for r in rows] == [False, False, False, False, True]
    assert_replay_ok(run)


def test_checkpoint_digest_equals_an_independently_stepped_engine(tmp_path):
    run = record_script(tmp_path, "04_full_finger", [200], checkpoint_interval=64)
    engine = Engine(load_scenario("04_full_finger"))
    for row in read_jsonl(run / "checkpoints.jsonl"):
        engine.step(row["tick"] - engine.step_count)
        assert engine.step_count == row["tick"]
        assert state_digest(engine) == row["sha256"]
        assert engine.time == row["time"]


def test_checkpoints_of_a_free_running_session_have_no_gaps(tmp_path):
    interval = 250
    session = open_session(tmp_path, "02_passive_joints", paused=False, checkpoint_interval=interval)
    try:
        wait_until(lambda: session.tick >= 6 * interval + 10, what="自走で 6 区間ぶん進む")
        session.submit({"type": "pause"})
        fresh_frame(session)
        final_tick = session.tick
    finally:
        run = close_session(session)
    rows = read_jsonl(run / "checkpoints.jsonl")
    ticks = [r["tick"] for r in rows if not r.get("final")]
    assert ticks == [interval * k for k in range(1, final_tick // interval + 1)]
    assert len(ticks) >= 6
    # 閉じるときの最終チェックポイントは、止めた時点の tick に 1 つだけ（周期の分とちょうど重なったら重ねて書かない）
    finals = [r["tick"] for r in rows if r.get("final")]
    assert finals == ([] if final_tick % interval == 0 else [final_tick])
    assert rows[-1]["tick"] == final_tick
    assert_replay_ok(run)


def test_state_digest_covers_state_and_epoch():
    scenario = load_scenario("04_full_finger")
    a, b = Engine(scenario), Engine(scenario)
    assert SHA256.match(state_digest(a))
    assert state_digest(a) == state_digest(b)
    a.step(1)
    assert state_digest(a) != state_digest(b)
    b.step(1)
    assert state_digest(a) == state_digest(b)

    # 積分状態が同じでも、モデルを作り直した回数（エポック）が違えば別物として扱う
    fresh, again = Engine(scenario), Engine(scenario)
    again.apply({"type": "reset"})
    assert again.epoch == 1 and np.array_equal(fresh.state_vector(), again.state_vector())
    assert state_digest(fresh) != state_digest(again)


# --------------------------------------------------------------------------- 再生
def test_replay_of_a_plain_run(base_run):
    result = assert_replay_ok(base_run)
    assert result.checkpoints == BASE_TICKS // BASE_INTERVAL + 1 == 8  # 周期の 7 個 + 閉じるときの 1 個
    assert result.commands == 4
    assert result.ticks == BASE_TICKS  # 最終チェックポイントがあるので、最後の tick まで照合する
    assert result.notes == []
    assert result.as_dict() == {"run_dir": str(base_run), "ok": True, "ticks": BASE_TICKS, "commands": 4,
                                "checkpoints": 8, "mismatches": [], "notes": [],
                                "verified_tick": BASE_TICKS, "unverified_commands": 0}
    json.dumps(result.as_dict(), allow_nan=False)


def test_replay_is_repeatable_and_does_not_modify_the_run(base_run):
    before = {p.name: p.read_bytes() for p in base_run.iterdir()}
    first = replay(base_run).as_dict()
    second = replay(str(base_run)).as_dict()  # 文字列のパスでもよい
    assert first == second and first["ok"]
    assert {p.name: p.read_bytes() for p in base_run.iterdir()} == before


def test_replay_with_every_kind_of_physics_command(tmp_path):
    """組織の付け外し・筋力・関節の保持と解除・姿勢・外力・リセット・シナリオ読込・設定変更を含む記録が再生できる。"""
    script = [
        30, {"type": "set_muscle_force", "muscle": "edc", "force": 6.0},
        45, {"type": "detach", "tissue": "central_slip"},
        50, {"type": "attach", "tissue": "central_slip"},  # ソフトアタッチ（剛性の立ち上げ）中の区間を含む
        33, {"type": "set_tissue_setting", "tissue": "terminal_tendon", "slack_mm": 2.0},
        21, {"type": "lock_joint", "joint": "pip", "deg": 30.0, "rate_deg_s": 360.0},  # 保持角を駆動中
        90, {"type": "lock_joint", "joint": "mcp"},
        17, {"type": "unlock_joint", "joint": "mcp"},
        40, {"type": "set_joint_torque", "joint": "dip", "torque": 0.01},
        25, {"type": "kick", "joint": "dip", "deg_s": 200.0},
        31, {"type": "unlock_joint", "joint": "pip"}, {"type": "set_pose", "pose_deg": {"pip": 15.0}},
        20, {"type": "set_tissues", "tissues": ["joint_viscosity", "edc", "central_slip", "fdp"]},
        24, {"type": "reset"},
        70, {"type": "load_scenario", "scenario": load_scenario("03_extensor_mechanism").model_dump(mode="json")},
        55, {"type": "set_options", "timestep": 0.0001},
        80,
    ]
    run = record_script(tmp_path, "04_full_finger", script, checkpoint_interval=64)
    commands = read_jsonl(run / "commands.jsonl")
    assert all(c["ok"] for c in commands), [c for c in commands if not c["ok"]]
    kinds = {c["command"]["type"] for c in commands}
    assert kinds == {"set_muscle_force", "detach", "attach", "set_tissue_setting", "lock_joint", "unlock_joint",
                     "set_joint_torque", "kick", "set_pose", "set_tissues", "reset", "load_scenario", "set_options"}
    result = assert_replay_ok(run)
    assert result.commands == len(commands) == 15
    assert result.checkpoints == 631 // 64 + 1 and result.ticks == result.verified_tick == 631


def test_replay_of_a_free_running_session_with_live_commands(tmp_path):
    """自走中（コマンドの適用 tick が成り行き）に操作した記録も、そのまま再生できる。"""
    interval = 997  # 自走の進み方（1 回 10 ステップ前後）と揃いにくい値
    session = open_session(tmp_path, "04_full_finger", paused=False, checkpoint_interval=interval)
    commands = [
        {"type": "set_muscle_force", "muscle": "fdp", "force": 3.0},
        {"type": "detach", "tissue": "terminal_tendon"},
        {"type": "lock_joint", "joint": "mcp", "deg": 20.0},
        {"type": "attach", "tissue": "terminal_tendon"},
        {"type": "kick", "joint": "dip", "deg_s": 100.0},
        {"type": "unlock_joint", "joint": "mcp"},
        {"type": "reset"},
        {"type": "set_muscle_force", "muscle": "edc", "force": 2.0},
    ]
    try:
        for command in commands:
            mark = session.tick
            wait_until(lambda mark=mark: session.tick >= mark + 150, what="次のコマンドまで進む")
            session.submit(command, timeout=DEADLINE)
        mark = session.tick
        wait_until(lambda: session.tick >= mark + interval, what="最後のコマンドの後にチェックポイントを 1 つ以上取る")
        session.submit({"type": "pause"})
        fresh_frame(session)
        assert session.latest()[1]["diag"]["halted"] is None
    finally:
        run = close_session(session)

    rows = read_jsonl(run / "commands.jsonl")
    assert [r["command"] for r in rows] == commands and all(r["ok"] for r in rows)
    assert len(read_jsonl(run / "checkpoints.jsonl")) >= 2
    result = replay(run)  # コマンドがたまたまチェックポイントと同じ tick に適用されていても一致する
    assert result.ok, result.as_dict()
    assert result.commands == len(commands) and result.unverified_commands == 0


def test_replay_of_a_run_that_halted_and_was_recovered(tmp_path, monkeypatch):
    """停止したステップは tick に数えない。その約束どおりなら、停止 → リセットを含む記録も再生で一致する。"""
    trigger = []
    original = HealthMonitor.check

    def check(self, data):  # 合図があれば次のステップで「発散を検出した」ことにする
        if trigger:
            trigger.clear()
            return "forced_for_test"
        return original(self, data)

    monkeypatch.setattr(HealthMonitor, "check", check)
    session = open_session(tmp_path, "04_full_finger", checkpoint_interval=50)
    try:
        step_and_wait(session, 20)
        session.submit({"type": "kick", "joint": "dip", "deg_s": 100.0})
        trigger.append(True)
        session.submit({"type": "step", "n": 10})
        wait_until(lambda: session.latest()[1]["diag"]["halted"], what="停止の検出")
        fresh_frame(session)
        assert session.tick == 20
        session.submit({"type": "set_muscle_force", "muscle": "fdp", "force": 2.0})  # 停止中のコマンドも記録される
        session.submit({"type": "reset"})
        step_and_wait(session, 130)
    finally:
        run = close_session(session)
    assert [(r["tick"], r["command"]["type"]) for r in read_jsonl(run / "commands.jsonl")] == [
        (20, "kick"), (20, "set_muscle_force"), (20, "reset")]
    assert [e["type"] for e in read_jsonl(run / "events.jsonl")].count("halted") == 1
    assert [r["tick"] for r in read_jsonl(run / "checkpoints.jsonl")] == [50, 100, 150]
    assert_replay_ok(run)


def test_replay_of_a_run_with_a_real_divergence(tmp_path):
    session = open_session(tmp_path, "04_full_finger", checkpoint_interval=50)
    try:
        step_and_wait(session, 20)
        try:
            session.submit({"type": "set_options", "integrator": "RK4", "timestep": 0.005})  # 硬い系 + 粗い陽解法
        except CommandError as e:
            # 黙って飛ばすと「本物の発散を含む記録の再生」が未検証になるので、前提が変わったら失敗させる
            pytest.fail(f"テストの前提が崩れている: 不安定な積分設定が拒否された（{e}）。発散させる別の方法に書き換えること")
        session.submit({"type": "step", "n": 200})
        wait_until(lambda: session.latest()[1]["diag"]["halted"] or session.tick >= 220, what="発散の検出")
        fresh_frame(session)
        if not session.latest()[1]["diag"]["halted"]:
            pytest.fail("テストの前提が崩れている: この設定（RK4・刻み 5 ms）で発散しなくなった。発散させる別の方法に書き換えること")
        halted_tick = session.tick
        session.submit({"type": "set_options", "integrator": "auto", "timestep": 0.0002})
        session.submit({"type": "reset"})
        step_and_wait(session, 130)
    finally:
        run = close_session(session)
    rows = read_jsonl(run / "commands.jsonl")
    assert [r["tick"] for r in rows] == [20, halted_tick, halted_tick]
    result = replay(run)  # 停止した tick がチェックポイントと重なっていても一致する
    assert result.ok, result.as_dict()
    assert result.checkpoints == len(read_jsonl(run / "checkpoints.jsonl")) >= 2


@pytest.mark.parametrize("engine_config", [
    pytest.param(EngineConfig(ramp_time=0.05), id="ramp_time"),
    pytest.param(EngineConfig(ramp_time=0.0), id="no-ramp"),
    pytest.param(EngineConfig(monitor=False), id="monitor-off"),
    # 以前は manifest に relax_nodes が残らず、再生が既定値（True）で走って最初のチェックポイントから合わなかった
    pytest.param(EngineConfig(relax_nodes=False), id="relax_nodes-off"),
])
def test_replay_honours_the_recorded_engine_config(tmp_path, engine_config):
    # 03 は初期姿勢が基準姿勢と違うので、結節点の釣り合わせの有無で初期状態が変わる
    run = record_script(tmp_path, "03_extensor_mechanism", [
        30, {"type": "detach", "tissue": "orl"}, {"type": "attach", "tissue": "orl"}, 130],
        checkpoint_interval=50, engine_config=engine_config)
    assert_replay_ok(run)


# --------------------------------------------------------------------------- 改ざん・不一致の検出
def test_replay_detects_an_edited_command(run_copy):
    rows = read_jsonl(run_copy / "commands.jsonl")
    kick = next(r for r in rows if r["command"]["type"] == "kick")
    kick["command"]["deg_s"] = 301.0  # 300 -> 301
    write_jsonl(run_copy / "commands.jsonl", rows)

    result = replay(run_copy)
    assert result.ok is False
    assert result.mismatches, "不一致の内容が報告される"
    first = result.mismatches[0]
    assert first["tick"] == 128, "書き換えたコマンド（tick 75）より後の最初のチェックポイントで見つかる"
    assert SHA256.match(first["expected"]) and SHA256.match(first["actual"]) and first["expected"] != first["actual"]
    recorded = {r["tick"]: r["sha256"] for r in read_jsonl(run_copy / "checkpoints.jsonl")}
    assert first["expected"] == recorded[128]


def test_replay_detects_a_shifted_command_tick(run_copy):
    rows = read_jsonl(run_copy / "commands.jsonl")
    kick = next(r for r in rows if r["command"]["type"] == "kick")
    kick["tick"] += 1
    write_jsonl(run_copy / "commands.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False and result.mismatches[0]["tick"] == 128


def test_replay_detects_a_removed_command(run_copy):
    rows = read_jsonl(run_copy / "commands.jsonl")
    write_jsonl(run_copy / "commands.jsonl", [r for r in rows if r["command"]["type"] != "detach"])
    result = replay(run_copy)
    assert result.ok is False
    # detach は tick 125。チェックポイントは「それまでに適用したコマンドの数」を持つので、その後の最初の
    # チェックポイント（tick 128）で、ハッシュを比べるまでもなくコマンド列との食い違いとして見つかる
    first = result.mismatches[0]
    assert first["tick"] == 128
    assert "command" in first["reason"] and "expected" not in first
    assert result.verified_tick == 64, "抜いたコマンドより前のチェックポイントまでは合っている"


def test_replay_detects_a_removed_last_command(run_copy):
    """最後のコマンド（tick 265）より後のチェックポイントが全部無くなっても、抜けは「未検証」として表に出る。"""
    commands = read_jsonl(run_copy / "commands.jsonl")
    checkpoints = read_jsonl(run_copy / "checkpoints.jsonl")
    assert commands[-1]["tick"] == 265
    write_jsonl(run_copy / "checkpoints.jsonl", [c for c in checkpoints if c["tick"] < 265])
    result = replay(run_copy)
    assert result.ok is True and result.verified_tick == 256  # 照合できた範囲は合っている
    assert result.unverified_commands == 1 and result.ticks == 265
    assert len(result.notes) == 1 and "未検証" in result.notes[0]


def test_replay_without_any_checkpoint_is_not_ok(run_copy):
    """何も照合していないのに「一致した」とは報告しない。"""
    write_jsonl(run_copy / "checkpoints.jsonl", [])
    result = replay(run_copy)
    assert result.ok is False and result.checkpoints == 0 and result.mismatches == []
    assert result.verified_tick == 0 and result.unverified_commands == 4
    assert any("チェックポイントが 1 つも無い" in note for note in result.notes)


def test_replay_detects_an_edited_checkpoint_hash(run_copy):
    rows = read_jsonl(run_copy / "checkpoints.jsonl")
    original = rows[2]["sha256"]
    rows[2]["sha256"] = "0" * 64
    write_jsonl(run_copy / "checkpoints.jsonl", rows)

    result = replay(run_copy)
    assert result.ok is False
    assert result.mismatches == [{"tick": rows[2]["tick"], "expected": "0" * 64, "actual": original}]
    assert result.checkpoints == len(rows), "1 つ合わなくても残りの照合は続ける"


def test_replay_detects_an_edited_scenario(run_copy):
    path = run_copy / "scenario.yaml"
    scenario = Scenario.from_yaml(path)
    forces = {**scenario.muscle_forces, "fdp": scenario.muscle_forces["fdp"] + 0.5}
    path.write_text(scenario.model_copy(update={"muscle_forces": forces}).to_yaml(), encoding="utf-8")
    result = replay(run_copy)
    assert result.ok is False
    # まず scenario.yaml そのものが記録時のものでないことを指摘し（チェックポイントが無い記録でも分かる）、
    # そのうえで最初のチェックポイントからハッシュが合わないことも報告する
    first = result.mismatches[0]
    assert first["tick"] == 0 and "scenario_sha256" in first["reason"]
    assert SHA256.match(first["expected"]) and SHA256.match(first["actual"]) and first["expected"] != first["actual"]
    assert result.mismatches[1]["tick"] == 64 and "reason" not in result.mismatches[1]
    assert result.verified_tick == 0


def test_replay_reports_a_command_that_is_rejected_on_replay(run_copy):
    rows = read_jsonl(run_copy / "commands.jsonl")
    target = next(r for r in rows if r["command"]["type"] == "detach")
    target["command"]["tissue"] = "no_such_tissue"
    write_jsonl(run_copy / "commands.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False
    rejected = [m for m in result.mismatches if "reason" in m]
    assert rejected and rejected[0]["tick"] == target["tick"]
    assert "rejected" in rejected[0]["reason"]


def test_replay_stops_listing_mismatches_at_the_limit(run_copy):
    rows = read_jsonl(run_copy / "checkpoints.jsonl")
    for r in rows:
        r["sha256"] = "f" * 64
    write_jsonl(run_copy / "checkpoints.jsonl", rows)
    assert len(rows) == 8
    assert len(replay(run_copy).mismatches) == 5  # 既定の上限
    limited = replay(run_copy, max_mismatches=2)
    assert limited.ok is False and [m["tick"] for m in limited.mismatches] == [64, 128]


def test_replay_notes_a_different_environment_without_failing(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["environment"]["mujoco"] = "0.0.0"
    manifest["environment"]["python"] = "2.7.18"  # Python の版は結果に関係しないので注記しない
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    result = replay(run_copy)
    assert result.ok is True, "ハッシュが合っている限り、版の違いは注記にとどめる"
    assert len(result.notes) == 1 and "mujoco" in result.notes[0] and "0.0.0" in result.notes[0]


def test_replay_notes_a_different_model_hash(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["model_hash"] = "0" * 64
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    result = replay(run_copy)
    assert len(result.notes) == 1 and "ハッシュ" in result.notes[0]


def test_replay_of_a_missing_run_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        replay(tmp_path / "no_such_run")


# --------------------------------------------------------------------------- 時系列（trajectory.jsonl）
TRAJECTORY_KEYS = {"tick", "epoch", "time", "deg", "deg_s", "node_mm", "tension", "muscle", "energy_residual"}


def test_trajectory_is_written_only_between_start_and_stop(tmp_path):
    session = open_session(tmp_path, "04_full_finger", paused=False)
    hz, chunk = session.config.trajectory_hz, session.config.chunk_sim
    dt = session._engine.timestep  # 実際に使われている刻み（"auto" ではシナリオの指定値より細かいことがある）
    try:
        run = Path(session.status()["run_dir"])
        path = run / "trajectory.jsonl"
        wait_until(lambda: session.tick >= 300, what="記録開始前に進む")
        assert not path.exists(), "記録を開始するまでファイルを作らない"
        assert session.status()["recording"] is False and session.status()["trajectory_rows"] == 0

        tick_start = session.tick
        session.submit({"type": "start_recording"})
        assert session.status()["recording"] is True
        wait_until(lambda: session.status()["trajectory_rows"] >= 8, what="8 行以上の記録")
        session.submit({"type": "stop_recording"})
        tick_stop = session.tick
        assert session.status()["recording"] is False
        rows_at_stop = session.status()["trajectory_rows"]
        size_at_stop = path.stat().st_size

        wait_until(lambda: session.tick >= tick_stop + 600, what="記録停止後も進む")
        assert session.status()["trajectory_rows"] == rows_at_stop, "停止後は増えない"
        assert path.stat().st_size == size_at_stop
    finally:
        close_session(session)

    rows = read_jsonl(path)
    assert len(rows) == rows_at_stop >= 8
    assert all(set(r) == TRAJECTORY_KEYS for r in rows)
    assert all(tick_start <= r["tick"] <= tick_stop for r in rows), "開始と停止の間の tick だけ"
    assert set(rows[0]["deg"]) == set(rows[0]["deg_s"]) == {"mcp", "pip", "dip"}
    assert set(rows[0]["node_mm"]) == {"H", "B", "T"}
    assert set(rows[0]["muscle"]) == {"edc", "intrinsic", "fdp", "fds"}
    assert set(rows[0]["muscle"]) <= set(rows[0]["tension"])
    # 物理時間基準で trajectory_hz。自走中は時計を確認する間隔（chunk_sim）ぶんだけ遅れ得る
    gaps = np.diff([r["time"] for r in rows])
    assert gaps.min() >= 1.0 / hz - 1e-9
    assert gaps.max() <= 1.0 / hz + chunk + dt + 1e-9
    assert [r["tick"] for r in rows] == sorted({r["tick"] for r in rows})


def test_trajectory_rows_are_on_disk_while_the_recording_is_still_open(tmp_path):
    """記録中（ファイルを開いたまま）でも、status の trajectory_rows とファイルの行数は一致する。

    以前: 行がバッファに溜まり、記録中に読んだファイルは status の行数より少なく、最後の行が途中で切れていた。
    """
    session = open_session(tmp_path, "01_bare", paused=True)
    try:
        path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
        session.submit({"type": "start_recording"}, timeout=DEADLINE)
        session.submit({"type": "step", "n": 500}, timeout=DEADLINE)
        session.submit({"type": "set_speed", "speed": 1.0}, timeout=DEADLINE)  # コマ送りの後ろで待つ: 返れば進め終えている
        status = session.status()
        assert status["recording"] is True and status["tick"] == 500
        data = path.read_bytes()
        assert data.endswith(b"\n"), "途中で切れた行が無い"
        assert data.count(b"\n") == status["trajectory_rows"] >= 5
    finally:
        close_session(session)


def test_trajectory_recording_can_be_restarted_and_appends(tmp_path):
    session = open_session(tmp_path, "02_passive_joints", paused=False)
    try:
        path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
        session.submit({"type": "start_recording"})
        session.submit({"type": "start_recording"})  # 二重の開始は無害
        wait_until(lambda: session.status()["trajectory_rows"] >= 3, what="1 回目の記録")
        session.submit({"type": "stop_recording"})
        session.submit({"type": "stop_recording"})  # 二重の停止も無害
        first = session.status()["trajectory_rows"]
        gap_from = session.tick
        wait_until(lambda: session.tick >= gap_from + 400, what="記録していない区間")
        gap_to = session.tick

        session.submit({"type": "start_recording"})
        wait_until(lambda: session.status()["trajectory_rows"] >= first + 3, what="2 回目の記録")
        assert fresh_frame(session)["session"]["recording"] is True
    finally:
        close_session(session)  # 記録中のまま止めても、ファイルは閉じられる
    rows = read_jsonl(path)
    assert len(rows) >= first + 3
    assert rows[first - 1]["tick"] <= gap_from and rows[first]["tick"] >= gap_to, "記録していない区間の行は無い"
    assert session.status()["recording"] is False


def test_start_recording_without_a_runs_directory_is_rejected():
    session = SimSession(load_scenario("01_bare"), config=SessionConfig(start_paused=True))
    session.start()
    try:
        with pytest.raises(CommandError, match="recording is disabled"):
            session.submit({"type": "start_recording"}, timeout=DEADLINE)
        assert session.submit({"type": "stop_recording"}, timeout=DEADLINE)["paused"] is True  # 停止は無害
        status = session.status()
        assert status["recording"] is False and status["run_id"] is None and status["run_dir"] is None
    finally:
        session.stop(timeout=DEADLINE)


def test_trajectory_restarts_from_time_zero_after_reset(tmp_path):
    session = open_session(tmp_path, "02_passive_joints", paused=False)
    try:
        path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
        session.submit({"type": "start_recording"})
        wait_until(lambda: session.latest()[1]["time"] > 0.1, what="物理時間 0.1 s")
        session.submit({"type": "reset"})
        rows_at_reset = session.status()["trajectory_rows"]
        wait_until(lambda: session.status()["trajectory_rows"] >= rows_at_reset + 3, what="リセット後の記録")
        session.submit({"type": "stop_recording"})
    finally:
        close_session(session)
    rows = read_jsonl(path)
    after = [r for r in rows if r["epoch"] == 1]
    assert len(after) >= 3, "リセットで物理時間が 0 に戻っても記録が止まらない"
    assert after[0]["time"] < 1.0 / session.config.trajectory_hz + 0.005
    assert [r["tick"] for r in rows] == sorted(r["tick"] for r in rows)


# --------------------------------------------------------------------------- RunRecorder 単体
def test_run_recorder_writes_each_file(tmp_path):
    engine = Engine(load_scenario("04_full_finger"))
    rec = RunRecorder(tmp_path, engine, checkpoint_interval=7)
    assert rec.dir.is_dir() and rec.checkpoint_interval == 7 and not rec.closed

    rec.command(3, {"type": "kick", "joint": "mcp", "deg_s": 1.0}, True)
    rec.command(4, {"type": "bogus"}, False, "unknown command type: bogus")
    rec.events(5, [{"type": "note", "text": "日本語"}, {"type": "other"}])
    rec.events(5, [])  # 空は何も書かない
    engine.step(7)
    rec.checkpoint(7, engine)

    assert not rec.trajectory_active
    rec.trajectory(7, engine.snapshot(paths=False))  # 記録していない間は何も書かない
    assert rec.trajectory_rows == 0 and not (rec.dir / "trajectory.jsonl").exists()
    rec.start_trajectory()
    assert rec.trajectory_active
    rec.trajectory(7, engine.snapshot(paths=False))
    rec.stop_trajectory()
    assert not rec.trajectory_active and rec.trajectory_rows == 1

    rec.close()  # tick とエンジンを渡さなければ、最終チェックポイントは書かない（異常終了時の閉じ方）
    rec.close()  # 2 回閉じても安全
    assert rec.closed

    assert read_jsonl(rec.dir / "commands.jsonl") == [
        {"tick": 3, "command": {"type": "kick", "joint": "mcp", "deg_s": 1.0}, "ok": True},
        {"tick": 4, "command": {"type": "bogus"}, "ok": False, "error": "unknown command type: bogus"},
    ]
    assert read_jsonl(rec.dir / "events.jsonl") == [{"tick": 5, "type": "note", "text": "日本語"},
                                                    {"tick": 5, "type": "other"}]
    assert "日本語" in (rec.dir / "events.jsonl").read_text(encoding="utf-8"), "UTF-8 のまま書く（\\u エスケープしない）"
    # commands は、その時点までに「適用済み（ok）」として書いたコマンドの数（拒否されたものは数えない）
    assert read_jsonl(rec.dir / "checkpoints.jsonl") == [
        {"tick": 7, "epoch": 0, "step": 7, "time": engine.time, "sha256": state_digest(engine), "commands": 1}]
    row = read_jsonl(rec.dir / "trajectory.jsonl")[0]
    assert set(row) == TRAJECTORY_KEYS and row["tick"] == 7 and row["time"] == engine.time


def test_run_recorder_writes_a_final_checkpoint_when_closed_with_the_state(tmp_path):
    """閉じるときに tick とエンジンを渡すと、最終状態のチェックポイントを書く。同じ状態を指す行が既にあれば重ねない。"""
    engine = Engine(load_scenario("01_bare"))

    def checkpoints_after(prepare) -> list[dict]:
        rec = RunRecorder(tmp_path / str(len(list(tmp_path.iterdir()))), engine, checkpoint_interval=7)
        tick = prepare(rec)
        rec.close(tick, engine)
        rec.close(tick, engine)  # 2 回目は何も書かない
        return read_jsonl(rec.dir / "checkpoints.jsonl")

    final = {"epoch": engine.epoch, "step": engine.step_count, "time": engine.time, "sha256": state_digest(engine),
             "final": True}
    # 何も書いていない記録: 開始状態そのものが最終チェックポイントになる
    assert checkpoints_after(lambda rec: 0) == [{"tick": 0, "commands": 0, **final}]
    # 周期チェックポイントの後にコマンドがあれば、同じ tick でも別の状態なので書く
    def command_after_checkpoint(rec):
        rec.checkpoint(7, engine)
        rec.command(7, {"type": "kick", "joint": "mcp", "deg_s": 1.0}, True)
        return 7
    rows = checkpoints_after(command_after_checkpoint)
    assert [(r["tick"], r["commands"], r.get("final", False)) for r in rows] == [(7, 0, False), (7, 1, True)]
    # 最後の周期チェックポイントが既に同じ tick・同じコマンド数を指していれば、行は重ねず、その行に final を付ける
    def checkpoint_is_already_final(rec):
        rec.command(3, {"type": "kick", "joint": "mcp", "deg_s": 1.0}, True)
        rec.command(5, {"type": "bogus"}, False, "rejected")
        rec.checkpoint(7, engine)
        return 7
    rows = checkpoints_after(checkpoint_is_already_final)
    assert rows == [{"tick": 7, "commands": 1, **final}], "行数は変えず、正常に閉じた印だけを足す"
    # 最終状態を渡さずに閉じた（異常終了の）記録には、印を付けない
    rec = RunRecorder(tmp_path / "crashed", engine, checkpoint_interval=7)
    rec.checkpoint(7, engine)
    rec.close()
    assert [r.get("final", False) for r in read_jsonl(rec.dir / "checkpoints.jsonl")] == [False]


def test_replay_detects_a_command_added_to_a_run_that_stopped_on_a_checkpoint_tick(tmp_path):
    """周期チェックポイントの tick ちょうどで正常に止めた記録も、最後の行は final になる。

    以前: この場合だけ final の行が無く、異常終了した記録と区別できなかった。後から足したコマンドは
    「未検証」と数えられるだけで、再生は ok と報告した（スクリプトで進めた記録は、切りのよい tick で終わることが多い）。
    """
    run = record_script(tmp_path, "04_full_finger", [60, {"type": "kick", "joint": "dip", "deg_s": 300.0}, 40],
                        checkpoint_interval=50)
    rows = read_jsonl(run / "checkpoints.jsonl")
    assert [(r["tick"], r["commands"], r.get("final", False)) for r in rows] == [(50, 0, False), (100, 1, True)]
    result = assert_replay_ok(run)
    assert (result.checkpoints, result.verified_tick, result.unverified_commands) == (2, 100, 0)

    commands = read_jsonl(run / "commands.jsonl")
    commands.append({"tick": 100, "command": {"type": "kick", "joint": "pip", "deg_s": 50.0}, "ok": True})
    write_jsonl(run / "commands.jsonl", commands)
    tampered = replay(run)
    assert tampered.ok is False and "after the final checkpoint" in tampered.mismatches[0]["reason"]
    assert tampered.unverified_commands == 0


def test_environment_info():
    info = environment_info()
    assert set(info) == {"fingersim", "mujoco", "numpy", "python", "platform", "machine"}
    assert all(isinstance(v, str) and v for v in info.values())
    assert info["mujoco"] == "4.2.0"


# --------------------------------------------------------------------------- かつての欠陥の再発防止
# 以下は、凍結済みコアに見つけた欠陥に対して「期待する振る舞い」を書いておいたテスト。コアが直ったので通常のテストに
# 戻してある（各テストの説明が、直る前の振る舞い）。
@pytest.mark.parametrize("command", [
    pytest.param({"type": "kick", "joint": "dip", "deg_s": 300.0}, id="kick"),
    pytest.param({"type": "detach", "tissue": "orl"}, id="detach"),
])
def test_replay_handles_a_command_applied_exactly_at_a_checkpoint_tick(tmp_path, command):
    """以前: 記録は「チェックポイント → 同じ tick のコマンド」の順、再生は逆順に並べていたので、チェックポイント
    ちょうどの tick に状態を変えるコマンドがあると、正しい記録なのにハッシュ不一致と報告された。"""
    run = record_script(tmp_path, "04_full_finger", [100, command, 100], checkpoint_interval=100,
                        allow_commands_on_checkpoints=True)
    checkpoints = read_jsonl(run / "checkpoints.jsonl")
    if [r["tick"] for r in read_jsonl(run / "commands.jsonl")] != [100] or [r["tick"] for r in checkpoints] != [100, 200]:
        pytest.fail("テストの前提が崩れている: コマンドが tick 100、チェックポイントが 100 と 200 にあること")
    assert [r["commands"] for r in checkpoints] == [0, 1]  # tick 100 のチェックポイントは、同じ tick のコマンドより前
    result = assert_replay_ok(run)
    assert result.verified_tick == 200 and result.unverified_commands == 0


def test_final_checkpoint_covers_a_command_applied_after_the_last_periodic_one(tmp_path):
    """最後の周期チェックポイントより後のコマンドも、閉じるときの最終チェックポイントで照合される。

    最終チェックポイントが無かったころは、そういうコマンドを書き換えても再生は「一致」と報告した。
    """
    run = record_script(tmp_path / "runs", "04_full_finger", [100, {"type": "kick", "joint": "dip", "deg_s": 300.0}],
                        checkpoint_interval=100, allow_commands_on_checkpoints=True)
    checkpoints = read_jsonl(run / "checkpoints.jsonl")
    assert [(r["tick"], r["commands"], r.get("final", False)) for r in checkpoints] == [(100, 0, False), (100, 1, True)]
    assert checkpoints[0]["sha256"] != checkpoints[1]["sha256"]  # 同じ tick でも、コマンドの前後で状態が違う
    assert_replay_ok(run)

    tampered = tmp_path / "tampered" / run.name
    shutil.copytree(run, tampered)
    rows = read_jsonl(tampered / "commands.jsonl")
    rows[0]["command"]["deg_s"] = 301.0
    write_jsonl(tampered / "commands.jsonl", rows)
    result = replay(tampered)
    assert result.ok is False and [m["tick"] for m in result.mismatches] == [100]
    assert result.mismatches[0]["expected"] == checkpoints[1]["sha256"]
    assert result.verified_tick == 100  # コマンドより前のチェックポイントまでは合っている


def test_replay_handles_a_command_one_tick_off_a_checkpoint(tmp_path):
    """上のテストの対照: 1 tick ずれていても同じ操作は一致する。"""
    for offset in (99, 101):
        run = record_script(tmp_path / str(offset), "04_full_finger",
                            [offset, {"type": "kick", "joint": "dip", "deg_s": 300.0}, 220 - offset],
                            checkpoint_interval=100)
        assert_replay_ok(run)


def test_trajectory_keeps_its_rate_while_stepping(tmp_path):
    """以前: 時系列の行は進める操作 1 回につき高々 1 行で、step で物理時間 1 秒進めても 1 行しか書かれなかった。"""
    session = open_session(tmp_path, "02_passive_joints")
    try:
        ticks_per_row = round(1.0 / (session.config.trajectory_hz * session._engine.timestep))
        session.submit({"type": "start_recording"})
        step_and_wait(session, 100 * ticks_per_row)  # 時系列 100 行ぶん（既定なら物理時間 1 s）
        session.submit({"type": "stop_recording"})
        rows = session.status()["trajectory_rows"]
        path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
    finally:
        close_session(session)
    assert rows == 101, f"開始時の 1 行 + 100 行のはずが {rows} 行"
    ticks = [r["tick"] for r in read_jsonl(path)]
    assert ticks == [k * ticks_per_row for k in range(101)]  # 何ステップずつ進めたかに依らず、決まった tick で書く


def test_two_recorders_started_within_the_same_second_get_distinct_directories(tmp_path, monkeypatch):
    """以前: 同じシナリオ・同じ保存先の記録を同じ秒のうちに 2 つ始めると FileExistsError で落ちた。"""
    frozen = types.SimpleNamespace(strftime=lambda fmt, *args: time.strftime(fmt, time.gmtime(0)),
                                   gmtime=time.gmtime)
    monkeypatch.setattr(recorder_module, "time", frozen)  # 時計を止めて「同じ秒」を確実に再現する
    engine = Engine(load_scenario("01_bare"))
    first = RunRecorder(tmp_path, engine)
    try:
        second = RunRecorder(tmp_path, engine)
        second.close()
        assert second.dir != first.dir and second.run_id != first.run_id
        assert second.dir.parent == first.dir.parent and second.run_id.startswith(first.run_id)
        assert RUN_FILES <= {p.name for p in second.dir.iterdir()}
    finally:
        first.close()


# --------------------------------------------------------------------------- 旧形式（記録形式 1）の読み方
@pytest.fixture
def legacy_copy(run_copy) -> Path:
    """手本の記録を記録形式 1 の姿に直した写し: チェックポイントに commands が無く、最終チェックポイントも無い。"""
    rows = [{k: v for k, v in r.items() if k != "commands"}
            for r in read_jsonl(run_copy / "checkpoints.jsonl") if not r.get("final")]
    write_jsonl(run_copy / "checkpoints.jsonl", rows)
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["format"] = 1
    manifest["engine_config"] = {k: manifest["engine_config"][k] for k in ("ramp_time", "monitor")}
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return run_copy


def test_replay_reads_the_old_format(legacy_copy):
    """旧形式のチェックポイントは周期の分だけで、同じ tick のコマンドより先に取られている、と読む。"""
    result = replay(legacy_copy)
    assert result.ok is True and result.mismatches == [] and result.notes == []
    assert (result.checkpoints, result.commands) == (BASE_TICKS // BASE_INTERVAL, 4)
    assert result.ticks == result.verified_tick == 448  # 最後の周期チェックポイントまで
    assert result.unverified_commands == 0


def test_replay_of_the_old_format_detects_a_removed_command(legacy_copy):
    rows = read_jsonl(legacy_copy / "commands.jsonl")
    write_jsonl(legacy_copy / "commands.jsonl", [r for r in rows if r["command"]["type"] != "detach"])
    result = replay(legacy_copy)
    assert result.ok is False
    assert result.mismatches[0]["tick"] == 128  # detach は tick 125。数の手掛かりが無いので、ハッシュの不一致で分かる
    assert result.commands == len(rows) - 1 and result.verified_tick == 64


# --------------------------------------------------------------------------- 記録の閉じ方と、照合できた範囲
def test_session_stopped_without_ever_starting_leaves_a_replayable_run(tmp_path):
    session = SimSession(load_scenario("01_bare"), runs_dir=tmp_path)
    run = Path(session.status()["run_dir"])
    assert session.stop(timeout=DEADLINE) is True
    assert [(r["tick"], r.get("final")) for r in read_jsonl(run / "checkpoints.jsonl")] == [(0, True)]
    result = assert_replay_ok(run)
    assert (result.ticks, result.commands, result.checkpoints) == (0, 0, 1)


def test_crashed_session_does_not_write_a_final_checkpoint(tmp_path, monkeypatch):
    """異常終了したときのエンジンの状態は信用できないので、最終チェックポイントは書かない。
    再生は、照合できた範囲（最後の周期チェックポイントまで）と未検証のコマンドを分けて報告する。"""
    session = open_session(tmp_path, "04_full_finger", checkpoint_interval=50)
    run = Path(session.status()["run_dir"])
    thread = session._thread
    step_and_wait(session, 60)
    session.submit({"type": "kick", "joint": "dip", "deg_s": 100.0}, timeout=DEADLINE)

    def boom(self, n=1):
        raise RuntimeError("boom in step")

    with monkeypatch.context() as patch:
        patch.setattr(Engine, "step", boom)
        session.submit({"type": "step", "n": 1}, timeout=DEADLINE)
        wait_until(lambda: session.crashed is not None, what="異常終了の検出")
        thread.join(DEADLINE)
    assert not thread.is_alive() and session._recorder.closed
    session.stop(timeout=DEADLINE)

    assert [(r["tick"], r.get("final")) for r in read_jsonl(run / "checkpoints.jsonl")] == [(50, None)]
    result = replay(run)
    assert result.ok is True and result.mismatches == []
    assert (result.checkpoints, result.verified_tick, result.commands, result.ticks) == (1, 50, 1, 60)
    assert result.unverified_commands == 1
    assert len(result.notes) == 1 and "未検証" in result.notes[0]


def test_short_run_is_verified_by_its_final_checkpoint(tmp_path):
    """以前: 既定の間隔（10,000 tick）より短い記録にはチェックポイントが 1 つも無く、再生は何も照合しないまま
    ok と報告した（コマンドを書き換えても ok のままだった）。"""
    run = record_script(tmp_path, "04_full_finger", [40, {"type": "kick", "joint": "dip", "deg_s": 300.0}, 60],
                        checkpoint_interval=DEFAULT_CHECKPOINT_INTERVAL)
    rows = read_jsonl(run / "checkpoints.jsonl")
    assert [(r["tick"], r["commands"], r.get("final")) for r in rows] == [(100, 1, True)]
    result = assert_replay_ok(run)
    assert result.verified_tick == 100 and result.unverified_commands == 0

    commands = read_jsonl(run / "commands.jsonl")
    commands[0]["command"]["deg_s"] = 301.0
    write_jsonl(run / "commands.jsonl", commands)
    tampered = replay(run)
    assert tampered.ok is False and [m["tick"] for m in tampered.mismatches] == [100]


def test_replay_detects_a_command_added_after_the_last_periodic_checkpoint(run_copy):
    """以前: 最後の周期チェックポイント（tick 448）より後は何とも照合されず、そこに何を足しても ok だった。"""
    rows = read_jsonl(run_copy / "commands.jsonl")
    rows.append({"tick": 450, "command": {"type": "kick", "joint": "pip", "deg_s": 50.0}, "ok": True})
    write_jsonl(run_copy / "commands.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False and "after the final checkpoint" in result.mismatches[0]["reason"]
    assert result.unverified_commands == 0

    # 最終チェックポイントのコマンド数まで合わせて書き換えても、状態のハッシュが合わない
    checkpoints = read_jsonl(run_copy / "checkpoints.jsonl")
    checkpoints[-1]["commands"] = 5
    write_jsonl(run_copy / "checkpoints.jsonl", checkpoints)
    result = replay(run_copy)
    assert result.ok is False and [m["tick"] for m in result.mismatches] == [BASE_TICKS]
    assert result.verified_tick == 448, "食い違いの手前（最後の周期チェックポイント）までは合っている"


@pytest.mark.parametrize(("edit", "reason"), [
    pytest.param(lambda rows: rows[1].update(commands=99), "command log has 4", id="more-than-recorded"),
    pytest.param(lambda rows: rows[1].update(commands=0), "applied so far: 1", id="going-backwards"),
    pytest.param(lambda rows: rows[1].update(commands="3"), "'3'", id="not-a-number"),
    pytest.param(lambda rows: rows.insert(0, rows.pop(2)), "applied so far: 3", id="rows-swapped"),
    pytest.param(lambda rows: rows[0].update(commands=2), "recorded at tick 75", id="count-ahead-of-the-log"),
])
def test_replay_reports_checkpoints_that_do_not_fit_the_command_log(run_copy, edit, reason):
    rows = read_jsonl(run_copy / "checkpoints.jsonl")
    edit(rows)
    write_jsonl(run_copy / "checkpoints.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False
    assert reason in result.mismatches[0]["reason"], result.mismatches
    assert result.unverified_commands == 0 and not any("未検証" in note for note in result.notes), \
        "途中で打ち切った再生では、残りを「未検証のコマンド」とは数えない"


def test_replay_reports_old_format_checkpoints_that_go_back_in_time(legacy_copy):
    rows = read_jsonl(legacy_copy / "checkpoints.jsonl")
    rows.insert(0, rows.pop(2))
    write_jsonl(legacy_copy / "checkpoints.jsonl", rows)
    result = replay(legacy_copy)
    assert result.ok is False and "out of order" in result.mismatches[-1]["reason"]


def test_replay_notes_a_manifest_without_optional_fields(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["scenario_sha256"], manifest["environment"], manifest["engine_config"], manifest["format"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = replay(run_copy)  # 欠けた項目で KeyError にならず、確かめられなかったことを注記する
    assert result.ok is True and result.checkpoints == 8
    assert any("scenario_sha256" in note for note in result.notes)
    assert any("mujoco" in note for note in result.notes)


def test_replay_notes_a_newer_record_format(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["format"] = RUN_FORMAT + 1
    path.write_text(json.dumps(manifest), encoding="utf-8")
    result = replay(run_copy)
    assert result.ok is True and len(result.notes) == 1 and str(RUN_FORMAT + 1) in result.notes[0]


# --------------------------------------------------------------------------- 壊れた記録
def test_replay_tolerates_a_torn_last_line(run_copy):
    """以前: 書き込みの途中でプロセスが止まり、最後の行が途中で切れていると、再生そのものが JSONDecodeError で落ちた。"""
    with open(run_copy / "checkpoints.jsonl", "ab") as f:
        f.write(b'{"tick":512,"epoch":1,"st')
    with open(run_copy / "commands.jsonl", "ab") as f:
        f.write(b'{"tick":470,"command":{"type":"ki')
    result = replay(run_copy)
    assert result.ok is True and result.checkpoints == 8 and result.commands == 4
    torn = [note for note in result.notes if "途中で切れて" in note]
    assert len(torn) == 2 and any("checkpoints.jsonl" in n for n in torn) and any("commands.jsonl" in n for n in torn)


@pytest.mark.parametrize(("name", "content", "where"), [
    pytest.param("commands.jsonl", b'{"tick":1,"comm\n{"tick":2,"command":{"type":"reset"},"ok":true}\n',
                 "commands.jsonl:1", id="broken-line-in-the-middle"),
    pytest.param("commands.jsonl", b'{"tick":1,"comm\n', "commands.jsonl:1", id="broken-line-that-was-completed"),
    pytest.param("checkpoints.jsonl", b'{"tick":64}\n[1,2]\n', "checkpoints.jsonl:2", id="not-an-object"),
    pytest.param("checkpoints.jsonl", b'{"tick":"64","sha256":"x"}\n', "checkpoints.jsonl:1", id="tick-not-a-number"),
    pytest.param("checkpoints.jsonl", b'{"tick":true,"sha256":"x"}\n', "checkpoints.jsonl:1", id="tick-is-a-boolean"),
    pytest.param("commands.jsonl", b'{"tick":-1,"command":{"type":"reset"},"ok":true}\n', "commands.jsonl:1",
                 id="negative-tick"),
    pytest.param("manifest.json", b'{"format": 2, ', "manifest.json", id="broken-manifest"),
    pytest.param("manifest.json", b"[]", "manifest.json", id="manifest-not-an-object"),
])
def test_replay_names_the_broken_line(run_copy, name, content, where):
    """最後の行以外が壊れている記録は、黙って読み飛ばさず、場所を示して断る。"""
    (run_copy / name).write_bytes(content)
    with pytest.raises(ValueError, match=re.escape(where)):
        replay(run_copy)


def test_replay_rejects_a_bad_engine_config_in_the_manifest(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["engine_config"]["ramp_time"] = "fast"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="engine_config"):
        replay(run_copy)


# --------------------------------------------------------------------------- 書き込みは常に厳密な JSON・UTF-8
def test_json_line_is_strict_and_always_encodable():
    json_line = recorder_module.json_line
    assert json_line({"a": 1.5, "b": "日本語"}) == '{"a":1.5,"b":"日本語"}', "普通の行は UTF-8 のまま、区切りは詰める"
    assert json.loads(json_line({"x": [float("nan"), float("inf"), 1.0]})) == {"x": [None, None, 1.0]}
    line = json_line({"s": "a\ud800b"})  # 対になっていないサロゲート（JSON の "\ud800" から入り得る）
    line.encode("utf-8")
    assert json.loads(line) == {"s": "a\ud800b"}, "読み戻すと元と同じ文字列"
    with pytest.raises(TypeError):
        json_line({"x": object()})


def test_recorder_writes_rows_that_plain_utf8_cannot_hold(tmp_path):
    """以前: 対になっていないサロゲートを含む行を書こうとすると UnicodeEncodeError になり、記録していた
    シミュレーションスレッドごと落ちた。"""
    engine = Engine(load_scenario("01_bare"))
    rec = RunRecorder(tmp_path, engine)
    rec.command(0, {"type": "attach", "tissue": "\ud800"}, False, "unknown tissue: '\ud800'")
    rec.events(0, [{"type": "note", "text": "x\udfffy", "value": float("nan")}])
    rec.start_trajectory()
    frame = engine.snapshot(paths=False)
    frame["energy"]["residual"] = float("inf")
    rec.trajectory(0, frame)
    assert rec.trajectory_rows == 1
    assert len(read_jsonl(rec.dir / "trajectory.jsonl")) == 1, "時系列は 1 行ごとにファイルへ出す（status の行数と合う）"
    rec.close()
    for name in ("commands.jsonl", "events.jsonl", "trajectory.jsonl"):
        text = (rec.dir / name).read_bytes().decode("utf-8")
        assert "NaN" not in text and "Infinity" not in text
    assert read_jsonl(rec.dir / "commands.jsonl")[0]["command"]["tissue"] == "\ud800"
    assert read_jsonl(rec.dir / "events.jsonl") == [{"tick": 0, "type": "note", "text": "x\udfffy", "value": None}]
    assert read_jsonl(rec.dir / "trajectory.jsonl")[0]["energy_residual"] is None


def test_scenario_that_cannot_be_written_as_utf8_is_refused_before_recording(tmp_path):
    """UTF-8 にできない文字（対になっていないサロゲート。YAML / JSON の "\\ud800" から入り得る）を含むシナリオは、
    scenario.yaml にもハッシュにもできない。記録を作り始める前に ValueError で断る（作りかけの run を残さない）。

    以前は、動いているセッションに load_scenario でこれを送ると、エンジンに適用した後で記録の書き込みが落ち、
    シミュレーションスレッドが異常終了した。"""
    scenario = load_scenario("01_bare").model_copy(update={"name": "a\ud800b"})
    with pytest.raises(ValueError, match="UTF-8"):
        SimSession(scenario, runs_dir=tmp_path / "runs")
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError):
        recorder_module.scenario_digest(scenario)

    session = open_session(tmp_path / "runs", "01_bare")
    try:
        with pytest.raises(CommandError, match="UTF-8"):
            session.submit({"type": "load_scenario", "scenario": scenario.model_dump(mode="json")}, timeout=DEADLINE)
        assert session.scenario().name == load_scenario("01_bare").name, "適用する前に断る（状態は変わらない）"
        step_and_wait(session, 5)
        assert session.alive
    finally:
        run = close_session(session)
    rows = read_jsonl(run / "commands.jsonl")
    assert [(r["ok"], r["command"]) for r in rows] == [(False, {"type": "load_scenario", "unencodable": True})]
    assert_replay_ok(run)


def test_environment_info_survives_a_failing_platform_query(monkeypatch):
    """Windows では高負荷時に platform.platform() が（WMI の時間切れで）例外を出すことがある。記録の開始や再生を
    それで失敗させない。"""
    def broken(*args, **kwargs):
        raise KeyError("Architecture")

    monkeypatch.setattr(platform, "platform", broken)
    monkeypatch.setattr(platform, "machine", broken)
    info = environment_info()
    assert info["platform"] == "unknown" and info["machine"] == "unknown"
    assert info["mujoco"] == mujoco.__version__


def test_recorder_rejects_a_zero_checkpoint_interval(tmp_path):
    with pytest.raises(ValueError, match="checkpoint_interval"):
        RunRecorder(tmp_path, Engine(load_scenario("01_bare")), checkpoint_interval=0)
    assert not list(tmp_path.iterdir()), "引数が不正なときは run ディレクトリを作らない"


def test_run_id_suffix_counts_up_within_the_same_second(tmp_path, monkeypatch):
    frozen = types.SimpleNamespace(strftime=lambda fmt, *args: time.strftime(fmt, time.gmtime(0)),
                                   gmtime=time.gmtime)
    monkeypatch.setattr(recorder_module, "time", frozen)
    engine = Engine(load_scenario("01_bare"))
    recorders = [RunRecorder(tmp_path, engine) for _ in range(3)]
    for rec in recorders:
        rec.close()
    first, second, third = (rec.run_id for rec in recorders)
    assert (second, third) == (f"{first}-2", f"{first}-3")
    for rec in recorders:
        assert rec.dir.name == rec.run_id
        assert json.loads((rec.dir / "manifest.json").read_text(encoding="utf-8"))["run_id"] == rec.run_id


# --------------------------------------------------------------------------- 時系列は tick の格子に載る
def trajectory_every(session: SimSession) -> int:
    return round(1.0 / (session.config.trajectory_hz * session._engine.timestep))


def test_trajectory_rows_land_on_the_same_ticks_however_the_run_is_driven(tmp_path):
    """時系列の行は tick の格子（開始 tick + k × 間隔）に載る。以前は「進める操作 1 回の後に、前の行から間隔以上
    経っていれば 1 行」だったので、自走（進み方が壁時計しだい）では行の tick が実行のたびに変わった。"""
    start, count = 7, 12  # 格子の起点を中途半端な tick にする

    def record(base: Path, drive) -> list[dict]:
        session = open_session(base, "02_passive_joints")
        try:
            every = trajectory_every(session)
            step_and_wait(session, start)
            session.submit({"type": "start_recording"}, timeout=DEADLINE)
            drive(session, every * count + every // 2)
            session.submit({"type": "pause"}, timeout=DEADLINE)
            session.submit({"type": "stop_recording"}, timeout=DEADLINE)
            path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
        finally:
            close_session(session)
        rows = [r for r in read_jsonl(path) if r["tick"] <= start + every * count]
        assert [r["tick"] for r in rows] == [start + every * k for k in range(count + 1)]
        return rows

    def free_running(session, ticks):
        session.submit({"type": "resume"}, timeout=DEADLINE)
        wait_until(lambda: session.tick >= start + ticks, what="自走")

    def small_steps(session, ticks):
        done = 0
        for n in (1, 2, 3, 49, 51, 100, 13, 37, 250):
            step_and_wait(session, n)
            done += n
        step_and_wait(session, max(ticks - done, 1))

    in_one_go = record(tmp_path / "a", lambda session, ticks: step_and_wait(session, ticks))
    assert record(tmp_path / "b", small_steps) == in_one_go
    assert record(tmp_path / "c", free_running) == in_one_go, "同じ tick の行は、進め方に依らず同じ内容"


def test_trajectory_grid_restarts_at_a_reset(tmp_path):
    session = open_session(tmp_path, "02_passive_joints")
    try:
        every = trajectory_every(session)
        session.submit({"type": "start_recording"}, timeout=DEADLINE)
        step_and_wait(session, 2 * every + 20)
        session.submit({"type": "reset"}, timeout=DEADLINE)
        step_and_wait(session, 2 * every)
        session.submit({"type": "start_recording"}, timeout=DEADLINE)  # 記録中の再開始は格子を動かさない
        step_and_wait(session, every)
        path = Path(session.status()["run_dir"]) / "trajectory.jsonl"
    finally:
        close_session(session)
    rows = read_jsonl(path)
    reset_tick = 2 * every + 20
    assert [(r["tick"], r["epoch"]) for r in rows] == [
        (0, 0), (every, 0), (2 * every, 0),
        (reset_tick, 1), (reset_tick + every, 1), (reset_tick + 2 * every, 1), (reset_tick + 3 * every, 1)]
    assert rows[3]["time"] == 0.0, "リセット直後の状態（物理時間 0）から取り直す"


# --------------------------------------------------------------------------- コードの指紋（記録の後でコードが変わったか）
def test_manifest_records_a_fingerprint_of_the_code(run_copy):
    manifest = json.loads((run_copy / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["code_sha256"] == recorder_module.CODE_SHA256  # 読み込んだ時点の指紋（テストの途中でソースを書き換えても変わらない）
    assert SHA256.match(manifest["code_sha256"])
    assert_replay_ok(run_copy)
    assert replay(run_copy).notes == []


def test_code_fingerprint_ignores_line_endings_and_follows_the_source(tmp_path, monkeypatch):
    """改行コード（CRLF / LF）の違いは無視し、積分に関わるソースが 1 文字でも変われば別の値になる。"""
    package = tmp_path / "fingersim"
    for folder, name, text in (("model", "a.py", "x = 1\ny = 2\n"), ("sim", "engine.py", "z = 3\n"), ("sim", "diagnostics.py", "w = 4\n")):
        (package / folder).mkdir(parents=True, exist_ok=True)
        (package / folder / name).write_bytes(text.encode())
    monkeypatch.setattr(recorder_module, "__file__", str(package / "sim" / "recorder.py"))
    first = recorder_module._code_digest()
    assert SHA256.match(first)
    (package / "model" / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert recorder_module._code_digest() == first
    (package / "sim" / "engine.py").write_bytes(b"z = 30\n")
    assert recorder_module._code_digest() != first
    (package / "sim" / "diagnostics.py").unlink()
    assert recorder_module._code_digest() == "unknown", "読めなければ unknown（記録や再生は止めない）"


def test_replay_says_when_the_code_changed_after_the_recording(run_copy):
    """以前: エンジンを書き換えた後に古い記録を再生すると、モデルのハッシュが同じ記録では、理由の説明なしに
    「状態が一致しない」とだけ報告された（版の番号は、開発中は変わらない）。"""
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["code_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    result = replay(run_copy)
    assert result.ok is True, "ハッシュが合っている限り、コードの違いは注記にとどめる"
    assert len(result.notes) == 1 and "コードが記録時と異なります" in result.notes[0] and "00000000000" in result.notes[0]


def test_replay_of_an_old_recording_that_does_not_match_explains_the_missing_fingerprint(run_copy):
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    del manifest["code_sha256"]
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert replay(run_copy).notes == [], "一致しているなら、指紋が無いことは言わない"
    rows = read_jsonl(run_copy / "checkpoints.jsonl")
    rows[1]["sha256"] = "f" * 64
    write_jsonl(run_copy / "checkpoints.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False and any("code_sha256" in note and "古い記録" in note and "比べられません" in note for note in result.notes)



# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_code_fingerprint_follows_every_file_it_covers(tmp_path, monkeypatch):
    """model/ のどのファイルを書き換えても、engine.py・diagnostics.py を書き換えても、指紋は別の値になる
    （上の検査は engine.py の書き換えしか確かめていない）。対象でないファイル（recorder.py 自身など）では変わらない。"""
    package = tmp_path / "fingersim"
    files = {("model", "a.py"): b"x = 1\n", ("model", "b.py"): b"y = 2\n", ("model", "c.py"): b"v = 5\n",
             ("sim", "engine.py"): b"z = 3\n", ("sim", "diagnostics.py"): b"w = 4\n"}
    for (folder, name), content in files.items():
        (package / folder).mkdir(parents=True, exist_ok=True)
        (package / folder / name).write_bytes(content)
    monkeypatch.setattr(recorder_module, "__file__", str(package / "sim" / "recorder.py"))
    first = recorder_module._code_digest()
    assert SHA256.match(first)
    seen = {first}
    for (folder, name), content in files.items():
        (package / folder / name).write_bytes(content + b"# changed\n")
        seen.add(recorder_module._code_digest())
        (package / folder / name).write_bytes(content)
        assert recorder_module._code_digest() == first
    assert len(seen) == 1 + len(files), "書き換えたファイルごとに別の値になる"
    (package / "sim" / "recorder.py").write_bytes(b"not part of the fingerprint\n")
    (package / "model" / "notes.txt").write_bytes(b"not python\n")
    assert recorder_module._code_digest() == first


def test_code_fingerprint_tells_which_file_holds_the_code(tmp_path, monkeypatch):
    """同じ中身でも、ファイルの名前が違えば別の値になる（名前も指紋に入れている）。"""
    package = tmp_path / "fingersim"
    for folder, name in (("model", "a.py"), ("sim", "engine.py"), ("sim", "diagnostics.py")):
        (package / folder).mkdir(parents=True, exist_ok=True)
        (package / folder / name).write_bytes(b"x = 1\n")
    monkeypatch.setattr(recorder_module, "__file__", str(package / "sim" / "recorder.py"))
    first = recorder_module._code_digest()
    (package / "model" / "a.py").rename(package / "model" / "b.py")
    assert recorder_module._code_digest() != first


# =========================================================================== 2 回目の独立検証で見つかった欠陥の再発防止
@pytest.mark.parametrize("side", ["recorded", "current", "both"])
def test_fingerprint_that_could_not_be_computed_is_not_reported_as_a_difference(run_copy, monkeypatch, side):
    """ソースを読めない環境（.pyc だけの配布など）では、指紋は unknown になる。比べられないだけで、コードが違うとは
    言えない: 一致している間は何も言わず、状態が合わなかったときに「比べられない」と添える。以前は、片方が unknown
    だと「コードが記録時と異なります」と出て、両方が unknown だと、合わなかったときにも何も出なかった。"""
    path = run_copy / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if side in ("recorded", "both"):
        manifest["code_sha256"] = "unknown"
        path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if side in ("current", "both"):
        monkeypatch.setattr(recorder_module, "CODE_SHA256", "unknown")
    result = replay(run_copy)
    assert result.ok is True and result.notes == []
    rows = read_jsonl(run_copy / "checkpoints.jsonl")
    rows[1]["sha256"] = "f" * 64
    write_jsonl(run_copy / "checkpoints.jsonl", rows)
    result = replay(run_copy)
    assert result.ok is False
    assert [note for note in result.notes if "code_sha256" in note and "比べられません" in note]
    assert not [note for note in result.notes if "コードが記録時と異なります" in note]
