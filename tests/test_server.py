"""HTTP / WebSocket サーバ（fingersim.server.app）のテスト。

方針
    * 基本は fastapi.testclient.TestClient（ポートを開かない）。lifespan を動かすため必ず with で使う。
    * WebSocket の受信は別スレッドで行い、期限付きで取り出す（:class:`WsReader`）。サーバが黙っても
      テストが固まらない。受け取ったメッセージは全て「NaN / Infinity を許さない JSON」として読む。
    * 「読まなくなったクライアント」の検証だけは、実際のソケットの送信詰まりが必要なので、
      空きポート（port=0）で uvicorn を立て、必ず止める。
    * コアに欠陥を見つけたら、期待する振る舞いを書いたテストを xfail(strict=True) で残す。このファイルの分は
      全て直ったので、通常のテストに戻してある（「かつての欠陥の再発防止」）。
    * TestClient の既定の Host（testserver）は、本番と同じ設定のアプリでは許可されない。make_client が
      テスト用の許可ホスト（TEST_HOSTS）を明示して渡す。
"""

from __future__ import annotations

import base64
import contextlib
import inspect
import json
import logging
import math
import mimetypes
import os
import queue
import re
import signal
import socket
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import httpx
import mujoco
import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import fingersim
from fingersim.model.scenario import Scenario
from fingersim.model.tissues import CATALOG, PRESETS
from fingersim.scenarios import list_scenarios, load_scenario
from fingersim.server import app as app_module
from fingersim.server.app import ENGINE_COMMANDS, MAX_MESSAGE_BYTES, PROTOCOL_VERSION, WEB_DIR, Settings, create_app
from fingersim.sim.diagnostics import HealthMonitor
from fingersim.sim.engine import Engine
from fingersim.sim.session import CONTROL_COMMANDS, SessionBusy, SimSession

DEADLINE = 30.0  # ポーリング・受信待ちの期限 [s]
STREAM = "/api/v1/stream"
CSP = ("default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' ws: wss:; "
       "frame-ancestors 'none'")
LOCAL = {"host": "127.0.0.1:8000", "origin": "http://127.0.0.1:8000"}  # ブラウザが自分の画面から送る要求
#: TestClient は Host: testserver で要求を送る。本番のアプリはこの名前を許可しない（設定した名前だけ）ので、
#: テストの側で許可ホストに足す
TEST_HOSTS = (*app_module.LOCAL_HOSTS, "testserver")


# --------------------------------------------------------------------------- 補助
def wait_until(pred, timeout: float = DEADLINE, what: str = "condition"):
    end = time.monotonic() + timeout
    while True:
        value = pred()
        if value:
            return value
        if time.monotonic() >= end:
            pytest.fail(f"{timeout:.0f} 秒待っても満たされなかった: {what}")
        time.sleep(0.003)


def strict_loads(text: str | bytes):
    """NaN / Infinity を拒否して JSON を読む（ブラウザの JSON.parse と同じ厳しさ）。"""

    def reject(token: str):
        raise ValueError(f"JSON に非有限値 {token} が含まれている")

    return json.loads(text, parse_constant=reject)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def session_of(client: TestClient) -> SimSession:
    return client.app.state.session


def post_command(client: TestClient, command: dict, **kwargs) -> httpx.Response:
    return client.post("/api/v1/commands", json=command, **kwargs)


def metric_samples(text: str) -> dict[str, float]:
    """Prometheus のテキスト形式を読む。{"名前{ラベル}": 値}。形式に合わない行があれば失敗。"""
    sample = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[a-zA-Z_][a-zA-Z0-9_]*="[^"\\\n]*"'
                        r'(?:,[a-zA-Z_][a-zA-Z0-9_]*="[^"\\\n]*")*\})? (\S+)$')
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        match = sample.match(line)
        assert match, f"Prometheus の標本行として読めない: {line!r}"
        key = match.group(1) + (match.group(2) or "")
        assert key not in out, f"同じ標本が 2 回出ている: {key}"
        out[key] = float(match.group(3))
    return out


class WsReader:
    """TestClient の WebSocket を別スレッドで読み、期限付きで取り出す。受信したものは ``log`` に順に残る。"""

    def __init__(self, ws):
        self.ws = ws
        self.log: list[dict] = []
        self._queue: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._pump, name="ws-test-reader", daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while True:
                self._queue.put(self.ws.receive_text())
        except BaseException as e:  # noqa: BLE001  切断（WebSocketDisconnect など）で終わる
            self._queue.put(e)

    def send(self, message: dict) -> None:
        self.ws.send_json(message)

    def command(self, mid, command) -> None:
        self.send({"t": "cmd", "id": mid, "command": command})

    def next(self, timeout: float = DEADLINE) -> dict:
        try:
            item = self._queue.get(timeout=max(timeout, 0.001))
        except queue.Empty:
            pytest.fail("WebSocket から期限内にメッセージが届かなかった")
        if isinstance(item, BaseException):
            raise item
        message = strict_loads(item)  # 全メッセージが厳密な JSON であること
        assert isinstance(message, dict) and isinstance(message.get("t"), str)
        self.log.append(message)
        return message

    def until(self, pred, what: str = "message", timeout: float = DEADLINE) -> dict:
        """``pred(message)`` を満たすメッセージが来るまで読む（途中のメッセージも log に残る）。"""
        end = time.monotonic() + timeout
        while True:
            remaining = end - time.monotonic()
            if remaining <= 0:
                pytest.fail(f"WebSocket: 期限内に届かなかった: {what}")
            message = self.next(remaining)
            if pred(message):
                return message

    def until_log(self, pred, what: str = "messages", timeout: float = DEADLINE) -> None:
        """``pred(log)`` が成り立つまで読む（順不同で届く複数の応答を待つのに使う）。"""
        end = time.monotonic() + timeout
        while not pred(self.log):
            remaining = end - time.monotonic()
            if remaining <= 0:
                pytest.fail(f"WebSocket: 期限内にそろわなかった: {what}")
            self.next(remaining)

    def ack(self, mid) -> dict:
        return self.until(lambda m: m["t"] == "ack" and m["id"] == mid, what=f"ack id={mid!r}")

    def of(self, kind: str) -> list[dict]:
        return [m for m in self.log if m["t"] == kind]

    def events(self) -> list[dict]:
        return [e for m in self.of("events") for e in m["events"]]

    def join(self) -> None:
        self._thread.join(5.0)


@contextlib.contextmanager
def open_ws(client: TestClient, **kwargs):
    with client.websocket_connect(STREAM, **kwargs) as ws:
        reader = WsReader(ws)
        yield reader
    reader.join()


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """MuJoCo の警告ログや、相対パスの runs/ をリポジトリ直下に作らせない。"""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def make_client(tmp_path):
    """TestClient を作る（lifespan 付き）。終了時にシミュレーションスレッドが残っていないことまで確かめる。"""
    before = {t for t in threading.enumerate() if t.name == "fingersim-sim"}
    with contextlib.ExitStack() as stack:

        def make(scenario: str = "04_full_finger", *, runs: bool = True, raise_server_exceptions: bool = True,
                 base_url: str = "http://testserver", **settings) -> TestClient:
            settings.setdefault("allowed_hosts", TEST_HOSTS)
            cfg = Settings(scenario=scenario, runs_dir=str(tmp_path / "runs") if runs else None, **settings)
            client = TestClient(create_app(cfg), raise_server_exceptions=raise_server_exceptions, base_url=base_url)
            stack.enter_context(client)
            return client

        yield make
    leaked = [t for t in threading.enumerate() if t.name == "fingersim-sim" and t not in before and t.is_alive()]
    assert leaked == [], "サーバ終了後もシミュレーションスレッドが残っている"


@pytest.fixture
def client(make_client) -> TestClient:
    return make_client()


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


# --------------------------------------------------------------------------- 監視用の口
def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_readyz_reports_ready_while_the_simulation_thread_runs(client):
    r = client.get("/readyz")
    assert r.status_code == 200 and r.json() == {"status": "ready"}
    assert session_of(client).alive


def test_metrics_is_valid_prometheus_text(client):
    wait_until(lambda: session_of(client).tick > 0, what="自走開始")
    r = client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain; version=0.0.4")
    text = r.text
    assert text.endswith("\n")

    samples = metric_samples(text)  # 全ての標本行が「名前{ラベル} 値」
    declared: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            match = re.fullmatch(r"# TYPE ([a-zA-Z_:][a-zA-Z0-9_:]*) (counter|gauge|histogram|summary|untyped)", line)
            assert match, f"コメント行が TYPE 宣言として読めない: {line!r}"
            assert match.group(1) not in declared, f"TYPE 宣言の重複: {match.group(1)}"
            declared[match.group(1)] = match.group(2)
        else:
            name = line.split("{")[0].split(" ")[0]
            assert name in declared, f"TYPE 宣言より前に標本がある: {name}"
    assert {key.split("{")[0] for key in samples} == set(declared)
    assert all(name.startswith("fingersim_") for name in declared)
    assert all(name.endswith("_total") for name, kind in declared.items() if kind == "counter")

    assert samples["fingersim_up"] == 1
    assert samples["fingersim_halted"] == 0
    assert samples["fingersim_sim_steps_total"] > 0
    assert samples["fingersim_ws_clients"] == 0
    assert {'fingersim_commands_total{result="ok"}', 'fingersim_commands_total{result="error"}'} <= set(samples)
    # エネルギー収支: 残差だけでなく、作られた量・散逸した量も出す（残差 0 でも「作られて散逸した」は見分けたい）
    assert {"fingersim_energy_residual_joules", "fingersim_energy_created_joules",
            "fingersim_energy_dissipated_joules"} <= set(samples)
    assert all(math.isfinite(samples[name]) for name in samples if name.startswith("fingersim_energy_"))
    assert samples["fingersim_model_builds_total"] == 1, "初期構築は 1 回と数える"


def test_metrics_follow_commands_and_halt(client, force_halt):
    def samples() -> dict[str, float]:
        return metric_samples(client.get("/metrics").text)

    # 起動時の構築イベントが数え終わってから基準を取る（増分だけを見る）
    wait_until(lambda: samples()["fingersim_events_total"] >= 1, what="起動時のイベントの回収")
    before = samples()
    assert post_command(client, {"type": "detach", "tissue": "fds"}).status_code == 200
    assert post_command(client, {"type": "bogus"}).status_code == 400
    wait_until(lambda: samples()["fingersim_model_builds_total"] == before["fingersim_model_builds_total"] + 1,
               what="作り直し回数の反映")
    after = samples()
    assert after['fingersim_commands_total{result="ok"}'] == before['fingersim_commands_total{result="ok"}'] + 1
    assert after['fingersim_commands_total{result="error"}'] == before['fingersim_commands_total{result="error"}'] + 1
    assert after["fingersim_sim_steps_total"] >= before["fingersim_sim_steps_total"]
    assert after["fingersim_frames_published_total"] > before["fingersim_frames_published_total"]

    # 発散して停止しても /readyz は ready のまま（スレッドは生きている）。停止はメトリクスで分かる
    force_halt()
    wait_until(lambda: samples()["fingersim_halted"] == 1, what="停止の反映")
    assert client.get("/readyz").status_code == 200
    assert samples()["fingersim_up"] == 1
    assert client.get("/api/v1/state").json()["diag"]["halted"] == "forced_for_test"
    assert [e["reason"] for e in client.get("/api/v1/events").json()["events"] if e["type"] == "halted"] == [
        "forced_for_test"]
    assert post_command(client, {"type": "reset"}).status_code == 200
    wait_until(lambda: samples()["fingersim_halted"] == 0, what="リセットで復帰")


def test_crashed_simulation_thread_is_reported_everywhere(client, monkeypatch):
    session = session_of(client)

    def boom(self, n=1):
        raise RuntimeError("boom in step")

    monkeypatch.setattr(Engine, "step", boom)
    wait_until(lambda: session.crashed is not None, what="異常終了の検出")

    r = client.get("/readyz")
    assert r.status_code == 503
    assert r.json()["status"] == "unavailable" and "boom in step" in r.json()["crashed"]
    # 外へ出すのは例外の種類と文面の 1 行だけ（以前はトレースバック全体 = ソースのパスや行を配っていた）
    assert r.json()["crashed"] == "RuntimeError: boom in step"
    assert "Traceback" in session.crash_traceback and "boom in step" in session.crash_traceback
    assert client.get("/healthz").status_code == 200, "プロセス自体は生きている"
    assert metric_samples(client.get("/metrics").text)["fingersim_up"] == 0
    status = client.get("/api/v1/status").json()
    assert status["alive"] is False and "boom in step" in status["crashed"]

    r = post_command(client, {"type": "pause"})
    assert r.status_code == 503 and "simulation unavailable" in r.json()["detail"]
    r = client.post("/api/v1/scenario", content=b"tissues: []")
    assert r.status_code == 503
    assert client.get("/api/v1/state").status_code == 200, "最後のフレームは読める"
    assert any(e["type"] == "crashed" for e in client.get("/api/v1/events").json()["events"])

    with open_ws(client) as ws:
        assert ws.next()["t"] == "hello"
        ws.command(1, {"type": "pause"})
        ack = ws.ack(1)
        assert ack["ok"] is False and "simulation unavailable" in ack["error"]


def test_busy_session_is_reported_as_503(client, monkeypatch):
    def busy(command):
        future: Future = Future()
        future.set_exception(SessionBusy("command queue is full"))
        return future

    monkeypatch.setattr(session_of(client), "submit_async", busy)
    r = post_command(client, {"type": "pause"})
    assert r.status_code == 503 and "command queue is full" in r.json()["detail"]
    r = client.post("/api/v1/scenario", content=b"tissues: []")
    assert r.status_code == 503
    with open_ws(client) as ws:
        ws.command("q", {"type": "pause"})
        ack = ws.ack("q")
        assert ack["ok"] is False and ack["error"] == "command queue is full"


# --------------------------------------------------------------------------- REST: 読み取り
def test_meta_contents(client):
    r = client.get("/api/v1/meta")
    assert r.status_code == 200
    meta = strict_loads(r.content)
    assert set(meta) == {"protocol", "versions", "catalog", "tissue_presets", "scenarios", "provenance", "commands",
                         "frame_hz"}
    assert meta["protocol"] == PROTOCOL_VERSION == 1
    assert meta["versions"] == {"fingersim": fingersim.__version__, "mujoco": mujoco.__version__}
    assert meta["frame_hz"] == 60.0

    catalog = meta["catalog"]
    assert len(catalog) == 15
    assert [t["id"] for t in catalog] == [t.id for t in CATALOG], "カタログ順（= モデルの組み立て順）"
    for entry in catalog:
        assert {"id", "label_ja", "label_en", "group", "description_ja", "color", "tunable", "sources",
                "muscles"} <= set(entry)
        assert entry["group"] in {"muscle", "aponeurosis", "ligament", "joint"}
        assert len(entry["color"]) == 4
        assert set(entry["sources"]) <= set(meta["provenance"]), "出典の参照先が存在する"
    muscles = {m["id"]: m["fmax"] for entry in catalog for m in entry["muscles"]}
    assert set(muscles) == {"edc", "intrinsic", "fdp", "fds"} and all(f > 0 for f in muscles.values())

    assert meta["tissue_presets"] == {name: list(ids) for name, ids in PRESETS.items()}
    assert set(meta["tissue_presets"]) == {"bare", "passive_joints", "extensor_mechanism", "full"}
    assert meta["tissue_presets"]["bare"] == [] and len(meta["tissue_presets"]["full"]) == 15

    assert meta["scenarios"] == list_scenarios()
    assert [s["id"] for s in meta["scenarios"]] == [
        "01_bare", "02_passive_joints", "03_extensor_mechanism", "04_full_finger", "05_mallet_finger",
        "06_boutonniere", "07_coupling_test", "08_zero_gravity"]
    assert all(set(s) == {"id", "name", "description"} for s in meta["scenarios"])

    assert all(set(p) == {"source", "confidence", "note"} for p in meta["provenance"].values())
    assert meta["commands"]["control"] == list(CONTROL_COMMANDS)
    assert meta["commands"]["engine"] == ENGINE_COMMANDS


def test_meta_command_list_matches_the_engine_implementation(client):
    """利用者向けのコマンド一覧が実装（Engine._cmd_*）とずれていないこと。引数名まで照合する。"""
    documented = client.get("/api/v1/meta").json()["commands"]["engine"]
    implemented = {name[len("_cmd_"):] for name in dir(Engine) if name.startswith("_cmd_")}
    assert set(documented) == implemented
    for name, arguments in documented.items():
        signature = inspect.signature(getattr(Engine, f"_cmd_{name}"))
        assert set(arguments) == set(signature.parameters) - {"self"}, name
    assert not set(documented) & set(CONTROL_COMMANDS)


def test_meta_commands_are_all_accepted_by_the_server(client):
    """一覧にあるコマンドは、少なくとも「未知のコマンド」としては拒否されない。"""
    examples = {
        "attach": {"tissue": "fds"}, "detach": {"tissue": "fds"},
        "set_tissues": {"tissues": ["edc", "fdp", "terminal_tendon"]},
        "set_tissue_setting": {"tissue": "terminal_tendon", "slack_mm": 1.0},
        "set_muscle_force": {"muscle": "edc", "force": 1.0}, "lock_joint": {"joint": "mcp"},
        "unlock_joint": {"joint": "mcp"}, "set_joint_torque": {"joint": "mcp", "torque": 0.0},
        "set_pose": {"pose_deg": {"pip": 10.0}}, "kick": {"joint": "dip", "deg_s": 1.0},
        "set_options": {"gravity": [0.0, 0.0, -9.81]}, "reset": {},
        "load_scenario": {"scenario": {"name": "empty", "tissues": []}},
        "pause": {}, "resume": {}, "step": {"n": 1}, "set_speed": {"speed": 1.0}, "start_recording": {},
        "stop_recording": {},
    }
    commands = client.get("/api/v1/meta").json()["commands"]
    assert set(examples) == set(commands["engine"]) | set(commands["control"])
    for name in [*commands["control"], *commands["engine"]]:
        r = post_command(client, {"type": name, **examples[name]})
        assert r.status_code == 200, (name, r.text)
        assert r.json()["ok"] is True and isinstance(r.json()["result"], dict)


def test_state_returns_the_latest_frame(client):
    wait_until(lambda: session_of(client).tick > 0, what="自走開始")
    r = client.get("/api/v1/state")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    frame = strict_loads(r.content)
    assert {"epoch", "step", "time", "joints", "nodes", "strings", "muscles", "energy", "diag", "session"} <= set(frame)
    assert set(frame["joints"]) == {"mcp", "pip", "dip"}
    assert frame["session"]["paused"] is False

    later = wait_until(lambda: (f := strict_loads(client.get("/api/v1/state").content))["time"] > frame["time"] and f,
                       what="後のフレームでは時間が進んでいる")
    assert later["session"]["tick"] > frame["session"]["tick"]


def test_scene_matches_the_frame_epoch_and_scenario(client):
    r = client.get("/api/v1/scene")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    scene = strict_loads(r.content)
    assert scene["epoch"] == 0 and scene["joints"] == ["mcp", "pip", "dip"]
    assert scene["scenario"] == client.get("/api/v1/scenario").json()
    assert scene["tissues"] == load_scenario("04_full_finger").tissues

    assert post_command(client, {"type": "detach", "tissue": "fds"}).status_code == 200
    scene = wait_until(lambda: (s := client.get("/api/v1/scene").json())["epoch"] == 1 and s, what="エポック 1 のシーン")
    assert "fds" not in scene["tissues"] and "fds" not in {s["name"] for s in scene["strings"]}
    wait_until(lambda: client.get("/api/v1/state").json()["epoch"] == 1, what="エポック 1 のフレーム")


def test_status_fields(client, tmp_path):
    status = client.get("/api/v1/status").json()
    assert {"alive", "crashed", "paused", "speed", "tick", "realtime_factor", "step_rate", "load", "run_id",
            "run_dir", "recording", "trajectory_rows", "queue", "commands_ok", "commands_error", "frames",
            "overruns", "builds", "events", "lag_dropped"} == set(status)
    assert status["alive"] is True and status["crashed"] is None and status["paused"] is False
    run = Path(status["run_dir"])
    assert run.parent == tmp_path / "runs" and run.is_dir() and run.name == status["run_id"]
    assert (run / "manifest.json").is_file()


def test_recording_can_be_disabled(make_client, tmp_path):
    client = make_client(runs=False)
    status = client.get("/api/v1/status").json()
    assert status["run_id"] is None and status["run_dir"] is None
    r = post_command(client, {"type": "start_recording"})
    assert r.status_code == 400 and "recording is disabled" in r.json()["detail"]
    assert not (tmp_path / "runs").exists()


def test_start_paused_setting(make_client):
    client = make_client(start_paused=True)
    assert client.get("/api/v1/status").json()["paused"] is True
    assert post_command(client, {"type": "step", "n": 3}).json() == {"ok": True, "result": {"paused": True, "speed": 1.0}}
    wait_until(lambda: client.get("/api/v1/status").json()["tick"] == 3, what="3 ステップ進む")
    assert client.get("/api/v1/state").json()["step"] == 3


def test_events_endpoint(client):
    for tissue in ("fds", "orl"):
        assert post_command(client, {"type": "detach", "tissue": tissue}).status_code == 200
    assert post_command(client, {"type": "pause"}).status_code == 200
    wait_until(lambda: sum(e["type"] == "rebuilt" for e in client.get("/api/v1/events").json()["events"]) == 2,
               what="作り直しのイベント")

    body = strict_loads(client.get("/api/v1/events").content)
    assert set(body) == {"last", "events"}
    events = body["events"]
    assert [e["seq"] for e in events] == list(range(1, body["last"] + 1)), "既定（since=0）は最初から、連番で"
    assert [e["removed"] for e in events if e["type"] == "rebuilt"] == [["fds"], ["orl"]]

    since = events[2]["seq"]
    newer = client.get("/api/v1/events", params={"since": since}).json()
    assert [e["seq"] for e in newer["events"]] == [e["seq"] for e in events if e["seq"] > since]
    assert client.get("/api/v1/events", params={"since": newer["last"]}).json()["events"] == []
    assert client.get("/api/v1/events", params={"since": "abc"}).status_code == 422


def test_scenario_as_json_and_yaml(client):
    expected = load_scenario("04_full_finger")
    r = client.get("/api/v1/scenario")
    assert r.status_code == 200
    assert Scenario.model_validate(r.json()) == expected

    r = client.get("/api/v1/scenario", params={"format": "yaml"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/yaml; charset=utf-8"
    assert r.headers["content-disposition"] == 'attachment; filename="scenario.yaml"'
    assert Scenario.model_validate(yaml.safe_load(r.content.decode("utf-8"))) == expected
    assert expected.name in r.text, "日本語の名前がエスケープされずに読める"

    # 操作した結果（組織・筋力の指令値・保持）が「現在のシナリオ」に反映される
    post_command(client, {"type": "detach", "tissue": "fds"})
    post_command(client, {"type": "set_muscle_force", "muscle": "edc", "force": 6.5})
    post_command(client, {"type": "lock_joint", "joint": "mcp", "deg": 15.0})
    current = Scenario.model_validate(client.get("/api/v1/scenario").json())
    assert "fds" not in current.tissues and current.muscle_forces["edc"] == 6.5
    assert current.locked_joints_deg == {"mcp": 15.0}
    assert Scenario.model_validate(yaml.safe_load(client.get("/api/v1/scenario?format=yaml").text)) == current


def test_model_xml_compiles_in_mujoco(client):
    r = client.get("/api/v1/model.xml")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/xml"
    assert r.headers["content-disposition"] == 'attachment; filename="fingersim_model.xml"'
    model = mujoco.MjModel.from_xml_string(r.text)
    engine_model = session_of(client)._engine.model
    assert (model.nq, model.nv, model.ntendon, model.nu) == (engine_model.nq, engine_model.nv, engine_model.ntendon,
                                                             engine_model.nu)
    # 刻み幅は engine.timestep と比べる。動いているモデルの opt.timestep は、計算スレッドが 1 ステップを細分して
    # 積分している間だけ一時的に小さくなるので、別スレッドから読むと食い違うことがある
    assert model.opt.timestep == session_of(client)._engine.timestep
    scene = client.get("/api/v1/scene").json()
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, i) for i in range(model.ntendon)}
    assert {s["name"] for s in scene["strings"]} <= names

    post_command(client, {"type": "load_scenario", "scenario": load_scenario("01_bare").model_dump(mode="json")})
    bare = mujoco.MjModel.from_xml_string(client.get("/api/v1/model.xml").text)  # 現在のモデルに追従する
    assert bare.ntendon == 0 and bare.nq == 3


def test_bundled_scenarios(client):
    r = client.get("/api/v1/scenarios")
    assert r.status_code == 200 and r.json() == {"scenarios": list_scenarios()}
    assert len(r.json()["scenarios"]) == 8
    for entry in r.json()["scenarios"]:
        one = client.get(f"/api/v1/scenarios/{entry['id']}")
        assert one.status_code == 200
        scenario = Scenario.model_validate(one.json())
        assert scenario == load_scenario(entry["id"]) and scenario.name == entry["name"]


@pytest.mark.parametrize("scenario_id", ["no_such_scenario", "04_full_finger.yaml", "..%2F..%2Fcli", "__init__"])
def test_unknown_scenario_is_404(client, scenario_id):
    r = client.get(f"/api/v1/scenarios/{scenario_id}")
    assert r.status_code == 404


def test_unknown_api_path_is_404(client):
    assert client.get("/api/v1/no_such_endpoint").status_code == 404
    assert client.get("/no_such_file.js").status_code == 404


def test_create_app_rejects_an_unknown_scenario(tmp_path):
    with pytest.raises(ValueError, match="unknown scenario"):
        create_app(Settings(scenario="no_such_scenario", runs_dir=None))


def test_server_starts_from_a_yaml_file(make_client, tmp_path):
    path = tmp_path / "mine.yaml"
    scenario = Scenario(name="自作シナリオ", tissues=["edc", "joint_viscosity"], muscle_forces={"edc": 1.0})
    path.write_text(scenario.to_yaml(), encoding="utf-8")
    client = make_client(str(path))
    assert Scenario.model_validate(client.get("/api/v1/scenario").json()) == scenario


# --------------------------------------------------------------------------- REST: コマンド
def test_post_command_ok(client):
    command = {"type": "set_muscle_force", "muscle": "edc", "force": 3.0}
    r = post_command(client, command)
    assert r.status_code == 200
    # result はエンジンが返した結果そのもの（同じコマンドを別のエンジンに適用したものと比べる）
    assert r.json() == {"ok": True, "result": Engine(load_scenario("04_full_finger")).apply(command)}
    assert r.json()["result"]["force"] == 3.0
    assert client.get("/api/v1/scenario").json()["muscle_forces"]["edc"] == 3.0

    r = post_command(client, {"type": "pause"})
    assert r.json() == {"ok": True, "result": {"paused": True, "speed": 1.0}}
    assert client.get("/api/v1/status").json()["paused"] is True


@pytest.mark.parametrize(("body", "detail"), [
    pytest.param(b'{"type": "no_such_command"}', "no_such_command", id="unknown-type"),
    pytest.param(b'{"type": "attach", "tissue": "no_such_tissue"}', "no_such_tissue", id="unknown-tissue"),
    pytest.param(b'{"type": "set_muscle_force", "muscle": "edc", "force": -1}', "", id="out-of-range"),
    pytest.param(b'{"type": "attach"}', "", id="missing-argument"),
    pytest.param(b'{"type": "attach", "tissue": "fds", "unexpected": 1}', "", id="unexpected-argument"),
    pytest.param(b'{"type": "set_speed", "speed": 99}', "set_speed", id="control-out-of-range"),
    pytest.param(b'{"tissue": "edc"}', "type", id="no-type"),
    pytest.param(b"[1, 2]", "must be an object", id="array"),
    pytest.param(b'"pause"', "must be an object", id="string"),
    pytest.param(b"null", "must be an object", id="null"),
    pytest.param(b"{not json", "body must be JSON", id="broken-json"),
    pytest.param(b"", "body must be JSON", id="empty"),
    pytest.param(b"\xff\xfe\x00", "body must be JSON", id="not-utf8"),
])
def test_post_bad_command_is_400_and_changes_nothing(client, body, detail):
    scenario = client.get("/api/v1/scenario").json()
    r = client.post("/api/v1/commands", content=body)
    assert r.status_code == 400, r.text
    assert isinstance(r.json()["detail"], str) and r.json()["detail"], "理由が文字列で返る"
    assert detail in r.json()["detail"]
    assert client.get("/api/v1/scenario").json() == scenario
    assert client.get("/readyz").status_code == 200
    assert post_command(client, {"type": "pause"}).status_code == 200, "その後も普通に受け付ける"


def test_post_oversized_command_is_413(client):
    r = client.post("/api/v1/commands", content=b"x" * (MAX_MESSAGE_BYTES + 1))
    assert r.status_code == 413 and r.json()["detail"] == "command too large"
    valid_but_huge = json.dumps({"type": "pause", "padding": "p" * MAX_MESSAGE_BYTES}).encode()
    assert client.post("/api/v1/commands", content=valid_but_huge).status_code == 413
    assert session_of(client).status()["commands_ok"] == 0, "大きすぎる本文はセッションまで届かない"

    padded = b'{"type": "pause"}' + b" " * (MAX_MESSAGE_BYTES - len(b'{"type": "pause"}'))
    assert len(padded) == MAX_MESSAGE_BYTES
    assert client.post("/api/v1/commands", content=padded).status_code == 200, "上限ちょうどは受け付ける"


def test_post_scenario_yaml_loads_it(client):
    text = """
name: アップロードしたシナリオ
tissues: [fdp, edc, joint_viscosity]
muscle_forces: {edc: 2.0}
initial_pose_deg: {pip: 25}
"""
    r = client.post("/api/v1/scenario", content=text.encode("utf-8"))
    assert r.status_code == 200 and r.json() == {"ok": True, "name": "アップロードしたシナリオ"}

    current = Scenario.model_validate(client.get("/api/v1/scenario").json())
    assert current == Scenario.model_validate(yaml.safe_load(text))
    assert current.tissues == ["joint_viscosity", "edc", "fdp"], "組織はカタログ順に正規化される"
    scene = wait_until(lambda: (s := client.get("/api/v1/scene").json())["epoch"] == 1 and s, what="新しいシーン")
    assert scene["scenario"]["name"] == "アップロードしたシナリオ"
    events = client.get("/api/v1/events").json()["events"]
    assert [e["epoch"] for e in events if e["type"] == "built"] == [0, 1]


def test_post_scenario_accepts_json_and_round_trips_the_download(client):
    as_json = json.dumps(load_scenario("06_boutonniere").model_dump(mode="json")).encode("utf-8")
    r = client.post("/api/v1/scenario", content=as_json)
    assert r.status_code == 200 and r.json()["name"] == load_scenario("06_boutonniere").name

    downloaded = client.get("/api/v1/scenario?format=yaml").content  # ダウンロードしたものをそのまま戻せる
    post_command(client, {"type": "detach", "tissue": "fdp"})
    r = client.post("/api/v1/scenario", content=downloaded)
    assert r.status_code == 200
    assert Scenario.model_validate(client.get("/api/v1/scenario").json()) == load_scenario("06_boutonniere")


@pytest.mark.parametrize("body", [
    pytest.param(b"name: [unclosed", id="yaml-syntax"),
    pytest.param(b"tissues: [no_such_tissue]", id="unknown-tissue"),
    pytest.param(b"unknown_field: 1", id="unknown-field"),
    pytest.param(b"- just\n- a list", id="not-a-mapping"),
    pytest.param(b"options: {timestep: 10}", id="out-of-range"),
    pytest.param(b"preset: no_such_preset", id="unknown-preset"),
    pytest.param(b"\xff\xfe\x00", id="not-utf8"),
    pytest.param(b"!!python/object/apply:os.system ['echo unsafe']", id="unsafe-yaml-tag"),
])
def test_post_invalid_scenario_is_400_and_keeps_the_current_one(client, body):
    before = client.get("/api/v1/scenario").json()
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 400, r.text
    assert isinstance(r.json()["detail"], str) and r.json()["detail"]
    assert client.get("/api/v1/scenario").json() == before
    assert client.get("/api/v1/scene").json()["epoch"] == 0
    assert client.get("/readyz").status_code == 200


def test_post_oversized_scenario_is_413(client):
    body = b"description: " + b"x" * MAX_MESSAGE_BYTES
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 413 and r.json()["detail"] == "scenario too large"


# --------------------------------------------------------------------------- 安全対策
@pytest.mark.parametrize("origin", ["http://evil.example", "https://evil.example:8000", "http://127.0.0.1.evil.example",
                                    "http://localhost.evil.example", "null", "file://"])
def test_cross_origin_post_is_rejected(client, origin):
    """利用者が開いた別のウェブページから、ローカルのサーバを勝手に操作させない。"""
    before = client.get("/api/v1/scenario").json()
    r = post_command(client, {"type": "detach", "tissue": "fds"}, headers={"origin": origin})
    assert r.status_code == 403 and r.json() == {"error": "cross-origin request rejected"}
    r = client.post("/api/v1/scenario", content=b"tissues: []", headers={"origin": origin})
    assert r.status_code == 403
    assert client.get("/api/v1/scenario").json() == before, "拒否した要求は適用されていない"
    assert session_of(client).status()["commands_ok"] == 0


@pytest.mark.parametrize(("host", "origin"), [
    ("127.0.0.1:8000", "http://127.0.0.1:8000"),
    ("localhost:8000", "http://localhost:8000"),
    ("[::1]:8000", "http://[::1]:8000"),
    ("localhost", "http://localhost"),
])
def test_same_origin_post_is_accepted(client, host, origin):
    r = post_command(client, {"type": "pause"}, headers={"host": host, "origin": origin})
    assert r.status_code == 200 and r.json()["ok"] is True


def test_post_without_origin_is_accepted(client):
    """Origin を送らないクライアント（curl、Python スクリプト）はそのまま通す。"""
    assert "origin" not in {k.lower() for k in client.headers}
    assert post_command(client, {"type": "pause"}).status_code == 200


def test_responses_never_grant_cross_origin_read_access(client):
    """読み取り（GET）は Origin で拒否しないが、CORS の許可ヘッダは付けない（ブラウザが他サイトに読ませない）。"""
    for path in ("/api/v1/state", "/api/v1/meta", "/"):
        r = client.get(path, headers={"origin": "http://evil.example"})
        assert r.status_code == 200
        assert "access-control-allow-origin" not in r.headers
    preflight = client.options("/api/v1/commands", headers={"origin": "http://evil.example",
                                                            "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in preflight.headers


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "127.0.0.1.evil.example", "192.168.1.10:8000",
                                  ""])
def test_bad_host_header_is_rejected(client, host):
    """DNS リバインディング対策: 許可していない Host 名での要求は 400。"""
    for response in (
        client.get("/healthz", headers={"host": host}),
        client.get("/", headers={"host": host}),
        client.get("/api/v1/state", headers={"host": host}),
        post_command(client, {"type": "pause"}, headers={"host": host}),
    ):
        assert response.status_code == 400 and response.text == "Invalid host header"
    assert session_of(client).status()["commands_ok"] == 0


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:8000", "localhost:8000", "[::1]:8000", "LOCALHOST:8000"])
def test_local_host_headers_are_accepted(client, host):
    assert client.get("/healthz", headers={"host": host}).status_code == 200


def test_custom_allowed_hosts(make_client):
    client = make_client(allowed_hosts=("finger.lab",))
    assert client.get("/healthz", headers={"host": "finger.lab:8000"}).status_code == 200
    assert client.get("/healthz", headers={"host": "127.0.0.1:8000"}).status_code == 400, "指定したホストだけ"
    headers = {"host": "finger.lab:8000", "origin": "http://finger.lab:8000"}
    assert post_command(client, {"type": "pause"}, headers=headers).status_code == 200
    headers = {"host": "finger.lab:8000", "origin": "http://127.0.0.1:8000"}
    assert post_command(client, {"type": "pause"}, headers=headers).status_code == 403
    with open_ws(client, headers={"host": "finger.lab:8000", "origin": "http://finger.lab:8000"}) as ws:
        assert ws.next()["t"] == "hello"


def test_wildcard_allowed_hosts_accepts_any_host_but_not_cross_origin_writes(make_client):
    """--allowed-hosts '*' は「どの Host 名でも開ける」。よそのページからの書き込みまで許すわけではない。

    以前は Origin の検査も丸ごと無効になり、利用者が開いた別のウェブページから操作できた。
    """
    client = make_client(allowed_hosts=("*",))
    assert client.get("/healthz", headers={"host": "anything.example"}).status_code == 200
    same = {"host": "anything.example:8000", "origin": "http://anything.example:8000"}
    foreign = {"host": "anything.example:8000", "origin": "http://evil.example"}
    assert post_command(client, {"type": "pause"}, headers=same).status_code == 200, "自分の画面からは操作できる"
    assert post_command(client, {"type": "pause"}, headers={"host": "anything.example"}).status_code == 200
    r = post_command(client, {"type": "resume"}, headers=foreign)
    assert r.status_code == 403 and r.json() == {"error": "cross-origin request rejected"}
    assert client.get("/api/v1/status").json()["paused"] is True, "拒否した要求は適用されていない"
    with open_ws(client, headers=same) as ws:
        assert ws.next()["t"] == "hello"
    with pytest.raises(WebSocketDisconnect) as info, client.websocket_connect(STREAM, headers=foreign):
        pass
    assert info.value.code == 1008


@pytest.mark.parametrize(("allowed", "host", "origin"), [
    pytest.param(("*.lab.example",), "sim.lab.example:8000", "http://sim.lab.example:8000", id="wildcard-pattern"),
    pytest.param(("MyPC",), "mypc:8000", "http://mypc:8000", id="upper-case-setting"),
    pytest.param(("finger.lab",), "FINGER.LAB:8000", "http://finger.lab:8000", id="upper-case-host-header"),
    pytest.param(("*.lab.example",), "a.lab.example", "https://b.lab.example:8443", id="another-allowed-name"),
    pytest.param(("finger.lab",), "finger.lab", "http://finger.lab", id="default-port"),
])
def test_origin_check_follows_the_rules_of_the_host_check(make_client, allowed, host, origin):
    """以前: Host の検査（大文字小文字を区別しない、*.example.com に対応）と Origin の検査（完全一致）が食い違い、
    Host としては許可している名前でも、その画面からの操作（POST・WebSocket）が 403 / 1008 で拒否された。"""
    client = make_client(allowed_hosts=allowed, base_url=f"http://{host}")
    headers = {"host": host, "origin": origin}
    assert client.get("/healthz", headers={"host": host}).status_code == 200
    r = post_command(client, {"type": "pause"}, headers=headers)
    assert r.status_code == 200, r.text
    with open_ws(client, headers=headers) as ws:
        assert ws.next()["t"] == "hello"
    r = post_command(client, {"type": "pause"}, headers={"host": host, "origin": "http://evil.example"})
    assert r.status_code == 403


@pytest.mark.parametrize("origin", ["http://[::1", "http://", "//evil.example", "evil.example", "http://exa mple"])
def test_malformed_origin_is_rejected_not_an_error(client, origin):
    r = post_command(client, {"type": "pause"}, headers={"host": "127.0.0.1:8000", "origin": origin})
    assert r.status_code == 403


@pytest.mark.parametrize("hosts", [(), ("",), ("http://finger.lab",), ("finger.lab/x",), ("a b",), ("*lab",),
                                   ("fin*ger",), ("*.",), ("localhost:8000",), ("[::1]:8000",), ("*.lab:80",)])
def test_create_app_rejects_malformed_allowed_hosts(hosts):
    """``*.`` は末尾がドットの名前すべてに一致してしまう。「名前:ポート」はどの Host ヘッダにも一致しない
    （ポートを除いて照合するので、全ての要求が 400 になる）。どちらも起動前に断る。"""
    with pytest.raises(ValueError, match="allowed"):
        create_app(Settings(scenario="01_bare", runs_dir=None, allowed_hosts=hosts))


@pytest.mark.parametrize("hosts", [("::1",), ("[::1]",), ("fe80::1",), ("finger.lab", "*.lab.example"), ("*",)])
def test_create_app_accepts_ipv6_and_wildcard_allowed_hosts(hosts):
    create_app(Settings(scenario="01_bare", runs_dir=None, allowed_hosts=hosts))


def test_ipv6_loopback_host_header_is_accepted_by_default(make_client):
    """``fingersim serve --host ::1`` で開いた画面（Host: [::1]:8000）は、既定の許可ホストで通る。"""
    client = make_client("01_bare", allowed_hosts=app_module.LOCAL_HOSTS)
    assert client.get("/healthz", headers={"host": "[::1]:8000"}).status_code == 200
    r = post_command(client, {"type": "pause"}, headers={"host": "[::1]:8000", "origin": "http://[::1]:8000"})
    assert r.status_code == 200
    r = post_command(client, {"type": "pause"}, headers={"host": "[::1]:8000", "origin": "http://[::1]:9000"})
    assert r.status_code == 200, "許可ホストに載っている名前は、ポートが違っても通す（既知の制限）"
    r = post_command(client, {"type": "pause"}, headers={"host": "[::1]:8000", "origin": "http://[::2]:8000"})
    assert r.status_code == 403


def test_security_headers_on_every_kind_of_response(client):
    responses = [
        client.get("/"), client.get("/app.js"), client.get("/style.css"), client.get("/healthz"),
        client.get("/metrics"), client.get("/api/v1/state"), client.get("/api/v1/scenario?format=yaml"),
        client.get("/api/v1/model.xml"), client.get("/api/v1/no_such_endpoint"),
        post_command(client, {"type": "pause"}), post_command(client, {"type": "bogus"}),
        post_command(client, {"type": "pause"}, headers={"origin": "http://evil.example"}),
    ]
    responses += [
        client.get("/healthz", headers={"host": "evil.example"}),  # Host の検査で拒否した応答
        client.post("/api/v1/commands", content=b"x" * (MAX_MESSAGE_BYTES + 1)),
        client.get("/api/openapi.json"),
    ]
    assert [r.status_code for r in responses] == [200, 200, 200, 200, 200, 200, 200, 200, 404, 200, 400, 403,
                                                  400, 413, 200]
    for r in responses:  # 拒否の応答（403 / 400）にも付く。以前は 403 と Host 拒否の 400 には付いていなかった
        assert r.headers["x-content-type-options"] == "nosniff", r.url
        assert r.headers["content-security-policy"] == CSP, r.url
        assert r.headers["cache-control"] == "no-store", r.url
        assert r.headers["x-frame-options"] == "DENY", r.url
    directives = dict(part.strip().split(" ", 1) for part in CSP.split(";"))
    assert directives["default-src"] == "'self'", "スクリプトは自分自身からのみ（インライン・外部は不可）"
    assert "script-src" not in directives and "'unsafe-eval'" not in CSP
    # 他のサイトのページに埋め込ませない（クリックジャッキング対策）。default-src は frame-ancestors に効かない
    assert directives["frame-ancestors"] == "'none'"


# --------------------------------------------------------------------------- ブラウザ UI（静的ファイル）
def test_index_html_is_served_at_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.text.lstrip().lower().startswith("<!doctype html")
    assert r.content == (WEB_DIR / "index.html").read_bytes()
    assert client.get("/index.html").content == r.content


def test_everything_index_html_references_is_served(client):
    html = client.get("/").text
    references = re.findall(r'(?:src|href)="([^"#]+)"', html)
    assert "app.js" in references and "style.css" in references
    for ref in references:
        assert not re.match(r"^(?:[a-z]+:)?//", ref), f"外部の資源を参照している（CSP で読めない）: {ref}"
        r = client.get("/" + ref.lstrip("/"))
        assert r.status_code == 200, ref
    assert "<script>" not in html.replace(" ", ""), "インラインスクリプトは CSP で実行されない"
    assert re.search(r'<script[^>]+type="module"[^>]+src="app\.js"', html) or \
        re.search(r'<script[^>]+src="app\.js"[^>]+type="module"', html)


def test_javascript_is_served_with_a_javascript_mime_type(client):
    """回帰: Windows ではレジストリ次第で .js が text/plain になり、ブラウザが ES モジュールを拒否する。"""
    scripts = sorted(p.name for p in WEB_DIR.glob("*.js"))
    assert "app.js" in scripts
    for name in scripts:
        r = client.get(f"/{name}")
        assert r.status_code == 200
        assert r.headers["content-type"].split(";")[0].strip() in ("text/javascript", "application/javascript"), name
        assert r.headers["x-content-type-options"] == "nosniff"  # nosniff なので MIME 型が違うと実行されない
        assert r.content == (WEB_DIR / name).read_bytes()
    assert mimetypes.guess_type("app.js")[0] == "text/javascript"
    assert mimetypes.guess_type("module.mjs")[0] == "text/javascript"


def test_modules_imported_by_app_js_are_served_as_javascript(client):
    seen, todo = set(), ["app.js"]
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        r = client.get(f"/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"].startswith("text/javascript"), name
        for ref in re.findall(r'^\s*import\s[^;]*?from\s+["\']\./([^"\']+)["\']', r.text, flags=re.MULTILINE):
            todo.append(ref)
    assert len(seen) >= 2, "app.js が他のモジュールを読み込んでいる前提（view.js / plots.js）"


def test_css_mime_type(client):
    r = client.get("/style.css")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/css")


@pytest.mark.parametrize("path", ["/../pyproject.toml", "/%2e%2e/%2e%2e/cli.py", "/..%5c..%5ccli.py",
                                  "/%2e%2e%2fserver%2fapp.py", "/static/../../cli.py"])
def test_static_files_do_not_escape_the_web_directory(client, path):
    r = client.get(path)
    assert r.status_code == 404
    assert "def main" not in r.text and "[project]" not in r.text


# --------------------------------------------------------------------------- WebSocket プロトコル v1
def test_ws_hello_comes_first_then_scene_then_frames(client):
    with open_ws(client) as ws:
        hello = ws.next()
        assert hello == {"t": "hello", "protocol": 1, "frame_hz": 60.0,
                         "versions": {"fingersim": fingersim.__version__, "mujoco": mujoco.__version__}}
        scene = ws.next()
        assert scene["t"] == "scene" and scene["epoch"] == 0
        assert scene["scene"]["epoch"] == 0 and scene["scene"] == client.get("/api/v1/scene").json()
        frame = ws.until(lambda m: m["t"] != "events")
        assert frame["t"] == "frame" and isinstance(frame["seq"], int)
        assert frame["frame"]["epoch"] == 0
        assert {"joints", "strings", "session", "paths"} <= set(frame["frame"])


def test_ws_scene_always_precedes_frames_of_its_epoch(client):
    with open_ws(client) as ws:
        ws.until(lambda m: m["t"] == "frame", what="最初のフレーム")
        rebuilds = 0
        for tissue in ("fds", "orl", "fdp"):
            ws.command(f"d-{tissue}", {"type": "detach", "tissue": tissue})
            assert ws.ack(f"d-{tissue}")["ok"] is True
            ws.command(f"a-{tissue}", {"type": "attach", "tissue": tissue})
            assert ws.ack(f"a-{tissue}")["ok"] is True
            rebuilds += 2
            ws.until(lambda m: m["t"] == "frame", what="作り直し後のフレーム")
        ws.command("reset", {"type": "reset"})
        ws.ack("reset")
        rebuilds += 1
        ws.until(lambda m: m["t"] == "frame" and m["frame"]["epoch"] == rebuilds, what="最後のエポックのフレーム")

        announced = None
        frames = 0
        for message in ws.log:
            if message["t"] == "scene":
                assert message["scene"]["epoch"] == message["epoch"]
                assert announced is None or message["epoch"] > announced, "シーンのエポックは増える一方"
                announced = message["epoch"]
            elif message["t"] == "frame":
                frames += 1
                assert message["frame"]["epoch"] == announced, "フレームより先に、そのエポックのシーンが届いている"
        assert announced == rebuilds and frames >= 5


def test_ws_command_is_acknowledged_with_the_same_id(client):
    with open_ws(client) as ws:
        command = {"type": "set_muscle_force", "muscle": "edc", "force": 3.0}
        ws.command(1, command)
        assert ws.ack(1) == {"t": "ack", "id": 1, "ok": True,
                             "result": Engine(load_scenario("04_full_finger")).apply(command)}
        ws.command("文字列の id", {"type": "pause"})
        assert ws.ack("文字列の id") == {"t": "ack", "id": "文字列の id", "ok": True,
                                      "result": {"paused": True, "speed": 1.0}}
        ws.send({"t": "cmd", "command": {"type": "resume"}})  # id を省くと null で返る
        assert ws.ack(None)["ok"] is True
    assert client.get("/api/v1/scenario").json()["muscle_forces"]["edc"] == 3.0
    assert client.get("/api/v1/status").json()["paused"] is False


def test_ws_command_errors_are_acks_with_ok_false(client):
    with open_ws(client) as ws:
        cases = {
            "unknown": ({"type": "no_such_command"}, "no_such_command"),
            "tissue": ({"type": "attach", "tissue": "no_such_tissue"}, "no_such_tissue"),
            "range": ({"type": "set_muscle_force", "muscle": "edc", "force": 1e9}, ""),
            "nodict": ("pause", "must be an object"),
            "missing": (None, "must be an object"),
        }
        for mid, (command, _) in cases.items():
            ws.command(mid, command)
        ws.until_log(lambda log: {m["id"] for m in log if m["t"] == "ack"} >= set(cases), what="全ての ack")
        acks = {m["id"]: m for m in ws.of("ack")}
        for mid, (_, fragment) in cases.items():
            assert acks[mid]["ok"] is False and acks[mid]["error"] and fragment in acks[mid]["error"], acks[mid]
            assert "result" not in acks[mid]
        ws.command("after", {"type": "pause"})
        assert ws.ack("after")["ok"] is True, "エラーの後も接続は使える"
    assert session_of(client).status()["commands_error"] == len(cases)


def test_ws_malformed_messages_get_error_acks_without_closing(client):
    with open_ws(client) as ws:
        assert ws.next()["t"] == "hello"
        ws.ws.send_text("{not json")
        assert ws.until(lambda m: m["t"] == "ack") == {"t": "ack", "id": None, "ok": False,
                                                       "error": "message must be a JSON object"}
        for text in ("[1, 2, 3]", '"just a string"', "42", "null", ""):
            ws.ws.send_text(text)
            ack = ws.until(lambda m: m["t"] == "ack")
            assert ack["id"] is None and ack["ok"] is False and ack["error"] == "message must be a JSON object"

        ws.send({"t": "no_such_type", "id": 9})
        assert ws.until(lambda m: m["t"] == "ack") == {"t": "ack", "id": 9, "ok": False,
                                                       "error": "unknown message type"}
        ws.send({"id": 10})  # t が無い
        assert ws.until(lambda m: m["t"] == "ack")["id"] == 10

        ws.ws.send_text(json.dumps({"t": "ping", "id": 1, "padding": "x" * MAX_MESSAGE_BYTES}))
        assert ws.until(lambda m: m["t"] == "ack") == {"t": "ack", "id": None, "ok": False,
                                                       "error": "message too large"}

        ws.send({"t": "ping", "id": "still-open"})
        assert ws.until(lambda m: m["t"] == "pong")["id"] == "still-open", "不正なメッセージでは切断しない"
        ws.until(lambda m: m["t"] == "frame", what="フレーム配信も続いている")
    assert session_of(client).status()["commands_error"] == 0, "形式不正のメッセージはセッションまで届かない"
    assert session_of(client).alive


def test_ws_ping_pong(client):
    with open_ws(client) as ws:
        for mid in (5, "abc", None, 1.5, True, "x" * 128):
            ws.send({"t": "ping", "id": mid})
            assert ws.until(lambda m: m["t"] == "pong") == {"t": "pong", "id": mid}
        ws.send({"t": "ping"})
        assert ws.until(lambda m: m["t"] == "pong") == {"t": "pong", "id": None}
        # id として返すのは数値か短い文字列だけ。それ以外（入れ子・長い文字列）は送り返さず null にする
        for mid in ({"nested": [1, 2]}, [1, 2], "x" * 129, "y" * 50_000, 1 << 70):
            ws.send({"t": "ping", "id": mid})
            assert ws.until(lambda m: m["t"] == "pong") == {"t": "pong", "id": None}
        ws.command(["big"] * 1000, {"type": "pause"})
        assert ws.until(lambda m: m["t"] == "ack") == {"t": "ack", "id": None, "ok": True,
                                                       "result": {"paused": True, "speed": 1.0}}


def test_ws_events_are_delivered_in_order_after_an_attach(client):
    post_command(client, {"type": "detach", "tissue": "fds"})  # 接続前のイベント（配信されないはず）
    session = session_of(client)
    wait_until(lambda: any(e["type"] == "rebuilt" for e in session.events_since(0)[1]), what="接続前の作り直し")
    last_before_connect = session.events_since(1 << 62)[0]

    with open_ws(client) as ws:
        ws.until(lambda m: m["t"] == "scene")
        ws.command(1, {"type": "attach", "tissue": "fds"})
        ws.command(2, {"type": "detach", "tissue": "orl"})
        ws.command(3, {"type": "pause"})

        def complete(log) -> bool:
            events = [e for m in log if m["t"] == "events" for e in m["events"]]
            acks = {m["id"] for m in log if m["t"] == "ack"}
            return (acks >= {1, 2, 3} and sum(e["type"] == "rebuilt" for e in events) >= 2
                    and any(e["type"] == "control" for e in events))

        ws.until_log(complete, what="ack 3 つと、作り直し 2 回・一時停止のイベント")
        events = ws.events()

    seqs = [e["seq"] for e in events]
    assert seqs[0] > last_before_connect, "接続より前のイベントは送らない"
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs))), "通し番号順・重複なし・欠落なし"
    rebuilt = [e for e in events if e["type"] == "rebuilt"]
    assert [(e["added"], e["removed"]) for e in rebuilt[:2]] == [(["fds"], []), ([], ["orl"])]
    assert [e["epoch"] for e in rebuilt[:2]] == [2, 3]
    assert all(set(m) == {"t", "events"} and m["events"] for m in ws.of("events"))
    # REST で読める同じ番号のイベントと内容が一致する
    rest = client.get("/api/v1/events", params={"since": seqs[0] - 1}).json()["events"]
    assert rest[: len(events)] == events


def test_ws_frames_keep_coming(client):
    with open_ws(client) as ws:
        ws.until_log(lambda log: sum(m["t"] == "frame" for m in log) >= 30, what="30 フレーム")
        frames = ws.of("frame")
    seqs = [m["seq"] for m in frames]
    assert seqs == sorted(set(seqs)), "フレームの通し番号は増える一方"
    times = [m["frame"]["time"] for m in frames]
    ticks = [m["frame"]["session"]["tick"] for m in frames]
    assert times == sorted(times) and ticks == sorted(ticks)
    assert ticks[-1] > ticks[0], "自走中は物理が進んでいる"
    assert all(set(m) == {"t", "seq", "frame"} for m in frames)


def test_ws_frames_continue_while_paused(make_client):
    client = make_client(start_paused=True)
    with open_ws(client) as ws:
        ws.until_log(lambda log: sum(m["t"] == "frame" for m in log) >= 5, what="一時停止中のフレーム")
        ws.command(1, {"type": "step", "n": 4})
        ws.ack(1)
        frame = ws.until(lambda m: m["t"] == "frame" and m["frame"]["session"]["tick"] == 4, what="4 ステップ後")
        assert frame["frame"]["step"] == 4 and frame["frame"]["session"]["paused"] is True


def test_ws_two_clients_both_receive_frames_scenes_and_events(client):
    with open_ws(client) as first, open_ws(client) as second:
        for ws in (first, second):
            assert ws.next()["t"] == "hello"
            ws.until_log(lambda log: sum(m["t"] == "frame" for m in log) >= 3, what="3 フレーム")
        samples = metric_samples(client.get("/metrics").text)
        assert samples["fingersim_ws_clients"] == 2

        first.command("only-first", {"type": "detach", "tissue": "fds"})
        assert first.ack("only-first")["ok"] is True
        for ws in (first, second):  # 片方の操作による変化は両方に届く
            ws.until_log(lambda log: any(m["t"] == "scene" and m["epoch"] == 1 for m in log)
                         and any(m["t"] == "frame" and m["frame"]["epoch"] == 1 for m in log)
                         and any(e["type"] == "rebuilt" for m in log if m["t"] == "events" for e in m["events"]),
                         what="エポック 1 のシーン・フレームと作り直しイベント")
        second.send({"t": "ping", "id": "sync"})
        second.until(lambda m: m["t"] == "pong")
        assert second.of("ack") == [], "ack はコマンドを送った接続にだけ返る"
        assert [e for e in second.events() if e["type"] == "rebuilt"][0]["removed"] == ["fds"]
    wait_until(lambda: metric_samples(client.get("/metrics").text)["fingersim_ws_clients"] == 0,
               what="切断後に接続数が 0 に戻る")


def test_ws_commands_are_applied_in_the_order_sent(client):
    forces = [round(0.05 * (i + 1), 2) for i in range(80)]
    with open_ws(client) as ws:
        for i, force in enumerate(forces):  # 応答を待たずに続けて送る
            ws.command(i, {"type": "set_muscle_force", "muscle": "edc", "force": force})
        ws.until_log(lambda log: sum(m["t"] == "ack" for m in log) >= len(forces), what="全ての ack")
        acks = ws.of("ack")
    assert all(a["ok"] for a in acks)
    assert sorted(a["id"] for a in acks) == list(range(len(forces)))
    assert {a["id"]: a["result"]["force"] for a in acks} == dict(enumerate(forces))
    rows = read_jsonl(Path(session_of(client).status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["force"] for r in rows] == forces, "適用順 = 送信順"
    assert client.get("/api/v1/scenario").json()["muscle_forces"]["edc"] == forces[-1]


@pytest.mark.parametrize("origin", ["http://evil.example", "https://localhost.evil.example", "null"])
def test_ws_with_a_foreign_origin_is_rejected(client, origin):
    """クロスサイト WebSocket ハイジャック対策。受理（accept）する前に閉じる。"""
    with pytest.raises(WebSocketDisconnect) as info, client.websocket_connect(STREAM, headers={"origin": origin}):
        pass
    assert info.value.code == 1008
    assert metric_samples(client.get("/metrics").text)["fingersim_ws_clients"] == 0


@pytest.mark.parametrize("headers", [
    pytest.param({}, id="no-origin"),
    pytest.param(LOCAL, id="same-origin"),
    pytest.param({"host": "localhost:8000", "origin": "http://localhost:8000"}, id="localhost"),
    pytest.param({"host": "[::1]:8000", "origin": "http://[::1]:8000"}, id="ipv6-loopback"),
])
def test_ws_same_origin_or_no_origin_is_accepted(client, headers):
    with open_ws(client, headers=headers) as ws:
        assert ws.next()["t"] == "hello"
        ws.command(1, {"type": "pause"})
        assert ws.ack(1)["ok"] is True


def test_ws_with_a_bad_host_header_is_rejected(client):
    with pytest.raises(Exception) as info, client.websocket_connect(STREAM, headers={"host": "evil.example"}):  # noqa: B017, PT011
        pass
    assert getattr(info.value, "status_code", None) == 400, repr(info.value)


def test_ws_client_that_stops_reading_does_not_stall_the_simulation_in_process(client):
    """TestClient では送信が詰まらないので、ここでは「読まない接続があっても他が動く」ことだけを見る
    （本当に送信が詰まる場合は下の実ソケットのテスト）。"""
    session = session_of(client)
    with client.websocket_connect(STREAM) as idle:
        assert json.loads(idle.receive_text())["t"] == "hello"  # 以後、この接続は読まない
        tick = session.tick
        wait_until(lambda: session.tick >= tick + 2000, what="読まない接続があっても tick が進む")
        with open_ws(client) as ws:
            ws.until_log(lambda log: sum(m["t"] == "frame" for m in log) >= 10, what="他の接続にはフレームが届く")
        assert post_command(client, {"type": "pause"}).status_code == 200


# --------------------------------------------------------------------------- 実ソケット（空きポートで起動）
@contextlib.contextmanager
def live_server(settings: Settings):
    """uvicorn を空きポートで起動し、終わったら必ず止める。"""
    config = uvicorn.Config(create_app(settings), host="127.0.0.1", port=0, log_level="warning",
                            ws_max_size=1 << 20, timeout_graceful_shutdown=5)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="uvicorn-under-test", daemon=True)
    thread.start()
    try:
        wait_until(lambda: server.started or not thread.is_alive(), what="サーバの起動")
        assert server.started, "サーバが起動しなかった"
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(DEADLINE)
        if thread.is_alive():
            server.force_exit = True
            thread.join(DEADLINE)
        assert not thread.is_alive(), "サーバスレッドが止まらない"


def raw_websocket(address: str, *, rcvbuf: int = 4096) -> socket.socket:
    """WebSocket のハンドシェイクだけ行った生のソケットを返す（以後は呼び出し側が読まない限り何も読まない）。"""
    host, port = address.split(":")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)  # 受信バッファを小さくして早く詰まらせる
    sock.settimeout(DEADLINE)
    sock.connect((host, int(port)))
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall((f"GET {STREAM} HTTP/1.1\r\nHost: {address}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    head = sock.recv(256)
    assert head.startswith(b"HTTP/1.1 101"), head
    return sock


def test_live_stalled_websocket_client_does_not_stall_the_simulation(tmp_path):
    from websockets.sync.client import connect

    settings = Settings(scenario="04_full_finger", runs_dir=str(tmp_path / "runs"))
    with live_server(settings) as address, httpx.Client(base_url=f"http://{address}", timeout=DEADLINE,
                                                        trust_env=False) as http:
        def tick() -> int:
            return http.get("/api/v1/status").json()["tick"]

        def ws_clients() -> float:
            return metric_samples(http.get("/metrics").text)["fingersim_ws_clients"]

        assert http.get("/readyz").json() == {"status": "ready"}
        stalled = [raw_websocket(address) for _ in range(3)]  # ハンドシェイク後、一切読まない接続
        try:
            wait_until(lambda: ws_clients() == 3, what="読まない接続 3 本の受理")
            # フレームは 1 枚数 kB。数百フレームぶん（1 MB 超）進めば、4 kB の受信バッファも、サーバ側の
            # 送信バッファ（数十 kB）も確実に溢れている。混んだ計算機でも待てるよう、期限は長めに取る
            frame_bytes = len(http.get("/api/v1/state").content)
            assert frame_bytes > 1000
            frames_before = metric_samples(http.get("/metrics").text)["fingersim_frames_published_total"]
            start = tick()
            wait_until(lambda: metric_samples(http.get("/metrics").text)["fingersim_frames_published_total"]
                       >= frames_before + 240, timeout=90.0, what="240 フレームぶんの配信")
            assert tick() > start, "読まないクライアントがいてもシミュレーションは進む"

            with connect(f"ws://{address}{STREAM}", max_size=None, open_timeout=DEADLINE, proxy=None) as good:
                seqs, ticks = [], []
                deadline = time.monotonic() + DEADLINE
                while len(seqs) < 30:
                    assert time.monotonic() < deadline, "正常なクライアントにフレームが届かない"
                    message = strict_loads(good.recv(timeout=DEADLINE))
                    if message["t"] == "frame":
                        seqs.append(message["seq"])
                        ticks.append(message["frame"]["session"]["tick"])
                good.send(json.dumps({"t": "cmd", "id": 1, "command": {"type": "pause"}}))
                deadline = time.monotonic() + DEADLINE
                while True:
                    assert time.monotonic() < deadline, "コマンドの応答が届かない"
                    message = strict_loads(good.recv(timeout=DEADLINE))
                    if message["t"] == "ack":
                        assert message == {"t": "ack", "id": 1, "ok": True, "result": {"paused": True, "speed": 1.0}}
                        break
            assert seqs == sorted(set(seqs)) and ticks[-1] > ticks[0]
            assert http.get("/readyz").status_code == 200
        finally:
            for sock in stalled:
                sock.close()
        wait_until(lambda: ws_clients() == 0, what="切れた接続の後始末（接続数が 0 に戻る）")
    assert not [t for t in threading.enumerate() if t.name == "fingersim-sim" and t.is_alive()]


def test_live_server_http_and_websocket_guards(tmp_path):
    """TestClient で見た振る舞いが、本物の HTTP サーバ（uvicorn）経由でも同じであること。"""
    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect

    with live_server(Settings(scenario="01_bare", runs_dir=None)) as address, \
            httpx.Client(base_url=f"http://{address}", timeout=DEADLINE, trust_env=False) as http:
        assert http.get("/healthz").json() == {"status": "ok"}
        script = http.get("/app.js")
        assert script.status_code == 200 and script.headers["content-type"].startswith("text/javascript")
        assert script.headers["x-content-type-options"] == "nosniff"
        assert http.get("/healthz", headers={"host": "evil.example"}).status_code == 400
        assert http.post("/api/v1/commands", json={"type": "pause"}).status_code == 200
        r = http.post("/api/v1/commands", json={"type": "resume"}, headers={"origin": "http://evil.example"})
        assert r.status_code == 403
        r = http.post("/api/v1/commands", json={"type": "resume"}, headers={"origin": f"http://{address}"})
        assert r.status_code == 200
        assert http.post("/api/v1/commands", content=b"x" * (MAX_MESSAGE_BYTES + 1)).status_code == 413

        with pytest.raises(InvalidStatus) as info, connect(f"ws://{address}{STREAM}", origin="http://evil.example",
                                                           open_timeout=DEADLINE, proxy=None):
            pass
        assert info.value.response.status_code == 403
        with connect(f"ws://{address}{STREAM}", origin=f"http://{address}", open_timeout=DEADLINE,
                     proxy=None) as ws:
            assert strict_loads(ws.recv(timeout=DEADLINE))["t"] == "hello"
            ws.send(json.dumps({"t": "ping", "id": 7}))
            deadline = time.monotonic() + DEADLINE
            while (message := strict_loads(ws.recv(timeout=DEADLINE)))["t"] != "pong":
                assert time.monotonic() < deadline
            assert message == {"t": "pong", "id": 7}


# --------------------------------------------------------------------------- 非有限値
NON_FINITE_BODIES = [
    pytest.param(b'{"type": "set_options", "gravity": [0, 0, -1e999]}', id="gravity-1e999"),
    pytest.param(b'{"type": "set_options", "gravity": [NaN, 0, 0]}', id="gravity-NaN"),
    pytest.param(b'{"type": "set_options", "timestep": 1e999}', id="timestep-1e999"),
    pytest.param(b'{"type": "set_muscle_force", "muscle": "edc", "force": 1e999}', id="force-1e999"),
    pytest.param(b'{"type": "set_muscle_force", "muscle": "edc", "force": NaN}', id="force-NaN"),
    pytest.param(b'{"type": "set_pose", "pose_deg": {"mcp": 1e999}}', id="pose-1e999"),
    pytest.param(b'{"type": "kick", "joint": "mcp", "deg_s": -Infinity}', id="kick-Infinity"),
    pytest.param(b'{"type": "lock_joint", "joint": "mcp", "deg": 1e999}', id="lock-1e999"),
    pytest.param(b'{"type": "set_joint_torque", "joint": "mcp", "torque": NaN}', id="torque-NaN"),
    pytest.param(b'{"type": "set_tissue_setting", "tissue": "orl", "slack_mm": 1e999}', id="slack-1e999"),
    pytest.param(b'{"type": "set_speed", "speed": 1e999}', id="speed-1e999"),
    pytest.param(b'{"type": "step", "n": 1e999}', id="step-1e999"),
    pytest.param(b'{"type": "load_scenario", "scenario": {"tissues": ["edc"], "muscle_forces": {"edc": 1e999}}}',
                 id="scenario-force-1e999"),
    pytest.param(b'{"type": "load_scenario", "scenario": {"initial_pose_deg": {"mcp": NaN}}}', id="scenario-pose-NaN"),
]


@pytest.mark.parametrize("body", NON_FINITE_BODIES)
def test_non_finite_numbers_in_a_command_never_break_the_server(make_client, body):
    """1e999（JSON としては正しいが float では inf）や NaN を含むコマンドで、500 や壊れた JSON を出さない。"""
    client = make_client(raise_server_exceptions=False, start_paused=True)
    r = client.post("/api/v1/commands", content=body)
    assert r.status_code in (200, 400), f"{r.status_code}: {r.text[:200]}"
    strict_loads(r.content)
    wait_until(lambda: client.get("/api/v1/status").json()["frames"] > 3, what="配信の更新")
    for path in ("/api/v1/scene", "/api/v1/state", "/api/v1/scenario", "/api/v1/events", "/api/v1/status"):
        got = client.get(path)
        assert got.status_code == 200, (path, got.status_code)
        strict_loads(got.content)
    assert client.get("/api/v1/scenario?format=yaml").status_code == 200
    assert client.get("/metrics").status_code == 200
    assert client.get("/readyz").status_code == 200
    with open_ws(client) as ws:  # WsReader は全メッセージを厳密な JSON として読む
        ws.until(lambda m: m["t"] == "frame", what="シーンとフレーム")


@pytest.mark.parametrize("body", [
    pytest.param(b"options: {gravity: [0, 0, -.inf]}", id="gravity-inf"),
    pytest.param(b"options: {gravity: [.nan, 0, 0]}", id="gravity-nan"),
    pytest.param(b"tissues: [edc]\nmuscle_forces: {edc: .inf}", id="force-inf"),
    pytest.param(b"initial_pose_deg: {mcp: .nan}", id="pose-nan"),
    pytest.param(b"tissues: [orl]\ntissue_settings: {orl: {slack_mm: .inf}}", id="slack-inf"),
])
def test_non_finite_numbers_in_an_uploaded_scenario_never_break_the_server(make_client, body):
    client = make_client(raise_server_exceptions=False, start_paused=True)
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code in (200, 400), f"{r.status_code}: {r.text[:200]}"
    for path in ("/api/v1/scene", "/api/v1/state", "/api/v1/scenario"):
        got = client.get(path)
        assert got.status_code == 200, (path, got.status_code)
        strict_loads(got.content)


# --------------------------------------------------------------------------- かつての欠陥の再発防止
# 以下は、凍結済みコアに見つけた欠陥に対して「期待する振る舞い」を書いておいたテスト。コアが直ったので通常のテストに
# 戻してある（各テストの説明が、直る前の振る舞い）。
def inject_non_finite(monkeypatch, method: str, edit) -> None:
    """Engine.snapshot / Engine.scene の結果に非有限値を混ぜる（配信側の防御だけを取り出して調べる）。"""
    original = getattr(Engine, method)

    def patched(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        edit(out)
        return out

    monkeypatch.setattr(Engine, method, patched)


def test_metrics_survive_non_finite_frame_values(make_client, monkeypatch):
    """以前: セッションが非有限値を null に置き換えたフレームを、/metrics が '{:.6g}' で書式化しようとして
    TypeError になり 500 を返した（異常な状態のときほど監視の口が落ちた）。"""
    inject_non_finite(monkeypatch, "snapshot",
                      lambda frame: frame["energy"].update(residual=float("nan"), created=float("inf")))
    client = make_client(raise_server_exceptions=False)
    wait_until(lambda: client.get("/api/v1/status").json()["frames"] > 3, what="配信の更新")
    state = client.get("/api/v1/state")
    strict_loads(state.content)  # フレームは null に置き換えられて配信されている
    if state.json()["energy"]["residual"] is not None:
        pytest.fail("テストの前提が崩れている: 非有限値が null に置き換えられていること")
    r = client.get("/metrics")
    assert r.status_code == 200
    samples = metric_samples(r.text)
    assert math.isnan(samples["fingersim_energy_residual_joules"]), "値が無い標本は NaN と書く（Prometheus の書式）"
    assert math.isnan(samples["fingersim_energy_created_joules"])
    assert math.isfinite(samples["fingersim_energy_dissipated_joules"])


def test_scene_survives_non_finite_values(make_client, monkeypatch):
    """以前: シーンの JSON は非有限値を素通しし、/api/v1/scene と WebSocket の scene が JSON.parse できなくなった。"""
    inject_non_finite(monkeypatch, "scene", lambda scene: scene.update(omega_max_worst=float("inf")))
    client = make_client(raise_server_exceptions=False)
    r = client.get("/api/v1/scene")
    assert r.status_code == 200
    assert b"Infinity" not in r.content and b"NaN" not in r.content
    assert strict_loads(r.content)["omega_max_worst"] is None
    with open_ws(client) as ws:
        assert ws.until(lambda m: m["t"] == "scene")["scene"]["omega_max_worst"] is None


def test_interactive_api_docs_are_not_served(client):
    """以前: /api/docs（Swagger UI）を配っていたが、CDN のスクリプトとインラインスクリプトで動く画面なので、
    このアプリ自身の CSP（default-src 'self'）の下では何も表示されなかった。配るのはスキーマだけにした。"""
    for path in ("/api/docs", "/api/redoc", "/docs", "/redoc", "/docs/oauth2-redirect", "/api/docs/oauth2-redirect"):
        r = client.get(path)
        assert r.status_code == 404, path
        assert "swagger" not in r.text.lower() and "cdn.jsdelivr.net" not in r.text
    schema = client.get("/api/openapi.json")
    assert schema.status_code == 200 and schema.json()["info"]["title"] == "fingersim"


def test_oversized_non_object_command_does_not_kill_the_simulation(make_client):
    """以前: 記録が有効（既定）のとき、20,000 文字を超える「オブジェクトでない」コマンド（長い JSON 文字列や配列）を
    1 回 POST するだけでシミュレーションスレッドが異常終了し、サーバを再起動するまで復旧しなかった。"""
    client = make_client(raise_server_exceptions=False)
    for payload in ("x" * 30_000, ["x" * 30_000], [[1] * 20_000]):
        body = json.dumps(payload).encode()
        if len(body) > MAX_MESSAGE_BYTES:
            pytest.fail("テストの前提が崩れている: 本文がサーバの大きさ制限の内側であること")
        r = client.post("/api/v1/commands", content=body)
        assert r.status_code == 400, f"{r.status_code}: {r.text[:120]}"
        assert "must be an object" in r.json()["detail"]
    assert client.get("/readyz").status_code == 200
    assert post_command(client, {"type": "pause"}).status_code == 200
    rows = read_jsonl(Path(session_of(client).status()["run_dir"]) / "commands.jsonl")
    assert [r["command"] for r in rows] == [{"type": "<str>", "truncated": True}, {"type": "<list>", "truncated": True},
                                            {"type": "<list>", "truncated": True}]
    assert all(r["ok"] is False for r in rows)


def test_oversized_non_object_command_is_rejected_when_not_recording(make_client):
    """上のテストの対照: 記録が無効でも、同じ要求は 400 で拒否され、シミュレーションは動き続ける。"""
    client = make_client(runs=False)
    for payload in ("x" * 30_000, ["x" * 30_000], 12345):
        r = client.post("/api/v1/commands", content=json.dumps(payload).encode())
        assert r.status_code == 400 and "must be an object" in r.json()["detail"]
    assert client.get("/readyz").status_code == 200
    assert post_command(client, {"type": "pause"}).status_code == 200


def test_only_the_configured_hosts_are_trusted(make_client):
    """以前: 許可ホストの一覧に、テスト用のホスト名 'testserver' が本番のアプリでも常に足されていた
    （運用者が指定していない名前での要求が、DNS リバインディング対策の Host 検査を通った）。"""
    client = make_client(allowed_hosts=("finger.lab",), base_url="http://finger.lab")
    if client.get("/healthz", headers={"host": "finger.lab"}).status_code != 200:
        pytest.fail("テストの前提が崩れている: 指定したホスト名は通ること")
    assert client.get("/healthz", headers={"host": "testserver"}).status_code == 400
    assert "testserver" not in inspect.getsource(app_module), "テスト用の名前は本番のコードに書かない"
    default = create_app(Settings(scenario="01_bare", runs_dir=None))
    with TestClient(default) as plain:  # 既定の設定 + TestClient の既定の Host
        assert plain.get("/healthz").status_code == 400
    with TestClient(default, base_url="http://localhost:8000") as local:
        assert local.get("/healthz").status_code == 200


def test_openapi_schema_lists_the_rest_endpoints(client):
    paths = client.get("/api/openapi.json").json()["paths"]
    assert {"/api/v1/meta", "/api/v1/status", "/api/v1/scene", "/api/v1/state", "/api/v1/events",
            "/api/v1/commands", "/api/v1/scenario", "/api/v1/model.xml", "/api/v1/scenarios",
            "/api/v1/scenarios/{scenario_id}"} == set(paths)
    assert app_module.LOCAL_HOSTS == ("127.0.0.1", "localhost", "[::1]", "::1")


# --------------------------------------------------------------------------- 入力の大きさ・形に対する防御
def alias_bomb(levels: int) -> bytes:
    """YAML のエイリアスで膨らむシナリオ（数百バイトの本文が 9**levels 個の要素になる）。"""
    lines = ["param_overrides:", "  a0: &a0 [0,0,0,0,0,0,0,0,0]"]
    for i in range(1, levels):
        lines.append(f"  a{i}: &a{i} [" + ",".join([f"*a{i - 1}"] * 9) + "]")
    return "\n".join(lines).encode()


def test_scenario_upload_with_yaml_aliases_is_answered_without_echoing_the_input(client):
    """以前: 検証エラーの文面（str(ValidationError)）に入力値の表現が埋め込まれていた。エイリアスで膨らませた
    数百バイトの YAML 1 つで、文面の組み立てに秒〜分かかり（その間イベントループごと止まる）、応答も入力の
    数十倍の大きさになった。"""
    before = client.get("/api/v1/scenario").json()
    body = alias_bomb(3)  # 書き出すと 9**3 = 729 個の値: 検査まで進み、どの項目が不正かを答える
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert detail.startswith("invalid scenario: param_overrides: ") and "a1 must be a number" in detail, "どの項目が不正かは伝える"
    assert "[0, 0, 0" not in detail and "input_value" not in detail, "入力値そのものは応答に含めない"
    assert len(r.content) < 2200, f"応答が {len(r.content)} バイトある"
    assert client.get("/api/v1/scenario").json() == before
    assert client.get("/readyz").status_code == 200


@pytest.mark.parametrize("body", [
    alias_bomb(6),  # 400 バイト足らずで 9**6 = 53 万個の値
    # 1 つの配列を、パラメータの上書きの値として 2000 回参照する（検査が参照の数だけ複製していた: 123 kB で 385 MB、11 秒）
    ("param_overrides:\n  k: &a [" + ", ".join(["1.5"] * 5000) + "]\n" + "".join(f"  k{i}: *a\n" for i in range(2000))).encode(),
], ids=["nested-aliases", "one-list-many-keys"])
def test_scenario_that_grows_through_aliases_is_refused_before_validation(client, body):
    assert len(body) < 64 * 1024
    before = client.get("/api/v1/scenario").json()
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 400
    assert r.json()["detail"].startswith("invalid scenario: the document is too large")
    assert client.get("/api/v1/scenario").json() == before
    assert client.get("/readyz").status_code == 200


@pytest.mark.parametrize("body", [
    b"description: !!bool maybe\n", b"name: !!timestamp abc\n", b"tissues: !!map [edc, fdp]\n",
    b"schema_version: " + b"9" * 5000 + b"\n", b"c: {<<: {p: 1}, <<: {q: 2}}\n",
], ids=["bool-tag", "timestamp-tag", "map-tag", "huge-integer", "two-merge-keys"])
def test_scenario_with_a_value_that_does_not_match_its_tag_is_a_400(client, body):
    """以前: タグ付きの値を組み立てる途中の KeyError / AttributeError / TypeError が漏れて、500 を返していた。"""
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 400, r.text
    detail = r.json()["detail"]
    assert detail.startswith("invalid scenario: not valid YAML") and len(detail) < 200
    assert "Error" not in detail and "object" not in detail, "Python の例外の文面を返さない"


@pytest.mark.parametrize("scenario", [
    {"options": {"gravity": [True, False, True]}}, {"muscle_forces": {"edc": True}}, {"muscle_forces": {"edc": "5"}},
    {"initial_pose_deg": {"mcp": True}}, {"locked_joints_deg": {"pip": "10"}}, {"options": {"timestep": "0.0001"}},
    {"tissue_settings": {"central_slip": {"slack_mm": True}}}, {"schema_version": True},
], ids=str)
def test_scenario_numbers_must_be_numbers_like_command_arguments(client, scenario):
    """コマンドの引数は真偽値や数字の文字列を断るのに、同じ値をシナリオに入れると 1.0 や 5.0 として通っていた。"""
    before = client.get("/api/v1/scenario").json()
    r = client.post("/api/v1/commands", json={"type": "load_scenario", "scenario": scenario})
    assert r.status_code == 400, r.text
    assert client.get("/api/v1/scenario").json() == before


def test_long_names_in_an_uploaded_scenario_are_not_echoed(client):
    r = client.post("/api/v1/scenario", content=("tissue_settings:\n  " + "K" * 50_000 + ": {slack_mm: 1}\n").encode())
    assert r.status_code == 400
    assert len(r.json()["detail"]) < 300 and "K" * 80 not in r.json()["detail"]
    r = client.post("/api/v1/commands", json={"type": "load_scenario", "scenario": {"preset": "P" * 50_000}})
    assert r.status_code == 400
    assert len(r.json()["detail"]) < 300 and "P" * 80 not in r.json()["detail"]


def test_validation_errors_of_an_uploaded_scenario_name_the_field(client):
    r = client.post("/api/v1/scenario", content=b"options: {timestep: 10}\ntissues: [no_such_tissue]\nextra: 1")
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "options.timestep" in detail and "no_such_tissue" in detail and "extra" in detail
    assert "pydantic.dev" not in detail, "ライブラリの説明ページへのリンクは付けない"


def test_long_command_error_is_clipped(client):
    """拒否の理由に入力がそのまま入る場合でも、応答は 2,000 文字で切る（以前は入力と同じ大きさを送り返した）。"""
    r = post_command(client, {"type": "attach", "tissue": "x" * 30_000})
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "unknown tissue" in detail and len(detail) <= 2000 and detail.endswith("…")
    with open_ws(client) as ws:
        ws.command(1, {"type": "attach", "tissue": "y" * 30_000})
        ack = ws.ack(1)
    assert ack["ok"] is False and len(ack["error"]) <= 2000 and ack["error"].endswith("…")


@pytest.mark.parametrize("body", [
    pytest.param(b"", id="empty"),
    pytest.param(b"   \n\n", id="blank"),
    pytest.param(b"# \xe3\x82\xb3\xe3\x83\xa1\xe3\x83\xb3\xe3\x83\x88\xe3\x81\xa0\xe3\x81\x91\n", id="only-comments"),
    pytest.param(b"null", id="null"),
    pytest.param(b"~", id="yaml-null"),
    pytest.param(b"[]", id="empty-list"),
    pytest.param(b"42", id="number"),
    pytest.param(b"just text", id="text"),
])
def test_post_scenario_that_is_not_a_mapping_keeps_the_current_one(client, body):
    """以前: 空の本文（選び間違えた空のファイルなど）を「空のシナリオ」として読み込み、動いていたシナリオの
    組織が黙って全部消えた（200 を返していた）。"""
    before = client.get("/api/v1/scenario").json()
    assert before["tissues"]
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 400, r.text
    assert "must be a mapping" in r.json()["detail"]
    assert client.get("/api/v1/scenario").json() == before
    assert client.get("/api/v1/scene").json()["epoch"] == 0


def test_deeply_nested_input_is_rejected_as_bad_input(client):
    """以前: 入れ子の深い JSON / YAML は RecursionError がそのまま漏れて 500 になり、WebSocket では接続ごと切れた。"""
    r = client.post("/api/v1/commands", content=b"[" * 100_000)
    assert r.status_code == 400 and r.json()["detail"] == "body must be JSON"
    r = client.post("/api/v1/commands", content=b'{"type":"load_scenario","scenario":' + b"[" * 100_000)
    assert r.status_code == 400
    r = client.post("/api/v1/scenario", content=b"[" * 1500)
    assert r.status_code == 400 and r.json()["detail"].startswith("invalid scenario")
    r = client.post("/api/v1/scenario", content=b"{a: " * 1500)
    assert r.status_code == 400 and r.json()["detail"].startswith("invalid scenario")
    with open_ws(client) as ws:
        assert ws.next()["t"] == "hello"
        ws.ws.send_text("[" * 100_000)
        assert ws.until(lambda m: m["t"] == "ack") == {"t": "ack", "id": None, "ok": False,
                                                       "error": "message must be a JSON object"}
        ws.send({"t": "ping", "id": "still-open"})
        assert ws.until(lambda m: m["t"] == "pong")["id"] == "still-open", "接続は切れていない"
    assert client.get("/readyz").status_code == 200
    assert session_of(client).status()["commands_error"] == 0, "どれもセッションまで届かない"


@pytest.mark.parametrize("path", ["/api/v1/commands", "/api/v1/scenario"])
def test_declared_content_length_is_checked_before_the_body_is_read(client, path):
    what = "command" if path.endswith("commands") else "scenario"
    r = client.post(path, content=b'{"type": "pause"}', headers={"content-length": str(MAX_MESSAGE_BYTES + 1)})
    assert r.status_code == 413 and r.json()["detail"] == f"{what} too large"
    for bad in ("abc", "-5"):
        r = client.post(path, content=b'{"type": "pause"}', headers={"content-length": bad})
        assert r.status_code == 400 and r.json()["detail"] == "invalid Content-Length", bad
    assert session_of(client).status()["commands_ok"] == 0


def read_http_head(sock: socket.socket) -> bytes:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
    return data


def test_live_oversized_body_is_refused_before_it_is_read(tmp_path):
    """以前: 本文を全部受け取ってから大きさを測っていた（上限の 256 kB を超える本文も、送られた分だけメモリに載った）。

    本文を送り切らないクライアントで確かめる: 大きさを宣言しただけ / 上限を超えたところで止まった時点で 413 が返る。
    """
    with live_server(Settings(scenario="01_bare", runs_dir=None)) as address:
        host, port = address.split(":")
        head = f"POST /api/v1/commands HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\n"

        with socket.create_connection((host, int(port)), timeout=DEADLINE) as sock:  # 宣言だけして本文は送らない
            sock.sendall((head + f"Content-Length: {50 * MAX_MESSAGE_BYTES}\r\n\r\n").encode())
            assert read_http_head(sock).startswith(b"HTTP/1.1 413"), "本文を待たずに断る"

        with socket.create_connection((host, int(port)), timeout=DEADLINE) as sock:  # 長さを宣言しない（chunked）
            sock.sendall((head + "Transfer-Encoding: chunked\r\n\r\n").encode())
            chunk = b"x" * 65536
            for _ in range(MAX_MESSAGE_BYTES // len(chunk) + 1):  # 上限をわずかに超えたところで止め、終端は送らない
                sock.sendall(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
            assert read_http_head(sock).startswith(b"HTTP/1.1 413"), "上限を超えた時点で断る（終端を待たない）"

        with httpx.Client(base_url=f"http://{address}", timeout=DEADLINE, trust_env=False) as http:
            assert http.post("/api/v1/commands", json={"type": "pause"}).status_code == 200, "サーバは動き続けている"


def test_failed_command_with_non_finite_numbers_keeps_the_event_stream_strict(make_client, monkeypatch):
    """以前: エンジン内部の想定外の例外で失敗したコマンドは、内容がそのまま command_failed イベントに入った。
    NaN を含んでいると、以後 GET /api/v1/events が（厳密な JSON にできず）500 を返し続けた。"""
    def boom(self, command):
        raise RuntimeError("boom \ud800 in apply")

    client = make_client(raise_server_exceptions=False)
    with open_ws(client) as ws:
        ws.until(lambda m: m["t"] == "frame")
        monkeypatch.setattr(Engine, "apply", boom)
        r = client.post("/api/v1/commands", content=b'{"type":"kick","joint":"mcp","deg_s":NaN,"big":1e999}')
        monkeypatch.undo()
        assert r.status_code == 400 and r.json()["detail"].startswith("internal error: RuntimeError")
        failed = ws.until(lambda m: m["t"] == "events" and any(e["type"] == "command_failed" for e in m["events"]),
                          what="command_failed イベント")  # WsReader は全メッセージを厳密な JSON として読む
    r = client.get("/api/v1/events")
    assert r.status_code == 200
    events = [e for e in strict_loads(r.content)["events"] if e["type"] == "command_failed"]
    assert len(events) == 1
    assert events[0]["command"] == {"type": "kick", "joint": "mcp", "deg_s": None, "big": None}
    assert events[0] in failed["events"]
    assert client.get("/readyz").status_code == 200
    rows = read_jsonl(Path(session_of(client).status()["run_dir"]) / "events.jsonl")
    assert [e["command"] for e in rows if e["type"] == "command_failed"] == [events[0]["command"]]


def test_command_with_an_unpaired_surrogate_is_rejected_not_fatal(client):
    """JSON の "\\ud800" は、UTF-8 にできない文字（対になっていないサロゲート）として届く。以前は、これを含む
    コマンドを記録に書くところで UnicodeEncodeError になり、シミュレーションスレッドが落ちた。"""
    before = client.get("/api/v1/scenario").json()
    for body in (b'{"type":"attach","tissue":"\\ud800"}', b'{"type":"kick","joint":"mcp","deg_s":1,"x":"\\udfff"}',
                 b'{"type":"load_scenario","scenario":{"name":"a\\ud800b","tissues":[]}}'):
        r = client.post("/api/v1/commands", content=body)
        assert r.status_code == 400, r.text
        r.content.decode("utf-8")
    r = client.post("/api/v1/scenario", content=b'{"name": "a\\ud800b", "tissues": []}')
    assert r.status_code == 400
    with open_ws(client) as ws:
        ws.ws.send_text('{"t":"cmd","id":"\\ud800","command":{"type":"pause","note":"\\ud800"}}')
        ack = ws.until(lambda m: m["t"] == "ack")
        assert ack["ok"] is True, "制御コマンドは記録に書かないので受け付ける。応答は ASCII エスケープで返る"
        ws.ws.send_text('{"t":"cmd","id":2,"command":{"type":"attach","tissue":"\\ud800"}}')
        assert ws.ack(2)["ok"] is False
    assert client.get("/api/v1/scenario").json() == before
    assert client.get("/readyz").status_code == 200 and session_of(client).alive
    rows = read_jsonl(Path(session_of(client).status()["run_dir"]) / "commands.jsonl")
    assert rows and all(r["ok"] is False for r in rows), "拒否したコマンドの記録は読める形で残る"


# --------------------------------------------------------------------------- 受け付けたコマンドの扱い
def test_ws_command_sent_just_before_closing_is_still_applied(client):
    """以前: 受信したコマンドを「応答を返すタスク」の中でキューに入れていたので、送ってすぐ切断すると、
    タスクごと取り消されて適用されないことがあった（スクリプトが送って閉じるだけ、という使い方で黙って消える）。"""
    session = session_of(client)
    torques = [0.001 * (i + 1) for i in range(12)]
    for i, torque in enumerate(torques):
        with client.websocket_connect(STREAM) as ws:
            ws.send_json({"t": "cmd", "id": i,
                          "command": {"type": "set_joint_torque", "joint": "mcp", "torque": torque}})
        wait_until(lambda n=i + 1: session.status()["commands_ok"] >= n, what=f"{i + 1} 個目のコマンドの適用")
    rows = read_jsonl(Path(session.status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["torque"] for r in rows] == torques
    assert session.status()["commands_error"] == 0


def test_ws_commands_received_before_a_failed_send_are_still_applied(make_client, monkeypatch):
    """相手が切断を始めると、サーバからの送信（フレームや応答）が先に失敗する。その時点で既に届いている
    コマンドは、切断の通知より前に受信の列に並んでいるので、捨てずに適用する。

    以前: 送信が失敗した時点で受信側を止めていた（Starlette の receive_text は、送信が 1 度失敗すると以後の
    受信を断る）。実ソケットで 100 個送ってすぐ閉じると、最後の数個が黙って消えることがあった。
    """
    from starlette.websockets import WebSocket, WebSocketState

    monkeypatch.setattr(app_module, "DRAIN_TIMEOUT", DEADLINE)
    real_send = WebSocket.send_text

    async def peer_started_closing(self, data: str) -> None:
        if data.startswith(('{"t":"ack"', '{"t":"pong"')):  # uvicorn は OSError を出し、Starlette は接続を「切断」にする
            self.application_state = WebSocketState.DISCONNECTED
            raise WebSocketDisconnect(1006)
        await real_send(self, data)

    monkeypatch.setattr(WebSocket, "send_text", peer_started_closing)
    client = make_client(start_paused=True)
    session = session_of(client)
    torques = [0.001, 0.002, 0.003]
    with client.websocket_connect(STREAM) as ws:
        ws.send_json({"t": "cmd", "id": 0, "command": {"type": "set_joint_torque", "joint": "mcp", "torque": torques[0]}})
        wait_until(lambda: session.status()["commands_ok"] == 1, what="1 個目の適用（その応答の送信が失敗する）")
        ws.send_json({"t": "ping", "id": "p"})  # 受信側が自分で返す応答（pong）の失敗でも、受信は止めない
        for i, torque in enumerate(torques[1:], start=1):
            ws.send_json({"t": "cmd", "id": i, "command": {"type": "set_joint_torque", "joint": "mcp", "torque": torque}})
    wait_until(lambda: session.status()["commands_ok"] == len(torques), what="切断の前に届いていたコマンドの適用")
    rows = read_jsonl(Path(session.status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["torque"] for r in rows] == torques
    wait_until(lambda: client.app.state.ws_clients == 0, what="接続の後始末")


def test_ws_commands_read_after_a_failed_frame_send_are_applied_until_the_disconnect(make_client, monkeypatch):
    """フレームの送信が先に失敗しても（配信側が切断に先に気付く）、切断の通知を受け取るまでに読めたコマンドは適用する。

    以前: 配信側が終わった時点で受信側を取り消していたので、受信の列に残っていたコマンドが捨てられた。
    """
    from starlette.websockets import WebSocket, WebSocketState

    monkeypatch.setattr(app_module, "DRAIN_TIMEOUT", DEADLINE)
    real_send = WebSocket.send_text
    closing, failed = threading.Event(), threading.Event()

    async def frames_fail_once_the_peer_is_closing(self, data: str) -> None:
        if closing.is_set() and data.startswith('{"t":"frame"'):
            self.application_state = WebSocketState.DISCONNECTED
            failed.set()
            raise WebSocketDisconnect(1006)
        await real_send(self, data)

    monkeypatch.setattr(WebSocket, "send_text", frames_fail_once_the_peer_is_closing)
    client = make_client(start_paused=True)
    session = session_of(client)
    torques = [0.001, 0.002, 0.003]
    with client.websocket_connect(STREAM) as ws:
        assert json.loads(ws.receive_text())["t"] == "hello"
        closing.set()
        assert failed.wait(DEADLINE), "フレームの送信が失敗しなかった（一時停止中もフレームは配られるはず）"
        for i, torque in enumerate(torques):
            ws.send_json({"t": "cmd", "id": i, "command": {"type": "set_joint_torque", "joint": "mcp", "torque": torque}})
        wait_until(lambda: session.status()["commands_ok"] == len(torques), what="配信側が終わった後に読めたコマンドの適用")
    rows = read_jsonl(Path(session.status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["torque"] for r in rows] == torques
    wait_until(lambda: client.app.state.ws_clients == 0, what="接続の後始末")


def test_live_burst_of_commands_followed_by_close_is_applied_completely(tmp_path):
    """実ソケット: コマンドを 100 個続けて送り、応答を待たずに閉じる（スクリプトの典型的な使い方）。全部が順に適用される。"""
    from websockets.sync.client import connect

    settings = Settings(scenario="04_full_finger", runs_dir=str(tmp_path / "runs"), start_paused=True)
    bursts, size = 6, 100
    with live_server(settings) as address, httpx.Client(base_url=f"http://{address}", timeout=DEADLINE,
                                                        trust_env=False) as http:
        for b in range(bursts):
            with connect(f"ws://{address}{STREAM}") as ws:
                for i in range(size):
                    ws.send(json.dumps({"t": "cmd", "id": i, "command": {
                        "type": "set_joint_torque", "joint": "mcp", "torque": 0.001 * (b * size + i + 1)}}))
        status = wait_until(lambda: (lambda st: st if st["commands_ok"] + st["commands_error"] >= bursts * size
                                     and st["queue"] == 0 else None)(http.get("/api/v1/status").json()),
                            what="全コマンドの適用")
        assert (status["commands_ok"], status["commands_error"]) == (bursts * size, 0)
        wait_until(lambda: "fingersim_ws_clients 0" in http.get("/metrics").text, what="接続の後始末")
    rows = read_jsonl(Path(status["run_dir"]) / "commands.jsonl")
    assert [round(r["command"]["torque"] * 1000) for r in rows] == list(range(1, bursts * size + 1))


def test_ws_connection_is_dropped_when_an_answer_cannot_be_delivered_in_time(make_client, monkeypatch):
    """応答（pong / ack）の送信が詰まったときも、フレームの送信が詰まったときと同じく、接続ごと切り離す。

    応答を届けられないこと自体は無視してよい（相手がもういない）が、「読まないクライアント」と判断した接続を
    開いたままにはしない。
    """
    import asyncio

    from starlette.websockets import WebSocket

    monkeypatch.setattr(app_module, "SEND_TIMEOUT", 0.2)
    real_send = WebSocket.send_text

    async def pong_never_leaves(self, data: str) -> None:
        if data.startswith('{"t":"pong"'):
            await asyncio.sleep(4 * DEADLINE)
        await real_send(self, data)

    monkeypatch.setattr(WebSocket, "send_text", pong_never_leaves)
    client = make_client(start_paused=True)
    with client.websocket_connect(STREAM) as ws:
        assert json.loads(ws.receive_text())["t"] == "hello"
        assert client.app.state.ws_clients == 1
        ws.send_json({"t": "ping", "id": 1})
        wait_until(lambda: client.app.state.ws_clients == 0, what="応答を送れない接続の切り離し")
    assert post_command(client, {"type": "pause"}).status_code == 200  # サーバは動き続けている


def test_ws_binary_message_gets_an_error_ack_and_the_connection_stays_open(client):
    """テキストでないメッセージには、他の不正なメッセージと同じく失敗の応答を返す（接続は切らない）。"""
    with open_ws(client) as ws:
        ws.ws.send_bytes(b"\x00\x01\xff")
        ack = ws.until(lambda m: m["t"] == "ack", what="バイナリのメッセージへの応答")
        assert ack == {"t": "ack", "id": None, "ok": False, "error": "message must be text (JSON)"}
        ws.send({"t": "ping", "id": 5})
        assert ws.until(lambda m: m["t"] == "pong", what="pong")["id"] == 5
        ws.command("c", {"type": "pause"})
        assert ws.ack("c")["ok"] is True


def test_command_that_times_out_is_cancelled_not_applied_later(make_client, monkeypatch):
    """応答の期限（15 秒）が切れたコマンドは取り消す: 「失敗」と答えたものが、後から黙って適用されることはない。"""
    monkeypatch.setattr(app_module, "COMMAND_TIMEOUT", 0.5)
    entered, gate = threading.Event(), threading.Event()
    real_apply = Engine.apply

    def slow_apply(self, command):
        if command.get("type") == "kick":
            entered.set()
            assert gate.wait(4 * DEADLINE), "テストが門を開けなかった"
        return real_apply(self, command)

    monkeypatch.setattr(Engine, "apply", slow_apply)
    client = make_client(raise_server_exceptions=False)
    session = session_of(client)
    try:
        r = post_command(client, {"type": "kick", "joint": "mcp", "deg_s": 10.0})  # 適用の途中で期限が切れる
        assert r.status_code == 503 and "no answer within 0.5 s" in r.json()["detail"]
        assert entered.is_set()
        r = post_command(client, {"type": "set_muscle_force", "muscle": "edc", "force": 9.0})  # 待ち行列の中で切れる
        assert r.status_code == 503 and "cancelled" in r.json()["detail"]
    finally:
        gate.set()
    wait_until(lambda: session.status()["commands_ok"] == 1, what="適用中だったコマンドの完了")
    assert post_command(client, {"type": "pause"}).status_code == 200  # 後ろに並んだコマンドまで処理が進んだ
    assert client.get("/api/v1/scenario").json()["muscle_forces"]["edc"] != 9.0, "取り消したコマンドは適用されない"
    rows = read_jsonl(Path(session.status()["run_dir"]) / "commands.jsonl")
    assert [r["command"]["type"] for r in rows] == ["kick"]


def test_scene_scenario_follows_commands_that_do_not_rebuild_the_model(client):
    """以前: シーンはモデルを作り直したとき（エポックが変わったとき）にしか作り直されず、筋力などを変えても
    scene.scenario は古いままだった（/api/v1/scenario と食い違う）。"""
    assert post_command(client, {"type": "set_muscle_force", "muscle": "edc", "force": 3.5}).status_code == 200
    scene = wait_until(lambda: (s := client.get("/api/v1/scene").json())["scenario"]["muscle_forces"]["edc"] == 3.5
                       and s, what="筋力の変更がシーンのシナリオに反映される")
    assert scene["epoch"] == 0, "モデルは作り直していない"
    assert scene["scenario"] == client.get("/api/v1/scenario").json()


@pytest.mark.parametrize(("value", "expected"), [
    (5, 5), (-1, -1), (1.5, 1.5), ("abc", "abc"), ("", ""), (None, None), (True, True), ("x" * 128, "x" * 128),
    ("x" * 129, None), ([1], None), ({"a": 1}, None), (1 << 63, None), (float("nan"), None), (float("inf"), None),
])
def test_message_ids_are_echoed_only_when_small_scalars(value, expected):
    got = app_module._safe_id(value)
    assert got == expected and type(got) is type(expected)


# --------------------------------------------------------------------------- 計算スレッドの見張り
@pytest.fixture
def sigterm():
    """SIGTERM の受け口を差し替える（uvicorn が動いているときの状態の代わり）。届いたら Event を立てる。"""
    received = threading.Event()
    previous = signal.signal(signal.SIGTERM, lambda signum, frame: received.set())
    try:
        yield received
    finally:
        signal.signal(signal.SIGTERM, previous)


def crash_simulation(client: TestClient, monkeypatch) -> None:
    def boom(self, n=1):
        raise RuntimeError("boom in step")

    monkeypatch.setattr(Engine, "step", boom)
    session = session_of(client)
    wait_until(lambda: session.crashed is not None, what="異常終了の検出")


def test_monitoring_endpoints_survive_a_crash_text_that_is_not_utf8(make_client, monkeypatch):
    """異常終了の文言（例外のメッセージ）に単独のサロゲートが入っていても、監視の応答は壊れない。

    以前は文言がそのまま応答に入り、/readyz（503 のはず）と /api/v1/status が 500 になった。
    """
    def boom(self, n=1):
        raise RuntimeError("bad text \ud800 in step")

    client = make_client(runs=False, raise_server_exceptions=False)
    monkeypatch.setattr(Engine, "step", boom)
    session = session_of(client)
    wait_until(lambda: session.crashed is not None, what="異常終了の検出")
    r = client.get("/readyz")
    assert r.status_code == 503
    assert strict_loads(r.text) == {"status": "unavailable", "crashed": "RuntimeError: bad text \\ud800 in step"}
    r = client.get("/api/v1/status")
    assert r.status_code == 200 and strict_loads(r.text)["crashed"] == "RuntimeError: bad text \\ud800 in step"
    r = client.get("/api/v1/events")
    assert r.status_code == 200 and strict_loads(r.text)["events"][-1]["type"] == "crashed"
    assert client.get("/metrics").status_code == 200


def test_watchdog_reports_a_crashed_simulation_thread(make_client, monkeypatch, sigterm, caplog):
    """計算スレッドが異常終了したら、サーバのログに残す。既定ではサーバは動き続ける（最後の状態と記録は読める）。"""
    monkeypatch.setattr(app_module, "WATCHDOG_PERIOD", 0.02)
    caplog.set_level(logging.CRITICAL, logger="fingersim.server")
    client = make_client(runs=False)
    crash_simulation(client, monkeypatch)
    records = wait_until(lambda: [r for r in caplog.records if r.name == "fingersim.server"], what="見張りのログ")
    assert "simulation thread crashed" in records[0].getMessage() and "boom in step" in records[0].getMessage()
    assert client.get("/readyz").status_code == 503 and client.get("/healthz").status_code == 200
    assert not sigterm.is_set(), "exit_on_crash を指定していなければ、プロセスは終わらせない"


def test_watchdog_asks_the_server_to_exit_when_configured(make_client, monkeypatch, sigterm):
    """exit_on_crash: 計算スレッドが異常終了したら SIGTERM で終了処理に入る（再起動は外の仕組みに任せる）。"""
    monkeypatch.setattr(app_module, "WATCHDOG_PERIOD", 0.02)
    client = make_client(runs=False, exit_on_crash=True)
    assert client.get("/readyz").status_code == 200 and not sigterm.is_set()
    crash_simulation(client, monkeypatch)
    wait_until(sigterm.is_set, what="SIGTERM")


def test_watchdog_does_not_kill_a_process_that_has_no_sigterm_handler(make_client, monkeypatch, caplog):
    """終了処理が登録されていない環境（他のアプリへの組み込み、このテスト）では、SIGTERM を送らない
    （既定の動作はプロセスの即時終了なので、送ればテストごと落ちる）。"""
    if callable(signal.getsignal(signal.SIGTERM)):
        pytest.skip("この環境には SIGTERM の受け口が登録されている")
    monkeypatch.setattr(app_module, "WATCHDOG_PERIOD", 0.02)
    caplog.set_level(logging.CRITICAL, logger="fingersim.server")
    client = make_client(runs=False, exit_on_crash=True)
    crash_simulation(client, monkeypatch)
    wait_until(lambda: any("no SIGTERM handler" in r.getMessage() for r in caplog.records), what="見張りのログ")
    assert client.get("/healthz").status_code == 200


def test_live_websocket_client_that_never_reads_is_disconnected(tmp_path, monkeypatch):
    """以前: 読まないクライアントへの送信は際限なく待ち続けた。その接続は切れるまで数に残り、終了要求
    （SIGTERM）を受けたサーバも、その接続が閉じるのを待って終われなかった。送信が一定時間（本番 10 秒）
    進まなければ、サーバの側から切る。"""
    monkeypatch.setattr(app_module, "SEND_TIMEOUT", 0.5)
    with live_server(Settings(scenario="04_full_finger", runs_dir=None)) as address, \
            httpx.Client(base_url=f"http://{address}", timeout=DEADLINE, trust_env=False) as http:
        def ws_clients() -> float:
            return metric_samples(http.get("/metrics").text)["fingersim_ws_clients"]

        stalled = [raw_websocket(address) for _ in range(2)]  # ハンドシェイク後、一切読まない
        try:
            wait_until(lambda: ws_clients() == 2, what="読まない接続 2 本の受理")
            # 受信バッファ（4 kB）と送信バッファが埋まるまで配信が進めば、送信が止まり、期限でサーバが切る
            wait_until(lambda: ws_clients() == 0, timeout=120.0, what="読まない接続をサーバが切る")
            assert http.get("/readyz").status_code == 200
            tick = http.get("/api/v1/status").json()["tick"]
            wait_until(lambda: http.get("/api/v1/status").json()["tick"] > tick, what="シミュレーションは進み続ける")
        finally:
            for sock in stalled:
                sock.close()


# --------------------------------------------------------------------------- 配信ポンプ（知らせ駆動）
def _count_views(session: SimSession, monkeypatch) -> list[int]:
    calls = [0]
    real_view = session.view

    def view():
        calls[0] += 1
        return real_view()

    monkeypatch.setattr(session, "view", view)
    return calls


def test_stream_pumps_follow_publishes_and_do_not_poll(make_client, monkeypatch):
    """配信ポンプは、計算スレッドからの知らせ（新しいフレーム・イベント）でだけ動く。

    以前は 1/(2·frame_hz) 秒の sleep でポーリングしていた。Windows の Python 3.12 ではイベントループの
    時計の分解能が 15.6 ms で、それより短い sleep を繰り返すタスクが 2 つあると互いを起こし合ってループが
    空回りし（毎秒 6 万回）、GIL を奪われた計算スレッドが実時間の 1/20 まで落ちた。
    """
    client = make_client(runs=False)
    session = session_of(client)
    calls = _count_views(session, monkeypatch)
    with open_ws(client, headers=LOCAL) as a, open_ws(client, headers=LOCAL) as b:
        for ws in (a, b):
            ws.until(lambda m: m["t"] == "frame", what="最初のフレーム")
        calls0, frames0 = calls[0], session.stats["frames"]
        time.sleep(1.0)  # 計測の窓（同期のための待ちではない）
        polled, published = calls[0] - calls0, session.stats["frames"] - frames0
    assert published > 0
    # 1 回の配信につき、各クライアントのポンプが 1 回ずつ読む（知らせの重なりで数回の余分はあり得る）
    assert polled <= 2 * published + 20, f"ポンプが {published} 回の配信に対して {polled} 回読んだ"


def test_stream_delivers_frames_at_the_publish_rate_to_every_client(make_client):
    client = make_client(runs=False)
    session = session_of(client)
    with open_ws(client, headers=LOCAL) as a, open_ws(client, headers=LOCAL) as b, open_ws(client, headers=LOCAL) as c:
        readers = (a, b, c)
        for ws in readers:
            ws.until(lambda m: m["t"] == "frame", what="最初のフレーム")
        frames0 = session.stats["frames"]
        first = [ws.of("frame")[-1]["seq"] for ws in readers]
        wait_until(lambda: session.stats["frames"] >= frames0 + 30, what="30 フレームの配信")
        target = session.view()[2]
        for ws in readers:
            ws.until(lambda m, target=target: m["t"] == "frame" and m["seq"] >= target, what="最新のフレーム")
        for ws, seq0 in zip(readers, first, strict=True):
            seqs = [m["seq"] for m in ws.of("frame") if m["seq"] > seq0]
            assert seqs == sorted(set(seqs))  # 順番どおりで重複なし
            assert len(seqs) >= 20  # 3 クライアントでも、配信の大半が届く（遅れた分は飛ばしてよい）


def test_stream_unsubscribes_when_the_client_leaves(make_client):
    client = make_client(runs=False)
    session = session_of(client)
    assert session._listeners == ()
    with open_ws(client, headers=LOCAL) as a:
        a.until(lambda m: m["t"] == "frame", what="最初のフレーム")
        assert len(session._listeners) == 1
        with open_ws(client, headers=LOCAL) as b:
            b.until(lambda m: m["t"] == "frame", what="最初のフレーム")
            assert len(session._listeners) == 2
        wait_until(lambda: len(session._listeners) == 1, what="切断したクライアントの登録解除")
    wait_until(lambda: session._listeners == (), what="全クライアントの登録解除")


def test_failing_listener_does_not_stop_the_simulation_thread(make_client):
    client = make_client(runs=False)
    session = session_of(client)

    def broken() -> None:
        raise RuntimeError("listener failed")

    unsubscribe = session.subscribe(broken)
    try:
        tick0 = session.tick
        wait_until(lambda: session.tick > tick0 + 100, what="シミュレーションが進むこと")
        assert session.alive and session.crashed is None
    finally:
        unsubscribe()
    assert session._listeners == ()


# --------------------------------------------------------------------------- 独立検証で見つかった欠陥の再発防止
def test_scenario_upload_reads_json_as_json(client):
    """以前: Python の json.dumps が既定で書く形（BMP の外の文字を \\ud842\\udfb7 と 2 つに分ける）の JSON を、
    YAML として読んで 400 を返していた。"""
    body = json.dumps({"name": "𠮷野 😀", "tissues": ["edc"]})
    assert "\\ud842" in body
    r = client.post("/api/v1/scenario", content=body)
    assert r.status_code == 200 and r.json() == {"ok": True, "name": "𠮷野 😀"}
    assert client.get("/api/v1/scenario").json()["name"] == "𠮷野 😀"
    r = client.post("/api/v1/scenario", content='{"name": "a", "name": "b"}')
    assert r.status_code == 400 and "duplicate key" in r.json()["detail"]
    assert client.get("/api/v1/scenario").json()["name"] == "𠮷野 😀"


@pytest.mark.parametrize("body", [
    "m: &m {" + ", ".join(f"k{i}: 0" for i in range(4000)) + "}\nl:\n" + "- {<<: *m}\n" * 1000,
    "&a [" + "0," * 20_000 + "*a]",
], ids=["merge-fan", "list-in-itself"])
def test_scenario_that_grows_while_being_read_is_refused_at_once(client, body):
    """以前: 取り込み（<<）で増える 24 kB の文書を断るまでに 4 秒かかり、その間は配信もシミュレーションも止まった。
    自分自身を含む配列は、40 kB でメモリを使い切って 500 になった。"""
    assert len(body) < 64 * 1024
    before = client.get("/api/v1/scenario").json()
    started = time.monotonic()
    r = client.post("/api/v1/scenario", content=body)
    elapsed = time.monotonic() - started
    assert r.status_code == 400 and "the document is too large" in r.json()["detail"]
    assert elapsed < 3.0, f"断るまでに {elapsed:.1f} 秒かかった"
    assert client.get("/api/v1/scenario").json() == before and client.get("/readyz").status_code == 200


@pytest.mark.parametrize(("body", "message"), [
    ("options: {gravity: !!set {2, 1, 0}}\n", "the tag !!set is not used in scenario files"),
    ("param_overrides: {joint_damping: ['0.002', '0.001', '0.0005']}\n", "joint_damping must be a number or a list of numbers"),
    ("tissues: [edc]\nparam_overrides: {node_mass: 1.0e-300}\n", "MuJoCo compile failed"),
    ("param_overrides: {pp.__class__: 1}\n", "unknown parameter: pp.__class__"),
], ids=["set", "quoted-numbers", "compile-error", "dunder"])
def test_scenario_upload_refusals_are_one_line(client, body, message):
    before = client.get("/api/v1/scenario").json()
    r = client.post("/api/v1/scenario", content=body)
    detail = r.json()["detail"]
    assert r.status_code == 400 and message in detail
    assert "\n" not in detail and "__init__()" not in detail and len(detail) < 300
    assert client.get("/api/v1/scenario").json() == before


def test_load_scenario_command_takes_strict_override_values(client):
    r = client.post("/api/v1/commands", json={"type": "load_scenario", "scenario": {"param_overrides": {"joint_damping": ["0.002", "0.001", "0.0005"]}}})
    assert r.status_code == 400 and "joint_damping must be a number or a list of numbers" in r.json()["detail"]



# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_scenario_upload_is_read_off_the_event_loop(client, monkeypatch):
    """シナリオの本文は、配信を止めないよう、イベントループの外（作業スレッド）で読む。経過時間ではなく、
    読んでいるスレッドでイベントループが動いているかどうかで確かめる。"""
    import asyncio

    where = []
    read = app_module.parse_scenario_text

    def spy(text):
        try:
            asyncio.get_running_loop()
            where.append("event loop")
        except RuntimeError:
            where.append("worker thread")
        return read(text)

    monkeypatch.setattr(app_module, "parse_scenario_text", spy)
    r = client.post("/api/v1/scenario", content="name: off-loop\ntissues: [edc]\n")
    assert r.status_code == 200 and r.json() == {"ok": True, "name": "off-loop"}
    assert where == ["worker thread"]
