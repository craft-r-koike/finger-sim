"""コマンドライン（fingersim.cli）と、起動時の設定（Settings.from_env / resolve_scenario）のテスト。

方針
    * ``fingersim.cli.main([...])`` を同じプロセスで呼び、終了コード・標準出力・標準エラーを見る。
    * ``serve`` はポートを開かない。``uvicorn.run`` を差し替えて、渡されるアプリと引数だけを確かめる。
    * 例外がそのまま外へ漏れる（= 利用者にトレースバックが出る）ことも失敗として扱う（:func:`cli`）。
    * コアに欠陥を見つけたら、期待する振る舞いを書いたテストを xfail(strict=True) で残す。このファイルの分は
      全て直ったので、通常のテストに戻してある（末尾「かつての欠陥の再発防止」）。
    * TestClient の既定の Host（testserver）は、本番と同じ設定のアプリでは許可されない。CLI や環境変数から
      作ったアプリには、許可されているホスト名（127.0.0.1）で要求する。
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import threading
import time
import types
import warnings
from pathlib import Path

import mujoco
import pytest
import uvicorn
import yaml
from fastapi.testclient import TestClient

from fingersim.cli import main
from fingersim.model.build import build_model
from fingersim.model.scenario import Scenario
from fingersim.model.tissues import CATALOG, PRESETS
from fingersim.scenarios import list_scenarios, load_scenario
from fingersim.server.app import LOCAL_HOSTS, MAX_MESSAGE_BYTES, Settings, resolve_scenario
from fingersim.sim.diagnostics import HealthMonitor
from fingersim.sim.engine import Engine
from fingersim.sim.session import SessionConfig, SimSession

DEADLINE = 30.0  # ポーリングの期限 [s]
SCENARIO_IDS = [s["id"] for s in list_scenarios()]
ENV_NAMES = ("FINGERSIM_SCENARIO", "FINGERSIM_RUNS_DIR", "FINGERSIM_ALLOWED_HOSTS", "FINGERSIM_FRAME_HZ",
             "FINGERSIM_START_PAUSED", "FINGERSIM_EXIT_ON_CRASH")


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


def strict_loads(text: str):
    """NaN / Infinity を拒否して JSON を読む。"""

    def reject(token: str):
        raise ValueError(f"JSON に非有限値 {token} が含まれている")

    return json.loads(text, parse_constant=reject)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """相対パスの出力（runs/ や MuJoCo のログ）をリポジトリ直下に作らせない。"""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def cli(capsys):
    """``main(argv)`` を呼び、(終了コード, 標準出力, 標準エラー) を返す。

    argparse の ``SystemExit`` は終了コードとして扱う。それ以外の例外が漏れた場合は、終了コードの代わりに
    ``"raised <例外>"`` という文字列を返す（「終了コードは 2」といった検査が、理由の分かる形で失敗する）。
    """

    def run(*argv: str) -> tuple[int | str, str, str]:
        capsys.readouterr()
        try:
            code: int | str = main([str(a) for a in argv])
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else f"SystemExit({e.code!r})"
        except Exception as e:  # noqa: BLE001  漏れた例外も結果として返す
            code = f"raised {type(e).__module__}.{type(e).__name__}: {e}"
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


def write_scenario(path: Path, scenario: Scenario | dict) -> Path:
    data = scenario.model_dump(mode="json") if isinstance(scenario, Scenario) else scenario
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def record_run(base: Path) -> Path:
    """記録付きのセッションを一時停止状態で動かし、実行記録のディレクトリを返す（チェックポイント 3 個）。"""
    session = SimSession(load_scenario("04_full_finger"),
                         config=SessionConfig(start_paused=True, checkpoint_interval=50), runs_dir=base)
    session.start()
    try:
        def step(n: int) -> None:
            target = session.tick + n
            session.submit({"type": "step", "n": n}, timeout=DEADLINE)
            wait_until(lambda: session.tick >= target, what=f"tick {target}")

        step(20)
        session.submit({"type": "set_muscle_force", "muscle": "edc", "force": 6.0}, timeout=DEADLINE)
        step(55)
        session.submit({"type": "detach", "tissue": "orl"}, timeout=DEADLINE)
        step(90)
        run = Path(session.status()["run_dir"])
    finally:
        session.stop()
    return run


# --------------------------------------------------------------------------- 入口
def test_console_script_entry_point_is_registered():
    points = [e for e in importlib.metadata.entry_points(group="console_scripts") if e.name == "fingersim"]
    if not points:
        pytest.skip("fingersim がインストールされていない環境（ソースツリーから直接実行）")
    assert points[0].value == "fingersim.cli:main"
    assert points[0].load() is main


def test_help_lists_every_subcommand(cli):
    code, out, _ = cli("--help")
    assert code == 0
    for name in ("serve", "run", "export-xml", "replay", "validate", "catalog", "studio"):
        assert name in out


@pytest.mark.parametrize("argv", [
    pytest.param([], id="no-subcommand"),
    pytest.param(["no-such-subcommand"], id="unknown-subcommand"),
    pytest.param(["run"], id="run-without-scenario"),
    pytest.param(["run", "01_bare", "--duration", "abc"], id="non-numeric-duration"),
    pytest.param(["serve", "--port", "http"], id="non-numeric-port"),
    pytest.param(["replay"], id="replay-without-directory"),
    pytest.param(["catalog", "--no-such-option"], id="unknown-option"),
])
def test_usage_errors_exit_with_2(cli, argv):
    code, out, err = cli(*argv)
    assert code == 2
    assert out == "" and "usage:" in err


def test_output_is_utf8_even_on_a_cp932_console():
    """回帰: 日本語 Windows のコンソール（cp932）でも、出力は UTF-8 に切り替えてから書く。"""
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp932"}
    env.pop("PYTHONLEGACYWINDOWSSTDIO", None)
    done = subprocess.run([sys.executable, "-m", "fingersim.cli", "catalog"], capture_output=True, env=env,
                          timeout=300, check=False)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    text = done.stdout.decode("utf-8")  # cp932 のままなら、ここで復号に失敗する
    assert "組織カタログ" in text and "同梱シナリオ" in text


# --------------------------------------------------------------------------- catalog
def test_catalog_lists_tissues_presets_and_scenarios(cli):
    code, out, err = cli("catalog")
    assert code == 0 and err == ""
    lines = out.splitlines()
    tissues_at, presets_at, scenarios_at = (lines.index(next(line for line in lines if line.startswith(head)))
                                            for head in ("組織カタログ", "組織プリセット", "同梱シナリオ"))
    assert tissues_at < presets_at < scenarios_at

    tissue_lines = [line.split() for line in lines[tissues_at + 1:presets_at] if line.strip()]
    assert [words[0] for words in tissue_lines] == [t.id for t in CATALOG], "15 組織がカタログ順に並ぶ"
    assert len(tissue_lines) == 15
    assert all(len(words) >= 3 for words in tissue_lines), "id・分類・日本語名"

    preset_lines = [line.split() for line in lines[presets_at + 1:scenarios_at] if line.strip()]
    assert {words[0]: int(words[1]) for words in preset_lines} == {name: len(ids) for name, ids in PRESETS.items()}

    scenario_lines = [line.strip() for line in lines[scenarios_at + 1:] if line.strip()]
    assert [line.split()[0] for line in scenario_lines] == SCENARIO_IDS
    assert len(scenario_lines) == 8
    for line, entry in zip(scenario_lines, list_scenarios(), strict=True):
        assert line.endswith(entry["name"])


# --------------------------------------------------------------------------- run
def test_run_prints_the_final_state_as_json(cli):
    code, out, err = cli("run", "02_passive_joints", "--duration", "0.2")
    assert code == 0 and err == ""
    result = strict_loads(out)
    scenario = load_scenario("02_passive_joints")
    steps = round(0.2 / scenario.options.timestep)

    assert set(result) == {"scenario", "time", "steps", "halted", "integrator", "model_hash", "joints_deg",
                           "tension", "energy", "diag", "events"}
    assert result["scenario"] == scenario.name
    assert result["steps"] == steps == 1000
    assert result["time"] == pytest.approx(0.2, abs=1e-9)
    assert result["halted"] is None and result["diag"]["halted"] is None
    assert set(result["joints_deg"]) == {"mcp", "pip", "dip"}
    assert all(isinstance(v, float) for v in result["joints_deg"].values())
    assert isinstance(result["events"], list) and all(e["type"] != "built" for e in result["events"])

    # 同じシナリオをエンジンで直接進めた結果と一致する（決定論的）
    engine = Engine(scenario)
    engine.step(steps)
    frame = engine.snapshot(paths=False)
    assert result["joints_deg"] == {j: v["deg"] for j, v in frame["joints"].items()}
    assert result["model_hash"] == engine.built.model_hash == build_model(scenario).model_hash
    assert result["integrator"] == engine.built.integrator
    assert result["energy"] == strict_loads(json.dumps(frame["energy"]))


def test_run_reports_only_taut_strings_as_tension(cli):
    code, out, _ = cli("run", "04_full_finger", "--duration", "0.05")
    assert code == 0
    result = strict_loads(out)
    engine = Engine(load_scenario("04_full_finger"))
    assert result["steps"] == round(0.05 / engine.timestep)
    assert result["tension"], "全組織 + 筋張力ありなら、張っている索がある"
    assert set(result["tension"]) <= set(engine.snapshot(paths=False)["strings"])
    assert all(t > 0 for t in result["tension"].values())


def test_run_is_reproducible(cli):
    first = cli("run", "06_boutonniere", "--duration", "0.1")
    second = cli("run", "06_boutonniere", "--duration", "0.1")
    assert first[0] == second[0] == 0
    assert first[1] == second[1], "同じ入力なら出力は 1 文字も違わない"


def test_run_writes_the_result_to_a_file(cli, tmp_path):
    target = tmp_path / "結果" / "result.json"
    target.parent.mkdir()
    code, out, err = cli("run", "01_bare", "--duration", "0.05", "--out", target)
    assert code == 0 and out == "" and err == ""
    result = strict_loads(target.read_text(encoding="utf-8"))
    assert result["scenario"] == load_scenario("01_bare").name, "日本語の名前が UTF-8 で読める"
    assert result["steps"] == round(0.05 / load_scenario("01_bare").options.timestep)
    _, printed, _ = cli("run", "01_bare", "--duration", "0.05")
    assert strict_loads(printed) == result


def test_run_accepts_a_yaml_file(cli, tmp_path):
    scenario = Scenario(name="自作シナリオ", tissues=["edc", "joint_viscosity", "joint_elasticity"],
                        muscle_forces={"edc": 2.0}, initial_pose_deg={"pip": 30.0})
    path = write_scenario(tmp_path / "mine.yaml", scenario)
    code, out, _ = cli("run", path, "--duration", "0.02")
    assert code == 0
    result = strict_loads(out)
    assert result["scenario"] == "自作シナリオ"
    assert result["model_hash"] == build_model(scenario).model_hash
    assert result["steps"] == round(0.02 / scenario.options.timestep)


def test_run_with_zero_duration_reports_the_initial_state(cli):
    code, out, _ = cli("run", "04_full_finger", "--duration", "0")
    assert code == 0
    result = strict_loads(out)
    assert result["steps"] == 0 and result["time"] == 0.0
    initial = Engine(load_scenario("04_full_finger")).snapshot(paths=False)
    assert result["joints_deg"] == {j: v["deg"] for j, v in initial["joints"].items()}


def test_run_exits_with_1_when_the_simulation_halts(cli, monkeypatch):
    """発散して止まったら終了コード 1。結果の JSON は出力し、理由を載せる。"""
    calls = {"n": 0}
    original = HealthMonitor.check

    def check(self, data):  # 30 ステップ目で「発散を検出した」ことにする（物理に頼らず経路を通す）
        calls["n"] += 1
        return "forced_for_test" if calls["n"] == 30 else original(self, data)

    monkeypatch.setattr(HealthMonitor, "check", check)
    code, out, err = cli("run", "04_full_finger", "--duration", "0.1")
    assert code == 1 and err == ""
    result = strict_loads(out)
    assert result["halted"] == "forced_for_test" == result["diag"]["halted"]
    assert result["steps"] < round(0.1 / load_scenario("04_full_finger").options.timestep), "止まった後は進めない"
    assert [e["reason"] for e in result["events"] if e["type"] == "halted"] == ["forced_for_test"]


def test_run_of_a_really_diverging_scenario_exits_with_1(cli, tmp_path):
    """本物の発散（硬い系に粗い刻みの陽解法）。止まった状態の JSON にも NaN / Infinity を載せない。"""
    data = load_scenario("04_full_finger").model_dump(mode="json")
    data["options"] = {**data["options"], "integrator": "RK4", "timestep": 0.005}
    code, out, _ = cli("run", write_scenario(tmp_path / "unstable.yaml", data), "--duration", "0.5")
    # 発散しなくなった場合に黙って飛ばすと、この経路が未検証のまま緑になる。前提が変わったら失敗させる
    assert code == 1, f"この設定（RK4・刻み 5 ms）で発散しなかった、または別の終わり方をした: 終了コード {code!r}"
    result = strict_loads(out)
    assert isinstance(result["halted"], str) and result["halted"]
    assert result["steps"] < 100
    assert any(e["type"] == "halted" for e in result["events"])


# --------------------------------------------------------------------------- export-xml
def test_export_xml_writes_a_file_that_compiles(cli, tmp_path):
    target = tmp_path / "model.xml"
    code, out, err = cli("export-xml", "04_full_finger", "-o", target)
    assert code == 0 and out == ""
    assert f"wrote {target}" in err

    built = build_model(load_scenario("04_full_finger"))
    assert target.read_text(encoding="utf-8") == built.xml
    model = mujoco.MjModel.from_xml_path(str(target))  # 書き出したファイルそのものを MuJoCo で読む
    assert (model.nq, model.nv, model.nu, model.ntendon, model.nbody) == (
        built.model.nq, built.model.nv, built.model.nu, built.model.ntendon, built.model.nbody)
    assert model.opt.timestep == built.model.opt.timestep
    assert model.opt.integrator == built.model.opt.integrator
    assert model.ntendon > 0 and model.nu == 4

    data = mujoco.MjData(model)  # 読めるだけでなく、進められる
    mujoco.mj_step(model, data, 50)
    assert all(map(lambda x: x == x and abs(x) < 1e6, data.qpos))


def test_export_xml_prints_to_stdout_without_out(cli):
    code, out, err = cli("export-xml", "02_passive_joints")
    assert code == 0 and err == ""
    assert out.rstrip("\n") == build_model(load_scenario("02_passive_joints")).xml.rstrip("\n")
    assert mujoco.MjModel.from_xml_string(out).nq == 3


def test_export_xml_long_option_and_yaml_input(cli, tmp_path):
    scenario = Scenario(name="mallet", tissues=["edc", "terminal_tendon", "central_slip", "joint_viscosity"],
                        tissue_settings={"terminal_tendon": {"slack_mm": 2.0}})
    target = tmp_path / "out.xml"
    code, _, _ = cli("export-xml", write_scenario(tmp_path / "s.yml", scenario), "--out", target)
    assert code == 0
    assert target.read_text(encoding="utf-8") == build_model(scenario).xml
    mujoco.MjModel.from_xml_path(str(target))


@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_export_xml_of_every_bundled_scenario_compiles(cli, tmp_path, scenario_id):
    target = tmp_path / f"{scenario_id}.xml"
    code, _, _ = cli("export-xml", scenario_id, "-o", target)
    assert code == 0
    model = mujoco.MjModel.from_xml_path(str(target))
    built = build_model(load_scenario(scenario_id))
    assert (model.nq, model.ntendon, model.nu) == (built.model.nq, built.model.ntendon, built.model.nu)


# --------------------------------------------------------------------------- replay
@pytest.fixture(scope="module")
def recorded_run(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("cli-runs")
    with pytest.MonkeyPatch.context() as patch:  # 関数単位の _isolated_cwd より先に動くので、ここでも移動しておく
        patch.chdir(base)
        return record_run(base)


def test_replay_of_a_fresh_run_is_ok(cli, recorded_run):
    checkpoints = read_jsonl(recorded_run / "checkpoints.jsonl")
    assert [r["tick"] for r in checkpoints] == [50, 100, 150, 165]  # 周期の 3 個 + 記録を閉じるときの 1 個
    assert [bool(r.get("final")) for r in checkpoints] == [False, False, False, True]
    assert [(r["tick"], r["ok"]) for r in read_jsonl(recorded_run / "commands.jsonl")] == [(20, True), (75, True)]

    code, out, err = cli("replay", recorded_run)
    assert code == 0 and err == ""
    result = strict_loads(out)
    assert result["ok"] is True
    assert result["checkpoints"] == 4 and result["mismatches"] == []
    assert result["ticks"] == 165  # 最終チェックポイントがあるので、最後の tick まで照合する
    assert result["verified_tick"] == 165 and result["unverified_commands"] == 0


def test_replay_exits_with_1_when_the_record_does_not_reproduce(cli, recorded_run, tmp_path):
    import shutil

    run = tmp_path / "tampered"
    shutil.copytree(recorded_run, run)
    rows = read_jsonl(run / "commands.jsonl")
    rows[0]["command"]["force"] = 7.0  # 記録を 1 か所だけ書き換える
    (run / "commands.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                        encoding="utf-8")
    code, out, _ = cli("replay", run)
    assert code == 1
    result = strict_loads(out)
    assert result["ok"] is False and result["mismatches"]
    assert result["mismatches"][0]["tick"] == 50, "改変した直後のチェックポイントで食い違う"


@pytest.mark.parametrize("make", [
    pytest.param(lambda base: base / "no_such_run", id="missing-directory"),
    pytest.param(lambda base: (base / "empty").mkdir() or base / "empty", id="no-manifest"),
])
def test_replay_of_something_that_is_not_a_run_exits_with_2(cli, tmp_path, make):
    code, out, err = cli("replay", make(tmp_path))
    assert code == 2
    assert out == "" and err.startswith("エラー:")


# --------------------------------------------------------------------------- 不正なシナリオ → 終了コード 2
def _invalid_scenarios(base: Path) -> dict[str, str]:
    (base / "unknown_tissue.yaml").write_text("tissues: [no_such_tissue]\n", encoding="utf-8")
    (base / "unknown_field.yaml").write_text("no_such_field: 1\n", encoding="utf-8")
    (base / "bad_range.yaml").write_text("options: {timestep: 10}\n", encoding="utf-8")
    (base / "not_a_mapping.yaml").write_text("- a\n- b\n", encoding="utf-8")
    (base / "non_finite.yaml").write_text("options: {gravity: [0, 0, .inf]}\n", encoding="utf-8")
    (base / "not_utf8.yaml").write_bytes(b"\xff\xfe\x00name")
    (base / "empty.yaml").write_text("", encoding="utf-8")
    (base / "only_comments.yaml").write_text("# 何も書いていない\n", encoding="utf-8")
    (base / "syntax.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    return {
        "unknown-id": "no_such_scenario", "missing-yaml": "missing.yaml", "empty-name": "",
        "path-like": "../04_full_finger", "unknown-tissue": str(base / "unknown_tissue.yaml"),
        "unknown-field": str(base / "unknown_field.yaml"), "bad-range": str(base / "bad_range.yaml"),
        "not-a-mapping": str(base / "not_a_mapping.yaml"), "non-finite": str(base / "non_finite.yaml"),
        "not-utf8": str(base / "not_utf8.yaml"), "empty-file": str(base / "empty.yaml"),
        "only-comments": str(base / "only_comments.yaml"), "yaml-syntax": str(base / "syntax.yaml"),
    }


# empty-file / only-comments: 以前は「空のシナリオ」として黙って受け取り、組織の無い指を計算していた
INVALID_SCENARIO_KINDS = ["unknown-id", "missing-yaml", "empty-name", "path-like", "unknown-tissue", "unknown-field",
                          "bad-range", "not-a-mapping", "non-finite", "not-utf8", "empty-file", "only-comments",
                          "yaml-syntax"]


@pytest.mark.parametrize("kind", INVALID_SCENARIO_KINDS)
@pytest.mark.parametrize("subcommand", ["run", "export-xml"])
def test_bad_scenario_exits_with_2(cli, tmp_path, subcommand, kind):
    ref = _invalid_scenarios(tmp_path)[kind]
    code, out, err = cli(subcommand, ref)
    assert code == 2
    assert out == "", "結果は何も出力しない"
    assert err.startswith("エラー:") and "Traceback" not in err


def test_unknown_scenario_message_names_the_scenario(cli):
    code, _, err = cli("run", "no_such_scenario")
    assert code == 2
    assert "unknown scenario: no_such_scenario" in err


def test_serve_with_a_bad_scenario_exits_with_2_without_starting(cli, monkeypatch):
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: started.append((a, k)))
    code, _, err = cli("serve", "--scenario", "no_such_scenario")
    assert code == 2 and "unknown scenario" in err
    assert started == []


def test_unwritable_output_path_exits_with_2(cli, tmp_path):
    code, _, err = cli("export-xml", "01_bare", "-o", tmp_path / "no_such_dir" / "m.xml")
    assert code == 2 and err.startswith("エラー:")
    code, out, err = cli("run", "01_bare", "--duration", "0.01", "--out", tmp_path / "no_such_dir" / "r.json")
    assert code == 2 and out == "" and err.startswith("エラー:")


# --------------------------------------------------------------------------- serve（ポートは開かない）
@pytest.fixture
def served(monkeypatch):
    """``uvicorn.run`` を差し替え、渡されたアプリと引数を記録する。"""
    calls: list[dict] = []

    def fake_run(app, **kwargs):
        calls.append({"app": app, **kwargs})

    monkeypatch.setattr(uvicorn, "run", fake_run)
    return calls


def test_serve_defaults(cli, served, clean_env):
    code, out, err = cli("serve")
    assert code == 0 and out == ""
    assert len(served) == 1
    call = served[0]
    assert (call["host"], call["port"], call["log_level"]) == ("127.0.0.1", 8000, "info")
    assert call["ws_max_size"] > MAX_MESSAGE_BYTES, "アプリ側の「大きすぎる」応答が先に働くだけの余裕がある"
    # 読まない WebSocket クライアントが残っていても、終了要求から数秒でサーバが終わる（記録を閉じられる）
    assert 0 < call["timeout_graceful_shutdown"] <= 10
    assert call["app"].state.settings == Settings(scenario="04_full_finger", runs_dir="runs",
                                                  allowed_hosts=LOCAL_HOSTS, frame_hz=60.0, start_paused=False)
    assert "http://127.0.0.1:8000/" in err
    assert "注意" not in err, "localhost で待ち受けるときは警告しない"
    assert not [t for t in threading.enumerate() if t.name == "fingersim-sim"], "アプリを作っただけでは何も動かない"


def test_serve_options_reach_the_application(cli, served, clean_env, tmp_path):
    scenario = write_scenario(tmp_path / "mine.yaml", Scenario(name="自作", tissues=["edc", "joint_viscosity"]))
    code, _, err = cli("serve", "--host", "localhost", "--port", "8123", "--scenario", scenario, "--no-record",
                       "--allowed-hosts", " finger.lab , ,other.lab", "--frame-hz", "30", "--paused",
                       "--log-level", "warning")
    assert code == 0
    call = served[0]
    assert (call["host"], call["port"], call["log_level"]) == ("localhost", 8123, "warning")
    assert call["app"].state.settings == Settings(scenario=str(scenario), runs_dir=None,
                                                  allowed_hosts=("finger.lab", "other.lab"), frame_hz=30.0,
                                                  start_paused=True)
    assert "http://localhost:8123/" in err

    # 渡されたアプリが、その設定どおりに動く
    with TestClient(call["app"], base_url="http://finger.lab") as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/healthz", headers={"host": "127.0.0.1:8123"}).status_code == 400
        status = client.get("/api/v1/status").json()
        assert status["paused"] is True and status["run_dir"] is None
        assert client.get("/api/v1/meta").json()["frame_hz"] == 30.0
        assert client.get("/api/v1/scenario").json()["name"] == "自作"
    assert not (tmp_path / "runs").exists()


def test_serve_records_into_the_runs_directory(cli, served, clean_env, tmp_path):
    code, _, _ = cli("serve", "--runs-dir", tmp_path / "my-runs", "--scenario", "01_bare")
    assert code == 0
    with TestClient(served[0]["app"], base_url="http://127.0.0.1") as client:
        run = Path(client.get("/api/v1/status").json()["run_dir"])
    assert run.parent == tmp_path / "my-runs" and (run / "manifest.json").is_file()


def test_serve_warns_when_listening_beyond_localhost(cli, served, clean_env):
    code, _, err = cli("serve", "--host", "0.0.0.0")
    assert code == 0
    assert "注意" in err and "--allowed-hosts" in err and "認証" in err
    assert "http://127.0.0.1:8000/" in err, "表示する URL は開けるもの（0.0.0.0 ではなく）"
    assert served[0]["host"] == "0.0.0.0"
    assert served[0]["app"].state.settings.allowed_hosts == LOCAL_HOSTS

    code, _, err = cli("serve", "--host", "0.0.0.0", "--allowed-hosts", "finger.lab")
    assert code == 0 and "注意" not in err, "許可ホストを指定していれば警告しない"
    assert served[1]["app"].state.settings.allowed_hosts == ("finger.lab",)


def test_serve_open_launches_the_browser_at_the_served_url(cli, served, monkeypatch):
    """--open は、サーバが立ち上がる頃にブラウザを開くタイマーを仕掛ける（本物のブラウザもタイマーも使わない）。"""
    import webbrowser

    opened: list[str] = []
    timers: list[tuple] = []

    class FakeTimer:
        def __init__(self, interval, function, args=(), kwargs=None):
            self.call = (interval, function, tuple(args))

        def start(self):
            timers.append(self.call)

    def fake_open(url, *args, **kwargs):
        opened.append(url)
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)
    monkeypatch.setattr(threading, "Timer", FakeTimer)

    code, _, _ = cli("serve", "--port", "8125")
    assert code == 0 and timers == [], "--open が無ければ何も仕掛けない"

    code, _, _ = cli("serve", "--open", "--port", "8124")
    assert code == 0 and len(timers) == 1
    interval, function, args = timers[0]
    assert 0.0 < interval <= 5.0
    function(*args)
    assert opened == ["http://127.0.0.1:8124/"]

    cli("serve", "--open", "--host", "0.0.0.0", "--port", "8126")
    timers[-1][1](*timers[-1][2])
    assert opened[-1] == "http://127.0.0.1:8126/", "0.0.0.0 ではなく、開ける URL を開く"


# --------------------------------------------------------------------------- 環境変数からの設定
@pytest.fixture
def clean_env(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_settings_from_env_defaults(clean_env):
    assert Settings.from_env() == Settings()
    assert Settings() == Settings(scenario="04_full_finger", runs_dir="runs", allowed_hosts=LOCAL_HOSTS,
                                  frame_hz=60.0, start_paused=False)
    assert LOCAL_HOSTS == ("127.0.0.1", "localhost", "[::1]", "::1")


def test_settings_from_env_reads_every_variable(clean_env, tmp_path):
    clean_env.setenv("FINGERSIM_SCENARIO", "06_boutonniere")
    clean_env.setenv("FINGERSIM_RUNS_DIR", str(tmp_path / "data" / "runs"))
    clean_env.setenv("FINGERSIM_ALLOWED_HOSTS", "finger.lab, localhost ,,10.0.0.5")
    clean_env.setenv("FINGERSIM_FRAME_HZ", "30")
    clean_env.setenv("FINGERSIM_START_PAUSED", "1")
    assert Settings.from_env() == Settings(scenario="06_boutonniere", runs_dir=str(tmp_path / "data" / "runs"),
                                           allowed_hosts=("finger.lab", "localhost", "10.0.0.5"), frame_hz=30.0,
                                           start_paused=True)


@pytest.mark.parametrize("value", ["", "none", "None", "NONE", "off", "OFF"])
def test_settings_from_env_can_disable_recording(clean_env, value):
    clean_env.setenv("FINGERSIM_RUNS_DIR", value)
    assert Settings.from_env().runs_dir is None


@pytest.mark.parametrize(("value", "expected"), [
    ("", LOCAL_HOSTS), ("*", ("*",)), ("finger.lab", ("finger.lab",)), (" a , b ", ("a", "b")),
])
def test_settings_from_env_allowed_hosts(clean_env, value, expected):
    clean_env.setenv("FINGERSIM_ALLOWED_HOSTS", value)
    assert Settings.from_env().allowed_hosts == expected


@pytest.mark.parametrize(("value", "expected"), [
    ("1", True), ("true", True), ("True", True), ("yes", True), ("on", True),
    ("0", False), ("", False), ("false", False), ("False", False),
])
def test_settings_from_env_start_paused(clean_env, value, expected):
    clean_env.setenv("FINGERSIM_START_PAUSED", value)
    assert Settings.from_env().start_paused is expected


def test_settings_from_env_frame_hz(clean_env):
    clean_env.setenv("FINGERSIM_FRAME_HZ", "12.5")
    assert Settings.from_env().frame_hz == 12.5
    clean_env.setenv("FINGERSIM_FRAME_HZ", "fast")
    with pytest.raises(ValueError, match="fast"):
        Settings.from_env()


def test_create_app_without_arguments_uses_the_environment(clean_env, tmp_path):
    from fingersim.server.app import create_app

    clean_env.setenv("FINGERSIM_SCENARIO", "02_passive_joints")
    clean_env.setenv("FINGERSIM_RUNS_DIR", "off")
    clean_env.setenv("FINGERSIM_START_PAUSED", "true")
    clean_env.setenv("FINGERSIM_FRAME_HZ", "20")
    app = create_app()
    assert app.state.settings == Settings(scenario="02_passive_joints", runs_dir=None, frame_hz=20.0,
                                          start_paused=True)
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert client.get("/healthz", headers={"host": "testserver"}).status_code == 400  # 既定の設定は手元の名前だけ
        status = client.get("/api/v1/status").json()
        assert status["paused"] is True and status["run_dir"] is None
        assert client.get("/api/v1/scenario").json()["name"] == load_scenario("02_passive_joints").name
        assert client.get("/api/v1/meta").json()["frame_hz"] == 20.0


# --------------------------------------------------------------------------- resolve_scenario
@pytest.mark.parametrize("scenario_id", SCENARIO_IDS)
def test_resolve_scenario_by_bundled_id(scenario_id):
    assert resolve_scenario(scenario_id) == load_scenario(scenario_id)


@pytest.mark.parametrize("filename", ["mine.yaml", "mine.yml", "MINE.YAML", "名前.yaml"])
def test_resolve_scenario_from_a_yaml_path(tmp_path, filename):
    scenario = Scenario(name="自作", tissues=["fdp", "edc"], muscle_forces={"fdp": 1.5},
                        locked_joints_deg={"mcp": 10.0})
    path = write_scenario(tmp_path / filename, scenario)
    assert resolve_scenario(str(path)) == scenario
    assert resolve_scenario(str(path)).tissues == ["edc", "fdp"], "組織はカタログ順に正規化される"


def test_resolve_scenario_from_a_relative_yaml_path(tmp_path):
    scenario = Scenario(name="relative", tissues=["edc"])
    (tmp_path / "sub").mkdir()
    write_scenario(tmp_path / "sub" / "s.yaml", scenario)
    assert resolve_scenario("sub/s.yaml") == scenario  # 作業ディレクトリは tmp_path


def test_resolve_scenario_round_trips_the_bundled_yaml(tmp_path):
    for scenario_id in SCENARIO_IDS:
        original = load_scenario(scenario_id)
        path = tmp_path / f"{scenario_id}.yaml"
        path.write_text(original.to_yaml(), encoding="utf-8")
        assert resolve_scenario(str(path)) == original


@pytest.mark.parametrize("ref", ["no_such_scenario", "missing.yaml", "", "04_full_finger.txt", "04_FULL_FINGER",
                                 "../04_full_finger", "04_full_finger/"])
def test_resolve_scenario_unknown_reference_raises_value_error(ref):
    with pytest.raises(ValueError, match="unknown scenario"):
        resolve_scenario(ref)


def test_resolve_scenario_invalid_yaml_content_raises_value_error(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("tissues: [no_such_tissue]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no_such_tissue"):
        resolve_scenario(str(path))


# --------------------------------------------------------------------------- studio（ビューアは開かない）
def test_studio_without_the_viewer_explains_how_to_install_it(cli, monkeypatch):
    monkeypatch.setitem(sys.modules, "mujoco.viewer", None)  # import mujoco.viewer を失敗させる
    code, out, err = cli("studio", "04_full_finger")
    assert code == 2 and out == ""
    assert "fingersim[studio]" in err


def test_studio_launches_the_viewer_with_the_built_model(cli, monkeypatch):
    launched = []
    fake = types.ModuleType("mujoco.viewer")
    fake.launch = lambda model, *a, **k: launched.append(model)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", fake)
    monkeypatch.setattr(mujoco, "viewer", fake, raising=False)
    code, _, _ = cli("studio", "03_extensor_mechanism")
    assert code == 0
    assert len(launched) == 1 and isinstance(launched[0], mujoco.MjModel)
    assert launched[0].ntendon == build_model(load_scenario("03_extensor_mechanism")).model.ntendon

    code, _, err = cli("studio", "no_such_scenario")
    assert code == 2 and "unknown scenario" in err and len(launched) == 1


# --------------------------------------------------------------------------- validate
def _validation():
    """検証スイート（別の担当の成果物）。まだ無い環境ではテストを飛ばす。"""
    module = pytest.importorskip("fingersim.validation")
    if not hasattr(module, "run_all"):
        pytest.skip("fingersim.validation.run_all がまだ無い")
    return module


def _fake_report(module, statuses: list[str]):
    from fingersim.validation.report import CheckResult, ValidationReport

    results = [CheckResult(id=f"T{i:02d}", title=f"項目 {i}", status=status, summary=f"実測値 {i}")
               for i, status in enumerate(statuses, start=1)]
    return ValidationReport(results=results, quick=True, started_utc="2026-01-01T00:00:00Z")


@pytest.mark.parametrize(("statuses", "expected_code"), [
    (["pass", "info", "pass"], 0),
    (["pass", "fail", "info"], 1),
    (["info"], 0),
    (["fail", "fail"], 1),
])
def test_validate_exit_code_and_report_lines(cli, monkeypatch, tmp_path, statuses, expected_code):
    """CLI の役目（結果の表示・終了コード・JSON 保存）だけを、差し替えた検証結果で確かめる。"""
    module = _validation()
    seen = []

    def fake_run_all(quick=False, **kwargs):
        seen.append(quick)
        return _fake_report(module, statuses)

    monkeypatch.setattr(module, "run_all", fake_run_all)
    target = tmp_path / "report.json"
    code, out, err = cli("validate", "--quick", "--json", target)
    assert code == expected_code and err == ""
    assert seen == [True]

    lines = out.splitlines()
    marks = {"pass": "[PASS]", "fail": "[FAIL]", "info": "[INFO]"}
    for i, status in enumerate(statuses, start=1):
        assert lines[i - 1].startswith(f"{marks[status]} T{i:02d}")
        assert f"項目 {i}" in lines[i - 1] and f"実測値 {i}" in lines[i - 1]
    counts = (statuses.count("pass"), statuses.count("fail"), statuses.count("info"))
    assert lines[-1] == f"{counts[0]} passed, {counts[1]} failed, {counts[2]} informational"

    saved = strict_loads(target.read_text(encoding="utf-8"))
    assert (saved["passed"], saved["failed"], saved["info"]) == counts
    assert [r["status"] for r in saved["results"]] == statuses
    assert saved["results"][0]["title"] == "項目 1", "日本語が UTF-8 でそのまま保存される"


@pytest.mark.parametrize("where", ["missing-folder", "a-folder"])
def test_validate_checks_the_json_target_before_running_the_suite(cli, monkeypatch, tmp_path, where):
    """検証は数分かかる。保存先に書けないことは、走らせる前に知らせる（終わってから失敗すると、結果が残らない）。"""
    module = _validation()
    started = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: started.append(quick) or _fake_report(module, ["pass"]))
    target = tmp_path / "no_such_dir" / "report.json" if where == "missing-folder" else tmp_path
    code, out, err = cli("validate", "--quick", "--json", target)
    assert code == 2 and out == "" and err.startswith("エラー:") and "--json" in err
    assert started == [], "検証を始める前に断る"
    assert list(tmp_path.iterdir()) == []


def test_validate_refuses_a_json_target_it_cannot_write_before_running(cli, monkeypatch, tmp_path):
    """フォルダがあっても書けない保存先（読み取り専用のファイル、使えない名前）も、走らせる前に断る。"""
    module = _validation()
    started = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: started.append(quick) or _fake_report(module, ["pass"]))
    locked = tmp_path / "report.json"
    locked.write_text("keep", encoding="utf-8")
    locked.chmod(0o444)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("この環境では、読み取り専用にしたファイルにも書ける（管理者権限など）")
        code, out, err = cli("validate", "--quick", "--json", locked)
        assert code == 2 and out == "" and err.startswith("エラー:") and "--json" in err
        assert started == [] and locked.read_text(encoding="utf-8") == "keep"
    finally:
        locked.chmod(0o644)
    code, _, err = cli("validate", "--quick", "--json", tmp_path / ("x" * 300 + ".json"))
    assert code == 2 and err.startswith("エラー:") and started == []


def test_validate_json_check_leaves_no_file_and_keeps_an_existing_one(cli, monkeypatch, tmp_path):
    """保存先を確かめるために開くだけで、検証が途中で止まっても空のファイルを残さず、既にあるファイルも変えない。"""
    module = _validation()
    seen = []

    def interrupted(quick=False, **kwargs):
        seen.append(sorted(p.name for p in tmp_path.iterdir()))
        raise ValueError("stopped half way")

    monkeypatch.setattr(module, "run_all", interrupted)
    code, _, _ = cli("validate", "--quick", "--json", tmp_path / "new.json")
    assert code == 2 and seen == [[]] and list(tmp_path.iterdir()) == []
    old = tmp_path / "old.json"
    old.write_text("previous result", encoding="utf-8")
    code, _, _ = cli("validate", "--quick", "--json", old)
    assert code == 2 and old.read_text(encoding="utf-8") == "previous result"


def test_scenario_errors_are_one_short_line(cli, tmp_path):
    """検査で弾かれた理由は、項目と理由だけの 1 行で出す。以前は pydantic の文面そのまま（入力の値と説明ページの
    URL つきの数行。項目が多いと数万行）だった。"""
    one = tmp_path / "one.yaml"
    one.write_text("no_such_field: 1\noptions: {timestep: 10}\n", encoding="utf-8")
    code, out, err = cli("run", one)
    assert code == 2 and out == ""
    assert len(err.strip().splitlines()) == 1 and "no_such_field" in err and "options.timestep" in err
    assert "pydantic" not in err and "input_value" not in err
    many = tmp_path / "many.yaml"
    many.write_text("".join(f"unknown_{i}: 1\n" for i in range(3000)), encoding="utf-8")
    code, _, err = cli("run", many)
    assert code == 2 and len(err) < 3000 and "more)" in err
    named = tmp_path / "named.yaml"
    named.write_text("preset: " + "P" * 50_000 + "\n", encoding="utf-8")
    code, _, err = cli("export-xml", named)
    assert code == 2 and len(err) < 500


def test_validate_runs_the_full_suite_unless_quick(cli, monkeypatch, tmp_path):
    module = _validation()
    seen = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: seen.append(quick) or _fake_report(module, ["pass"]))
    code, _, _ = cli("validate")
    assert code == 0 and seen == [False]
    assert list(tmp_path.iterdir()) == [], "--json が無ければ何も書かない"


@pytest.mark.slow
def test_validate_quick_end_to_end(cli, tmp_path):
    """本物の検証スイートを --quick で通す（1〜2 分）。CLI の表示・終了コードと、保存した JSON の整合を見る。"""
    _validation()
    target = tmp_path / "validation.json"
    code, out, err = cli("validate", "--quick", "--json", target)
    assert code in (0, 1), (code, err[-500:])
    report = strict_loads(target.read_text(encoding="utf-8"))
    assert report["quick"] is True and report["results"]
    assert code == (0 if report["failed"] == 0 else 1)
    assert report["passed"] + report["failed"] + report["info"] == len(report["results"])

    lines = out.splitlines()
    for line, result in zip(lines, report["results"], strict=False):
        mark = {"pass": "[PASS]", "fail": "[FAIL]", "info": "[INFO]"}[result["status"]]
        assert line.startswith(f"{mark} {result['id']}") and result["title"] in line
    assert lines[-1] == f"{report['passed']} passed, {report['failed']} failed, {report['info']} informational"
    failed = [r["id"] for r in report["results"] if r["status"] == "fail"]
    if failed:  # 検証項目の合否そのものは検証スイート側の責任。ここでは隠さずに知らせるだけにする
        warnings.warn(f"fingersim validate --quick: 不合格の項目がある {failed}（終了コード {code}）", stacklevel=1)


# --------------------------------------------------------------------------- かつての欠陥の再発防止
# 以下は、凍結済みコアに見つけた欠陥に対して「期待する振る舞い」を書いておいたテスト。コアが直ったので通常のテストに
# 戻してある（各テストの説明が、直る前の振る舞い）。
@pytest.mark.parametrize("subcommand", ["run", "export-xml"])
def test_yaml_syntax_error_exits_with_2(cli, tmp_path, subcommand):
    """以前: 構文の壊れた YAML を渡すと yaml.YAMLError が main() の外へ漏れ、トレースバックで終わった。"""
    path = tmp_path / "broken.yaml"
    path.write_text("name: [unclosed\n", encoding="utf-8")
    code, out, err = cli(subcommand, path)
    assert code == 2, code
    assert out == "" and err.startswith("エラー:")


@pytest.mark.parametrize("duration", ["-1", "inf"])
def test_run_rejects_a_non_physical_duration(cli, duration):
    """以前: 負の --duration は黙って 0 ステップの結果を成功として返し、inf は OverflowError のトレースバックで終わった。"""
    code, out, err = cli("run", "01_bare", "--duration", duration)
    assert code == 2, code
    assert out == ""


def test_serve_rejects_a_zero_frame_rate(cli, served):
    """以前: --frame-hz 0 でもサーバは起動し、シミュレーションスレッドだけが ZeroDivisionError で落ちて
    /readyz が 503 のまま何も動かなかった。"""
    code, _, err = cli("serve", "--frame-hz", "0", "--no-record", "--scenario", "01_bare")
    assert code == 2, code
    assert served == [] and err.startswith("エラー:")


@pytest.mark.parametrize("value", ["FALSE", "no", "off", "No", "OFF"])
def test_settings_from_env_start_paused_understands_common_false_spellings(clean_env, value):
    """以前: FINGERSIM_START_PAUSED は '0'・''・'false'・'False' 以外をすべて真として扱い、'FALSE'・'no'・'off' と
    書くと、止めたつもりが一時停止状態で起動した。"""
    clean_env.setenv("FINGERSIM_START_PAUSED", value)
    assert Settings.from_env().start_paused is False


def test_run_accepts_a_zero_duration(cli):
    code, out, _ = cli("run", "01_bare", "--duration", "0")
    assert code == 0 and strict_loads(out)["steps"] == 0


@pytest.mark.parametrize("duration", ["nan", "1e12", "86400.5"])
def test_run_rejects_other_non_physical_durations(cli, duration):
    code, out, err = cli("run", "01_bare", "--duration", duration)
    assert code == 2, code
    assert out == "" and err.startswith("エラー:") and "--duration" in err


@pytest.mark.parametrize("value", ["-5", "nan", "inf", "1001"])
def test_serve_rejects_a_frame_rate_out_of_range(cli, served, clean_env, value):
    code, _, err = cli("serve", "--frame-hz", value, "--no-record", "--scenario", "01_bare")
    assert code == 2, code
    assert served == [] and err.startswith("エラー:") and "frame_hz" in err


def test_serve_rejects_a_bad_frame_rate_from_the_environment(cli, served, clean_env):
    for value in ("0", "fast"):
        clean_env.setenv("FINGERSIM_FRAME_HZ", value)
        code, _, err = cli("serve", "--no-record", "--scenario", "01_bare")
        assert code == 2 and served == [] and err.startswith("エラー:"), (value, code, err)


# --------------------------------------------------------------------------- serve: 環境変数・引数の検査・終了コード
def test_serve_takes_its_defaults_from_the_environment(cli, served, clean_env, tmp_path):
    """以前: FINGERSIM_* を読むのは create_app() を直接使う場合だけで、``fingersim serve`` は黙って無視した。"""
    clean_env.setenv("FINGERSIM_SCENARIO", "02_passive_joints")
    clean_env.setenv("FINGERSIM_RUNS_DIR", str(tmp_path / "env-runs"))
    clean_env.setenv("FINGERSIM_ALLOWED_HOSTS", "finger.lab")
    clean_env.setenv("FINGERSIM_FRAME_HZ", "25")
    clean_env.setenv("FINGERSIM_START_PAUSED", "1")
    clean_env.setenv("FINGERSIM_EXIT_ON_CRASH", "yes")
    code, _, err = cli("serve", "--host", "0.0.0.0")
    assert code == 0 and "注意" not in err, "許可ホストを環境変数で指定していれば警告しない"
    assert served[0]["app"].state.settings == Settings(
        scenario="02_passive_joints", runs_dir=str(tmp_path / "env-runs"), allowed_hosts=("finger.lab",),
        frame_hz=25.0, start_paused=True, exit_on_crash=True)

    # コマンドライン引数を指定すれば、そちらが優先
    code, _, _ = cli("serve", "--scenario", "01_bare", "--runs-dir", tmp_path / "cli-runs", "--allowed-hosts",
                     "other.lab", "--frame-hz", "40")
    assert code == 0
    assert served[1]["app"].state.settings == Settings(
        scenario="01_bare", runs_dir=str(tmp_path / "cli-runs"), allowed_hosts=("other.lab",), frame_hz=40.0,
        start_paused=True, exit_on_crash=True)
    code, _, _ = cli("serve", "--no-record")
    assert code == 0 and served[2]["app"].state.settings.runs_dir is None


@pytest.mark.parametrize("name", ["FINGERSIM_SCENARIO", "FINGERSIM_ALLOWED_HOSTS", "FINGERSIM_FRAME_HZ",
                                  "FINGERSIM_START_PAUSED", "FINGERSIM_EXIT_ON_CRASH"])
def test_empty_environment_values_mean_unset(cli, served, clean_env, name):
    """compose は、設定していない変数を空文字列で渡してくる。空は「未指定」（既定値）として扱う。"""
    clean_env.setenv(name, "")
    assert Settings.from_env() == Settings()
    code, _, _ = cli("serve")
    assert code == 0 and served[0]["app"].state.settings == Settings()


def test_settings_from_env_exit_on_crash(clean_env):
    assert Settings().exit_on_crash is False and Settings.from_env().exit_on_crash is False
    for value, expected in (("1", True), ("true", True), ("0", False), ("off", False), ("No", False)):
        clean_env.setenv("FINGERSIM_EXIT_ON_CRASH", value)
        assert Settings.from_env().exit_on_crash is expected, value


def test_serve_exit_on_crash_flag(cli, served, clean_env):
    code, _, _ = cli("serve", "--exit-on-crash", "--no-record")
    assert code == 0 and served[0]["app"].state.settings.exit_on_crash is True
    code, _, _ = cli("serve", "--no-record")
    assert code == 0 and served[1]["app"].state.settings.exit_on_crash is False


@pytest.mark.parametrize("port", ["0", "-1", "65536", "99999"])
def test_serve_rejects_a_port_out_of_range(cli, served, clean_env, port):
    """以前: 範囲外のポートは uvicorn の中の OverflowError / OSError のトレースバックで終わった。"""
    code, out, err = cli("serve", "--port", port, "--no-record")
    assert code == 2 and out == ""
    assert served == [] and err.startswith("エラー:") and "--port" in err


def test_serve_rejects_a_runs_dir_that_is_a_file(cli, served, clean_env, tmp_path):
    """以前: 記録先がファイルだと、サーバを立ち上げた後にセッションを作れず、uvicorn のトレースバックで終わった。"""
    target = tmp_path / "not_a_directory"
    target.write_text("x", encoding="utf-8")
    code, out, err = cli("serve", "--runs-dir", target)
    assert code == 2 and out == ""
    assert served == [] and err.startswith("エラー:") and "runs_dir" in err and "Traceback" not in err


@pytest.mark.parametrize("hosts", ["http://finger.lab", "finger.lab/path", "a b", "fin*ger.lab", "*lab"])
def test_serve_rejects_malformed_allowed_hosts(cli, served, clean_env, hosts):
    """以前: 書き方の誤った許可ホストもそのまま受け取り、どの要求とも一致しない（全て 400 になる）サーバが起動した。"""
    code, _, err = cli("serve", "--allowed-hosts", hosts, "--no-record")
    assert code == 2 and served == [] and err.startswith("エラー:") and "allowed host" in err


def test_serve_accepts_wildcard_host_patterns(cli, served, clean_env):
    code, _, _ = cli("serve", "--allowed-hosts", "*.lab.example, finger.lab", "--no-record")
    assert code == 0 and served[0]["app"].state.settings.allowed_hosts == ("*.lab.example", "finger.lab")
    code, _, _ = cli("serve", "--allowed-hosts", "*", "--no-record")
    assert code == 0 and served[1]["app"].state.settings.allowed_hosts == ("*",)


def test_serve_rejects_an_unknown_log_level(cli, served, clean_env):
    code, _, err = cli("serve", "--log-level", "loud")
    assert code == 2 and served == [] and "--log-level" in err


def test_serve_shows_an_ipv6_address_in_brackets(cli, served, clean_env):
    code, _, err = cli("serve", "--host", "::1", "--port", "8127", "--no-record")
    assert code == 0 and "http://[::1]:8127/" in err and "注意" not in err
    code, _, err = cli("serve", "--host", "::", "--allowed-hosts", "finger.lab", "--no-record")
    assert code == 0 and "http://127.0.0.1:8000/" in err, "全アドレスで待ち受けるときは、開ける URL を表示する"


def test_serve_exits_with_3_when_the_simulation_thread_crashed(cli, monkeypatch, clean_env):
    """サーバは終わったが、計算スレッドが異常終了していた: 0（正常終了）と区別できる終了コードを返す。"""
    def fake_run(app, **kwargs):  # サーバが動いて終わった後の状態を作る
        app.state.session = types.SimpleNamespace(crashed="RuntimeError: boom in step")

    monkeypatch.setattr(uvicorn, "run", fake_run)
    code, _, err = cli("serve", "--no-record")
    assert code == 3 and "boom in step" in err and err.splitlines()[-1].startswith("エラー:")

    monkeypatch.setattr(uvicorn, "run", lambda app, **k: setattr(app.state, "session",
                                                                 types.SimpleNamespace(crashed=None)))
    code, _, _ = cli("serve", "--no-record")
    assert code == 0


def test_serve_returns_its_own_exit_code_when_stopped_by_a_signal(cli, monkeypatch, clean_env):
    """SIGTERM（Windows では Ctrl+Break）で止めても、終了処理のあと ``serve`` の終了コードで終わる。

    uvicorn は終了処理を済ませたあと、受け取ったシグナルを「自分が入る前のハンドラ」でもう一度送る。
    以前はそれが既定の動作のままで、プロセスはそこで強制終了された（POSIX では SIGTERM による終了、
    Windows では終了コード 3。実機で、異常終了していないのに 3、異常終了の「エラー:」の行は出ない、を確かめた）。
    """
    before = signal.getsignal(signal.SIGTERM)
    crashed: list[str | None] = [None]

    def fake_run(app, **kwargs):  # uvicorn がシグナルで止まった後にすることを再現する
        app.state.session = types.SimpleNamespace(crashed=crashed[0])
        if not callable(signal.getsignal(signal.SIGTERM)) or signal.getsignal(signal.SIGTERM) is before:
            pytest.fail("serve が SIGTERM を引き受けていない（送り直されたシグナルでプロセスが強制終了される）")
        signal.raise_signal(signal.SIGTERM)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    code, _, err = cli("serve", "--no-record")
    assert code == 0 and "エラー" not in err
    assert signal.getsignal(signal.SIGTERM) is before, "終わったらハンドラを元に戻す"

    crashed[0] = "RuntimeError: boom in step"
    code, _, err = cli("serve", "--no-record", "--exit-on-crash")
    assert code == 3 and err.splitlines()[-1].startswith("エラー:")
    assert signal.getsignal(signal.SIGTERM) is before


def test_serve_does_not_swallow_a_signal_that_arrives_before_the_server_started(cli, monkeypatch, clean_env):
    """uvicorn が自分のハンドラを入れる前（起動の途中）に届いた終了要求は、握りつぶさずに終了する。"""
    before = signal.getsignal(signal.SIGTERM)

    def fake_run(app, **kwargs):  # アプリはまだ始まっていない（app.state.session が無い）
        if not callable(signal.getsignal(signal.SIGTERM)) or signal.getsignal(signal.SIGTERM) is before:
            pytest.fail("serve が SIGTERM を引き受けていない")
        signal.raise_signal(signal.SIGTERM)
        pytest.fail("起動の途中の終了要求が無視された")

    monkeypatch.setattr(uvicorn, "run", fake_run)
    code, _, _ = cli("serve", "--no-record")
    assert code == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before


def test_serve_startup_failure_is_not_reported_as_a_crashed_simulation(cli, monkeypatch, clean_env):
    """uvicorn は起動に失敗すると ``sys.exit(3)`` で終わる。3 は「計算スレッドの異常終了」なので、2 にして区別する。"""
    def bind_failed(app, **kwargs):  # アプリは始まり（セッションあり）、待ち受けに失敗して閉じた後
        app.state.session = types.SimpleNamespace(crashed=None)
        raise SystemExit(3)

    monkeypatch.setattr(uvicorn, "run", bind_failed)
    code, _, err = cli("serve", "--no-record", "--port", "8123")
    assert code == 2 and err.splitlines()[-1].startswith("エラー: http://127.0.0.1:8123/ で待ち受けを始められません")

    def app_failed(app, **kwargs):  # セッションを作れなかった（記録先に書けない など）
        raise SystemExit(3)

    monkeypatch.setattr(uvicorn, "run", app_failed)
    code, _, err = cli("serve", "--no-record")
    assert code == 2 and err.splitlines()[-1].startswith("エラー: サーバを起動できませんでした")

    def other_exit(app, **kwargs):  # uvicorn の起動失敗でない終了は、そのまま通す
        raise SystemExit(7)

    monkeypatch.setattr(uvicorn, "run", other_exit)
    code, _, _ = cli("serve", "--no-record")
    assert code == 7


def test_serve_on_a_port_in_use_exits_with_2(tmp_path):
    """実プロセス: 使用中のポートを指定すると、メッセージを出して終了コード 2 で終わる（以前は 3 = 異常終了と同じ）。"""
    import socket
    import subprocess

    with socket.socket() as blocker:
        blocker.bind(("127.0.0.1", 0))
        blocker.listen(1)
        port = blocker.getsockname()[1]
        env = {k: v for k, v in os.environ.items() if not k.startswith("FINGERSIM_")}
        done = subprocess.run(
            [sys.executable, "-m", "fingersim.cli", "serve", "--port", str(port), "--scenario", "01_bare", "--no-record"],
            cwd=tmp_path, env={**env, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=10 * DEADLINE, check=False)
    assert done.returncode == 2, done.stderr[-2000:]
    assert done.stderr.splitlines()[-1].startswith(f"エラー: http://127.0.0.1:{port}/ で待ち受けを始められません")
    assert "Traceback" not in done.stderr


# --------------------------------------------------------------------------- その他の入出力の誤り
def test_output_path_that_is_a_directory_exits_with_2(cli, tmp_path):
    """以前: FileNotFoundError 以外の OSError（権限なし、ディレクトリを指定した）はトレースバックで終わった。"""
    code, _, err = cli("export-xml", "01_bare", "-o", tmp_path)
    assert code == 2 and err.startswith("エラー:")
    code, out, err = cli("run", "01_bare", "--duration", "0.01", "--out", tmp_path)
    assert code == 2 and out == "" and err.startswith("エラー:")


def test_replay_of_a_broken_record_exits_with_2(cli, recorded_run, tmp_path):
    import shutil

    run = tmp_path / "broken"
    shutil.copytree(recorded_run, run)
    (run / "commands.jsonl").write_bytes(b'{"tick": 1, "comm\n{"tick": 2, "command": {"type": "reset"}, "ok": true}\n')
    code, out, err = cli("replay", run)
    assert code == 2 and out == ""
    assert err.startswith("エラー:") and "commands.jsonl:1" in err, "どのファイルの何行目が読めないかを示す"


def test_replay_reports_a_record_with_nothing_to_verify_as_failed(cli, recorded_run, tmp_path):
    """以前: チェックポイントが 1 つも無い記録は、何も照合していないのに ok: true・終了コード 0 だった。"""
    import shutil

    run = tmp_path / "no-checkpoints"
    shutil.copytree(recorded_run, run)
    (run / "checkpoints.jsonl").write_bytes(b"")
    code, out, _ = cli("replay", run)
    result = strict_loads(out)
    assert code == 1 and result["ok"] is False
    assert result["checkpoints"] == 0 and result["mismatches"] == [] and result["notes"]


def test_headless_commands_do_not_load_the_server(tmp_path):
    """画面なしのコマンド（run / export-xml / replay / catalog）は、サーバの依存物（fastapi / uvicorn）を読み込まない。

    以前は ``resolve_scenario`` がサーバのモジュールにあり、シナリオを読むだけで FastAPI 一式を読み込んでいた。
    """
    import subprocess

    script = (
        "import sys\n"
        "from fingersim.cli import main\n"
        "code = main(['export-xml', '01_bare', '-o', 'm.xml']) or main(['run', '01_bare', '--duration', '0.01', "
        "'--out', 'r.json']) or main(['catalog'])\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('fastapi', 'starlette', 'uvicorn') "
        "or m.startswith('fingersim.server'))\n"
        "print('RESULT', code, loaded)\n"
    )
    done = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=10 * DEADLINE, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.splitlines()[-1] == "RESULT 0 []", done.stdout[-500:]
    assert (tmp_path / "m.xml").is_file() and (tmp_path / "r.json").is_file()

# --------------------------------------------------------------------------- 変異テストで見つかった、検査の抜け
# （コードを 1 か所ずつわざと壊しても全テストが通った箇所。壊すと落ちるテストを足した）
def test_unknown_scenario_name_of_any_length_gives_a_bounded_message(cli):
    """検査のエラーでない文（存在しないシナリオ名など）も、長さを切って出す（名前が何万文字あっても 2000 文字まで）。"""
    code, out, err = cli("run", "z" * 50_000)
    assert code == 2 and out == ""
    assert err.startswith("エラー: unknown scenario: zzzz") and len(err) < 2100
    code, _, err = cli("export-xml", "z" * 50_000)
    assert code == 2 and len(err) < 2100

def test_unknown_scenario_name_that_cannot_be_encoded_is_written_as_an_escape(cli):
    """UTF-8 にできない文字（対になっていないサロゲート。POSIX では、不正なバイト列の引数がこうなる）を含む名前は、
    ``\\udcff`` の形で書く（「?」に置き換わって、どの名前だったか分からなくならないように）。"""
    code, out, err = cli("run", "bad\udcff-name")
    assert code == 2 and out == ""
    assert "unknown scenario: bad\\udcff-name" in err


# --------------------------------------------------------------------------- 独立検証で見つかった欠陥の再発防止
def test_scenario_name_with_control_characters_is_not_printed_raw(cli):
    """以前: 存在しないシナリオ名をそのまま書き戻していたので、改行や ESC（端末の色を変える）がそのまま出た。"""
    code, out, err = cli("run", "no\nsuch\x1b[31m scenario\u202e")
    assert code == 2 and out == ""
    assert len(err.strip().splitlines()) == 1 and "\x1b" not in err and "\u202e" not in err
    assert "unknown scenario: no\\x0asuch\\x1b[31m scenario\\u202e" in err


def test_scenario_files_that_cannot_be_read_get_a_plain_message(cli, tmp_path):
    """以前: 「NoneType でした」「[Errno 13] Permission denied」「'utf-8' codec can't decode byte」と、Python の
    内部の言い回しがそのまま出ていた。"""
    cases = {"empty.yaml": (b"", "空でした"), "comment.yaml": (b"# nothing\n", "空でした"), "list.yaml": (b"- edc\n", "配列でした"),
             "text.yaml": (b"just text\n", "文字列でした"), "number.yaml": (b"3.5\n", "数でした"), "flag.yaml": (b"true\n", "真偽値でした"),
             "utf16.yaml": ("name: テスト\n".encode("utf-16"), "UTF-8 で書かれていません")}
    for name, (content, message) in cases.items():
        (tmp_path / name).write_bytes(content)
        code, out, err = cli("run", tmp_path / name, "--duration", "0")
        assert code == 2 and out == "", name
        assert message in err and len(err.strip().splitlines()) == 1, (name, err)
        assert "NoneType" not in err and "codec" not in err and "Errno" not in err, (name, err)
    (tmp_path / "dir.yaml").mkdir()
    code, out, err = cli("run", tmp_path / "dir.yaml", "--duration", "0")
    assert code == 2 and out == "" and "ファイルを読めません" in err and "Errno" not in err


def test_scenario_that_mujoco_cannot_compile_is_one_line(cli, tmp_path):
    path = tmp_path / "tiny_mass.yaml"
    path.write_text("tissues: [edc]\nparam_overrides: {node_mass: 1.0e-300}\n", encoding="utf-8")
    code, out, err = cli("run", path, "--duration", "0")
    assert code == 2 and out == ""
    assert len(err.strip().splitlines()) == 1 and "MuJoCo compile failed" in err and "node_H" in err


@pytest.mark.parametrize("target", ["", "   ", "a\x00b.json"], ids=["empty", "blank", "nul"])
def test_validate_refuses_json_targets_that_are_not_file_names(cli, monkeypatch, tmp_path, target):
    """以前: --json "" は「保存しない」と読まれ（数分走って何も残らない）、NUL を含む名前は Python の文面
    （embedded null character）がそのまま出ていた。"""
    module = _validation()
    started = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: started.append(quick) or _fake_report(module, ["pass"]))
    code, out, err = cli("validate", "--quick", "--json", target)
    assert code == 2 and out == "" and err.startswith("エラー:") and "--json" in err
    assert "embedded" not in err and "\x00" not in err and len(err.strip().splitlines()) == 1
    assert started == [] and list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="コンソール装置の名前（CON）は Windows だけ")
def test_validate_refuses_a_console_device_as_json_target(cli, monkeypatch):
    module = _validation()
    started = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: started.append(quick) or _fake_report(module, ["pass"]))
    code, out, err = cli("validate", "--quick", "--json", "CON")
    assert code == 2 and out == "" and "--json の保存先に書けません" in err and "exactly one of" not in err
    assert started == []



# =========================================================================== 2 回目の変異テストで見つかった、検査の抜け
def test_scenario_file_errors_show_the_name_up_to_200_characters(tmp_path):
    """エラー文に載せるファイル名は 200 文字まで（ふつうのパスは 40 文字を超えるので、既定の 40 文字で切ると、
    どのファイルの話か分からなくなる）。それより長い名前は、199 文字 + 「…」に切る。"""
    name = "n" * 120 + ".yaml"
    (tmp_path / name).write_text("- edc\n", encoding="utf-8")  # 作業ディレクトリは tmp_path
    with pytest.raises(ValueError) as caught:
        resolve_scenario(name)
    assert str(caught.value).startswith(name + ": ") and "配列でした" in str(caught.value)
    with pytest.raises(ValueError) as caught:
        resolve_scenario("z" * 300)
    assert f"unknown scenario: {'z' * 199}…（" in str(caught.value)


def test_validate_does_not_leave_its_probe_file_when_the_run_fails(cli, monkeypatch, tmp_path):
    """--json の保存先に書けるかは、空のファイルを作って確かめる。確かめた後は消す: 検証が途中で失敗しても、
    中身の無い report.json を残さない。"""
    module = _validation()

    def failing(quick=False, **kwargs):
        assert list(tmp_path.iterdir()) == [], "検証を始める時点で、確かめるために作ったファイルが残っている"
        raise OSError("the suite could not run")

    monkeypatch.setattr(module, "run_all", failing)
    code, out, err = cli("validate", "--quick", "--json", tmp_path / "report.json")
    assert code == 2 and "the suite could not run" in err
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("target", ["", "   ", "\t"], ids=["empty", "blank", "tab"])
def test_validate_says_that_the_json_target_is_missing(cli, monkeypatch, tmp_path, target):
    """--json に空の値を渡したときは、「書けません」ではなく「保存先のファイル名を指定してください」と伝える
    （上の検査は終了コードと「--json」の語しか見ていないので、Windows では、空の名前を開こうとして失敗した場合の
    文面でも通る。POSIX では空白だけの名前のファイルが作れてしまうので、開く前に断る必要がある）。"""
    module = _validation()
    started = []
    monkeypatch.setattr(module, "run_all", lambda quick=False, **k: started.append(quick) or _fake_report(module, ["pass"]))
    code, out, err = cli("validate", "--quick", "--json", target)
    assert code == 2 and out == "" and started == []
    assert err.strip() == "エラー: --json には保存先のファイル名を指定してください"
    assert list(tmp_path.iterdir()) == []
