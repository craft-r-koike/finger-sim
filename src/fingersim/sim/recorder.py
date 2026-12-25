"""実行記録（run ディレクトリ）と再生による再現性検証。

1 回のセッション = 1 つの run ディレクトリ::

    runs/20261224-101500-full-1a2b3c/
        manifest.json      実行環境と版（fingersim / mujoco / numpy / python / OS）、モデルのハッシュ
        scenario.yaml      開始時のシナリオ（これとコマンド列で結果が一意に決まる）
        model.xml          開始時の MuJoCo モデル（MJCF）。他のツールでそのまま開ける
        commands.jsonl     適用したコマンドと、その時点の通算ステップ数（tick）
        events.jsonl       エンジン・セッションのイベント（張り付け、停止、経路の飛び、…）
        checkpoints.jsonl  一定 tick ごと、および記録を閉じる時点の積分状態の SHA-256（再生時の照合用）
        trajectory.jsonl   関節角・張力などの時系列（記録を開始している間だけ）

再現性の根拠: エンジンは (シナリオ, コマンド列とその適用 tick) の純関数なので、
同じ版の MuJoCo・同じ CPU アーキテクチャで再生すれば積分状態はビット単位で一致する。
:func:`replay` はそれを実際に確かめる。

同じ tick の中での順序
    周期チェックポイントは tick がちょうど ``checkpoint_interval`` の倍数になった瞬間、つまりその tick で
    適用されるコマンドより **前** に取る。記録を閉じるときの最終チェックポイント（``"final": true``）は、
    それまでに適用した全コマンドより **後** に取る（最後の周期チェックポイントが既にその状態を指していれば、
    行は足さずにその行へ ``"final": true`` を付ける。正常に閉じた記録の最後の行は必ず final で、その後に
    コマンドは無い）。どちらの場合も、各チェックポイントの行はそれまでに
    適用済みのコマンド数 ``commands`` を持つので、再生は「コマンドを ``commands`` 個適用した後で照合する」
    だけでよく、同じ tick の前後関係を推測しない（``commands`` の無い旧形式は、周期チェックポイントの
    約束どおり「チェックポイントが先」として読む）。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .. import __version__
from ..model.scenario import Scenario
from ..model.text import brief
from .engine import CommandError, Engine, EngineConfig

log = logging.getLogger("fingersim.recorder")

#: 記録形式の版。2: チェックポイントの行に ``commands``（適用済みコマンド数）と最終チェックポイント
#: （``final``）が加わり、manifest の engine_config が EngineConfig の全項目になった。1 も再生できる。
RUN_FORMAT = 2
DEFAULT_CHECKPOINT_INTERVAL = 10_000  # tick


def state_digest(engine: Engine) -> str:
    """積分状態（qpos, qvel, 時刻, warmstart など）とエポックの SHA-256。"""
    h = hashlib.sha256()
    h.update(engine.epoch.to_bytes(8, "little"))
    h.update(engine.state_vector().tobytes())
    return h.hexdigest()


def scenario_digest(scenario: Scenario) -> str:
    """シナリオの SHA-256（manifest の scenario_sha256）。

    UTF-8 にできない文字（対になっていないサロゲート）を含むシナリオは ValueError になる
    （scenario.yaml にも書けないので、記録の対象にできない。SimSession が受け取る前に断っている）。
    """
    return hashlib.sha256(scenario.model_dump_json().encode("utf-8")).hexdigest()


def _platform(query) -> str:
    try:  # Windows では WMI の問い合わせが高負荷時に失敗することがある。環境の採取で記録・再生を止めない
        return str(query())
    except Exception:
        return "unknown"


def _code_digest() -> str:
    """結果を決めるソースコード（model/ の全部と、sim/ の engine.py・diagnostics.py）の SHA-256。読めなければ unknown。

    版の番号（fingersim.__version__）は、開発中はコードを書き換えても変わらない。記録した後に積分の手順が変わったか
    どうかを、再生のときに言えるようにする。改行コードの違い（CRLF / LF）は無視する。
    """
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    try:
        for path in [*sorted((root / "model").glob("*.py")), root / "sim" / "engine.py", root / "sim" / "diagnostics.py"]:
            digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    except OSError:
        return "unknown"
    return digest.hexdigest()


#: このプロセスが読み込んだコードの指紋（読み込んだ時点のもの。動かしている間にファイルを書き換えても変わらない）
CODE_SHA256 = _code_digest()


def environment_info() -> dict[str, str]:
    return {
        "fingersim": __version__,
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "platform": _platform(platform.platform),
        "machine": _platform(platform.machine),
    }


def _slug(text: str) -> str:
    keep = "".join(c if (c.isascii() and c.isalnum()) or c in "-_" else "-" for c in text.lower())
    return keep.strip("-")[:32] or "run"


def _json_safe(obj: Any) -> Any:
    """非有限の浮動小数点数を None に置き換える（厳密な JSON にするため）。"""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def json_line(obj: Any) -> str:
    """1 行の厳密な JSON（NaN / Infinity 無し）で、UTF-8 に必ず符号化できる文字列を返す。

    非有限値は null にする。対になっていないサロゲート（JSON の ``"\\ud800"`` から入り得る）は UTF-8 に
    できないので、その行だけ ASCII エスケープで書く（読み戻すと元と同じ文字列になる）。
    """
    try:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:  # 非有限値（循環参照などはここで再び ValueError になり、呼び出し側へ伝わる）
        obj = _json_safe(obj)
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return text


class RunRecorder:
    """run ディレクトリへの追記専用ライタ。シミュレーションスレッドからのみ呼ぶ。"""

    def __init__(self, base_dir: str | Path, engine: Engine, *, checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL,
                 engine_config: EngineConfig | None = None):
        scenario = engine.scenario
        digest = scenario_digest(scenario)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.checkpoint_interval = int(checkpoint_interval)
        if self.checkpoint_interval < 1:
            raise ValueError(f"checkpoint_interval must be at least 1 (got {checkpoint_interval!r})")
        base = f"{stamp}-{_slug(scenario.name)}-{digest[:6]}"
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 1000):  # 同じ秒に同じシナリオで始めた記録は -2, -3, … を付けて分ける
            self.run_id = base if attempt == 1 else f"{base}-{attempt}"
            self.dir = Path(base_dir) / self.run_id
            try:
                self.dir.mkdir(exist_ok=False)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"could not create a unique run directory under {base_dir} ({base})")
        cfg = engine_config or engine.config
        manifest = {
            "format": RUN_FORMAT,
            "run_id": self.run_id,
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": environment_info(),
            "code_sha256": CODE_SHA256,
            "scenario_sha256": digest,
            "model_hash": engine.built.model_hash,
            "checkpoint_interval": self.checkpoint_interval,
            # 再生に必要なエンジン設定は全部残す（relax_nodes などを落とすと再生側が既定値で走ってしまう）
            "engine_config": dataclasses.asdict(cfg),
        }
        try:
            manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)
            manifest_text.encode("utf-8")
        except UnicodeEncodeError:
            manifest_text = json.dumps(manifest, ensure_ascii=True, indent=2)
        (self.dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
        (self.dir / "scenario.yaml").write_text(scenario.to_yaml(), encoding="utf-8")
        (self.dir / "model.xml").write_text(engine.built.xml, encoding="utf-8")
        self._commands = open(self.dir / "commands.jsonl", "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        self._checkpoints = open(self.dir / "checkpoints.jsonl", "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        self._trajectory = None
        self.trajectory_rows = 0
        self.commands_ok = 0  # 適用済み（ok）として書いたコマンドの数。チェックポイントの順序の基準
        self._last_checkpoint: tuple[int, int] | None = None  # 最後に書いたチェックポイントの (tick, commands)
        self.closed = False

    # ------------------------------------------------------------------ 追記
    @staticmethod
    def _write(fh, obj: dict[str, Any]) -> None:
        fh.write(json_line(obj))
        fh.write("\n")

    def command(self, tick: int, command: Any, ok: bool, error: str | None = None) -> None:
        row: dict[str, Any] = {"tick": tick, "command": command, "ok": ok}
        if error:
            row["error"] = error
        self._write(self._commands, row)
        self._commands.flush()
        if ok:
            self.commands_ok += 1

    def events(self, tick: int, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        for ev in events:
            self._write(self._events, {"tick": tick, **ev})
        self._events.flush()

    def checkpoint(self, tick: int, engine: Engine, *, final: bool = False) -> None:
        """現在の積分状態のハッシュを書く。``commands`` はこの時点までに適用済みのコマンド数。"""
        row: dict[str, Any] = {"tick": tick, "epoch": engine.epoch, "step": engine.step_count,
                               "time": engine.time, "sha256": state_digest(engine), "commands": self.commands_ok}
        if final:
            row["final"] = True
        self._write(self._checkpoints, row)
        self._checkpoints.flush()
        self._last_checkpoint = (tick, self.commands_ok)

    # ------------------------------------------------------------------ 時系列
    @property
    def trajectory_active(self) -> bool:
        return self._trajectory is not None

    def start_trajectory(self) -> None:
        if self._trajectory is None:
            self._trajectory = open(self.dir / "trajectory.jsonl", "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def stop_trajectory(self) -> None:
        if self._trajectory is not None:
            self._trajectory.close()
            self._trajectory = None

    def trajectory(self, tick: int, frame: dict[str, Any]) -> None:
        if self._trajectory is None:
            return
        row = {
            "tick": tick, "epoch": frame["epoch"], "time": frame["time"],
            "deg": {j: v["deg"] for j, v in frame["joints"].items()},
            "deg_s": {j: v["deg_s"] for j, v in frame["joints"].items()},
            "node_mm": {n: v["x_mm"] for n, v in frame["nodes"].items()},
            "tension": {s: v["tension"] for s, v in frame["strings"].items()},
            "muscle": frame["muscles"],
            "energy_residual": frame["energy"]["residual"],
        }
        self._write(self._trajectory, row)
        self._trajectory.flush()  # status の trajectory_rows とファイルの行数を一致させる
        self.trajectory_rows += 1

    def close(self, tick: int | None = None, engine: Engine | None = None) -> None:
        """記録を閉じる。``tick`` と ``engine`` を渡すと、最終状態のチェックポイントを書いてから閉じる。

        最終チェックポイントが無いと、最後の周期チェックポイントより後に適用したコマンドは再生で
        何とも照合されない。最後に書いたチェックポイントが既に同じ状態（同じ tick・同じコマンド数）を
        指している場合は行を重ねず、その行に ``"final": true`` を足す（行数は変えない）。どちらの場合も
        「正常に閉じた記録の最後の行は final」になるので、再生はその後に足されたコマンドを検出できる。
        異常終了のときはエンジンの状態を信用できないので渡さないこと。
        """
        if self.closed:
            return
        mark_last = False
        try:
            if tick is not None and engine is not None:
                if self._last_checkpoint != (tick, self.commands_ok):
                    self.checkpoint(tick, engine, final=True)
                else:
                    mark_last = True
        finally:
            self.closed = True
            self.stop_trajectory()
            for fh in (self._commands, self._events, self._checkpoints):
                fh.close()
        if mark_last:
            self._mark_last_checkpoint_final()

    def _mark_last_checkpoint_final(self) -> None:
        """checkpoints.jsonl の最後の行（周期チェックポイント）の末尾に ``"final": true`` を足す。

        行の途中は書き換えない: 末尾の ``}\\n`` を ``,"final":true}\\n`` に置き換えるだけ（1 回の短い書き込み）。
        ここで失敗しても記録は「正常に閉じた印が無いだけ」の有効な記録のままなので、例外にはしない。
        """
        try:
            with open(self.dir / "checkpoints.jsonl", "r+b") as f:
                f.seek(-2, 2)
                if f.read(2) == b"}\n":
                    f.seek(-2, 2)
                    f.write(b',"final":true}\n')
        except OSError:
            log.exception("could not mark the last checkpoint as final")


# ------------------------------------------------------------------------- 再生
@dataclass
class ReplayResult:
    """再生の結果。

    ``ok`` は「照合したチェックポイントが 1 つ以上あり、不一致が 1 つも無い」。何も照合できなかった記録
    （チェックポイントが 0 個）は ok にしない。``verified_tick`` は一致を確認できた最後のチェックポイントの
    tick、``unverified_commands`` はそれより後に適用され、どのチェックポイントにも覆われていないコマンドの数
    （正常に閉じた記録では最終チェックポイントがあるので 0）。
    """

    run_dir: str
    ok: bool
    ticks: int = 0
    commands: int = 0
    checkpoints: int = 0
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    verified_tick: int = 0
    unverified_commands: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"run_dir": self.run_dir, "ok": self.ok, "ticks": self.ticks, "commands": self.commands,
                "checkpoints": self.checkpoints, "mismatches": self.mismatches, "notes": self.notes,
                "verified_tick": self.verified_tick, "unverified_commands": self.unverified_commands}


def _read_jsonl(path: Path, notes: list[str] | None = None) -> list[dict[str, Any]]:
    """JSON Lines を読む。各行は整数の ``tick`` を持つオブジェクトでなければならない。

    書き込みの途中でプロセスが落ちると、最後の行だけが途中で切れることがある。その 1 行は捨てて
    ``notes`` に残す（そこまでの記録は使える）。それ以外の壊れた行は、場所を示して ValueError にする。
    """
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    complete = lines[-1] == ""  # 正常に書かれたファイルは改行で終わる
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, RecursionError) as e:
            if i == last and not complete:
                if notes is not None:
                    notes.append(f"{path.name} の最後の行（{i + 1} 行目）は途中で切れているので無視しました"
                                 "（記録中にプロセスが止まった可能性があります）。")
                break
            raise ValueError(f"{path.name}:{i + 1}: JSON として読めません（{type(e).__name__}）") from None
        if not isinstance(row, dict) or not isinstance(row.get("tick"), int) or isinstance(row.get("tick"), bool) \
                or row["tick"] < 0:
            raise ValueError(f"{path.name}:{i + 1}: 0 以上の整数の tick を持つオブジェクトではありません")
        rows.append(row)
    return rows


def _read_manifest(run: Path) -> dict[str, Any]:
    try:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    except (ValueError, RecursionError) as e:
        raise ValueError(f"manifest.json: JSON として読めません（{type(e).__name__}）") from None
    if not isinstance(manifest, dict):
        raise ValueError("manifest.json: オブジェクトではありません")
    return manifest


def _engine_config(manifest: dict[str, Any]) -> EngineConfig:
    recorded = manifest.get("engine_config")
    if not isinstance(recorded, dict):
        return EngineConfig()
    values: dict[str, Any] = {}
    for f in dataclasses.fields(EngineConfig):  # 知らない項目は無視し、無い項目は既定値にする（旧形式は 2 項目だけ）
        if f.name not in recorded:
            continue
        value, default = recorded[f.name], f.default
        if isinstance(default, bool):
            good = isinstance(value, bool)
        elif isinstance(default, int):
            good = isinstance(value, int) and not isinstance(value, bool)
        elif isinstance(default, float):
            good = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        else:
            good = True
        if not good:
            raise ValueError(f"manifest.json: engine_config.{f.name} の値が不正です（{value!r}）")
        values[f.name] = float(value) if isinstance(default, float) else value
    return EngineConfig(**values)


def replay(run_dir: str | Path, *, max_mismatches: int = 5) -> ReplayResult:
    """記録されたシナリオとコマンド列を再実行し、チェックポイントのハッシュを照合する。"""
    run = Path(run_dir)
    manifest = _read_manifest(run)
    result = ReplayResult(run_dir=str(run), ok=True)
    env = environment_info()
    recorded_env = manifest.get("environment")
    if not isinstance(recorded_env, dict):
        recorded_env = {}
    for key in ("fingersim", "mujoco", "machine"):
        if recorded_env.get(key) != env[key]:
            result.notes.append(
                f"{key} が記録時と異なります（記録 {recorded_env.get(key)} / 現在 {env[key]}）。"
                "ビット単位の一致は同じ版・同じアーキテクチャでのみ保証されます。"
            )
    recorded_code = manifest.get("code_sha256")
    if recorded_code == "unknown" or CODE_SHA256 == "unknown":
        recorded_code = None  # どちらかでソースを読めなかった（比べられない）。指紋の無い記録と同じに扱う
    if isinstance(recorded_code, str) and recorded_code != CODE_SHA256:
        result.notes.append(
            f"シミュレータのコードが記録時と異なります（記録 {brief(recorded_code, 12)} / 現在 {CODE_SHA256[:11]}…）。"
            "積分の手順が変わっていれば、状態は一致しません。"
        )
    version = manifest.get("format")
    if isinstance(version, int) and version > RUN_FORMAT:
        result.notes.append(f"記録形式 {version} はこの版（{RUN_FORMAT} まで対応）より新しいものです。")

    scenario = Scenario.from_yaml(run / "scenario.yaml")
    # scenario.yaml が記録時のものかを先に確かめる（チェックポイントが 1 つも無い記録でも改変を検出できる）
    recorded_digest, digest = manifest.get("scenario_sha256"), scenario_digest(scenario)
    if recorded_digest is None:
        result.notes.append("manifest に scenario_sha256 が無いので、scenario.yaml が記録時のものかは確かめていません。")
    elif recorded_digest != digest:
        result.ok = False
        result.mismatches.append({"tick": 0, "reason": "scenario.yaml does not match the manifest (scenario_sha256)",
                                  "expected": recorded_digest, "actual": digest})
    engine = Engine(scenario, _engine_config(manifest))
    if engine.built.model_hash != manifest.get("model_hash"):
        result.notes.append("モデルのハッシュが記録時と一致しません（モデル定義かパラメータが変わっています）。")

    commands = [row for row in _read_jsonl(run / "commands.jsonl", result.notes) if row.get("ok")]
    checkpoints = _read_jsonl(run / "checkpoints.jsonl", result.notes)

    def timeline():
        """(種別, 行) を記録どおりの順に出す。各チェックポイントは「コマンドを commands 個適用した後」に照合する。

        記録の食い違い（コマンドを消した・足した、行を入れ替えた）は、出会った位置で ("problem", …) として出す。
        """
        applied = 0
        for row in checkpoints:
            at, before = row["tick"], row.get("commands")
            if before is None:  # 旧形式（周期チェックポイントのみ）: 同じ tick のコマンドより先に取られている
                before = applied
                while before < len(commands) and commands[before]["tick"] < at:
                    before += 1
            if not isinstance(before, int) or isinstance(before, bool) or not (applied <= before <= len(commands)):
                yield "problem", {"tick": at, "reason": (
                    f"the checkpoint at tick {at} follows {before!r} applied commands, but the command log has "
                    f"{len(commands)} (applied so far: {applied})")}
                return
            for command in commands[applied:before]:
                if command["tick"] > at:
                    yield "problem", {"tick": at, "reason": (
                        f"the checkpoint at tick {at} follows {before} applied commands, but command "
                        f"{applied + 1} of the log is recorded at tick {command['tick']} "
                        "(the command log does not match the checkpoints)")}
                    return
                yield "command", command
                applied += 1
            yield "checkpoint", row
        closed_at = checkpoints[-1]["tick"] if checkpoints and checkpoints[-1].get("final") else None
        for command in commands[applied:]:  # どのチェックポイントにも覆われていないコマンド
            if closed_at is not None:  # 最終チェックポイントは記録を閉じるときに書く。その後にコマンドは無いはず
                yield "problem", {"tick": command["tick"], "reason": (
                    f"command {applied + 1} of the log (tick {command['tick']}) is recorded after the final "
                    f"checkpoint (tick {closed_at}, {applied} applied commands)")}
                return
            yield "tail", command

    tick = 0
    completed = True
    tail: list[dict[str, Any]] = []
    for kind, row in timeline():
        at = row["tick"]
        if kind == "problem" or at < tick:  # tick は戻らない。戻っているなら記録が壊れている（か書き換えられている）
            result.ok = False
            result.mismatches.append(row if kind == "problem" else
                                     {"tick": at, "reason": f"record is out of order (tick {at} after tick {tick})"})
            completed = False
            break
        while tick < at:
            done = engine.step(at - tick)
            tick += done
            if done == 0:  # 停止（発散）中は tick が進まない。記録側も同じはずなので、ずれは不一致として扱う
                result.ok = False
                result.mismatches.append({"tick": at, "reason": f"engine halted at tick {tick} ({engine.halted})"})
                result.ticks = tick
                return result
        if kind == "checkpoint":
            result.checkpoints += 1
            digest = state_digest(engine)
            if digest != row.get("sha256"):
                result.ok = False
                result.mismatches.append({"tick": at, "expected": row.get("sha256"), "actual": digest})
                if len(result.mismatches) >= max_mismatches:
                    completed = False
                    break
            elif result.ok:
                result.verified_tick = at
        else:
            if kind == "tail":
                tail.append(row)
            try:
                engine.apply(row.get("command"))
            except CommandError as e:
                result.ok = False
                result.mismatches.append({"tick": at, "reason": f"command rejected on replay: {e}"})
            result.commands += 1
    result.ticks = tick
    if not checkpoints:
        # 何も照合していないのに ok と報告しない（旧形式の短い記録や、チェックポイントを失った記録）
        result.ok = False
        result.notes.append("チェックポイントが 1 つも無いので、何も照合できませんでした（一致したとは言えません）。")
    if result.mismatches and not isinstance(recorded_code, str):
        result.notes.append(
            "コードの指紋（code_sha256）を比べられません（指紋の無い古い記録か、ソースを読めない環境）。記録の後で"
            "シミュレータのコードが変わっていれば、版の番号が同じでも状態は一致しません。"
        )
    if completed and tail:
        result.unverified_commands = len(tail)
        result.notes.append(
            f"最後のチェックポイントより後のコマンド {len(tail)} 個（tick {tail[0]['tick']} 以降）は、"
            "照合するチェックポイントが無いため未検証です（記録が正常に閉じられていません）。"
        )
    return result
