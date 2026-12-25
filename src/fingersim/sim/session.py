"""セッション: エンジンを専用スレッドで実時間駆動し、外の世界（サーバ）との受け渡しを担う。

接続の約束（docs/architecture.md の「スレッド境界」）
    * エンジンに触れるのはシミュレーションスレッドだけ。外部からは次の 3 つの口しか無い。
        - :meth:`SimSession.submit`      コマンドを投入（キュー経由、ステップ境界で適用、結果は Future）
        - :meth:`SimSession.latest`      最新フレーム（常に 1 つだけ保持。古いフレームは捨てる）
        - :meth:`SimSession.events_since` イベント（通し番号付き、順序保証、取りこぼしは検出可能）
    * 物理時間は固定刻み。壁時計との同期はアキュムレータ方式で、処理が追いつかない場合は
      「遅れて進む」（刻み幅を変えたりステップを飛ばしたりはしない）。実時間比は常に報告する。
    * 一時停止・速度変更・記録の開始停止は物理に影響しない（=再現性に関係しない）制御コマンド。
      物理を変えるコマンドは適用時の通算ステップ数（tick）とともに記録され、再生できる。
    * コマンドは受け付けた順に適用する。``step`` は区切りで、n ステップ進め終わるまで後続のコマンドは
      キューで待つ（スクリプトで「n ステップ進めてから X」と送れば、X は必ず n ステップ後に適用される）。
      例外は ``pause`` だけで、キューの先頭に来た pause は進行中のコマ送りの残りを打ち切る。
    * クライアントが何を送っても計算スレッドは落とさない。不正なコマンドはそのコマンドだけを失敗させる。
      スレッドが終わるとき（停止・異常終了）は、待っているコマンドを必ず失敗として返す。
    * 外へ出す JSON（フレーム・シーン・イベント）は厳密な JSON（NaN / Infinity 無し、UTF-8 にできる文字のみ）。
"""

from __future__ import annotations

import json
import logging
import math
import queue
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..model.scenario import Scenario, parse_scenario_text
from ..model.text import brief, validation_summary
from ..scenarios import load_scenario
from .engine import CommandError, Engine, EngineConfig
from .recorder import DEFAULT_CHECKPOINT_INTERVAL, RunRecorder

log = logging.getLogger("fingersim.session")

#: セッション自身が処理する制御コマンド（物理に影響しない）
CONTROL_COMMANDS = ("pause", "resume", "step", "set_speed", "start_recording", "stop_recording")
#: クライアントへ返す・記録するエラー文の長さの上限（入力をそのまま含むメッセージを際限なく返さない）
ERROR_TEXT_MAX = 2000


@dataclass
class SessionConfig:
    frame_hz: float = 60.0  # フレーム配信の上限 [Hz]
    max_lag: float = 0.05  # 壁時計に対して溜め込める物理時間の上限 [s]（超過分は捨てて「遅れ」として報告）
    slice_wall: float = 0.008  # 1 回のループで計算に使う壁時計の上限 [s]（コマンド応答の遅延上限）
    chunk_sim: float = 0.002  # 時計を確認する間隔（物理時間）[s]
    event_buffer: int = 5000  # 保持するイベント数
    command_queue: int = 1000  # 未処理コマンドの上限
    trajectory_hz: float = 100.0  # 時系列記録の周期 [Hz]（物理時間基準）
    checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
    start_paused: bool = False

    def validate(self) -> None:
        """値の範囲を確かめる（0 や非有限の周期は計算スレッドを壊す）。問題があれば ValueError。"""
        for name, upper in (("frame_hz", 1000.0), ("trajectory_hz", 1.0e6), ("slice_wall", 10.0), ("chunk_sim", 10.0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
                    or not (0.0 < value <= upper):
                raise ValueError(f"{name} must be a finite number within (0, {upper:g}] (got {value!r})")
        if isinstance(self.max_lag, bool) or not isinstance(self.max_lag, (int, float)) \
                or not math.isfinite(self.max_lag) or self.max_lag < 0.0:
            raise ValueError(f"max_lag must be a finite number >= 0 (got {self.max_lag!r})")
        for name in ("event_buffer", "command_queue", "checkpoint_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer (got {value!r})")


def resolve_scenario(ref: str) -> Scenario:
    """同梱シナリオ id、または YAML ファイルのパスからシナリオを得る。読めなければ ValueError。

    サーバ（起動時のシナリオ）と、画面なしのコマンド（run / export-xml / studio）の両方が使う。
    """
    shown = brief(ref, 200)  # エラー文に載せる名前（制御文字は書き換え、長さを切る）
    path = Path(ref)
    if path.suffix.lower() in (".yaml", ".yml") and path.exists():
        try:
            with open(path, encoding="utf-8") as f:
                data = parse_scenario_text(f.read())  # 同じキーの重複も、ここで弾く
        except UnicodeDecodeError:
            raise ValueError(f"{shown}: UTF-8 で書かれていません（シナリオは UTF-8 で保存してください）") from None
        except OSError as e:  # フォルダを指している、読み取りを許されていない など
            raise ValueError(f"{shown}: ファイルを読めません（{e.strerror or type(e).__name__}）") from None
        except ValueError as e:
            raise ValueError(f"{shown}: YAML として読めません（{e}）") from None
        if not isinstance(data, dict):
            # 空のファイルや配列を「空のシナリオ」として黙って受け取らない
            kind = {type(None): "空", list: "配列", str: "文字列", bool: "真偽値", int: "数", float: "数"}.get(type(data), "別の種類の値")
            raise ValueError(f"{shown}: シナリオはマッピング（キー: 値）で書いてください（{kind}でした）")
        try:
            scenario = Scenario.model_validate(data)
            _check_scenario(scenario)
        except ValueError as e:  # 検査で弾かれた理由は、入力の値を写さずに 1 行にまとめる
            raise ValueError(f"{shown}: {validation_summary(e)}") from None
        return scenario
    try:
        return load_scenario(ref)
    except KeyError:
        raise ValueError(f"unknown scenario: {shown}（同梱 id か .yaml ファイルのパスを指定してください）") from None


def _check_scenario(scenario: Scenario) -> None:
    """シナリオが JSON / YAML として書き出せるかを確かめる。できなければ ValueError。

    YAML の ``"\\ud800"`` のような書き方で、UTF-8 にできない文字（対になっていないサロゲート）が名前などに
    入り得る。そのままでは記録（scenario.yaml、ハッシュ）にも配信にも使えないので、受け取る前に断る。
    """
    try:
        scenario.model_dump_json()
    except ValueError as e:
        raise ValueError(
            f"scenario contains text that cannot be written as UTF-8 JSON ({type(e).__name__})") from None


class SessionBusy(RuntimeError):
    """コマンドキューが満杯。"""


class RecordingError(RuntimeError):
    """適用済みのコマンドを実行記録に書けなかった（このまま続けると、記録が再生できないものになる）。"""


class SimSession:
    def __init__(self, scenario: Scenario, *, config: SessionConfig | None = None,
                 engine_config: EngineConfig | None = None, runs_dir: str | Path | None = None):
        self.config = config or SessionConfig()
        self.config.validate()
        _check_scenario(scenario)
        self._engine_config = engine_config or EngineConfig()
        self._runs_dir = Path(runs_dir) if runs_dir else None
        self._engine = Engine(scenario, self._engine_config)
        self._recorder: RunRecorder | None = None
        if self._runs_dir is not None:
            self._recorder = RunRecorder(self._runs_dir, self._engine,
                                         checkpoint_interval=self.config.checkpoint_interval)

        self._commands: queue.Queue[tuple[dict[str, Any], Future]] = queue.Queue(self.config.command_queue)
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=self.config.event_buffer)
        self._event_seq = 0
        self._frame_seq = 0
        self._frame: dict[str, Any] = {}
        self._frame_json = "{}"
        self._scene: dict[str, Any] = {}
        self._scene_json = "{}"
        self._scene_epoch = -1
        self._scene_scenario: Scenario | None = None  # シーンを作ったときのシナリオ（差し替わったら作り直す）
        # 新しいフレーム・イベントが出たことを知らせる相手（配信側）。計算スレッドから呼ぶ
        self._listeners: tuple[Callable[[], None], ...] = ()

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._finished = threading.Event()  # 計算スレッドの後始末が済んだ（以後、コマンドは誰も処理しない）
        #: 異常終了の要約（例外の最終行）。None なら正常。API で見せるのはこれだけにする
        self.crashed: str | None = None
        #: 異常終了のトレースバック全文（ログ・デバッグ用。クライアントには出さない）
        self.crash_traceback: str | None = None

        # 進行制御（シミュレーションスレッドのみが書く）
        self.paused = self.config.start_paused
        self.speed = 1.0
        self.tick = 0  # 通算の実行ステップ数（リセットでも戻らない）。コマンド記録の時刻基準
        self._pending_steps = 0
        self._budget = 0.0
        # 時系列は tick の格子（_trajectory_anchor + k * _trajectory_every）に載せる。進め方の区切りによらない
        self._trajectory_anchor = 0
        self._trajectory_every = 1
        self._trajectory_dt: float | None = None

        # 統計（builds は 'built' / 'rebuilt' / 'reset' イベントの数。初期構築の 'built' で 1 になる）
        self.stats = {"commands_ok": 0, "commands_error": 0, "frames": 0, "overruns": 0, "builds": 0,
                      "events": 0, "lag_dropped": 0.0}
        self._rtf = 0.0
        self._step_rate = 0.0
        self._load = 0.0
        self._collect_events()  # 初期構築の 'built' を、開始前・一時停止中でも見えるようにする
        self._publish(force_scene=True)

    # ================================================================== 外部向け（スレッド安全）
    def start(self) -> None:
        if self._thread is not None or self._stop.is_set():  # 二重に起動しない。stop() の後は再開しない
            return
        self._thread = threading.Thread(target=self._run, name="fingersim-sim", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> bool:
        """計算スレッドを止め、実行記録を閉じる。時間内に止まれば True。

        時間切れ（False）のとき、スレッドはまだエンジンと記録を使っている。ここで記録を閉じると
        スレッドが「閉じたファイルへの書き込み」で落ちて直前のチェックポイントを失うので、閉じるのは
        スレッド自身に任せる（終わるときに必ず閉じる）。もう一度呼べば続きを待てる。
        """
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is None:
            if not self._finished.is_set():  # 一度も start() していない: 後始末をここで行う
                self._finish(clean=True)
            return True
        thread.join(timeout)
        if thread.is_alive():
            log.warning("simulation thread did not stop within %.1f s; it closes the run when it ends", timeout)
            return False
        self._thread = None
        return True

    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and self.crashed is None

    def submit_async(self, command: dict[str, Any]) -> Future:
        """コマンドを投入する。次のステップ境界で適用され、結果（dict）が Future に入る。"""
        fut: Future = Future()
        if self.crashed is not None:
            fut.set_exception(RuntimeError(f"simulation thread crashed: {self.crashed}"))
            return fut
        if self._stop.is_set():  # 止めた後に投入しても誰も処理しない。待たせずに失敗させる
            fut.set_exception(RuntimeError("simulation is stopped"))
            return fut
        try:
            self._commands.put_nowait((command, fut))
        except queue.Full:
            # 取り消し済みのコマンドが席を塞いでいるだけなら、空けてもう一度入れる
            placed = False
            if self._drop_cancelled():
                try:
                    self._commands.put_nowait((command, fut))
                    placed = True
                except queue.Full:
                    pass
            if not placed:
                fut.set_exception(SessionBusy("command queue is full"))
                return fut
        self._wake.set()
        if self._finished.is_set():  # 投入と同時にスレッドが終わった: 取り残さないよう、ここで失敗させる
            self._fail_pending()
        return fut

    def submit(self, command: dict[str, Any], timeout: float = 10.0) -> dict[str, Any]:
        return self.submit_async(command).result(timeout)

    def latest(self) -> tuple[int, dict[str, Any], str]:
        """(通し番号, フレーム, JSON 文字列)。"""
        with self._lock:
            return self._frame_seq, self._frame, self._frame_json

    def scene(self) -> tuple[int, dict[str, Any], str]:
        """(エポック, シーン, JSON 文字列)。モデルを作り直すたびにエポックが進む。"""
        with self._lock:
            return self._scene_epoch, self._scene, self._scene_json

    def events_since(self, seq: int) -> tuple[int, list[dict[str, Any]]]:
        """通し番号が ``seq`` より大きいイベントと、最新の通し番号を返す。"""
        with self._lock:
            if not self._events or self._events[-1]["seq"] <= seq:
                return self._event_seq, []
            return self._event_seq, [e for e in self._events if e["seq"] > seq]

    def subscribe(self, callback: Callable[[], None]) -> Callable[[], None]:
        """新しいフレームかイベントが出るたびに呼ぶコールバックを登録する。戻り値を呼ぶと解除する。

        コールバックは計算スレッドから呼ばれる。すぐ戻ること（例: ``loop.call_soon_threadsafe``）。
        配信側が短い周期でポーリングしなくて済むようにするための仕組み: Windows の Python 3.12 では
        イベントループの時計の分解能が 15.6 ms で、それより短い sleep を繰り返すタスクが 2 つあると
        互いを起こし合ってループが空回りし、GIL を奪われた計算スレッドが実時間の 1/20 まで落ちる。
        """
        with self._lock:
            self._listeners = (*self._listeners, callback)

        def unsubscribe() -> None:
            with self._lock:
                self._listeners = tuple(cb for cb in self._listeners if cb is not callback)

        return unsubscribe

    def _notify(self) -> None:
        for callback in self._listeners:  # タプルを差し替える方式なので、ロック無しで読める
            try:
                callback()
            except Exception:  # 配信側の失敗で計算スレッドを止めない
                log.exception("frame listener failed")

    def view(self) -> tuple[int, str, int, str]:
        """(エポック, シーン JSON, フレーム通し番号, フレーム JSON) を同一時点のものとして返す。"""
        with self._lock:
            return self._scene_epoch, self._scene_json, self._frame_seq, self._frame_json

    def model_xml(self) -> str:
        return self._engine.built.xml  # built は作り直しのたびに丸ごと差し替わるので参照読みで安全

    def scenario(self) -> Scenario:
        return self._engine.scenario

    def status(self) -> dict[str, Any]:
        rec = self._recorder
        return {
            "alive": self.alive, "crashed": self.crashed, "paused": self.paused, "speed": self.speed,
            "tick": self.tick, "realtime_factor": self._rtf, "step_rate": self._step_rate, "load": self._load,
            "run_id": rec.run_id if rec else None, "run_dir": str(rec.dir) if rec else None,
            "recording": bool(rec and rec.trajectory_active),
            "trajectory_rows": rec.trajectory_rows if rec else 0,
            "queue": self._commands.qsize(), **self.stats,
        }

    # ================================================================== シミュレーションスレッド
    def _run(self) -> None:
        clean = False
        try:
            self._loop()
            clean = True
        except Exception:  # 想定外の例外: 握りつぶさず、状態として公開して止まる
            self.crash_traceback = traceback.format_exc(limit=8)
            # 例外の文言はそのまま状態・監視の応答・イベントに出る: UTF-8 にできない文字を残さない
            detail = _encodable(_clip(self.crash_traceback.strip().splitlines()[-1], 300))
            log.exception("simulation thread crashed")
            try:
                self._push_events([{"type": "crashed", "detail": detail}])
            except Exception:  # 記録先が原因で落ちた場合など。この後の後始末（Future の解決）は必ず行う
                log.exception("could not report the crash as an event")
            # 状態として公開するのは最後: crashed が見えた時点で、crashed イベントはもう出ている
            self.crashed = detail
        finally:
            self._finish(clean)

    def _finish(self, clean: bool) -> None:
        """記録を閉じ、残っているコマンドを失敗させる（計算スレッドの最後。未起動なら stop() から）。"""
        try:
            if self._recorder is not None:
                if clean:  # 正常終了: 最終状態のチェックポイントを書いて閉じる（再生が最後まで照合できる）
                    self._recorder.close(self.tick, self._engine)
                else:  # 異常終了: エンジンの状態を信用できないので、最終チェックポイントは書かない
                    self._recorder.close()
        except Exception:
            log.exception("could not close the run directory")
        finally:
            self._finished.set()
            self._fail_pending()

    def _fail_pending(self) -> None:
        """キューに残ったコマンドを失敗として返す（待っている側を時間切れまで待たせない）。"""
        reason = "simulation thread crashed" if self.crashed is not None else "simulation is stopped"
        while True:
            try:
                _, fut = self._commands.get_nowait()
            except queue.Empty:
                return
            if fut.set_running_or_notify_cancel():  # 取り消し済みの Future に結果を入れると例外になる
                fut.set_exception(RuntimeError(reason))

    def _drop_cancelled(self) -> int:
        """キューから、取り消し済みのコマンド（待つ側が時間切れで諦めたもの）を取り除く。取り除いた数を返す。

        取り消したコマンドは適用されないが、取り出されるまでキューの席を塞ぐ。長いコマ送りの間は取り出しが
        止まるので、席が埋まると pause（進行中のコマ送りを打ち切れる唯一のコマンド）まで断られてしまう。
        残すコマンドの順序は変えない。
        """
        with self._commands.mutex:
            items = list(self._commands.queue)
            kept = [item for item in items if not item[1].cancelled()]
            dropped = [item for item in items if item[1].cancelled()]
            if dropped:
                self._commands.queue.clear()
                self._commands.queue.extend(kept)
        for _, fut in dropped:
            fut.set_running_or_notify_cancel()  # 取り出したときと同じ扱い（取り消しを待っている側へ知らせる）
        return len(dropped)

    def _pause_requested(self) -> bool:
        """キューの先頭で待っているコマンドが pause か（進行中のコマ送りを打ち切る合図）。

        取り消し済みのコマンド（待つ側が時間切れで諦めたもの）は、どうせ適用されないので数えない。
        数えると、長いコマ送りの後ろで時間切れになったコマンドが 1 つあるだけで、その後の pause が
        先頭に来られず、コマ送りを最後まで止められなくなる。
        """
        head = None
        with self._commands.mutex:
            for command, fut in self._commands.queue:
                if not fut.cancelled():
                    head = command
                    break
        return isinstance(head, dict) and head.get("type") == "pause"

    def _loop(self) -> None:
        cfg, clock = self.config, time.perf_counter
        frame_period = 1.0 / cfg.frame_hz
        last = clock()
        next_frame = last
        stat_t, stat_ticks, stat_sim, stat_busy = last, self.tick, 0.0, 0.0
        while not self._stop.is_set():
            now = clock()
            wall_dt, last = now - last, now
            # コマ送りの途中では次のコマンドを取り出さない（step は後続コマンドに対する区切り）
            dirty = self._drain_commands() if self._pending_steps == 0 else False

            engine = self._engine
            dt = engine.timestep
            busy0 = clock()
            if self._pending_steps > 0:
                # コマ送り: 壁時計に合わせず進める。ただし 1 回に使うのは slice_wall までにして、
                # その合間にフレームを配り、停止要求と「先頭の pause」を見る（n が大きくても固まらない）
                chunk = max(1, int(round(cfg.chunk_sim / dt)))
                deadline = busy0 + cfg.slice_wall
                while self._pending_steps > 0:
                    n = min(chunk, self._pending_steps)
                    done = self._advance(n)
                    self._pending_steps -= n
                    if done < n:  # 停止（発散）した: 残りは進められないので捨てる
                        self._pending_steps = 0
                    elif clock() >= deadline or self._stop.is_set():
                        break
                if self._pending_steps > 0 and self._pause_requested():
                    self._pending_steps = 0  # 残りを打ち切る（pause 自体は次の周回で適用され、応答が返る）
                self._budget = 0.0
                dirty = dirty or self._pending_steps == 0  # 進め終えた状態は、フレーム周期を待たずに必ず配る
            elif not self.paused and not engine.halted:
                self._budget += wall_dt * self.speed
                cap = cfg.max_lag * max(self.speed, 1.0)
                if self._budget > cap:  # 追いつけない分は捨てる（= 実時間より遅く進む）
                    self.stats["lag_dropped"] += self._budget - cap
                    self.stats["overruns"] += 1
                    self._budget = cap
                chunk = max(1, int(round(cfg.chunk_sim / dt)))
                deadline = busy0 + cfg.slice_wall
                while self._budget >= dt:
                    n = min(chunk, int(self._budget / dt))
                    done = self._advance(n)
                    self._budget -= done * dt
                    stat_sim += done * dt
                    if done < n or clock() >= deadline:
                        break
            else:
                self._budget = 0.0
            busy1 = clock()
            stat_busy += busy1 - busy0

            if busy1 >= next_frame or dirty:
                self._publish()
                next_frame = max(next_frame + frame_period, busy1)

            if busy1 - stat_t >= 0.5:  # 統計の更新
                span = busy1 - stat_t
                self._rtf = stat_sim / span
                self._step_rate = (self.tick - stat_ticks) / span
                self._load = stat_busy / span
                stat_t, stat_ticks, stat_sim, stat_busy = busy1, self.tick, 0.0, 0.0

            # 次の仕事まで待つ（コマンドが来たら即座に起きる）
            idle = self._pending_steps == 0 and (self.paused or engine.halted or self._budget < dt)
            if idle:
                wait = min(next_frame - clock(), 0.002 if not (self.paused or engine.halted) else 0.05)
                if wait > 0:
                    self._wake.wait(wait)
                self._wake.clear()

    def _advance(self, n: int) -> int:
        """最大 n ステップ進め、イベント・チェックポイント・時系列を処理する。

        チェックポイントと時系列の行は決まった tick で必ず取る（何ステップずつ進めたかによらない）。
        """
        engine, rec = self._engine, self._recorder
        interval = self.config.checkpoint_interval
        every = self._trajectory_grid() if rec is not None and rec.trajectory_active else 0
        done_total = 0
        while n > 0:
            m = min(n, interval - self.tick % interval)
            if every:
                m = min(m, every - (self.tick - self._trajectory_anchor) % every)
            done = engine.step(m)
            self.tick += done
            done_total += done
            n -= m
            if rec is not None and done:
                if self.tick % interval == 0:
                    rec.checkpoint(self.tick, engine)
                if every and (self.tick - self._trajectory_anchor) % every == 0:
                    rec.trajectory(self.tick, engine.snapshot(paths=False))
            if done < m:
                break
        self._collect_events()
        return done_total

    def _trajectory_grid(self) -> int:
        """時系列を書く間隔 [tick]（trajectory_hz を実効刻み幅で tick に直したもの）。

        刻み幅が変わったら（作り直しで積分設定が変わった場合）、その tick を起点に格子を取り直す。
        """
        dt = self._engine.timestep
        if dt != self._trajectory_dt:
            self._trajectory_dt = dt
            self._trajectory_every = max(1, int(round(1.0 / (self.config.trajectory_hz * dt))))
            self._trajectory_anchor = self.tick
        return self._trajectory_every

    def _trajectory_restart(self) -> None:
        """格子を現在の tick から取り直し、現在の状態を 1 行書く（記録の開始・リセット・シナリオ読み込みの直後）。"""
        self._trajectory_dt = None
        self._trajectory_grid()
        self._recorder.trajectory(self.tick, self._engine.snapshot(paths=False))

    def _collect_events(self) -> None:
        events = self._engine.drain_events()
        if events:
            self._push_events(events)

    def _push_events(self, events: list[dict[str, Any]]) -> None:
        """イベントに通し番号を付けて公開し、記録する。

        ``tick`` は回収した時点の通算ステップ数。エンジンのイベントは最大 1 区切り（chunk_sim）分だけ
        進めてから回収するので、発生した瞬間より少し後の値になる。発生時刻そのものは各イベントの
        ``step`` / ``time``（エンジンが付ける）にある。
        """
        events = [_finite(ev) for ev in events]  # 厳密な JSON で配る（非有限値は null）
        with self._lock:
            for ev in events:
                self._event_seq += 1
                self._events.append({"seq": self._event_seq, "tick": self.tick, **ev})
            self.stats["events"] += len(events)
        for ev in events:
            if ev.get("type") in ("built", "rebuilt", "reset"):
                self.stats["builds"] += 1
        self._notify()
        if self._recorder is not None and not self._recorder.closed:
            self._recorder.events(self.tick, events)

    # ------------------------------------------------------------------ コマンド
    def _drain_commands(self) -> bool:
        """キューのコマンドを、受け付けた順に適用する。

        ``step`` は区切り: 受け付けたらそこで取り出しをやめ、n ステップ進め終わるまで後続のコマンドを
        キューに残す（呼び出し側の _loop は、コマ送りの途中ではこの関数を呼ばない）。
        """
        handled = False
        for _ in range(64):  # 1 ループで処理する上限（スライダ連打で物理が止まらないように）
            try:
                command, fut = self._commands.get_nowait()
            except queue.Empty:
                break
            handled = True
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                self._execute(command, fut)
            finally:
                if not fut.done():  # 想定外の例外でスレッドが落ちる場合だけ。待っている側を必ず解放する
                    fut.set_exception(RuntimeError("simulation thread crashed"))
            if self._pending_steps > 0:
                break
        return handled

    def _execute(self, command: Any, fut: Future) -> None:
        """コマンドを 1 つ処理して Future を解決する。クライアントの入力が原因の失敗はここで止める。"""
        result: dict[str, Any] | None = None
        error: Exception | None = None
        try:
            result = self._handle(command)
        except CommandError as e:
            text = str(e)
            error = e if len(text) <= ERROR_TEXT_MAX else CommandError(_clip(text, ERROR_TEXT_MAX))
            self._log_rejected(command, str(error))
        except RecordingError:  # 適用したのに記録できない: 黙って続けると再生できない記録になるので止まる
            raise
        except Exception as e:  # エンジン内部の想定外エラー: このコマンドだけ失敗させ、原因を残す
            brief, detail = _loggable(command), _clip(repr(e), 500)
            log.exception("command failed: %s", _clip(repr(brief), 500))
            self._push_events([{"type": "command_failed", "command": brief, "error": detail}])
            error = CommandError(f"internal error: {detail}")
        # このコマンドが出したイベントを、応答より先に、次のコマンドのイベントより前の番号で公開する
        self._collect_events()
        if error is None:
            self.stats["commands_ok"] += 1
            fut.set_result(result)
        else:
            self.stats["commands_error"] += 1
            fut.set_exception(error)

    def _log_rejected(self, command: Any, error: str) -> None:
        rec = self._recorder
        if rec is None or rec.closed:
            return
        try:
            rec.command(self.tick, _loggable(command), False, error)
        except Exception:  # 拒否したコマンドの行は再生に使わない。書けなくても計算は続ける
            log.exception("could not log a rejected command")

    def _handle(self, command: Any) -> dict[str, Any]:
        if not isinstance(command, dict) or not isinstance(command.get("type"), str):
            raise CommandError("command must be an object with a string 'type' field")
        kind = command["type"]
        if kind in CONTROL_COMMANDS:
            return self._control(kind, command)
        _check_recordable(command)  # 適用してから「記録・配信できない」と分かっても元に戻せない
        result = self._engine.apply(command)
        if self._recorder is not None:
            try:
                self._recorder.command(self.tick, command, True)
            except Exception as e:
                raise RecordingError(f"could not record an applied command: {e!r}") from e
        if kind in ("reset", "load_scenario"):
            self._budget = 0.0
            if self._recorder is not None and self._recorder.trajectory_active:
                self._trajectory_restart()
        return result

    def _control(self, kind: str, command: dict[str, Any]) -> dict[str, Any]:
        if kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
            self._budget = 0.0
        elif kind == "step":
            n = command.get("n", 1)
            if not isinstance(n, int) or isinstance(n, bool) or not (1 <= n <= 1_000_000):
                raise CommandError("step: n must be an integer within [1, 1000000]")
            self.paused = True
            self._pending_steps += n
        elif kind == "set_speed":
            speed = command.get("speed")
            if not isinstance(speed, (int, float)) or isinstance(speed, bool) or not (0.01 <= speed <= 4.0):
                raise CommandError("set_speed: speed must be within [0.01, 4]")
            self.speed = float(speed)
            self._budget = 0.0
        elif kind == "start_recording":
            if self._recorder is None:
                raise CommandError("recording is disabled (server started without a runs directory)")
            if not self._recorder.trajectory_active:  # 記録中にもう一度送っても、格子は取り直さない
                self._recorder.start_trajectory()
                self._trajectory_restart()
        elif kind == "stop_recording":
            if self._recorder is not None:
                self._recorder.stop_trajectory()
        self._push_events([{"type": "control", "action": kind, "step": self._engine.step_count,
                            "time": self._engine.time}])
        return {"paused": self.paused, "speed": self.speed}

    # ------------------------------------------------------------------ 配信
    def _publish(self, force_scene: bool = False) -> None:
        engine = self._engine
        scene = scene_json = None
        scenario = engine.scenario
        # シーンにはシナリオも入っている。エポックが同じでも、筋力・保持角などでシナリオが差し替わったら作り直す。
        # モデルの識別子も同じ: 張り付けの立ち上げや保持角の駆動が終わると、エポックはそのままで取り直される
        if (force_scene or engine.epoch != self._scene_epoch or scenario is not self._scene_scenario
                or engine.built.model_hash != self._scene.get("model_hash")):
            scene, scene_json = _strict_json(engine.scene())
        frame = engine.snapshot()
        frame["session"] = {
            "tick": self.tick, "paused": self.paused, "speed": self.speed, "realtime_factor": self._rtf,
            "step_rate": self._step_rate, "load": self._load,
            "recording": bool(self._recorder and self._recorder.trajectory_active),
        }
        frame, frame_json = _strict_json(frame)
        with self._lock:
            if scene is not None:
                self._scene, self._scene_json, self._scene_epoch = scene, scene_json, engine.epoch
                self._scene_scenario = scenario
            self._frame_seq += 1
            self._frame, self._frame_json = frame, frame_json
        self.stats["frames"] += 1
        self._notify()


def _finite(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def _strict_json(obj: Any) -> tuple[Any, str]:
    """(厳密な JSON にできる値, その JSON 文字列) を返す。

    非有限値は JSON にできない（ブラウザが解釈できない）ので null に置き換える。対になっていない
    サロゲートは UTF-8 にできず WebSocket で送れないので、その場合だけ ASCII エスケープで書く。
    """
    try:
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except ValueError:
        obj = _finite(obj)
        text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return obj, text


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _encodable(text: str) -> str:
    """UTF-8 にできない文字（単独のサロゲート）を ``\\udXXX`` の表記に置き換える。"""
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def _check_recordable(command: dict[str, Any]) -> None:
    """コマンドが JSON として記録・配信できる形かを確かめる。できなければ CommandError。"""
    try:
        json.dumps(command, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise CommandError("command contains text that cannot be encoded as UTF-8 (unpaired surrogate)") from None
    except (TypeError, ValueError, RecursionError) as e:
        raise CommandError(f"command is not JSON-serializable ({type(e).__name__})") from None


def _loggable(command: Any) -> Any:
    """記録・イベント用の、コマンドの控え。巨大・不正な入力をそのまま書かない。

    どんな入力でも例外を出さず、厳密な JSON として UTF-8 で書ける値を返す:
    そのまま書けるならそのまま、非有限値は null、20,000 文字を超えるものや JSON にできないものは
    種別だけを残した目印に置き換える。
    """
    kind = command.get("type") if isinstance(command, dict) else None
    label = kind[:64].encode("utf-8", "replace").decode("utf-8") if isinstance(kind, str) \
        else f"<{type(command).__name__}>"
    try:
        try:
            text = json.dumps(command, ensure_ascii=False, allow_nan=False)
        except ValueError:  # 非有限値（循環参照ならもう一度 ValueError になる）
            command = _finite(command)
            text = json.dumps(command, ensure_ascii=False, allow_nan=False)
        text.encode("utf-8")
    except UnicodeEncodeError:
        return {"type": label, "unencodable": True}
    except (TypeError, ValueError, RecursionError):
        return {"type": label, "unserializable": True}
    return command if len(text) <= 20_000 else {"type": label, "truncated": True}
