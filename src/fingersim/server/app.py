"""HTTP / WebSocket サーバ（FastAPI）。

役割は「接続」だけ: 物理は :mod:`fingersim.sim` が持ち、ここはコマンドを :class:`SimSession` に渡し、
フレームとイベントをクライアントへ流す。ブラウザ UI（静的ファイル）も同じプロセスから配信する。

    GET  /healthz                 プロセスが生きているか（常に 200）
    GET  /readyz                  シミュレーションスレッドが動いているか（異常なら 503）
    GET  /metrics                 Prometheus 形式のメトリクス
    GET  /api/v1/meta             版・組織カタログ・プリセット・同梱シナリオ・パラメータの出典
    GET  /api/v1/status           セッションの状態（実時間比、記録先など）
    GET  /api/v1/scene            現在のモデルの静的情報（エポックごとに変わる）
    GET  /api/v1/state            最新フレーム
    GET  /api/v1/events?since=N   イベント（通し番号 N より後）
    POST /api/v1/commands         コマンドを 1 つ適用（WebSocket の cmd と同じ）
    GET  /api/v1/scenario         現在のシナリオ（?format=yaml で YAML）
    GET  /api/v1/model.xml        現在の MuJoCo モデル（MJCF）
    GET  /api/v1/scenarios[/id]   同梱シナリオ
    WS   /api/v1/stream           フレーム配信とコマンド受付（プロトコルは docs/architecture.md）
    GET  /api/openapi.json        REST の OpenAPI スキーマ（対話的なドキュメント画面は出さない）
    GET  /                        ブラウザ UI

外から来るものの扱い
    * 応答は常に厳密な JSON（NaN / Infinity 無し、UTF-8 にできる文字のみ）。
    * クライアントが送った内容を、際限なく送り返さない（検証エラーに入力を埋め込まない、長さを切る）。
    * Host ヘッダは許可リストで検査し、Origin が付いた書き込み（POST・WebSocket）は同一オリジンか
      許可ホストの画面からのものだけを受ける。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import mimetypes
import os
import signal
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import mujoco
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .. import __version__
from ..model.build import ModelBuildError, resolve_params
from ..model.params import PROVENANCE
from ..model.scenario import Scenario, parse_scenario_text
from ..model.text import validation_summary
from ..model.tissues import PRESETS, catalog_public
from ..scenarios import list_scenarios, load_scenario
from ..sim.engine import CommandError
from ..sim.recorder import json_line
from ..sim.session import CONTROL_COMMANDS, SessionBusy, SessionConfig, SimSession, resolve_scenario

log = logging.getLogger("fingersim.server")

# Windows ではレジストリの設定次第で .js が text/plain として配信され、ブラウザが ES モジュールを拒否する。
# OS の設定に依存しないよう、UI で使う拡張子の MIME 型を明示する。
for _ext, _type in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"),
                    (".html", "text/html"), (".svg", "image/svg+xml"), (".json", "application/json")):
    mimetypes.add_type(_type, _ext)

PROTOCOL_VERSION = 1
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
MAX_MESSAGE_BYTES = 256 * 1024
PUMP_IDLE = 1.0  # 配信ポンプが知らせ無しで待つ上限 [s]（時計の分解能 15.6 ms より十分長くすること）
COMMAND_TIMEOUT = 15.0  # コマンドの適用を待つ上限 [s]（超えたら取り消して 503 / エラー応答）
SEND_TIMEOUT = 10.0  # WebSocket の 1 回の送信を待つ上限 [s]（読まないクライアントを切り離す）
#: 接続の後始末で close フレームの送信を待つ上限 [s]。読まないクライアントでは送れないまま待つことになるので短くする
#: （fingersim serve が終了時に接続を待つ 5 秒より短いこと。超えると uvicorn がタスクを取り消してエラーを出す）
CLOSE_TIMEOUT = 2.0
#: 送信側が先に切断に気付いたとき、受信済みのメッセージを読み切るのを待つ上限 [s]（通常は一瞬で終わる）
DRAIN_TIMEOUT = 1.0
WATCHDOG_PERIOD = 1.0  # 計算スレッドの生存確認の周期 [s]
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]", "::1")
#: 全ての HTTP 応答に付けるヘッダ（403 / 400 などの拒否応答にも付ける）
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self' ws: wss:; frame-ancestors 'none'"
    ),
}
_FALSE_WORDS = ("", "0", "false", "no", "off")

#: エンジンが受け付けるコマンド（UI・API の利用者向けの一覧。実装は sim/engine.py の _cmd_*）
ENGINE_COMMANDS = {
    "attach": {"tissue": "組織 id"},
    "detach": {"tissue": "組織 id"},
    "set_tissues": {"tissues": "組織 id の配列（置き換え）"},
    "set_tissue_setting": {"tissue": "組織 id", "slack_mm": "自然長の上乗せ [mm]", "stiffness_scale": "剛性倍率"},
    "set_muscle_force": {"muscle": "edc|intrinsic|fdp|fds", "force": "張力 [N]"},
    "lock_joint": {"joint": "mcp|pip|dip", "deg": "保持角 [deg]（省略で現在角）", "rate_deg_s": "移動角速度"},
    "unlock_joint": {"joint": "mcp|pip|dip"},
    "set_joint_torque": {"joint": "mcp|pip|dip", "torque": "外部トルク [N m]（正 = 屈曲）"},
    "set_pose": {"pose_deg": "{関節: 角度}", "zero_velocity": "速度を 0 にするか"},
    "kick": {"joint": "mcp|pip|dip", "deg_s": "加える角速度 [deg/s]"},
    "set_options": {"integrator": "auto|RK4|discrete|implicitfast|Euler", "timestep": "[s]", "gravity": "[x,y,z]"},
    "reset": {},
    "load_scenario": {"scenario": "シナリオ（JSON オブジェクト）"},
}


@dataclass
class Settings:
    scenario: str = "04_full_finger"  # 同梱シナリオ id または YAML ファイルのパス
    runs_dir: str | None = "runs"  # None で記録を無効化
    allowed_hosts: tuple[str, ...] = LOCAL_HOSTS
    frame_hz: float = 60.0
    start_paused: bool = False
    #: 計算スレッドが異常終了したらサーバを終了させる（コンテナの再起動ポリシーに任せたい場合）
    exit_on_crash: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> Settings:
        """環境変数 FINGERSIM_* から設定を読む（コンテナ運用向け。``fingersim serve`` の既定値にもなる）。

        空文字列は「未指定」として扱う（compose が空の値を渡してくるため）。ただし FINGERSIM_RUNS_DIR だけは
        空・none・off で記録を無効にする。真偽値は 0 / false / no / off（大文字小文字を問わない）と空が偽。
        """
        env = os.environ
        hosts = env.get("FINGERSIM_ALLOWED_HOSTS", "")
        runs = env.get("FINGERSIM_RUNS_DIR", "runs").strip()
        frame_hz = env.get("FINGERSIM_FRAME_HZ", "").strip()
        try:
            hz = float(frame_hz) if frame_hz else cls.frame_hz
        except ValueError:
            raise ValueError(f"FINGERSIM_FRAME_HZ must be a number (got {frame_hz!r})") from None
        return cls(
            scenario=env.get("FINGERSIM_SCENARIO", "").strip() or cls.scenario,
            runs_dir=None if runs.lower() in ("", "none", "off") else runs,
            allowed_hosts=parse_hosts(hosts) or LOCAL_HOSTS,
            frame_hz=hz,
            start_paused=env.get("FINGERSIM_START_PAUSED", "").strip().lower() not in _FALSE_WORDS,
            exit_on_crash=env.get("FINGERSIM_EXIT_ON_CRASH", "").strip().lower() not in _FALSE_WORDS,
        )


def parse_hosts(text: str) -> tuple[str, ...]:
    """カンマ区切りの許可ホスト（``--allowed-hosts`` / FINGERSIM_ALLOWED_HOSTS）をタプルにする。"""
    return tuple(h.strip() for h in text.split(",") if h.strip())


def check_host_patterns(allowed: tuple[str, ...]) -> None:
    """許可ホストの書き方を確かめる（``*`` か、名前か、``*.example.com``）。問題があれば ValueError。"""
    if not allowed:
        raise ValueError("allowed_hosts must not be empty (use '*' to accept any Host header)")
    for pattern in allowed:
        if not isinstance(pattern, str) or not pattern or any(c.isspace() or c in "/@" for c in pattern) \
                or "*" in pattern[1:] or (pattern.startswith("*") and pattern != "*" and len(pattern) < 3) \
                or (pattern.startswith("*") and pattern != "*" and not pattern.startswith("*.")):
            raise ValueError(f"invalid allowed host {pattern!r}: use a host name, '*.example.com' or '*'")
        # Host ヘッダはポートを除いて照合するので、「名前:ポート」と書いた項目はどの要求にも一致しない
        # （全ての要求が 400 になる）。IPv6 アドレス（::1、[::1]）はコロンを含むが、ポートではない
        name, sep, port = pattern.rpartition(":")
        if sep and port.isdigit() and (name.endswith("]") or ":" not in name):
            raise ValueError(f"invalid allowed host {pattern!r}: write the host name without a port")


def _host_allowed(host: str, allowed: tuple[str, ...]) -> bool:
    """Host の検査（TrustedHostMiddleware）と同じ規則: 大文字小文字を区別せず、``*.example.com`` は下位の名前に一致。"""
    host = host.lower()
    for pattern in allowed:
        pattern = pattern.lower()
        if host == pattern or f"[{host}]" == pattern or (pattern.startswith("*.") and host.endswith(pattern[1:])):
            return True
    return False


def _origin_allowed(origin: str | None, allowed: tuple[str, ...], request_host: str | None = None) -> bool:
    """ブラウザからの要求が自分自身の画面（許可したホスト）から来ているか。

    ローカルで動くサーバは、利用者が開いた別のウェブページから勝手に操作され得る
    （クロスサイト WebSocket ハイジャック）。Origin ヘッダがある場合は次のどちらかに限る。

    * 同一オリジン: Origin のホストとポートが、この要求の Host ヘッダと同じ（リバースプロキシ越しや
      ``*`` を許可している場合でも、自分の画面からの操作は通る）
    * Origin のホスト名が許可ホストに載っている（Host の検査と同じ規則。ポートは見ない）

    許可ホストが ``*``（Host を検査しない）でも、よそのページからの書き込みは通さない。
    Origin を送らないクライアント（curl、Python スクリプト）はそのまま通す。
    """
    if not origin:
        return True
    try:
        parts = urlsplit(origin)
        host = parts.hostname or ""
    except ValueError:  # 壊れた Origin（閉じていない IPv6 など）
        return False
    if not host:  # "null"（サンドボックス化された iframe やファイル）など
        return False
    if request_host and parts.netloc.lower() == request_host.strip().lower():
        return True
    return _host_allowed(host, tuple(a for a in allowed if a != "*"))


def _safe_id(value: Any) -> Any:
    """応答に入れて返すメッセージ id。数値か短い文字列だけを返す（巨大な値をそのまま送り返さない）。"""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value if abs(value) < 1 << 63 else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value if len(value) <= 128 else None
    return None


def _clip(text: str, limit: int = 2000) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _validation_detail(e: ValidationError) -> str:
    """pydantic の検証エラーを、入力値を含めずに短くまとめる。

    ``str(e)`` は入力値の表現を埋め込む。大きな入力では、その整形だけでイベントループを長く塞ぐので使わない。
    項目名（辞書のキーは入力そのもの）も長さを切る。
    """
    return _clip(validation_summary(e))


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    # 設定の誤りは、サーバを立ち上げる前にここで ValueError にする（起動してから計算スレッドが落ちないように）
    check_host_patterns(tuple(settings.allowed_hosts))
    session_config = SessionConfig(frame_hz=settings.frame_hz, start_paused=settings.start_paused)
    session_config.validate()
    scenario = resolve_scenario(settings.scenario)
    if settings.runs_dir is not None and Path(settings.runs_dir).exists() and not Path(settings.runs_dir).is_dir():
        # 記録先がファイルだと、サーバを立ち上げた後（セッションを作るとき）に落ちる。先に断る
        raise ValueError(f"runs_dir is not a directory: {settings.runs_dir}")

    async def watchdog(session: SimSession) -> None:
        """計算スレッドの異常終了を見張る。

        異常終了してもサーバは /readyz を 503 にして動き続ける（最後のフレームや記録は読める）。
        ``exit_on_crash`` のときは、プロセスを終わらせて再起動を外（コンテナの restart ポリシーなど）に任せる。
        """
        while session.crashed is None:
            await asyncio.sleep(WATCHDOG_PERIOD)
        log.critical("simulation thread crashed (%s); the server no longer simulates", session.crashed)
        if not settings.exit_on_crash:
            return
        if callable(signal.getsignal(signal.SIGTERM)):  # uvicorn が終了処理を登録している（通常の起動）
            log.critical("exit_on_crash: shutting the server down")
            signal.raise_signal(signal.SIGTERM)
        else:  # 終了処理が無い環境（テスト、他のアプリへの組み込み）ではプロセスを巻き添えにしない
            log.critical("exit_on_crash: no SIGTERM handler is installed, so the server keeps running")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        session = SimSession(scenario, config=session_config, runs_dir=settings.runs_dir)
        session.start()
        app.state.session = session
        app.state.ws_clients = 0
        log.info("session started (scenario=%s, run=%s)", scenario.name, session.status()["run_dir"])
        guard = asyncio.create_task(watchdog(session))
        try:
            yield
        finally:
            guard.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await guard
            if not session.stop():
                log.error("simulation thread is still running at shutdown; its run is closed when it ends")

    # 対話的なドキュメント画面（Swagger UI）は出さない: CDN のスクリプトを読むので、このアプリ自身の
    # Content-Security-Policy では動かず、同梱もしていない。スキーマ（openapi.json）だけを配る。
    app = FastAPI(title="fingersim", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None,
                  swagger_ui_oauth2_redirect_url=None, openapi_url="/api/openapi.json")
    app.state.settings = settings
    if "*" not in settings.allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        # 後から足したミドルウェアが外側になるので、Host の検査（400）の応答もここを通ってヘッダが付く
        if request.method not in ("GET", "HEAD", "OPTIONS") and not _origin_allowed(
            request.headers.get("origin"), settings.allowed_hosts, request.headers.get("host")
        ):
            response: Response = JSONResponse({"error": "cross-origin request rejected"}, status_code=403)
        else:
            response = await call_next(request)
        for name, value in SECURITY_HEADERS.items():
            response.headers.setdefault(name, value)
        return response

    def session_of(request: Request | WebSocket) -> SimSession:
        return request.app.state.session

    def consume(fut: asyncio.Future) -> None:
        """待つ側がいなくなった Future の結果を読み捨てる（「例外が取り出されなかった」という警告を出さない）。"""
        if not fut.cancelled():
            fut.exception()

    def submit(session: SimSession, command: Any) -> asyncio.Future:
        """コマンドを受け付けた順にキューへ入れ、結果を待てる Future を返す。"""
        fut = asyncio.wrap_future(session.submit_async(command))
        fut.add_done_callback(consume)
        return fut

    async def wait_result(fut: asyncio.Future) -> dict[str, Any]:
        """コマンドの結果を待つ。

        待っている側（HTTP 要求・WebSocket 接続）が先にいなくなっても、受け付けたコマンドは取り消さない
        （shield）。時間切れのときだけ取り消す: まだ適用されていなければ、後から黙って適用されることはない。
        """
        try:
            return await asyncio.wait_for(asyncio.shield(fut), timeout=COMMAND_TIMEOUT)
        except TimeoutError:
            fut.cancel()
            raise TimeoutError(f"no answer within {COMMAND_TIMEOUT:g} s (the command was cancelled)") from None

    async def run_command(session: SimSession, command: Any) -> dict[str, Any]:
        return await wait_result(submit(session, command))

    async def read_body(request: Request, limit: int, what: str) -> bytes:
        """本文を上限付きで読む。上限を超えると分かった時点で 413 にする（全部を読み込んでから測らない）。"""
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                size = int(declared)
            except ValueError:
                raise HTTPException(400, "invalid Content-Length") from None
            if size < 0:
                raise HTTPException(400, "invalid Content-Length")
            if size > limit:
                raise HTTPException(413, f"{what} too large")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > limit:
                raise HTTPException(413, f"{what} too large")
        return bytes(body)

    def json_response(obj: Any, status_code: int = 200) -> Response:
        """厳密な JSON の応答（非有限値は null、UTF-8 にできない文字は ASCII エスケープ）。"""
        return Response(json_line(obj), status_code=status_code, media_type="application/json")

    # ------------------------------------------------------------------ 監視
    @app.get("/healthz", include_in_schema=False)
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(request: Request):
        session = session_of(request)
        if not session.alive:
            return json_response({"status": "unavailable", "crashed": session.crashed}, 503)
        return {"status": "ready"}

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request):
        session = session_of(request)
        st = session.status()
        _, frame, _ = session.latest()
        diag = frame.get("diag") or {}
        energy = frame.get("energy") or {}

        def num(value: Any) -> str:
            """標本値。配信用フレームでは非有限値が null に置き換わっているので、数でなければ NaN と書く。"""
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                return "NaN"
            return f"{value:.6g}" if isinstance(value, float) else str(value)

        lines = [
            "# TYPE fingersim_up gauge", f"fingersim_up {1 if session.alive else 0}",
            "# TYPE fingersim_sim_steps_total counter", f"fingersim_sim_steps_total {st['tick']}",
            "# TYPE fingersim_sim_time_seconds gauge", f"fingersim_sim_time_seconds {num(frame.get('time'))}",
            "# TYPE fingersim_realtime_factor gauge", f"fingersim_realtime_factor {num(st['realtime_factor'])}",
            "# TYPE fingersim_step_rate gauge", f"fingersim_step_rate {num(st['step_rate'])}",
            "# TYPE fingersim_sim_thread_load gauge", f"fingersim_sim_thread_load {num(st['load'])}",
            "# TYPE fingersim_frames_published_total counter", f"fingersim_frames_published_total {st['frames']}",
            "# TYPE fingersim_commands_total counter",
            f'fingersim_commands_total{{result="ok"}} {st["commands_ok"]}',
            f'fingersim_commands_total{{result="error"}} {st["commands_error"]}',
            "# TYPE fingersim_events_total counter", f"fingersim_events_total {st['events']}",
            "# TYPE fingersim_model_builds_total counter", f"fingersim_model_builds_total {st['builds']}",
            "# TYPE fingersim_realtime_overruns_total counter", f"fingersim_realtime_overruns_total {st['overruns']}",
            "# TYPE fingersim_ws_clients gauge", f"fingersim_ws_clients {request.app.state.ws_clients}",
            "# TYPE fingersim_halted gauge", f"fingersim_halted {1 if diag.get('halted') else 0}",
            "# TYPE fingersim_path_jumps_total counter", f"fingersim_path_jumps_total {num(diag.get('path_jumps', 0))}",
            "# TYPE fingersim_chatter_events_total counter",
            f"fingersim_chatter_events_total {num(diag.get('chatter_events', 0))}",
            "# TYPE fingersim_energy_residual_joules gauge",
            f"fingersim_energy_residual_joules {num(energy.get('residual'))}",
            "# TYPE fingersim_energy_created_joules gauge",
            f"fingersim_energy_created_joules {num(energy.get('created'))}",
            "# TYPE fingersim_energy_dissipated_joules gauge",
            f"fingersim_energy_dissipated_joules {num(energy.get('dissipated'))}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    # ------------------------------------------------------------------ REST
    @app.get("/api/v1/meta")
    async def meta(request: Request):
        params = resolve_params(session_of(request).scenario())
        return {
            "protocol": PROTOCOL_VERSION,
            "versions": {"fingersim": __version__, "mujoco": mujoco.__version__},
            "catalog": catalog_public(params),
            "tissue_presets": {k: list(v) for k, v in PRESETS.items()},
            "scenarios": list_scenarios(),
            "provenance": {k: {"source": v.text, "confidence": v.confidence, "note": v.note}
                           for k, v in PROVENANCE.items()},
            "commands": {"engine": ENGINE_COMMANDS, "control": list(CONTROL_COMMANDS)},
            "frame_hz": settings.frame_hz,
        }

    @app.get("/api/v1/status")
    async def status(request: Request):
        return json_response(session_of(request).status())

    @app.get("/api/v1/scene")
    async def scene(request: Request):
        _, _, text = session_of(request).scene()
        return Response(text, media_type="application/json")

    @app.get("/api/v1/state")
    async def state(request: Request):
        _, _, text = session_of(request).latest()
        return Response(text, media_type="application/json")

    @app.get("/api/v1/events")
    async def events(request: Request, since: int = 0):
        last, items = session_of(request).events_since(since)
        return json_response({"last": last, "events": items})

    @app.post("/api/v1/commands")
    async def commands(request: Request):
        raw = await read_body(request, MAX_MESSAGE_BYTES, "command")
        try:
            command = json.loads(raw)
        except (ValueError, RecursionError):  # 壊れた JSON、UTF-8 でない本文、深すぎる入れ子
            raise HTTPException(400, "body must be JSON") from None
        try:
            result = await run_command(session_of(request), command)
        except (CommandError, ModelBuildError) as e:
            return json_response({"detail": _clip(str(e))}, 400)
        except SessionBusy as e:
            raise HTTPException(503, str(e)) from None
        except (TimeoutError, RuntimeError) as e:
            return json_response({"detail": _clip(f"simulation unavailable: {e}")}, 503)
        return json_response({"ok": True, "result": result})

    @app.get("/api/v1/scenario")
    async def current_scenario(request: Request, format: str = "json"):
        sc = session_of(request).scenario()
        if format == "yaml":
            return PlainTextResponse(sc.to_yaml(), media_type="application/yaml; charset=utf-8",
                                     headers={"Content-Disposition": 'attachment; filename="scenario.yaml"'})
        return sc.model_dump(mode="json")

    @app.post("/api/v1/scenario")
    async def upload_scenario(request: Request):
        """YAML または JSON のシナリオ本文を受け取って読み込む（UI の「シナリオを読み込む」）。"""
        raw = await read_body(request, MAX_MESSAGE_BYTES, "scenario")
        try:
            # ファイルから読むときと同じ読み方（安全なローダ。同じキーの重複は誤りにする）。上限いっぱい（256 kB）の
            # 文書は読むのに 0.5 秒ほど掛かるので、配信を止めないよう別スレッドで読む
            data = await asyncio.to_thread(parse_scenario_text, raw.decode("utf-8"))
        except UnicodeDecodeError:
            raise HTTPException(400, "invalid scenario: the body must be UTF-8 text") from None
        except ValueError as e:
            return json_response({"detail": _clip(f"invalid scenario: {e}")}, 400)
        if not isinstance(data, dict):
            # 空の本文（null）や配列を「空のシナリオ」として読み込まない: 動いているシナリオが黙って消える
            raise HTTPException(400, "invalid scenario: the document must be a mapping (YAML / JSON object)")
        try:
            new = Scenario.model_validate(data)
        except ValidationError as e:  # ValueError の一種なので、先に受ける
            return json_response({"detail": f"invalid scenario: {_validation_detail(e)}"}, 400)
        except (ValueError, RecursionError) as e:
            return json_response({"detail": _clip(f"invalid scenario: {e}")}, 400)
        try:
            await run_command(session_of(request), {"type": "load_scenario", "scenario": new.model_dump(mode="json")})
        except (CommandError, ModelBuildError) as e:
            return json_response({"detail": _clip(str(e))}, 400)
        except (SessionBusy, TimeoutError, RuntimeError) as e:
            return json_response({"detail": _clip(f"simulation unavailable: {e}")}, 503)
        return json_response({"ok": True, "name": new.name})

    @app.get("/api/v1/model.xml")
    async def model_xml(request: Request):
        return Response(session_of(request).model_xml(), media_type="application/xml",
                        headers={"Content-Disposition": 'attachment; filename="fingersim_model.xml"'})

    @app.get("/api/v1/scenarios")
    async def scenarios():
        return {"scenarios": list_scenarios()}

    @app.get("/api/v1/scenarios/{scenario_id}")
    async def scenario_by_id(scenario_id: str):
        try:
            return load_scenario(scenario_id).model_dump(mode="json")
        except KeyError:
            raise HTTPException(404, "unknown scenario") from None

    # ------------------------------------------------------------------ WebSocket
    @app.websocket("/api/v1/stream")
    async def stream(ws: WebSocket):
        if not _origin_allowed(ws.headers.get("origin"), settings.allowed_hosts, ws.headers.get("host")):
            await ws.close(code=1008)
            return
        session: SimSession = ws.app.state.session
        await ws.accept()
        ws.app.state.ws_clients += 1
        send_lock = asyncio.Lock()
        stalled = asyncio.Event()  # 読まないクライアントとして、こちらから切り離すことにした

        async def send(text: str) -> None:
            async with send_lock:
                try:
                    await asyncio.wait_for(ws.send_text(text), timeout=SEND_TIMEOUT)
                except TimeoutError:
                    # 読まないクライアント: 送信が詰まったまま待ち続けると、この接続のタスクが終わらず
                    # サーバの終了も止まる。切り離す（クライアントは再接続すればよい）。
                    # どの送信（フレーム、応答）で気付いても、接続全体を終わらせる
                    stalled.set()
                    raise WebSocketDisconnect(code=1008, reason="client is not reading") from None

        async def answer(text: str) -> None:
            """応答（ack / pong）を送る。相手がもういなければ捨てる。

            応答を届けられないことは、コマンドの失敗ではない（受け付けたコマンドは適用される）。ここで例外を
            出すと、受信側が「切断の前に届いていた残りのコマンド」を読み切る前に止まってしまう。
            """
            try:
                await send(text)
            except (WebSocketDisconnect, RuntimeError, OSError):
                pass

        async def pump() -> None:
            """最新フレームだけを送る（遅いクライアントでは古いフレームを飛ばす）。イベントは全て順に送る。

            短い周期の sleep でポーリングせず、計算スレッドからの知らせ（新しいフレームかイベント）を待つ。
            Windows の Python 3.12 ではイベントループの時計の分解能が 15.6 ms で、それより短い sleep を
            繰り返すタスクが 2 つあると互いを起こし合ってループが空回りする（クライアント 2 つで計算が
            実時間の 1/20 に落ちた）。待ち時間の上限 PUMP_IDLE は、知らせを取りこぼした場合の保険。
            """
            loop = asyncio.get_running_loop()
            news = asyncio.Event()

            def wake() -> None:  # 計算スレッドから呼ばれる
                if not news.is_set():  # まだ処理されていない知らせがあれば重ねない
                    try:
                        loop.call_soon_threadsafe(news.set)
                    except RuntimeError:  # 終了処理でループが閉じた後
                        pass

            await send(dumps(hello))  # 最初のメッセージ（この後に scene、frame が続く）
            unsubscribe = session.subscribe(wake)
            try:
                sent_epoch, sent_seq = -1, -1
                sent_event, _ = session.events_since(1 << 62)  # 接続時点より後のイベントだけ送る
                while True:
                    news.clear()  # 読む前に下ろす（読んだ後に出た分は、次の待ちがすぐ返る）
                    epoch, scene_json, seq, frame_json = session.view()
                    if epoch != sent_epoch:
                        await send(f'{{"t":"scene","epoch":{epoch},"scene":{scene_json}}}')
                        sent_epoch = epoch
                    last, items = session.events_since(sent_event)
                    if items:
                        await send(json_line({"t": "events", "events": items}))
                    sent_event = last
                    if seq != sent_seq:
                        await send(f'{{"t":"frame","seq":{seq},"frame":{frame_json}}}')
                        sent_seq = seq
                    try:
                        await asyncio.wait_for(news.wait(), timeout=PUMP_IDLE)
                    except TimeoutError:
                        pass
            finally:
                unsubscribe()

        dumps = json_line  # 厳密な JSON（非有限値は null、UTF-8 にできない文字は ASCII エスケープ）

        async def reply(mid: Any, fut: asyncio.Future) -> None:
            # 接続が切れるとこのタスクは取り消されるが、受け付けたコマンドは取り消さない（wait_result の shield）
            try:
                result = await wait_result(fut)
                out = {"t": "ack", "id": mid, "ok": True, "result": result}
            except (CommandError, ModelBuildError, SessionBusy) as e:
                out = {"t": "ack", "id": mid, "ok": False, "error": _clip(str(e))}
            except (TimeoutError, RuntimeError) as e:
                out = {"t": "ack", "id": mid, "ok": False, "error": _clip(f"simulation unavailable: {e}")}
            await answer(dumps(out))

        pending: set[asyncio.Task] = set()

        async def receiver() -> None:
            while True:
                # ws.receive_text() は使わない: 送信が 1 度でも失敗すると（相手が切断を始めた直後のフレーム送信など）
                # 以後の受信を断るので、切断の前に届いていたコマンドが受信の列に残ったまま捨てられる。
                # ws.receive() は、切断の通知を受け取るまで、届いているメッセージを順に返す
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                text = message.get("text")
                if text is None:  # バイナリのメッセージ
                    await answer(dumps({"t": "ack", "id": None, "ok": False, "error": "message must be text (JSON)"}))
                    continue
                if len(text) > MAX_MESSAGE_BYTES or len(text.encode("utf-8", "replace")) > MAX_MESSAGE_BYTES:
                    await answer(dumps({"t": "ack", "id": None, "ok": False, "error": "message too large"}))
                    continue
                try:
                    msg = json.loads(text)
                except (ValueError, RecursionError):  # 壊れた JSON、深すぎる入れ子
                    msg = None
                if not isinstance(msg, dict):
                    await answer(dumps({"t": "ack", "id": None, "ok": False, "error": "message must be a JSON object"}))
                    continue
                mid, kind = _safe_id(msg.get("id")), msg.get("t")
                if kind == "ping":
                    await answer(dumps({"t": "pong", "id": mid}))
                elif kind != "cmd":
                    await answer(dumps({"t": "ack", "id": mid, "ok": False, "error": "unknown message type"}))
                elif len(pending) >= 256:  # 応答待ちが溜まりすぎたら受け付けない（暴走クライアント対策）
                    await answer(dumps({"t": "ack", "id": mid, "ok": False, "error": "too many pending commands"}))
                else:
                    # 受信した順にその場でキューへ入れる（適用順 = 受信順）。応答は適用後に返す。
                    fut = submit(session, msg.get("command"))
                    task = asyncio.create_task(reply(mid, fut))
                    pending.add(task)
                    task.add_done_callback(pending.discard)

        hello = {"t": "hello", "protocol": PROTOCOL_VERSION, "frame_hz": settings.frame_hz,
                 "versions": {"fingersim": __version__, "mujoco": mujoco.__version__}}
        tasks: list[asyncio.Task] = []
        try:
            sender, reader = asyncio.create_task(pump()), asyncio.create_task(receiver())
            tasks = [sender, reader, asyncio.create_task(stalled.wait())]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if not reader.done() and not stalled.is_set():
                # 送信側が先に切断に気付いた。相手が切断の前に送り、サーバが既に受け取っているコマンドは
                # 捨てずに受け取り切る（受信の列の最後に切断の通知が入っているので、reader はすぐ終わる）
                await asyncio.wait([reader], timeout=DRAIN_TIMEOUT)
            for task in tasks:
                exc = task.exception() if task.done() and not task.cancelled() else None
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    log.debug("websocket task ended: %r", exc)
        finally:
            ws.app.state.ws_clients -= 1
            for task in (*tasks, *pending):
                task.cancel()
            for task in tasks:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            with contextlib.suppress(Exception):
                await asyncio.wait_for(ws.close(), timeout=CLOSE_TIMEOUT)

    # ------------------------------------------------------------------ 静的ファイル（UI）
    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app
