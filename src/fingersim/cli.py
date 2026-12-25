"""コマンドラインの入口。

    fingersim serve                         サーバを起動（ブラウザ UI 付き）
    fingersim run <シナリオ> --duration 5   画面なしで実行し、最終状態を JSON で出力
    fingersim export-xml <シナリオ> -o m.xml  MuJoCo モデル（MJCF）を書き出す
    fingersim replay <run ディレクトリ>     記録を再実行して再現性（ハッシュ一致）を確認
    fingersim validate                      物理検証スイートを実行
    fingersim fem run M0 --out <出力先>      FEBio 4.13 の試験片を実行
    fingersim catalog                       組織カタログと同梱シナリオを表示
    fingersim studio <シナリオ>             MuJoCo 純正ビューアで開く（要: pip install "fingersim[studio]"）

終了コード: 0 = 成功、1 = 実行はできたが結果が否（発散して停止、再生の不一致、検証の失敗）、
2 = 引数・入力ファイルの誤り（「エラー: …」を標準エラーに出す）、3 = serve 中に計算スレッドが異常終了した。
serve は SIGTERM（Windows では Ctrl+Break）で止めても、終了処理を済ませてからこの終了コード（0 か 3）で終わる。

サーバ（FastAPI / uvicorn）は serve でだけ読み込む。画面なしのコマンドはサーバの依存物なしで動く。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path

LOG_LEVELS = ("critical", "error", "warning", "info", "debug", "trace")
GRACEFUL_SHUTDOWN = 5  # 終了時に接続が閉じるのを待つ上限 [s]（読まない WebSocket クライアントがいても終了できる）
UVICORN_STARTUP_FAILURE = 3  # uvicorn が起動に失敗したときの終了コード（uvicorn.config.STARTUP_FAILURE）


def _scenario(ref: str):
    from .sim.session import resolve_scenario  # サーバ（fastapi）を読み込まない

    return resolve_scenario(ref)


@contextlib.contextmanager
def _exit_signals_return_here(app):
    """終了のシグナル（SIGTERM、Windows の Ctrl+Break）で止めたときも、``serve`` の終了コードで終われるようにする。

    uvicorn は終了処理を済ませたあと、受け取ったシグナルを「自分が入る前のハンドラ」でもう一度送る。
    それが既定の動作のままだと、プロセスはそこで強制終了され（POSIX では SIGTERM による終了、Windows では
    終了コード 3）、計算スレッドの異常終了を知らせる終了コードを返せない。先に何もしないハンドラを入れておく。
    uvicorn が自分のハンドラを入れる前（起動の途中）に届いたシグナルでは、起動をやめて終了する。
    """
    import signal
    import threading

    def on_signal(signum, frame):
        if not hasattr(app.state, "session"):  # アプリがまだ始まっていない: 終了要求を握りつぶさない
            raise SystemExit(128 + signum)

    previous = {}
    if threading.current_thread() is threading.main_thread():  # シグナルのハンドラはメインスレッドでしか入れられない
        for name in ("SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                previous[getattr(signal, name)] = signal.signal(getattr(signal, name), on_signal)
    try:
        yield
    finally:
        for sig, handler in previous.items():
            if handler is not None:  # None: Python の外で入れられたハンドラ（戻せない）
                signal.signal(sig, handler)


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server.app import LOCAL_HOSTS, Settings, create_app, parse_hosts

    # 既定値は環境変数 FINGERSIM_*（コンテナ運用と同じ設定の口）。コマンドライン引数を指定すればそちらが優先
    env = Settings.from_env()
    if not (1 <= args.port <= 65535):
        raise ValueError(f"--port は 1〜65535 で指定してください（{args.port}）")
    hosts = parse_hosts(args.allowed_hosts or "") or env.allowed_hosts
    if args.host not in ("127.0.0.1", "localhost", "::1") and hosts == LOCAL_HOSTS:
        print(
            f"注意: {args.host} で待ち受けますが、許可ホストは localhost のみです。別の名前でアクセスする場合は "
            "--allowed-hosts を指定してください。このサーバに認証はありません（信頼できるネットワークでのみ公開すること）。",
            file=sys.stderr,
        )
    settings = Settings(
        scenario=args.scenario or env.scenario,
        runs_dir=None if args.no_record else (args.runs_dir if args.runs_dir is not None else env.runs_dir),
        allowed_hosts=hosts,
        frame_hz=args.frame_hz if args.frame_hz is not None else env.frame_hz,
        start_paused=args.paused or env.start_paused,
        exit_on_crash=args.exit_on_crash or env.exit_on_crash,
    )
    app = create_app(settings)  # 設定の誤り（シナリオ、フレーム周波数、許可ホストの書き方）はここで ValueError
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{f'[{shown}]' if ':' in shown else shown}:{args.port}/"  # IPv6 は角括弧で囲む
    print(f"fingersim: {url}", file=sys.stderr)
    if args.open:
        import threading
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        with _exit_signals_return_here(app):
            uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level, ws_max_size=1 << 20,
                        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN)
    except SystemExit as e:
        # uvicorn は待ち受けを始められないと（ポートが使用中、アドレスが無い など）sys.exit(3) で終わる。
        # 3 は「計算スレッドの異常終了」に使っているので、起動の失敗は引数の誤りと同じ 2 にして区別する
        if e.code != UVICORN_STARTUP_FAILURE:
            raise
        if hasattr(app.state, "session"):  # アプリは始まった（セッションはもう閉じてある）: 待ち受けに失敗した
            print(f"エラー: {url} で待ち受けを始められませんでした（ポートが使用中でないか、--host と --port を確かめてください）",
                  file=sys.stderr)
        else:  # セッションを作れなかった（記録先に書けない など）。理由は uvicorn が上に出している
            print("エラー: サーバを起動できませんでした（上の記録を確かめてください。--runs-dir に書けないときなど）", file=sys.stderr)
        return 2
    session = getattr(app.state, "session", None)
    if session is not None and session.crashed is not None:
        print(f"エラー: シミュレーションスレッドが異常終了しました（{session.crashed}）", file=sys.stderr)
        return 3
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .sim.engine import Engine

    if not math.isfinite(args.duration) or not (0.0 <= args.duration <= 86400.0):
        raise ValueError(f"--duration は 0 以上 86400 以下の有限な秒数で指定してください（{args.duration}）")
    engine = Engine(_scenario(args.scenario))
    steps = int(round(args.duration / engine.timestep))
    engine.step(steps)
    frame = engine.snapshot(paths=False)
    out = {
        "scenario": engine.scenario.name, "time": frame["time"], "steps": engine.step_count,
        "halted": engine.halted, "integrator": engine.built.integrator, "model_hash": engine.built.model_hash,
        "joints_deg": {j: v["deg"] for j, v in frame["joints"].items()},
        "tension": {s: v["tension"] for s, v in frame["strings"].items() if v["tension"] > 0},
        "energy": frame["energy"], "diag": frame["diag"],
        "events": [e for e in engine.events if e["type"] not in ("built",)][:200],
    }
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 1 if engine.halted else 0


def cmd_export_xml(args: argparse.Namespace) -> int:
    from .model.build import build_model

    xml = build_model(_scenario(args.scenario)).xml
    if args.out:
        Path(args.out).write_text(xml, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(xml)
    return 0


def cmd_replay(args: argparse.Namespace) -> int:
    from .sim.recorder import replay

    result = replay(args.run_dir)
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2))
    return 0 if result.ok else 1


def cmd_validate(args: argparse.Namespace) -> int:
    from .validation import run_all

    if args.json is not None:
        # 保存先は、数分かかる検証を走らせる前に確かめる（終わってから「書けません」では、結果が残らない）
        from .model.text import brief

        if not args.json.strip():  # --json "" を「保存しない」と読まない（結果が残らないまま数分走る）
            raise ValueError("--json には保存先のファイル名を指定してください")
        try:
            target = Path(args.json)
            existed = target.exists()
            with open(target, "a", encoding="utf-8"):  # 追記で開くだけ（既にあるファイルの中身は変えない）
                pass
            if not existed:
                target.unlink()  # 確かめるために作った空のファイルは残さない
        except (OSError, ValueError) as e:
            # OSError: フォルダが無い、フォルダを指している、読み取り専用、他で開かれている、使えない文字 など。
            # ValueError: 追記で開けない装置名（Windows の CON）、NUL 文字を含む名前
            reason = getattr(e, "strerror", None) or type(e).__name__
            raise ValueError(f"--json の保存先に書けません（{brief(args.json, 200)}: {reason}）") from None
    report = run_all(quick=args.quick)
    width = max(len(r.id) for r in report.results)
    for r in report.results:
        mark = {"pass": "PASS", "fail": "FAIL", "info": "INFO"}[r.status]
        print(f"[{mark}] {r.id:<{width}}  {r.title}  {r.summary}")
    print(f"\n{report.passed} passed, {report.failed} failed, {report.info} informational")
    if args.json:
        Path(args.json).write_text(json.dumps(report.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report.failed == 0 else 1


def cmd_catalog(args: argparse.Namespace) -> int:
    from .model.params import default_params
    from .model.tissues import PRESETS, catalog_public
    from .scenarios import list_scenarios

    print("組織カタログ（張り付けられる組織）")
    for t in catalog_public(default_params()):
        print(f"  {t['id']:<18} [{t['group']:<11}] {t['label_ja']}")
    print("\n組織プリセット")
    for name, ids in PRESETS.items():
        print(f"  {name:<20} {len(ids)} 組織")
    print("\n同梱シナリオ")
    for s in list_scenarios():
        print(f"  {s['id']:<24} {s['name']}")
    return 0


def cmd_studio(args: argparse.Namespace) -> int:
    from .model.build import build_model

    try:
        import mujoco.viewer as viewer
    except Exception as e:  # mujoco-core にはビューアが入っていない
        print(f'MuJoCo のビューアを読み込めません（{e}）。pip install "fingersim[studio]" を実行してください。', file=sys.stderr)
        return 2
    built = build_model(_scenario(args.scenario))
    viewer.launch(built.model)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # 日本語 Windows のコンソール（cp932）でも文字化け・例外を避ける
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="fingersim", description="指背腱膜（指伸展機構）シミュレータ")
    sub = parser.add_subparsers(dest="command", required=True)
    from .fem.cli import add_parser as add_fem_parser

    add_fem_parser(sub)

    p = sub.add_parser("serve", help="サーバを起動（ブラウザ UI 付き）")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000, help="待ち受けるポート（1〜65535、既定 8000）")
    p.add_argument("--scenario", default=None,
                   help="同梱シナリオ id または YAML のパス（既定: 環境変数 FINGERSIM_SCENARIO、無ければ 04_full_finger）")
    p.add_argument("--runs-dir", default=None, help="実行記録の保存先（既定: FINGERSIM_RUNS_DIR、無ければ runs）")
    p.add_argument("--no-record", action="store_true", help="実行記録を残さない")
    p.add_argument("--allowed-hosts", default=None,
                   help="許可する Host 名（カンマ区切り、*.example.com で下位の名前、* で検査なし。"
                        "既定: FINGERSIM_ALLOWED_HOSTS、無ければ localhost のみ）")
    p.add_argument("--frame-hz", type=float, default=None,
                   help="フレーム配信の上限 [Hz]（0 より大きく 1000 以下。既定: FINGERSIM_FRAME_HZ、無ければ 60）")
    p.add_argument("--paused", action="store_true", help="一時停止状態で開始（FINGERSIM_START_PAUSED=1 でも同じ）")
    p.add_argument("--exit-on-crash", action="store_true",
                   help="計算スレッドが異常終了したらサーバを終了する（FINGERSIM_EXIT_ON_CRASH=1 でも同じ）")
    p.add_argument("--open", action="store_true", help="ブラウザを開く")
    p.add_argument("--log-level", default="info", choices=LOG_LEVELS)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("run", help="画面なしで実行")
    p.add_argument("scenario")
    p.add_argument("--duration", type=float, default=3.0, help="物理時間 [s]（0 以上の有限値）")
    p.add_argument("--out", help="結果 JSON の出力先（省略で標準出力）")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("export-xml", help="MuJoCo モデル（MJCF）を書き出す")
    p.add_argument("scenario")
    p.add_argument("-o", "--out")
    p.set_defaults(func=cmd_export_xml)

    p = sub.add_parser("replay", help="記録を再実行して再現性を確認")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("validate", help="物理検証スイートを実行")
    p.add_argument("--quick", action="store_true", help="時間のかかる項目を省く")
    p.add_argument("--json", help="結果を JSON で保存")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("catalog", help="組織カタログと同梱シナリオを表示")
    p.set_defaults(func=cmd_catalog)

    p = sub.add_parser("studio", help="MuJoCo 純正ビューアで開く")
    p.add_argument("scenario")
    p.set_defaults(func=cmd_studio)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, OSError) as e:  # 入力の誤り（検証エラーは ValueError）と、ファイルを読めない・書けない
        from .model.text import validation_summary

        # 検査のエラーは項目と理由だけの 1 行に、ほかの文も長さを切って出す（入力の中身を何万文字も書き戻さない）
        print(f"エラー: {validation_summary(e)}", file=sys.stderr)
        return 2
    except Exception as e:
        # YAML の構文エラーは ValueError ではない。yaml を（画面なしのコマンドで）ここまで読み込まずに済むよう、型名で見る
        if any(c.__module__.split(".")[0] == "yaml" for c in type(e).__mro__):
            print(f"エラー: YAML として読めません: {e}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
