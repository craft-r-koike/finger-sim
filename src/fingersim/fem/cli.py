"""有限要素解析の CLI。デッキ生成と解析済みデータの検査には FEBio は不要。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import jobs
from .model import CONTACT_TESTS, PROBES, VARIANTS, Case


def command(args: argparse.Namespace) -> int:
    if args.action == "converge":
        from .convergence import assess

        return int(not assess(args.directories, args.out))
    if args.action == "view":
        from .replay import render

        render(args.directories, args.out, reference=args.reference)
        print(args.out)
        return 0
    if args.action == "benchmark":
        from . import benchmark

        if not args.collect_only:
            benchmark.run(args.directory, args.solver, args.timeout, args.vreg)
        return int(not benchmark.collect(args.directory, args.out, args.vreg, require_realtime=args.goal == "realtime"))
    if getattr(args, "fields", False):
        try:
            import h5py  # noqa: F401
        except ImportError as exc:
            raise ValueError("HDF5 には uv sync --extra fem が必要です") from exc
    if args.action == "study":
        from . import study

        if args.prepare_only:
            study.prepare(args.directory, extended=args.extended)
            print(args.directory / "study-input.json")
            return 0
        return int(
            not study.run(
                args.directory,
                solver=args.solver,
                threads=args.threads,
                timeout=args.timeout,
                fields=args.fields,
                collect_only=args.collect_only,
                output=args.out,
                extended=args.extended,
            )
        )
    if args.action == "inspect":
        return int(not jobs.inspect(args.directory, hdf5=args.fields))
    if args.action == "solve":
        jobs.execute(args.directory, args.solver, args.threads, args.timeout)
        return int(not jobs.inspect(args.directory, hdf5=args.fields))
    if args.action == "compare":
        return int(not jobs.compare(args.first, args.second, args.out, history=args.history))
    if args.steps is None:
        args.steps = 96 if args.test in CONTACT_TESTS or args.test == "contact" else 100
    if not (math.isfinite(args.dt) and 1e-7 <= args.dt <= 0.1 and 32 <= args.steps <= 2000):
        raise ValueError("動解析の刻みは 1e-7〜0.1 s、増分数は 32〜2000")
    if args.test == "M0":
        selected = ["F01"]
    elif args.test == "M1":
        selected = ["F02", "F03", "F04", "F05", "F06"]
    elif args.test == "all":
        selected = [name for name in VARIANTS if name != "speed"]
    elif args.test == "contact":
        selected = list(CONTACT_TESTS)
    else:
        selected = [args.test]
    levels = range(3) if args.level == "all" else [int(args.level)]
    variants = {**VARIANTS, **CONTACT_TESTS}
    if args.variant and (len(selected) != 1 or args.variant not in variants.get(selected[0], ())):
        raise ValueError("指定した試験に該当する variant がありません")
    pairs = PROBES if args.test == "probes" else [(test, v) for test in selected for v in variants[test]]
    cases = [
        Case(
            test,
            v,
            level,
            args.dt,
            args.steps,
            vreg=None if args.test in {"all", "M1", "probes"} and test in {"F01", "F02", "F03"} else args.vreg,
            pull_n=args.pull,
            tendon_mu=args.tendon_mu,
            sheath_mu=args.sheath_mu,
            sheath_scale=args.sheath_scale,
            contact_scale=args.penalty_scale,
            max_augmentations=None
            if args.test in {"all", "M1", "probes"} and test in {"F01", "F02", "F03"}
            else args.max_augmentations,
            damping_s=args.damping,
            cycles=args.cycles,
            solid_layers=args.solid_layers,
            sheath_layers=args.sheath_layers,
            pulley_primary=args.pulley_primary,
        )
        for level in levels
        for test, v in pairs
        if not args.variant or args.variant == v
    ]
    if args.action == "run" and (
        not 1 <= args.threads <= 64 or (args.timeout is not None and not 0 < args.timeout <= 86400)
    ):
        raise ValueError("スレッド数は 1〜64、制限時間は 0 秒超 86400 秒以下")
    jobs.prepare(args.out, cases)
    if args.action == "prepare":
        print(args.out, len(cases), "cases")
        return 0
    jobs.execute(args.out, args.solver, args.threads, args.timeout)
    return int(not jobs.inspect(args.out, hdf5=args.fields))


def add_parser(sub):
    parent = sub.add_parser("fem", help="FEBio 4.13 で材料・接触試験と動解析ベンチマークを実行")
    actions = parent.add_subparsers(dest="action", required=True)
    convergence = actions.add_parser("converge", help="F09 の力伝達と分布の収束を別々に判定")
    convergence.add_argument("directories", nargs="+", type=Path)
    convergence.add_argument("--out", type=Path, required=True)
    bench = actions.add_parser("benchmark", help="動的接触 87 試行を集計して収束と実時間性を検査")
    bench.add_argument("directory", type=Path)
    bench.add_argument("--out", type=Path, required=True, help="新しい CSV ファイル")
    bench.add_argument("--collect-only", action="store_true", help="保存済みの一次出力から集計")
    bench.add_argument("--solver")
    bench.add_argument("--timeout", type=float, default=240)
    bench.add_argument("--vreg", type=float, help="正則化速度 [mm/s] を指定して接触修正版を使う")
    bench.add_argument(
        "--goal",
        choices=("stability", "realtime"),
        default="realtime",
        help="検算の合否だけを見る場合は stability。時間比は常に報告",
    )
    replay = actions.add_parser("view", help="F07〜F09 の検算済みデータを HTML で再生")
    replay.add_argument("directories", nargs="+", type=Path, help="検査済みバッチディレクトリ")
    replay.add_argument("--out", type=Path, required=True, help="保存する新しい .html")
    replay.add_argument(
        "--reference", action="append", type=Path, help="同条件の F09 立体参照解。異なる条件の参照は繰り返し指定可"
    )
    for action in ("prepare", "run"):
        p = actions.add_parser(action, help="入力作成" if action == "prepare" else "入力作成、求解、検査")
        p.add_argument("test", choices=["all", "M0", "M1", "probes", "contact", *VARIANTS, *CONTACT_TESTS])
        p.add_argument("--variant", help="単独の試験条件。speed は press / glide / reverse / sliding")
        p.add_argument(
            "--level",
            choices=["0", "1", "2", "3", "4", "all"],
            default="all",
            help="通常は粗 0、中 1、細 2。F09 は追加で細分 3・4 を選択可。all は 0〜2",
        )
        p.add_argument("--dt", type=float, default=0.001, help="speed と F07〜F09 の時間刻み [s]")
        p.add_argument("--steps", type=int, help="増分数（speed 100、F07〜F09 96）")
        p.add_argument("--vreg", type=float, help="正則化速度 [mm/s]。F07, F08 は 0.05、F09 は 0.12")
        p.add_argument("--pull", type=float, default=0.65, help="F09 深側の腱を引く最大荷重 [N]")
        p.add_argument("--cycles", type=int, default=1, help="F09 の引張周期数。--steps は 1 周期の増分数")
        p.add_argument(
            "--solid-layers",
            type=int,
            choices=(2, 4, 8),
            default=0,
            help="F09 の検証に限り、同じ厚みの HEX8 参照解を作る。省略時は同一シェルの両面接触",
        )
        p.add_argument(
            "--sheath-layers",
            type=int,
            choices=(2, 4, 8),
            default=0,
            help="F09 の二本の腱をシェルのまま保ち、腱鞘だけを HEX8 にする",
        )
        p.add_argument("--tendon-mu", type=float, default=0.08, help="F09 腱間の摩擦係数")
        p.add_argument("--sheath-mu", type=float, default=0.08, help="F09 腱と腱鞘の摩擦係数")
        p.add_argument(
            "--pulley-primary",
            choices=("sheath", "tendon"),
            default="sheath",
            help="F09 の腱鞘側の積分面。腱鞘下面（sheath）と浅側腱上面（tendon）の感度を比較",
        )
        p.add_argument("--sheath-scale", type=float, default=1.0, help="F09 腱鞘の基質 E と線維 ksi の倍率")
        p.add_argument("--damping", type=float, default=240.0, help="F09 質量比例減衰 [1/s]")
        p.add_argument("--penalty-scale", type=float, help="F09 の自動ペナルティ係数に掛ける倍率。既定は 2")
        p.add_argument("--max-augmentations", type=int, help="接触の拡張反復上限。F08・F09 は 240、他は 25")
        p.add_argument("--out", type=Path, required=True, help="新規出力先")
    solve = actions.add_parser("solve", help="prepare で作ったバッチの求解、検査")
    solve.add_argument("directory", type=Path)
    study = actions.add_parser("study", help="深側の腱だけを引く 12 条件を検査し、CSV と比較画面を作成")
    study.add_argument("directory", type=Path, help="試験用の新しいディレクトリ")
    study_mode = study.add_mutually_exclusive_group()
    study_mode.add_argument("--collect-only", action="store_true", help="既存の一次出力から再検査")
    study_mode.add_argument("--prepare-only", action="store_true", help="別 PC でまとめて実行する入力のみを作成")
    study.add_argument(
        "--extended", action="store_true", help="31 条件の再生と 3 条件の立体参照解。要素間の比較が許容外なら 1 を返す"
    )
    study.add_argument("--out", type=Path, help="新しい再生画面の出力先。既定は試験用ディレクトリ内の study.html")
    for p in (actions.choices["run"], solve, study):
        p.add_argument("--solver", help="febio4 のパス。Windows の WSL Ubuntu は wsl、接触修正版は wsl-contact")
        p.add_argument("--threads", type=int, default=4 if p is study else 1)
        p.add_argument("--timeout", type=float, help="1 試行の制限時間 [s]。F09 を含む場合 3600、それ以外は 180")
        p.add_argument("--fields", action="store_true", help="HDF5 を併せて出力（fem extra）")
    p = actions.add_parser("inspect", help="保存した一次出力で再検査")
    p.add_argument("directory", type=Path)
    p.add_argument("--fields", action="store_true", help="HDF5 を併せて出力（fem extra）")
    p = actions.add_parser("compare", help="二つの検査済みバッチの同一入力・観測値を比較")
    p.add_argument("--history", action="store_true", help="一次出力を再検査し、全観測量を増分ごとに比較")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--out", type=Path, required=True)
    parent.set_defaults(func=command)
