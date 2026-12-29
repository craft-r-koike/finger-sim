"""有限要素解析の CLI。デッキ生成と解析済みデータの検査には FEBio は不要。"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from . import jobs
from .model import CONTACT_TESTS, PROBES, VARIANTS, Case
from .pip import CONTACT_TANGENTS
from .pip import SUITES as PIP_SUITES
from .pip.model import COMPRESSION, CONTACT_POINTS, RECESSES, SUPPORT_GRADES, SUPPORT_PROFILES, PipCase


def _pip_inputs(args):
    if (
        args.sheath_layers
        or args.max_augmentations is not None
        or args.vreg is not None
        or args.steps is not None
        or (
            args.dt,
            args.pull,
            args.cycles,
            args.tendon_mu,
            args.sheath_mu,
            args.pulley_primary,
            args.damping,
        )
        != (0.001, 0.65, 1, 0.08, 0.08, "sheath", 240.0)
    ):
        raise ValueError("P01 では --angle、--increment、--solid-layers、--load、--mu を使ってください")
    return [
        PipCase(
            variant=args.variant or "intact",
            level=level,
            solid_layers=args.solid_layers,
            angle=args.angle,
            increment=args.increment,
            load=args.load,
            fds_load=args.fds_load,
            traction=args.traction,
            sheath_scale=args.sheath_scale,
            slip_x=args.slip_x,
            dynamic=args.dynamic,
            mu=args.mu,
            shift=args.attachment_shift,
            plate_travel=args.plate_travel,
            reverse=args.reverse,
            bone_level=args.bone_level,
            central_grid=args.central_grid,
            central_shell=args.central_shell,
            peripheral_shell=args.peripheral_shell,
            central_mount=args.central_mount,
            mount_substeps=args.mount_substeps,
            ls_check_jacobians=args.ls_check_jacobians,
            support_layers=args.support_layers,
            support_modulus=args.support_modulus,
            support_profile=args.support_profile,
            support_grade=args.support_grade,
            support_recess=args.support_recess,
            support_compression=args.support_compression,
            support_resolution=args.support_resolution,
            contact_points=args.contact_points,
            closed_bone=args.closed_bone,
            section_order=args.section_order,
            tensor_penalty=args.tensor_penalty,
            nominal_penalty=args.nominal_penalty,
            paired_contact=args.paired_contact,
            contact_tangent=args.contact_tangent,
            position_correction=args.position_correction,
            fdp_width_factor=args.fdp_width_factor,
            fdp_length_factor=args.fdp_length_factor,
            a3_refinement=args.a3_refinement,
            fdp_section=args.fdp_section,
            fds_edges=args.fds_edges,
            fds_edge_factor=args.fds_edge_factor,
            volar_grid=args.volar_grid,
            layer_spacing=args.layer_spacing,
            extensor_profile=args.extensor_profile,
            extension=args.extension,
            penalty=args.penalty_scale if args.penalty_scale is not None else 1.0,
        )
        for level in (range(3) if args.level == "all" else [int(args.level or 0)])
    ]


def _prepare_or_run(args, cases):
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


def command(args: argparse.Namespace) -> int:
    test = next(jobs.batches(args.directories[0]))[1].test if args.action in {"converge", "view"} else None
    if test == "PIP-free":
        if args.action != "view" or len(args.directories) != 1 or args.reference:
            raise ValueError("自由運動は pip-drive --compare で対照を同時作成し、view に 1 バッチ指定します")
        from .pip.drive_study import render

        render(args.directories[0], args.out)
        print(args.out)
        return 0
    if test == "P01":
        if args.action == "converge":
            from .pip.comparison import assess as assess_pip

            return int(not assess_pip(args.directories, args.out))
        from .pip.viewer import render as render_pip

        render_pip(args.directories + (args.reference or []), args.out)
        print(args.out)
        return 0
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
    if args.action == "ip-rom":
        from .pip.wide_study import run

        return int(not run(args))
    if args.action == "pip-drive":
        from .pip.drive_study import run

        return int(not run(args))
    if args.action == "pip-study":
        from .pip import study as pip_study

        if args.collect_only and args.suite:
            raise ValueError("--collect-only は既存の pip-input.json で試験群を特定します")
        if not 1 <= args.threads <= 64 or (args.timeout is not None and not 0 < args.timeout <= 86400):
            raise ValueError("スレッド数は 1〜64、制限時間は 0 秒超 86400 秒以下")
        if not args.prepare_only and (args.out or args.directory / "analysis").exists():
            raise ValueError("既存の PIP 集計結果を上書きしません。--out で新しい出力先を指定してください")
        if not args.collect_only:
            pip_study.prepare(args.directory, args.suite or "cycle")
            if args.prepare_only:
                print(args.directory / "pip-input.json")
                return 0
            jobs.execute(args.directory, args.solver, args.threads, args.timeout or 57600)
        return int(not pip_study.collect(args.directory, args.out or args.directory / "analysis", fields=args.fields))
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
    if args.test == "P01":
        return _prepare_or_run(args, _pip_inputs(args))
    if (
        args.bone_level
        or args.slip_x
        or args.traction != "parametric"
        or args.central_grid != "nested"
        or args.central_shell != "eas"
        or args.peripheral_shell != "eas"
        or args.central_mount != "clamp"
        or args.mount_substeps != 1
        or args.ls_check_jacobians
        or args.support_layers
        or args.support_modulus
        or args.support_profile != "uniform"
        or args.support_grade != "constant"
        or args.support_recess
        or args.support_compression
        or args.support_resolution != 8
        or args.contact_points != 4
        or args.closed_bone
        or args.section_order
        or args.tensor_penalty
        or args.nominal_penalty
        or args.paired_contact
        or args.contact_tangent != "standard"
        or args.position_correction
        or args.fdp_width_factor != 1
        or args.fdp_length_factor != 1
        or args.a3_refinement != 1
        or args.fdp_section != "mesh"
        or args.fds_edges != "base"
        or args.fds_edge_factor != 1
        or args.volar_grid != "native"
        or args.layer_spacing != "uniform"
        or args.extensor_profile != "surface"
        or args.extension
        or args.plate_travel != 3.3
        or (
            args.angle,
            args.increment,
            args.load,
            args.fds_load,
            args.dynamic,
            args.mu,
            args.attachment_shift,
            args.reverse,
        )
        != (90, 2.0, 1.0, 0.35, False, 0.0, 0.0, False)
    ):
        raise ValueError("PIP の角度・荷重・動摩擦条件には P01 を指定してください")
    args.level = args.level or "all"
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
    return _prepare_or_run(args, cases)


def add_parser(sub):
    parent = sub.add_parser("fem", help="FEBio 4.13 で材料・接触試験と動解析ベンチマークを実行")
    actions = parent.add_subparsers(dest="action", required=True)
    convergence = actions.add_parser("converge", help="F09 の力伝達・分布、または P01 の P02 収束判定")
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
    replay = actions.add_parser("view", help="F07〜F09、P01、PIP 自由運動の解析を HTML で再生")
    replay.add_argument("directories", nargs="+", type=Path, help="検査済みバッチディレクトリ")
    replay.add_argument("--out", type=Path, required=True, help="保存する新しい .html")
    replay.add_argument(
        "--reference",
        action="append",
        type=Path,
        help="同条件の F09 立体参照解、または P01 の照合用バッチ。繰り返し指定可",
    )
    for action in ("prepare", "run"):
        p = actions.add_parser(action, help="入力作成" if action == "prepare" else "入力作成、求解、検査")
        p.add_argument("test", choices=["all", "M0", "M1", "probes", "contact", "P01", *VARIANTS, *CONTACT_TESTS])
        p.add_argument(
            "--variant", help="P01 は intact / central-release / triangle-release / transverse-release / flexors"
        )
        pip = p.add_argument_group("P01 示指 PIP 関節")
        pip.add_argument("--angle", type=int, choices=(15, 90), default=90, help="屈曲の折り返し角度 [°]")
        pip.add_argument("--increment", type=float, choices=(0.5, 1.0, 2.0), default=2.0, help="最大角度増分 [°]")
        pip.add_argument("--load", type=float, default=1.0, help="背側共通把持部または掌側の FDP 張力 [N]")
        pip.add_argument("--fds-load", type=float, default=0.35, help="左右各 FDS 張力 [N]")
        pip.add_argument(
            "--slip-x", action="store_true", help="掌側の接触点で基節骨長軸に対する滑走の符号付き x 成分も保存"
        )
        pip.add_argument(
            "--traction",
            choices=("parametric", "area"),
            default="parametric",
            help="掌側の近位端面の荷重を要素座標または初期実面積で配分",
        )
        pip.add_argument("--dynamic", action="store_true", help="慣性を含む往復解析、基準角速度 90°/s")
        pip.add_argument("--mu", type=float, default=0.0, help="正則化した動摩擦係数。正値では --dynamic が必要")
        pip.add_argument("--attachment-shift", type=float, default=0.0, help="停止部を長手方向へ移す距離 [mm]")
        pip.add_argument(
            "--extensor-profile",
            choices=("surface", "fitted", "qian"),
            default="surface",
            help="中央索を骨表面に合わせる surface、断面を二次式で近似する fitted、その断面で中央索・側索を各 1.20 mm とする qian",
        )
        pip.add_argument("--plate-travel", type=float, default=3.3, help="90° での掌側板の仮定移動距離 [mm]")
        pip.add_argument("--central-shell", choices=("eas", "standard"), default="eas", help="中央索だけのシェル形式")
        pip.add_argument(
            "--peripheral-shell", choices=("eas", "standard"), default="eas", help="側索・靱帯のシェル形式"
        )
        pip.add_argument(
            "--central-mount",
            choices=("clamp", "edge", "tail", "footprint"),
            default="clamp",
            help="停止縁を両面固定、骨側だけ固定、付着域を延長して元の縁を両面固定、延長した骨側全面を固定",
        )
        pip.add_argument(
            "--ls-check-jacobians",
            action="store_true",
            help="立体で FEBio の直線探索中に反転を検査し、探索幅を半減して再試行",
        )
        pip.add_argument(
            "--mount-substeps",
            type=int,
            choices=(1, 2, 4, 8, 16, 32),
            default=1,
            help="規定した付着変位だけを細かく補間。角度増分と保存時刻を維持",
        )
        pip.add_argument(
            "--support-layers", type=int, choices=(0, 1, 2, 4, 8), default=0, help="中央索と P2 の仮想付着層の分割数"
        )
        pip.add_argument(
            "--support-modulus", type=int, choices=(0, 3, 6, 12), default=0, help="仮想付着層の基準体積平均弾性率 [MPa]"
        )
        pip.add_argument(
            "--support-profile", choices=SUPPORT_PROFILES, default="uniform", help="支持層の面内弾性率分布"
        )
        pip.add_argument(
            "--support-grade", choices=SUPPORT_GRADES, default="constant", help="厚さ方向に剛性を高くする側"
        )
        pip.add_argument(
            "--support-compression",
            type=float,
            choices=COMPRESSION,
            default=0.0,
            help="支持層の体積圧縮の指数（--compression 版）。0 は従来の構成則",
        )
        pip.add_argument(
            "--support-recess", type=float, choices=RECESSES, default=0.0, help="支持層近位壁の厚さに対する後退比"
        )
        pip.add_argument(
            "--support-resolution", type=int, choices=(8, 128, 2048), default=8, help="支持底面の適合分割数"
        )
        pip.add_argument(
            "--nominal-penalty", action="store_true", help="掌側立体で公称厚みと弾性率による固定係数を使用"
        )
        pip.add_argument(
            "--closed-bone", action="store_true", help="背側シェルで閉じた骨の外側からの投影を除外（--visibility 版）"
        )
        pip.add_argument(
            "--contact-points",
            type=int,
            choices=CONTACT_POINTS,
            default=4,
            help="主面の四角形ごとの接触積分点数。4 点以外は --quadrature 版を使用",
        )
        pip.add_argument(
            "--section-order",
            type=int,
            choices=(0, 2, 4, 8),
            default=0,
            help="立体の接触区間で各方向の積分点数を選択。0 は固定積分、2・4・8 は --section 版",
        )
        pip.add_argument(
            "--tensor-penalty", action="store_true", help="自動係数の工学せん断成分を補正（--quadrature 版）"
        )
        pip.add_argument(
            "--paired-contact", action="store_true", help="軟部組織の両側から区間積分（--paired 版、公称係数）"
        )
        pip.add_argument(
            "--contact-tangent",
            choices=CONTACT_TANGENTS,
            default="standard",
            help="両面積分の接線。従来、移動境界を追加、面内の微分のみ変更、両方（--variation 版）",
        )
        pip.add_argument(
            "--position-correction",
            action="store_true",
            help="両面積分の照合用に座標の丸め残差を追加（--precision 版）",
        )
        pip.add_argument(
            "--fds-edge-factor",
            type=int,
            choices=(1, 2, 4, 8, 16),
            default=1,
            help="FDS の接触側の縁に節点を集める分割倍率。1 は元の分割",
        )
        pip.add_argument(
            "--fdp-length-factor",
            type=int,
            choices=(1, 2, 4, 8, 16),
            default=1,
            help="FDP の断面と両側の外形を保つ長手の分割倍率",
        )
        pip.add_argument(
            "--fdp-width-factor", type=int, choices=(1, 2, 4, 8, 16), default=1, help="FDP だけの幅方向分割倍率"
        )
        pip.add_argument(
            "--layer-spacing",
            choices=("uniform", "graded"),
            default="uniform",
            help="立体の厚さ方向を等間隔に分割、または両表面に節点を寄せる（4 層以上）",
        )
        pip.add_argument(
            "--volar-grid",
            choices=("native", "coarse", "fine"),
            default="native",
            help="掌側の初期形状。各分割で再生成、L0 の面を細分、または L2 の節点を抽出",
        )
        pip.add_argument(
            "--a3-refinement", type=int, choices=(1, 2, 4), default=1, help="参照形状を維持して A3 のみ面内細分"
        )
        pip.add_argument(
            "--fdp-section",
            choices=("mesh", "facets", "analytic"),
            default="mesh",
            help="FDP の幅方向細分に伴い断面を再生成、既存面を細分、または解析法線で厚さを与える",
        )
        pip.add_argument(
            "--fds-edges",
            choices=("base", "refined", "rounded"),
            default="base",
            help="FDS の両縁を通常分割、細分、または細分して滑らかな肩を付ける",
        )
        pip.add_argument(
            "--central-grid",
            choices=("nested", "cosine", "uniform"),
            default="nested",
            help="中央索の幅方向を各辺二分、旧分割 cosine、または等間隔 uniform にする",
        )
        pip.add_argument(
            "--bone-level", type=int, choices=(0, 1, 2), default=0, help="骨頭の接触三角形を形状を保って 0〜2 回細分"
        )
        pip.add_argument("--extension", type=int, choices=(0, 4), default=0, help="近位側の領域延長 [mm]")
        pip.add_argument("--reverse", action="store_true", help="接触の主面と相手面を入れ替える")
        p.add_argument(
            "--level",
            choices=["0", "1", "2", "3", "4", "all"],
            default=None,
            help="粗 0、中 1、細 2。F09 はさらに 3・4。既定は P01 が 0、その他は all (0〜2)",
        )
        p.add_argument("--dt", type=float, default=0.001, help="speed と F07〜F09 の時間刻み [s]")
        p.add_argument("--steps", type=int, help="増分数（speed 100、F07〜F09 96）")
        p.add_argument("--vreg", type=float, help="正則化速度 [mm/s]。F07, F08 は 0.05、F09 は 0.12")
        p.add_argument("--pull", type=float, default=0.65, help="F09 深側の腱を引く最大荷重 [N]")
        p.add_argument("--cycles", type=int, default=1, help="F09 の引張周期数。--steps は 1 周期の増分数")
        p.add_argument(
            "--solid-layers",
            type=int,
            choices=(2, 4, 8, 16, 32),
            default=0,
            help="F09・P01 の同じ厚みの HEX8 参照解。16・32 層は P01 のみ。省略時はシェルの両面接触",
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
        p.add_argument("--sheath-scale", type=float, default=1.0, help="F09 腱鞘・P01 の A3 の基質 E と線維 ksi の倍率")
        p.add_argument("--damping", type=float, default=240.0, help="F09 質量比例減衰 [1/s]")
        p.add_argument("--penalty-scale", type=float, help="ペナルティ倍率。既定は F09 が 2、P01 が 1")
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
    pips = actions.add_parser("pip-study", help="PIP の対照実験・収束試験と角度別の計測値、再生画面を作成")
    pips.add_argument("directory", type=Path, help="入力と計算結果を置くディレクトリ")
    pips.add_argument(
        "--suite",
        choices=PIP_SUITES,
        help="15° 予備試験 small、90° 荷重対照 cycle（既定）、符号付き滑走 slip、初回の全試験 full、中央索 insertion、面圧 pressure、両方の再試験 refinement、接触区間の分割積分 sections、仮想付着層 support、断面と接触係数 profiles、厚さ 16 層までの追加照合 thickness、掌側の 32 層までの検査 volar_layers、共通節点の形状 grids、表面近くの厚さ方向の細分 grading、FDS の自由縁と接触倍率 edges、規定変位の補間 mounts、主面入替 directions、支持面の適合 fitting、支持層の剛性分布 enthesis、深指屈筋腱の幅方向細分 widths、両面積分 paired、近位壁の形状 recess、接触の接線 variation、支持層の体積圧縮 compression、FDP の長手方向分割 lengths、支持層の等容変形 distortion、出力精度 precision、掌側の厚さ 2〜32 層 volar_layers、等間隔と非等間隔の独立比較 volar_grading、背側の支持条件別の厚さ比較 dorsal_layers、付着解除と荷重移動 attachment_controls、骨面へ再登録した浅指屈筋腱の外縁細分 fds_margin、厚さ・接触係数と出力精度 precision_controls、両面積分で厚さ方向を細分する paired_layers、再登録した浅指屈筋腱と両面積分の組合せ paired_margin、中央索の支持条件別の 64 層 footprint_layers、深指屈筋腱の長手方向 16 倍 fdp_length、両面積分の角度刻みと厚さ paired_steps、FDP の基準面と厚さベクトル section_components",
    )
    pip_mode = pips.add_mutually_exclusive_group()
    pip_mode.add_argument("--prepare-only", action="store_true", help="試験計画と入力を作成")
    pip_mode.add_argument("--collect-only", action="store_true", help="試験計画に従い XPLT とログから再集計")
    pips.add_argument("--out", type=Path, help="新しい集計ディレクトリ。省略時は入力下の analysis")
    drive = actions.add_parser("pip-drive", help="腱張力から PIP 単独または PIP・DIP の自由運動を求める")
    drive.add_argument("directory", type=Path, help="入力と計算結果を置く新しいディレクトリ")
    drive.add_argument("--dip", action="store_true", default=None, help="末節骨・終止腱を含む PIP・DIP 二関節モデル")
    drive.add_argument("--dip-damping", type=float, help="DIP の相対回転の受動減衰 [N mm s/rad]（既定 0.65）")
    drive.add_argument("--dip-supports", choices=("all", "local", "plate", "collaterals", "orl", "none"),
                       help="DIP 掌側板・側副靱帯と斜支靱帯（既定 all）。local は斜支靱帯だけを外す")
    drive.add_argument("--fdp", type=float, help="深指屈筋腱の最大近位荷重 [N]（既定 0.60、--orl-test は 0.42）")
    drive.add_argument("--fds", type=float, help="浅指屈筋腱の一束あたりの最大近位荷重 [N]（既定 0.18、--orl-test は 0.32）")
    drive.add_argument("--extensor", type=float, help="伸筋の共通把持部の最大近位荷重 [N]（既定 0.68）")
    drive.add_argument("--duration", type=float, help="荷重履歴の長さ [s]（既定 0.24）")
    drive.add_argument("--steps", type=int, help="時間増分数（既定 80、自動細分あり）")
    drive.add_argument("--damping", type=float, help="受動回転ダンパ [N mm s/rad]（既定 1.2）")
    drive.add_argument("--supports", choices=("all", "plate", "collaterals", "none"),
                       help="PIP の掌側板と左右の側副靱帯、掌側板のみ、側副靱帯のみ、両方なし（既定 all）")
    drive.add_argument("--plate-scale", type=float, help="掌側板の引張線維の剛性倍率（既定 1）")
    drive.add_argument("--collateral-scale", type=float, help="左右の側副靱帯の引張線維の剛性倍率（既定 1）")
    drive.add_argument("--plate-contact", choices=("fds", "plate"), help="浅指屈筋腱と掌側板の接触主面（既定 fds）")
    protocol = drive.add_mutually_exclusive_group()
    protocol.add_argument("--orl-test", action="store_true",
                          help="浅指屈筋腱だけを緩める試験と保持対照を、斜支靱帯の有無で比較")
    protocol.add_argument("--stiffness-test", action="store_true",
                          help="両組織を付けたまま基準、伸筋半荷重、引張線維の剛性2倍を比較")
    protocol.add_argument("--extension-test", action="store_true",
                          help="伸筋だけを引いて保持・除荷し、掌側板と側副靱帯の有無を4条件で比較")
    protocol.add_argument("--compare", action="store_true", help="伸筋低荷重と無荷重、二関節ではさらに FDP 半荷重を比較")
    protocol.add_argument("--profile", type=Path, help="時刻・FDP・FDS 各束・伸筋の荷重 CSV")
    mode = drive.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="入力だけを作成")
    mode.add_argument("--collect-only", action="store_true", help="保存済みの一次出力から再検査・再生画面生成")
    drive.add_argument("--out", type=Path, help="集計用の新規ディレクトリ（既定は入力下の analysis）")
    rom = actions.add_parser("ip-rom", help="PIP・DIP の広域自由運動。全軟組織を厚さ方向 2 層の HEX8 で解く")
    rom.add_argument("directory", type=Path, help="入力と計算結果を置く新しいディレクトリ")
    rom.add_argument(
        "--loading",
        choices=("release", "hold", "unloaded", "pulse"),
        help="総指伸筋を終盤に緩める、保持、無荷重、または全腱鞘で屈筋荷重を短くする試験",
    )
    rom.add_argument("--extensor", type=float, help="総指伸筋の共通腱を引く最大荷重 [N]（0 は伸筋無荷重）")
    rom.add_argument("--hood-e", type=float, help="感度比較用の共通腱の基質ヤング率 [MPa]")
    rom.add_argument(
        "--pip-profile",
        choices=("palmar", "geometry", "original"),
        help="PIP 支持組織の条件。掌側へ移した付着と新材料、形状変更のみ、または旧条件",
    )
    rom.add_argument("--dip-plate", choices=("palmar", "original"), help="DIP 掌側板の新旧比較")
    rom.add_argument("--sheath", choices=("legacy", "branch", "full"), help="従来の案内、共通 FDS 対照、A1〜A5・C1〜C3 の全腱鞘")
    rom.add_argument(
        "--allow-penetration", type=float, nargs="?", const=0.04, metavar="K",
        help="連続した全8部位の屈曲専用試験。接触は維持し貫入は記録。鞘と腱のペナルティ [N/mm³]、既定 0.04",
    )
    rom.add_argument(
        "--sheath-section",
        choices=("base", "rounded", "fine", "flared"),
        help="全腱鞘の断面比較。標準、FDP の丸み、幅方向の細分、関節部と出口の拡張",
    )
    rom.add_argument("--steps", type=int, help="時間刻みの感度検査用の基本増分数")
    rom.add_argument("--duration", type=float, help="動解析の終了時刻 [s]。荷重の立ち上がり時刻は共通")
    mode = rom.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="入力だけを作成")
    mode.add_argument("--collect-only", action="store_true", help="保存済みの一次出力を再検査・再生")
    for p in (actions.choices["run"], solve, study, pips, drive, rom):
        p.add_argument("--solver", help="febio4 のパス。Windows の WSL Ubuntu は wsl、接触修正版は wsl-contact")
        p.add_argument("--threads", type=int, default=4 if p in (study, pips, drive, rom) else 1)
        p.add_argument(
            "--timeout",
            type=float,
            help="1 試行の制限時間 [s]。pip-study は 57600、P01・pip-drive・ip-rom は 14400、F09 は 3600、その他は 180",
        )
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
