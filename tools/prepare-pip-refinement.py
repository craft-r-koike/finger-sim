"""重複する PIP の計算を一度にまとめる。集計時は元の試験群と順序に戻す。"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from fingersim.fem import jobs, worker
from fingersim.fem.pip.study import inspect_source, manifest, mesh_selection, plan, report

GROUPS = ("refinement", "sections", "support", "profiles")
ADDITIONAL = ("thickness", "grids")
GRADED = GROUPS + ADDITIONAL + ("grading",)
WITH_EDGES = GRADED + ("edges",)
WITH_MOUNTS = WITH_EDGES + ("mounts",)
WITH_DIRECTIONS = WITH_MOUNTS + ("directions",)
WITH_FITTING = WITH_DIRECTIONS + ("fitting",)
WITH_ENTHESIS = WITH_FITTING + ("enthesis",)
WITH_WIDTHS = WITH_ENTHESIS + ("widths",)
WITH_PAIRED = WITH_WIDTHS + ("paired",)
WITH_RECESS = WITH_PAIRED + ("recess",)
WITH_VARIATION = WITH_RECESS + ("variation",)
WITH_COMPRESSION = WITH_VARIATION + ("compression",)
WITH_LENGTHS = WITH_COMPRESSION + ("volar_layers", "lengths")
WITH_DISTORTION = WITH_LENGTHS + ("distortion",)
WITH_PRECISION = WITH_DISTORTION + ("precision",)
WITH_VOLAR_GRADING = WITH_PRECISION + ("volar_grading",)
WITH_DORSAL_LAYERS = WITH_VOLAR_GRADING + ("dorsal_layers",)
WITH_ATTACHMENT_CONTROLS = WITH_DORSAL_LAYERS + ("attachment_controls",)
WITH_FDS_MARGIN = WITH_ATTACHMENT_CONTROLS + ("fds_margin",)
WITH_PRECISION_CONTROLS = WITH_FDS_MARGIN + ("precision_controls",)
WITH_PAIRED_LAYERS = WITH_PRECISION_CONTROLS + ("paired_layers",)
WITH_PAIRED_MARGIN = WITH_PAIRED_LAYERS + ("paired_margin",)
WITH_FOOTPRINT_LAYERS = WITH_PAIRED_MARGIN + ("footprint_layers",)
WITH_FDP_LENGTH = WITH_FOOTPRINT_LAYERS + ("fdp_length",)
WITH_PAIRED_STEPS = WITH_FDP_LENGTH + ("paired_steps",)
WITH_SECTION_COMPONENTS = WITH_PAIRED_STEPS + ("section_components",)


def batches():
    """準備と収集で共通の拡張順。先行する実験の入力も読み戻せるようにする。"""
    return (
        GROUPS,
        GROUPS + ADDITIONAL,
        GRADED,
        WITH_EDGES,
        WITH_MOUNTS,
        WITH_DIRECTIONS,
        WITH_FITTING,
        WITH_ENTHESIS,
        WITH_WIDTHS,
        WITH_PAIRED,
        WITH_RECESS,
        WITH_VARIATION,
        WITH_COMPRESSION,
        WITH_LENGTHS,
        WITH_DISTORTION,
        WITH_PRECISION,
        WITH_VOLAR_GRADING,
        WITH_DORSAL_LAYERS,
        WITH_ATTACHMENT_CONTROLS,
        WITH_FDS_MARGIN,
        WITH_PRECISION_CONTROLS,
        WITH_PAIRED_LAYERS,
        WITH_PAIRED_MARGIN,
        WITH_FOOTPRINT_LAYERS,
        WITH_FDP_LENGTH,
        WITH_PAIRED_STEPS,
        WITH_SECTION_COMPONENTS,
    )


def union(groups=None):
    cases = {}
    for suite in GROUPS if groups is None else groups:
        for c in plan(suite).values():
            if cases.setdefault(c.key, c) != c:
                raise ValueError(f"同じ ID に異なる入力があります {c.key}")
    return cases


def prepare(
    root,
    *,
    extended=False,
    graded=False,
    edges=False,
    mounts=False,
    directions=False,
    fitting=False,
    enthesis=False,
    widths=False,
    paired=False,
    recess=False,
    variation=False,
    compression=False,
    lengths=False,
    distortion=False,
    precision=False,
    volar_grading=False,
    dorsal_layers=False,
    attachment_controls=False,
    fds_margin=False,
    precision_controls=False,
    paired_layers=False,
    paired_margin=False,
    footprint_layers=False,
    fdp_length=False,
    paired_steps=False,
    section_components=False,
):
    selection = (
        True,
        extended,
        graded,
        edges,
        mounts,
        directions,
        fitting,
        enthesis,
        widths,
        paired,
        recess,
        variation,
        compression,
        lengths,
        distortion,
        precision,
        volar_grading,
        dorsal_layers,
        attachment_controls,
        fds_margin,
        precision_controls,
        paired_layers,
        paired_margin,
        footprint_layers,
        fdp_length,
        paired_steps,
        section_components,
    )
    groups = [g for enabled, g in zip(selection, batches(), strict=True) if enabled][-1]
    cases = union(groups)
    jobs.prepare(root, list(cases.values()))
    jobs.save(root / "pip-groups.json", {name: manifest(name) for name in groups})
    print(root, len(cases))


def link_or_copy(source, target):
    # 一次出力は読み取り専用として再利用する。解析済みの CSV などはコピーしない。
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"通常ファイルが必要です {source}")
    try:
        os.link(source, target)
    except OSError:
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def groups_for(root):
    plans = json.loads((root / "pip-groups.json").read_text("utf8"))
    for groups in batches():
        if set(plans) == set(groups) and plans == {name: manifest(name) for name in groups}:
            return groups
    raise ValueError("再試験の計画が一致しません")


def inputs(root):
    groups = groups_for(root)
    entries = {c.key: (job, c, meta) for job, c, meta in jobs.batches(root)}
    if {key: c for key, (_, c, _) in entries.items()} != union(groups):
        raise ValueError("再試験の入力条件が一致しません")
    return entries


def collect(root, out, *, order=None):
    """複数群で重なる XPLT を一度だけ検査する。CSV からの復元や中間キャッシュは使わない。"""
    entries = inputs(root)
    groups = groups_for(root)
    out.mkdir(parents=True, exist_ok=False)
    pending = {suite: set(manifest(suite)["cases"].values()) for suite in groups}
    meshes = {plan(suite)[name].key for suite in groups for name in mesh_selection(suite)}
    results, passed = {}, {}
    for key in order(entries.copy()) if order else tuple(entries):
        if key not in entries:
            raise ValueError(f"未知または重複した試行です {key}")
        job, case, meta = entries.pop(key)
        jobs.verify_registration(job, meta)
        result = inspect_source(job, case, meta, fields=False, mesh=key in meshes, suite="refinement")
        if result.obs.series and not result.bounds:
            raise ValueError(f"法線貫入を検査していません {key}")
        results[key] = result
        print(key, result.obs.row["status"], len(entries), flush=True)
        for suite, group in pending.items():
            group.discard(key)
            if group or suite in passed:
                continue
            target = out / suite
            target.mkdir()
            passed[suite] = report(suite, results, target)
            needed = {k for s in groups if s not in passed for k in manifest(s)["cases"].values()}
            results = {k: item for k, item in results.items() if k in needed}
    if entries or set(passed) != set(groups):
        raise ValueError("再試験の一次出力が不足しています")
    return all(passed.values())


def resolve_names(groups, names):
    choices = {}
    for suite in groups:
        for label, c in plan(suite).items():
            for key in (label, c.key):
                if choices.setdefault(key, c.key) != c.key:
                    raise ValueError(f"試行名が試験群の間で重複しています {label}")
    selected = []
    for name in names:
        if name not in choices or choices[name] in selected:
            raise ValueError(f"試行が未知または重複しています {name}")
        selected.append(choices[name])
    return selected


def view(root, out, names):
    """一括収集で形状を省く高密度な立体も、指定した条件間で実際の全表面を照合できる。"""
    from fingersim.fem.pip import viewer
    from fingersim.fem.pip.comparison import Observation

    if out.suffix.lower() != ".html" or out.exists():
        raise ValueError("新規の .html の出力先を指定してください")
    entries = inputs(root)
    records, packets = [], []
    for key in resolve_names(groups_for(root), names):
        job, case, meta = entries[key]
        jobs.verify_registration(job, meta)
        trial = jobs.read_trial(job, case, meta)
        observation = Observation.from_trial(trial)
        if observation.series and not trial.normal_bounds:
            raise ValueError(f"法線貫入を検査していません {key}")
        records.append(observation)
        packets.append(viewer.packet(trial, observation))
        print(key, observation.row["status"], flush=True)
        del trial
    viewer.write_html(out, records, packets)


def separate(root, target, suite):
    inputs(root)
    if suite not in groups_for(root):
        raise ValueError("この入力に含まれない試験群です")
    spec = manifest(suite)
    # 古いバッチを読み込んだときも集計の順序はコードで決める。
    keys = list(manifest(suite)["cases"].values())
    files = {}
    for key in keys:
        job = root / key
        record = json.loads((job / "worker.json").read_text("utf8"))
        if not set(record["files"]) <= {"console.txt", "solve.log", "solve.xplt"}:
            raise ValueError("未知の一次出力ファイルです")
        items = ["case.json", "input/model.feb", "input/registration.json", "worker.json"]
        if (job / "launch.json").is_file():
            items.append("launch.json")
        meta = json.loads((job / "case.json").read_text("utf8"))
        if worker.digest(job / "input/model.feb") != meta["input_sha256"]:
            raise ValueError(f"入力のハッシュ不一致 {key}")
        for name, digest in record["files"].items():
            if worker.digest(job / "raw" / name) != digest:
                raise ValueError(f"一次出力のハッシュ不一致 {key}/{name}")
            items.append(f"raw/{name}")
        files[key] = items
    target.mkdir(parents=True, exist_ok=False)
    for key, names in files.items():
        (target / key / "input").mkdir(parents=True)
        (target / key / "raw").mkdir()
        for name in names:
            link_or_copy(root / key / name, target / key / name)
    jobs.save(target / "batch.json", dict(format=1, jobs=keys))
    jobs.save(target / "pip-input.json", spec)
    print(target, len(keys))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    action = p.add_mutually_exclusive_group()
    action.add_argument("--extended", action="store_true", help="厚さ 16 層と共通参照形状の追加検査も入力に含める")
    action.add_argument("--graded", action="store_true", help="--extended に表層の厚さ方向細分も加える")
    action.add_argument("--edges", action="store_true", help="--graded に FDS 自由縁の形状と接触係数の交差試験を加える")
    action.add_argument("--mounts", action="store_true", help="--edges に規定変位の補間だけを変えた試験を加える")
    action.add_argument("--fitting", action="store_true", help="--directions に支持底面の適合分割の試験を加える")
    action.add_argument("--enthesis", action="store_true", help="--fitting に仮想付着層の弾性率分布の試験を加える")
    action.add_argument("--directions", action="store_true", help="--mounts に全接触対で係数をそろえた主面入替を加える")
    action.add_argument("--widths", action="store_true", help="--enthesis に FDP の幅を最大 320 列に分ける試験を加える")
    action.add_argument("--paired", action="store_true", help="--widths に両面の区間積分を加える")
    action.add_argument("--recess", action="store_true", help="--paired に支持層の近位壁の形状を加える")
    action.add_argument(
        "--lengths", action="store_true", help="--compression に掌側の厚さ 32 層と FDP の長手方向細分を加える"
    )
    action.add_argument("--precision", action="store_true", help="--distortion に変位保存の照合を加える")
    action.add_argument("--distortion", action="store_true", help="--lengths に支持層の等容変形の試験を加える")
    action.add_argument("--compression", action="store_true", help="--variation に支持層の体積圧縮の試験を加える")
    action.add_argument("--variation", action="store_true", help="--recess に接触域の移動と接触接線の試験を加える")
    action.add_argument("--volar-grading", action="store_true", help="--precision に掌側の非等間隔 32 層を加える")
    action.add_argument("--dorsal-layers", action="store_true", help="--volar-grading に背側の 32 層を加える")
    action.add_argument(
        "--attachment-controls", action="store_true", help="--dorsal-layers に補正した接触で付着を外す対照を加える"
    )
    action.add_argument(
        "--fds-margin", action="store_true", help="--attachment-controls に FDS の接触側の外縁細分を加える"
    )
    action.add_argument("--separate", choices=batches()[-1], help="求解後の一次出力を一つの試験群に戻す")
    action.add_argument(
        "--precision-controls", action="store_true", help="--fds-margin に厚さ・面剛性と変位の出力精度の対照を加える"
    )
    action.add_argument(
        "--paired-layers", action="store_true", help="--precision-controls に両面積分の厚さ 16・32 層の対照を加える"
    )
    action.add_argument(
        "--paired-margin", action="store_true", help="--paired-layers に両面積分と FDS の外縁細分の組合せを加える"
    )
    action.add_argument(
        "--footprint-layers", action="store_true", help="--paired-margin に中央索の直接面支持と対照の 64 層を加える"
    )
    action.add_argument(
        "--fdp-length", action="store_true", help="--footprint-layers に掌側の FDP 長手 4・8・16 倍の照合を加える"
    )
    action.add_argument("--paired-steps", action="store_true", help="--fdp-length に両側積分の 2° と 0.5° を加える")
    action.add_argument(
        "--section-components",
        action="store_true",
        help="--paired-steps に FDP の基準面と厚さ方向を分ける 4 形状を加える",
    )
    action.add_argument("--collect", action="store_true", help="全試験群で共有する一次出力を一括検査して集計")
    action.add_argument("--view", nargs="+", metavar="試行名", help="指定した試行名または ID の全表面を 3D で比較")
    p.add_argument("--out", type=Path, help="集計・分離用の新規ディレクトリ、または --view 用の新規 HTML")
    args = p.parse_args()
    if bool(args.separate or args.collect or args.view) != bool(args.out):
        p.error("--separate、--collect、--view のいずれかと --out は同時に指定してください")
    if args.collect:
        if not collect(args.root, args.out):
            raise SystemExit(1)
    elif args.view:
        view(args.root, args.out, args.view)
    elif args.separate:
        separate(args.root, args.out, args.separate)
    else:
        prepare(
            args.root,
            extended=args.extended,
            graded=args.graded,
            edges=args.edges,
            mounts=args.mounts,
            directions=args.directions,
            fitting=args.fitting,
            enthesis=args.enthesis,
            widths=args.widths,
            paired=args.paired,
            recess=args.recess,
            variation=args.variation,
            compression=args.compression,
            lengths=args.lengths,
            distortion=args.distortion,
            precision=args.precision,
            volar_grading=args.volar_grading,
            dorsal_layers=args.dorsal_layers,
            attachment_controls=args.attachment_controls,
            fds_margin=args.fds_margin,
            precision_controls=args.precision_controls,
            paired_layers=args.paired_layers,
            paired_margin=args.paired_margin,
            footprint_layers=args.footprint_layers,
            fdp_length=args.fdp_length,
            paired_steps=args.paired_steps,
            section_components=args.section_components,
        )


if __name__ == "__main__":
    main()
