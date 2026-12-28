"""PIP 自由運動の荷重対照と、計算済みの変位からの再生。"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .. import jobs
from .drive import DriveCase
from .geometry import bones
from .mechanics import history
from .restraints import COLLATERALS, PASSIVE, PLATE
from .viewer import RESOLUTION, encode, numbers

CHANNELS = (
    "angle_deg",
    "fdp_input_N",
    "fds_each_input_N",
    "extensor_input_N",
    "fdp_tension_N",
    "fds_radial_tension_N",
    "fds_ulnar_tension_N",
    "central_tension_N",
    "band_radial_tension_N",
    "band_ulnar_tension_N",
    "a3_extension_mm",
    "fdp_a3_normal_N",
    "passive_moment_N_mm",
    *(key + suffix for key in PASSIVE for suffix in ("_moment_N_mm", "_max_stretch")),
)

SUPPORTS = ("all", "plate", "collaterals", "none")


def stiffness_cases(base):
    return [
        base,
        replace(base, extensor=base.extensor / 2),
        replace(base, plate_scale=2 * base.plate_scale, collateral_scale=2 * base.collateral_scale),
    ]


def run(args):
    if not 1 <= args.threads <= 64 or (args.timeout is not None and not 0 < args.timeout <= 86400):
        raise ValueError("スレッド数は 1〜64、制限時間は 0 秒超 86400 秒以下")
    out = args.out or args.directory / "analysis"
    if not args.prepare_only and out.exists():
        raise FileExistsError(f"既存の集計は上書きしません。--out で新しい出力先を指定してください {out}")
    options = dict(
        flexor=args.fdp,
        fds=args.fds,
        extensor=args.extensor,
        duration=args.duration,
        steps=args.steps,
        damping=args.damping,
        supports=args.supports,
        plate_scale=args.plate_scale,
        collateral_scale=args.collateral_scale,
        plate_contact=args.plate_contact,
    )
    options = {key: value for key, value in options.items() if value is not None}
    if args.collect_only:
        if options or args.compare or args.profile or args.extension_test or args.stiffness_test:
            raise ValueError("--collect-only の条件は保存された入力から取得します")
    else:
        if args.extension_test or args.stiffness_test:
            if options.keys() & {"supports", "flexor", "fds"}:
                raise ValueError("伸展の比較試験は屈筋を無荷重にし、支持条件を自動で指定します")
            if options.get("extensor") == 0:
                raise ValueError("伸展の比較試験は伸筋に正の荷重を指定してください")
            options.setdefault("steps", 50)
            options.setdefault("duration", 0.15)
            case = DriveCase(variant="extension", flexor=0, fds=0, **options)
        elif args.profile:
            if options.keys() & {"duration", "flexor", "fds", "extensor"}:
                raise ValueError("CSV と同時に荷重や解析時間は指定できません")
            case = DriveCase.from_csv(args.profile, **options)
        else:
            case = DriveCase(**options)
        cases = [case]
        if args.compare:
            cases.extend(replace(case, variant=key) for key in ("relax", "unloaded"))
        elif args.extension_test:
            cases = [replace(case, supports=key) for key in SUPPORTS]
        elif args.stiffness_test:
            cases = stiffness_cases(case)
        jobs.prepare(args.directory, cases)
        if args.prepare_only:
            print(args.directory / "batch.json")
            return True
        jobs.execute(args.directory, args.solver, args.threads, args.timeout)
    return collect(args.directory, out, fields=args.fields)


def comparison(times, cycle, relax, unloaded):
    """同じ時刻の出力同士を比較。自動細分の数やピーク位置に一致を要求しない。"""
    before = times <= 0.4 * times[-1]
    maximum = int(cycle.argmax())
    early = float(cycle[before][-1] - cycle[0])
    returned = float(cycle[maximum] - cycle[-1])
    delta = float(relax[-1] - cycle[-1])
    shared = float(np.max(abs(cycle[before] - relax[before])))
    rest = float(np.max(abs(unloaded)))
    # 機能確認の最小運動幅。入力生成には参照せず、関節の目標角度にも使わない。
    return dict(
        ok=bool(early > 1 and returned > 1 and delta > 1 and shared < 1e-3 and rest < 1e-4),
        initial_flexion_deg=early,
        extension_deg=returned,
        final_separation_deg=delta,
        common_input_difference_deg=shared,
        unloaded_drift_deg=rest,
    )


def extension_comparison(records):
    """同じ伸筋荷重下の伸展量、保持中の組織別復元モーメントと除荷後の戻りを確認する。"""
    metrics = {r["supports"]: r["metrics"] for r in records}
    peak = {k: metrics[k]["hyperextension_deg"] for k in SUPPORTS}
    reduction = {k: peak["none"] - peak[k] for k in SUPPORTS[:-1]}
    moment = {k: metrics[k]["hold_moment_N_mm"] for k in SUPPORTS}
    expected = {"all": PASSIVE, "plate": (PLATE,), "collaterals": COLLATERALS, "none": ()}
    recovery = metrics["all"]["rebound_deg"]
    # 動作の判定にのみ使う。入力デッキには角度の目標や限界値を渡さない。
    ok = (
        min(reduction.values()) > 0.1
        and peak["all"] < min(peak["plate"], peak["collaterals"])
        and recovery > 0.1
        and all(set(moment[k]) == set(expected[k]) for k in SUPPORTS)
        and all(value > 0 for row in moment.values() for value in row.values())
    )
    return dict(
        ok=ok,
        hyperextension_deg=peak,
        reduction_deg=reduction,
        rebound_deg=recovery,
        holding_elastic_moment_N_mm=moment,
    )


def stiffness_comparison(records):
    reference, half, stiff = (r["metrics"]["hyperextension_deg"] for r in records)
    return dict(
        ok=bool(reference > max(half, stiff) + 0.1 and min(half, stiff) > 0),
        reference_deg=reference,
        half_load_deg=half,
        double_fiber_stiffness_deg=stiff,
    )


def packet(trial):
    d = trial.deck
    shapes = {}
    for name, grid in history(d, trial.fields).items():
        faces = grid[:, [0, -1]]
        shapes[name] = dict(shape=faces.shape[1:4], data=encode(faces))
    return dict(
        variant=d.case.variant,
        supports=d.case.supports,
        plateScale=d.case.plate_scale,
        collateralScale=d.case.collateral_scale,
        times=numbers(d.times),
        damping=d.case.damping,
        series={key: numbers(trial.series[key]) for key in CHANNELS if key in trial.series},
        mesh=shapes,
    )


def write_html(path, packets):
    ct = [dict(name=b.name, v=b.vertices.round(5).ravel().tolist(), f=b.faces.ravel().tolist()) for b in bones()]
    data = json.dumps(
        dict(resolution=RESOLUTION, bones=ct, trials=packets), separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")
    folder = Path(__file__).with_name("viewer")
    html = (folder / "drive.html").read_text("utf8")
    for name in ("scene.js", "drive.js", "drive.css"):
        html = html.replace("/* " + name + " */", (folder / name).read_text("utf8"))
    with path.open("x", encoding="utf8", newline="\n") as fp:
        fp.write(html.replace("<!-- DATA -->", data))


def drive_batch(root):
    batch = list(jobs.batches(root))
    base = batch[0][1]
    if isinstance(base, DriveCase) and base.variant == "extension":
        cases = [c for _, c, _ in batch]
        if cases != [replace(base, supports=key) for key in SUPPORTS] and not (
            base.supports == "all" and cases == stiffness_cases(base)
        ):
            raise ValueError("過伸展試験の支持組織4条件または荷重・剛性の3条件が一致しません")
        return batch
    if not isinstance(base, DriveCase) or base.variant not in ("cycle", "custom"):
        raise ValueError("pip-drive で作成したバッチを指定してください")
    if len(batch) > 1:
        if base.variant != "cycle" or [c for _, c, _ in batch] != [
            replace(base, variant=v) for v in ("cycle", "relax", "unloaded")
        ]:
            raise ValueError("自由運動の対照条件が一致しません")
    return batch


def render(root, path):
    if path.suffix.lower() != ".html" or path.exists():
        raise ValueError("再生には新しい .html ファイル名を指定してください")
    packets = []
    for job, case, meta in drive_batch(root):
        result = jobs.read_trial(job, case, meta)
        if result.row["status"] != "completed":
            raise ValueError(f"{case.key} は未完了または検査不合格です")
        packets.append(packet(result))
        del result
    write_html(path, packets)


def collect(root, out, *, fields=False):
    batch = drive_batch(root)
    out.mkdir(parents=True, exist_ok=False)
    records, packets, paths = [], [], []
    with (out / "motion.csv").open("x", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["variant", "supports", "case_id", "plate_scale", "collateral_scale", "time_s", *CHANNELS])
        for job, case, meta in batch:
            result = jobs.read_trial(job, case, meta)
            records.append(
                dict(
                    result.row,
                    supports=case.supports,
                    plate_scale=case.plate_scale,
                    collateral_scale=case.collateral_scale,
                    damping=case.damping,
                )
            )
            if result.fields is not None:
                jobs.export(job, result.deck, result.fields, result.series, result.checks, fields)
            if result.row["status"] != "completed":
                print(case.key, result.row.get("reason") or result.row["violations"])
                continue
            d = result.deck
            paths.append(d.angles[d.base_indices])
            columns = [result.series[k] if k in result.series else [None] * len(d.times) for k in CHANNELS]
            for row in zip(d.times, *columns, strict=True):
                writer.writerow([case.variant, case.supports, case.key, case.plate_scale, case.collateral_scale, *row])
            packets.append(packet(result))
            print(
                f"{case.variant}/{case.supports}  {d.angles.min():.3f}..{d.angles.max():.3f} deg, end {d.angles[-1]:.3f} deg"
            )
            del result
    ok = len(paths) == len(batch)
    checks = None
    if ok and batch[0][1].variant == "extension":
        checks = extension_comparison(records) if len(paths) == 4 else stiffness_comparison(records)
    elif ok and len(paths) == 3:
        checks = comparison(batch[0][1].times, *paths)
    ok = ok and (checks is None or checks["ok"])
    jobs.save(out / "summary.json", dict(ok=ok, comparison=checks, jobs=records))
    if ok:
        write_html(out / "drive.html", packets)
        print(out / "drive.html")
    print(out / "summary.json", "PASS" if ok else "FAIL")
    return ok
