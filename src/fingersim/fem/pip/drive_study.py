"""PIP 単独・PIP と DIP の自由運動の荷重対照と、計算済みの変位からの再生。"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .. import jobs
from .drive import FDS_SWITCH, FDS_TEST, DriveCase
from .geometry import bones, dip_origin
from .ip_restraints import LOCAL, ORL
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
DIP_CHANNELS = (
    "pip_angle_deg",
    "dip_angle_deg",
    "dip_axis_error_mm",
    "dip_bone_clearance_mm",
    "fdp_distal_tension_N",
    "terminal_tension_N",
    "fdp_dip_moment_N_mm",
    "terminal_dip_moment_N_mm",
    "fdp_max_stretch",
    "terminal_max_stretch",
    "dip_passive_moment_N_mm",
    *(key + suffix for key in LOCAL for suffix in ("_moment_N_mm", "_max_stretch")),
    "orl_tension_N",
    "orl_band_pull_N",
    *(key + suffix for key in ORL for suffix in ("_tension_N", "_band_pull_N", "_extension_mm", "_end_distance_mm")),
)

SUPPORTS = ("all", "plate", "collaterals", "none")


def drive_cases(base):
    variants = ("relax", "unloaded", "half-fdp") if base.dip else ("relax", "unloaded")
    return [base, *(replace(base, variant=key) for key in variants)]


def orl_cases(base):
    # FDS の荷重と斜支靱帯以外は共通。DIP 局所の支持は 4 条件とも保つ。
    return [replace(base, variant=variant, dip_supports=config) for config in ("all", "local") for variant in FDS_TEST]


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
        dip=args.dip,
        dip_damping=args.dip_damping,
        dip_supports=args.dip_supports,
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
        if options or args.compare or args.profile or args.extension_test or args.stiffness_test or args.orl_test:
            raise ValueError("--collect-only の条件は保存された入力から取得します")
    else:
        if args.orl_test:
            if args.dip_supports is not None:
                raise ValueError("--orl-test は DIP の支持条件を自動で組みます")
            options["dip"] = True
            options.setdefault("flexor", 0.42)
            options.setdefault("fds", 0.32)
        if (args.dip_damping is not None or args.dip_supports is not None) and not options.get("dip"):
            raise ValueError("DIP の設定には --dip が必要です")
        if options.get("dip") and not args.prepare_only and find_spec("igl") is None:
            raise ValueError("DIP の骨と腱の検査には uv run --extra fem fingersim fem pip-drive を使ってください")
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
        if args.orl_test:
            cases = orl_cases(case)
        elif args.compare:
            cases = drive_cases(case)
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


def coupled_comparison(times, cycle, relax, unloaded, half):
    """同一格子で両関節の往復、末節骨への伝達、FDP だけを変えたときの独立性を調べる。"""
    trials = (cycle, relax, unloaded)
    pip = comparison(times, *(r["pip_angle_deg"] for r in trials))
    dip = comparison(times, *(r["dip_angle_deg"] for r in trials))
    switch = np.flatnonzero(times <= 0.4 * times[-1])[-1]
    p, q = cycle["pip_angle_deg"], cycle["dip_angle_deg"]
    # 両方が同時に屈曲・伸展した区間の角度変化を集計する。
    dp, dq = np.diff(p), np.diff(q)
    flex = float(np.maximum(0, np.minimum(dp, dq)).sum())
    extend = float(np.maximum(0, np.minimum(-dp, -dq)).sum())
    # 同じ PIP 姿勢に最初に到達したときの DIP を比較。補間は検査時に限る。
    common = float(min(p[switch], half["pip_angle_deg"][switch]))

    def at_common(r):
        a, b = r["pip_angle_deg"], r["dip_angle_deg"]
        i = np.flatnonzero(a >= common)[0]
        if not i:
            return float(b[0])
        return float(np.interp(common, a[i - 1 : i + 1], b[i - 1 : i + 1]))

    full_dip, half_dip = at_common(cycle), at_common(half)
    difference = full_dip - half_dip
    reduction = float(q[switch] - half["dip_angle_deg"][switch])
    # 末節骨の付着反力の向きと、伸筋の増荷で側索から終止腱へ届く張力の変化。
    pull = float(cycle["fdp_dip_moment_N_mm"][switch])
    return_pull = float(cycle["terminal_dip_moment_N_mm"][-1])
    tensions = {
        name: float(cycle[name + "_tension_N"][-1] - relax[name + "_tension_N"][-1])
        for name in ("band_radial", "band_ulnar", "terminal")
    }
    return dict(
        ok=bool(
            pip["ok"]
            and dip["ok"]
            and min(flex, extend, reduction, common) > 1
            and difference > 0.25
            and pull > 0
            and return_pull < 0
            and min(tensions.values()) > 0
        ),
        pip=pip,
        dip=dip,
        simultaneous_flexion_deg=flex,
        simultaneous_extension_deg=extend,
        half_fdp_reduction_deg=reduction,
        matched_pip_deg=common,
        dip_at_matched_pip_deg=dict(cycle=full_dip, half_fdp=half_dip),
        dip_difference_at_matched_pip_deg=difference,
        flexion_fdp_moment_N_mm=pull,
        final_terminal_moment_N_mm=return_pull,
        final_tension_increase_N=tensions,
    )


def orl_comparison(times, release, hold, local_release, local_hold):
    """FDS だけを緩めた効果と、そこから斜支靱帯を外したときの差を同一時刻で測る。"""
    start = round((len(times) - 1) * FDS_SWITCH)

    def effect(moving, fixed):
        p, q = moving["pip_angle_deg"], moving["dip_angle_deg"]
        shared = max(
            float(np.max(abs(moving[k][: start + 1] - fixed[k][: start + 1])))
            for k in ("pip_angle_deg", "dip_angle_deg")
        )
        # この時刻以降も荷重が一定なのは DIP をまたぐ FDP と伸筋。
        matched = all(
            np.array_equal(moving[k], fixed[k]) and np.ptp(moving[k][start:]) < 1e-12
            for k in ("fdp_input_N", "extensor_input_N")
        )
        fds, baseline = moving["fds_each_input_N"], fixed["fds_each_input_N"]
        matched &= (
            np.array_equal(fds[: start + 1], baseline[: start + 1])
            and np.ptp(baseline[start:]) < 1e-12
            and fds[-1] < baseline[-1]
        )
        both = np.maximum(0, np.minimum(-np.diff(p[start:]), -np.diff(q[start:])))
        return dict(
            common_input_difference_deg=shared,
            only_fds_changed=bool(matched),
            pip_extension_deg=float(p[start] - p[-1]),
            dip_extension_deg=float(q[start] - q[-1]),
            simultaneous_extension_deg=float(both.sum()),
            pip_effect_deg=float(fixed["pip_angle_deg"][-1] - p[-1]),
            dip_effect_deg=float(fixed["dip_angle_deg"][-1] - q[-1]),
        )

    linked, local = effect(release, hold), effect(local_release, local_hold)
    matched_inputs = all(
        np.array_equal(with_band[key], without_band[key])
        for key in ("fdp_input_N", "fds_each_input_N", "extensor_input_N")
        for with_band, without_band in ((release, local_release), (hold, local_hold))
    )
    extra = linked["dip_effect_deg"] - local["dip_effect_deg"]
    tension = float(release["orl_tension_N"][-1] - hold["orl_tension_N"][-1])
    pull = float(release["orl_band_pull_N"][-1] - hold["orl_band_pull_N"][-1])
    length = {k: float(release[k + "_end_distance_mm"][-1] - hold[k + "_end_distance_mm"][-1]) for k in ORL}
    torque = float(hold["terminal_dip_moment_N_mm"][-1] - release["terminal_dip_moment_N_mm"][-1])
    return dict(
        ok=bool(
            matched_inputs
            and all(
                r["only_fds_changed"] and r["common_input_difference_deg"] < 1e-3 and r["pip_effect_deg"] > 1
                for r in (linked, local)
            )
            and linked["pip_extension_deg"] > 1
            and linked["dip_extension_deg"] > 1
            and linked["simultaneous_extension_deg"] > 1
            and linked["dip_effect_deg"] > 0.25
            and extra > 0.1
            and tension > 0
            and pull > 0
            and min(length.values()) > 0
            and torque > 0
        ),
        release_time_s=float(times[start]),
        with_orl=linked,
        without_orl=local,
        additional_dip_extension_deg=extra,
        orl_tension_difference_N=tension,
        orl_band_pull_difference_N=pull,
        orl_end_distance_difference_mm=length,
        terminal_extension_moment_difference_N_mm=torque,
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
        dipSupports=d.case.distal_supports,
        releaseTime=d.case.duration * FDS_SWITCH if d.case.variant in FDS_TEST else None,
        supports=d.case.supports,
        plateScale=d.case.plate_scale,
        collateralScale=d.case.collateral_scale,
        times=numbers(d.times),
        damping=d.case.damping,
        dipDamping=d.case.dip_damping if d.case.dip else None,
        dipCenters=d.dip_centers.round(8).tolist() if d.case.dip else None,
        series={key: numbers(trial.series[key]) for key in CHANNELS + DIP_CHANNELS if key in trial.series},
        mesh=shapes,
    )


def write_html(path, packets):
    distal = packets[0]["dipCenters"] is not None
    ct = [
        dict(name=b.name, v=b.vertices.round(5).ravel().tolist(), f=b.faces.ravel().tolist())
        for b in bones(distal=distal)
    ]
    data = json.dumps(
        dict(resolution=RESOLUTION, bones=ct, trials=packets, dipOrigin=dip_origin().tolist() if distal else None),
        separators=(",", ":"),
        allow_nan=False,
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
    if isinstance(base, DriveCase) and base.variant in FDS_TEST:
        if [c for _, c, _ in batch] != orl_cases(base):
            raise ValueError("斜支靱帯と FDS の対照条件が一致しません")
        return batch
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
        if base.variant != "cycle" or [c for _, c, _ in batch] != drive_cases(base):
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
    base = batch[0][1]
    channels = CHANNELS + DIP_CHANNELS if base.dip else CHANNELS
    conditions = ["dip_supports"] if base.dip else []
    out.mkdir(parents=True, exist_ok=False)
    records, packets, paths = [], [], []
    with (out / "motion.csv").open("x", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            ["variant", "supports", *conditions, "case_id", "plate_scale", "collateral_scale", "time_s", *channels]
        )
        for job, case, meta in batch:
            result = jobs.read_trial(job, case, meta)
            records.append(
                dict(
                    result.row,
                    supports=case.supports,
                    plate_scale=case.plate_scale,
                    collateral_scale=case.collateral_scale,
                    damping=case.damping,
                    dip=case.dip,
                    dip_supports=case.distal_supports,
                    dip_damping=case.dip_damping if case.dip else None,
                )
            )
            if result.fields is not None:
                jobs.export(job, result.deck, result.fields, result.series, result.checks, fields)
            if result.row["status"] != "completed":
                print(case.key, result.row.get("reason") or result.row["violations"])
                continue
            d = result.deck
            if case.dip:
                paths.append({k: v[d.base_indices] for k, v in result.series.items()})
            else:
                paths.append(d.angles[d.base_indices])
            columns = [result.series[k] if k in result.series else [None] * len(d.times) for k in channels]
            config = [case.distal_supports] if case.dip else []
            label = "/".join([case.variant, case.supports, *config])
            for row in zip(d.times, *columns, strict=True):
                writer.writerow(
                    [case.variant, case.supports, *config, case.key, case.plate_scale, case.collateral_scale, *row]
                )
            packets.append(packet(result))
            angles = {"PIP": d.angles}
            if case.dip:
                angles["DIP"] = d.dip_angles
            for name, a in angles.items():
                print(f"{label}  {name} {a.min():.3f}..{a.max():.3f} deg, end {a[-1]:.3f} deg")
            del result
    ok = len(paths) == len(batch)
    checks = None
    if ok and base.variant in FDS_TEST:
        checks = orl_comparison(base.times, *paths)
    elif ok and base.variant == "extension":
        checks = extension_comparison(records) if len(paths) == 4 else stiffness_comparison(records)
    elif ok and len(paths) > 1:
        checks = (coupled_comparison if base.dip else comparison)(base.times, *paths)
    ok = ok and (checks is None or checks["ok"])
    jobs.save(out / "summary.json", dict(ok=ok, comparison=checks, jobs=records))
    if ok:
        write_html(out / "drive.html", packets)
        print(out / "drive.html")
    print(out / "summary.json", "PASS" if ok else "FAIL")
    return ok
