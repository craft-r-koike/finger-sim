"""PIP 再検証の入口。同一入力を重複加算せず、P02 で保存した角度別の差を表示する。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from urllib.parse import quote

import numpy as np

from fingersim.fem.pip import comparison
from fingersim.fem.pip.model import PipCase


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def link(root, path):
    """配布先のディレクトリ内に収まる相対リンクだけを使う。"""
    rel = path.resolve(strict=True).relative_to(root.resolve())
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("参照先が空です")
    return quote(rel.as_posix())


def pressure(row, points):
    """丸める前の絶対差・相対差・最大差位置・P02 合否が保存データ内で整合するか。"""
    if row["group"] != "pressure" or type(row["ok"]) is not bool or type(row["defined"]) is not bool:
        raise ValueError("面圧の判定がありません")
    if not row["defined"]:
        if row["ok"] != (row["unmatched"] == 0):
            raise ValueError("判別不能の取り扱いが一致しません")
        return None
    y = row["errors"]
    if not points or len(y) != len(points) or all(v is None for v in y):
        raise ValueError("指定姿勢と面圧の点数が一致しません")
    m = max((i for i, v in enumerate(y) if v is not None), key=lambda j: abs(y[j]))
    q = abs(y[m])
    ref = row["reference_peak"]
    if not (
        math.isfinite(ref)
        and ref >= 0
        and all(t is None or math.isfinite(t) for t in y)
        and q == row["max_abs"]
        and row["first_value"] - row["second_value"] == y[m]
        and row["limit"] == max(0.001, 0.05 * ref)
        and row["relative"] == (q / ref if ref else None)
        and row["ok"] == (q <= row["limit"])
        and tuple(points[m]) == (int(row["branch"] == "extension"), row["angle_deg"])
        and row["branch"] in ("extension", "flexion")
        and 0 <= row["unmatched"] <= sum(v is None for v in y)
    ):
        raise ValueError("面圧の差または P02 の判定が一致しません")
    return dict(
        samples=y,
        reference=ref,
        peak=m,
        relative=row["relative"],
        limit=row["limit"],
        first=row["first_value"],
        second=row["second_value"],
        at_peak={
            k: row[k] for k in ("first_normal_N", "second_normal_N", "first_area_mm2", "second_area_mm2") if k in row
        },
        ok=row["ok"],
        unmatched=row["unmatched"],
    )


def trial_row(r, info):
    row, case = info["row"], info["case"]
    if (
        r["status"] != row["status"]
        or row["status"] not in ("completed", "failed", "rejected")
        or r["variant"] != case["variant"]
        or r["id"] != row["id"]
        or not re.fullmatch("[0-9a-f]{64}", row["input_sha256"])
    ):
        raise ValueError("判定結果と試行表が一致しません")
    settings = PipCase(**case)  # 後から追加した数値設定は既定の条件として比較する。
    reason = r.get("reason") or " / ".join(row.get("violations", []))
    return dict(
        id=row["id"],
        sha256=row["input_sha256"],
        output=row.get("xplt_sha256"),
        status=row["status"],
        reason=reason,
        model=case["variant"],
        layers=case["solid_layers"],
        settings={
            k: getattr(settings, k)
            for k in (
                "level",
                "bone_level",
                "penalty",
                "increment",
                "support_layers",
                "section_order",
                "support_resolution",
                "contact_points",
                "fdp_width_factor",
                "fdp_section",
                "fdp_length_factor",
                "a3_refinement",
                "mount_substeps",
                "fds_edge_factor",
                "layer_spacing",
                "extension",
                "volar_grid",
                "reverse",
                "central_mount",
                "support_modulus",
                "central_shell",
                "peripheral_shell",
                "nominal_penalty",
                "tensor_penalty",
                "paired_contact",
                "contact_tangent",
                "position_correction",
            )
        },
        level=case["level"],
        nodes=row["nodes"],
        runtime=row["process_s"],
        memory=row["peak_rss_bytes"],
        threads=row["threads"],
        work=r.get("work_error_fraction", ""),
        gap=r.get("normal_max_fraction_upper", ""),
        volume=r.get("minimum_volume_ratio", ""),
    )


def sweep(r, inputs):
    ids = r["ids"]
    if len(ids) != 3 or len(set(ids)) != 3 or not set(ids) <= set(inputs) or type(r["ok"]) is not bool:
        raise ValueError("三段階の試行または判定が不正です")
    reason = r.get("reason")
    violations = r.get("violations")
    if (reason is None) == (violations is None):
        raise ValueError("三段階の判定に比較結果または比較できなかった理由が必要です")
    if reason is not None and (not isinstance(reason, str) or not reason.strip() or r["ok"]):
        raise ValueError("比較できなかった三段階が合格扱いになっています")
    if violations is not None and (
        not isinstance(violations, list) or not all(isinstance(v, str) and v for v in violations)
    ):
        raise ValueError("三段階の未達項目の形式が違います")
    complete = all(inputs[k]["status"] == "completed" for k in ids)
    if r["ok"] and (violations or not complete):
        raise ValueError("三段階の違反または棄却した試行を合格にできません")
    return dict(
        axis=r["axis"],
        ids=ids,
        ok=r["ok"],
        violations=violations,
        reason=reason or (None if complete else "単独検査で対象外の試行を含む"),
    )


def study(root, folder, title, *, tables_only=False, include_motion=False):
    files = {name: folder / name for name in ("p02.json", "trials.csv", "differences.csv", "pip.html")}
    links = {name: link(root, f) for name, f in files.items() if not tables_only or name != "pip.html"}
    h = json.loads(files["p02.json"].read_text())
    if h["format"] != 1 or h["test"] != "P02" or not h["inputs"] or not h["suite"]:
        raise ValueError("一括検査の出力が必要です")
    trials = {}
    with files["trials.csv"].open(newline="") as f:
        for r in csv.DictReader(f):
            if r["id"] in trials or h["names"][r["id"]] != r["name"]:
                raise ValueError("試行名が重複または不一致です")
            trials[r["id"]] = r
    inputs = {}
    for item in h["inputs"]:
        uid = item["row"]["id"]
        if uid in inputs:
            raise ValueError("同じ試行が重複しています")
        inputs[uid] = trial_row(trials[uid], item)
    if set(inputs) != set(trials) or set(inputs) != set(h["names"]):
        raise ValueError("試行表に過不足があります")
    pairs = []
    for pair in h["pairs"]:
        a, b = pair["first"], pair["second"]
        accepted = all(inputs[k]["status"] == "completed" for k in (a, b))
        if pair["inputs_accepted"] != accepted or pair["ok"] and not accepted:
            raise ValueError("未完了または棄却した試行が判定に含まれています")
        if not accepted:
            continue
        p = pair["points"]
        curves = {}
        for k, v in pair["curves"].items():
            if k.endswith("_p95_MPa"):
                value = pressure(v, p)
                if value is not None:
                    curves[k.removesuffix("_p95_MPa")] = value
        pairs.append(
            dict(
                first=a,
                second=b,
                axis=pair["axis"],
                diagnostic=pair.get("diagnostic_only", False),
                ok=pair["ok"],
                points=p,
                pressure=curves,
                **(
                    {"observations": {k: v for k, v in pair["curves"].items() if k in FLEXOR or k in EXTENSOR}}
                    if include_motion and curves
                    else {}
                ),
            )
        )
    checks = [sweep(r, inputs) for r in h["sweeps"]]
    return dict(
        title=title,
        key=h["suite"],
        trials=inputs,
        names=h["names"],
        pairs=pairs,
        checks=checks,
        links=links,
        excluded=len(h["pairs"]) - len(pairs),
        full=h["full_convergence"],
        m2=h["m2_ok"],
        source=digest(files["p02.json"]),
    )


def combine(studies):
    unique = {}
    suites = set()
    for item in studies:
        if item["key"] in suites:
            raise ValueError("同じ試験群を複数回追加できません")
        suites.add(item["key"])
        for uid, r in item.pop("trials").items():
            if uid in unique and unique[uid] != r:
                raise ValueError(f"同じ入力で保存結果が異なります {uid}")
            unique[uid] = r
    if not unique:
        raise ValueError("試行がありません")
    return unique


def pose_key(branch, angle):
    if branch not in (0, 1) or not math.isfinite(angle) or angle < 0 or angle > 90 or angle * 2 != round(angle * 2):
        raise ValueError("PIP の角度または往復の別が不正です")
    return f"{int(branch)}:{int(2 * angle)}"


# P02 の共通の保存姿勢における同じ2条件。面圧の定義域とは独立に調べる。
FLEXOR = (
    "fds_radial_fdp_slip_mm",
    "fds_ulnar_fdp_slip_mm",
    "fdp_a3_slip_mm",
    "a3_extension_mm",
    "fdp_tension_N",
    "holding_N_mm",
)
EXTENSOR = (
    "central_tension_N",
    "central_fiber_strain",
    "band_radial_tension_N",
    "band_ulnar_tension_N",
    "band_radial_section_z_mm",
    "band_ulnar_section_z_mm",
    "holding_N_mm",
)


def motion_record(pair, left, right):
    """面圧とは別の判定を同じ一次資料から再計算。全曲線の差の一致も確認する。"""
    names = left["names"]
    if names != right["names"] or names not in (FLEXOR, EXTENSOR):
        raise ValueError("比較する滑走・組織量が一致しません")
    rules = left["rules"]
    if rules != right["rules"] or set(rules) != set(names):
        raise ValueError("滑走・組織量の比較基準が異なります")
    points = pair["points"]
    keys = [pose_key(*p) for p in points]
    common = [k for k in left["rows"] if k in right["rows"]]
    if not keys or keys != common or keys != [k for k in right["rows"] if k in left["rows"]]:
        raise ValueError("指定姿勢以外が滑走・組織量の照合に含まれています")
    series = [np.asarray([source["rows"][k]["motion"] for k in keys], float) for source in (left, right)]
    if any(t.shape != (len(points), len(names)) or not np.isfinite(t).all() for t in series):
        raise ValueError("滑走・組織量が不正です")
    records = {}
    for j, name in enumerate(names):
        x, y = (z[:, j] for z in series)
        if name.endswith("_slip_mm") and any(v[0] != 0 or np.any(np.diff(v) < 0) for v in (x, y)):
            raise ValueError("荷重保持後の累積滑走が不正です")
        c = comparison.curve(x, y, *rules[name], points)
        if c != pair["observations"].get(name):
            raise ValueError("滑走・組織量の原系列と比較が一致しません " + name)
        records[name] = dict(
            peak=int(np.argmax(abs(x - y))),
            **{k: c[k] for k in ("max_abs", "reference_peak", "relative", "limit", "ok")},
        )
    return records


def read_signals(folder, trial, names, *, include_motion=False):
    """比較した実行の保存姿勢だけを読む。自動で追加された途中の姿勢は除く。"""
    config = json.loads((folder / "case.json").read_text())
    run = json.loads((folder / "worker.json").read_text())
    case = PipCase(**config["case"])
    if (
        trial["id"] != case.key
        or trial["status"] != "completed"
        or config["input_sha256"] != trial["sha256"]
        or not trial["output"]
        or run["files"]["solve.xplt"] != trial["output"]
        or run["returncode"]
    ):
        raise ValueError("時系列の入力または XPLT の照合に失敗しました")
    file = folder / "results" / "series.csv"
    rows = {}
    motion_names = FLEXOR if case.volar else EXTENSOR
    fields = (("p95_MPa", True), ("normal_N", False), ("area_mm2", False))

    def value(row, key, nullable):
        v = float(row[key])
        if nullable and math.isnan(v):
            return None
        if not 0 <= v < math.inf:
            raise ValueError("面圧、法線荷重または接触面積が不正です")
        return v

    peak = int(case.angles.argmax())
    with file.open(encoding="utf8", newline="") as fp:
        mandatory = (r for r in csv.DictReader(fp) if int(r["mandatory"]) == 1)
        for i, (angle, row) in enumerate(zip(case.angles, mandatory, strict=True)):
            if float(row["angle_deg"]) != angle:
                raise ValueError("保存姿勢の角度が一致しません")
            if i < case.preload:
                continue
            branch = int(i > peak)
            k = pose_key(branch, angle)
            if k in rows or int(row["phase"]) != branch + 1:
                raise ValueError("保存姿勢の順序が一致しません")
            groups = {}
            for name in sorted(names):
                p, f, a = (value(row, name + "_" + s, nullable) for s, nullable in fields)
                if (a == 0) != (p is None) or a == 0 and f != 0:
                    raise ValueError("接触の有無と面圧が整合しません")
                groups[name] = (p, f, a)
            if include_motion:
                groups["motion"] = [float(row[field]) for field in motion_names]
            rows[k] = groups
    signal = dict(source=digest(file), rows=rows)
    if include_motion:
        rules = comparison.criteria(case, False)[0]
        signal.update(names=motion_names, rules={k: rules[k] for k in motion_names})
    return signal


def verify_series(pair, signals):
    """最大差に加えて、全ての符号付き差・片側接触数・細かい側のピークを照合。"""
    for name, curve in pair["pressure"].items():
        left, right = (signals[q]["rows"] for q in (pair["first"], pair["second"]))
        missing = 0
        largest = 0
        for i, (point, diff) in enumerate(zip(pair["points"], curve["samples"], strict=True)):
            k = pose_key(*point)
            x, y = (p[k][name][0] for p in (left, right))
            if x is None or y is None:
                if diff is not None:
                    raise ValueError("接触していない姿勢に面圧差があります")
                missing += int(x != y)
            else:
                if diff != x - y:
                    raise ValueError(f"姿勢ごとの面圧差が異なります {name} {point}")
                largest = max(largest, y)
            if i == curve["peak"]:
                if curve["first"] != x or curve["second"] != y:
                    raise ValueError("最大差位置の面圧が一致しません")
                for label, rows in (("first", left), ("second", right)):
                    for j, field in enumerate(("normal_N", "area_mm2"), 1):
                        field_key = label + "_" + field
                        if field_key in curve["at_peak"] and rows[k][name][j] != curve["at_peak"][field_key]:
                            raise ValueError("最大差位置の法線荷重または接触面積が一致しません")
        if missing != curve["unmatched"] or largest != curve["reference"]:
            raise ValueError("接触した姿勢か基準の面圧が一致しません")


def time_histories(data, trials, roots):
    names = {}
    for s in data:
        for p in s["pairs"]:
            if p["pressure"]:
                for k in ("first", "second"):
                    names.setdefault(p[k], set()).update(p["pressure"])
    signals = {}
    for uid, groups in names.items():
        if not re.fullmatch("[a-zA-Z0-9_-]+", uid):
            raise ValueError("入力の識別子が不正です")
        src = next((root / uid for root in roots if (root / uid / "results/series.csv").is_file()), None)
        if src is None:
            raise ValueError(f"時系列がありません {uid}")
        signals[uid] = read_signals(src, trials[uid], groups, include_motion=True)
    for s in data:
        for p in s["pairs"]:
            verify_series(p, signals)
            if p["pressure"]:
                p["motion"] = motion_record(p, signals[p["first"]], signals[p["second"]])
                del p["observations"]
    return signals


def insertion_fields(path, trial, case):
    """停止縁の近位領域における全体モデルの記録を試行・姿勢まで照合。"""
    with path.open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["region"] == "near"]
    angles = case.angles
    if (
        not case.layers
        or case.central_mount not in ("clamp", "footprint")
        or case.variant != "intact"
        or case.key != trial["id"]
        or trial["status"] != "completed"
        or not re.fullmatch("[0-9a-f]{64}", trial.get("output") or "")
        or len(rows) != len(angles)
    ):
        raise ValueError("中央索の全体解析と元の試行が一致しません")
    peak = int(angles.argmax())
    for i, r in enumerate(rows):
        if (
            r["id"] != trial["id"]
            or r["xplt_sha256"] != trial["output"]
            or int(r["level"]) != case.level
            or int(r["layers"]) != case.layers
            or r["mount"] != case.central_mount
            or float(r["angle_deg"]) != angles[i]
            or r["phase"] != ("preload" if i < case.preload else "flexion" if i <= peak else "extension")
            or not math.isfinite(float(r["mean_axial_MPa"]))
            or float(r["minimum_J"]) <= 0
        ):
            raise ValueError("停止縁の姿勢または試行の記録が不一致です")
    return rows


def insertions(paths, studies, trials):
    from fingersim.fem.pip.localization import load_comparison
    from fingersim.fem.pip.pressure import check_surface_axis

    cases = {}
    for _, folder in studies:
        for item in json.loads((Path(folder) / "p02.json").read_text())["inputs"]:
            uid = item["row"]["id"]
            case = PipCase(**item["case"])
            if uid in cases and cases[uid].input_parameters() != case.input_parameters():
                raise ValueError("同じ入力 ID に複数のケースがあります")
            cases[uid] = case
    pairs = []
    seen = set()
    for left, right, path in paths:
        raw = load_comparison(path)
        origin = raw["minimum_J"][0]
        a, b = key = (origin["first"], origin["second"])
        if key in seen or a not in trials or b not in trials:
            raise ValueError("中央索の比較が重複しているか試行がありません")
        seen.add(key)
        check_surface_axis(cases[a], cases[b], origin["axis"])
        sides = []
        for uid, side, col, src in ((a, "first", "aa", left), (b, "second", "bb", right)):
            rows = insertion_fields(src, trials[uid], cases[uid])
            if trials[uid]["output"] != origin[side + "_xplt"]:
                raise ValueError("中央索の比較に使った一次出力が違います")
            for k, seq in raw.items():
                for r, actual in zip(seq, rows, strict=True):
                    if (
                        int(actual["step"]) != r[side + "_step"]
                        or r["phase"] != actual["phase"]
                        or r["angle_deg"] != float(actual["angle_deg"])
                        or not math.isclose(float(actual[k]), r[col], rel_tol=1e-6, abs_tol=1e-11)
                    ):
                        raise ValueError("中央索の比較と全体解析の姿勢または極値が不一致です")
            sides.append([float(r["mean_axial_MPa"]) for r in rows if r["phase"] != "preload"])
        fields = (
            "aa",
            "ab",
            "ba",
            "bb",
            "field_change",
            "position_change",
            "first_from_top_mm",
            "second_from_top_mm",
            "first_from_bottom_mm",
            "second_from_bottom_mm",
            "second_at_first_peak",
            "first_at_second_peak",
        )
        curves = {k: {f: [r[f] for r in seq if r["phase"] != "preload"] for f in fields} for k, seq in raw.items()}
        points = [[int(r["phase"] == "extension"), r["angle_deg"]] for r in raw["minimum_J"] if r["phase"] != "preload"]
        pairs.append(dict(ids=key, axis=origin["axis"], points=points, curves=curves, means=sides))
    return pairs


def surface_source(root, trials, row):
    """同一の右示指、同じ面と姿勢で比較できる条件を集める。"""
    trial = trials[row["case"]]
    if (
        not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", row["trial"])
        or trial["model"] != "flexors"
        or trial["level"] != 0
        or trial["settings"]["increment"] != 1.0
        or trial["settings"]["contact_tangent"] != "full"
        or trial["status"] != "completed"
        or trial["settings"]["section_order"] != 4
        or not trial["settings"]["position_correction"]
        or not trial["settings"]["paired_contact"]
        or row["contact"] != "fdp_a3"
        or row["pose"] != "e73"
        or row["index"] != "131"
    ):
        raise ValueError("表面応力の親試行または伸展の指定姿勢が異なります")
    if row["source"] == "febio":
        if (
            row["sha"] != trial["output"]
            or trial["layers"] != int(row["layers"])
            or float(row["scale"]) != 1.0
            or trial["settings"]["penalty"] != 1.0
        ):
            raise ValueError("表面応力と立体の保存出力の対応が異なります")
        return "layers", trial["layers"]
    if row["source"] != "coupled" or root is None:
        raise ValueError("同じ立体からの往復の連成だけを比較できます")
    folder = root / row["trial"]
    checked = folder / "audit.json"
    path = folder / "input.json"
    meta = json.loads(path.read_text())
    check = json.loads(checked.read_text())
    if (
        digest(checked) != row["sha"]
        or digest(path) != check["hashes"]["input.json"]
        or check["checks_ok"] is not True
        or check["violations"]
        or check["cycle"] is not True
        or meta["parent"] != row["case"]
        or meta["xplt"] != trial["output"]
        or meta["input"] != trial["sha256"]
        or meta["cycle"] is not True
        or meta["steps"] != list(range(205))
        or meta["order"] != 4
        or meta["anchor"] != "all"
        or trial["layers"] != 2
        or int(row["layers"]) != 2
        or float(row["scale"]) != meta["scale"]
        or set(meta)
        - {
            "parent",
            "input",
            "xplt",
            "steps",
            "cycle",
            "order",
            "scale",
            "anchor",
            "free",
            "fixed",
            "carry_shift",
            "af",
            "ff",
            "sf",
            "curved",
        }
        or meta["af"] != [1, 1, 1]
        or meta["sf"] != [1, 1, 1]
        or meta["ff"][::2] != [1, 1]
    ):
        raise ValueError("表面応力の検証済み連成条件が一致しません")
    w = meta["ff"][1]
    if w == 1 and "curved" not in meta and meta["scale"] in (1, 2, 4, 8, 16, 32):
        return "penalty", meta["scale"]
    if w in (2, 4, 8, 16) and meta["scale"] == 1 and meta.get("curved", "none") in ("none", "fdp"):
        return ("curved" if meta.get("curved") == "fdp" else "width"), w
    raise ValueError("支持していない断面または接触係数の組合せです")


def trace_value(row):
    """面圧、面積、荷重を相互に検算。応力は負の値も残す。"""
    keys = (
        "active_area_mm2",
        "normal_N",
        "pressure_MPa",
        "primary_MPa",
        "secondary_MPa",
        "primary_abs_diff_MPa",
        "secondary_abs_diff_MPa",
        "jump_MPa",
    )
    values = {k: float(row[k]) for k in keys}
    p, u, v = (values[k] for k in keys[2:5])
    if (
        not all(math.isfinite(z) for z in values.values())
        or min(p, values["active_area_mm2"]) <= 0
        or not math.isclose(p * values["active_area_mm2"], values["normal_N"], rel_tol=1e-9, abs_tol=1e-12)
        or any(values[k] + 1e-10 < abs(d) for k, d in zip(keys[5:], (p - u, p - v, u - v), strict=True))
        or (
            row["zone"] == "rank"
            and row["order"] == "4"
            and (
                row["solver_face"] != row["face"]
                or not math.isclose(float(row["solver_p95_MPa"]), p, rel_tol=1e-5, abs_tol=1e-7)
            )
        )
    ):
        raise ValueError("接触位置の面積・荷重・応力の照合に失敗しました")
    return dict(face=int(row["face"]), **values)


def trace_rows(roots, solves, trials):
    """P95 面と固定した二つの主面。粗い方の値と高次での再積分を組にする。"""
    result = []
    seen = set()
    common_settings = reference = None
    for root in roots:
        meta = json.loads((root / "diagnostic.json").read_text())
        src = root / "surface.csv"
        with src.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if (
            meta["diagnostic_only"] is not True
            or meta["files"] != {src.name: digest(src)}
            or meta["samples"] != [["fdp_a3", "e73"]]
            or meta["fixed_faces"] != [169, 242]
            or not rows
            or meta["rows"] != len(rows)
            or {r["trial"] for r in rows} != set(meta["trials"])
        ):
            raise ValueError("表面応力の出所が異なるか指定面が不足しています")
        xyz = np.asarray(meta.get("fixed_reference_mm", []), dtype=float)
        if (
            xyz.shape != (2, 4, 3)
            or not np.isfinite(xyz).all()
            or (reference is not None and not np.allclose(xyz, reference, atol=1e-10, rtol=0))
        ):
            raise ValueError("A3 の固定面の基準形状または節点順が一致しません")
        if reference is None:
            reference = xyz
        for name, sha in meta["trials"].items():
            group = [r for r in rows if r["trial"] == name]
            base = group[0]
            axis, x = surface_source(solves, trials, base)
            current = trials[base["case"]]["settings"]
            if common_settings is not None and current != common_settings:
                raise ValueError("厚さ分割以外の全体条件が混在しています")
            common_settings = current
            if (
                (axis, x) in seen
                or base["sha"] != sha
                or not re.fullmatch("[a-f0-9]{64}", sha)
                or any(
                    r[k] != base[k]
                    for r in group
                    for k in ("sha", "case", "source", "pose", "index", "contact", "scale", "layers", "solver_face")
                )
            ):
                raise ValueError("表面応力の比較条件の重複または試行の混在があります")
            seen.add((axis, x))
            data = {}
            for r in group:
                if r["zone"] not in ("rank", "fixed"):
                    continue
                k = ("rank" if r["zone"] == "rank" else r["face"], r["order"])
                if k in data:
                    raise ValueError("表面応力の重複行があります")
                data[k] = trace_value(r)
            zones = ("rank", "169", "242")
            if set(data) != {(q, k) for q in zones for k in ("4", "8")}:
                raise ValueError("表面応力の両積分次数が必要です")
            for q in zones:
                a, b = data[q, "4"], data[q, "8"]
                if a["face"] != b["face"]:
                    raise ValueError("再積分した面が異なります")
                result.append(dict(axis=axis, level=x, zone=q, source=name, sha=sha, values=a, reintegrated=b))
    return result


def render(out, studies, guides, *, tables_only=False, series=(), insertion=(), surface=(), surface_solves=None):
    root = out.parent
    data = [
        study(root, Path(folder), title, tables_only=tables_only, include_motion=bool(series))
        for title, folder in studies
    ]
    refs = [dict(group=g, title=t, caption=c, url=link(root, Path(f))) for g, t, c, f in guides]
    content = dict(studies=data, trials=combine(data), guides=refs)
    if series:
        content["signals"] = time_histories(data, content["trials"], series)
    if insertion:
        content["insertions"] = insertions(insertion, studies, content["trials"])
    if surface:
        content["surface"] = trace_rows(surface, surface_solves, content["trials"])
    template = Path(__file__).parent / "pip-diagnostics"
    html = (template / "overview.html").read_text()
    for key, value in (
        ("CSS", (template / "overview.css").read_text()),
        ("JS", (template / "overview.js").read_text()),
        (
            "DATA",
            json.dumps(content, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"),
        ),
    ):
        marker = "/*" + key + "*/"
        if html.count(marker) != 1:
            raise ValueError("画面の埋め込み先が不正です")
        html = html.replace(marker, value)
    with out.open("x") as f:
        f.write(html)
    return content


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", nargs=2, metavar=("TITLE", "FOLDER"), action="append", required=True)
    p.add_argument("--guide", nargs=4, metavar=("GROUP", "TITLE", "CAPTION", "FILE"), action="append", default=[])
    p.add_argument("--tables-only", action="store_true", help="各試験群の立体再生を省き、判定記録と表にリンクする")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--series",
        type=Path,
        action="append",
        default=[],
        help="試行 ID ごとの results/series.csv を含む親ディレクトリ。複数指定可",
    )
    p.add_argument(
        "--insertion",
        type=Path,
        action="append",
        nargs=3,
        default=[],
        metavar=("FIELD_A", "FIELD_B", "LOCALIZATION"),
        help="中央索の2試行の領域別出力と、変形場・評価位置を交換した停止縁の比較表",
    )
    p.add_argument("--surface", action="append", type=Path, default=[], help="伸展 73° の面圧と表面応力の照合結果")
    p.add_argument("--surface-solves", type=Path, help="A3 と FDP の表面応力の照合に使った連成立体の出力の親")
    a = p.parse_args()
    r = render(
        a.out,
        a.study,
        a.guide,
        tables_only=a.tables_only,
        series=a.series,
        insertion=a.insertion,
        surface=a.surface,
        surface_solves=a.surface_solves,
    )
    print(len(r["trials"]), "inputs", len(r["studies"]), "groups", len(r["guides"]), "links")


if __name__ == "__main__":
    main()
