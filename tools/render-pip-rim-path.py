"""中央索付着部のせん断応力の履歴、共有点、面力の食い違いを対比する。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker

here = Path(__file__).resolve().parent
audit = runpy.run_path(str(here / "check-pip-rim-jump.py"))
path = audit["path"]
cycle = runpy.run_path(str(here / "check-pip-rim-cycle.py"))


def check(a, b):
    if not np.allclose(a, b, atol=1e-9, rtol=1e-10):
        raise ValueError("履歴と評価点の値が不一致です")


def geometry(d, shape=None):
    roof, wall = (np.asarray(d[k], float) for k in ("roof", "wall"))
    if not all(a.ndim == 3 and min(a.shape[:2]) > 1 and a.shape[2] == 3 and np.isfinite(a).all() for a in (roof, wall)):
        raise ValueError("支持層の表示形状が不正です")
    if not np.array_equal(roof[:, 0], wall[-1]) or (shape and (roof.shape, wall.shape) != shape):
        raise ValueError("自由壁と付着面の位置が一致しません")
    return roof.shape, wall.shape


def group(a, own, value):
    w = a["witness"]
    limits = a["sides"]
    index = {side["element"]: side for side in limits}
    if (
        not 1 <= len(index) == len(limits) <= 8
        or w["element"] != own
        or [s["element"] for s in limits if s["own"]] != [own]
    ):
        raise ValueError("点を共有する要素が不正です")
    for k, v in index.items():
        F = np.array(v["F"])
        sigma = np.array(v["stress_MPa"])
        unit = F @ np.array(v["axis"])
        t = np.linalg.norm(unit)
        if F.shape != (3, 3) or sigma.shape != (3, 3) or not v["J"] > 0 or not t > 0:
            raise ValueError("変形と応力の値が不正です")
        check(sigma, sigma.T)
        check(v["stretches"], np.linalg.svd(F, compute_uv=False))
        check([v["J"], v["length"]], [np.linalg.det(F), t])
        check(v["shear_MPa"], np.linalg.norm(np.cross(unit, sigma @ unit)) / t**2)
        if k == own:
            check([w["shear_MPa"], v["shear_MPa"], v["J"]], [value, value, w["J"]])
    seen = set()
    for f in a["faces"]:
        i, j = f["first"], f["second"]
        if (i, j) in seen or not f["quadrature"] or f["axis"] not in (0, 1, 2):
            raise ValueError("共有面の重複または欠落です")
        seen.add((i, j))
        check(np.subtract(index[j]["cell"], index[i]["cell"]), np.eye(3)[f["axis"]])
        check(f["shear_change_MPa"], index[j]["shear_MPa"] - index[i]["shear_MPa"])
        check(f["traction_jump_MPa"], np.hypot(f["normal_change_MPa"], f["tangential_jump_MPa"]))
        for rule in f["quadrature"]:
            if (
                not rule["area_mm2"] > 0
                or not 0 <= rule["net_N"] <= rule["unsigned_N"] + 1e-12
                or not 0 <= rule["mean_MPa"] <= rule["rms_MPa"] + 1e-9
                or rule["tangent_error"] > 2e-8
            ):
                raise ValueError("面積・面力または変位の適合性が不正です")
            check(rule["unsigned_N"], rule["area_mm2"] * rule["mean_MPa"])
    if len(seen) != {1: 0, 2: 1, 4: 4, 8: 12}.get(len(index)):
        raise ValueError("要素間の共有面が足りません")
    return dict(
        point=a["point"],
        witness=w,
        sides=[{k: v for k, v in side.items() if k not in ("F", "stress_MPa", "axis")} for side in limits],
        faces=a["faces"],
    )


def load(root):
    data = root / "diagnostic.json"
    meta = json.loads(data.read_text())
    files = meta["files"]
    if (
        meta["diagnostic_only"] is not True
        or set(files) != {"field.json", "series.csv", "sides.csv", "faces.csv"}
        or any(worker.digest(root / k) != v for k, v in files.items())
    ):
        raise ValueError("検査した履歴とファイルが不一致です")
    cfg = meta["configuration"]
    z = json.loads((root / "field.json").read_text())
    peak = meta["peak"]
    indices = meta["indices"]
    if not indices or indices != path["path_indices"](max(peak + 2, max(indices) + 1), peak, cfg["begin"], indices[-1]):
        raise ValueError("角度の走査順が不正です")
    shape = geometry(z["reference"])
    with (root / "series.csv").open() as f:
        for i, a, r in zip(indices, z["frames"], csv.DictReader(f), strict=True):
            frame_record(a, shape, i, r)
    s = cfg["configuration"]["settings"]
    return dict(
        id=worker.digest(data),
        study=cfg["source"],
        source=meta["source"],
        material=cfg["material"],
        tip=s["tip"],
        depth=s["tip_depth"],
        begin=cfg["begin"],
        bonded=cfg.get("bonded_columns", 0),
        screened=cfg.get("tangent_screen", False),
        ridges=cfg.get("ridge_wall", False),
        outer=cfg.get("outer_edges", False),
        reverse=indices[0] > indices[-1],
        peak=peak,
        cycle=meta["cycle"],
        predictions=meta["predictions"],
        rules=cfg["rules"],
        ratio=cfg["partition"]["ratio"],
        **z,
    )


def frame_record(frame, shape, i, raw, *, refined=False):
    geometry(frame, shape)
    info = audit["compare_sites"](frame["maximum"]["witness"], frame["fixed"]["witness"])
    if (
        frame["step"] != i
        or frame["kind"] != raw["kind"]
        or not 0 <= frame["iterations"] <= 32
        or not 0 <= frame["force_N"] < 1e-9
        or not 0 < frame["minimum_J"]
        or not 0 <= frame["upper_MPa"] - frame["lower_MPa"] <= 1e-4
        or any(frame[k] != v for k, v in info.items())
    ):
        raise ValueError("検査した姿勢と表示する姿勢が異なります")
    names = {"angle": "angle_deg", "minimum_J": "bond_min_lower_J", "maximum_element": "element"} if refined else {}
    for key in frame:
        if key not in ("kind", "roof", "wall", "maximum", "fixed"):
            check(float(raw[names.get(key, key)]), frame[key])
    for key, limit in (("maximum", "lower_MPa"), ("fixed", "fixed_MPa")):
        frame[key] = group(frame[key], frame[key + "_element"], frame[limit])


def mark_intervals(data, rows, *, refined):
    """判定は上限・下限の双方に対応付けて、各区間の終点に格納する。"""
    frames = data["frames"]
    for left, right, row in zip(frames[:-1], frames[1:], rows, strict=True):
        ok, hi = cycle["interval_record"](row)
        if float(row["first"]) != left["step"] or float(row["second"]) != right["step"] or refined and not ok:
            raise ValueError("姿勢の間に未検査の区間があります")
        areas = {
            k: dict(status=row[k + "_status"], upper=float(row[k + "_upper_mm"]), lower=float(row[k + "_lower_mm"]))
            for k in cycle["TESTS"]
        }
        right["interval"] = dict(
            first=left["step"],
            passed=ok,
            upper=hi,
            areas=areas,
            lower=max(v["lower"] for v in areas.values()),
            errors=row["violations"].split(),
            tendon_J=float(row["tendon_lower_J"]),
            support_J=float(row["support_lower_J"]),
        )


def attach_coverage(item, cfg, root):
    indices = [f["step"] for f in item["frames"]]
    if "coverage" in item or not item["cycle"]:
        raise ValueError("往復の区間の検査資料が重複しているか、履歴が短すぎます")
    gaps, failed = cycle["coverage"](root, item["source"], indices, cfg)
    item.update(coverage=worker.digest(root / "diagnostic.json"), failed=failed)
    mark_intervals(item, gaps, refined=False)


def adaptive(parent, cfg, root):
    data = root / "diagnostic.json"
    meta = cycle["bundle"](root, parent["source"])
    before = parent["frames"]
    steps = meta["indices"]
    if (
        not parent.get("coverage")
        or parent["coverage"] != meta["coverage"]
        or not parent["cycle"]
        or sorted(map(int, meta["segments"])) != parent["failed"]
        or meta["cycle"] is not True
        or meta["swept"] is not True
        or meta["work_passed"] is not True
        or meta["peak"] != parent["peak"]
        or set(meta["files"]) != {"field.json", "cycle.csv", "intervals.csv"}
        or meta["configuration"] != cfg
        or any(
            set(meta[k]) != {"cut", "p2", "wall"} or not all(0 <= v <= 0.02 for v in meta[k].values())
            for k in ("work_ratios", "original_work_ratios")
        )
        or len(steps) != len(before) + sum(v["parts"] - 1 for v in meta["segments"].values())
        or not np.all(np.diff(steps) > 0)
        or [s for s in steps if int(s) == s] != [r["step"] for r in before]
        or any(not 0 <= s <= before[-1]["step"] or s != int(s) and int(s) + 1 not in parent["failed"] for s in steps)
    ):
        raise ValueError("追加姿勢を含む往復と元の検査資料が不一致です")
    for j in parent["failed"]:
        if sum(j - 1 < s <= j for s in steps) != meta["segments"][str(j)]["parts"]:
            raise ValueError("区間に含まれる追加姿勢の数が一致しません")
    z = json.loads((root / "field.json").read_text())
    if z["reference"] != parent["reference"]:
        raise ValueError("初期形状が一致しません")
    shape = geometry(z["reference"])
    with (root / "cycle.csv").open() as f:
        for i, a, r in zip(steps, z["frames"], csv.DictReader(f), strict=True):
            frame_record(a, shape, i, r, refined=True)
            if int(i) == i:
                old = before[int(i)]
                for key in ("angle", "lower_MPa", "fixed_MPa", "minimum_J", "average_MPa", "roof", "wall"):
                    check(a[key], old[key])
            a.update(cut_work=float(r["cut_work_N_mm"]), wall_error=float(r["wall_error_N_mm"]))
    item = parent | dict(
        id=worker.digest(data), refined=True, work=meta["work_ratios"], prior=meta["original_work_ratios"], **z
    )
    mark_intervals(item, cycle["io"]["read"](root / "intervals.csv"), refined=True)
    return item


MATERIALS = path["common"]["names"]
CONTRASTS = ((0, 1), (0, 2), (0, 3), (1, 3), (2, 3))


def contrast_frame(frames, bounds, witnesses, effects, response):
    """各時刻で4×4×4の片側評価値から全経路の寄与を計算し直す。"""
    step = frames[0]["step"]
    time = float(response["time"])
    if len(frames) != 4 or len(bounds) != 4 or len(witnesses) != 64 or len(effects) != 5 or not np.isfinite(time):
        raise ValueError("4条件の同じ姿勢での材料・位置の比較が必要です")
    for row in [*bounds, *witnesses, *effects, response]:
        if int(row["step"]) != step:
            raise ValueError("材料を入れ替えた姿勢が一致しません")
        check([float(row["time"]), float(row["angle_deg"])], [time, frames[0]["angle"]])
    for name, frame, b in zip(MATERIALS, frames, bounds, strict=True):
        point = frame["maximum"]["witness"]
        if b["material"] != name or int(b["element"]) != frame["maximum_element"] or frame["step"] != step:
            raise ValueError("比較した材料または最大の要素が不一致です")
        check(
            [
                float(b["angle_deg"]),
                float(b["lower_MPa"]),
                float(b["upper_MPa"]),
                float(b["average_MPa"]),
                float(b["J"]),
                float(b["stretch"]),
                float(b["local_u"]),
                float(b["local_v"]),
                float(b["local_w"]),
            ],
            [
                frame["angle"],
                frame["lower_MPa"],
                frame["upper_MPa"],
                frame["average_MPa"],
                point["J"],
                point["stretch"],
                *point["local"],
            ],
        )
    tau = np.full((4, 4, 4), np.nan)
    for r in witnesses:
        i, k, j = (MATERIALS.index(r[key]) for key in ("motion", "material", "station"))
        value = float(r["shear_MPa"])
        if (
            not np.isnan(tau[i, k, j])
            or not 0 <= value < np.inf
            or int(r["element"]) != frames[j]["maximum_element"]
            or (i == k and value > frames[i]["upper_MPa"] + 1e-8)
        ):
            raise ValueError("片側の応力に重複または最大点との不一致があります")
        if i == k == j:
            check(value, frames[i]["lower_MPa"])
        tau[i, k, j] = value
    result = []
    for (i, j), r in zip(CONTRASTS, effects, strict=True):
        expected = path["common"]["partition"](tau, i, j)
        if any(expected[k] != r[k] for k in ("first", "second")):
            raise ValueError("材料を交換する順番が異なります")
        for k, v in expected.items():
            if k.endswith("_MPa"):
                check(float(r[k]), v)
        result.append(expected)
    outcome = cycle["response_effects"]([f["lower_MPa"] for f in frames], [f["upper_MPa"] for f in frames])
    for k, v in outcome.items():
        check(float(response[k]), v)
    return dict(step=step, time=time, effects=result, response=outcome)


def extent_frame(rows, frame, material, time):
    """同一の保存点・材料・側で体積を比較し、上下界と診断値間の包含関係を照合。"""
    result = []
    previous = {}
    for raw, limit in zip(rows, (0.05, 0.1, 0.2), strict=True):
        if (
            raw["material"] != material
            or int(raw["step"]) != frame["step"]
            or int(raw["peak_element"]) != frame["maximum_element"]
            or float(raw["limit"]) != limit
        ):
            raise ValueError("同じ材料・姿勢・応力最大点の圧縮域が必要です")
        check(
            [float(raw[k]) for k in ("angle_deg", "time", "peak_MPa", "peak_J", "min_lower_J")],
            [frame["angle"], time, frame["lower_MPa"], frame["maximum"]["witness"]["J"], frame["minimum_J"]],
        )
        row = {
            k: float(raw[k])
            for k in (
                "minimum_gp_J",
                "minimum_upper_J",
                "min_lower_J",
                "peak_J",
                "limit",
                "peak_depth",
                "peak_s",
                "peak_width",
            )
        }
        row.update(
            {k: int(raw[k]) for k in ("gp_count", "cells_lower", "cells_upper", "minimum_element", "peak_element")}
        )
        if (
            not np.isfinite(list(row.values())).all()
            or not 0 < row["min_lower_J"] <= row["minimum_upper_J"] + 1.0e-10
            or row["minimum_gp_J"] < row["min_lower_J"] - 1.0e-10
            or row["minimum_element"] < 1
            or not 0 <= row["cells_lower"] <= row["cells_upper"]
            or row["gp_count"] < previous.get("gp_count", 0)
            or (row["gp_count"] > 0) != (row["minimum_gp_J"] < limit)
        ):
            raise ValueError("圧縮域の要素数・積分点数と体積比が不一致です")
        for key in ("initial", "deformed"):
            for part in ("mm3", "gp_mm3", "peak_lower_mm3", "peak_upper_mm3", "lower_mm3", "upper_mm3"):
                column = key + "_" + part
                row[column] = float(raw[column])
            total, lo, hi, gp, x, y = (
                row[key + "_" + q]
                for q in ("mm3", "lower_mm3", "upper_mm3", "gp_mm3", "peak_lower_mm3", "peak_upper_mm3")
            )
            if (
                not 0 < total < np.inf
                or not 0 <= lo <= hi <= total * (1 + 1e-11)
                or hi - lo > 0.01 * hi + 1e-15
                or not 0 <= x <= y <= hi + 1.0e-15
                or x > lo + 1.0e-15
                or not 0 <= gp <= total * (1 + 1e-11)
                or (gp > 0) != (row["gp_count"] > 0)
                or (row["min_lower_J"] >= limit and lo > 0)
                or hi + 1.0e-15 < previous.get(key + "_lower_mm3", 0)
                or not np.isclose(total, previous.get(key + "_mm3", total), rtol=1e-10, atol=1e-15)
            ):
                raise ValueError("圧縮域の包含関係・体積または上下界の不一致です")
            fractions = [float(raw[key + "_" + x + "_fraction"]) for x in ("lower", "upper")]
            if not np.allclose(fractions, [lo / total, hi / total], rtol=1e-10, atol=0):
                raise ValueError("圧縮域の割合が体積と一致しません")
        result.append(row)
        previous = row
    return result


def attach_exchange(data, root):
    """同じ境界運動、探索条件、区画を持つ保存姿勢だけを対応させる。"""
    header = root / "diagnostic.json"
    meta = json.loads(header.read_text())
    files = meta["files"]
    required = {"bounds.csv", "witnesses.csv", "effects.csv", "fiber.csv", "response.csv"}
    if "extent.csv" in files:
        required.add("extent.csv")
    if (
        meta["diagnostic_only"] is not True
        or set(files) != required
        or any(worker.digest(root / k) != s for k, s in files.items())
        or set(meta["histories"]) != set(MATERIALS)
    ):
        raise ValueError("4 材料の交換表または検査記録の署名に不一致があります")
    histories = []
    controls = None
    steps = meta["common_steps"]
    if not steps or steps != list(range(len(steps))):
        raise ValueError("無負荷から順に保存した履歴が必要です")
    for name in MATERIALS:
        proof = meta["histories"][name]
        cfg = proof["configuration"]
        wall = proof["common_wall"]
        ratios = proof["work_ratios"]
        matches = [r for r in data if r["source"] == proof["source"] and not r.get("refined")]
        if (
            len(matches) != 1
            or cfg["material"] != name
            or cfg["bonded_columns"] != 2
            or cfg["begin"] != "zero"
            or not cfg.get("outer_edges")
            or not cfg.get("finite_wall")
            or not cfg.get("ridge_wall")
            or not wall["finite_ridges"]
            or wall["tangent_screen"]
            or not wall["transverse_support"]
            or [p["step"] for p in wall["poses"]] != steps
            or set(ratios) != {"cut", "wall", "p2"}
            or not all(0 <= v <= 0.02 for v in ratios.values())
        ):
            raise ValueError("同じ材料・接触条件で全履歴を照合してください")
        s = matches[0]
        item = (s["study"], s["peak"], cfg["rules"], cfg["partition"], wall["total"])
        if (
            s["material"] != name
            or not s["cycle"]
            or not s["outer"]
            or cfg["source"] != s["study"]
            or [f["step"] for f in s["frames"]] != steps
            or (controls is not None and controls != item)
        ):
            raise ValueError("比較する立体の履歴または共通条件が異なります")
        controls = item
        histories.append(s)

    def rows(key, n):
        records = cycle["io"]["read"](root / (key + ".csv"))
        if len(records) != len(steps) * n:
            raise ValueError("各時刻の検査に必要な行が欠落しています")
        return [records[i : i + n] for i in range(0, len(records), n)]

    samples = [
        contrast_frame(fs, b, w, e, r[0])
        for fs, b, w, e, r in zip(
            zip(*(s["frames"] for s in histories), strict=True),
            rows("bounds", 4),
            rows("witnesses", 64),
            rows("effects", 5),
            rows("response", 1),
            strict=True,
        )
    ]
    if any(t["time"] >= u["time"] for t, u in itertools.pairwise(samples)):
        raise ValueError("試行の時刻が単調でありません")
    if "extent.csv" in files:
        table = rows("extent", len(histories) * 3)
        # 入力は材料ごとに全姿勢、各姿勢で 3 診断値。時刻順へ並べ替える。
        flat = [r for group in table for r in group]
        total = None
        for i, sample in enumerate(samples):
            sample["extent"] = []
            for j, h in enumerate(histories):
                start = 3 * (j * len(steps) + i)
                series = extent_frame(flat[start : start + 3], h["frames"][i], h["material"], sample["time"])
                if total is not None:
                    check(series[0]["initial_mm3"], total)
                total = series[0]["initial_mm3"]
                sample["extent"].append(series)
    data[0]["exchange"] = dict(sha=worker.digest(header), sources=[s["source"] for s in histories], samples=samples)


def build(roots, coverages=(), cycles=()):
    data = []
    sources = {}
    for folder in roots:
        item = load(folder)
        if item["source"] in sources:
            raise ValueError("同じ履歴が重複しています")
        sources[item["source"]] = (item, json.loads((folder / "diagnostic.json").read_text())["configuration"])
        data.append(item)

    def pair(folder):
        key = json.loads((folder / "diagnostic.json").read_text())["source"]
        if key not in sources:
            raise ValueError("区間に対応する元の履歴がありません")
        return sources[key]

    for folder in coverages:
        attach_coverage(*pair(folder), folder)
    used = set()
    for folder in cycles:
        item, cfg = pair(folder)
        if item["source"] in used:
            raise ValueError("追加した往復の履歴が重複しています")
        data.insert(data.index(item), adaptive(item, cfg, folder))
        used.add(item["source"])
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("histories", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--coverage", type=Path, action="append", default=[])
    p.add_argument("--cycle", type=Path, action="append", default=[])
    p.add_argument("--exchange", type=Path, help="移行なし・基質・線維・両方で全姿勢を照合した結果")
    a = p.parse_args()
    data = build(a.histories, a.coverage, a.cycle)
    if a.exchange:
        attach_exchange(data, a.exchange)
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html, css, js = [(here / "pip-diagnostics" / ("rim-path." + s)).read_text() for s in ("html", "css", "js")]
    doc = html.replace("/* style */", css).replace("/* script */", js).replace("/* data */", raw)
    a.out.mkdir(parents=True)
    (a.out / "index.html").write_text(doc)
    jobs.save(
        a.out / "sources.json",
        [{k: v for k, v in r.items() if k not in ("frames", "reference", "exchange")} for r in data],
    )
    print(len(data), "series", sum(len(r["frames"]) for r in data), "states")


if __name__ == "__main__":
    main()
