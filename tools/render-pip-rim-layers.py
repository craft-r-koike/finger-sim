"""厚さ細分と自由壁の曲線の効果を分け、両方の最大位置で平衡状態と交換した変形を比べる。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import pressure_split, rim_depth

KEYS = ("material", "angle_deg", "factor", "step", "boundary")


def read(root, contour):
    src = root / "diagnostic.json"
    h = json.loads(src.read_text())
    names = {"summary.csv", "stations.csv"}
    if not contour and "effects.csv" in h["files"]:
        names.update(("effects.csv", "probes.csv"))
    if (
        h.get("diagnostic_only") is not True
        or not contour
        and h.get("equilibrium") is not True
        or set(h["files"]) != names
        or any(worker.digest(root / n) != h["files"][n] for n in names)
    ):
        raise ValueError("釣り合いの再検査または保存表の照合が必要です")

    def number(k, v):
        if k in {"material", "trial", "limits"}:
            return v
        if v == "":
            return None
        x = float(v)
        if not math.isfinite(x):
            raise ValueError("表示データに非有限数があります")
        return x

    def rows(n):
        with (root / n).open() as f:
            return [{k: number(k, v) for k, v in r.items()} for r in csv.DictReader(f)]

    return h, worker.digest(src), rows("summary.csv"), rows("stations.csv")


def equal(a, b):
    if not math.isclose(a, b, abs_tol=1.0e-7, rel_tol=2.0e-8):
        raise ValueError("再構成した応力またはその内訳が保存記録と異なります")


def divisions(row):
    k = row["factor"]
    if k not in (2, 4, 8) or (("bone_count" in row) != ("tendon_count" in row)):
        raise ValueError("支持層の分割指定が不正です")
    counts = row.get("bone_count", k), row.get("tendon_count", k)
    if counts not in ((k, k), (k, k // 2), (k // 2, k)) and not (k >= 4 and counts == (k // 2, k // 2)):
        raise ValueError("支持層の両側の分割数が不正です")
    return counts


def cube(data, points, contour):
    counts = divisions(data)
    labels = ("reference", "current", "position") if contour else ("shared", "added", "position")
    prefix = ("fixed", "sampled") if contour else ("coarse", "fine")
    tau = np.full((2, 2, 2), np.nan)
    rows = {}
    for row in points:
        k = tuple(row[c] for c in (*labels[:2], "station"))
        if any(v not in (0, 1) for v in k) or k in rows:
            raise ValueError("位置と変形の組合せが不正です")
        key = tuple(map(int, k))
        if not contour and (any(data[name] != row[name] for name in (*KEYS, "trial")) or divisions(row) != counts):
            raise ValueError("試行または姿勢が異なります")
        j = row["J"]
        if j > 0:
            if not (0 < row["min_stretch"] <= row["max_stretch"] and row["shear_MPa"] >= 0):
                raise ValueError("変形または応力が不正です")
            tau[key] = row["shear_MPa"]
        elif k[0] == k[1] or row["shear_MPa"] is not None:
            raise ValueError("体積比が正でない点に応力を表示できません")
        rows[key] = row
    if len(rows) != 8:
        raise ValueError("位置と変形の全8通りが必要です")
    for i, p in enumerate(prefix):
        equal(data[p + "_peak_MPa"], tau[i, i, i])
        if not 0 <= data[p + "_upper_MPa"] - data[p + "_peak_MPa"] <= 0.00010001 or data[p + "_min_lower_J"] <= 0:
            raise ValueError("応力または体積比の範囲が未確認です")
        for j in (0, 1):
            first = rows[0, 0, j]
            for a in (0, 1):
                r = rows[i, a, j]
                if any(first.get(v) != r.get(v) for v in ("s", "width", "depth", "limits", "element")):
                    raise ValueError("測定点もしくは隣接要素が変わっています")
    equal(data["delta_MPa"], tau[1, 1, 1] - tau[0, 0, 0])
    stats = pressure_split.path_statistics(tau, labels)
    if stats["available"] != data.get("available_orders", 6):
        raise ValueError("比較できる順序の数が不一致です")
    for key, v in stats["all_terms"].items():
        equal(data[key], v)
    return dict(values=data, points=[rows[k] for k in sorted(rows)], effects=stats["all_terms"])


def simultaneous(root, h, summary):
    """同じ四つの材料位置で4解を比較する。表示前に全列を計算し直す。"""
    names = rim_depth.SIDE_ORDER
    first = summary[0]
    k = int(first["factor"])
    pairs = ((k // 2, k // 2), (k, k // 2), (k // 2, k), (k, k))
    cases = {divisions(r): r for r in summary}
    if k < 4 or len(summary) != 4 or set(cases) != set(pairs) or any(r[q] != first[q] for r in summary for q in KEYS):
        raise ValueError("同じ条件で両側の分割だけを変えた4試行が必要です")
    cases = {n: cases[p] for n, p in zip(names, pairs, strict=True)}

    def read_table(file):
        with (root / file).open() as f:
            table = []
            for row in csv.DictReader(f):
                r = {
                    name: (value if name in ("case", "site", "quantity", "limits", "material") else float(value))
                    for name, value in row.items()
                }
                if any(first[q] != r[q] for q in KEYS):
                    raise ValueError("4試行で角度、材料、境界または分割数が違います")
                table.append({q: v for q, v in r.items() if q not in KEYS})
            return table

    data = read_table("probes.csv")
    probes = {(r["site"], r["case"]): r for r in data}
    if len(data) != 16 or set(probes) != {(i, j) for i in names for j in names}:
        raise ValueError("組合せごとの材料点の記録がありません")
    expected = {}
    for key in ("peak_MPa", "mean_MPa", "gp_MPa", "support_energy_N_mm", "p2_MPa", "load_N", "min_lower_J"):
        y = [r["fine_" + key] for r in cases.values()]
        if all(v is None for v in y):
            continue
        high = [r["fine_upper_MPa"] for r in cases.values()] if key == "peak_MPa" else None
        expected[key] = rim_depth.side_effects(y, high)
    for i in names:
        own = probes[i, i]
        equal(own["shear_MPa"], cases[i]["fine_peak_MPa"])
        for j in names:
            r = probes[i, j]
            if (
                any(r[q] != own[q] for q in ("s", "width", "depth", "limits"))
                or any(not 0 <= r[q] <= 1 for q in ("s", "width", "depth"))
                or not r["min_stretch"] > 0
                or not 0 < cases[j]["fine_min_lower_J"] <= r["J"] + 1e-9
                or not 0 <= r["shear_MPa"] <= cases[j]["fine_upper_MPa"] + 1.0e-7
            ):
                raise ValueError("材料位置、体積比または応力が対応していません")
        for key in ("shear_MPa", "J", "energy_MPa"):
            expected[i + "_site_" + key] = rim_depth.side_effects([probes[i, j][key] for j in names])
    saved = read_table("effects.csv")
    if len(saved) != len(expected) or {r["quantity"] for r in saved} != set(expected):
        raise ValueError("4試行の効果の表が不一致です")
    for r in saved:
        for q, v in expected[r["quantity"]].items():
            equal(r[q], v)
    return dict(
        cases={n: h["sources"][r["trial"]] for n, r in cases.items()},
        points=[[probes[i, j] for j in names] for i in names],
        effects=expected,
    )


def build(layers, contour, sides=()):
    table = {}
    for root in layers:
        h, digest, summary, points = read(root, False)
        groups = defaultdict(list)
        for row in points:
            groups[row["trial"]].append(row)
        if (
            set(groups) != set(h["sources"])
            or len(summary) != len(groups)
            or {r["trial"] for r in summary} != set(groups)
        ):
            raise ValueError("厚さ細分の比較対象が不足しています")
        for s in summary:
            src = h["sources"][s["trial"]]
            if src in table:
                raise ValueError("試行が重複しています")
            table[src] = dict(history=h["history"], source=src, layer=digest, base=cube(s, groups[s["trial"]], False))
    # 一部の試行を既存の細分表から再利用した場合は、同じ履歴・出力を再照合する。
    for root in sides:
        h, digest, summary, _ = read(root, False)
        if "effects.csv" not in h["files"]:
            raise ValueError("分割の組合せの資料がありません")
        study = simultaneous(root, h, summary)
        for item in build([root], []):
            src = item["source"]
            if src in table:
                original = table[src]
                if "series" in original or original["history"] != item["history"]:
                    raise ValueError("他の履歴または重複の組合せです")
                a, b = original["base"]["values"], item["base"]["values"]
                if divisions(a) != divisions(b) or any(b[k] != v for k, v in a.items()):
                    raise ValueError("再利用した試行の基準値が変わっています")
            else:
                table[src] = item
            table[src].update(series=digest, simultaneous=study)
    for root in contour:
        h, digest, summary, points = read(root, True)
        record = table.get(h["source"])
        if (
            not record
            or "corrected" in record
            or h["history"] != record["history"]
            or len(summary) != 1
            or h["resampled_shape_depth"] != 0
            or h["resampled"] != worker.digest(root / "resampled" / "diagnostic.json")
        ):
            raise ValueError("比較する壁形状または元の厚さ細分の照合に失敗しました")
        s = summary[0]
        fixed = record["base"]["values"]
        if any(fixed[k] != s[k] for k in KEYS) or divisions(s) != divisions(fixed):
            raise ValueError("壁形状の比較条件が異なります")
        for key, value in s.items():
            if key.startswith("fixed_"):
                other = fixed["fine_" + key[6:]]
                if other is not None or value is not None:
                    equal(value, other)
        record.update(contour=digest, corrected=cube(s, points, True))
    if not table:
        raise ValueError("厚さ方向の照合データがありません")
    return list(table.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("layers", type=Path, nargs="+")
    p.add_argument("--contour", type=Path, nargs="*", default=[])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sides", type=Path, nargs="+", default=[])
    a = p.parse_args()
    data = build(a.layers, a.contour, a.sides)
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    here = Path(__file__).parent / "pip-diagnostics"
    html, js, css = [(here / ("rim-layers." + s)).read_text() for s in ("html", "js", "css")]
    doc = html.replace("/* style */", css).replace("/* script */", js).replace("/* data */", raw)
    a.out.mkdir(parents=True)
    (a.out / "index.html").write_text(doc)
    audit = [{k: v for k, v in row.items() if isinstance(v, str)} for row in data]
    (a.out / "inputs.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(len(data), "layer comparisons", len(a.contour), "contour controls")


if __name__ == "__main__":
    main()
