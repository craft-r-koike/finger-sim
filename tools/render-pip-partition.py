"""連成立体の格子・P95 の集計区画・積分則を区別し、往復中の全姿勢を表示する。"""

from __future__ import annotations

import argparse
import json
import runpy
from collections import defaultdict
from pathlib import Path

from fingersim.fem import worker

base = Path(__file__).parent
api = runpy.run_path(str(base / "check-pip-partition.py"))
pressure = runpy.run_path(str(base / "render-pip-coupled-pressure.py"))
num = pressure["number"]
check = pressure["check"]


def measures(records, previous, original):
    """一つの変形場で、区画を替えても荷重・面積は同じ。面積区間と順位面の圧力も照合。"""
    first = records[0]
    k = first["contact"]
    u, f, total, area, gap, limit = map(
        num,
        (
            first[name]
            for name in ("original_MPa", "native_integral_MPa", "normal_N", "area_mm2", "sampled_gap_mm", "limit_mm")
        ),
    )
    check(num(original[k + "_p95_MPa"]), u)
    if min(total, area, gap) < 0 or limit <= 0 or (area > 0) != (f is not None):
        raise ValueError("面積または接触が不正です")
    for name, val, err in (("normal_N", total, "integral_load_l1_N"), ("area_mm2", area, "integral_area_l1_mm2")):
        if abs(val - num(original[k + "_" + name])) > num(first[err]) + 1e-9:
            raise ValueError("積分の差と主面ごとの絶対差が一致しません")
    if (original["phase"], num(original["angle_deg"])) != (first["phase"], num(first["angle_deg"])):
        raise ValueError("保存姿勢が一致しません")
    last = None
    items = []
    for r in records:
        if any(
            r[name] != first[name]
            for name in (
                "phase",
                "angle_deg",
                "original_MPa",
                "original_face",
                "native_integral_MPa",
                "trial",
                "source",
                "native",
                "sampled_gap_mm",
                "limit_mm",
                "sampled_gap_ok",
                "integral_load_l1_N",
                "integral_area_l1_mm2",
            )
        ):
            raise ValueError("同じ姿勢・積分値の系列が必要です")
        if pressure["flag"](r["sampled_gap_ok"]) != (gap <= limit):
            raise ValueError("貫入検査が一致しません")
        check(num(r["area_mm2"]), area)
        check(num(r["normal_N"]), total)
        p = num(r["p95_MPa"])
        if (p is None) != (area == 0) or not 0 <= int(r["active"]) <= int(r["rows"]) * int(r["columns"]):
            raise ValueError("区画が変わると接触の有無が変わっています")
        if p is None:
            if num(r["face_id"]) is not None or int(r["active"]) or num(r["delta_MPa"]) is not None:
                raise ValueError("離隔した面に順位があります")
            items.append(None)
            continue
        a, b, v, lo, hi, m = map(
            num,
            (
                r[name]
                for name in (
                    "face_area_mm2",
                    "face_load_N",
                    "max_MPa",
                    "distance_to_low_mm2",
                    "distance_to_high_mm2",
                    "rank_margin_fraction",
                )
            ),
        )
        x, y, n, cols, h = map(int, (r[name] for name in ("x", "y", "face_id", "columns", "rows")))
        if (
            a <= 0
            or b < 0
            or min(lo, hi) < -1e-12
            or p > v + 1e-12
            or not 0 <= x < cols
            or not 0 <= y < h
            or n != cols * y + x + 1
            or a > area + 1e-10
            or b > total + 1e-10
            or not int(r["active"])
        ):
            raise ValueError("P95 の順位面が不正です")
        check(p, b / a)
        check(a, lo + hi)
        check(m, min(lo, hi) / area)
        check(num(r["delta_MPa"]), None if last is None else p - last)
        last = p
        items.append([p, int(r["active"]), a / area, m, n, y, x, v])
    if previous is not None and previous != [(int(r["rows"]), int(r["columns"])) for r in records]:
        raise ValueError("共通区画の分割数が異なります")
    return [u, f, area, total, gap / limit, items]


def build(path, trials):
    rows = pressure["read"](path)
    (axis,) = {r["axis"] for r in rows}
    (order,) = {int(r["order"]) for r in rows}
    (top,) = {int(r["top"]) for r in rows}
    levels = api["steps"](top)
    (family,) = {r.get("spacing", "uniform") for r in rows if int(r["native"]) > 1}
    if (
        family not in ("uniform", "edge3", "dyadic", "registered")
        or axis not in ("fds_w", "fds_l", "a3_c", "a3_l")
        or order not in (2, 4, 8)
    ):
        raise ValueError("系列が不正です")
    record = {}
    seen = {}
    groups = defaultdict(dict)
    for r in rows:
        n, k, i = (int(r[v]) for v in ("native", "partition", "step"))
        name = r["trial"]
        meta, poses = trials[name]
        if (
            int(meta[axis]) != n
            or seen.setdefault(n, name) != name
            or meta["source"] != r["source"]
            or r.get("spacing", "uniform") != meta["fds_spacing"]
            or k not in levels
            or i not in poses
        ):
            raise ValueError("格子・解・保存状態の記録が異なります")
        key = (r["contact"], i, n)
        if k in groups[key]:
            raise ValueError("集計区画の重複")
        groups[key][k] = r
    ns = api["native_steps"](max(seen), family)
    if family in ("dyadic", "registered") and (axis != "fds_w" or top % (128 * max(seen))):
        raise ValueError("外縁の二倍刻みと集計区画が一致しません")
    if sorted(seen) != ns or len(ns) < 2:
        raise ValueError("比較に必要な格子が揃いません")
    origin, history = trials[seen[ns[0]]]
    ix = sorted(history)
    pts = [[history[i]["phase"], num(history[i]["angle_deg"])] for i in ix]
    if (
        not pts
        or pts[0] != ["flexion", 0]
        or pts[-1] != ["extension", 0]
        or len({tuple(p) for p in pts}) != len(pts)
        or max(p[1] for p in pts) != 90
    ):
        raise ValueError("指定姿勢の往復が必要です")
    for name in seen.values():
        m, s = trials[name]
        if sorted(s) != ix or any(origin[a] != m[a] for a in (*pressure["axes"], "order", "scale") if a != axis):
            raise ValueError("親、運動または細分軸が異なります")
    keys = api["cp"]["keys"][1:] if axis.startswith("fds_") else api["cp"]["keys"][:1]
    if set(r["contact"] for r in rows) != set(keys):
        raise ValueError("接触対が揃いません")
    for key in keys:
        values = []
        shape = None
        for n in ns:
            vals = []
            for i in ix:
                entries = groups[key, i, n]
                if sorted(entries) != levels:
                    raise ValueError("集計倍率が不足しています")
                seq = [entries[k] for k in levels]
                vals.append(measures(seq, shape, trials[seen[n]][1][i]))
                if shape is None:
                    shape = [(int(r["rows"]), int(r["columns"])) for r in seq]
                    dim = int(axis.endswith("_l"))
                    if shape != [api["shape_at"](shape[-1], dim, top // k) for k in levels]:
                        raise ValueError("区画寸法が倍率と一致しません")
            values.append(vals)
        record[key] = dict(values=values, shape=shape)
    metrics = list(api["curves"](rows))
    for r in metrics:
        r["spacing"] = family
        r.pop("errors", None)
    return dict(axis=axis, order=order, levels=levels, ns=ns, points=pts, contacts=record, spacing=family), metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--series", type=Path, nargs="+", required=True, help="check-pip-partition.py の主面の表")
    p.add_argument("--checks", type=Path, nargs="+", required=True, help="check-pip-loop.py の照合結果")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    parent, trials = pressure["histories"](a.checks)
    data = []
    table = []
    for path in a.series:
        series, report = build(path, trials)
        if any(all(series[k] == q[k] for k in ("axis", "spacing")) for q in data):
            p.error("同じ方向・配置の系列が重複しています")
        series["grades"] = [{k: v for k, v in row.items() if not k.endswith("_source")} for row in report]
        data.append(series)
        table.extend(report)
    assets = base / "pip-diagnostics"
    html = (assets / "partition.html").read_text()
    for name, content in (
        ("style", (assets / "partition.css").read_text()),
        ("script", (assets / "partition.js").read_text()),
        ("data", json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")),
    ):
        html = html.replace("/* " + name + " */", content)
    a.out.mkdir(parents=True)
    api["audit"]["write"](a.out / "curves.csv", table)
    manifest = dict(
        parent=parent,
        series=[worker.digest(x) for x in a.series],
        checks=[worker.digest(x / "loop.json") for x in a.checks],
        curves=worker.digest(a.out / "curves.csv"),
    )
    (a.out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (a.out / "index.html").write_text(html)
    print(len(data), "series", len(table), "curves")


if __name__ == "__main__":
    main()
