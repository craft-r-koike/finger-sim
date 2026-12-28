"""独立の面内細分結果を照合し、面圧の交換順序による違いを表示する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.pressure_split import path_statistics

assets = Path(__file__).with_name("pip-diagnostics")
axes = ("corner_X", "corner_u", "extra_X", "extra_u", "stiffness", "grouping")
contacts = ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2")
direct = ("first", "second", "coarse_8", "fine_8", "parent_k", "grouped", "restricted")
other = ("solver_to_8", "retessellation", "domain")


def read(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("圧力表の列が不正です")
        return list(reader)


def check(x, y):
    if (math.isnan(x) and math.isnan(y)) or (
        math.isfinite(x) and math.isfinite(y) and math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-9)
    ):
        return
    raise ValueError(f"面圧の再計算が一致しません {x} {y}")


def num(txt):
    if txt == "":
        return math.nan
    x = float(txt)
    if not math.isfinite(x):
        raise ValueError("非接触の値は空欄にしてください")
    return x


def record(r, ref):
    """別の計算と共通する7種類の圧力、全順序と両端の差、貫入判定を照合。"""

    def p(k):
        return num(r[k + "_MPa"])

    for k in direct:
        check(p(k), float(ref[k + "_MPa"] or "nan"))
    level = num(r["gap_limit_mm"])
    gap = np.array([num(r[f"gap{i:04b}_mm"]) for i in range(16)])
    v = np.array([p(f"p{i:06b}") for i in range(64)])
    dim = (2,) * 6
    if not level > 0 or not np.all(np.isfinite(gap) & (gap >= 0)) or np.any(v < 0) or any(p(k) < 0 for k in direct):
        raise ValueError("面圧、貫入または上限の不正値")
    check(gap.max(), num(r["max_sample_gap_mm"]))
    if int(r["over_limit"]) != np.sum(gap > level) or int(r["contacts"]) != np.isfinite(v).sum():
        raise ValueError("上限超過または接触の組数が不一致です")
    stats = path_statistics(v.reshape(dim), axes, allowed=np.repeat(gap <= level, 4).reshape(dim))
    a, b = p("first"), p("second")
    residual = [(b - p("fine_8")) - (a - p("coarse_8")), v[0] - p("coarse_8"), p("fine_8") - v[-1]]
    for i, k in ((60, "parent_k"), (62, "grouped"), (63, "restricted")):
        check(v[i], p(k))
    check(b - a, p("solver_difference"))
    for k, y in zip(other, residual, strict=True):
        check(p(k), y)
    complete = bool(stats["all_terms"] and np.isfinite(residual).all())
    if r["defined"] != str(complete):
        raise ValueError("全条件での寄与の有無が一致しません")
    for k in axes:
        for end in ("_MPa", "_min_MPa", "_max_MPa"):
            check(num(r.get(k + end, "")), stats["all_terms"].get(k + end, math.nan))

    def group(name):
        s = stats[name]
        if not (complete and s):
            return None
        check(b - a, sum(s[k + "_MPa"] for k in axes) + sum(residual))
        return [[s[k + end] for end in ("_MPa", "_min_MPa", "_max_MPa")] for k in axes]

    bounds = [[num(r[side + "_" + k + "_mm"]) for side in ("primary", "secondary")] for k in axes[:4]]
    if not np.all(np.isfinite(bounds)) or np.min(bounds) < 0:
        raise ValueError("両面の節点移動量が不正です")
    return dict(
        a=a,
        b=b,
        v=v.tolist(),
        gap=gap.tolist(),
        limit=level,
        all=group("all_terms"),
        kept=group("limited_terms"),
        correction=residual,
        count=stats["available"],
        safe=stats["admissible"],
        bounds=bounds,
    )


def key(r):
    return (r["contact"], r["phase"], num(r["angle_deg"]))


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def build(name, folder, scale):
    info = json.loads((folder / "exchange.json").read_text())
    path = folder / "exchange.csv"
    if (
        info["steps"] is not None
        or info["order"] != 8
        or info["axes"] != list(axes)
        or info["rows"] != 724
        or info["sha256"] != worker.digest(path)
    ):
        raise ValueError("全周期の交換試験の条件またはハッシュが一致しません")
    inputs = info["inputs"]
    if len(inputs) != 2 or inputs[0]["key"] == inputs[1]["key"]:
        raise ValueError("異なる格子の指定が必要です")
    raw, previous = read(path), read(scale)
    expected = [(k, "flexion" if i <= 90 else "extension", min(i, 180 - i)) for k in contacts for i in range(181)]
    curves = {k: [] for k in contacts}

    def index(rows, old=False):
        d = {}
        for r in rows:
            k = key(r)
            if (
                k in d
                or any(
                    r[tag] != m["key"] or (old and r[tag + "_xplt"] != m["xplt"])
                    for m, tag in zip(inputs, ("first", "second"), strict=True)
                )
                or (old and r["axis"] != "level")
            ):
                raise ValueError("入力の節点履歴、変更軸または重複した姿勢を確認してください")
            d[k] = r
        if set(d) != set(expected):
            raise ValueError("全4接触対、各181姿勢が必要です")
        return d

    x, y = index(raw), index(previous, True)
    for k in expected:
        curves[k[0]].append(record(x[k], y[k]))
    return clean(dict(name=name, curves=curves, inputs=inputs, exchange=info["sha256"], reference=worker.digest(scale)))


def export(data):
    for pair in data:
        for k, curve in pair["curves"].items():
            for i, r in enumerate(curve):
                line = dict(
                    pair=pair["name"],
                    contact=k,
                    phase="flexion" if i <= 90 else "extension",
                    angle_deg=min(i, 180 - i),
                    first_MPa=r["a"],
                    second_MPa=r["b"],
                    defined=r["all"] is not None,
                    with_pressure=r["count"],
                    within_limit=r["safe"],
                    over_limit=sum(g > r["limit"] for g in r["gap"]),
                    limit_mm=r["limit"],
                    maximum_mm=max(r["gap"]),
                )
                for j, term in enumerate(axes):
                    for mode in ("all", "kept"):
                        values = r[mode][j] if r[mode] else [None] * 3
                        for suffix, v in zip(("", "_min", "_max"), values, strict=True):
                            line[mode + "_" + term + suffix + "_MPa"] = v
                line.update({tag + "_MPa": v for tag, v in zip(other, r["correction"], strict=True)})
                yield line


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", action="append", required=True, nargs=3, metavar=("NAME", "EXCHANGE", "SCALE_CSV"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if len(set(x[0] for x in a.pair)) != len(a.pair) or a.out.exists():
        p.error("異なる条件名と新しい出力先が必要です")
    data = [build(name, Path(x), Path(s)) for name, x, s in a.pair]
    table = list(export(data))
    page = (assets / "exchange.html").read_text()
    for k, v in (
        ("style", (assets / "exchange.css").read_text()),
        ("script", (assets / "exchange.js").read_text()),
        ("data", json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")),
    ):
        page = page.replace("/* " + k + " */", v)
    a.out.mkdir(parents=True)
    with (a.out / "effects.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    meta = dict(
        comparisons=[{k: v for k, v in q.items() if k != "curves"} for q in data],
        output=worker.digest(a.out / "effects.csv"),
    )
    (a.out / "inputs.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    (a.out / "index.html").write_text(page)
    print(
        len(table),
        "records",
        sum(v["defined"] for v in table),
        "complete",
        sum(v["over_limit"] > 0 for v in table),
        "with over-limit mixtures",
    )


if __name__ == "__main__":
    main()
