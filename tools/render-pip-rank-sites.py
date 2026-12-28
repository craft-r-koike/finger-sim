"""屈曲した基節骨の上で P95 を担う中央索の面を追う。保存した変形と接触の再検査が前提。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.geometry import bones, rotate
from fingersim.fem.pip.pressure import pressure_interval

template = Path(__file__).with_name("pip-diagnostics")


def validate(g, d):
    """主面の番号、面積順、力と接触位置を再集計。"""
    rows, width = g["rows"], g["width"]
    p = np.asarray(d["points"])
    if p.shape != (2 * (rows + 1) * (width + 1), 3) or not np.isfinite(p).all():
        raise ValueError("表示する主面格子が不正です")
    v = d["values"]
    z = d["proof"]
    if not (
        0 <= v["force"] < 1e-9
        and 0 < v["minimum"]
        and 0 <= v["upper"] <= 0.031
        and 0 <= z["projection_mm"] <= 1e-8
        and all(0 <= z[k] < 1e-10 for k in ("max_area_mm2", "max_load_N", "max_nodal_N"))
    ):
        raise ValueError("局所の釣り合いまたは投影の照合に失敗しています")
    area, force = np.zeros((2, rows * g["columns"]))
    high = 0.0
    n = 0
    for q in d["faces"]:
        j = q["local"]
        a, b = divmod(j, width)
        k = a * g["columns"] + g["first"] + b
        if not (
            0 <= a < rows
            and q["face"] == k + 1
            and area[k] == 0
            and q["area"] > 0
            and q["load"] > 0
            and 0 < q["peak"] <= v["upper"] + 1.0e-10
            and np.isclose(q["pressure"], q["load"] / q["area"], rtol=1e-13, atol=0)
            and q["triangles"]
            and min(q["triangles"]) > 0
            and max(q["triangles"]) <= len(g["p1"][1])
            and np.shape(q["position"]) == (3,)
            and np.isfinite(q["position"]).all()
            and q["samples"] > 0
        ):
            raise ValueError("面積、圧力または CT 面の対応に不正があります")
        area[k], force[k] = q["area"], q["load"]
        n += q["samples"]
        if q["pressure"] > v["cut"]:
            high += area[k]
    r = pressure_interval(area, force)
    if (
        r is None
        or v["rank"] != r["face_id"]
        or n != z["samples"]
        or not np.allclose(
            [v[k] for k in ("area", "load", "high", "margin", "pressure")],
            [area.sum(), force.sum(), high, high - 0.05 * area.sum(), r["p95_MPa"]],
            atol=1.0e-12,
            rtol=1e-12,
        )
    ):
        raise ValueError("面積と荷重の再集計で順位面が一致しません")


def read(root):
    header = json.loads((root / "diagnostic.json").read_text())
    required = {"geometry.json", "contacts.json", "check.csv"}
    if (
        header["diagnostic_only"] is not True
        or set(header["files"]) != required
        or any(worker.digest(root / k) != v for k, v in header["files"].items())
    ):
        raise ValueError("立体照合の記録に欠落か変更があります")
    g = json.loads((root / "geometry.json").read_text())
    series = json.loads((root / "contacts.json").read_text())
    p1, p2 = bones()
    for key, bone, x in (("p1", p1, p1.vertices), ("p2", p2, rotate(p2.vertices, g["angle"]))):
        if not np.array_equal(g[key][1], bone.faces) or not np.allclose(g[key][0], x, rtol=0, atol=1.0e-12):
            raise ValueError("CT 骨面・姿勢が一致しません")
    if (
        g["spacing"] not in ("uniform", "graded")
        or not 0 <= g["first"] < g["first"] + g["width"] <= g["columns"]
        or len(series) != header["states"]
        or [r["mask"] for r in series[:8]] != list(range(8))
        or len({r["values"]["cut"] for r in series}) != 1
        or not all(r["mode"] == "edge" and r["layers"] == g["layers"][r["mask"] >> 1 & 1] for r in series[:8])
        or not all(r["mask"] is None for r in series[8:])
        or bool(header["fibers"]) != (len(series) > 8)
    ):
        raise ValueError("層分割・部位または比較条件の不一致です")
    keys = set()
    for r in series:
        key = (r["mask"], r["mode"], r["layers"])
        if key in keys:
            raise ValueError("比較条件が重複しています")
        keys.add(key)
        validate(g, r)
    return dict(geometry=g, series=series), worker.digest(root / "diagnostic.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data, links = zip(*(read(path) for path in a.sources), strict=True)
    if len({(q["geometry"]["pose"], q["geometry"]["spacing"]) for q in data}) != len(data):
        raise ValueError("同じ姿勢と層配置の重複です")
    html = (template / "rank-sites.html").read_text()
    for name, body in (
        ("style", (template / "rank-sites.css").read_text()),
        ("script", (template / "rank-sites.js").read_text()),
        ("data", json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")),
    ):
        html = html.replace("/* " + name + " */", body)
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "index.html").write_text(html)
    jobs.save(a.out / "inputs.json", dict(sources=links, html=worker.digest(a.out / "index.html")))
    print(len(data), "series", sum(len(q["series"]) for q in data), "equilibria")


if __name__ == "__main__":
    main()
