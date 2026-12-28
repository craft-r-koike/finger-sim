"""同じ物質点の応力と低 J 体積、初期・現在の立体および要素内断面を表示する。"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import rim_field, volume

template = Path(__file__).with_name("pip-diagnostics")


def load(root, levels):
    h = json.loads((root / "diagnostic.json").read_text())
    required = (
        {"levels.csv", "summary.csv", "stations.csv"} if levels else {"extent.csv", *(n + ".npz" for n in h["sources"])}
    )
    if (
        h.get("diagnostic_only") is not True
        or h.get("equilibrium") is not True
        or set(h["files"]) != required
        or any(Path(f).name != f or worker.digest(root / f) != v for f, v in h["files"].items())
    ):
        raise ValueError("平衡解または保存した集計の照合に失敗しました")

    def parse(k, v):
        if k in ("trial", "plan", "limits", "side", "material"):
            return v
        if k == "same_plan":
            if v not in ("True", "False"):
                raise ValueError("積分区画の一致フラグが不正です")
            return v == "True"
        if not v:
            return None
        y = float(v)
        if not math.isfinite(y):
            raise ValueError("有限でない集計値があります")
        return y

    with (root / ("levels.csv" if levels else "extent.csv")).open() as f:
        rows = [{k: parse(k, v) for k, v in r.items()} for r in csv.DictReader(f)]
    return h, rows


def check_volume(a, b):
    if not np.allclose(a, b, rtol=1.0e-9, atol=1.0e-22):
        raise ValueError("体積の集計が要素ごとの値と一致しません")


def check_field(a, b):
    if not np.allclose(a, b, rtol=2.0e-8, atol=2.0e-10):
        raise ValueError("最大点での体積比、応力または位置に不一致があります")


def track(axes, ref, cur, stations):
    for row in stations:
        q = np.array([row[k] for k in ("s", "width", "depth")])
        left = np.array([v == "-" for v in row["limits"]])
        ids = []
        local = []
        for a, s, v in zip(axes, q, left, strict=True):
            i, u = rim_field.locate(a, [s], [v])
            ids.append(i[0])
            local.append(u[0])
        index = np.ravel_multi_index(tuple(ids[::-1]), tuple(len(v) - 1 for v in axes[::-1]))
        if index + 1 != row["element"]:
            raise ValueError("追跡する点の所属要素が不一致です")
        X, x, F, _ = rim_field.evaluate_cells(ref[[index]], cur[[index]], np.array([local]))
        check_field(np.linalg.det(F[0]), row["J"])
        lam = np.linalg.svd(F[0], compute_uv=False)
        check_field([lam[0], lam[-1]], [row["max_stretch"], row["min_stretch"]])
        check_field(sum(row[k + "_signed_MPa"] for k in ("matrix", "distortion", "fiber")), row["shear_MPa"])
        row.update(local=local, X=X[0].tolist(), x=x[0].tolist())


def check_bounds(ref, cur, data, rows, rtol):
    n = len(ref)
    p, q = (volume.determinants(a) for a in (ref, cur))
    full = np.column_stack((p[1].sum(1), q[1].sum(1)))
    check_volume(full, data["cell_volume"])
    minimum = volume.bound(p[0], q[0])
    if minimum.lower <= 0 or minimum.index != data["minimum_cell"] or minimum.index + 1 != rows[0]["minimum_element"]:
        raise ValueError("体積比の最小点が不一致です")
    check_field(minimum.location, data["minimum_local"])
    check_field(minimum.upper, rows[0]["minimum_upper_J"])
    values = []
    for i, r in enumerate(rows):
        v = []
        for j, name in enumerate(("initial", "deformed")):
            bounds = data[f"{name}_{i}"]
            if (
                bounds.shape != (n, 2)
                or not np.isfinite(bounds).all()
                or np.any(bounds[:, 0] < 0)
                or np.any(bounds[:, 1] < bounds[:, 0])
                or np.any(bounds[:, 1] > full[:, j] * (1 + 1.0e-10))
            ):
                raise ValueError("要素ごとの体積の上下界が不正です")
            lo, hi = bounds.sum(0)
            total = full[:, j].sum()
            check_volume(r[name + "_mm3"], total)
            if hi - lo > rtol * hi + 1.0e-20:
                raise ValueError("体積の許容幅を超えています")
            for k, value in (("lower", lo), ("upper", hi)):
                check_volume([r[name + "_" + k + "_mm3"], r[name + "_" + k + "_fraction"]], [value, value / total])
            v.append(bounds)
        if (v[1][:, 0] > r["limit"] * v[0][:, 1] + 1.0e-22).any():
            raise ValueError("体積比の閾値と現在体積が矛盾しています")
        values.append(np.column_stack(v))
    return minimum, full, np.stack(values, axis=1), p[0], q[0]


def edges(vertices, shape):
    """付着開始面を実際の幅・厚さの刻みで描く。長手側は最初の4列まで。"""
    cells = vertices.reshape(*shape, 8, 3)
    m = min(4, shape[2])
    # 自由壁の格子と、四隅から長手方向に延びる辺、奥の4辺。
    lines = []
    for a in [*cells[:, :, 0], cells[-1, :, 0]]:
        top = 4 if len(lines) == shape[0] else 0
        lines.append(np.vstack((a[:, top], a[-1, top + 3])).tolist())
    for b in range(shape[1] + 1):
        k = 0 if b < shape[1] else 3
        curve = cells[:, min(b, shape[1] - 1), 0]
        lines.append(np.vstack((curve[:, k], curve[-1, k + 4])).tolist())
    for layer, row, k in ((0, 0, 0), (-1, 0, 4), (0, -1, 3), (-1, -1, 7)):
        curve = cells[layer, row, :m]
        lines.append(np.vstack((curve[:, k], curve[-1, k + (1 if row == 0 else -1)])).tolist())
    for layer, k in ((0, 1), (-1, 5)):
        curve = cells[layer, :, m - 1]
        lines.append(np.vstack((curve[:, k], curve[-1, k + 1])).tolist())
    for row, k in ((0, 1), (-1, 2)):
        curve = cells[:, row, m - 1]
        lines.append(np.vstack((curve[:, k], curve[-1, k + 4])).tolist())
    return lines


def mesh(path, rows, stations, rtol):
    with np.load(path, allow_pickle=False) as data:
        axes = [data[k] for k in ("s", "width", "depth")]
        shape = tuple(len(k) - 1 for k in axes[::-1])
        ref = data["reference"]
        cur = data["current"]
        if ref.shape != (math.prod(shape), 8, 3) or cur.shape != ref.shape:
            raise ValueError("支持層の格子が不正です")
        check_field(data["limits"], [r["limit"] for r in rows])
        minimum, full, vol, p, q = check_bounds(ref, cur, data, rows, rtol)
        track(axes, ref, cur, stations)
        (own,) = [r for r in stations if r["site_factor"] == r["factor"]]
        check_field(data["peak"], [own[k] for k in ("s", "width", "depth")])
        if own["limits"] != "".join("-" if b else "+" for b in data["left"]):
            raise ValueError("材料点を観察する側が異なります")
    ids = {r["element"] - 1 for r in stations}
    ids.update(np.flatnonzero((vol[:, :, 1] > 0).any(1)))
    ids.add(minimum.index)
    cells = []
    for i in sorted(map(int, ids)):
        bound = volume.bound(p[[i]], q[[i]], tolerance=1.0e-8)
        j = np.unravel_index(i, shape)
        span = [list(axis[k : k + 2]) for axis, k in zip(axes, j[::-1], strict=True)]
        cells.append(
            dict(
                id=i + 1,
                range=span,
                X=ref[i].tolist(),
                x=cur[i].tolist(),
                location=bound.location.tolist(),
                minimum=[bound.lower, bound.upper],
                volume=full[i].tolist(),
                limits=vol[i].tolist(),
                D=p[i].ravel().tolist(),
                d=q[i].ravel().tolist(),
            )
        )
    return dict(rows=rows, stations=stations, cells=cells, wire=dict(X=edges(ref, shape), x=edges(cur, shape)))


def group(paths):
    h, table = load(paths[0], True)
    sources = h["sources"]
    stats = {}
    limits = None
    for root in paths[1:]:
        k, rows = load(root, False)
        if (
            k["history"] != h["history"]
            or not (0 < k["rtol"] < 1)
            or set(k["sources"]) != {r["trial"] for r in rows}
            or limits is not None
            and limits != k["limits"]
        ):
            raise ValueError("入力履歴、診断値または試行名が一致しません")
        limits = k["limits"]
        if not limits or not all(v > 0 for v in limits) or sorted(set(limits)) != limits:
            raise ValueError("診断値が正しい順序ではありません")
        grouped = defaultdict(list)
        for r in rows:
            grouped[r["trial"]].append(r)
        for name, records in grouped.items():
            if name not in sources:
                continue
            if sources[name] != k["sources"][name] or name in stats:
                raise ValueError("異なる試行を同じ変形として比較できません")
            if [r["limit"] for r in records] != limits or any(r["side"] != "both" for r in records):
                raise ValueError("同じ診断値での両側の細分が必要です")
            stats[name] = (root / (name + ".npz"), records, k["rtol"])
    if set(stats) != set(sources) or len(stats) not in (2, 3):
        raise ValueError("全ての細分段階が必要です")
    base = [val[1][0] for val in stats.values()]
    first = base[0]
    factors = sorted(r["factor"] for r in base)
    common = len({(r["plan"], r["plan_factor"]) for r in base}) == 1
    if factors not in ([2, 4], [4, 8], [2, 4, 8]) or len(table) != len(factors) ** 2:
        raise ValueError("細分段階の数または記録が不正です")
    if any(any(r[k] != first[k] for k in ("angle_deg", "step", "material", "boundary")) for r in base):
        raise ValueError("同じ姿勢、材料および細分位置を指定してください")
    meshes = []
    for r in sorted(base, key=lambda v: v["factor"]):
        path, rows, rtol = stats[r["trial"]]
        points = sorted((v for v in table if v["factor"] == r["factor"]), key=lambda v: v["site_factor"])
        if [s["site_factor"] for s in points] != factors:
            raise ValueError("全ての格子の最大点が必要です")
        for s in [*points, *rows]:
            if (
                any(s[k] != r[k] for k in ("step", "angle_deg", "boundary", "plan", "factor"))
                or s.get("same_plan", common) != common
                or s.get("plan_factor", r["plan_factor"]) != r["plan_factor"]
            ):
                raise ValueError("格子または積分区画が一致しません")
            check_field([s["peak_MPa"], s["upper_MPa"]], [r["peak_MPa"], r["upper_MPa"]])
        meshes.append(mesh(path, rows, points, rtol))
    for j, target in enumerate(meshes):
        s = target["stations"][j]
        check_field(s["shear_MPa"], s["peak_MPa"])
        for m in meshes:
            other = m["stations"][j]
            check_field(s["X"], other["X"])
            check_field(np.linalg.norm(np.subtract(other["x"], s["x"])), other["movement_mm"])
    return dict(
        angle=first["angle_deg"],
        material=first["material"],
        boundary=first["boundary"],
        common=common,
        limits=limits,
        factors=factors,
        meshes=meshes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--compare",
        nargs="+",
        action="append",
        type=Path,
        required=True,
        help="最大点の追跡結果と、同じ全試行を含む体積の結果ディレクトリを順に指定",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    data = [group(paths) for paths in a.compare]
    html = (template / "rim-extent.html").read_text()
    for name, body in (
        ("style", (template / "rim-extent.css").read_text()),
        ("script", (template / "rim-extent.js").read_text()),
        ("data", json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")),
    ):
        html = html.replace("/* " + name + " */", body)
    a.out.mkdir(parents=True)
    dest = a.out / "index.html"
    dest.write_text(html)
    jobs.save(
        a.out / "inputs.json",
        dict(
            sources=[[worker.digest(v / "diagnostic.json") for v in row] for row in a.compare], html=worker.digest(dest)
        ),
    )
    print(len(data), "series", sum(len(r["meshes"]) for r in data), "equilibria")


if __name__ == "__main__":
    main()
