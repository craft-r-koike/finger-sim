"""掌側の接触対の両向きを対比するオフライン画面。全要因の数値を読み戻して検算する。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import re
import runpy
from collections import defaultdict
from pathlib import Path

import numpy as np

from fingersim.fem.pip.study import plan

HERE = Path(__file__).parent
VIEW = HERE / "pip-diagnostics"
direction = runpy.run_path(str(HERE / "check-pip-direction.py"))
QUANTITIES = ("p95_MPa", "load_N", "area_mm2")
PAIRS = ("fds_radial_fdp", "fds_ulnar_fdp", "fdp_a3", "fds_p2")
LABELS = {
    "two": "通常・自動",
    "reverse": "逆向き・一部公称",
    "nominal_two": "通常・公称",
    "nominal_reverse": "逆向き・全て公称",
}
PERMITTED = {
    ("two", "reverse"): "主面と剛性を変更",
    ("nominal_two", "nominal_reverse"): "公称剛性を保って主面だけ変更",
    ("two", "nominal_two"): "通常向きで剛性を変更",
    ("reverse", "nominal_reverse"): "逆向きで FDS・中節骨の剛性だけ変更",
}


def number(v):
    value = float(v) if v else None
    if value is not None and not np.isfinite(value):
        raise ValueError("非有限値の検出")
    return value


def equal(a, b):
    return (a is b) if a is None or b is None else np.isclose(a, b, atol=2.0e-11, rtol=2.0e-11)


def verify(values, parts):
    if len(values) != 8 or len(parts) != 3:
        raise ValueError("8 条件と 3 物理量が必要です")
    sides = [values[i]["grouping_face"] for i in (0, 7)]
    for i, r in enumerate(values):
        k = 4 * int(r["motion"]) + 2 * int(r["projection"]) + int(r["grouping"])
        if i != k or r["grouping_face"] != sides[i % 2]:
            raise ValueError("配置・投影・面の順序が違います")
        p, f, a = [number(r[v]) for v in QUANTITIES]
        if a is None or f is None or a < 0 or f < 0 or (a == 0) != (p is None) or (a == 0) != (f == 0):
            raise ValueError("非接触状態と面圧の定義が不一致です")
        if p is not None:
            area = number(r["face_area_mm2"])
            load = number(r["face_load_N"])
            if not (
                0 < area <= a + 1e-12 and 0 < load <= f + 1e-12 and equal(p, load / area) and int(r["face_id"]) >= 1
            ):
                raise ValueError("面番号と面圧の記録が不正です")
        if i % 2 and any(not equal(number(r[k]), number(values[i - 1][k])) for k in QUANTITIES[1:]):
            raise ValueError("面を振り替えると総量が変化します")
    result = []
    for key, r in zip(QUANTITIES, parts, strict=True):
        cube = [number(v[key]) for v in values]
        first, second = (number(values[i]["solver_" + key]) for i in (0, 7))
        change = second - first if first is not None and second is not None else None
        correction = change - (cube[-1] - cube[0]) if None not in (change, cube[0], cube[-1]) else None
        e = direction["effects"](cube)
        expected = dict(first=first, second=second, solver_delta=change, reconstruction=correction, **e)
        if (
            r["quantity"] != key
            or int(r["defined"]) != sum(v is not None for v in cube)
            or any(not equal(number(r[k]), v) for k, v in expected.items())
        ):
            raise ValueError("主面を替えたときの内訳が一致しません")
        result.append([first, second, *e.values(), correction, *cube])
    return dict(
        metrics=result,
        faces=[int(v["face_id"]) if v["face_id"] else None for v in values],
        original=[int(values[i]["solver_face"]) if values[i]["solver_face"] else None for i in (0, 7)],
        surfaces=sides,
    )


def read(folder):
    registry = {v.key: (k.removeprefix("volar_section4_"), v) for k, v in plan("directions").items()}
    grouped = [defaultdict(list), defaultdict(list)]
    sources = set()
    for collection, field in zip(grouped, ("values", "effects"), strict=True):
        with (folder / f"direction-{field}.csv").open() as f:
            for row in csv.DictReader(f):
                sources.add(
                    tuple(row[k] for k in ("first_id", "second_id", "first_sha256", "second_sha256", "changed"))
                )
                order = int(row["order"])
                if order not in (2, 4, 8) or float(row["angle_deg"]) != float(row["step"][1:]):
                    raise ValueError("積分次数・角度が不正です")
                collection[row["contact"], order, row["step"]].append(row)
    if len(sources) != 1 or grouped[0].keys() != grouped[1].keys():
        raise ValueError("一次出力と内訳の対応不良")
    x, y, h, j, _ = sources.pop()
    (u, a), (v, b) = registry[x], registry[y]
    if (u, v) not in PERMITTED or not all(re.fullmatch("[0-9a-f]{64}", s) for s in (h, j)):
        raise ValueError("未対応の対照または出典の欠落")
    angles = a.angles[a.preload :]
    steps = [("f" if i <= angles.argmax() else "e") + f"{val:g}" for i, val in enumerate(angles)]
    if steps != [f"f{i}" for i in range(91)] + [f"e{i}" for i in range(89, -1, -1)]:
        raise ValueError("往復の指定角が 1° 刻みではありません")
    orders = sorted({k[1] for k in grouped[0]})
    grid = {}
    for key in PAIRS:
        grid[key] = {}
        for n in orders:
            grid[key][n] = [verify(*(g[key, n, t] for g in grouped)) for t in steps]
    if len(grouped[0]) != len(PAIRS) * len(orders) * len(steps):
        raise ValueError("指定角度以外のデータがあります")
    return dict(
        name=PERMITTED[u, v],
        first=LABELS[u],
        second=LABELS[v],
        source={x: h, y: j},
        orders=orders,
        steps=steps,
        grid=grid,
        flip=a.reverse != b.reverse,
        constant=a.nominal_penalty and b.nominal_penalty,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    db = [read(folder) for folder in args.folders]
    if len({r["name"] for r in db}) != len(db):
        raise ValueError("同じ比較が重複しています")
    sources = {}
    for item in db:
        for key, h in item["source"].items():
            if sources.setdefault(key, h) != h:
                raise ValueError("同じ条件に別の計算結果が混在しています")
    payload = base64.b64encode(
        gzip.compress(json.dumps(db, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
    ).decode()
    page = (VIEW / "direction.html").read_text()
    for mark, text in [
        ("CSS", (VIEW / "direction.css").read_text()),
        ("DATA", payload),
        ("JS", (VIEW / "direction.js").read_text()),
    ]:
        page = page.replace(f"__{mark}__", text)
    with args.out.open("x") as f:
        f.write(page)
    print(len(db), "contrasts", len(sources), "sources")


if __name__ == "__main__":
    main()
