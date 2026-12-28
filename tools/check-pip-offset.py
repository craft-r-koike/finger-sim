"""法線係数の増加を同じ面の一様な離隔と荷重再配分に分ける。追加の平衡解には数えない。"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import os
import runpy
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure

base = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled-pressure.py")))
audit = base["audit"]
sections = base["paired"]["paired"]["quad"]["sections"]


def subfaces(x, n):
    """積分する側だけを同一の双線形面上で等分する。主面の集計区画は変えない。"""
    if type(n) is not int or n not in (1, 2, 4, 8, 16) or x.ndim != 3 or x.shape[1:] != (4, 3):
        raise ValueError("四角形と 1〜16 の二倍刻みの積分分割が必要です")
    if n == 1:
        return x
    y, z = np.indices((n, n)).reshape(2, -1)
    u = (y[:, None] + np.array([0.0, 1.0, 1.0, 0.0])) / n
    v = (z[:, None] + np.array([0.0, 0.0, 1.0, 1.0])) / n
    op = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], axis=-1)
    return np.einsum("nki,aij->ankj", op, x, optimize=True).reshape(-1, 4, 3)


def projection(a, b, kn, radius, order, n):
    """片側と両側の求積点を元の主面番号へ対応させる。法線剛性は主面から取得。"""
    paired = b.shape[1] == 4
    ids = []
    weights = []
    gaps = []
    if kn.shape != (len(a),) or (paired and not np.all(kn == kn[0])):
        raise ValueError("主面の法線係数、または両面に共通の公称係数が必要です")
    for reverse in range(2 if paired else 1):
        x, y = (b, a) if reverse else (a, b)
        data = sections(subfaces(x, n), y, order, radius, mapping=True)
        j, k = data[:, 4:6].astype(np.int64).T
        if not np.array_equal(data[:, 4:6], np.stack([j, k], axis=1)) or np.any(
            (j < 0) | (j >= len(x) * n * n) | (k < 0) | (k >= len(y))
        ):
            raise ValueError("積分点の対応する面が範囲外です")
        ids.append(k if reverse else j // (n * n))
        weights.append(data[:, 2] * (0.5 if paired else 1.0))
        gaps.append(data[:, 3])
    f, h, g = map(np.concatenate, (ids, weights, gaps))
    if not all(np.isfinite(q).all() and (q > 0).all() for q in (h, g, kn[f])):
        raise ValueError("接触点の面積、貫入、法線係数の検査に失敗しました")
    return f, h, g, kn[f]


def table(n, ids, area, gap, stress):
    peak = np.zeros(n)
    np.maximum.at(peak, ids, gap)

    def integrate(q):
        return np.bincount(ids, area * q, minlength=n)

    return np.stack(
        [integrate(stress > 0), integrate(stress), peak, 0.5 * integrate(stress * gap), integrate(stress**2)], axis=1
    )


def matched(n, points, target):
    f, h, g, k = points
    ref = table(n, f, h, g, k * g)
    if not len(h):
        return ref, None, None
    result = pressure.match_normal_load(h, 2 * k * g, 2 * k, target)
    if result is None:
        return ref, None, None
    offset, p = result
    selected = table(n, f, h, np.maximum(g - offset, 0.0), p)
    if not np.isclose(selected[:, 1].sum(), target, atol=0, rtol=2e-12) or np.any(selected[:, 0] > ref[:, 0]):
        raise ValueError("接触域または指定荷重の照合に失敗しました")
    return ref, selected, offset


@lru_cache
def shifted_kernel():
    src = Path(__file__).with_name("pip-shifted-sections.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "cut.so"
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC", "-shared", str(src), "-o", str(exe)],
            check=True,
        )
        fun = ctypes.CDLL(str(exe)).shifted
    p = np.ctypeslib.ndpointer("float64", flags="C_CONTIGUOUS")
    i = ctypes.c_int
    d = ctypes.c_double
    fun.argtypes = [p, i, p, i, i, i, i, i, d, d, p, d, p]
    fun.restype = i
    return fun


def shifted(a, b, k, radius, order, n, h):
    a, b, k = [np.ascontiguousarray(t, dtype=float) for t in (a, b, k)]
    if (
        a.shape[1:] != (4, 3)
        or b.shape[1:] not in ((4, 3), (3, 3))
        or not len(a)
        or not len(b)
        or k.shape != (len(a),)
        or (k <= 0).any()
        or not all(np.isfinite(t).all() for t in (a, b, k))
        or not 0 <= h < np.inf
        or not 0 < radius < np.inf
        or order not in (4, 8)
        or n not in (1, 2, 4, 8, 16)
    ):
        raise ValueError("接触の向き、面、係数、積分次数、離隔量の不一致")
    out = np.zeros((len(a), 5))
    passes = 2 if b.shape[1] == 4 else 1
    if passes == 2 and np.any(k != k[0]):
        raise ValueError("両側の積分では共通の法線係数が必要です")
    for rev in range(passes):
        x, y = (b, a) if rev else (a, b)
        if shifted_kernel()(x, len(x), y, len(y), y.shape[1], order, n, rev, 1.0 / passes, radius, k, h, out):
            raise ArithmeticError("離隔を引いた区間で面圧を再現できません")
    if not np.isfinite(out).all() or np.any(out < 0):
        raise ValueError("再積分の値に異常があります")
    return out


def fit_shift(a, b, k, radius, order, n, target, predict):
    """離隔とともに変わる接触端を積分の中で追い、各反復で点を取り直す。"""
    if not target > 0 or not np.isfinite(target):
        raise ValueError("正の目標荷重を指定してください")
    ref = shifted(a, b, k, radius, order, n, 0.0)
    if 2 * ref[:, 1].sum() < target:
        return ref, None, None, 0
    lower, upper = 0.0, radius
    c = float(predict or 0.0)
    if not lower <= c <= upper:
        raise ValueError("初期値の距離が投影範囲外です")
    for it in range(1, 49):
        s = shifted(a, b, 2 * k, radius, order, n, c)
        error = s[:, 1].sum() - target
        if abs(error) <= 2.0e-10 * target:
            return ref, s, c, it
        if error > 0:
            lower = c
        else:
            upper = c
        stiffness = s[:, 0] @ (2 * k)
        trial = c + error / stiffness if stiffness else upper
        c = trial if lower < trial < upper else 0.5 * (lower + upper)
    raise ArithmeticError("接触端を取り直して求めた荷重が目標値と一致しません")


def readings(a, b, i, key, order, n):
    x, y, r, k = a.model.surfaces[key]
    loc = a.xyz[i]
    sample = projection(loc[x], loc[y], k * a.info["scale"], r, order, n)
    f0, f1 = (m.area[key][i] for m in (a, b))
    p0, p1 = (pressure.pressure_interval(*m.T) for m in (f0, f1))
    target = f1[:, 1].sum()
    raw, approx, predict = matched(len(x), sample, target)
    ref, moved, offset, iterations = fit_shift(loc[x], loc[y], k * a.info["scale"], r, order, n, target, predict)
    if n == 1:
        base["same"](raw[:, :2], ref[:, :2], "離隔前の積分点の重み")
    original = pressure.pressure_moments(ref)
    if n == 1 and order == a.info["order"]:
        base["same"](ref[:, :2], f0, "再積分")
        if original["face_id"] != p0["face_id"]:
            raise ValueError("元の順位面が異なります")
        base["same"](original["p95_MPa"], p0["p95_MPa"], "元の面圧")
    m = pressure.pressure_moments(moved if moved is not None else np.zeros_like(ref))
    fields = {prefix + "_" + k: v for prefix, state in [("sample", original), ("matched", m)] for k, v in state.items()}
    if moved is None:
        fields = {k: None if k.startswith("matched_") else v for k, v in fields.items()}
    labels = ("sampling", "coefficient", "uniform", "redistribution")
    contrib = {k + "_MPa": None for k in labels}
    if moved is not None:
        v = original["p95_MPa"]
        d = np.diff([p0["p95_MPa"], v, 2 * v, m["p95_MPa"], p1["p95_MPa"]])
        if not np.isclose(d.sum(), p1["p95_MPa"] - p0["p95_MPa"], rtol=1e-10, atol=1e-12):
            raise ValueError("面圧差の内訳が一致しません")
        contrib.update(zip(contrib, d, strict=True))
    return dict(
        first=a.name,
        second=b.name,
        low=a.info["scale"],
        high=b.info["scale"],
        contact=key,
        phase=a.steps[i]["phase"],
        angle_deg=float(a.steps[i]["angle_deg"]),
        index=i,
        order=order,
        subdivision=n,
        points=len(sample[0]),
        first_MPa=p0["p95_MPa"],
        second_MPa=p1["p95_MPa"],
        first_N=f0[:, 1].sum(),
        second_N=target,
        first_area_mm2=f0[:, 0].sum(),
        second_area_mm2=f1[:, 0].sum(),
        first_face=p0["face_id"],
        second_face=p1["face_id"],
        fixed_points_offset_mm=predict,
        fixed_points_p95_MPa=pressure.pressure_moments(approx)["p95_MPa"] if approx is not None else None,
        iterations=iterations,
        offset_mm=offset,
        defined=moved is not None,
        **fields,
        **contrib,
    )


def cases(meta, parent):
    summary = json.loads((meta / "loop.json").read_text())
    checked = meta / "loop-trials.csv"
    if (
        summary["parent"] != parent.deck.case.key
        or summary["xplt"] != parent.row["xplt_sha256"]
        or summary["files"].get(checked.name) != worker.digest(checked)
    ):
        raise ValueError("照合済みの往復と元の立体の記録が異なります")
    rows = audit["records"](checked)
    verified = {(r["trial"], r["source"]): r["accepted"] for r in rows}
    if len(rows) != len(verified) or {q: t for q, t in verified} != summary["trials"]:
        raise ValueError("照合済みの試行の数、名前、または署名が一致しません")
    return verified


def peak_indices(a, b):
    if (
        audit["changed_axes"](a.params, b.params) != ["scale"]
        or a.info["scale"] * 2 != b.info["scale"]
        or a.info["order"] != 4
    ):
        raise ValueError("同じ条件の区間 4 点の解で接触係数だけを 2 倍ずつ増やしてください")
    base["same"](a.model.X, b.model.X, "初期形状")
    idx = base["poses"](a, None)
    if idx != base["poses"](b, None) or any(
        a.steps[i][k] != b.steps[i][k] for i in idx for k in ("index", "time_s", "angle_deg", "phase")
    ):
        raise ValueError("比較する運動または指定姿勢が異なります")
    for key in base["keys"]:
        scores = {}
        for i in idx:
            x, y = a.original(i, key), b.original(i, key)
            if x and y:
                scores[i] = abs(x["p95_MPa"] - y["p95_MPa"])
        if not scores:
            raise ValueError("両側で接触した姿勢がありません")
        i = max(scores, key=scores.get)
        yield key, i, scores[i]


def compare(a, b, sizes):
    for key, i, score in peak_indices(a, b):
        for order, n in [(4, 1), *((8, k) for k in sizes)]:
            yield readings(a, b, i, key, order, n)
        print(a.name, b.name, key, i, score, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("trials", type=Path, nargs="+")
    cli.add_argument("--verified", required=True, type=Path, help="check-pip-loop.py の出力先")
    cli.add_argument("--sizes", nargs="+", type=int, choices=(1, 2, 4, 8, 16), default=[1, 2, 4])
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    if (
        len(a.trials) < 2
        or len({t.name for t in a.trials}) != len(a.trials)
        or a.sizes != [2**i for i in range(len(a.sizes))]
        or a.out.exists()
    ):
        cli.error("異なる 2 試行以上、1 からの二倍刻みの積分細分と未使用の出力先が必要です")
    src, eps, _, _ = base["pulley"]["reference"](a.parent, coupled=True)
    if not src.deck.case.paired_contact:
        cli.error("両面積分の試験を指定してください")
    checked = cases(a.verified, src)
    trials = (base["Trial"](p, src, eps, checked) for p in a.trials)
    rows = [row for x, y in itertools.pairwise(trials) for row in compare(x, y, a.sizes)]
    a.out.mkdir(parents=True)
    path = a.out / "offset.csv"
    audit["write"](path, rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            parent=src.deck.case.key,
            verified=worker.digest(a.verified / "loop.json"),
            files={path.name: worker.digest(path)},
            rows=len(rows),
            missing=sum(not r["defined"] for r in rows),
        ),
    )


if __name__ == "__main__":
    main()
