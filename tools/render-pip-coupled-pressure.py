"""往復の連成解と接触面の交換試験を同じ時刻で検査し、オフラインで比較する。"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import comparison, pressure_split

assets = Path(__file__).with_name("pip-diagnostics")
criteria, contacts = comparison.criteria(SimpleNamespace(volar=True, slip_x=True), True)
axes = ("fdp_w", "fdp_t", "fdp_l", "a3_c", "a3_t", "a3_l", "fds_w", "fds_t", "fds_l", "fdp_axis")
variables = (
    "a3_extension_mm",
    "a3_strain",
    "fdp_tension_N",
    "fds_radial_tension_N",
    "fds_ulnar_tension_N",
    "holding_N_mm",
    "fdp_a3_slip_mm",
    "fds_radial_fdp_slip_mm",
    "fds_ulnar_fdp_slip_mm",
)
terms = ("common", "detail", "grouping", "primary", "secondary", "separate_detail", "separate_grouping")
directions = ("primary_motion_mm", "secondary_motion_mm", "primary_detail_mm", "secondary_detail_mm")
extra = (
    "partition_MPa",
    "extra_MPa",
    "coupling_MPa",
    "difference_MPa",
    "limit_mm",
    "redistributed_load_N",
    "redistributed_area_mm2",
)
codes = [f"{k:04b}" for k in range(16)]


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(v):
    if v in (None, "", "nan"):
        return None
    x = float(v)
    if not np.isfinite(x):
        raise ValueError("数値が有限でありません")
    return x


def flag(v):
    if v not in ("True", "False"):
        raise ValueError("判定値が欠落しています")
    return v == "True"


def check(a, b):
    if a is None and b is None:
        return
    if a is None or b is None or not np.isclose(a, b, rtol=1e-9, atol=1e-11):
        raise ValueError(f"検算が一致しません {a} ≠ {b}")


def histories(paths):
    parent = None
    trials = {}
    for path in paths:
        info = json.loads((path / "loop.json").read_text())
        for name in ("loop-trials.csv", "loop-history.csv", "loop-curves.csv"):
            if worker.digest(path / name) != info["files"][name]:
                raise ValueError("連成解の検査ファイルが変更されています")
        identity = info["parent"], info["xplt"]
        if parent and parent != identity:
            raise ValueError("親立体が異なります")
        parent = identity
        checked = {}
        for row in read(path / "loop-trials.csv"):
            name = row["trial"]
            if name in checked or info["trials"][name] != row["source"] or (row["parent"], row["xplt"]) != parent:
                raise ValueError("親立体または連成解の照合記録が重複・不一致です")
            if flag(row["accepted"]) and row["anchor"] == "all" and flag(row["cycle"]):
                checked[name] = row
        history = defaultdict(dict)
        for r in read(path / "loop-history.csv"):
            name = r["trial"]
            if name not in checked or r["phase"] == "preload" or not flag(r["prescribed"]):
                continue
            i = int(r["index"])
            if i in history[name]:
                raise ValueError("同じ時刻が重複しています")
            history[name][i] = r
        for name, v in checked.items():
            item = {k: v[k] for k in (*axes, "parent", "xplt", "source", "order", "scale")}, history[name]
            item[0]["fds_spacing"] = v.get("fds_spacing", "uniform")
            if len(history[name]) < 2 or (name in trials and item != trials[name]):
                raise ValueError("同じ名前の連成解が異なる履歴を持ちます")
            trials[name] = item
    return parent, trials


def sample(row, old, new):
    name = row["contact"]
    for key, reference in (("first", old), ("second", new)):
        if (row["phase"], float(row["angle_deg"])) != (reference["phase"], float(reference["angle_deg"])):
            raise ValueError("屈曲・伸展または角度が違います")
        check(number(row[key + "_MPa"]), number(reference[name + "_p95_MPa"]))
    cube = np.array([number(row.get(f"p{k}_MPa")) for k in codes], float).reshape(2, 2, 2, 2)
    a, b = (number(row[k + "_MPa"]) for k in ("first", "second"))
    # 集計区画を変えても総接触面積は変わらない。
    if np.any(np.isfinite(cube[..., 0]) != np.isfinite(cube[..., 1])) or np.any(cube < 0):
        raise ValueError("集計区画の間で接触の有無が異なるか、負の面圧があります")
    check(number(row.get("p1111_MPa")), b)
    values = pressure_split.summarize(cube, a, b)
    for key, val in values.items():
        if isinstance(val, bool):
            if flag(row[key]) != val:
                raise ValueError("面圧分解の可否が異なります")
        else:
            check(number(row[key]), val)
    gap = [number(row[f"max_sample_gap_{i:03b}_mm"]) for i in range(8)]
    if any(g is None or g < 0 for g in gap) or float(row["limit_mm"]) <= 0:
        raise ValueError("仮想的な面の貫入が不正です")
    for key, ids in (("aligned", (0, 1, 6, 7)), ("crossed", range(8))):
        if flag(row[key + "_sample_gaps_ok"]) != (max(gap[i] for i in ids) <= float(row["limit_mm"])):
            raise ValueError("仮想的な面の貫入判定が不一致です")
    result = {
        "p": [a, b],
        "face": [number(row[k + "_face"]) for k in ("first", "second")],
        "load": [number(r[name + "_normal_N"]) for r in (old, new)],
        "area": [number(r[name + "_area_mm2"]) for r in (old, new)],
        "gap": [max(gap[k] for k in (0, 1, 6, 7)), max(gap)],
        "motion": [number(row[k]) for k in directions],
        "values": [number(row.get(f"p{code}_MPa")) for code in codes],
    }
    for term in terms:
        if term + "_MPa" in values:
            result[term] = [values[term + k + "_MPa"] for k in ("", "_min", "_max")]
    for key in extra:
        result[key] = values.get(key) if key in extra[:4] else number(row[key])
    for p, f, area, normal in zip(result["p"], result["face"], result["area"], result["load"], strict=True):
        if (
            area is None
            or normal is None
            or min(area, normal) < 0
            or (area == 0 and normal != 0)
            or (p is None) != (f is None)
            or (p is None) != (area == 0)
            or (f is not None and (not f.is_integer() or f < 1))
        ):
            raise ValueError("主面、法線荷重と接触面積の対応に不一致があります")
    check(number(row["force_111_N"]), result["load"][1])
    check(number(row["area_111_mm2"]), result["area"][1])
    return result


def curves(table, keys, points):
    out = {}
    for k in keys:
        values = [[number(r[k]) for r in rows] for rows in table]
        grade = comparison.curve(*values, *criteria[k], points)
        grade.pop("errors", None)
        out[k] = dict(series=values, grade=grade)
    return out


def series(trials, first, second, records):
    a, left = trials[first]
    b, right = trials[second]
    labels = [k for k in (*axes, "order", "scale") if a[k] != b[k]]
    if a.get("fds_spacing", "uniform") != b.get("fds_spacing", "uniform") and not (
        labels == ["fds_w"]
        and min(int(a["fds_w"]), int(b["fds_w"])) == 1
        and {a.get("fds_spacing", "uniform"), b.get("fds_spacing", "uniform")} == {"uniform", "edge3"}
    ):
        raise ValueError("外縁細分と等間隔の幅を混ぜないでください")
    if len(labels) != 1 or labels[0] not in axes or set(left) != set(right):
        raise ValueError("同じ時刻で一軸を変える試験が必要です")
    axis = labels[0]
    indices = sorted(left)
    table = ([left[i] for i in indices], [right[i] for i in indices])
    points = [(r["phase"] == "extension", float(r["angle_deg"])) for r in table[0]]
    if (
        len(set(points)) != len(points)
        or not points[0] == (False, 0)
        or not points[-1] == (True, 0)
        or max(p[1] for p in points) != 90
    ):
        raise ValueError("完全な往復の角度が必要です")
    result = dict(
        first=first,
        second=second,
        axis=axis,
        low=a[axis],
        high=b[axis],
        points=points,
        curves=curves(table, variables, points),
        contacts={},
    )
    groups = defaultdict(dict)
    for row in records:
        key = row["contact"]
        i = int(row["step"])
        if (
            key not in contacts
            or i not in left
            or i in groups[key]
            or row["axis"] != axis
            or (row["first_sha256"], row["second_sha256"]) != (a["source"], b["source"])
        ):
            raise ValueError("解の識別子、対象または時刻が不一致です")
        if (row["low"], row["high"]) != (a[axis], b[axis]):
            raise ValueError("細分条件に不一致があります")
        groups[key][i] = sample(row, left[i], right[i])
    for key in contacts:
        if set(groups[key]) != set(indices):
            raise ValueError("接触の一部の時刻が欠けています")
        s = [groups[key][i] for i in indices]
        q = key + "_p95_MPa"
        grade = curves(table, [q], points)[q]["grade"]
        peak = points.index((grade["branch"] == "extension", grade["angle_deg"])) if grade["defined"] else None
        result["contacts"][key] = dict(samples=s, grade=grade, peak=peak)
    return result


def joint_row(y, quantity, r):
    """1 姿勢で 8 個の実測列から全ての交互作用項を再構成する。"""
    value = pressure_split.joint_effects(y, quantity)
    terms = ("difference", "independent", "interaction", "a3", "fdp", "fds")
    for key in value:
        check(value[key], number(r[key]))
    if any(
        v and k not in value and k not in ("axis", "quantity", "pose", "phase", "angle_deg", "peak")
        for k, v in r.items()
    ):
        raise ValueError("非接触を含む条件に未定義の寄与があります")
    return [*y, *(value.get(k) for k in terms)]


def joint_record(info, trials, raw, points):
    kind = info["interaction"]["axis"]
    names = info["interaction"]["trials"]
    if (
        kind not in pressure_split.dimensions
        or len(names) != 8
        or len(set(names)) != 8
        or set(names) != set(info["trials"])
    ):
        raise ValueError("全 8 組の単独試験が必要です")
    factors = pressure_split.dimensions[kind]
    baseline = trials[names[0]][0]
    indices = sorted(trials[names[0]][1])
    if len(indices) != len(points) or len(set(info["trials"].values())) != 8:
        raise ValueError("試験または履歴が重複・欠落しています")
    histories_ = []
    for j, name in enumerate(names):
        v, history = trials[name]
        if (
            v["source"] != info["trials"][name]
            or v["order"] != baseline["order"]
            or number(v["scale"]) != 1
            or v["fdp_axis"] != "parent"
        ):
            raise ValueError("全組の材料軸、積分点または倍率が揃っていません")
        changed = {k: 2 if j & (1 << i) else 1 for i, k in enumerate(factors)}
        if any(int(v[k]) != changed.get(k, 1) for k in axes[:-1]):
            raise ValueError("比較する組織と細分倍率が違います")
        if sorted(history) != indices or any(
            (history[i]["phase"], number(history[i]["angle_deg"])) != ("extension" if ext else "flexion", a)
            for i, (ext, a) in zip(indices, points, strict=True)
        ):
            raise ValueError("全組の往復の順序が一致しません")
        histories_.append(history)
    saved = defaultdict(dict)
    for r in raw:
        q = r["quantity"]
        pos = int(r["pose"])
        if pos in saved[q] or not 0 <= pos < len(indices) or r["axis"] != kind:
            raise ValueError("往復位置が不正か重複しています")
        ext, a = points[pos]
        if (r["phase"], number(r["angle_deg"])) != ("extension" if ext else "flexion", a):
            raise ValueError("往復姿勢が異なります")
        y = [number(table[indices[pos]][q]) for table in histories_]
        saved[q][pos] = (flag(r["peak"]), joint_row(y, q, r))
    out = {}
    for q, table in saved.items():
        if len(table) != len(indices):
            raise ValueError("同じ姿勢の記録が足りません")
        values = [table[i][1] for i in range(len(indices))]
        peak = max(
            (i for i, row_ in enumerate(values) if row_[8] is not None), key=lambda i: abs(values[i][8]), default=None
        )
        if any((i == peak) != table[i][0] for i in table):
            raise ValueError("全組織を細分したときの最大差の姿勢が変わりました")
        out[q] = dict(values=values, peak=peak)
    return out


def joint_tables(parent, trials, records, paths, files):
    result = {}
    if not paths:
        return result
    points = records[0]["points"]
    if any(r["points"] != points for r in records):
        raise ValueError("比較対象の往復の角度が違います")
    origin = None
    for path in paths:
        info = json.loads((path / "loop.json").read_text())
        if (info["parent"], info["xplt"]) != parent:
            raise ValueError("別の親立体の対象です")
        kind = info["interaction"]["axis"]
        ids = info["interaction"]["trials"]
        if kind in result or (origin is not None and origin != ids[0]):
            raise ValueError("方向が重複しているか、基準の試行が異なります")
        origin = ids[0]
        table = path / "loop-interaction.csv"
        if worker.digest(table) != info["files"][table.name]:
            raise ValueError("連成解の内訳の検査ファイルが変更されています")
        files[kind + "/" + table.name] = worker.digest(table)
        files[kind + "/loop.json"] = worker.digest(path / "loop.json")
        values = joint_record(info, trials, read(table), points)
        selected = (
            *variables,
            *(k + "_p95_MPa" for k in contacts),
            *(k + "_normal_N" for k in contacts),
            *(k + "_area_mm2" for k in contacts),
        )
        result[kind] = dict(names=ids, curves={k: values[k] for k in selected})
    return result


def build(paths, fields, joint=()):
    parent, trials = histories([*paths, *joint])
    by_pair = defaultdict(list)
    files = {}
    for file in fields:
        if file.name in files:
            raise ValueError("面圧記録が重複しています")
        files[file.name] = worker.digest(file)
        for r in read(file):
            by_pair[r["first"], r["second"]].append(r)
    if not by_pair or any(name not in trials for pair in by_pair for name in pair):
        raise ValueError("各解について検査を通過した連成解析の照合記録が必要です")
    records = [series(trials, *pair, rows) for pair, rows in by_pair.items()]
    records.sort(key=lambda r: (axes.index(r["axis"]), r["low"], r["high"], r["first"]))
    groups = joint_tables(parent, trials, records, joint, files)
    return dict(parent=parent, inputs=files, results=records, joint=groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checks", type=Path, nargs="+", required=True)
    p.add_argument("--fields", type=Path, nargs="+", required=True)
    p.add_argument("--joint", type=Path, nargs="+", default=[], help="8条件の交互作用を調べた往復の検査結果")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = build(args.checks, args.fields, args.joint)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    html, css, js = [(assets / ("coupled." + suffix)).read_text() for suffix in ("html", "css", "js")]
    page = html.replace("/* style */", css).replace("/* script */", js).replace("/* payload */", payload)
    args.out.mkdir(exist_ok=False, parents=True)
    (args.out / "index.html").write_text(page)
    (args.out / "inputs.json").write_text(
        json.dumps(dict(parent=data["parent"], files=data["inputs"]), indent=2) + "\n"
    )
    print(len(data["results"]), "pairs", sum(len(q["points"]) * len(q["contacts"]) for q in data["results"]), "records")


if __name__ == "__main__":
    main()
