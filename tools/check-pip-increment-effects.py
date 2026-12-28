"""同じ直前状態からの再平衡で、FDP 3 方向・A3 厚さ・接触係数の効果を追う。

指定角だけを使う原因診断。往復履歴、全姿勢の曲線誤差、P02 の判定とは分ける。
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure, pressure_split, surface_transfer

audit = runpy.run_path(str(Path(__file__).with_name("summarize-pip-coupled.py")))
AXES = ("fdp_t", "fdp_w", "fdp_l", "a3_t", "scale")
LOCKED = dict(
    a3_c=1,
    a3_l=1,
    fds_t=1,
    fds_w=1,
    fds_l=1,
    anchor="all",
    order=4,
    fdp_axis="parent",
    layer_axis="parent",
    fds_spacing="uniform",
    curved="none",
    tie_sections="none",
)
PARTS = ("load_part_MPa", "area_part_MPa", "profile_part_MPa", "selection_part_MPa")
KEY = "fdp_a3"


def checked_source(root, trial, digest, parent, cycle):
    if not trial or Path(trial).name != trial or trial in (".", ".."):
        raise ValueError("試行名が不正です")
    q = root / trial
    if worker.digest(q / "audit.json") != digest:
        raise ValueError(f"{trial} 再検査した試行と異なります")
    a = json.loads((q / "audit.json").read_text())
    if (
        a["checks_ok"] is not True
        or a["violations"]
        or a["cycle"] is not cycle
        or a["hashes"] != {name: worker.digest(q / name) for name in audit["hashes"]}
    ):
        raise ValueError(f"{trial} 単独検査または元の履歴が不正です")
    h = json.loads((q / "input.json").read_text())
    if (
        (h["parent"], h["xplt"]) != parent
        or h["cycle"] is not cycle
        or "double_contact" in h
        or "release" in h
        or h["steps"] != sorted(set(h["steps"]))
        or not h["steps"]
        or min(h["steps"]) < 0
        or (cycle and h["steps"] != list(range(len(h["steps"]))))
    ):
        raise ValueError(f"{trial} 異なる親・履歴・拘束があります")
    setting = audit["parameters"](h)
    if any(setting[k] != v for k, v in LOCKED.items()):
        raise ValueError(f"{trial} 固定条件が一致しません")
    key = tuple(setting[k] for k in AXES)
    if any(v not in (1, 2, 4, 8) for v in key[:-1]) or key[-1] not in (1, 2):
        raise ValueError("分割・剛性の倍率が検査範囲外です")
    with np.load(q / "contact.npz", allow_pickle=False) as archive:
        table = archive[KEY]
    if table.ndim != 3 or table.shape[0] != len(h["steps"]) or table.shape[2] != 7:
        raise ValueError("主面の記録と増分が対応しません")
    return key, setting, h, table


def surface_record(r):
    """両面の組織応力との差を元の接触面あたりと投影先の単位面積あたりで併記。"""
    data = {
        k: float(r[k])
        for k in (
            "normal_N",
            "active_area_mm2",
            "primary_MPa",
            "secondary_MPa",
            "primary_abs_diff_MPa",
            "secondary_abs_diff_MPa",
            "pressure_MPa",
        )
    }
    if (
        not np.isfinite(list(data.values())).all()
        or min(data["normal_N"], data["active_area_mm2"]) <= 0
        or not math.isclose(
            data["pressure_MPa"] * data["active_area_mm2"], data["normal_N"], rel_tol=1e-10, abs_tol=1e-12
        )
    ):
        raise ValueError("面圧と荷重が一致しません")
    mapped = np.array(
        [float(r[f"mapped_{side}_{k}"]) for side in surface_transfer.SIDES for k in surface_transfer.COLUMNS]
    )
    values = surface_transfer.summary(mapped, data)
    for side in surface_transfer.SIDES:
        label = "mapped_" + side + "_"
        diff = values[label + "mismatch_L1_N"]
        if diff < 0:
            raise ValueError("負の絶対誤差です")
        data[label + "abs_diff_MPa"] = diff / values[label + "area_mm2"]
    return data


def state_row(info, table, rows, fixed, step, setting):
    rank = pressure.pressure_moments(table)
    face = rank["face_id"]
    if not face:
        raise ValueError("P95 対象面がありません")
    a = table[:, :2]
    base = dict(trial=info["trial"], index=step, **{k: setting[k] for k in AXES}, **rank)
    checked = {}
    for r in rows:
        q, j, z = int(r["order"]), int(r["face"]), r["zone"]
        if (
            r["case"] != info["parent"]
            or r["sha"] != info["source"]
            or r["source"] != "increment"
            or int(r["index"]) != step
            or int(r["solver_face"]) != face
            or r["contact"] != KEY
            or q not in (4, 8)
            or z not in ("fixed", "all", "rank", "outgoing", "incoming")
            or j not in (fixed if z == "fixed" else (face,))
            or (q, z, j) in checked
            or (q == 4 and int(r["integrated_face"]) != face)
        ):
            raise ValueError("主面・積分則・親の記録が一致しません")
        audit["same"](rank["p95_MPa"], r["solver_p95_MPa"])
        for k, v in setting.items():
            audit["same"](v, r["solver_order" if k == "order" else k])
        area_load = np.array([float(r[k]) for k in ("active_area_mm2", "normal_N")])
        if q == 4 and z in ("rank", "fixed", "all"):
            observed = a.sum(0) if z == "all" else a[j - 1]
            if not np.allclose(area_load, observed, rtol=1e-10, atol=1e-11):
                raise ValueError("再積分と接触記録の面積・荷重が異なります")
        checked[q, z, j] = r
    for q in (4, 8):
        for z, j in [("all", face), ("rank", face), *(("fixed", i) for i in fixed)]:
            if (q, z, j) not in checked:
                raise ValueError("同じ主面の再検査が不足しています")
            r = checked[q, z, j]
            prefix = f"{z}{j if z == 'fixed' else ''}_q{q}_"
            if z == "rank":
                base[prefix + "integrated_face"] = int(r["integrated_face"])
            if z == "fixed" and float(r["active_area_mm2"]) == 0 and float(r["normal_N"]) == 0:
                base[prefix + "active_area_mm2"] = base[prefix + "normal_N"] = 0.0
                continue
            base.update({prefix + k: v for k, v in surface_record(r).items()})
    return base


def add_increment_batch(q, root, states, sources, context):
    meta = json.loads((q / "diagnostic.json").read_text())
    sha = worker.digest(q / "diagnostic.json")
    path = q / "surface.csv"
    parent = (meta["parent"], meta["xplt"])
    poses = tuple(p for k, p in meta["samples"] if k == KEY)
    fixed = tuple(meta["fixed_faces"])
    reference = np.asarray(meta["fixed_reference_mm"], float)
    if (
        meta["diagnostic_only"] is not True
        or meta.get("transfer") is not True
        or meta["all_faces"] is not True
        or not poses
        or len(set(poses)) != len(poses)
        or len(poses) != len(meta["samples"])
        or not fixed
        or len(set(fixed)) != len(fixed)
        or min(fixed) < 1
        or reference.shape != (len(fixed), 4, 3)
        or not np.isfinite(reference).all()
        or meta["files"] != {path.name: worker.digest(path)}
        or not meta.get("increments")
        or meta["trials"] != {k: r["source"] for k, r in meta["increments"].items()}
    ):
        raise ValueError(f"{q} 単独増分の応力検査の入力が不正です")
    if (
        context.setdefault("parent", parent) != parent
        or context.setdefault("poses", poses) != poses
        or context.setdefault("fixed", fixed) != fixed
        or not np.allclose(context.setdefault("reference", reference.tolist()), reference, rtol=0, atol=1e-10)
    ):
        raise ValueError("親・姿勢・基準形状を変えた比較です")
    records = audit["records"](path)
    if (
        len(records) != meta["rows"]
        or any(r["trial"] not in meta["trials"] or r["pose"] not in poses for r in records)
        or q.name in sources
    ):
        raise ValueError("応力記録の不足または重複があります")
    sources[q.name] = sha
    for name, info in meta["increments"].items():
        if (
            name != info["trial"]
            or (info["parent"], info["xplt"]) != parent
            or info["cycle"] is not False
            or info["accepted"] is not True
            or info["failures"]
            or info["states"] != len(poses)
            or not 0 <= info["worst_gap_ratio"] <= 1
            or not info["min_lower_J"] > 0
        ):
            raise ValueError(f"{name} 単独増分の検査が不成立です")
        key, setting, h, table = checked_source(root, name, info["source"], parent, False)
        for k, v in setting.items():
            audit["same"](v, info.get(k, "none" if k == "tie_sections" else None))
        if (
            key in states
            or len(h["steps"]) != len(poses)
            or max(fixed) > table.shape[1]
            or context.setdefault("input", h["input"]) != h["input"]
            or context.setdefault("faces", table.shape[1]) != table.shape[1]
        ):
            raise ValueError("重複試行、親入力または主面数が異なります")
        samples = {}
        for pose in poses:
            rows = [r for r in records if r["trial"] == name and r["pose"] == pose]
            if not rows:
                raise ValueError(f"{name} {pose} 欠測です")
            step = int(rows[0]["index"])
            steps = context.setdefault("steps", {})
            if steps.setdefault(pose, step) != step or len(set(steps.values())) != len(steps):
                raise ValueError("姿勢と増分が一致しません")
            t = table[h["steps"].index(step)]
            samples[pose] = (dict(pose=pose, **state_row(info, t, rows, fixed, step, setting)), t)
        states[key] = samples


def design(scales, joint):
    if not scales or not set(scales).issubset({1, 2}):
        raise ValueError("接触係数が不正です")
    for k in sorted(scales):
        for v in itertools.product((1, 2, 4, 8), repeat=4):
            if v.count(1) >= 3 or (joint and max(v) <= 2):
                yield (*v, k)


def pair(before, after, kind, axis):
    (a, A), (b, B) = before, after
    if a["index"] != b["index"] or a["pose"] != b["pose"]:
        raise ValueError("姿勢または方向が異なります")
    effect = pressure.localized_pressure(A, B)
    if not effect["defined"]:
        raise ValueError("順位面を選べません")
    return dict(kind=kind, axis=axis, first=a["trial"], second=b["trial"], pose=a["pose"], index=a["index"], **effect)


def comparisons(states):
    for key in sorted(states):
        for i, axis in enumerate(AXES):
            second = (*key[:i], 2 * key[i], *key[i + 1 :])
            if second in states:
                for pose in states[key]:
                    yield pair(states[key][pose], states[second][pose], "adjacent", axis)
        if key[:4] == (1, 1, 1, 1):
            for i, axis in enumerate(AXES[:4]):
                second = (*key[:i], 8, *key[i + 1 :])
                for pose in states[key]:
                    yield pair(states[key][pose], states[second][pose], "range", axis)


def path_decomposition(vertices, labels):
    """全順序平均と、その各辺上の荷重・面積・同一面・順位の対称分解を合わせる。

    どれかの辺で順位面が離間したときは、その軸で全順序の内訳を報告しない。
    """
    n = len(labels)
    corners = list(itertools.product(range(2), repeat=n))
    if set(vertices) != set(corners):
        raise ValueError("全組合せがそろっていません")
    expected = {k: pressure.pressure_moments(v) for k, v in vertices.items()}
    values = np.array([expected[k]["p95_MPa"] for k in corners], float).reshape((2,) * n)
    terms = pressure_split.path_terms(values, labels)
    if not terms:
        raise ValueError("途中に非接触の組合せがあります")
    for i, label in enumerate(labels):
        items = []
        for k in corners:
            if k[i]:
                continue
            j = (*k[:i], 1, *k[i + 1 :])
            # 残り n-1 軸のうち sum(k) 本を先に変更する順序の割合。
            weight = 1 / (n * math.comb(n - 1, sum(k)))
            items.append((weight, pressure.localized_pressure(vertices[k], vertices[j])))
        result = dict(
            axis=label,
            before_MPa=values.flat[0],
            after_MPa=values.flat[-1],
            mean_MPa=terms[label + "_MPa"],
            min_MPa=terms[label + "_min_MPa"],
            max_MPa=terms[label + "_max_MPa"],
            orders=math.factorial(n),
            edges=len(items),
            shared=sum(int(d["shared"]) for _, d in items),
            changes=sum(int(d["switched"]) for _, d in items),
        )
        if not np.isclose(sum(w * d["delta_MPa"] for w, d in items), result["mean_MPa"], rtol=1e-11, atol=1e-11):
            raise ArithmeticError("全順序と重み付きの辺の効果が一致しません")
        if result["edges"] == result["shared"]:
            split = {name: sum(w * d[name] for w, d in items) for name in PARTS}
            if not np.isclose(sum(split.values()), result["mean_MPa"], rtol=1e-11, atol=1e-11):
                raise ArithmeticError("全順序平均と内訳の和が一致しません")
            result.update(split)
        yield result


def paths(states, scales, poses):
    for k in [*sorted(scales), *([None] if len(scales) == 2 else [])]:
        labels = AXES if k is None else AXES[:-1]
        for pose in poses:
            points = {
                tuple(int(i - 1) for i in key[: len(labels)]): data[pose][1]
                for key, data in states.items()
                if max(key) <= 2 and (k is None or key[-1] == k)
            }
            for row in path_decomposition(points, labels):
                yield dict(pose=pose, scale=k, **row)


def histories(paths_, root, states, context, sources):
    used = set()
    for q in paths_:
        check = json.loads((q / "loop.json").read_text())
        p = q / "loop-trials.csv"
        if (
            q.name in sources
            or (check["parent"], check["xplt"]) != context["parent"]
            or check["files"][p.name] != worker.digest(p)
        ):
            raise ValueError("比較する往復履歴が異なります")
        sources[q.name] = worker.digest(q / "loop.json")
        rows = audit["records"](p)
        if len(rows) != len(check["trials"]) or {r["trial"]: r["source"] for r in rows} != check["trials"]:
            raise ValueError("往復履歴に重複または欠落があります")
        n = 0
        for info in rows:
            name = info["trial"]
            if name in used or any(info.get(k, "none") != str(v) for k, v in LOCKED.items()):
                continue
            key = tuple(float(info[k]) for k in AXES)
            if key not in states:
                continue
            if (
                info["accepted"] != "True"
                or info["failures"]
                or info["cycle"] != "True"
                or not 0 <= float(info["worst_gap_ratio"]) <= 1
                or not float(info["min_lower_J"]) > 0
            ):
                raise ValueError(f"{name} 未検証の往復履歴です")
            k, _, h, tables = checked_source(root, name, info["source"], context["parent"], True)
            if (
                k != key
                or h["input"] != context["input"]
                or tables.shape[1] != context["faces"]
                or len(h["steps"]) != int(info["states"])
            ):
                raise ValueError("往復履歴の条件が再現できません")
            n += 1
            used.add(name)
            for pose, (row, t) in states[k].items():
                j = row["index"]
                after = dict(trial=name, index=j, pose=pose), tables[j]
                yield dict(**pair((row, t), after, "history", "previous"), **dict(zip(AXES, k, strict=True)))
        if not n:
            raise ValueError(f"{q} 比較できる新しい往復履歴がありません")


def render(data, scales, context):
    """照合した行からオフライン用の図を作る。単独増分を往復の曲線には重ねない。"""
    if any(
        len(s) < 2 or s[0] not in "fe" or not s[1:].isascii() or not s[1:].isdecimal() or int(s[1:]) > 90
        for s in context["poses"]
    ):
        raise ValueError("画面には f88、e73 などの整数角度の姿勢を指定してください")
    template = Path(__file__).with_name("pip-diagnostics")
    html, css, js = [(template / ("increments." + ext)).read_text() for ext in ("html", "css", "js")]
    obj = dict(**data, scales=sorted(scales), context=context)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    names = dict(increments="各解の測定値", effects="面圧差の内訳", paths="変更順の効果", history="往復との照合")
    links = "".join(f'<a download href="{n}.csv">{names[n]} ↓</a>' for n in data)
    return (
        html.replace("/*style*/", css)
        .replace("/*logic*/", js)
        .replace("<!--exports-->", links)
        .replace("/*data*/", raw)
    )


def run(args):
    states, sources, context = {}, {}, {}
    for q in args.surfaces:
        add_increment_batch(q, args.coupled, states, sources, context)
    scales = {k[-1] for k in states}
    if set(design(scales, args.joint)) != set(states):
        raise ValueError("基準試行、1軸の 2・4・8 倍または指定した全組合せが不足または余分です")
    data = {
        "increments": [r for key in sorted(states) for r, _ in states[key].values()],
        "effects": list(comparisons(states)),
    }
    if args.joint:
        data["paths"] = list(paths(states, scales, context["poses"]))
    if args.loop:
        data["history"] = list(histories(args.loop, args.coupled, states, context, sources))
    view = render(data, scales, context) if getattr(args, "view", False) else None
    args.out.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in data.items():
        f = args.out / (name + ".csv")
        audit["write"](f, rows)
        files[f.name] = worker.digest(f)
    if view is not None:
        path = args.out / "index.html"
        path.write_text(view)
        files[path.name] = worker.digest(path)
    count = {n: len(s) for n, s in data.items()}
    jobs.save(
        args.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            joint=args.joint,
            scales=sorted(scales),
            context=context,
            sources=sources,
            files=files,
            rows=count,
            trials=len(states),
        ),
    )
    print(len(states), count)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surfaces", type=Path, nargs="+", help="--single-step --all-faces --transfer の検査先")
    p.add_argument("--coupled", type=Path, required=True, help="単独増分と往復試行の親ディレクトリ")
    p.add_argument("--loop", type=Path, nargs="+", help="同じ分割で別に解いた往復履歴の検査先")
    p.add_argument("--joint", action="store_true", help="同時2倍の全組合せを必須とし、全順序の効果も調べる")
    p.add_argument("--view", action="store_true", help="同じ直前の運動を使った単独増分の比較画面を添付")
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
