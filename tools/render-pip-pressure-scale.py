"""接触係数を変えた立体で、同じ姿勢の面別荷重と順位面内の積分位置を照合する。"""

from __future__ import annotations

import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure_path
from fingersim.fem.pip.pressure import pressure_interval

edge = runpy.run_path(str(Path(__file__).with_name("check-pip-contact-edges.py")))
base, offset, same = (edge[k] for k in ("base", "offset", "same"))
labels = runpy.run_path(str(Path(__file__).with_name("pip-penalty-view.py")))["LABELS"]


def shape(model, key):
    """主面の行・列と (u,v) の並びを節点番号から検算する。"""
    ids = model.surfaces[key][0]
    bone = key == "fds_p2"
    reverse = key.startswith("fds_") and not bone
    names = ["fds_radial", "fds_ulnar"] if bone else ["a3" if key == "fdp_a3" else key.removesuffix("_fdp")]
    grids = [model.grid[name][0 if reverse else -1] for name in names]
    if bone:
        grids = [g[:, :-1] for g in grids]
    rows, cols = np.subtract(grids[0].shape, 1)
    if not all(g.shape == grids[0].shape for g in grids) or not np.array_equal(
        np.vstack([base["api"]["quads"](g, reverse) for g in grids]), ids
    ):
        raise ValueError("主面の並びと節点番号が一致しません")
    return dict(rows=int(rows), cols=int(cols), count=len(names), reverse=reverse)


class Cloud:
    """順位面の圧力の分母と分子を、図に使った点だけから再現する。"""

    def __init__(self, face):
        self.face = face
        self.parts = []

    def __call__(self, ids, uv, area, load, rev):
        keep = ids == self.face
        if np.any(keep):
            self.parts.append(np.column_stack((uv[keep], area[keep], load[keep], np.full(keep.sum(), rev))))

    def checked(self, area, force, reverse):
        if not self.parts:
            raise ValueError("順位面の積分位置を取得できません")
        pts = np.vstack(self.parts)
        uv = pts[:, :2]
        if (
            not np.isfinite(pts).all()
            or uv.min() < -1e-10
            or uv.max() > 1 + 1e-10
            or pts[:, 2:4].min() <= 0
            or not np.isin(pts[:, 4], (0, 1)).all()
        ):
            raise ValueError("順位面の積分位置、法線荷重または面積が無効です")
        same(pts[:, 2:4].sum(0), [area, force], "順位面の積分")
        if reverse:
            uv[:, 1] = 1 - uv[:, 1]
        return pts


def frame(t, key, i, spec):
    a, b, r, k = t.model.surfaces[key]
    scale = t.info["scale"]
    original = t.original(i, key)
    if not original or spec != shape(t.model, key):
        raise ValueError("全倍率で同じ並びの主面と接触が必要です")
    face = original["face_id"] - 1
    xyz = t.xyz[i]
    cloud = Cloud(face)
    sums, error, pts = edge["distribution"](xyz, a, b, r, k * scale, 4, collect=cloud)
    same(sums[:, :2], t.area[key][i], "保存した全ての面の荷重と面積")
    rank = pressure_interval(*sums[:, :2].T)
    if rank["face_id"] != face + 1:
        raise ValueError("順位面の再構成に失敗しました")
    low = edge["describe"](pts[pts[:, 0] == face])
    data = cloud.checked(*sums[face, :2], spec["reverse"])
    total = edge["describe"](pts)
    same([total["area_mm2"], total["normal_N"]], sums[:, :2].sum(0), "面積と荷重の総和")
    same(total["effective_mm2"], sums[:, 1].sum() ** 2 / sums[:, 2].sum(), "有効面積")
    # 積分点の増加で順位が変われば、その可視化を保留する。
    refined, err8, dense = edge["distribution"](xyz, a, b, r, k * scale, 8)
    d = edge["describe"](dense[dense[:, 0] == face])
    rank8 = pressure_interval(*refined[:, :2].T)
    if not rank8 or rank8["face_id"] != face + 1:
        raise ValueError("区間 8 点で順位面が替わりました")
    avg = original["p95_MPa"]
    same(avg, data[:, 3].sum() / data[:, 2].sum(), "順位面の面圧")
    active = np.where(sums[:, 0] > 0)[0]
    if len(active) != np.count_nonzero(sums[:, 1] > 0):
        raise ValueError("面積と荷重が不一致です")
    key_fields = dict(
        scale=scale,
        face=int(face + 1),
        area=float(total["area_mm2"]),
        load=float(total["normal_N"]),
        effective=float(total["effective_mm2"]),
        p95=float(avg),
        p95_8=float(rank8["p95_MPa"]),
        primary4=float(low["first_edge_q50_mm"]) * 1000,
        secondary4=float(low["second_edge_q50_mm"]) * 1000,
        primary=float(d["first_edge_q50_mm"]) * 1000,
        secondary=float(d["second_edge_q50_mm"]) * 1000,
        outer=float(d["first_boundary_share"]),
        side=float(d["second_boundary_share"]),
        error=max(error, err8),
        count=int(len(active)),
        sample_count=len(data),
        face_area=float(data[:, 2].sum()),
        face_load=float(data[:, 3].sum()),
    )
    if not np.isfinite(list(key_fields.values())).all():
        raise ValueError("表示に欠測値があります")
    cells = np.column_stack((active + 1, sums[active, :2])).tolist()
    return dict(**key_fields, cells=cells, cloud=data.tolist()), key_fields


def factorial_curves(rows, pairs):
    """他の3対の係数をそれぞれ固定した8比較を一つも欠かさず集計する。"""
    if len(pairs) != 4 or set(pairs) != set(labels):
        raise ValueError("4接触対の組合せが必要です")
    out = {}
    for name in pairs:
        cells = []
        for i, pair in enumerate(pairs):
            selected = [r for r in rows if r["axis"] == pair and r["quantity"] == name + "_p95_MPa"]
            changes = {(int(r["start"]), int(r["end"])) for r in selected}
            if (
                len(selected) != 8
                or changes != {(k, k + (1 << i)) for k in range(16) if not k & (1 << i)}
                or not all(r["valid"] == r["defined"] == "True" and r["ok"] in ("True", "False") for r in selected)
            ):
                raise ValueError("一つの係数だけを変えた 8 通りが必要です")
            relative = []
            for r in selected:
                a, b, c, p = map(float, (r["max_abs"], r["reference_peak"], r["limit"], r["relative"]))
                if not (
                    0 <= a < np.inf
                    and 0 < b < np.inf
                    and np.isfinite(c)
                    and np.isclose(a / b, p, atol=1e-12, rtol=1e-10)
                    and (a <= c) == (r["ok"] == "True")
                ):
                    raise ValueError("往復の曲線差と判定に不一致があります")
                relative.append(p)
            cells.append(
                dict(
                    axis=pair,
                    low=min(relative),
                    high=max(relative),
                    failed=sum(r["ok"] == "False" for r in selected),
                    unmatched=max(int(r["unmatched"]) for r in selected),
                )
            )
        out[name] = cells
    return out


def attach_factorial(path, report, case, trials):
    method = runpy.run_path(str(Path(__file__).with_name("check-pip-contact-scale.py")))
    masks, proofs, states = method["checked_trials"](path, case)
    for i, t in enumerate(trials[:2]):
        if masks.get(t.name) != i * 15 or proofs.get((t.name, t.proof)) != "True":
            raise ValueError("公称または2倍の立体が接触対比較と一致しません")
    data = factorial_curves(offset["audit"]["records"](path / "curves.csv"), method["PAIRS"])
    for key, matrix in data.items():
        report[key]["effects"] = matrix
        report[key]["partial"] = [
            dict(phase=j, angle=a, present=sum(status)) for (k, j, a), status in states.items() if k == key
        ]
    return worker.digest(path / "diagnostic.json")


def curves(ts, path):
    """各倍率の全往復と、倍率1→2で差の最大の姿勢を取り違えない。"""
    name = "loop-scale-peaks.csv"
    src = path / name
    meta = json.loads((path / "loop.json").read_text())
    if meta["files"].get(name) != worker.digest(src) or set(meta["trials"]) != {t.name for t in ts}:
        raise ValueError("係数の比較と出力が一致しません")
    raw = offset["audit"]["records"](src)
    table = {(r["first"], r["second"], r["contact"]): r for r in raw}
    if len(table) != len(raw) or len(raw) != (len(ts) - 1) * len(labels):
        raise ValueError("係数の比較に欠落または重複があります")
    result = {k: [] for k in labels}
    for a, b in itertools.pairwise(ts):
        for k, i, value in offset["peak_indices"](a, b):
            row = table[a.name, b.name, k]
            if (
                row["valid"] != "True"
                or row["peak"] != "True"
                or int(row["index"]) != i
                or row["phase"] != a.steps[i]["phase"]
                or row["curve_ok"] not in ("True", "False")
            ):
                raise ValueError("同じ角度の最大差を再現できません")
            same(
                [float(row[key]) for key in ("low", "high", "angle_deg", "delta_MPa")],
                [
                    a.info["scale"],
                    b.info["scale"],
                    float(a.steps[i]["angle_deg"]),
                    b.original(i, k)["p95_MPa"] - a.original(i, k)["p95_MPa"],
                ],
                "曲線差",
            )
            max_fine = max((b.original(j, k) or {}).get("p95_MPa", 0.0) for j in base["poses"](b, None))
            diff = value / max_fine
            same(diff, float(row["curve_relative"]), "面圧差の分母")
            result[k].append(
                dict(
                    index=int(i),
                    phase=row["phase"],
                    angle=float(row["angle_deg"]),
                    delta=value,
                    relative=diff,
                    passed=row["curve_ok"] == "True",
                )
            )
    return result


def path_values(rows, transitions, slopes, summary, spec):
    """可視化で使う平衡点と交代区間の整合を再確認。微分検査用の摂動は曲線に混ぜない。"""
    pairs = (
        "k",
        "p95_MPa",
        "normal_N",
        "area_mm2",
        "face_area_mm2",
        "face_load_N",
        "a3_extension_mm",
        "solver_residual_N",
        "max_ratio",
        "min_lower_J",
        "distance_to_low_mm2",
        "distance_to_high_mm2",
    )
    pts = []
    for r in rows:
        if r["probe"] not in ("False", "True") or r["geometry_ok"] != "True" or int(r["index"]) != spec["step"]:
            raise ValueError("直前の運動をそろえた解と形状検査に矛盾があります")
        item = {name: float(r[name]) for name in pairs}
        if not (
            np.isfinite(list(item.values())).all()
            and item["min_lower_J"] > 0
            and 0 <= item["solver_residual_N"] < 1e-9
            and 0 <= item["max_ratio"] <= 1
            and 0 < item["face_area_mm2"] <= item["area_mm2"] + 1e-13
            and 0 < item["face_load_N"] <= item["normal_N"] + 1e-13
            and int(r["face_id"]) > 0
            and 0 <= item["distance_to_low_mm2"]
            and 0 <= item["distance_to_high_mm2"]
            and np.isclose(
                item["face_area_mm2"], item["distance_to_low_mm2"] + item["distance_to_high_mm2"], rtol=0, atol=1e-12
            )
            and np.isclose(item["p95_MPa"], item["face_load_N"] / item["face_area_mm2"], rtol=0, atol=1e-12)
        ):
            raise ValueError("平衡、面ごとの荷重または累積面積を再現できません")
        if r["probe"] == "False":
            pts.append(dict(**item, face=int(r["face_id"])))
    pts.sort(key=lambda x: x["k"])
    dx = 1 / (spec["divisions"] * (1 << spec["depth"]))
    if not pts or pts[0]["k"] != 1 or pts[-1]["k"] != 2 or len(pts) != len(transitions) + 1:
        raise ValueError("法線係数の走査範囲が不一致です")
    edges = []
    for a, b, q in zip(pts[:-1], pts[1:], transitions, strict=True):
        x, y = a["face"], b["face"]
        kind = q["kind"]
        terms = {
            name: float(q[name]) if q[name] else None
            for name in (
                "fixed_MPa",
                "selection_MPa",
                "change_MPa",
                "new_minus_old_left_MPa",
                "new_minus_old_right_MPa",
            )
        }
        if (
            kind not in ("same", "order", "area", "missing")
            or (x == y) != (kind == "same")
            or not a["k"] < b["k"]
            or (float(q["k_left"]), float(q["k_right"]), int(q["first_face"]), int(q["second_face"]))
            != (a["k"], b["k"], x, y)
            or (x != y and b["k"] - a["k"] != dx)
            or not np.isclose(b["p95_MPa"] - a["p95_MPa"], terms["change_MPa"], atol=1e-11, rtol=0)
        ):
            raise ValueError("観察した面番号または交代区間の不一致")
        if kind != "missing":
            left, right = (terms[k] for k in ("new_minus_old_left_MPa", "new_minus_old_right_MPa"))
            if (
                abs(terms["fixed_MPa"] + terms["selection_MPa"] - terms["change_MPa"]) > 1e-11
                or abs(terms["selection_MPa"] - (left + right) / 2) > 1e-11
                or (kind == "area") != (left * right > 0)
            ):
                raise ValueError("同一面と順位面の寄与の不一致")
        edges.append(dict(kind=kind, **terms))
    values = pressure_path.summarize(edges)
    if any(
        (summary[k] != "" if v is None else not np.isclose(float(summary[k]), v, atol=1e-11, rtol=0))
        for k, v in values.items()
    ):
        raise ValueError("交代の内訳が再集計と一致しません")
    samples = []
    for row in slopes:
        if row["solved_same"] not in ("True", "False"):
            raise ValueError("両側差分の主面の検査が不正です")
        values_at_k = {k: float(v) for k, v in row.items() if k != "solved_same"}
        ref = next((r for r in pts if r["k"] == values_at_k["k"]), None)
        if (
            not ref
            or ref["face"] != values_at_k["face"]
            or not np.isfinite(list(values_at_k.values())).all()
            or abs(values_at_k["direct_MPa"] * ref["k"] - ref["p95_MPa"]) > 1e-11
        ):
            raise ValueError("接線の対象となる面の不一致")
        samples.append(dict(**values_at_k, solved_same=row["solved_same"] == "True"))
    if [(v["k"], v["h"]) for v in samples] != list(itertools.product((1.0, 1.5, 2.0), (2.0**-12, 2.0**-13))):
        raise ValueError("係数微分の検査点が不足しています")
    return dict(points=pts, edges=edges, slopes=samples, summary=values)


def attach_thresholds(data, values):
    """交代前後の面積余裕と、そのうち面圧の順位をまたいだ面の項を照合する。"""
    edges, points = data["edges"], data["points"]
    ids = [i for i, e in enumerate(edges) if e["kind"] != "same" and e["change_MPa"]]
    for i, r in zip(ids, values, strict=True):
        a, b = points[i : i + 2]
        names = (
            "threshold_MPa",
            "margin_MPa",
            "left_mm2",
            "right_mm2",
            "persistent_area_mm2",
            "crossing_mm2",
            "new_mm2",
            "lost_mm2",
            "crossing_faces",
            "new_faces",
            "lost_faces",
            "closure_mm2",
        )
        detail = {key: float(r[key]) for key in names}
        x, y = a["p95_MPa"], b["p95_MPa"]
        sign = 1 if x < y else -1
        change = sum(detail[k + "_mm2"] for k in ("persistent_area", "crossing", "new", "lost"))
        if (
            not np.isfinite(list(detail.values())).all()
            or (float(r["k_left"]), float(r["k_right"]), int(r["first_face"]), int(r["second_face"]))
            != (a["k"], b["k"], a["face"], b["face"])
            or r["kind"] != edges[i]["kind"]
            or float(r["change_MPa"]) != edges[i]["change_MPa"]
            or detail["threshold_MPa"] != x + 0.5 * (y - x)
            or detail["margin_MPa"] < 0
            or sign * detail["left_mm2"] < -1e-12
            or sign * detail["right_mm2"] > 1e-12
            or abs(detail["right_mm2"] - detail["left_mm2"] - change) > 1e-12
            or abs(detail["closure_mm2"]) > 1e-12
            or any(not v.is_integer() or v < 0 for k, v in detail.items() if k.endswith("_faces"))
        ):
            raise ValueError("交代の前後に定めた圧力と面積の照合に失敗しました")
        edges[i]["threshold"] = detail


def attach_path(report, source, root, repeat):
    meta = json.loads((root / "diagnostic.json").read_text())
    verified = json.loads((repeat / "diagnostic.json").read_text())
    inputs = meta["settings"]
    s = report[inputs["contact"]]
    peak = s["peaks"][0]
    label = f"{inputs['order']} 点 ・ {inputs['divisions']} 等分 ・ 追加 {inputs['depth']} 段"
    if (
        not inputs.get("diagnostic_only")
        or meta.get("verification") is not None
        or verified.get("verification") != worker.digest(root / "diagnostic.json")
        or any(meta[k] != verified[k] for k in ("steps", "settings", "endpoint"))
        or inputs["parent"] != source.row["input_sha256"]
        or inputs["xplt"] != source.row["xplt_sha256"]
        or inputs["step"] != peak["index"]
        or inputs["angle_deg"] != peak["angle"]
        or inputs["time_s"] != source.deck.times[peak["index"]]
        or label in s.get("paths", {})
    ):
        raise ValueError("親の時刻、主面または再検算の対象が不一致です")
    keys = ("steps", "pairs", "edges", "summary", "slope")
    if inputs.get("thresholds") and "thresholds.csv" in meta["files"]:
        keys += ("thresholds",)
    if set(verified["files"]) != {k + ".csv" for k in keys} or set(meta["files"]) != set(verified["files"]) | {
        q["tag"] + ".npy" for q in meta["steps"]
    }:
        raise ValueError("係数試験の出力が不足しています")
    for name, digest in meta["files"].items():
        if (
            Path(name).name != name
            or worker.digest(root / name) != digest
            or (name.endswith(".csv") and (verified["files"][name] != digest or worker.digest(repeat / name) != digest))
        ):
            raise ValueError("係数試験の署名が一致しません")
    read = offset["audit"]["records"]
    data = path_values(
        read(root / "steps.csv"),
        read(root / "edges.csv"),
        read(root / "slope.csv"),
        read(root / "summary.csv")[-1],
        inputs,
    )
    if inputs.get("thresholds"):
        attach_thresholds(data, read(root / "thresholds.csv") if "thresholds" in keys else [])
    s.setdefault("paths", {})[label] = dict(**data, source=worker.digest(root / "diagnostic.json"))
    return inputs["contact"] + " " + label, worker.digest(repeat / "diagnostic.json")


def build(a):
    src, eps, _, _ = base["pulley"]["reference"](a.parent, coupled=True)
    checked = offset["cases"](a.verified, src)
    ts = [base["Trial"](q, src, eps, checked) for q in a.trials]
    if (
        not src.deck.case.paired_contact
        or len(ts) < 2
        or len(set(t.name for t in ts)) != len(ts)
        or any(t.info["scale"] != 2**i or t.info["order"] != 4 for i, t in enumerate(ts))
    ):
        raise ValueError("公称から順に倍増した両面積分の試験を指定してください")
    peaks = curves(ts, a.verified)
    report = {}
    rows = []
    for key in base["keys"]:
        chosen = peaks[key][0]
        layout = shape(ts[0].model, key)
        values = []
        for t in ts:
            z, nums = frame(t, key, chosen["index"], layout)
            rows.append(
                dict(
                    trial=t.name,
                    contact=key,
                    index=chosen["index"],
                    phase=chosen["phase"],
                    angle_deg=chosen["angle"],
                    **nums,
                )
            )
            values.append(z)
            print(key, t.name, z["count"], z["sample_count"], z["p95"], flush=True)
        report[key] = dict(labels=labels[key], layout=layout, values=values, peaks=peaks[key])
    extra = {} if a.factorial is None else dict(factorial=attach_factorial(a.factorial, report, src.deck.case, ts))
    if getattr(a, "path", None):
        extra["pressure_paths"] = dict(attach_path(report, src, *folders) for folders in a.path)
    return (
        report,
        rows,
        dict(
            **extra,
            parent=src.deck.case.key,
            xplt=src.row["xplt_sha256"],
            trials={t.name: t.proof for t in ts},
            verified=worker.digest(a.verified / "loop.json"),
        ),
    )


def render(report, out):
    folder = Path(__file__).with_name("pip-diagnostics")
    template = (folder / "pressure-scale.html").read_text()
    for tag, ext in (("CSS", "css"), ("JS", "js")):
        template = template.replace("/*" + tag + "*/", (folder / f"pressure-scale.{ext}").read_text())
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    out.write_text(template.replace("/*DATA*/", payload))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent", type=Path)
    cli.add_argument("trials", type=Path, nargs="+")
    cli.add_argument("--verified", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--factorial", type=Path, help="4対を独立に変更した16試行の検証結果")
    cli.add_argument(
        "--path",
        nargs=2,
        action="append",
        type=Path,
        metavar=("PATH", "VERIFIED"),
        help="同じ直前姿勢から係数を動かした試行とその再検算",
    )
    a = cli.parse_args()
    if a.out.exists():
        cli.error("未使用の出力先を指定してください")
    report, rows, source = build(a)
    a.out.mkdir(parents=True)
    offset["audit"]["write"](a.out / "fixed-poses.csv", rows)
    render(report, a.out / "index.html")
    files = {p.name: worker.digest(p) for p in a.out.iterdir()}
    jobs.save(a.out / "diagnostic.json", dict(diagnostic_only=True, **source, files=files))
    print("checked", len(rows), flush=True)


if __name__ == "__main__":
    main()
