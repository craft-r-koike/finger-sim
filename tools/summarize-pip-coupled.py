"""A3・FDP の連成局所解の動力学を変位から再検算。FDS の接触も独立に記録。"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.comparison import contact_changes, curve

api = runpy.run_path(str(Path(__file__).with_name("check-pip-coupled.py")))
pulley = api["pulley"]
keys = api["contact_keys"]
hashes = ("motion.npy", "contact.npz", "history.csv", "pairs.csv", "input.json")
axes = (
    "a3_t",
    "a3_c",
    "a3_l",
    "fdp_t",
    "fdp_w",
    "fdp_l",
    "fds_t",
    "fds_w",
    "fds_l",
    "anchor",
    "order",
    "scale",
    "fdp_axis",
    "layer_axis",
    "fds_spacing",
    "curved",
    "tie_sections",
)


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def same(want, raw, path=""):
    if isinstance(want, dict):
        if not isinstance(raw, dict) or set(want) != set(raw):
            raise ValueError(f"{path} の列が異なります")
        for k, v in want.items():
            same(v, raw[k], path + "/" + k)
    elif isinstance(want, (tuple, list)):
        if not isinstance(raw, (list, tuple)) or len(want) != len(raw):
            raise ValueError(f"{path} の行数が異なります")
        for i, (a, b) in enumerate(zip(want, raw, strict=True)):
            same(a, b, path + f"/{i}")
    elif isinstance(want, (bool, np.bool_, str)) or want is None:
        if str("" if want is None else want) != str("" if raw is None else raw):
            raise ValueError(f"{path} の照合不一致")
    elif not np.isfinite(want) or not np.isclose(want, float(raw), atol=2e-11, rtol=1e-11):
        raise ValueError(f"{path} は再現されません {want} {raw}")


def parameters(h):
    return dict(
        zip(
            axes,
            (
                *h["af"],
                *h["ff"],
                *h.get("sf", api["one"]),
                h["anchor"],
                h["order"],
                h["scale"],
                h.get("fdp_axis", "parent"),
                h.get("layer_axis", "parent"),
                h.get("fds_spacing", "uniform"),
                h.get("curved", "none"),
                h.get("tie_sections", "none"),
            ),
            strict=True,
        )
    )


@dataclass
class Record:
    name: str
    info: dict
    trial: dict
    history: list
    contacts: list

    def active(self):
        return [r for r in self.history if r["prescribed"] and r["phase"] != "preload"]

    def by_pair(self, key):
        keep = {r["index"] for r in self.active()}
        return [r for r in self.contacts if r["contact"] == key and r["index"] in keep]


def inspect(directory, source, observer=None, *, allow_release=False, allow_selected=False):
    original = json.loads((directory / "audit.json").read_text())
    actual = {k: worker.digest(directory / k) for k in hashes}
    if actual != original.pop("hashes"):
        raise ValueError("境界・履歴・荷重のハッシュが異なります")
    trial, eps, _, _ = source
    d = trial.deck
    h = json.loads((directory / "input.json").read_text())
    if "double_contact" in h and (not allow_selected or h["double_contact"] is None):
        raise ValueError("接触係数を個別に変えた試験には専用の照合が必要です")
    if "release" in h and (not allow_release or type(h["release"]) is not int):
        raise ValueError("幅方向の拘束対照は専用の検査で比較してください")
    steps = h["steps"]
    cycle = h["cycle"]
    if (
        h["parent"] != d.case.key
        or h["input"] != trial.row["input_sha256"]
        or h["xplt"] != trial.row["xplt_sha256"]
        or type(cycle) is not bool
        or not steps
        or steps != sorted(set(steps))
        or min(steps) < 0
        or max(steps) >= len(d.times)
        or (cycle and steps != list(range(len(d.times))))
        or (not cycle and not set(steps) <= set(d.base_indices[d.case.preload :]))
    ):
        raise ValueError("親の境界運動または時刻が異なります")
    z = api["Coupled"](
        d,
        eps,
        tuple(h["af"]),
        tuple(h["ff"]),
        sf=tuple(h.get("sf", api["one"])),
        anchor=h["anchor"],
        order=h["order"],
        fdp_axis=h.get("fdp_axis", "parent"),
        layer_axis=h.get("layer_axis", "parent"),
        fds_spacing=h.get("fds_spacing", "uniform"),
        release=h.get("release"),
        curved=h.get("curved", "none"),
        tie_sections=h.get("tie_sections", "none"),
    )
    if ("tie_sections" in h or "independent_nodes" in h) and (
        z.tie_sections == "none"
        or type(h.get("independent_nodes")) is not int
        or len(z.ties.root) != h["independent_nodes"]
    ):
        raise ValueError("断面拘束と独立な可動節点の数が一致しません")
    api["predictor_start"](h.get("carry_shift"), z, cycle, len(d.times))
    api["selected_stiffness"](z, h.get("double_contact"), cycle, h["scale"])
    if len(z.movable) != h["free"] or len(z.fixed) != h["fixed"]:
        raise ValueError("可動・拘束節点の不一致")
    xyz = np.load(directory / "motion.npy", mmap_mode="r", allow_pickle=False)
    reference = records(directory / "history.csv")
    if xyz.shape != (len(steps), *z.X.shape) or xyz.dtype != float or len(reference) != len(steps):
        raise ValueError("節点座標または計算履歴の欠落")
    names = tuple(z.surfaces)
    with np.load(directory / "contact.npz", allow_pickle=False) as f:
        if set(f.files) != set(names):
            raise ValueError("接触対の不足")
        tables = {k: f[k] for k in names}
    for k, (a, *_) in z.surfaces.items():
        if tables[k].shape != (len(steps), len(a), 7):
            raise ValueError("接触面の記録位置が異なります")
    rows = []
    pairs = []
    prev = None
    x = z.X
    v = acc = np.zeros_like(x)
    for i in range(steps[-1] + 1):
        dt = d.times[i] - d.times[i - 1] if i else d.times[1] - d.times[0]
        prescribed = z.prescribed(trial, i)
        y = prescribed
        if i in steps:
            j = len(rows)
            z.drive(x, v, dt, i)
            state = z.evaluate(xyz[j], h["scale"], tangent=False)
            if not i and not np.array_equal(state.x, z.X):
                raise ValueError("無荷重の初期配置が不正です")
            for k in names:
                if not np.allclose(tables[k][j], state.pressure[k], rtol=1e-11, atol=1e-12):
                    raise ValueError(f"{i} {k} の面積・荷重・摩擦が異なります")
            speed, _ = pulley["update"](state.x, x, v, acc, dt)
            nit = int(reference[j]["iterations"])
            if not 0 <= nit <= 35:
                raise ValueError("反復数の不正")
            row, contact = api["state_summary"](z, trial, i, prescribed, state, speed, nit)
            if cycle:
                row.update(api["work_record"](z, prev, state))
                prev = state
                y = state.x
            if observer is not None:
                observer(z, trial, i, state, row, contact)
            rows.append(row)
            pairs += contact
        v, acc = pulley["update"](y, x, v, acc, dt)
        x = y
    verified = api["check"](cycle, trial, z, rows, pairs, xyz, verify_fds=h.get("verify_fds", False))
    same(verified, original, "判定")
    same(rows, reference, "状態")
    same(pairs, records(directory / "pairs.csv"), "接触面")
    control = (
        tuple(h["af"]) == tuple(h["ff"]) == tuple(h.get("sf", api["one"])) == api["one"]
        and h["order"] == d.case.section_order
        and h["scale"] == 1.0
        and "double_contact" not in h
    )
    summary = dict(
        trial=directory.name,
        parent=h["parent"],
        xplt=h["xplt"],
        source=worker.digest(directory / "audit.json"),
        **({"release": h["release"]} if "release" in h else {}),
        cycle=cycle,
        control=control,
        **{k: v for k, v in parameters(h).items() if k != "tie_sections" or "tie_sections" in h},
        **({"independent_nodes": h["independent_nodes"]} if "tie_sections" in h else {}),
        accepted=verified["checks_ok"],
        failures=" ".join(verified["violations"]),
        unknown_nodes=len(z.movable),
        states=len(rows),
        min_lower_J=min(r["min_lower_J"] for r in rows),
        peak_strain=max(r["a3_strain"] for r in rows),
        peak_extension_mm=max(r["a3_extension_mm"] for r in rows),
        worst_gap_ratio=max(max(r["normal_upper_mm"], r["max_gap_mm"]) / r["normal_limit_mm"] for r in pairs),
        work_fraction=verified["work"]["peak_work_fraction"] if cycle else None,
    )
    for k in (
        "max_shift_mm",
        "fdp_shift_mm",
        "a3_shift_mm",
        "pair_moment_N_mm",
        "pair_residual_N",
        "solver_residual_N",
        "force_residual_N",
        "moment_residual_N_mm",
    ):
        summary[k] = max(r[k] for r in rows)
    for key in names:
        group = [r for r in pairs if r["contact"] == key]
        summary[key + "_activity_mismatch"] = sum((r["p95_MPa"] is None) != (r["whole_p95_MPa"] is None) for r in group)
        summary[key + "_parent_face_changes"] = sum(r["grouped_face_id"] != r["whole_face_id"] for r in group)
        summary[key + "_max_p95_change_MPa"] = max(
            (abs(r["p95_MPa"] - r["whole_p95_MPa"]) for r in group if None not in (r["p95_MPa"], r["whole_p95_MPa"])),
            default=None,
        )
        for m in ("max_area_change_mm2", "max_load_change_N"):
            summary[key + "_" + m] = max(r[m] for r in group)
    return Record(directory.name, h, summary, rows, pairs)


def section_axes(value):
    return {
        "none": set(),
        "fdp": {"fdp_w"},
        "a3": {"a3_c"},
        "both": {"fdp_w", "a3_c"},
        "fdp-length": {"fdp_l"},
        "a3-length": {"a3_l"},
        "both-length": {"fdp_l", "a3_l"},
    }[value]


def reverse_comparison(key, first, second):
    if key not in ("curved", "tie_sections"):
        return first > second
    a, b = section_axes(first), section_axes(second)
    if len(a ^ b) != 1:
        raise ValueError("一つの組織だけ断面形状を変えてください")
    return a > b


def changed_axes(a, b):
    diff = [k for k in axes if a[k] != b[k]]
    # 1 分割では等間隔と三次の配置が同じ。
    if (
        "fds_spacing" in diff
        and "fds_w" in diff
        and min(a["fds_w"], b["fds_w"]) == 1
        and {a["fds_spacing"], b["fds_spacing"]} == {"uniform", "edge3"}
    ):
        diff.remove("fds_spacing")
    if "tie_sections" in diff:
        changed = section_axes(a["tie_sections"]) ^ section_axes(b["tie_sections"])
        if len(changed) != 1:
            diff.remove("tie_sections")
            diff.extend(("tie_fdp", "tie_a3"))
    if "curved" in diff:
        # 未細分の組織では断面を通る点は指定によらず同一。
        changed = section_axes(a["curved"]) ^ section_axes(b["curved"])
        if len(changed) > 1:
            # 同一格子でも両方の形状が変わる。1 軸の比較には使わない。
            diff.remove("curved")
            diff.extend(("fdp_section", "a3_section"))
        elif len(changed) == 1:
            k = next(iter(changed))
            if k in diff and min(a[k], b[k]) == 1:
                diff.remove("curved")
    return diff


def compare(left, right):
    """入力一軸のみの往復を比較。単一の局所比較で全体の P02 を合格としない。"""
    if (
        "release" in left.info
        or "release" in right.info
        or not left.info["cycle"]
        or not right.info["cycle"]
        or any(left.info[k] != right.info[k] for k in ("parent", "xplt", "input", "steps"))
    ):
        return []
    a, b = parameters(left.info), parameters(right.info)
    diff = changed_axes(a, b)
    if len(diff) != 1:
        return []
    key = diff[0]
    if reverse_comparison(key, a[key], b[key]):
        return compare(right, left)
    u, v = left.active(), right.active()
    pts = [(r["phase"] == "extension", r["angle_deg"]) for r in u]
    if not pts or pts != [(r["phase"] == "extension", r["angle_deg"]) for r in v]:
        raise ValueError("往復の時刻・角度の不一致")
    ok = left.trial["accepted"] and right.trial["accepted"]
    shared = dict(first=left.name, second=right.name, axis=key, start=a[key], end=b[key], valid=ok)
    result = []

    def measure(p, q, name, value, group, atol, rtol=0.05):
        m = curve([value(r) for r in p], [value(r) for r in q], rtol, atol, group, pts)
        m.pop("errors", None)
        if not ok:
            m["ok"] = None
        result.append(dict(**shared, metric=name, **m))

    measure(u, v, "a3_strain", lambda r: r["a3_strain"], "strain", 0.0001)
    measure(u, v, "work_N_mm", lambda r: r["work_N_mm"], "work", 0.001)
    all_bodies = a["anchor"] == b["anchor"] == "all"
    for component in ("a3", "fdp", *api["primary"][1:]) if all_bodies else ("a3", "fdp"):
        for edge in ("start", "end"):
            prefix = f"{component}_{edge}_"
            for kind, units, eps in (("F", "N", 0.001), ("M", "N_mm", 0.01)):

                def vector(r, p=prefix, k=kind, t=units):
                    return [r[p + k + j + "_" + t] for j in "xyz"]

                measure(u, v, prefix + kind + "_" + units, vector, "boundary", eps)
    for name in (*keys, "fds_p2") if all_bodies else keys:
        p = left.by_pair(name)
        q = right.by_pair(name)
        for col, group in (("load_N", "force"), ("p95_MPa", "pressure"), ("grouped_p95_MPa", "pressure")):
            measure(p, q, name + "_" + col, lambda r, k=col: r[k], group, 0.001)
        bad = []
        for phase in ("flexion", "extension"):
            where = [r["phase"] == phase for r in p]
            loads = [np.array([r["load_N"] for r in m])[where] for m in (p, q)]
            angles = np.array([r["angle_deg"] for r in p])[where]
            bad += [phase + "-" + str(v) for v in contact_changes(*loads, angles)]
        result.append(
            dict(**shared, metric=name + "_onset", group="onset", ok=not bad if ok else None, missing=" ".join(bad))
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    source = pulley["reference"](args.parent, coupled=True)
    data = []
    seen = set()
    for directory in args.folders:
        rec = inspect(directory, source)
        settings = (tuple(rec.info["steps"]), rec.info["cycle"], *parameters(rec.info).values())
        if settings in seen or any(t.name == rec.name for t in data):
            raise ValueError("条件または試験名が重複しました")
        seen.add(settings)
        data.append(rec)
        print(len(data), rec.name, len(rec.history), rec.trial["failures"] or "ok", flush=True)
    curves = [m for a, b in itertools.combinations(data, 2) for m in compare(a, b)]
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "coupled-trials.csv", [r.trial for r in data])
    write(args.out / "coupled-history.csv", [dict(trial=r.name, **s) for r in data for s in r.history])
    write(args.out / "coupled-pairs.csv", [dict(trial=r.name, **s) for r in data for s in r.contacts])
    if curves:
        write(args.out / "coupled-curves.csv", curves)
    print(
        len(data),
        "trials",
        sum(len(r.history) for r in data),
        "states",
        len(curves),
        "metrics",
        sum(not r.trial["accepted"] for r in data),
        "rejected",
    )


if __name__ == "__main__":
    main()
