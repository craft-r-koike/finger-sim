"""M2 の追試で使用した入力と結果を重複なくまとめる。P02 は試験群の範囲を保つ。"""

from __future__ import annotations

import argparse
import csv
import json
import math
import runpy
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

from fingersim.fem.pip import comparison, study
from fingersim.fem.pip.model import PipCase

here = Path(__file__).resolve().parent
index = runpy.run_path(str(here / "render-pip-index.py"))
prepare = runpy.run_path(str(here / "prepare-pip-refinement.py"))
all_groups = prepare["batches"]()[-1]


def check_pair(pair, cases, accepted):
    """単独棄却、比較対象外、曲線自体の超過を混同しない。"""
    a, b = pair["first"], pair["second"]
    axis = pair["axis"]
    if (
        a == b
        or axis != comparison.numerical_axis(cases[a], cases[b])
        or (getattr(cases[a], axis) > getattr(cases[b], axis)) != (axis == "increment")
        or pair["inputs_accepted"] != (a in accepted and b in accepted)
    ):
        raise ValueError("一因子の組合せ、比較する順序または採否が変わっています")
    fields = pair.get("curves", {})
    groups = {
        k: all(v["ok"] for v in fields.values() if v["group"] == k) for k in {v["group"] for v in fields.values()}
    }
    if (
        pair.get("groups", {}) != groups
        or pair["ok"] != (bool(groups) and pair["inputs_accepted"] and all(groups.values()))
        or (not fields) != ("reason" in pair)
        or (not fields and pair["inputs_accepted"])
    ):
        raise ValueError("比較の成否と量ごとの判定が一致しません")
    if fields:
        # 許容値、欠測、最大差の姿勢を確認。未完了・棄却例の比較も判定には復活させない。
        names = comparison.criteria(cases[a], False)[1] if axis != "extension" else ()
        if {k for k in fields if k.endswith("_p95_MPa")} != {k + "_p95_MPa" for k in names}:
            raise ValueError("P95 の接触対に過不足があります")
        for name, r in fields.items():
            if name.endswith("_p95_MPa"):
                index["pressure"](r, pair["points"])
    return dict(
        first=a,
        second=b,
        axis=axis,
        inputs_accepted=pair["inputs_accepted"],
        ok=pair["ok"],
        reason=pair.get("reason"),
        points=len(pair.get("points", [])),
        failed="|".join(sorted(k for k, v in fields.items() if not v["ok"])),
    )


def motion_rows(pair, case):
    """滑走・力・変形の最大差と、面圧の最大差姿勢での符号付き変化。"""
    fields = pair.get("curves")
    if not fields or pair["axis"] == "extension":
        return
    points = pair["points"]
    names = index["FLEXOR" if case.volar else "EXTENSOR"]
    tests, contacts = comparison.criteria(case, False)
    for name in names:
        if name not in fields:
            raise ValueError("滑走・組織量が不足しています " + name)
        rule = tests[name]
        row = fields[name]
        if row["group"] != rule[-1] or type(row["ok"]) is not bool or type(row["defined"]) is not bool:
            raise ValueError("滑走・組織量の分類が不正です " + name)
        vals = {k: v for k, v in row.items() if k not in ("group", "errors")}
        if row["defined"]:
            y = row["errors"]
            if (
                not points
                or len(y) != len(points)
                or not any(v is not None for v in y)
                or not all(v is None or math.isfinite(v) for v in y)
            ):
                raise ValueError("滑走・組織量の差の個数または数値が不正です")
            peak = max((j for j, v in enumerate(y) if v is not None), key=lambda j: abs(y[j]))
            err = abs(y[peak])
            ref = row["reference_peak"]
            bound = max(rule[0] * ref, rule[1])
            if not (
                math.isfinite(ref)
                and ref >= abs(row["second_value"])
                and row["first_value"] - row["second_value"] == y[peak]
                and row["max_abs"] == err
                and row["limit"] == bound
                and row["relative"] == (err / ref if ref else None)
                and row["ok"] == (err <= bound and None not in y)
                and row["branch"] in ("extension", "flexion")
                and tuple(points[peak]) == (int(row["branch"] == "extension"), row["angle_deg"])
                and 0 <= row["unmatched"] <= y.count(None)
            ):
                raise ValueError("滑走・組織量の最大差または基準が不一致です " + name)
            vals["second_minus_first_at_peak"] = -y[peak]
            for contact in contacts:
                pressure = fields[contact + "_p95_MPa"]
                if pressure["defined"]:
                    j = max(
                        (k for k, v in enumerate(pressure["errors"]) if v is not None),
                        key=lambda k: abs(pressure["errors"][k]),
                    )
                    vals["second_minus_first_at_" + contact + "_p95_peak"] = None if y[j] is None else -y[j]
        elif row["ok"] or not 0 <= row["unmatched"] <= len(points):
            raise ValueError("未定義の滑走・組織量を判定できません")
        yield dict(
            first=pair["first"],
            second=pair["second"],
            axis=pair["axis"],
            inputs_accepted=pair["inputs_accepted"],
            quantity=name,
            **vals,
        )


def sweep_keys(cases, pairs):
    """集計で三段階が落ちていないか、数値設定の並びと両端の一因子対から照合。"""
    rules = set(comparison.SWEEPS.items()) | set(comparison.EXTRA_SWEEPS)
    following = defaultdict(list)
    for (a, b), row in pairs.items():
        following[a, row["axis"]].append(b)
    return {
        (a, b, c)
        for (a, b), row in pairs.items()
        for axis in [row["axis"]]
        for c in following[b, axis]
        if (a, c) in pairs
        and pairs[a, c]["axis"] == axis
        and (axis, tuple(getattr(cases[k], axis) for k in (a, b, c))) in rules
    }


def check_sweep(row, pairs):
    a, b, c = row["ids"]
    if len({a, b, c}) != 3 or any(pairs[i, j]["axis"] != row["axis"] for i, j in ((a, b), (a, c), (b, c))):
        raise ValueError("三段階の比較で条件が一致しません")
    graded = comparison.trend(pairs[a, b], pairs[b, c])
    if row != dict(axis=row["axis"], ids=[a, b, c], **graded):
        raise ValueError("中対細の差とその縮小が判定に反映されていません")
    valid = pairs[a, b]["inputs_accepted"] and pairs[b, c]["inputs_accepted"]
    return dict(
        coarse=a,
        middle=b,
        fine=c,
        axis=row["axis"],
        inputs_accepted=valid,
        ok=row["ok"],
        reason=row.get("reason"),
        failed="|".join(sorted(row.get("violations", []))),
    )


def retain(items, key, row, name):
    if key not in items:
        items[key] = (row, [])
    v, names = items[key]
    if row != v or name in names:
        raise ValueError(f"重複した記録に不一致があります {name} {key}")
    names.append(name)


def save(out, records):
    if not records:
        raise ValueError(f"{out.name} に保存する結果がありません")
    fields = list(dict.fromkeys(k for r in records for k in r))
    with out.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    return dict(rows=len(records), sha256=index["digest"](out))


def record_peak(row, label, data):
    if not data:
        return
    k = max(data, key=lambda point: abs(data[point]))
    row[label + "_branch"] = "extension" if k[0] else "flexion"
    row[label + "_deg"] = k[1]
    row[label + "_MPa"] = data[k]
    return k


def step_interaction(cases, pairs):
    """厚さの差が、刻みで変わったか、途中の姿勢を加えて見えたかを分ける。"""
    grid = {(c.solid_layers, c.increment): name for name, c in cases.items()}
    if not cases or len(grid) != len(cases):
        raise ValueError("厚さと角度刻みの試行が重複しています")
    rows = []
    for (layers, step), a in grid.items():
        # a ── b      横は厚さ、縦は角度刻み。P02 の個別の判定は一切変更しない。
        # │    │
        # c ── d
        b, c, d = (grid.get(k) for k in ((layers * 2, step), (layers, step / 2), (layers * 2, step / 2)))
        if not all((b, c, d)):
            continue
        paths = [pairs[i, j] for i, j in ((a, b), (c, d), (a, c), (b, d))]
        if [p["axis"] for p in paths] != ["solid_layers"] * 2 + ["increment"] * 2:
            raise ValueError("厚さと角度刻みの比較方向が異なります")
        times = []
        for key in (a, c):
            m = cases[key]
            angles = m.angles[m.preload :]
            times.append(list(comparison.Observation(m, {}, angles, {}).samples))
        for p, ref in zip(paths, (times[0], times[1], times[0], times[0]), strict=True):
            if p.get("curves") and [tuple(z) for z in p["points"]] != ref:
                raise ValueError("厚さと角度刻みの組合せで指定姿勢が異なります")
        for name in comparison.criteria(cases[a], False)[1]:
            quantity = name + "_p95_MPa"
            row = dict(
                contact=name,
                first_layers=layers,
                second_layers=layers * 2,
                first_deg=step,
                second_deg=step / 2,
                id_00=a,
                id_10=b,
                id_01=c,
                id_11=d,
                inputs_accepted=all(p["inputs_accepted"] for p in paths),
            )
            rows.append(row)
            if not row["inputs_accepted"]:
                continue
            curves = [p["curves"][quantity] for p in paths]

            # 保存された差は先行値−後続値。ここでは常に細かい側−粗い側を用いる。
            def changes(z, t):
                if not z["defined"]:
                    return {}
                return {k: -v for k, v in zip(t, z["errors"], strict=True) if v is not None}

            coarse, fine, left, right = (
                changes(z, t) for z, t in zip(curves, (times[0], times[1], times[0], times[0]), strict=True)
            )
            common = {}
            for point, old in coarse.items():
                if point not in fine:
                    continue
                if point not in left or point not in right:
                    raise ValueError("厚さ・刻みの両側で接触有無が一致しません")
                shift = fine[point] - old
                if abs(shift - (right[point] - left[point])) > 2e-12 * max(
                    1, abs(old), abs(fine[point]), abs(left[point]), abs(right[point])
                ):
                    raise ValueError("厚さと刻みの変更順によって面圧差が一致しません")
                common[point] = shift
            if set(common) != left.keys() & right.keys():
                raise ValueError("共通する接触姿勢が変更順によって異なります")
            row.update(
                common_contacts=len(common),
                coarse_only=len(coarse) - len(common),
                fine_only_at_coarse=len(fine.keys() & set(times[0])) - len(common),
                coarse_mesh_relative=curves[0].get("relative"),
                fine_mesh_relative=curves[1].get("relative"),
                coarse_mesh_ok=curves[0]["ok"],
                fine_mesh_ok=curves[1]["ok"],
                coarse_time_ok=curves[2]["ok"],
                fine_time_ok=curves[3]["ok"],
            )

            record_peak(row, "coarse_mesh", coarse)
            end = record_peak(row, "fine_mesh", fine)
            if end is not None:
                row["peak_at_added_pose"] = end not in times[0]
            record_peak(row, "fine_at_common", {k: fine[k] for k in common})
            worst = record_peak(row, "interaction", common)
            if worst is not None:
                row.update(
                    mesh_before_MPa=coarse[worst],
                    mesh_after_MPa=fine[worst],
                    time_before_MPa=left[worst],
                    time_after_MPa=right[worst],
                )
    return rows


def collect(sources):
    """代表値だけを選ばず、出典となる全試験名を保持する。"""
    unique = {}
    pairs = {}
    pressure = {}
    motion = {}
    sweeps = {}
    diagnostic = defaultdict(list)
    count = Counter()
    studies = []
    labels = []
    present = set()
    resolution = []
    for folder in sources:
        path = folder / "p02.json"
        h = json.loads(path.read_text())
        name = h["suite"]
        if name in present or name not in all_groups:
            raise ValueError("再検証の試験群が重複または不明です")
        present.add(name)
        summary = index["study"](folder, folder, name)
        planned = study.plan(name)
        cases = {c.key: c for c in planned.values()}
        if (
            h["names"] != {v.key: k for k, v in planned.items()}
            or h["m2_ok"]
            or any(PipCase(**i["case"]) != cases[i["row"]["id"]] for i in h["inputs"])
        ):
            raise ValueError(f"再検証用の計画と異なる入力です {name}")
        valid = set()
        status = Counter()
        for r in h["inputs"]:
            row = r["row"]
            k = row["id"]
            s = summary["trials"][k]
            status[s["status"]] += 1
            if s["status"] == "completed":
                valid.add(k)
            fields = dict(
                id=k,
                status=s["status"],
                reason=s["reason"],
                **asdict(cases[k]),
                nodes=s["nodes"],
                threads=s["threads"],
                process_s=s["runtime"],
                peak_rss_bytes=s["memory"],
                normal_max_fraction_upper=s["gap"],
                work_error_fraction=s["work"],
                minimum_volume_ratio=s["volume"],
                input_sha256=s["sha256"],
                xplt_sha256=s["output"],
                registration_sha256=row.get("registration_sha256"),
                binary_sha256=row.get("binary_sha256"),
                contact_patch_sha256=row.get("contact_patch_sha256"),
            )
            retain(unique, k, fields, name)
            labels.append(dict(suite=name, name=h["names"][k], id=k))
        local = {}
        expected = {
            frozenset((a, b)) for a, b in combinations(cases, 2) if comparison.numerical_axis(cases[a], cases[b])
        }
        for p in h["pairs"]:
            key = p["first"], p["second"]
            z = check_pair(p, cases, valid)
            retain(pairs, key, z, name)
            if p["diagnostic_only"]:
                diagnostic[key].append(name)
            local[key] = p
            for row in motion_rows(p, cases[key[0]]):
                retain(motion, (*key, row["quantity"]), row, name)
            for quantity, t in p.get("curves", {}).items():
                if not quantity.endswith("_p95_MPa"):
                    continue
                fields = {k: v for k, v in t.items() if k not in ("errors", "group")}
                retain(
                    pressure,
                    (*key, quantity),
                    dict(
                        first=key[0],
                        second=key[1],
                        axis=p["axis"],
                        inputs_accepted=p["inputs_accepted"],
                        quantity=quantity,
                        **fields,
                    ),
                    name,
                )
        if expected != {frozenset(k) for k in local}:
            raise ValueError(f"一因子比較に過不足があります {name}")
        if sweep_keys(cases, local) != {tuple(z["ids"]) for z in h["sweeps"]}:
            raise ValueError(f"三段階の検査に過不足があります {name}")
        for z in h["sweeps"]:
            retain(sweeps, tuple(z["ids"]), check_sweep(z, local), name)
        if name == "paired_steps":
            resolution = step_interaction(cases, local)
        p01 = len(valid) == len(cases) and all(v["ok"] for v in h["overlay"].values())
        p02 = (
            bool(local)
            and len(valid) == len(cases)
            and all(r["ok"] for r in h["repeats"])
            and all(v["ok"] for v in h["sweeps"])
            and all(v["ok"] for v in local.values() if not v["diagnostic_only"])
        )
        full = p02 and len(h["scopes"]) == len(comparison.baselines()) and all(s["ok"] for s in h["scopes"])
        if (p01, p02, full) != (h["p01_ok"], h["ok"], h["full_convergence"]):
            raise ValueError(f"試験群の全体判定が異なります {name}")
        studies.append(
            dict(
                suite=name,
                total=len(cases),
                **{k: status[k] for k in ("completed", "rejected", "failed")},
                p01_ok=p01,
                p02_checks_ok=p02,
                full_convergence=h["full_convergence"],
                pairs=len(local),
                sweeps=len(h["sweeps"]),
                sha256=summary["source"],
            )
        )
        count.update(status)

    def entries(data, refs=False):
        return [
            dict(**row, suites="|".join(names), **({"diagnostic_suites": "|".join(diagnostic[k])} if refs else {}))
            for k, (row, names) in data.items()
        ]

    records = dict(
        studies=studies,
        names=labels,
        trials=entries(unique),
        pairs=entries(pairs, True),
        pressure=entries(pressure),
        motion=entries(motion),
        sweeps=entries(sweeps),
        resolution=resolution,
    )
    if len(labels) != sum(count.values()) or set(unique) != set(prepare["union"](present)):
        raise ValueError("試行数または識別子に過不足があります")
    return records


def export(sources, out):
    if not sources or out.exists():
        raise ValueError("試験群と新しい保存先が必要です")
    tables = collect(sources)
    out.mkdir(parents=True)
    files = {name + ".csv": save(out / (name + ".csv"), records) for name, records in tables.items() if records}
    summary = dict(
        format=1,
        diagnostic_only=True,
        absent=sorted(set(all_groups) - {row["suite"] for row in tables["studies"]}),
        unique=Counter(r["status"] for r in tables["trials"]),
        eligible_pairs=sum(p["inputs_accepted"] for p in tables["pairs"]),
        eligible_sweeps=sum(p["inputs_accepted"] for p in tables["sweeps"]),
        files=files,
    )
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("studies", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    z = export(a.studies, a.out)
    print("unique", dict(z["unique"]), "absent", z["absent"])
    print({k: v["rows"] for k, v in z["files"].items()})


if __name__ == "__main__":
    main()
