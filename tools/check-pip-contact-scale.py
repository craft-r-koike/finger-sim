"""4 接触対を個別に 2 倍にし、各組合せで釣り合いから求めた全往復の差を分ける。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import pressure_split

loop = runpy.run_path(str(Path(__file__).with_name("check-pip-loop.py")))
audit = loop["audit"]
PAIRS = audit["api"]["CONTACT_PAIRS"]


def levels(h, case):
    """単純倍率だけの両端と、選択した対だけを変えた14通りを一意に識別する。"""
    a = audit["parameters"](h)
    if (
        not case.paired_contact
        or not case.position_correction
        or case.contact_tangent != "full"
        or case.layers != 2
        or not case.nominal_penalty
        or h["cycle"] is not True
        or h["anchor"] != "all"
        or "release" in h
        or a["order"] != case.section_order
        or a["scale"] not in (1.0, 2.0)
        or isinstance(a["scale"], bool)
        or a["fdp_axis"] != "parent"
        or a["layer_axis"] != "parent"
        or a["fds_spacing"] != "uniform"
        or any(a[k] != 1 for k in audit["axes"][:9])
    ):
        raise ValueError("共通の2層の立体と同じ面、材料軸、積分次数と境界が必要です")
    if "double_contact" not in h:
        return 15 if a["scale"] == 2 else 0
    names = h["double_contact"]
    if (
        not isinstance(names, list)
        or not 0 < len(names) < 4
        or [q for q in PAIRS if q in names] != names
        or a["scale"] != 1
    ):
        raise ValueError("2倍にした接触対が不正です")
    return sum(1 << i for i, key in enumerate(PAIRS) if key in names)


def measure(path, source):
    d = source[0].deck
    collect = loop["Measure"]()
    record = audit["inspect"](path, source, observer=collect, allow_selected=True)
    k = levels(record.info, d.case)
    series = collect.results(d, record)
    obs = loop["observation"](d, series, record.trial["accepted"])
    item = dict(
        mask=k,
        doubled=" ".join(pair for i, pair in enumerate(PAIRS) if k >> i & 1),
        carry_shift=record.info.get("carry_shift"),
        **record.trial,
    )
    print(path.name, k, len(collect.frames), item["failures"] or "ok", flush=True)
    return k, item, obs


def analyze(d, cases):
    """結果が欠けた接触や成功した一部の組合せだけで寄与の平均は作らない。"""
    if set(cases) != set(range(16)):
        raise ValueError("4 接触の全16通りが必要です")
    obs = [cases[k][1] for k in range(16)]
    names = [cases[k][0]["trial"] for k in range(16)]
    if len(set(names)) != 16 or any(
        t.case != d.case
        or not np.array_equal(t.angles, obs[0].angles)
        or t.samples != obs[0].samples
        or set(t.series) != set(obs[0].series)
        for t in obs
    ):
        raise ValueError("試行名、材料、姿勢または観測系列が不一致です")
    comparisons = []

    def compare(low, high, axis):
        rows, _, _ = loop["checks"](d, names[low], names[high], axis, obs[low], obs[high])
        comparisons.extend(dict(start=low, end=high, **r) for r in rows)
        return rows

    ends = compare(0, 15, "scale")
    for k in range(16):
        for index, pair in enumerate(PAIRS):
            bit = 1 << index
            if not k & bit:
                compare(k, k + bit, pair)
    if any(t.row["status"] != "completed" for t in obs):
        return comparisons, []
    fields = [k for k in obs[0].series if k != "angle_deg"]
    checks = {w["quantity"]: w for w in ends}
    rows = []
    for q in fields:
        y = np.stack([p.series[q] for p in obs])
        diff = abs(y[-1] - y[0])
        peak = int(np.nanargmax(diff)) if np.isfinite(diff).any() else None
        if q in checks:
            v = checks[q]
            if v["defined"] != (peak is not None) or peak is not None and v["max_abs"] != diff[peak]:
                raise ValueError("元の曲線差が再現しません")
        for j, ((phase, angle), i) in enumerate(obs[0].samples.items()):
            if i != j:
                raise ValueError("往復順が一致しません")
            split = pressure_split.joint_effects(y[:, j], q, names=PAIRS)
            rows.append(
                dict(
                    quantity=q,
                    pose=i,
                    phase="extension" if phase else "flexion",
                    angle_deg=angle,
                    peak=i == peak,
                    **split,
                )
            )
    return comparisons, rows


def partial_poses(rows):
    """全16試行のうち一部だけで面圧を持つ同じ姿勢を選ぶ。"""
    wanted = {k + "_p95_MPa": k for k in PAIRS}
    selected = {}
    for r in rows:
        if r["quantity"] not in wanted:
            continue
        defined = tuple(bool(r["case" + str(n)]) for n in range(16))
        if sum(defined) != int(r["available"]):
            raise ValueError("接触有無と試行数に不一致があります")
        if not 0 < sum(defined) < 16:
            continue
        code = (wanted[r["quantity"]], r["phase"], float(r["angle_deg"]))
        if code in selected:
            raise ValueError("不一致姿勢の重複があります")
        selected[code] = defined
    return selected


def checked_trials(folder, case):
    head = folder / "diagnostic.json"
    h = json.loads(head.read_text())
    if (
        h["parent"] != case.key
        or h["pairs"] != list(PAIRS)
        or h["failed"]
        or not h["diagnostic_only"]
        or set(h["files"]) != {"cases.csv", "curves.csv", "effects.csv", "peaks.csv"}
        or any(worker.digest(folder / k) != v for k, v in h["files"].items())
    ):
        raise ValueError("16 試行の検証記録または出力の不一致")
    runs = audit["records"](folder / "cases.csv")
    masks = {r["trial"]: int(r["mask"]) for r in runs}
    if (
        len(runs) != 16
        or set(masks.values()) != set(range(16))
        or any(r["accepted"] != "True" or r["source"] != h["trials"][r["mask"]] for r in runs)
    ):
        raise ValueError("係数を変えた全ての解の単独検査が必要です")
    proofs = {(r["trial"], r["source"]): r["accepted"] for r in runs}
    return masks, proofs, partial_poses(audit["records"](folder / "effects.csv"))


def revisit(a, source):
    """接触有無が違う姿勢で、面の再分割と二つの区間積分を照合する。"""
    offset = runpy.run_path(str(Path(__file__).with_name("check-pip-offset.py")))
    src, eps = source[:2]
    masks, proofs, tests = checked_trials(a.revisit, src.deck.case)
    if {q.name for q in a.runs} != set(masks) or not tests:
        raise ValueError("不一致のある試験と、同じ16通りを指定してください")
    rows = []
    for path in a.runs:
        t = offset["base"]["Trial"](path, src, eps, proofs, selected=True)
        mask = levels(t.info, src.deck.case)
        if masks[path.name] != mask:
            raise ValueError("接触係数の組合せが異なります")
        for (key, phase, angle), expected in tests.items():
            (i,) = [
                j
                for j in offset["base"]["poses"](t, None)
                if t.steps[j]["phase"] == phase and float(t.steps[j]["angle_deg"]) == angle
            ]
            if bool(t.original(i, key)) != expected[mask]:
                raise ValueError("再集計で元の接触状態が変わりました")
            u, v, r, k = t.model.surfaces[key]
            x, y = t.xyz[i][u], t.xyz[i][v]
            kn = k * t.info["scale"]
            for order, n in [(4, 1), (8, 1), (8, 2), (8, 4), (8, 8)]:
                f, h, g, K = offset["projection"](x, y, kn, r, order, n)
                for method, s in (
                    ("subfaces", offset["table"](len(u), f, h, g, K * g)),
                    ("cut", offset["shifted"](x, y, kn, r, order, n, 0.0)),
                ):
                    rank = offset["pressure"].pressure_interval(*s[:, :2].T)
                    if method == "subfaces" and order == 4:
                        if bool(rank) != expected[mask] or not np.allclose(
                            s[:, :2], t.area[key][i], rtol=1e-8, atol=1e-14
                        ):
                            raise ValueError("原解の姿勢で主面ごとの荷重または面積が異なります")
                    rows.append(
                        dict(
                            trial=t.name,
                            mask=mask,
                            contact=key,
                            phase=phase,
                            angle_deg=angle,
                            index=i,
                            order=order,
                            subdivision=n,
                            method=method,
                            solver_contact=expected[mask],
                            contact_found=bool(rank),
                            area_mm2=s[:, 0].sum(),
                            normal_N=s[:, 1].sum(),
                            face_id=rank["face_id"] if rank else None,
                            p95_MPa=rank["p95_MPa"] if rank else None,
                            max_penetration_mm=s[:, 2].max(),
                        )
                    )
        print("revisited", mask, len(rows), flush=True)
    a.out.mkdir(parents=True)
    dest = a.out / "presence.csv"
    audit["write"](dest, rows)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            parent=src.deck.case.key,
            original=worker.digest(a.revisit / "diagnostic.json"),
            files={dest.name: worker.digest(dest)},
            rows=len(rows),
        ),
    )
    print("checked", len(rows), len(tests), flush=True)


def run(a):
    if a.out.exists():
        raise ValueError("検査には新しい出力先が必要です")
    source = audit["pulley"]["reference"](a.parent, coupled=True)
    if a.revisit:
        return revisit(a, source)
    cases = {}
    for directory in a.runs:
        i, item, obs = measure(directory, source)
        if i in cases:
            raise ValueError("接触条件の組合せが重複しています")
        cases[i] = (item, obs)
    curves, rows = analyze(source[0].deck, cases)
    a.out.mkdir(parents=True)
    write = audit["write"]
    write(a.out / "cases.csv", [cases[i][0] for i in range(16)])
    write(a.out / "curves.csv", curves)
    if rows:
        write(a.out / "effects.csv", rows)
        write(a.out / "peaks.csv", [r for r in rows if r["peak"]])
    failed = [item["trial"] for item, _ in cases.values() if not item["accepted"]]
    meta = dict(
        diagnostic_only=True,
        parent=source[0].deck.case.key,
        pairs=PAIRS,
        trials={str(k): cases[k][0]["source"] for k in range(16)},
        failed=failed,
        files={p.name: worker.digest(p) for p in a.out.iterdir()},
    )
    jobs.save(a.out / "diagnostic.json", meta)
    print("checked", len(cases), len(curves), len(rows), failed)
    if failed:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("runs", type=Path, nargs=16)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--revisit", type=Path, help="既検証の 16 試行から接触有無が異なる姿勢を選び、二種類の再積分を行う")
    run(p.parse_args())


if __name__ == "__main__":
    main()
