"""基節骨の平面細分・三次補間・接触係数の影響を同じ端面運動で比較する。"""

from __future__ import annotations

import argparse
import csv
import runpy
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import contact_changes, trend
from fingersim.fem.pip.pressure import mean_pressure_effects

window = runpy.run_path(str(Path(__file__).with_name("summarize-pip-window.py")))
SAME = (
    "parent parent_xplt_sha256 parent_layers parent_spacing parent_penalty span first_column last_column "
    "layers spacing step phase angle_deg time parent_load_N parent_area_mm2 parent_face_id parent_p95_MPa"
).split()
PARAMS = ["bone_parts", "pn", "penalty"]


def read(reference, paths, *, include_preload=False):
    cases, base = window["load"]([reference], "penalty")
    if len({(pid, span) for pid, span, _, _ in base}) != 1:
        raise ValueError("同一の親・切断面の対照を一つ指定してください")
    rec = next(window["replay"](cases, base, "penalty"))
    c = cases[rec["parent"]]
    if rec["span"] != "middle" or c.penalty != 1 or not rec["reproduced"] or not rec["accepted"]:
        raise ValueError("原形状・基準倍率の局所再現試験が必要です")
    groups = defaultdict(list)
    for (_, _, k, _), seq in base.items():
        groups[1, 0, k] = seq
    for path in paths:
        with path.open() as stream:
            for r in csv.DictReader(stream):
                n, amount, k = int(r["bone_parts"]), float(r["pn"]), float(r["penalty"])
                if n not in (2, 4, 8) or amount not in (0, 0.5, 1) or (1, 0, k) not in groups:
                    raise ValueError("対照のない分割・補間または倍率です")
                groups[n, amount, k].append(r)
    validate(groups)
    if include_preload:
        return c, dict(groups)
    return c, {key: seq[c.preload :] for key, seq in groups.items()}


def validate(groups):
    used = set()
    for key, seq in groups.items():
        k = key[2]
        base = groups[1, 0, k]
        window["accepted"](seq)
        ids = {(r["input_sha256"], r["xplt_sha256"]) for r in seq}
        if len(ids) != 1 or used & ids or len(seq) != len(base):
            raise ValueError("局所の入力・一次出力の重複、姿勢の欠落または不一致")
        used.update(ids)
        for q, r in zip(groups[1, 0, 1], seq, strict=True):
            if any(q[name] != r[name] for name in SAME) or float(r["penalty"]) != k:
                raise ValueError("親の出力・端面の運動・屈伸方向・倍率が不一致です")
        if key[1] and (key[0], 0, k) not in groups:
            raise ValueError("三次補間と同じ分割・倍率での平面対照が必要です")
        if (key[0], key[1], 1) not in groups:
            raise ValueError("原倍率に対応する試験が必要です")


def condition(prefix, key):
    return {prefix + name: x for name, x in zip(PARAMS, key, strict=True)}


def comparisons(c, groups):
    for a, b in combinations(sorted(groups), 2):
        changed = [k for k in range(3) if a[k] != b[k]]
        if len(changed) != 1:
            continue
        x, y = groups[a], groups[b]
        values = window["values"]
        lost = sum(
            len(contact_changes(values(x, "load_N")[idx], values(y, "load_N")[idx], values(x, "angle_deg")[idx]))
            for idx in (slice(0, c.angles.argmax() - c.preload + 1), slice(c.angles.argmax() - c.preload, None))
        )
        entry = dict(
            inputs_accepted=window["accepted"](x) and window["accepted"](y),
            changes=lost,
            curves=window["curves"](x, y),
        )
        yield (a, b), entry


def differences(parent, pairs):
    for (a, b), entry in pairs.items():
        axis = next(PARAMS[i] for i in range(3) if a[i] != b[i])
        for k, v in entry["curves"].items():
            yield dict(
                parent=parent,
                axis=axis,
                **condition("start_", a),
                **condition("end_", b),
                inputs_accepted=entry["inputs_accepted"],
                contact_changes=entry["changes"],
                quantity=k,
                **{key: value for key, value in v.items() if key != "errors"},
            )


def trends(parent, pairs):
    """厚さと切断端運動を固定した局所診断。形状そのものを替えた比較を細分とは数えない。"""
    for (a, b), first in pairs.items():
        for i in (0, 2):
            if 2 * a[i] != b[i]:
                continue
            c = tuple(2 * k if j == i else k for j, k in enumerate(b))
            if (b, c) not in pairs:
                continue
            second = pairs[b, c]
            for name in first["curves"]:
                test = trend(*[dict(obs, curves={name: obs["curves"][name]}) for obs in (first, second)])
                yield dict(
                    parent=parent,
                    axis=PARAMS[i],
                    **condition("first_", a),
                    levels="/".join(f"{t[i]:g}" for t in (a, b, c)),
                    quantity=name,
                    changes=first["changes"] + second["changes"],
                    first_relative=first["curves"][name].get("relative"),
                    second_relative=second["curves"][name].get("relative"),
                    ok=test["ok"] and not first["changes"] and not second["changes"],
                )


def effects(a, b):
    """有接触の 2 点の圧力差。非接触時にゼロ圧を仮定しない。"""
    if not a["p95_MPa"] or not b["p95_MPa"]:
        return {}
    r = {
        side + "_" + k: float(row[field])
        for side, row in (("first", a), ("second", b))
        for k, field in (("normal_N", "load_N"), ("area_mm2", "area_mm2"), ("p95_MPa", "p95_MPa"))
    }
    response = {k: v for k, v in mean_pressure_effects(r).items() if k.endswith("_effect_MPa")}
    delta = r["second_p95_MPa"] - r["first_p95_MPa"]
    if not response or not np.isclose(sum(response.values()), delta, atol=1e-12, rtol=1e-11):
        raise ValueError("圧力差の荷重・面積・分布への分解が不一致です")
    return dict(delta_MPa=delta, **response)


def interaction(x0, x1, y0, y1):
    """倍率変更の効果が平面から三次補間に替えるとどれだけ変わるか。"""
    x, y = effects(x0, x1), effects(y0, y1)
    if not x or not y:
        return {}
    return {k: y[k] - x[k] for k in x}


def interactions(parent, groups):
    for (parts, amount), (k, m) in product(
        sorted({key[:2] for key in groups if key[1]}), combinations(sorted({key[2] for key in groups}), 2)
    ):
        keys = [(parts, t, multiplier) for t in (0, amount) for multiplier in (k, m)]
        if not all(key in groups for key in keys):
            continue
        accepted = all(window["accepted"](groups[key]) for key in keys)
        for rows in zip(*(groups[key] for key in keys), strict=True):
            data = {
                name + "_" + field: r[field]
                for name, r in zip(("flat_first", "flat_second", "curved_first", "curved_second"), rows, strict=True)
                for field in ("p95_MPa", "load_N", "area_mm2", "face_id")
            }
            yield dict(
                parent=parent,
                bone_parts=parts,
                pn=amount,
                start_penalty=k,
                end_penalty=m,
                inputs_accepted=accepted,
                phase=rows[0]["phase"],
                angle_deg=rows[0]["angle_deg"],
                **data,
                **interaction(*rows),
            )


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(path.name, len(rows))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path, help="原形状での局所倍率試験 CSV")
    p.add_argument("controls", type=Path, nargs="+", help="check-pip-bone.py の --collect で作成した対照 CSV")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    c, groups = read(args.reference, args.controls)
    pairs = dict(comparisons(c, groups))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "bone-differences.csv", differences(c.key, pairs))
    write(args.out / "bone-trends.csv", trends(c.key, pairs))
    write(args.out / "bone-interactions.csv", interactions(c.key, groups))
    write(
        args.out / "bone-trials.csv",
        (
            dict(
                parent=c.key,
                **condition("", key),
                **{
                    k: seq[0][k]
                    for k in (
                        "parent_xplt_sha256",
                        "input_sha256",
                        "xplt_sha256",
                        "accepted",
                        "violations",
                        "normal_upper_mm",
                        "normal_limit_mm",
                    )
                },
            )
            for key, seq in sorted(groups.items())
        ),
    )


if __name__ == "__main__":
    main()
