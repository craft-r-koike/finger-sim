"""同じ中央索の材料・端面運動で厚み、幅、長手を別々に細分した立体の照合表。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path

import numpy as np

from fingersim.fem.pip.comparison import contact_changes, trend

window = runpy.run_path(str(Path(__file__).with_name("summarize-pip-window.py")))
values = window["values"]
accepted = window["accepted"]
axes = ("depth", "width", "length", "plane", "penalty")


@dataclass(frozen=True, order=True)
class Model:
    depth: int
    width: int
    length: int
    penalty: float

    def level(self, axis):
        return self.width if axis == "plane" else getattr(self, axis)

    def refine(self, axis):
        if axis == "plane":
            return replace(self, width=self.width * 2, length=self.length * 2)
        return replace(self, **{axis: 2 * self.level(axis)})


def aligned(ref, r):
    if float(ref["time"]) != float(r["time"]) or any(
        ref[k] != r[k]
        for k in (
            "parent",
            "parent_xplt_sha256",
            "span",
            "step",
            "angle_deg",
            "phase",
            "parent_face_id",
            "parent_p95_MPa",
            "parent_area_mm2",
            "parent_load_N",
        )
    ):
        raise ValueError("親・両端の運動・姿勢または接触の基準が異なります")


def read(reference, folders, *, bone_controls=()):
    cases, prior = window["load"]([reference], "penalty")
    replay = list(window["replay"](cases, prior, "penalty"))
    if len(replay) != 1 or not replay[0]["accepted"] or not replay[0]["reproduced"]:
        raise ValueError("同一の親と端面運動で再現に成功した局所試験が必要です")
    c = cases[replay[0]["parent"]]
    controls = {k[2]: seq for k, seq in prior.items()}
    conditions = None
    output = {}
    for folder in folders:
        meta = json.loads((folder / "source.json").read_text())
        audits = json.loads((folder / "audit.json").read_text())
        params = meta["conditions"]
        shared = {k: v for k, v in params.items() if k not in ("depth", "width", "length")}
        if conditions is None:
            conditions = shared
        if conditions != shared or meta["steps"] != list(range(len(c.times))):
            raise ValueError("共通形状と同一材料の全往復試験のみ同時に比較できます")
        with (folder / "strip.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if set(audits) != {str(float(k)) for k in meta["penalties"]} or len(rows) != len(c.times) * len(audits):
            raise ValueError("試験倍率または指定姿勢に過不足があります")
        for label, audit in audits.items():
            k = float(label)
            spec = Model(**{p: params[p] for p in ("depth", "width", "length")}, penalty=k)
            seq = [r for r in rows if float(r["penalty"]) == k]
            if spec in output or len(seq) != len(c.times) or accepted(seq) != audit["checks"]["accepted"]:
                raise ValueError("同じ条件の重複、単独検査または姿勢の不一致です")
            for parent, r in zip(controls[1], seq, strict=True):
                aligned(parent, r)
                if any(str(v) != r[key] for key, v in params.items()):
                    raise ValueError("入力条件が記録と一致しません")
            if (
                np.max(values(seq, "solver_error_N")) >= 1e-9
                or np.min(values(seq, "minimum_J")) <= 0
                or not np.allclose(values(seq, "area_mm2"), values(seq, "grouped_area_mm2"), atol=1e-12, rtol=1e-12)
                or not np.allclose(values(seq, "load_N"), values(seq, "grouped_load_N"), atol=1e-12, rtol=1e-12)
            ):
                raise ValueError("局所立体の釣り合い・体積・積分荷重または面積を照合できません")
            output[spec] = seq
    if not conditions or conditions["order"] != c.section_order:
        raise ValueError("同じ次数の区間積分での照合が必要です")
    if conditions["bone_parts"] > 1:
        bone = runpy.run_path(str(Path(__file__).with_name("summarize-pip-bone.py")))
        _, controls_by_shape = bone["read"](reference, bone_controls, include_preload=True)
        shape = (conditions["bone_parts"], conditions["pn"])
        controls = {key[2]: v for key, v in controls_by_shape.items() if key[:2] == shape}
        if not controls or set(controls) != {k[2] for k in prior}:
            raise ValueError("同じ骨形状・倍率の FEBio の局所再現試験が必要です")
    elif bone_controls or conditions["pn"] != 0:
        raise ValueError("原形状の照合には補間形状の指定は不要です")
    return c, controls, output


def control_rows(controls, output):
    for k, seq in sorted(controls.items()):
        spec = Model(1, 1, 1, k)
        if spec not in output:
            raise ValueError("元の格子での再現試験が必要です")
        check = output[spec]
        for key, (floor, group) in window["LIMITS"].items():
            a, b = values(seq, key), values(check, key)
            if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                raise ValueError("再現試験で接触状態が不一致です")
            err = np.linalg.norm(b - a, axis=1) if a.ndim == 2 else abs(a - b)
            pos = np.nanargmax(err)
            x = seq[pos]
            diff = float(err[pos])
            yield dict(
                parent=x["parent"],
                penalty=k,
                xplt_sha256=x["xplt_sha256"],
                quantity=key,
                group=group,
                common_steps=len(seq),
                phase=x["phase"],
                angle_deg=x["angle_deg"],
                max_abs=diff,
                absolute_limit=floor,
                face_changes=sum(s["face_id"] != r["face_id"] for s, r in zip(seq, check, strict=True)),
                ok=accepted(seq) and accepted(check) and diff <= floor,
            )


def time_controls(controls, output, folders, *, batch=None, parent=None, ref=None):
    """比較に限って同じ積算点に揃える。細分・倍率試験は全条件とも元の指定点で比較する。"""
    original = list(control_rows(controls, output))
    if batch is None:
        if parent is not None:
            raise ValueError("仕事の再積分には照合先の一次出力を指定してください")
        return original, [], []
    if ref is None and parent is None:
        raise ValueError("仕事の再積分には親の試験を指定してください")
    timing = runpy.run_path(str(Path(__file__).with_name("check-pip-strip-time.py")))
    if ref is None:
        ref = timing["window"]["read_reference"](parent)
    standard = []
    for folder in folders:
        config = json.loads((folder / "source.json").read_text())
        if all(config["conditions"][k] == 1 for k in ("depth", "width", "length")):
            standard.append((folder, config["penalties"]))
    replayed, audit, steps = output.copy(), [], []
    for k, series in sorted(controls.items()):
        key = Model(1, 1, 1, k)
        matches = [folder for folder, penalties in standard if k in penalties]
        if len(matches) != 1:
            raise ValueError("基準格子の倍率に重複または欠落があります")
        replayed[key], diagnostics, new = timing["simulate"](ref, batch, matches[0], series, output[key], k)
        audit.extend(diagnostics)
        steps.extend(new)
    results = list(control_rows(controls, replayed))
    for before, after in zip(original, results, strict=True):
        after.update(original_max_abs=before["max_abs"], original_ok=before["ok"])
    return results, audit, steps


def measure(c, output):
    for a, b in combinations(sorted(output), 2):
        changes = [k for k, v in asdict(a).items() if getattr(b, k) != v]
        if len(changes) == 1:
            axis = changes[0]
        elif changes == ["width", "length"] and a.width == a.length and b.width == b.length:
            axis = "plane"
        else:
            continue
        x, y = (output[s][c.preload :] for s in (a, b))
        angles = c.angles[c.preload :]
        pivot = angles.argmax()
        changed = sum(
            len(contact_changes(values(x, "load_N")[s], values(y, "load_N")[s], angles[s]))
            for s in (slice(None, pivot + 1), slice(pivot, None))
        )
        result = window["curves"](x, y)
        yield (
            (a, b),
            dict(parent=c.key, axis=axis, inputs_accepted=accepted(x) and accepted(y), changes=changed, curves=result),
        )


def differences(pairs):
    for (a, b), r in pairs.items():
        axis = r["axis"]
        for key, metric in r["curves"].items():
            yield dict(
                parent=r["parent"],
                axis=axis,
                **asdict(a),
                start=a.level(axis),
                end=b.level(axis),
                inputs_accepted=r["inputs_accepted"],
                changes=r["changes"],
                quantity=key,
                **{k: v for k, v in metric.items() if k != "errors"},
            )


def trends(pairs):
    for (a, b), left in pairs.items():
        axis = left["axis"]
        c = b.refine(axis)
        if a.refine(axis) != b or (b, c) not in pairs:
            continue
        right = pairs[b, c]
        for key in left["curves"]:
            result = trend(*[dict(r, curves={key: r["curves"][key]}) for r in (left, right)])
            yield dict(
                parent=left["parent"],
                axis=axis,
                **asdict(a),
                start=a.level(axis),
                end=c.level(axis),
                quantity=key,
                first_relative=left["curves"][key].get("relative"),
                second_relative=right["curves"][key].get("relative"),
                ok=result["ok"] and not (left["changes"] or right["changes"]),
            )


def contributions(x00, x01, x10, x11):
    """幅と長手の細分の両順序を平均。係数・端面運動・骨と腱の初期形状は共通。"""
    return dict(
        width_MPa=((x10 - x00) + (x11 - x01)) / 2,
        length_MPa=((x01 - x00) + (x11 - x10)) / 2,
        interaction_MPa=x11 - x01 - x10 + x00,
    )


def paths(c, output):
    for a in sorted(output):
        if a.width != a.length:
            continue
        for b in sorted(output):
            if b.width <= a.width or b.width != b.length or (b.depth, b.penalty) != (a.depth, a.penalty):
                continue
            keys = (a, replace(a, length=b.length), replace(a, width=b.width), b)
            if not all(k in output for k in keys):
                continue
            tests = [output[k] for k in keys]
            valid = all(accepted(seq) for seq in tests)
            for row in zip(*(x[c.preload :] for x in tests), strict=True):
                values = {
                    name + "_MPa": r["p95_MPa"]
                    for name, r in zip(("base", "longer", "wider", "both"), row, strict=True)
                }
                amounts = {}
                if all(values.values()):
                    parts = contributions(*map(float, values.values()))
                    grouped = contributions(*(float(r["grouped_p95_MPa"]) for r in row))
                    amounts = dict(
                        **parts,
                        **{"grouped_" + k: v for k, v in grouped.items()},
                        **{"binning_" + k: v - grouped[k] for k, v in parts.items()},
                    )
                    if not np.isclose(
                        parts["width_MPa"] + parts["length_MPa"],
                        float(row[-1]["p95_MPa"]) - float(row[0]["p95_MPa"]),
                        atol=1e-12,
                    ):
                        raise ValueError("面圧の差と幅・長手への分解が一致しません")
                yield dict(
                    parent=c.key,
                    depth=a.depth,
                    start=a.width,
                    end=b.width,
                    penalty=a.penalty,
                    inputs_accepted=valid,
                    phase=row[0]["phase"],
                    angle_deg=row[0]["angle_deg"],
                    **values,
                    **amounts,
                )


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(path.name, len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="check-pip-window.py の局所倍率試験の CSV")
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--bone-controls", nargs="+", type=Path, default=(), help="同じ骨分割の平面対照と形状変更後の CSV"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, help="再積分用の親立体の試験フォルダ")
    parser.add_argument(
        "--replay-work", type=Path, help="局所 FEBio 試験の一次出力。追加時刻も解き、仕事を同時刻で照合"
    )
    args = parser.parse_args()
    c, reference, output = read(args.reference, args.folders, bone_controls=args.bone_controls)
    controls, audit, steps = time_controls(reference, output, args.folders, batch=args.replay_work, parent=args.parent)
    if not all(r["ok"] for r in controls):
        raise ValueError("元の区間積分での再現誤差が基準を超えました")
    pairs = dict(measure(c, output))
    args.out.mkdir(parents=True, exist_ok=False)
    write(args.out / "strip-control.csv", controls)
    if audit:
        write(args.out / "strip-work.csv", audit)
    if steps:
        write(args.out / "strip-added.csv", steps)
    write(args.out / "strip-differences.csv", differences(pairs))
    write(args.out / "strip-trends.csv", trends(pairs))
    write(args.out / "strip-paths.csv", paths(c, output))
    write(
        args.out / "strip-trials.csv",
        (
            dict(
                parent=c.key,
                **asdict(key),
                accepted=accepted(seq),
                violations=seq[0]["violations"],
                minimum_J=min(values(seq, "minimum_J")),
                max_gap_mm=max(values(seq, "normal_upper_mm")),
                max_residual_N=max(values(seq, "solver_error_N")),
                work_fraction=seq[0]["peak_work_fraction"],
            )
            for key, seq in sorted(output.items())
        ),
    )


if __name__ == "__main__":
    main()
