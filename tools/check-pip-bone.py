"""同じ CT 頂点で、基節骨の平面細分・三次補間を中央索の局所立体で比較する。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

from fingersim.fem.pip.bone_control import check_intersections, control
from fingersim.fem.pip.surfaces import bone_clearance

window = runpy.run_path(str(Path(__file__).with_name("check-pip-window.py")))


def cases(ref, parts, amount, scales):
    if ref.case.penalty != 1:
        raise ValueError("基準の両端運動が必要です")
    base = window["cases"](ref, ["middle"], [], "uniform", penalties=scales)
    return {name: dict(c, test="bone-control", bone_parts=parts, pn=amount) for name, c in base.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--parts", type=int, required=True, choices=(2, 4, 8))
    parser.add_argument("--pn", type=float, required=True, choices=(0, 0.5, 1))
    parser.add_argument("--penalties", type=int, choices=(2, 4, 8), nargs="*", default=[2, 4, 8])
    parser.add_argument("--collect", type=Path)
    args = parser.parse_args()
    ref = window["read_reference"](args.parent)
    surface = control(args.parts, args.pn)
    audit = dict(
        parts=args.parts,
        pn=args.pn,
        triangles=len(surface.owner),
        max_offset_mm=surface.bound,
        checked_pairs=check_intersections(surface.bone),
    )
    specs = cases(ref, args.parts, args.pn, args.penalties)
    report = args.batch / "geometry.json"
    if args.collect:
        if json.loads(report.read_text()) != audit:
            raise ValueError("骨の対照面が準備時と異なります")
        clearance = list(bone_clearance())
        bound = min(item["lower_bound_mm"] for item in clearance) - surface.bound - 1e-9
        if bound <= 0 or not all(item["separated"] for item in clearance):
            raise ValueError("骨面の非交差を保証できません")
        print(f"全角度での骨の間隔の下限 {bound:.8g} mm")
        window["collect"](ref, args.batch, specs, args.collect)
    else:
        window["prepare"](ref, args.batch, specs)
        with report.open("x") as stream:
            json.dump(audit, stream, indent=2)
    print(audit)


if __name__ == "__main__":
    main()
