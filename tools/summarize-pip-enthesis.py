"""付着部で全体と局所を照合し、切断面運動と支持層の材料分布の影響を分解。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from itertools import combinations
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.model import PipCase
from fingersim.fem.pip.study import plan

here = Path(__file__).parent
api = runpy.run_path(str(here / "check-pip-enthesis.py"))
checks = runpy.run_path(str(here / "summarize-pip-bond-refinement.py"))
decompose = runpy.run_path(str(here / "summarize-pip-junction.py"))["decompose"]
write = checks["write"]
QUANTITIES = {
    "site_force_x_N": "tendon_force_x_N",
    "site_force_z_N": "tendon_force_z_N",
    "site_moment_y_N_mm": "tendon_moment_y_N_mm",
    "site_quarter_z_N": "tendon_quarter_z_N",
    "central_min_lower_J": "central_full_lower_J",
    "rim_min_J": "rim_min_J",
    "rim_max_shear_MPa": "rim_max_shear_MPa",
    "rim_max_axial_MPa": "rim_max_axial_MPa",
    "support_min_J": "support_min_J",
    "support_max_W_MPa": "support_max_W_MPa",
    "bond_min_lower_J": "support_full_lower_J",
    "support_energy_N_mm": "energy_N_mm",
    "trace_rms_MPa": "trace_rms_MPa",
    "p2_load_N": "p2_tail_load_N",
    "p2_area_mm2": "p2_tail_area_mm2",
    "p2_p95_MPa": "p2_tail_p95_MPa",
}


def suite(wall, compression, distortion=False):
    if distortion:
        return "distortion"
    return "compression" if compression else "recess" if wall else "enthesis"


def registration(c, *, wall=False, compression=False, distortion=False):
    kind = c.support_profile, c.support_grade
    if distortion:
        if wall or compression or c not in plan("distortion").values():
            raise ValueError("等容係数の試験群にない条件です")
        kind += (float(c.support_recess), float(c.support_compression), float(c.support_distortion))
    elif c.support_distortion:
        raise ValueError("等容係数を変えた条件には --distortion を指定してください")
    elif compression:
        if wall or c not in plan("compression").values():
            raise ValueError("体積圧縮の試験群にない条件です")
        kind += (float(c.support_recess), float(c.support_compression))
    elif c.support_compression:
        raise ValueError("圧縮則を変えた条件の集計には --compression を指定してください")
    elif wall:
        if c not in plan("recess").values():
            raise ValueError("近位壁の試験群にない条件です")
        kind += (float(c.support_recess),)
    elif c.support_recess:
        raise ValueError("近位壁の形状を含めて集計するには --recess を指定してください")
    return (c.layers, c.support_layers), kind


def read_table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_global(path):
    source, _ = api["read"](path)
    c, _, meta, rows = source[:4]
    parent = meta["parent"]
    material = next(r for r in read_table(path / "materials.csv") if r["tissue"] == "interface")
    recorded = read_table(path / "enthesis.csv")
    peak = max(rows, key=lambda r: float(r["angle_deg"]))
    info = dict(
        id=c.key,
        source_sha256=worker.digest(path / "source.json"),
        xplt=parent["xplt_sha256"],
        layers=c.layers,
        support=c.support_layers,
        profile=c.support_profile,
        grade=c.support_grade,
        poses=len(recorded),
        prescribed=len(rows),
        max_abs_stress_MPa=float(material["max_abs_stress_MPa"]),
        max_abs_energy_N_mm=float(material["max_abs_energy_N_mm"]),
        contact_steps=sum(float(r["p2_tail_load_N"]) > 0 for r in recorded),
    )
    for key in (
        "work_error_ratio",
        "tendon_work_error_ratio",
        "rigid_error_mm",
        "base_residual_N",
        "junction_residual_N",
        "force_error_N",
        "moment_error_N_mm",
        "support_max_W_MPa",
        "rim_max_shear_MPa",
        "trace_rms_MPa",
        "p2_tail_load_N",
        "p2_tail_area_mm2",
        "p2_tail_p95_MPa",
    ):
        info["max_" + key] = max((float(r[key]) for r in recorded if r[key]), default=None)
    for key in ("central_full_lower_J", "rim_full_lower_J", "support_full_lower_J", "support_min_J"):
        info["min_" + key] = min(float(r[key]) for r in recorded)
    for key in (
        *QUANTITIES.values(),
        "rim_full_lower_J",
        "trace_normal_MPa",
        "trace_shear_MPa",
        "support_full_across",
        "support_full_depth",
        "support_full_from_rim",
        "rim_jump_fraction",
        "max_mount_motion_mm",
    ):
        info["peak_" + key] = float(peak[key]) if peak[key] else None
    if not np.isfinite([q for q in info.values() if isinstance(q, (float, int))]).all():
        raise ValueError("全体解の検査に非有限値があります")
    return c, info, rows


def verify_local(path, references):
    meta = json.loads((path / "source.json").read_text())
    raw = meta.pop("hashes")
    if raw != {k: worker.digest(path / k) for k in ("responses.csv", "positions.npy")}:
        raise ValueError(f"局所解の保存結果が壊れています {path}")
    parent = references[meta["parent"]]
    if worker.digest(parent / "source.json") != meta["parent_sha256"]:
        raise ValueError("全体解と切断面の出所が異なります")
    pos = np.load(path / "positions.npy", mmap_mode="r", allow_pickle=False)
    report, rows = api["run"](
        parent,
        None,
        meta["selected"],
        meta["poses"],
        saved=pos,
        recess=meta.get("selected_recess"),
        compression=meta.get("selected_compression"),
        distortion=meta.get("selected_distortion"),
        continue_cuts=meta.get("continue_cuts", False),
    )
    if json.loads(json.dumps(report)) != meta:
        raise ValueError(f"切断条件または棄却理由の不一致 {path}")
    for row, stored in zip(rows, read_table(path / "responses.csv"), strict=True):
        for key, value in row.items():
            if key in ("solve_s", "iterations"):
                continue
            if key not in stored or not checks["check_value"](value, stored[key]):
                raise ValueError(f"応答の再構成が不一致 {path} {row['step']} {key} {value} {stored.get(key)}")
        row["solve_s"] = float(stored["solve_s"])
        row["iterations"] = int(stored["iterations"])
    c = PipCase(**json.loads((parent / "source.json").read_text())["case"])
    base = dict(
        trial=path.name,
        parent=c.key,
        layers=c.layers,
        support=c.support_layers,
        parent_profile=c.support_profile,
        parent_grade=c.support_grade,
        profile=meta["selected"][0],
        grade=meta["selected"][1],
        matched=meta["matched"],
        **(
            {"continue_cuts": meta.get("continue_cuts", False), "previous_points": len(meta.get("previous_starts", []))}
            if "selected_recess" in meta
            else {}
        ),
        **(
            {"parent_recess": c.support_recess, "recess": meta.get("selected_recess", c.support_recess)}
            if c.support_recess or "selected_recess" in meta
            else {}
        ),
        **(
            {
                "parent_compression": c.support_compression,
                "compression": meta.get("selected_compression", c.support_compression),
            }
            if c.support_compression or "selected_compression" in meta
            else {}
        ),
        **(
            {
                "parent_distortion": c.support_distortion,
                "distortion": meta.get("selected_distortion", c.support_distortion),
            }
            if c.support_distortion or "selected_distortion" in meta
            else {}
        ),
        full_cycle=not meta["poses"],
        p2_order=c.section_order,
        accepted=not meta["violations"],
        violations=" ".join(meta["violations"]),
        positions_sha256=raw["positions.npy"],
        responses_sha256=raw["responses.csv"],
    )
    result = checks["summarize"](base, rows)
    for k in rows[0]:
        if k.startswith(
            ("p2_face_error_", "p2_total_error_", "site_total_error_", "bone_total_error_", "ref_error_")
        ) or k in (
            "coincident_motion_mm",
            "p2_p95_error_MPa",
            "site_node_error_N",
            "bone_node_error_N",
            "p2_active_changes",
        ):
            result["max_" + k] = max((r[k] for r in rows if r.get(k) is not None), default=None)
    return c, result, rows


def differences(grid, controls):
    """登録済みの 4 組が揃うところだけ。接触が揃わない時刻の P95 にゼロを補わない。"""
    for (size, a), (_, b) in ((u, v) for u, v in combinations(sorted(controls), 2) if u[0] == v[0]):
        wall, hardening = len(a) >= 3, len(a) >= 4
        if wall and a[:-1] != b[:-1]:
            continue
        keys = [(size, i, j) for i in (a, b) for j in (a, b)]
        if any(k not in grid for k in keys):
            continue
        local = [grid[k] for k in keys]
        if not all(r[0]["accepted"] for r in local):
            continue
        base = [controls[size, m] for m in (a, b)]
        table = [{r["step"]: r for r in rows if r["phase"] != "preload"} for _, rows in local]
        steps = sorted(set.intersection(*(set(t) for t in table)))
        if not steps:
            raise ValueError("共通の屈伸姿勢がありません")
        for i in steps:
            samples = [t[i] for t in table] + [g[i] for g in base]
            if len({(r["phase"], float(r["angle_deg"])) for r in samples}) != 1:
                raise ValueError("同一姿勢で比較できません")
        for q, target in QUANTITIES.items():
            valid = [
                i
                for i in steps
                if all(t[i].get(q) is not None for t in table) and all(g[i][target] not in (None, "") for g in base)
            ]
            if not valid:
                continue
            aa, ab, ba, bb = [np.array([t[i][q] for i in valid], float) for t in table]
            before, after = [np.array([g[i][target] for i in valid], float) for g in base]
            if not np.isfinite([aa, ab, ba, bb, before, after]).all():
                raise ValueError("材料、切断面運動の交換試験に非有限値があります")
            change = after - before
            material, motion, interaction = decompose(aa, ab, ba, bb)
            remainder = (after - bb) - (before - aa)
            if not np.allclose(material + motion + remainder, change, atol=1e-11, rtol=0):
                raise ValueError("材料・運動・再現誤差への分解が一致しません")
            marks = {
                "max_change": int(np.argmax(abs(change))),
                "max_angle": int(np.argmax([table[0][i]["angle_deg"] for i in valid])),
            }
            for mark, j in marks.items():
                i = valid[j]
                yield dict(
                    layers=size[0],
                    support=size[1],
                    before_profile=a[0],
                    before_grade=a[1],
                    after_profile=b[0],
                    after_grade=b[1],
                    **({"before_recess": a[2], "after_recess": b[2]} if wall else {}),
                    **({"before_compression": a[3], "after_compression": b[3]} if hardening else {}),
                    **({"before_distortion": a[4], "after_distortion": b[4]} if len(a) == 5 else {}),
                    metric=q,
                    sample=mark,
                    shared=len(steps),
                    compared=len(valid),
                    step=i,
                    phase=table[0][i]["phase"],
                    angle_deg=table[0][i]["angle_deg"],
                    before=before[j],
                    after=after[j],
                    change=change[j],
                    aa=aa[j],
                    ab=ab[j],
                    ba=ba[j],
                    bb=bb[j],
                    local=material[j],
                    motion=motion[j],
                    interaction=interaction[j],
                    reproduction=remainder[j],
                    max_motion=abs(motion).max(),
                    max_local=abs(material).max(),
                    max_reproduction=abs(remainder).max(),
                )


def require_matrix(grid, size, *, wall=False, compression=False, distortion=False):
    variants = {
        registration(c, wall=wall, compression=compression, distortion=distortion)[1]
        for c in plan(suite(wall, compression, distortion)).values()
        if registration(c, wall=wall, compression=compression, distortion=distortion)[0] == size
    }
    if not variants or any(
        (size, a, b) not in grid or not grid[size, a, b][0]["full_cycle"]
        for a in variants
        for b in variants
        if not (wall or compression or distortion) or a[:-1] == b[:-1]
    ):
        raise ValueError("付着層の各分布を入れ替えた全往復が揃っていません")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--distortion", action="store_true", help="圧縮則を固定し、等容係数と親の運動の効果を分ける")
    mode.add_argument("--compression", action="store_true", help="壁形状と弾性率分布を固定し、圧縮則と親の運動を分ける")
    mode.add_argument("--recess", action="store_true", help="材料を固定し、近位壁の後退量と親の運動を分ける")
    p.add_argument("--parents", type=Path, nargs="+", required=True)
    p.add_argument("--replay", type=Path, nargs="*", default=[])
    p.add_argument("--complete", action="store_true", help="全登録の全体解と同条件の局所往復を要求")
    p.add_argument(
        "--matrix",
        action="append",
        nargs=2,
        type=int,
        metavar=("T", "B"),
        help="中央索 T 層・支持 B 層で全材料の相互交換を要求",
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    mode_name = suite(a.recess, a.compression, a.distortion)
    hard = a.compression or a.distortion
    controls, refs, grid = {}, {}, {}
    whole, local, history = [], [], []
    for path in a.parents:
        c, info, data = verify_global(path)
        key = registration(c, wall=a.recess, compression=a.compression, distortion=a.distortion)
        if a.recess or hard:
            info["recess"] = c.support_recess
        if hard:
            info["compression"] = c.support_compression
        if a.distortion:
            info["distortion"] = c.support_distortion
        if c.key in refs or key in controls:
            raise ValueError("重複した全体条件")
        controls[key] = data
        refs[c.key] = path
        whole.append(info)
    for path in a.replay:
        c, info, data = verify_local(path, refs)
        kind = info["profile"], info["grade"]
        size, original = registration(c, wall=a.recess, compression=a.compression, distortion=a.distortion)
        if not a.distortion and "distortion" in info:
            raise ValueError("等容係数の比較は --distortion で集計してください")
        if not hard and "compression" in info:
            raise ValueError("圧縮則の比較は --compression で集計してください")
        if a.recess or hard:
            if kind != original[:2]:
                raise ValueError("壁の交換に異なる材料が混じっています")
            info.setdefault("recess", c.support_recess)
            info.setdefault("parent_recess", c.support_recess)
            kind += (float(info["recess"]),)
            if hard:
                if info["recess"] != c.support_recess:
                    raise ValueError("圧縮則を替えるときに形状が変わっています")
                info.setdefault("compression", c.support_compression)
                info.setdefault("parent_compression", c.support_compression)
                kind += (float(info["compression"]),)
            if a.distortion:
                if info["compression"] != c.support_compression:
                    raise ValueError("等容係数を替えるときに圧縮則が変わっています")
                info.setdefault("distortion", c.support_distortion)
                info.setdefault("parent_distortion", c.support_distortion)
                kind += (float(info["distortion"]),)
            if (size, kind) not in controls:
                raise ValueError("交換先の形状の全体解がありません")
        elif "recess" in info:
            raise ValueError("形状交換の結果は --recess で集計してください")
        idx = size, original, kind
        if idx in grid:
            raise ValueError("重複した局所条件")
        grid[idx] = (info, data)
        local.append(info)
        for r in data:
            history.append(
                {
                    "trial": path.name,
                    **({"recess": kind[2], "parent_recess": original[2]} if a.recess or hard else {}),
                    **({"compression": kind[3], "parent_compression": original[3]} if hard else {}),
                    **({"distortion": kind[4], "parent_distortion": original[4]} if a.distortion else {}),
                    **r,
                }
            )
        print(len(local), path.name, len(data), info["violations"] or "ok", flush=True)
    if a.complete:
        expected = {c.key for c in plan(mode_name).values()}
        if set(refs) != expected or {r["parent"] for r in local if r["matched"] and r["full_cycle"]} != expected:
            raise ValueError("全体解または同条件の局所解の欠落")
    for size in a.matrix or ():
        require_matrix(grid, tuple(size), wall=a.recess, compression=a.compression, distortion=a.distortion)
    crossed = list(differences(grid, controls))
    a.out.mkdir(parents=True)
    for name, rows in (("global", whole), ("replays", local), ("exchanges", crossed), ("responses", history)):
        if rows:
            write(a.out / (mode_name + "-" + name + ".csv"), rows)
    bad = sum(not r["accepted"] for r in local)
    print(len(whole), "whole", len(local), "local", len(history), "steps", len(crossed), "contrasts", bad, "rejected")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
