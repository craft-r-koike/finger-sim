"""保存された節点位置から残差・面力・体積・仕事・骨接触を再計算する。局所試験は P02 と別表にする。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip.metrics import onset

api = runpy.run_path(str(Path(__file__).with_name("check-pip-bond-refinement.py")))
read = lru_cache(maxsize=2)(api["read"])
DEFAULTS = dict(
    rule="gauss2",
    grade="constant",
    interior=0,
    p2_order=0,
    penalty=1.0,
    recess=0.0,
    compression=0.0,
    distortion=0.0,
    wall_layers=0,
    tip=0,
    tip_depth=0,
    tendon_depth=0,
    contact_split=0,
    wall_depth=0,
    resample_wall=0,
    shape_depth=0,
    matrix_depth=0.0,
    fiber_depth=0.0,
)
MODEL_KEYS = ("width", "length", "profile", "order", *DEFAULTS)
EXTRA = {
    "p2_inside",
    "p2_gap_face",
    "p2_target",
    "p2_gap_u",
    "p2_gap_v",
    "covered_upper_mm",
    "covered_status",
    "support_bone_mm",
    "mutual_mm",
    "intermediate_samples",
    "medial_mm",
}


def write(path, rows):
    with path.open("x", newline="") as f:
        table = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def check_value(value, text):
    if value is None:
        return text == ""
    if isinstance(value, (bool, np.bool_, str)):
        return str(value) == text
    try:
        return bool(np.isclose(value, float(text), rtol=1e-9, atol=1e-10))
    except (TypeError, ValueError):
        return False


def model_options(meta):
    """自由壁と圧縮則の試験前の記録には新しい条件を追加しない。"""
    return {
        k: meta[k]
        for k in MODEL_KEYS
        if k
        not in (
            "recess",
            "compression",
            "distortion",
            "wall_layers",
            "tip",
            "tip_depth",
            "tendon_depth",
            "wall_depth",
            "resample_wall",
            "shape_depth",
            "matrix_depth",
            "fiber_depth",
            "contact_split",
        )
        or k in meta
    }


def verify(folder, parents):
    meta = json.loads((folder / "source.json").read_text())
    hashed = {k: worker.digest(folder / k) for k in ("positions.npy", "responses.csv", "fields.npz")}
    if meta["hashes"] != hashed or meta["parent_fields"] not in parents:
        raise ValueError(f"局所試験のファイルまたは元の立体が一致しません {folder}")
    source = read(parents[meta["parent_fields"]])
    case, c, parent = source[:3]
    base = DEFAULTS | {k: v for k, v in meta.items() if k not in ("hashes", "indices", "violations")}
    options = {k: base[k] for k in MODEL_KEYS}
    indices = meta["indices"]
    full = base["full_cycle"]
    if (
        not indices
        or sorted(set(indices)) != indices
        or indices[-1] >= len(case.times)
        or indices[0] < 0
        or not isinstance(full, bool)
        or (full and indices != list(range(len(case.times))))
        or (not full and indices[0] < case.preload)
        or (c.layers, c.support) != (base["layers"], base["support"])
        or case.key != base["parent"]
        or parent["parent"]["xplt_sha256"] != base["parent_xplt"]
        or parent.get("support_resolution", 8) != base["resolution"]
    ):
        raise ValueError(f"親の条件、格子または姿勢列が異なります {folder}")
    if "tip_path" in meta:
        path = [int(k) for k in meta["tip_path"].split(",")]
        if full or len(indices) != 1 or sorted(set(path)) != path or not 0 <= path[0] <= path[-1] < base["tip"]:
            raise ValueError("反復の初期値に使った細分段階が不正です")
        if "path_parabolic_seed" in meta:
            if meta["path_parabolic_seed"] is not True or "parabolic_seed" in meta:
                raise ValueError("段階的細分の初期値は最初の格子にだけ指定してください")
            coarse = api["Refined"](source, **(options | dict(tip=path[0])))
            _, start = coarse.wall_start(source[5][indices[0]])
            if any(not check_value(v, meta.get("path_" + k)) for k, v in start.items()):
                raise ValueError("最初の格子での初期値と保存された体積比が異なります")
            del coarse
    elif "path_parabolic_seed" in meta:
        raise ValueError("初期値用の細分段階の記録がありません")
    model = api["Refined"](source, **options)
    pos = np.load(folder / "positions.npy", mmap_mode="r", allow_pickle=False)
    with np.load(folder / "fields.npz", allow_pickle=False) as f:
        stored = {k: f[k] for k in f.files}
    with (folder / "responses.csv").open() as f:
        old = list(csv.DictReader(f))
    if (
        len(old) != len(indices)
        or pos.shape != (len(old), *model.X.shape)
        or not np.isfinite(pos).all()
        or base["nodes"] != len(model.X)
        or base["elements"] != model.n
        or not np.array_equal(stored["reference"], model.X)
        or not np.array_equal(stored["grid"], model.grid)
        or not np.array_equal(stored["mount"], model.mount)
    ):
        raise ValueError(f"要素・節点が元の配置または細分に一致しません {folder}")
    rows, fields, forces = [], [], []
    for j, i in enumerate(indices):
        if "parabolic_seed" in meta and (meta["parabolic_seed"] is not True or "tip_path" in meta):
            raise ValueError("壁の初期値設定が不正です")
        r, parts, x, u = model.step(source, i, saved=pos[j], parabolic_seed=meta.get("parabolic_seed", False))
        api["check_geometry"](r, model, x, pos[j - 1] if j and full else None, case, i)
        if not 0 <= float(old[j]["solve_s"]) < np.inf or int(old[j]["iterations"]) < 0:
            raise ValueError("反復回数または計算時間の記録が不正です")
        r.update(solve_s=float(old[j]["solve_s"]), iterations=int(old[j]["iterations"]))
        for name, value in (parts | {"cut_force": u}).items():
            a = stored[name]
            if a.shape != (len(old), *value.shape) or not np.allclose(
                a[j], value, rtol=1e-9, atol=1e-10, equal_nan=True
            ):
                raise ValueError(f"{folder} {j} {name} の分布が一致しません")
        fields.append(parts)
        forces.append(u)
        rows.append(base | r)
    violations = api["check_history"](rows, model, forces, fields, pos, full)
    if set(violations) != set(meta["violations"]):
        raise ValueError(f"棄却条件が変化しました {folder} {violations}")
    for j, (r, prev) in enumerate(zip(rows, old, strict=True)):
        for k, v in r.items():
            if k not in prev and (k in EXTRA or k in DEFAULTS and k not in meta):
                continue
            if not check_value(v, prev.get(k)):
                raise ValueError(f"{folder} 時刻 {j} の {k} が不一致です {v!r} {prev.get(k)!r}")
    # 反転した場合は上下面の面力を未定義に保ち、位置と状態を出力する。
    return base | dict(
        positions_sha256=hashed["positions.npy"],
        responses_sha256=hashed["responses.csv"],
        violations=" ".join(violations),
        accepted=not violations,
    ), rows


def summarize(base, rows):
    loaded = [r for r in rows if r["phase"] != "preload"]
    point = min(loaded, key=lambda r: r["bond_min_lower_J"])
    peak = max(loaded, key=lambda r: r["angle_deg"])
    result = dict(
        **base,
        states=len(rows),
        duration_s=sum(r["solve_s"] for r in rows),
        min_J=point["bond_min_lower_J"],
        min_phase=point["phase"],
        min_angle_deg=point["angle_deg"],
        min_depth=point["bond_depth"],
        min_across=point["bond_across"],
        min_from_rim=point["bond_from_rim"],
    )
    for k in (
        "residual_N",
        "moment_error_N_mm",
        "force_error_N",
        "p2_normal_upper_mm",
        "p2_load_N",
        "p2_resultant_N",
        "p2_p95_MPa",
        "p2_area_mm2",
        "rim_max_shear_MPa",
        "support_max_shear_MPa",
        "support_max_W_MPa",
        "net_work_fraction",
        "peak_work_fraction",
        "trace_rms_MPa",
        "net_work_error_N_mm",
    ):
        result["max_" + k] = max((abs(r[k]) for r in rows if r.get(k) is not None), default=None)
    for k in (
        "p1_clearance_mm",
        "p2_clearance_mm",
        "mutual_mm",
        "support_bone_mm",
        "medial_mm",
        "central_min_lower_J",
        "support_min_J",
        "rim_min_J",
    ):
        result["min_" + k] = min((r[k] for r in rows if r.get(k) is not None), default=None)
    if base["p2_order"]:
        result.update(
            contact_steps=sum(r["p2_load_N"] > 0 for r in loaded),
            above_1mN_steps=sum(r["p2_resultant_N"] > 0.001 for r in loaded),
        )
        if base["full_cycle"]:
            for phase in ("flexion", "extension"):
                rr = [r for r in loaded if r["phase"] == phase or r is peak]
                start = onset([r["angle_deg"] for r in rr], np.array([r["p2_resultant_N"] for r in rr]))
                result[phase + "_onset_first_deg"] = start[0] if start else None
                result[phase + "_onset_second_deg"] = start[1] if start else None
    for k in (
        "p2_load_N",
        "p2_area_mm2",
        "p2_p95_MPa",
        "p2_resultant_N",
        "trace_rms_MPa",
        "trace_shear_MPa",
        "trace_normal_MPa",
        "rim_jump_fraction",
        "central_min_lower_J",
        "rim_min_J",
        "rim_max_shear_MPa",
        "near_mean_axial_MPa",
        "support_min_J",
        "bond_min_lower_J",
        "support_max_W_MPa",
        "support_mean_E_MPa",
        "support_energy_N_mm",
        "site_force_x_N",
        "site_force_z_N",
        "site_moment_y_N_mm",
        "site_quarter_z_N",
        "energy_N_mm",
    ):
        result["peak_" + k] = peak.get(k)
    result["peak_angle_deg"] = peak["angle_deg"]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--parents", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    parents = {}
    for x in a.parents:
        key = worker.digest(x / "fields.npz")
        if key in parents:
            raise ValueError("親の重複です")
        parents[key] = x
    data = []
    trials = []
    seen = set()
    for i, folder in enumerate(a.inputs):
        base, rows = verify(folder, parents)
        key = (
            base["parent_fields"],
            *(base[k] for k in MODEL_KEYS),
            base["full_cycle"],
            tuple(r["step"] for r in rows),
        )
        if key in seen:
            raise ValueError(f"同じ試験が重複しています {folder}")
        seen.add(key)
        label = dict(trial=i, **base)
        trials.append(summarize(label, rows))
        data.extend(label | r for r in rows)
        print(i, folder.name, len(rows), base["violations"] or "ok", flush=True)
    a.out.mkdir(parents=True, exist_ok=False)
    write(a.out / "bond-trials.csv", trials)
    write(a.out / "bond-history.csv", data)
    print(len(trials), "trials", len(data), "states", sum(not t["accepted"] for t in trials), "rejected")


if __name__ == "__main__":
    main()
