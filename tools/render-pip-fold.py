"""付着縁の同じ幅位置で、片側条件の前後の断面・体積比・モーメントを比較する。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import fold_bounds

here = Path(__file__).parent
api = runpy.run_path(str(here / "check-pip-fold.py"))
assets = here / "pip-diagnostics"


def pack(x, tick):
    v = np.rint(x / tick)
    if not np.isfinite(v).all() or abs(v).max() > 2**31 - 1:
        raise ValueError("表示用の座標範囲を超えています")
    return base64.b64encode(gzip.compress(v.astype("<i4").tobytes(), compresslevel=5, mtime=0)).decode("ascii")


def sections(grid, mount, x, y, n=6):
    """描画用に共有辺の近傍を両側同じ範囲に限定。判定には元の倍精度位置を使う。"""
    rim = grid.shape[2] - mount.shape[2]
    if not (n <= rim and n < mount.shape[2] and np.array_equal(grid[0, :, rim:], mount[-1])):
        raise ValueError("共有辺の節点が一致しません")
    if x.shape != y.shape or x.shape[-1] != 3:
        raise ValueError("比較する節点位置が一致しません")
    t = grid[:, :, rim - n : rim + n + 1]
    s = mount[:, :, : n + 1]
    ids = np.r_[t.ravel(), s.ravel()]
    tick = 1e-7
    return dict(
        tendon=list(t.shape),
        support=list(s.shape),
        tick=tick,
        before=pack(x[:, ids], tick),
        change=pack(y[:, ids] - x[:, ids], tick),
    )


def checked(cycle, folder):
    rows = [r for r in api["read"](cycle / "fold-trials.csv") if r["trial"] == folder.name]
    if len(rows) != 1 or rows[0]["accepted"] != "True" or rows[0]["full_cycle"] != "True":
        raise ValueError("区画内の検査まで通った全往復を一つ指定してください")
    trial = rows[0]
    if any(worker.digest(folder / (k + ".npy")) != trial[k + "_sha256"] for k in ("positions", "multipliers")):
        raise ValueError("照合後に節点位置または乗数が変わっています")
    history = [r for r in api["read"](cycle / "fold-history.csv") if r["trial"] == folder.name]
    raw = api["read"](folder / "responses.csv")
    for i, (a, r) in enumerate(zip(raw, history, strict=True)):
        if (
            any(r.get(k, "") != v for k, v in a.items() if k not in ("violations",))
            or int(r["step"]) != i
            or r["violations"]
        ):
            raise ValueError(f"保存姿勢と再検査が一致しません {i}")
    return history


def measures(model, x, y, case, history):
    info = []
    for i, r in enumerate(history):
        old = fold_bounds.inspect(x[i], model.grid, model.mount, 2)
        new = fold_bounds.inspect(y[i], model.grid, model.mount, 2)
        if any(
            v.status != "within" or not np.isclose(float(r[k + "_bound_upper_mm"]), v.upper_mm, rtol=0, atol=1e-12)
            for k, v in new.items()
        ):
            raise ValueError("区画内での重なりの上限が一致しません")
        if i < case.preload:
            continue
        values = {
            k: float(r[k])
            for k in (
                "step",
                "time",
                "angle_deg",
                "before_mutual_mm",
                "mutual_mm",
                "before_bond_min_lower_J",
                "bond_min_lower_J",
                "before_rim_max_shear_MPa",
                "rim_max_shear_MPa",
                "p2_load_N",
                "before_p2_load_N",
                "active_constraints",
                "angular_constraints",
                "wall_total_N",
                "rim_moment_N_mm",
                "max_shift_mm",
                "residual_N",
                "junction_force_error_N",
                "including_wall_work_fraction",
                "bond_across",
                "bond_depth",
            )
        }
        values["branch"] = "屈曲" if i <= int(np.argmax([float(q["angle_deg"]) for q in history])) else "伸展"
        for name, group in (("before", old), ("after", new)):
            for key, b in group.items():
                values[f"{name}_{key}_lower_nm"] = b.lower_mm * 1e6
                values[f"{name}_{key}_upper_nm"] = b.upper_mm * 1e6
                values[f"{name}_{key}_status"] = b.status
        for k in (
            "before_tendon_inside",
            "before_support_inside",
            "before_tendon_recovered",
            "before_support_recovered",
        ):
            values[k] = int(r[k]) if r.get(k) else None
        info.append(values)
    return info


def sensitivity(path, meta):
    if not path:
        return []
    trials = api["read"](path / "fold-trials.csv")
    targets = []
    for r in trials:
        if r["contact_mode"] not in ("both", "limit") or r["peak_angle_deg"] != "90.0":
            continue
        if any(
            str(meta[k]) != r[k]
            for k in (
                "parent_fields",
                "width",
                "length",
                "rule",
                "profile",
                "grade",
                "p2_order",
                "layers",
                "support",
                "interior",
                "order",
            )
        ):
            continue
        if float(r["penalty"]) != float(meta["penalty"]):
            continue
        if int(r["contact_layers"]) != meta["conditions"]["layers"] or int(r["contact_columns"]) != 2:
            continue
        targets.append(
            dict(
                mode=r["contact_mode"],
                density=int(r["contact_density"]),
                audit=int(r["contact_audit"]),
                force=float(r["peak_wall_total_N"]) * 1e3,
                torque=abs(float(r["peak_rim_moment_N_mm"])) * 1e6,
                lo=float(r["max_abs_mixed_bound_lower_mm"]) * 1e6,
                hi=float(r["max_abs_mixed_bound_upper_mm"]) * 1e6,
                accepted=r["accepted"] == "True",
                reason=r["violations"],
            )
        )
    view = {}
    for r in targets:
        key = (r["mode"], r["density"])
        if r["audit"] > view.get(key, {}).get("audit", 0):
            view[key] = r
    return [view[k] for k in sorted(view)]


def export(parent, base, folder, cycle, study, out):
    history = checked(cycle, folder)
    meta = json.loads((folder / "source.json").read_text())
    original = json.loads((base / "source.json").read_text())
    source = api["api"]["read"](parent)
    case = source[0]
    if (
        not meta["full_cycle"]
        or meta["conditions"]["mode"] != "limit"
        or meta["conditions"]["columns"] != 2
        or meta["source"] != worker.digest(base / "source.json")
        or meta["parent_fields"] != worker.digest(parent / "fields.npz")
        or meta["parent"] != case.key
        or len(history) != len(case.times)
        or any(worker.digest(folder / k) != v for k, v in meta["hashes"].items())
        or any(worker.digest(base / k) != v for k, v in original["hashes"].items())
    ):
        raise ValueError("付着域の出典または履歴が一致しません")
    options = api["verify"]["model_options"](meta)
    model = api["Contact"](source, **options)
    x, y = [np.load(p / "positions.npy", mmap_mode="r", allow_pickle=False) for p in (base, folder)]
    pose = measures(model, x, y, case, history)
    data = sections(model.grid, model.mount, x[case.preload :], y[case.preload :])
    data.update(poses=pose, variants=sensitivity(study, meta), meta=meta)
    index = (
        (assets / "fold.html")
        .read_text()
        .replace("/*CSS*/", (assets / "fold.css").read_text())
        .replace("/*JS*/", (assets / "fold.js").read_text())
    )
    raw = json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    out.mkdir(parents=True)
    (out / "index.html").write_text(index.replace("/*DATA*/", raw))
    with (out / "fold-poses.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(pose[0]))
        writer.writeheader()
        writer.writerows(pose)
    print(folder.name, len(pose), len(data["variants"]), len(raw))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "base", "folder", "cycle", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--study", type=Path)
    export(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
