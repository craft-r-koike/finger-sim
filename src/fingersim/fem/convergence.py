"""F09 の荷重と形状を保ち、離散化、ペナルティ倍率、立体参照解を比較する。"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import jobs

# 設計時の許容値。面圧と接触面積は力の積分量と分けて報告する。
TRANSFER = {
    "deep_distal_x_N": (0.03, 0.001),
    "deep_axial_MPa": (0.05, 0.001),
    "tendons_normal_N": (0.05, 0.001),
    "pulley_normal_N": (0.05, 0.001),
    "tendons_Tx_N": (0.05, 0.001),
    "pulley_Tx_N": (0.05, 0.001),
    "tendons_shear_N": (0.05, 0.001),
    "pulley_shear_N": (0.05, 0.001),
    "tendons_slip_path_mm": (0.05, 0.001),
    "pulley_slip_path_mm": (0.05, 0.001),
    "sheath_mid_strain": (0.05, 0.0001),
    "sheath_axial_MPa": (0.05, 0.001),
    "friction_loss_N_mm": (0.05, 0.00001),
}
LOCAL = {f"{pair}_{kind}": (0.05, 0.0) for pair in ("tendons", "pulley") for kind in ("area_mm2", "active_p95_MPa")}


def difference(a, b, rel, absolute):
    """時刻ごとに 0 除算しない。非接触時の圧力は未定義として除く。"""
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.shape != y.shape:
        raise ValueError("異なる保存時刻数")
    valid = np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        return {"ok": False, "reason": "両方が接触した時刻なし"}
    error = np.abs(x[valid] - y[valid])
    reference = float(np.max(np.abs(y[valid])))
    maximum = float(error.max())
    bound = max(rel * reference, absolute)
    return dict(
        ok=maximum <= bound,
        max_abs=maximum,
        ref_max=reference,
        tolerance=bound,
        relative_to_peak=maximum / reference if reference else None,
        rms=float(np.sqrt(np.mean(error**2))),
        samples=int(valid.sum()),
        unmatched=int((np.isfinite(x) ^ np.isfinite(y)).sum()),
    )


def compare_trials(old, new, kind):
    a, b = old.deck.case, new.deck.case
    skip = {
        "mesh": {"level"},
        "time": {"dt", "steps"},
        "penalty": {"contact_scale"},
        "primary": {"pulley_primary"},
        "thickness": {"solid_layers", "sheath_layers"},
        "shell-vs-solid": {"solid_layers"},
        "shell-vs-mixed": {"sheath_layers"},
        "mixed-vs-solid": {"solid_layers", "sheath_layers"},
    }[kind]

    def fixed(c):
        return {key: value for key, value in asdict(c).items() if key not in skip}

    if fixed(a) != fixed(b) or old.row["input_sha256"] == new.row["input_sha256"]:
        raise ValueError("比較する一項目だけを変更してください")
    for field in ("contact_patch_sha256", "binary_sha256", "libraries"):
        if old.row.get(field) != new.row.get(field):
            raise ValueError(f"ソルバの構成が異なります {field}")
    if old.row["threads"] != new.row["threads"]:
        raise ValueError("比較のスレッド数を揃えてください")
    step = b.steps // a.steps
    if step < 1 or b.steps % a.steps or not np.allclose(a.times, b.times[::step], rtol=0, atol=1e-12):
        raise ValueError("保存時刻が対応しません。等しい時間を整数倍に細分してください")
    result = dict(coarse=old.row["input_sha256"], fine=new.row["input_sha256"])
    if kind == "thickness" or "-vs-" in kind:
        if kind == "thickness" and (
            a.representation != b.representation
            or (a.solid_layers or a.sheath_layers) >= (b.solid_layers or b.sheath_layers)
        ):
            raise ValueError("厚さ方向だけを細分してください")
        if "-vs-" in kind and kind != f"{a.representation}-vs-{b.representation}":
            raise ValueError("立体参照解とシェルの比較条件が不正です")
        if kind == "mixed-vs-solid" and a.sheath_layers != b.solid_layers:
            raise ValueError("比較する腱鞘の立体分割数をそろえてください")
        mass = {}
        for part in ("deep", "superficial", "sheath"):
            key = part + "_mass_mg"
            x, y = old.row["metrics"][key], new.row["metrics"][key]
            if not np.isclose(x, y, rtol=1e-3, atol=0):
                raise ValueError(f"{part} の質量が一致しません")
            mass[part] = [x, y]
        result["mass_mg"] = mass
    transfer = TRANSFER if a.contact_fields >= 2 else {k: v for k, v in TRANSFER.items() if "slip_path" not in k}
    for label, limits in (("transfer", transfer), ("distribution", LOCAL)):
        checks = {k: difference(old.series[k], new.series[k][::step], *tol) for k, tol in limits.items()}
        result[label] = dict(ok=all(x["ok"] for x in checks.values()), checks=checks)
    # 実寸の変化と圧力ピークは判定用の代表値と併記する。
    result["additional"] = {
        k: difference(old.series[k], new.series[k][::step], 0.05, 0.0)
        for k in (
            "sheath_lift_mm",
            "sheath_extension_mm",
            "tendons_max_face_pressure_MPa",
            "pulley_max_face_pressure_MPa",
        )
    }
    for prefix in ("tendons", "pulley"):
        for suffix, rel, floor in (("gp_peak_MPa", 0.05, 0), ("load_center_dx_mm", 0, 0.1)):
            key = f"{prefix}_{suffix}"
            if key in old.series and key in new.series:
                result["additional"][key] = difference(old.series[key], new.series[key][::step], rel, floor)
    return result


def assess(directories: list[Path], output: Path):
    if output.exists():
        raise FileExistsError("出力には新しいファイル名を指定してください")
    trials = []
    for root in directories:
        for job, c, meta in jobs.batches(root):
            if c.test != "F09" or c.variant != "pull":
                continue
            trial = jobs.read_trial(job, c, meta)
            if trial.row["status"] != "completed":
                raise ValueError(f"不合格の入力です {job}")
            trial.fields = None
            trials.append(trial)
    if len(trials) < 2:
        raise ValueError("F09-pull の解が二つ以上必要です")
    order = ("shell", "mixed", "solid")
    forms = sorted({t.deck.case.representation for t in trials}, key=order.index)
    if len(forms) > 1:
        if len(trials) != 2:
            raise ValueError("異なる要素の比較は各一条件を指定します。厚さの収束試験は同じ構成だけで行います")
        kind, key = "-vs-".join(forms), "representation"
    elif len({t.deck.case.level for t in trials}) > 1:
        kind, key = "mesh", "level"
    elif len({t.deck.case.solid_layers or t.deck.case.sheath_layers for t in trials}) > 1:
        kind, key = "thickness", ("solid_layers" if forms == ["solid"] else "sheath_layers")
    elif len({t.deck.case.contact_scale for t in trials}) > 1:
        kind, key = "penalty", "contact_scale"
    elif len({t.deck.case.pulley_primary for t in trials}) > 1:
        kind, key = "primary", "pulley_primary"
    else:
        kind, key = "time", "steps"
    trials.sort(
        key=lambda q: order.index(q.deck.case.representation) if key == "representation" else getattr(q.deck.case, key)
    )
    pairs = [compare_trials(a, b, kind) for a, b in zip(trials, trials[1:], strict=False)]
    solver = {k: trials[0].row[k] for k in ("contact_patch_sha256", "binary_sha256", "libraries", "threads")}
    summary = {"comparison": kind, "solver": solver, "intervals": pairs, "cases": [asdict(t.deck.case) for t in trials]}
    for label in ("transfer", "distribution"):
        # 最終二段階は必ず許容値内。前段階がある場合、誤差が縮むか両方が許容値内であること。
        latest = pairs[-1][label]
        ok = latest["ok"]
        if len(pairs) > 1:
            before = pairs[-2][label]["checks"]
            for k, x in latest["checks"].items():
                if not before[k]["ok"]:
                    ok = ok and "max_abs" in before[k] and x["max_abs"] < before[k]["max_abs"]
        summary[label + "_ok"] = ok
        print(label, "PASS" if ok else "FAIL")
    jobs.save(output, summary)
    return summary["transfer_ok"] and summary["distribution_ok"]
