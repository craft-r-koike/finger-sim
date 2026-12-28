"""粗い材料区画と細分した最外列の荷重を区別したオフライン表示。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.geometry import bones

HERE = Path(__file__).parent
summary = runpy.run_path(str(HERE / "summarize-pip-rim.py"))


def unpack(q, xyz, r, key):
    """幅方向の結果を長手全域で合計する。断面形状は P95 を担う要素の長手中央。"""
    A, load = q[..., 0], q[..., 1]
    j, i = int(r["p95_row"]), int(r["column"])
    if (
        j >= len(q)
        or j < 0
        or i >= q.shape[1]
        or i < 0
        or xyz.shape != (len(q) + 1, q.shape[1] + 1, 3)
        or not np.isclose(load[j, i] / A[j, i], float(r["p95_MPa"]), rtol=1e-10, atol=1e-12)
    ):
        raise ValueError("圧力順位面が一致しません")
    section = (xyz[:, i] + xyz[:, i + 1]) * 0.5
    widths = np.linalg.norm(np.diff(section, axis=0), axis=1)
    if np.any(widths <= 0):
        raise ValueError("要素の幅が正でなければなりません")
    size = len(q)
    # 断面を構成する各行の荷重を長手全域で積分。全体と最外列の総和を独立に確認する。
    rows = load.sum(1)
    if not (
        np.isclose(rows.sum(), float(r["load_N"]), rtol=1e-10, atol=1e-12)
        and np.isclose(rows[[0, -1]].sum(), float(r["outer_load_N"]), rtol=1e-10, atol=1e-12)
        and size == 2 * key.rim + 10 * key.center
    ):
        raise ValueError("幅方向分割と荷重が一致しません")
    z = {
        name: float(r[name])
        for name in (
            "p95_MPa",
            "grouped_p95_MPa",
            "area_mm2",
            "effective_area_mm2",
            "load_N",
            "normal_upper_mm",
            "outer_load_fraction",
            "outer_area_fraction",
            "parent_outer_fraction",
            "minimum_J",
            "solver_error_N",
            "p95_ref_width_mm",
            "rim_width_ref_mm",
        )
    }
    return dict(
        step=int(r["step"]),
        angle=float(r["angle_deg"]),
        phase=r["phase"],
        trial=r["trial"],
        height=key.lift_mm,
        uniform=key.uniform_lift,
        analytic=key.analytic_lift,
        length=key.length,
        depth=key.depth,
        parts=key.bone_parts,
        blend=key.bone_blend,
        method=key.method,
        rim=key.rim,
        center=key.center,
        start=("coarse" if key.coarse_start else "penalty" if key.warm_start else "original"),
        row=j,
        col=i,
        rows=size,
        force=rows.tolist(),
        widths=widths.tolist(),
        open=float(r["loaded_open_fraction"]) if key.method == "weighted" else None,
        **z,
    )


def section(bone, pos, q, row, col):
    """P95 面の長手中央を通る物質線。鉛直方向の骨までの距離と主面の平均圧力を分ける。"""
    if pos.shape != (q.shape[0] + 1, q.shape[1] + 1, 3) or not 0 <= col < q.shape[1] or not 0 <= row < len(q):
        raise ValueError("幅の標点と主面の数が不一致です")
    line = 0.5 * (pos[:, col] + pos[:, col + 1])
    if not np.isfinite(line).all():
        raise ValueError("断面の標点が不正です")
    # 変形後の双一次面を長手中央で横切り、横 0.01 mm 程度を上限として標本化。
    n = np.maximum(2, np.ceil(np.linalg.norm(np.diff(line, axis=0), axis=1) / 0.01).astype(int))
    t = np.concatenate([*(i + np.arange(k) / k for i, k in enumerate(n)), [len(q)]])
    xyz = np.stack([np.interp(t, np.arange(len(line)), v) for v in line.T], axis=-1)
    z = np.concatenate(
        [
            bone.surface(*chunk[:, :2].T, dorsal=True, allow_missing=True)
            for chunk in np.array_split(xyz, 1 + len(t) // 128)
        ]
    )
    # 骨の投影から外れた箇所をゼロで埋めない。
    a, f = q[:, col, :2].T
    if not (np.isfinite(q).all() and (a >= 0).all() and (f >= 0).all() and a[row] > 0 and not f[a == 0].any()):
        raise ValueError("P95 断面の荷重・接触面積が不正です")
    return dict(
        width=line[:, 1].tolist(),
        trace=[
            [int(i), round(y, 8), round(v, 8), round(h, 8) if np.isfinite(h) else None]
            for i, y, v, h in zip(np.floor(t), xyz[:, 1], xyz[:, 2], z, strict=True)
        ],
        pressure=[float(force / area) if area > 0 else None for area, force in zip(a, f, strict=True)],
    )


def load_cases(parent, sources):
    ref = summary["window"]["read_reference"](parent)
    records, seen = [], set()
    targets = {(1, 0.0): bones()[0]}
    for path in sources:
        X = np.load(path / "reference.npy", allow_pickle=False)[0]
        for key, seq in summary["read"](ref, path):
            if (
                key.order != 4
                or key.center not in (1, key.rim)
                or key.coefficient != (200 if key.method == "weighted" else 1)
            ):
                raise ValueError("主試験の外縁と全幅の対照だけを指定してください")
            target = key.bone_parts, key.bone_blend
            if target not in targets:
                targets[target] = summary["rim"]["control"](*target).bone
            pos = np.load(path / f"positions-{key.method}.npy", mmap_mode="r", allow_pickle=False)
            for index, r in enumerate(seq):
                if r["complete"] or r["phase"] != "flexion" or not r["p95_MPa"]:
                    raise ValueError("屈曲時の接触姿勢を抜き出した診断に限ります")
                k = (
                    key.method,
                    key.rim,
                    key.center,
                    key.lift_mm,
                    key.uniform_lift,
                    key.analytic_lift,
                    key.length,
                    key.depth,
                    key.bone_parts,
                    key.bone_blend,
                    r["step"],
                )
                if k in seen:
                    raise ValueError("一組の条件に一つの初期化方法を指定してください")
                seen.add(k)
                with np.load(path / f"{key.method}-{r['step']}.npz", allow_pickle=False) as v:
                    q = v["pressure"].reshape(X.shape[0] - 1, X.shape[1] - 1, 5)
                    entry = unpack(q, X, r, key)
                    entry["section"] = section(targets[target], pos[index, 0], q, entry["row"], entry["col"])
                    records.append(entry)
    if not records:
        raise ValueError("比較する記録がありません")
    return dict(source=ref.source, cases=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    data = load_cases(args.parent, args.folders)
    folder = HERE / "pip-diagnostics"
    css = "\n".join((folder / name).read_text() for name in ("sites.css", "rim.css"))
    page = (folder / "rim.html").read_text().replace("__CSS__", css).replace("__JS__", (folder / "rim.js").read_text())
    with args.out.open("x") as f:
        f.write(
            page.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c"))
        )
    print(args.out, len(data["cases"]), args.out.stat().st_size)


if __name__ == "__main__":
    main()
