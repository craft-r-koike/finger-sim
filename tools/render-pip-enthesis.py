"""単独検査と付着域の検査を通った全体解から、断面・接合面・体積比の比較画面を作る。"""

from __future__ import annotations

import argparse
import base64
import csv
import gzip
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem.pip.pressure import pressure_interval

here = Path(__file__).parent
assets = here / "pip-diagnostics"
api = runpy.run_path(str(here / "summarize-pip-enthesis.py"))
metrics = (
    "rim_max_shear_MPa",
    "rim_max_axial_MPa",
    "rim_min_J",
    "rim_full_lower_J",
    "central_full_lower_J",
    "support_min_J",
    "support_full_lower_J",
    "support_full_upper_J",
    "support_full_depth",
    "support_full_across",
    "support_full_from_rim",
    "support_max_W_MPa",
    "support_max_shear_MPa",
    "support_whole_energy_N_mm",
    "trace_rms_MPa",
    "trace_normal_MPa",
    "trace_shear_MPa",
    "rim_jump_fraction",
    "p2_tail_load_N",
    "p2_tail_area_mm2",
    "p2_tail_p95_MPa",
    "p2_tail_face",
    "tendon_force_x_N",
    "tendon_moment_y_N_mm",
    "max_mount_motion_mm",
    "junction_residual_N",
)
POSITION = 2e-5
FIELD = 1e-4


def encode(a):
    return base64.b64encode(gzip.compress(a, mtime=0, compresslevel=5)).decode("ascii")


def quantize(a, tick, *, signed=False):
    u = np.round(a / tick)
    dtype = "<i2" if signed else "<u2"
    if (
        not np.isfinite(a).all()
        or u.max() > np.iinfo(dtype).max
        or u.min() < np.iinfo(dtype).min
        or np.max(abs(u * tick - a)) > tick * 0.500001
    ):
        raise ValueError("表示用配列の範囲を超えています")
    # 変位は節点ごとに時間差を格納。整数の範囲をまたぐ場合も 16 bit の剰余で可逆。
    u = u.astype(dtype)
    if u.ndim > 1:
        u[1:] = u[1:] - u[:-1]
    return np.ascontiguousarray(u).tobytes()


def checked(a, b):
    if not np.allclose(a, b, atol=1e-10, rtol=1e-10):
        raise ValueError("要素ごとの場と履歴が一致しません")


def read(folder, *, recess=False, compression=False, distortion=False):
    c, summary, all_rows = api["verify_global"](folder)
    api["registration"](c, wall=recess, compression=compression, distortion=distortion)
    if recess or compression or distortion:
        summary["recess"] = c.support_recess
    if compression or distortion:
        summary["compression"] = c.support_compression
    if distortion:
        summary["distortion"] = c.support_distortion
    rows = all_rows[c.preload :]
    ids = [int(r["step"]) for r in rows]
    values = {k: [float(r[k]) if r[k] else None for r in rows] for k in metrics}
    reference, motion, maps, load = [], [], [], []
    with np.load(folder / "enthesis.npz", allow_pickle=False) as f:
        for key, n in (("central", 13), ("support", 9)):
            X = f[key + "_X"][:, :, -n:, ::2]
            x = f[key + "_x"][ids, :, :, -n:, ::2]
            reference.append(X.ravel())
            motion.append((x - X).reshape(len(rows), -1))
        gauss = f["support_gauss_J"][ids]
        shear = f["support_shear_MPa"][ids]
        jump = f["jump_sq"][ids]
        checked(gauss.min((1, 2)), values["support_min_J"])
        checked(shear.max((1, 2)), values["support_max_shear_MPa"])
        checked(jump.sum((1, 2)), [float(r["trace_jump_sq"]) for r in rows])
        checked(f["support_energy_N_mm"][ids].sum((1, 2)), values["support_whole_energy_N_mm"])
        share = np.divide(
            jump,
            jump.sum((1, 2), keepdims=True),
            out=np.zeros_like(jump),
            where=jump.sum((1, 2), keepdims=True) > 1e-18,
        )
        for i, r in enumerate(rows):
            if r["rim_jump_fraction"]:
                checked(share[i, :, 0].sum(), float(r["rim_jump_fraction"]))
        for q in (gauss, shear, share):
            maps.append(q.reshape(len(rows), -1))
        for i, (A, F) in enumerate(zip(f["p2_tail_area_mm2"][ids], f["p2_tail_load_N"][ids], strict=True)):
            if A.shape != (12, 32) or F.shape != A.shape or np.any(A[:, -8:]) or np.any(F[:, -8:]):
                raise ValueError("中央索の主面の形状または支持層と共有した面の接触が不正です")
            checked(A.sum(), values["p2_tail_area_mm2"][i])
            checked(F.sum(), values["p2_tail_load_N"][i])
            rank = pressure_interval(A.ravel(), F.ravel())
            if (values["p2_tail_p95_MPa"][i], values["p2_tail_face"][i]) != (
                rank and float(rank["p95_MPa"]),
                rank and int(rank["face_id"]),
            ):
                raise ValueError("P95 の接触面と出力が一致しません")
            load.append([[int(k), float(A.flat[k]), float(F.flat[k])] for k in np.flatnonzero(A)])
        E = f["support_E_MPa"]
    reference = np.concatenate(reference)
    offset = np.concatenate(motion, 1)
    fields = np.concatenate(maps, 1)
    data = b"".join(
        (reference.astype("<f4").tobytes(), quantize(offset, POSITION, signed=True), quantize(fields, FIELD))
    )
    item = dict(
        **summary,
        E_min=float(E.min()),
        E_max=float(E.max()),
        xz=reference.size,
        values=values,
        load=load,
        angles=[float(r["angle_deg"]) for r in rows],
        samples=ids,
        decoded=len(data),
        compressed=encode(data),
    )
    if len(rows) != len(c.times) - c.preload or item["angles"] != c.angles[c.preload :].tolist():
        raise ValueError("往復角が一致しません")
    return item


def report(path, items, *, recess=False, compression=False, distortion=False):
    if path is None:
        return [], []
    table = api["read_table"]
    tag = api["suite"](recess, compression, distortion)
    replay = table(path / f"{tag}-replays.csv")
    registered = {x["id"]: x["source_sha256"] for x in items}
    if registered != {r["id"]: r["source_sha256"] for r in table(path / f"{tag}-global.csv")}:
        raise ValueError("局所照合と全体解の組が一致しません")
    controls = [r for r in replay if r["matched"] == "True" and r["full_cycle"] == "True"]
    if any(r["parent"] not in registered for r in controls):
        raise ValueError("局所比較の親が不明です")
    csv_path = path / f"{tag}-exchanges.csv"
    exchanges = table(csv_path) if csv_path.is_file() else []
    # 識別子と有限値を検証した全往復だけを表示。全体の合否とは分離する。
    n = len(items[0]["angles"])
    return controls, [
        r for r in exchanges if r["sample"] == "max_angle" and int(r["shared"]) == n and float(r["angle_deg"]) == 90
    ]


def render(items, out, local=None, *, recess=False, compression=False, distortion=False):
    if (
        not items
        or len({r["id"] for r in items}) != len(items)
        or any(r["angles"] != items[0]["angles"] for r in items)
    ):
        raise ValueError("異なる往復角、欠落または重複した条件があります")
    controls, crossed = report(local, items, recess=recess, compression=compression, distortion=distortion)
    payload = json.dumps(
        dict(
            position=POSITION,
            field=FIELD,
            entries=items,
            controls=controls,
            exchanges=crossed,
            recess=recess or compression or distortion,
            compression=compression or distortion,
            distortion=distortion,
        ),
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    doc = (assets / "enthesis.html").read_text()
    if distortion:
        doc = (
            doc.replace("中央索の変形はどこに集中するか", "付着層の体積変化と形の変化")
            .replace(
                "付着位置と荷重を保ち、支持層の弾性率分布と厚さ方向の分割を変えました。支持層の材料分布は感度試験の仮定です。",
                "同じ荷重と支持形状で、強い圧縮に対する抵抗と、体積を保ったまま形が変わることへの抵抗を別々に変えました。係数は感度試験の仮定です。",
            )
            .replace("で材料と切断面", "で等容係数と切断面")
            .replace("材料を先に変える順", "等容係数を先に変える順")
            .replace("<th>材料分布</th>", "<th>支持層の係数</th>")
            .replace(
                "均一、近位から遠位に向けた線形変化、近位 1/4 だけを軟らかくする滑らかな変化を比較しました。厚さ方向には一定、骨側から腱側へ 1.5→0.5 倍、その逆を組み合わせ、全体で規格化しました。",
                "近位壁の後退比は 1/4。圧縮指数 a は体積比 J が 1 未満の場合に体積項の硬さを変えます。等容係数 b はエネルギー μb(I₁ J⁻²ᐟ³ − 3)²/4 を加えます。両方ゼロが従来の基質です。異なる係数は格子収束の組に含めません。",
            )
            .replace("材料分布の変更は", "係数の変更は")
        )
    elif compression:
        doc = (
            doc.replace("中央索の変形はどこに集中するか", "支持層が圧縮で硬くなるとどう変わるか")
            .replace(
                "付着位置と荷重を保ち、支持層の弾性率分布と厚さ方向の分割を変えました。支持層の材料分布は感度試験の仮定です。",
                "小変形での弾性率とポアソン比を保ち、体積比 J が 1 を下回るときの支持層の硬さを変えました。指数 0 が従来の式で、2、4 の順に大きな圧縮を強く抑えます。物性と近位壁の形は感度試験の仮定です。",
            )
            .replace("で材料と切断面", "で圧縮則と切断面")
            .replace("材料を先に変える順", "圧縮則を先に変える順")
            .replace("<th>材料分布</th>", "<th>圧縮則</th>")
            .replace(
                "均一、近位から遠位に向けた線形変化、近位 1/4 だけを軟らかくする滑らかな変化を比較しました。厚さ方向には一定、骨側から腱側へ 1.5→0.5 倍、その逆を組み合わせ、全体で規格化しました。",
                "近位 1/4 を軟らかくし、厚さ方向は骨側から腱側へ 1.5→0.5 倍にしました。後退の割合は近位壁の中央の後退量と層厚の比です。体積圧縮の項は x = ln J として従来は λx²/2 です。指数 a が正で x が負のときだけ λ(exp(−ax)−1+ax)/a² としました。",
            )
            .replace("材料分布の変更は", "圧縮則と壁の変更は")
        )
    elif recess:
        doc = (
            doc.replace("中央索の変形はどこに集中するか", "付着縁の形で荷重はどう変わるか")
            .replace(
                "付着位置と荷重を保ち、支持層の弾性率分布と厚さ方向の分割を変えました。支持層の材料分布は感度試験の仮定です。",
                "腱と骨に接する面を保ち、その間の近位壁を遠位へ後退させました。表示する割合は壁の中央での後退量をその位置の層厚で割った値です。形状と材料は感度試験の仮定です。",
            )
            .replace("で材料と切断面", "で近位壁の形と切断面")
            .replace("材料を先に変える順", "壁の形を先に変える順")
            .replace("<th>材料分布</th>", "<th>近位壁の形</th>")
            .replace(
                "均一、近位から遠位に向けた線形変化、近位 1/4 だけを軟らかくする滑らかな変化を比較しました。厚さ方向には一定、骨側から腱側へ 1.5→0.5 倍、その逆を組み合わせ、全体で規格化しました。",
                "弾性率が一定の条件と、骨側から腱側へ 1.5→0.5 倍にした条件、さらに近位 1/4 で軟らかくした条件を扱います。壁を動かすと支持層の体積も変わり、同じ平均弾性率を保つよう再規格化しました。",
            )
            .replace("材料分布の変更は", "壁と材料の変更は")
        )
    for tag, name in (("/*CSS*/", "enthesis.css"), ("/*JS*/", "enthesis.js")):
        doc = doc.replace(tag, (assets / name).read_text())
    out.mkdir(parents=True)
    (out / "index.html").write_text(doc.replace("__DATA__", payload))
    summary = [
        {k: v for k, v in r.items() if k not in ("compressed", "values", "load", "samples", "angles")} for r in items
    ]
    with (out / "attachment-summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary)
    print(
        len(items),
        "global",
        sum(r["poses"] for r in items),
        "poses",
        len(controls),
        "replays",
        len(crossed),
        "contrasts",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--checks", type=Path, help="summarize-pip-enthesis.py の出力ディレクトリ")
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--distortion", action="store_true", help="等容係数を交換した局所・全体の比較")
    mode.add_argument("--compression", action="store_true", help="支持層の圧縮則を交換した局所・全体の比較")
    mode.add_argument("--recess", action="store_true", help="近位の壁の形状を交換した局所・全体の比較")
    args = p.parse_args()
    opts = dict(recess=args.recess, compression=args.compression, distortion=args.distortion)
    render([read(path, **opts) for path in args.inputs], args.out, args.checks, **opts)


if __name__ == "__main__":
    main()
