"""FDS 停止点を再登録する前後で、同じ面の荷重・面積・順位と離隔直前の再積分を照合。"""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip.pressure import pressure_interval

here = Path(__file__).parent
reg = runpy.run_path(str(here / "check-pip-registration-pressure.py"))
rank = runpy.run_path(str(here / "check-pip-rank.py"))
base, audit, same, quad = (reg[k] for k in ("base", "audit", "same", "quad"))


def reintegrate(x, y, order, sub, radius, kn, *, turns=False, budget=65536):
    """元の面の双一次形状と法線剛性を保ったまま2方向で積分。順位面の区画は固定。"""
    if (
        sub not in (1, 2, 4, 8, 16, 32, 64)
        or order not in (2, 4, 8)
        or len(x) != len(kn)
        or not np.isfinite(kn).all()
        or (kn <= 0).any()
        or budget < sub * sub
    ):
        raise ValueError("積分点と剛性または一度に扱う面数が不正です")
    result = np.zeros((len(x), 4))
    batch = budget // (sub * sub)
    for j in range(0, len(x), batch):
        part = slice(j, j + batch)
        p = x[part] if sub == 1 else quad["split_quads"](x[part], sub, sub)
        val = quad["sections"](p, y, order, radius, turns=turns)
        fields = val.reshape(-1, sub * sub, val.shape[-1])
        result[part, :2] = fields[:, :, :2].sum(1)
        result[part, 2] = fields[:, :, 2].max(1)
        result[part, 3] = fields[:, :, 3].sum(1)
    result[:, 1] *= kn
    return result


def selection(raw):
    r = pressure_interval(raw[:, 0], raw[:, 1])
    return dict(
        face=None if not r else r["face_id"],
        p95_MPa=None if not r else r["p95_MPa"],
        active=int((raw[:, 0] > 0).sum()),
        area_mm2=float(raw[:, 0].sum()),
        load_N=float(raw[:, 1].sum()),
    )


def sample(s, i, scales):
    key = "fds_p2"
    a, b, radius, kn = s.model.surfaces[key]
    pos = s.xyz[i]
    fixed = s.area[key][i]
    standard = s.params["order"]
    sets = [(1, standard, False), (1, 8, True)] + [(n, standard, False) for n in scales]
    for n, order, turns in sets:
        q = reintegrate(pos[a], pos[b], order, n, radius, kn * s.params["scale"], turns=turns)
        if n == 1 and not turns:
            same(q[:, :2], fixed, "主面の再積分")
        if q[:, 2].max() > s.model.limit[key]:
            raise ValueError("細分した面の積分点で許容貫入を超えています")
        yield dict(
            trial=s.name,
            sub=n,
            order=order,
            turns=turns,
            gap_mm=q[:, 2].max(),
            sites=int(q[:, 3].sum()),
            area_diff_l1_mm2=np.abs(q[:, 0] - fixed[:, 0]).sum(),
            load_diff_l1_N=np.abs(q[:, 1] - fixed[:, 1]).sum(),
            **selection(q),
        )


def verified(root):
    src = root / "diagnostic.json"
    d = json.loads(src.read_text())
    if (
        d.get("diagnostic_only") is not True
        or d["labels"] != list(reg["LABELS"])
        or set(d["files"]) != {"steps.csv", "states.csv", "peaks.csv"}
        or any(worker.digest(root / k) != v for k, v in d["files"].items())
    ):
        raise ValueError("登録の検査記録が不一致です")
    rows = audit["records"](root / "steps.csv")
    ref = {(int(r["n"]), int(r["step"]), r["contact"]): r for r in rows}
    if len(ref) != len(rows):
        raise ValueError("時刻か接触の重複があります")
    return d, ref


def compare(a, b, i, key, r):
    v = rank["decomposition"](a.area[key][i], b.area[key][i])
    if (a.name, b.name) != (r["first"], r["second"]):
        raise ValueError("対応する試行の名前が違います")
    for s, label, which in ((a, "first", "before"), (b, "second", "after")):
        old = s.original(i, key)
        if (not old) != (r[which + "_MPa"] == "") or (not old) != not_contact(v, label):
            raise ValueError("接触の有無が不一致です")
        if old:
            same(v[label + "_p95_MPa"], float(r[which + "_MPa"]), "順序交換の端点")
            if old["face_id"] != v[label + "_face"] or int(r[which + "_face"]) != old["face_id"]:
                raise ValueError("P95 の順位面が違います")
    return {k: (val if np.isfinite(val) else None) for k, val in v.items()}


def not_contact(v, label):
    return v[label + "_active"] == 0


def run(a):
    d, ref = verified(a.source)
    trial, eps, _, _ = base["pulley"]["reference"](a.parent)
    ranks = []
    sampling = []
    for src in d["source"]:
        n = src["n"]
        pair = []
        for label in ("first", "second"):
            name = src[label]
            pair.append(base["Trial"](a.inputs / name, trial, eps, {(name, src[label + "_hash"]): "True"}))
        left, right = pair
        reg["matching"](left, right)
        if left.params["fds_w"] != n or base["poses"](left, None) != src["steps"]:
            raise ValueError("全往復の登録前後の試験ではありません")
        for i in src["steps"]:
            for key in base["keys"]:
                r = ref.pop((n, i, key))
                row = dict(n=n, step=i, angle_deg=float(r["angle_deg"]), phase=r["phase"], contact=key)
                ranks.append(row | compare(left, right, i, key, r))
                if key == "fds_p2" and n in a.levels and row["angle_deg"] in a.angles:
                    for s in pair:
                        for item in sample(s, i, a.scales):
                            sampling.append(row | item)
                            print(s.name, i, item["order"], item["sub"], item["p95_MPa"], item["active"], flush=True)
    if ref or {r["n"] for r in sampling} != set(a.levels) or {r["angle_deg"] for r in sampling} != set(a.angles):
        raise ValueError("指定した往復・停止部の分割数・角度の全結果がありません")
    a.out.mkdir(parents=True)
    audit["write"](a.out / "ranks.csv", ranks)
    audit["write"](a.out / "sampling.csv", sampling)
    jobs.save(
        a.out / "diagnostic.json",
        dict(
            diagnostic_only=True,
            levels=a.levels,
            angles=a.angles,
            scales=a.scales,
            registration=worker.digest(a.source / "diagnostic.json"),
            files={p.name: worker.digest(p) for p in a.out.iterdir()},
        ),
    )
    print(len(ranks), "ranks", len(sampling), "probes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("inputs", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--levels", nargs="+", type=int, default=[16])
    p.add_argument("--angles", nargs="+", type=float, default=[15, 16, 17])
    p.add_argument("--scales", nargs="+", type=int, choices=(2, 4, 8, 16, 32, 64), default=[2, 4, 8])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if any(sorted(set(v)) != v for v in [a.levels, a.angles, a.scales]):
        p.error("角度と倍率は重複を除いて昇順で与えてください")
    run(a)


if __name__ == "__main__":
    main()
