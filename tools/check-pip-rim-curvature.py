"""保存された付着部の最小剛性方向で、材料、現応力、接触の寄与を検算する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, worker
from fingersim.fem.pip import fold, rim_curvature, rim_ellipticity, rim_release, rim_stability, rim_subcells

release = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-release.py")))
aligned = release["aligned"]


def load(folder, source):
    head = json.loads((folder / "diagnostic.json").read_text())
    if (
        head["verified_source"] != source
        or head["diagnostic_only"] is not True
        or head["source_check"] != worker.digest(folder / "source" / "diagnostic.json")
        or "modes.csv" not in head["files"]
        or any(worker.digest(folder / k) != v for k, v in head["files"].items())
    ):
        raise ValueError("検査した平衡解と微小変位の入力が対応していません")
    expected = {
        (role, f, mode)
        for role in head["roles"]
        for f in head["factors"]
        for mode in (["both"] if f == 2 else release["MODES"])
    }
    data = {}
    with (folder / "modes.csv").open(encoding="utf8") as stream:
        for r in csv.DictReader(stream):
            k = (r["role"], int(r["factor"]), r["mode"])
            if (
                k in data
                or r["scope"] != head["scope"]
                or f"{k[0]}-{k[1]}.npz" not in head["files"]
                or int(r["below"]) != 0
                or int(r["above"]) < 1
                or not max(float(r[k]) for k in ("relative_error1", "relative_error2")) < 1e-4
            ):
                raise ValueError("微小変位の重複または剛性の事前検査に問題があります")
            data[k] = r
    if set(data) != expected or len(data) != head["checks"]:
        raise ValueError("剛性の比較条件が不足しています")
    return data


def run(a):
    folder = a.out
    a.out = folder / "source"
    _, levels, plans, groups, src = aligned["run"](a)
    a.out = folder
    data = load(a.directions, src)
    records, volumes, ranks = [], [], []
    for role in aligned["KEYS"]:
        before = None
        for m, (plan, _), item in zip(levels, plans, groups[role], strict=True):
            key, _, model, x, _, _ = item
            factor = key["factor"]
            cases = [(mode, r) for (name, n, mode), r in data.items() if name == role and n == factor]
            if not cases:
                before = model
                continue
            h = fold.wall_contacts(model.X, model.grid, model.mount, **m.kw)
            mu = release["read_mu"](a.verify / str(factor) / role, x, len(h.ids), m.info["step"])
            active = rim_subcells.expanded(model, plan)
            state = active.evaluate(x, tangent=False)
            fold.check_prediction(h, state, mu)
            fold.audit_ridges(h, x, mu)
            base = active.evaluate(model.X, tangent=False)
            with np.load(a.directions / f"{role}-{factor}.npz", allow_pickle=False) as motions:
                if set(motions.files) != {mode for mode, _ in cases}:
                    raise ValueError("保存した方向の一覧が異なります")
                for mode, r in cases:
                    dx = motions[mode]
                    scope = r["scope"]
                    nodes = rim_stability.mobile(active, state, base, scope)
                    lock = np.ones(len(x), bool)
                    lock[nodes] = False
                    if (
                        dx.shape != x.shape
                        or not np.isfinite(dx).all()
                        or np.any(dx[lock] != 0)
                        or not np.isclose(np.linalg.norm(dx, axis=-1).max(), 1, atol=1e-12, rtol=0)
                    ):
                        raise ValueError("検査対象外の節点が動いているか変位の規格化が不正です")
                    if before is not None:
                        rim_release.Ties(before, model, mode).audit(dx)
                    loc = dict(scope=scope, role=role, factor=factor, mode=mode)
                    audit = rim_ellipticity.Audit(model) if a.rank_one else None
                    result, parts = rim_curvature.summarize(model, plan, h, x, dx, mu, r, audit=audit)
                    if audit is not None:
                        ranks.extend(loc | t for t in audit.summary(x, dx, result["bulk_N_mm"]))
                    records.append(loc | result)
                    volumes.extend(dict(loc, region=k, **v) for k, v in parts.items())
                    print(
                        "curvature",
                        role,
                        factor,
                        mode,
                        *[result[n + "_ratio"] for n in ("material", "geometric", "contact", "min")],
                        flush=True,
                    )
            del h, active, state, base
            before = model
    if not records or len(records) != len(data):
        raise ValueError("検査すべき方向が残っています")
    files = {}
    tables = {"curvature.csv": records, "regions.csv": volumes}
    if a.rank_one:
        tables["rank-one.csv"] = ranks
    for filename, rows in tables.items():
        aligned["io"]["write"](folder / filename, rows)
        files[filename] = worker.digest(folder / filename)
    jobs.save(
        folder / "diagnostic.json",
        dict(
            diagnostic_only=True,
            verified_source=src,
            checks=len(data),
            directions=worker.digest(a.directions / "diagnostic.json"),
            files=files,
        ),
    )
    print("checked", len(records), max(abs(r["stiffness_error_N_mm"]) for r in records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    aligned["arguments"](p)
    p.add_argument("--directions", type=Path, required=True, help="検査済みの微小変位を保存したフォルダ")
    p.add_argument(
        "--rank-one", action="store_true", help="ランク1の勾配増分に対する接線下限と、体積の二階変化を追加検査する"
    )
    a = p.parse_args()
    if a.out.exists() or a.verify is None or len(a.case) != 4 or len(a.level) != 3 or not 0 < a.ratio < 1:
        p.error("未使用の出力先、元の 4 組の材料試験と共通区画による 3 段階の比較を指定してください")
    run(a)


if __name__ == "__main__":
    main()
