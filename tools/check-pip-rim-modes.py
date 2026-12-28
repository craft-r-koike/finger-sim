"""同じ付着縁で可動範囲を広げた時の最小剛性と変形方向を比較する。"""

from __future__ import annotations

import argparse
import csv
import json
import runpy
from pathlib import Path

import numpy as np

from fingersim.fem import worker
from fingersim.fem.pip import rim_stability as stability

api = runpy.run_path(str(Path(__file__).with_name("check-pip-rim-stability.py")))
write = api["api"]["verify"]["write"]
scopes = ("support", "rim", "tendon")


def read(folders):
    data = {}
    for d in folders:
        with (d / "stability.csv").open(newline="") as f, np.load(d / "modes.npz", allow_pickle=False) as mode:
            table = list(csv.DictReader(f))
            stamp = worker.digest(d / "stability.csv")
            if {r["source"] for r in table} != set(mode.files):
                raise ValueError("固有ベクトルと計算記録が一致しません")
            for r in table:
                # 初期版は支持層の内部だけを解き、4次元の部分配列を保存した。
                # 格子・可動自由度・組立剛性の三つを照合してから使う。
                k, s = r["source"], r.get("scope", "support")
                item = data.setdefault(k, {})
                if s not in scopes or s in item:
                    raise ValueError("未定義または重複した可動条件です")
                item[s] = (r, mode[k], stamp)
    if not data or any(set(a) != set(scopes) for a in data.values()):
        raise ValueError("同じ解について3種類の可動条件を指定してください")
    return data


def grams(model, motions):
    values = {}
    for j, g in enumerate(model.blocks):
        E, nu, _ = model.laws[j]
        active = np.flatnonzero(np.any(motions[:, g.cells] != 0, axis=(0, 2, 3)))
        terms = np.zeros((len(g.cells), len(scopes), len(scopes)))
        for start in range(0, len(active), 256):
            group = active[start : start + 256]
            p = motions[:, g.cells[group]]
            h = (p - p[:, :, :1]).swapaxes(-1, -2)[:, :, None] @ g.grad[group][None]
            terms[group] = stability.elastic_gram(h, g.volume[group] * model.factors[j][group], E, nu)
        if j:
            values["support"] = terms.sum(0)
        else:
            mid = model.columns[model.rim]
            start = model.columns[g.indices[:, 2]]
            end = model.columns[g.indices[:, 2] + 1]
            near = (start >= mid - 1) & (end <= mid + 1)
            values["tendon_near"] = terms[near].sum(0)
            values["tendon_other"] = terms[~near].sum(0)
    return values


def compare(parent, base, path, records):
    report, source, model, tool, x, mu = api["specimen"](parent, base, path)
    state = model.evaluate(x)
    initial = model.evaluate(model.X)
    nodes, K, M, G, _ = stability.matrices(model, state, tool, mu, "tendon")
    position = np.full(len(x), -1, int)
    position[nodes] = np.arange(len(nodes))
    modes = np.zeros((len(scopes), *x.shape))
    rows = []
    pre = None
    for j, scope in enumerate(scopes):
        r, field, stamp = records[scope]
        if (
            int(r["step"]) != report["steps"][0]
            or r["trial"] != path.name
            or r["parent"] != report["parent"]
            or float(r["angle_deg"]) != source[0].angles[int(r["step"])]
            or int(r["below"]) != 0
            or int(r["above"]) < 1
        ):
            raise ValueError("解析した姿勢、解または固有値の検査に不一致があります")
        sub = stability.mobile(model, state, initial, scope)
        if not np.isin(sub, nodes).all() or (pre is not None and not np.isin(pre, sub).all()):
            raise ValueError("可動域が包含関係にありません")
        pre = sub
        expected = modes[j][model.mount[1:-1]].shape if j == 0 else x.shape
        if field.shape != expected or not np.isfinite(field).all():
            raise ValueError("変位の方向と格子が一致しません")
        if j == 0:
            modes[j, model.mount[1:-1]] = field
        else:
            modes[j] = field
        if modes[j, np.setdiff1d(np.arange(len(x)), sub)].any() or not np.isclose(
            np.linalg.norm(modes[j, sub], axis=1).max(), 1.0, atol=1e-11, rtol=0
        ):
            raise ValueError("固定自由度またはモードの正規化に誤りがあります")
        dofs = (3 * position[sub, None] + np.arange(3)).ravel()
        z = stability.null_basis(G[:, dofs])
        v = modes[j, nodes].ravel()
        if np.max(np.abs(G @ v), initial=0) > 1e-9 or len(dofs) != int(r["free"]) or z.shape[1] != int(r["tangent"]):
            raise ValueError("活動する接触拘束が変わっています")
        a, b = K @ v, M @ v
        ratio = float(r["min_ratio"])
        if not np.allclose(
            [v @ a, v @ b, (v @ a) / (v @ b)],
            [float(r["curvature_N_mm"]), float(r["reference_N_mm"]), ratio],
            rtol=1e-7,
            atol=1e-11,
        ):
            raise ValueError("可動域を拡大した後に同じ方向の曲率が変わりました")
        err = np.linalg.norm(z.T @ (a - ratio * b)[dofs]) / max(abs(ratio), 1e-6) / np.linalg.norm(z.T @ b[dofs])
        if not err < 1e-6 or (j and ratio > rows[-1]["ratio"] + 1e-8):
            raise ValueError("固有値の検算または可動域を広げたときの上界に反しています")
        tendon = np.linalg.norm(modes[j, model.grid], axis=-1)
        peak = np.unravel_index(tendon.argmax(), tendon.shape)
        rows.append(
            dict(
                trial=path.name,
                source=r["source"],
                stats_sha256=stamp,
                scope=scope,
                tip=r["tip"],
                resample_wall=r["resample_wall"],
                shape_depth=r.get("shape_depth", 0),
                tendon_depth=r.get("tendon_depth", 0),
                matrix_depth=r.get("matrix_depth", 0),
                fiber_depth=r.get("fiber_depth", 0),
                density=r["density"],
                ratio=ratio,
                residual=err,
                support_peak=np.linalg.norm(modes[j, model.mount[1:-1]], axis=-1).max(),
                tendon_peak=tendon.max(),
                tendon_column=model.columns[peak[2]] - model.columns[model.rim] if tendon.max() > 0 else None,
                reference_N_mm=v @ b,
            )
        )
    parts = grams(model, modes)
    total = sum(parts.values())
    v = modes[:, nodes].reshape(len(scopes), -1)
    if not np.allclose(total, v @ (M @ v.T), rtol=1e-7, atol=1e-10):
        raise ValueError("要素積分した方向間の弾性剛性が組立剛性と一致しません")
    mac = stability.assurance(total)
    for j, row in enumerate(rows):
        row.update({k + "_share": g[j, j] / total[j, j] for k, g in parts.items()})
        row.update({"mac_" + k: mac[j, i] for i, k in enumerate(scopes)})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    for name in ("bases", "contact", "modes"):
        p.add_argument("--" + name, type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    tests = read(a.modes)
    sources = {worker.digest(d / "source.json"): d for d in a.bases}
    contacts = {worker.digest(d / "source.json"): d for d in a.contact}
    if len(a.contact) != len(contacts) or not tests.keys() <= contacts.keys():
        raise ValueError("接触条件の重複または欠落があります")
    results = []
    for k, item in tests.items():
        d = contacts[k]
        base = sources[json.loads((d / "source.json").read_text())["source"]]
        rows = compare(a.parent, base, d, item)
        results.extend(rows)
        print(len(results), d.name, rows[-1]["support_share"], rows[-1]["mac_rim"], flush=True)
    write(a.out, results)


if __name__ == "__main__":
    main()
