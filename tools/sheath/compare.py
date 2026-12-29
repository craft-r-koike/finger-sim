"""局所細分後も実際の変形面を閉じて貫入を検査する。単位は N, mm, s。"""

import argparse
import csv
import json
import re
import runpy
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from refine import generate

from fingersim.fem import worker, xplt
from fingersim.fem.pip.drive import measured_angles, measured_dip
from fingersim.fem.pip.mechanics import history
from fingersim.fem.pip.metrics import contact
from fingersim.fem.pip.sheath import FLEXORS
from fingersim.fem.pip.sheath_metrics import REGIONS, partitions
from fingersim.fem.pip.surfaces import ray_membership, signed, surface
from fingersim.fem.pip.wide_study import extensor_balance, fds_balance, intersections

LOWER_BOUND = runpy.run_path(str(Path(__file__).resolve().parents[1] / "check-ip-volume.py"))["lower_bound"]


def perimeter(grid):
    """四辺を、元の閉曲面と同じ向きにそろえる。0 は未分割区間の空欄。"""
    for rows, flip in [(grid[:, 0, :], False), (grid[:, -1, :], True), (grid[:, :, 0], True), (grid[:, :, -1], False)]:
        x = rows[:, rows[0] != 0]
        for layer in range(len(x) - 1):
            for i in range(x.shape[1] - 1):
                face = [x[layer, i], x[layer, i + 1], x[layer + 1, i + 1], x[layer + 1, i]]
                yield face[::-1] if flip else face


def refined_surface(split):
    # 各親面の幾何をそのまま使う。粗要素の辺にも拘束節点を挿入して隙間を閉じる。
    faces = split["faces"]
    panels = np.vstack([faces[-1], faces[0, :, ::-1], list(perimeter(split["grid"]))])
    hanging = {}
    for nid, child in split["constraints"].items():
        (a, p), (b, q) = child
        hanging.setdefault((a, b), []).append((q, nid))
        hanging.setdefault((b, a), []).append((p, nid))
    used = np.unique(panels)
    index = {int(node): j for j, node in enumerate(used)}
    tri = []
    for j, face in enumerate(panels):
        for a, b in zip(face, np.roll(face, -1), strict=True):
            seq = [a, *[p[1] for p in sorted(hanging.get((a, b), []))], b]
            tri.extend((index[r], index[s], len(used) + j) for r, s in zip(seq[:-1], seq[1:], strict=True))
    tri = np.array(tri)
    edges = tri[:, :2]
    pair, n = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    if not np.all(n == 2) or len(np.unique(edges, axis=0)) != 2 * len(pair):
        raise ValueError("細分の境界が閉じていません")

    def mesh(x):
        verts = np.vstack([x[used - 1], x[panels - 1].mean(axis=1)])
        return verts, tri, np.vstack([verts, verts[pair].mean(axis=1)])

    return mesh


def bounds(elements, coords, u):
    """全軟部組織の全 HEX8 について体積比の正負を判定する。"""
    cells = (
        np.vstack(
            [np.array([e.text.split(",") for e in block], int) for block in elements if block.get("type") == "hex8"]
        )
        - 1
    )
    ids = cells[:, [0, 1, 3, 2, 4, 5, 7, 6]].reshape(-1, 2, 2, 2)
    return len(ids), np.asarray([LOWER_BOUND((coords + disp)[ids]).min() for disp in u])


def augmentation_test(log):
    """Check actual final norms. FEBio also accepts when maxaug is reached."""
    peak = 0
    failed = []
    max_multiplier = 0.0
    max_gap = 0.0
    count = 0
    groups = re.split(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
    for part, stamp in zip(groups[0:-1:2], groups[1::2], strict=True):
        last = part.rsplit("augmentation #", 1)
        if len(last) != 2:
            raise ValueError("反力の更新履歴がありません")
        final = int(last[1].split()[0])
        peak = max(peak, final)
        pairs = re.findall(r"D multiplier\s*:\s*(\S+)\s+(\S+)\s+maximum gap\s*:\s*(\S+)\s+(\S+)", last[1])
        if len(pairs) != len(FLEXORS):
            raise ValueError("鞘の4接触対の収束情報が必要です")
        for row in pairs:
            mul, tol, gap, gtol = map(float, row)
            if not np.isfinite([mul, tol, gap, gtol]).all() or tol != 0.005 or gtol != 0.001:
                raise ValueError("拡張ラグランジュ法の許容値が一致しません")
            max_multiplier = max(max_multiplier, mul)
            max_gap = max(max_gap, gap)
            if mul > tol or gap > gtol:
                failed.append(float(stamp))
        count += 1
    return dict(
        max_augmentation=peak,
        final_multiplier_change=max_multiplier,
        final_gap_mm=max_gap,
        steps=count,
        failed_times_s=sorted(set(failed)),
    )


def load(job):
    info = json.loads((job / "case.json").read_bytes())
    d, raw, params, split = generate(info["trial"], info["duration_ms"], native=not info.get("extended_profile", False))
    if raw != (job / "input/model.feb").read_bytes() or info["input_sha256"] != params["input_sha256"]:
        raise ValueError("再生成した FEBio 入力と一致しません")
    metadata = json.loads((job / "worker.json").read_bytes())
    original = json.loads(
        (Path(__file__).resolve().parents[2] / "docs/fem/measurements/ip-glide/standard-summary.json").read_bytes()
    )
    for k in ("binary_sha256", "contact_patch_sha256", "libraries", "threads"):
        if metadata[k] != original[k]:
            raise ValueError(k)
    if params["extended_profile"]:
        if worker.digest(Path(__file__).with_name("profile.cpp")) != metadata["profile_source_sha256"]:
            raise ValueError("格子境界の接触プラグインが変更されました")
        console = (job / "raw/console.txt").read_text(encoding="utf8", errors="replace")
        if "Success loading plugin" not in console or not metadata.get("profile_sha256"):
            raise ValueError("プラグインをロードしていません")
    for fn, value in metadata["files"].items():
        if worker.digest(job / "raw" / fn) != value:
            raise ValueError(fn)
    file = job / "raw/solve.xplt"
    log = (job / "raw/solve.log").read_text(encoding="utf8", errors="replace")
    stamps = re.findall(r"^-+\s+converged at time\s*:\s*(\S+)", log, flags=re.MULTILINE)
    t = xplt.saved_times(file)
    if len(t) != len(stamps) + 1 or not np.allclose(t, [0, *map(float, stamps)], rtol=5e-6, atol=1e-10):
        raise ValueError("XPLT と収束ログの時刻が一致しません")
    ok = metadata["returncode"] == 0 and "N O R M A L   T E R M I N A T I O N" in log
    root = ET.fromstring(raw)
    points = root.find("LoadData/load_controller[@id='1']/points")
    must = np.array([float(pt.text.split(",")[0]) for pt in points])
    stop = info["duration_ms"] * 0.001
    if ok and abs(t[-1] - stop) > 1e-8:
        raise ValueError("終了時刻未達")
    must = must[must <= min(t[-1], stop) + 1.0e-8]
    idx = np.abs(t[:, None] - must).argmin(0)
    if not np.allclose(t[idx], must, rtol=0, atol=1e-8):
        raise ValueError("必須時刻の保存漏れ")
    t[idx] = must
    d.set_steps(t, idx)
    d.mesh = root.find("Mesh")
    d.contact = root.find("Contact")
    coords = split["coords"] if split else np.vstack([v[0] for v in d.pieces.values()])
    mesh = SimpleNamespace(mesh=d.mesh, n=len(coords), pieces={"all": (coords,)})
    fields = xplt.read(file, t, deck=mesh)
    return (
        d,
        params,
        split,
        coords,
        fields,
        dict(
            completed=ok,
            process_s=metadata["process_s"],
            solver_exit=metadata["returncode"],
            **({"profile_sha256": metadata["profile_sha256"]} if params["extended_profile"] else {}),
            **({"alm": augmentation_test(log)} if params["augmented"] else {}),
            xplt_sha256=metadata["files"]["solve.xplt"],
            augmentations=len(re.findall(r"augmentation # [2-9]\d*|augmentation # 1\d+", log)),
        ),
    )


def locate(mesh, reference, tendon, value):
    """貫入最大の検査点を、変形前の材料座標まで追跡する。"""
    result = None
    for a, b in [(tendon, "sheath"), ("sheath", tendon)]:
        v, f, _ = mesh[b]
        p = mesh[a][2]
        keep = np.flatnonzero(((p >= v.min(0)) & (p <= v.max(0))).all(axis=1))
        if not len(keep):
            continue
        dist = signed(p[keep], v, f, check_winding=True)
        j = int(np.argmin(dist))
        if dist[j] >= 0 or abs(dist[j] + value) > 1e-8:
            continue
        node = int(keep[j])
        if not ray_membership(p[node], v, f)[0]:
            raise ValueError("最大点の判定が一致しません")
        result = dict(tissue=a, inside=b, initial_mm=reference[a][2][node].tolist(), deformed_mm=p[node].tolist())
    if result is None:
        raise ValueError("最大貫入を再現できません")
    return result


def analyse(job, target):
    d, params, split, X, fields, res = load(job)
    u = fields["displacement", 0]
    t = d.times
    a = d.angles = measured_angles(d.pieces["p2"][0], u[:, d.bone_ids["p2"] - 1])
    b, d.dip_centers, err = measured_dip(d.pieces["p3"][0], u[:, d.bone_ids["p3"] - 1], a, axis=d.dip_axis)
    d.dip_angles = b
    pos = history(d, fields)
    table = dict(
        time_s=t,
        dt_s=np.diff(t, prepend=0),
        pip_deg=a,
        dip_deg=b,
        fdp_input_N=d.applied[:, 0],
        fds_each_input_N=d.applied[:, 1],
        edc_input_N=d.applied[:, 2],
    )
    checks = {}
    if "alm" in res:
        checks["alm"] = dict(ok=not res["alm"]["failed_times_s"] and res["alm"]["steps"] == len(t) - 1)
    contact(d, fields, table, checks, {}, pos)
    fds_balance(d, fields, pos, table, checks, {})
    extensor_balance(d, fields, pos, table, checks, {})
    lc_err = 0.0
    edge = d.sheets["sheath"].nodes[-1, 8, -1] - 1
    if not np.allclose(X[edge], [25.6, 0, -5.78], atol=1e-10, rtol=0):
        raise ValueError("追跡点が不正です")
    regions = partitions(d)
    if split:
        get_mesh = refined_surface(split)
        regions = regions[split["parents"][: len(split["faces"][0])]]
        for nid, children in split["constraints"].items():
            estimated = sum(w * u[:, k - 1].astype(float) for k, w in children)
            lc_err = max(lc_err, float(abs(estimated - u[:, nid - 1]).max()))
    group = 2 * list(d.contacts).index("sheath_fdp") + 1
    normal = fields["fs normal load", group][:, :, 0]
    r = regions[:, REGIONS.index("a5")]
    table["a5_normal_N"] = normal @ r
    table["a5_gp_overlap_mm"] = fields["fs peak overlap", group][:, r > 0, 0].max(1)
    table["a5_edge_mm"] = np.zeros(len(t))
    tissue_count, table["volume_lower_mm3"] = bounds(d.mesh.findall("Elements"), X, u)
    extra = {}
    for i, du in enumerate(u):
        mesh = {k: surface(grid[i]) for k, grid in pos.items() if k != "sheath"}
        if split:
            mesh["sheath"] = get_mesh(X + du)
        else:
            mesh["sheath"] = surface(pos["sheath"][i])
        for bone, ids in d.bone_ids.items():
            v = X[ids - 1] + du[ids - 1]
            mesh[bone] = v, d.pieces[bone][2] - int(ids[0]), v
        verts, tri, _ = mesh["fdp"]
        p = X[edge] + du[edge]
        depth = -signed(p[None, :], verts, tri, check_winding=True)[0]
        if ray_membership(p, verts, tri)[0] != (depth > 0):
            raise ValueError("縁の判定不一致")
        table["a5_edge_mm"][i] = max(0.0, depth)
        for pair, gap in intersections(mesh):
            depths = extra.setdefault(pair, np.zeros(len(t)))
            depths[i] = max(gap, depths[i])
    for tendon in FLEXORS:
        table[f"sheath_{tendon}_surface_mm"] = extra.get(tuple(sorted((tendon, "sheath"))), np.zeros(len(t)))
    table["flexors_surface_mm"] = np.maximum.reduce([table[f"sheath_{k}_surface_mm"] for k in FLEXORS])
    table["flexors_gp_mm"] = np.maximum.reduce([table[f"sheath_{k}_gp_overlap_mm"] for k in FLEXORS])
    other = {}
    worst = None
    if max(table["flexors_surface_mm"]) > 0:
        ix = int(np.argmax(table["flexors_surface_mm"]))
        tendon = max(FLEXORS, key=lambda k: table[f"sheath_{k}_surface_mm"][ix])

        def probe(i):
            sh = get_mesh(X + u[i]) if split else surface(pos["sheath"][i])
            return dict(sheath=sh, **{tendon: surface(pos[tendon][i])})

        worst = locate(probe(ix), probe(0), tendon, table["flexors_surface_mm"][ix])
    by_pair = {tuple(sorted(value)): name for name, value in d.pairs.items()}
    from fingersim.fem.pip.metrics import overlap_limit

    for pair, history_mm in extra.items():
        name = by_pair.get(pair)
        limit = overlap_limit(d, name) if name else 1e-7
        if max(history_mm) > limit:
            other["_".join(pair)] = dict(depth_mm=float(max(history_mm)), limit_mm=limit, time_s=t[history_mm.argmax()])

    def stat(k):
        arr = table[k]
        return dict(peak=float(max(arr)), peak_ms=float(t[arr.argmax()] * 1000))

    exceeded = np.flatnonzero(table["flexors_surface_mm"] > 0.004)
    failed = [k for k, v in checks.items() if not v["ok"]]
    summary = dict(
        params,
        **res,
        states=len(t),
        last_ms=t[-1] * 1000,
        pip_deg=stat("pip_deg"),
        dip_deg=stat("dip_deg"),
        surface_mm=stat("flexors_surface_mm"),
        edge_mm=stat("a5_edge_mm"),
        gp_mm=stat("flexors_gp_mm"),
        a5_normal_N=stat("a5_normal_N"),
        first_excess_ms=float(t[exceeded[0]] * 1000) if len(exceeded) else None,
        max_joint_error_mm=float(err.max()),
        max_constraint_error_mm=lc_err,
        min_volume_lower_mm3=float(min(table["volume_lower_mm3"])),
        elements_tested=int(tissue_count * len(t)),
        edc_balance_N=checks["edc_balance"]["max_error_N"],
        fds_balance_N=checks["fds_balance"]["max_error_N"],
        failed_checks=failed,
        excesses=other,
        worst_surface_sample=worst,
        max_force_pair_error_N=max(v.get("residual_N", 0.0) for v in checks.values()),
    )
    summary["screen_pass"] = bool(
        res["completed"]
        and not failed
        and not other
        and lc_err < 1e-6
        and min(table["volume_lower_mm3"]) > 0
        and max(err) < 2e-5
    )
    target.mkdir(exist_ok=True, parents=True)
    name = params["trial"]
    keys = [
        "time_s",
        "dt_s",
        "pip_deg",
        "dip_deg",
        "fdp_input_N",
        "fds_total_input_N",
        "edc_input_N",
        "flexors_surface_mm",
        "flexors_gp_mm",
        "a5_edge_mm",
        "a5_gp_overlap_mm",
        "a5_normal_N",
        "volume_lower_mm3",
        "fds_balance_N",
        "edc_balance_N",
    ]
    keys.extend(
        [
            k
            for k in table
            if k.startswith("sheath_") and k.endswith(("_gp_overlap_mm", "_surface_mm", "_normal_N", "_slip_mm"))
        ]
    )
    with (target / f"{name}.csv").open("w", encoding="utf8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(keys)
        writer.writerows(zip(*(table[k] for k in keys), strict=True))
    summary["csv_sha256"] = worker.digest(target / f"{name}.csv")
    (target / f"{name}.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(
        name,
        summary["last_ms"],
        summary["surface_mm"],
        summary["edge_mm"],
        summary["gp_mm"],
        summary["failed_checks"],
        lc_err,
        other,
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("jobs", type=Path, nargs="+")
    args = p.parse_args()
    for job in args.jobs:
        analyse(job, args.target)
