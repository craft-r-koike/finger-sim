"""中央索下面の固定と弾性支持。同じ切断面変位を与えた HEX8 局所立体を比較する。

付着層は組織標本から同定したものではない。P01・P02 の全体計算とは別に記録する。
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from fingersim.fem import jobs, xplt
from fingersim.fem.pip import constitutive
from fingersim.fem.pip.geometry import bones, footprints, rotate
from fingersim.fem.pip.interphase import Bond, build, matched_reference
from fingersim.fem.pip.mechanics import work_steps
from fingersim.fem.pip.submodel import PARENT, reference, verify_output, write_input
from fingersim.fem.pip.surfaces import signed, surface

SUITES = {
    "pilot": [Bond(2, 2, 6)],
    "fixed": [Bond(i, 0, 0) for i in (2, 4, 8)],
    "elastic": [Bond(i, 2, 6) for i in (4, 8)],
    "modulus": [Bond(4, 2, e) for e in (3, 12)],
    "bond": [Bond(4, i, 6) for i in (1, 4, 8)],
    "length": [Bond(4, 2, 6, i) for i in (64, 96)],
    "mesh": [Bond(4, n, e, stride=i) for n, e in ((0, 0), (2, 6)) for i in (4, 2)],
}


def prepare(ref, folder, cases):
    folder.mkdir(parents=True, exist_ok=False)
    for c in cases:
        d, _, _ = build(ref, c)
        write_input(folder / c.name, d, dict(test="matched" if ref[-1].get("matched") else "bond", **asdict(c)))
    jobs.save(folder / "batch.json", dict(format=1, jobs=[c.name for c in cases]))
    jobs.save(folder / "source.json", ref[-1])


def bone_distances(x, angle):
    """切り出した腱の全表面と P1, P2 の両方向を節点・辺中点・面中心で確認。"""
    v, f, p = surface(x)
    for i, bone in enumerate(bones()):
        xyz = bone.vertices if i else rotate(bone.vertices, -angle)
        vgap = signed(p, xyz, bone.faces).min()
        tgap = signed(xyz, v, f).min()
        yield min(vgap, tgap)


def support_fit(X, ids):
    """骨側の固定面は CT 頂点を変えずに近似。固定点間の誤差を残す。"""
    if len(ids) == 1:
        return {}
    p = X[ids[0]]
    h = X[ids[-1], 2] - p[..., 2]
    bone = bones()[1]
    support = np.stack([p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]])
    probes = np.concatenate([support.mean(0), support[[0, 1]].mean(0), support[[0, 2]].mean(0)])
    offset = signed(probes.reshape(-1, 3), bone.vertices, bone.faces)
    return dict(min_depth_mm=h.min(), max_depth_mm=h.max(), min_offset_mm=offset.min(), max_offset_mm=offset.max())


def material_history(d, fields, X, c, domain):
    """各保存時刻・領域の変位→応力・W と XPLT を独立に照合する。"""
    name = "central" if domain == 1 else "interface"
    nodes = np.array([e.text.split(",") for e in d.mesh.find(f"Elements[@name='{name}']")], int) - 1
    H = X[nodes]
    grad, dV = constitutive.gradients(H)
    mat = d.mat.find(f"material[@name='{name}']")
    if domain == 1:
        i, j, params = constitutive.material(mat)
        direction = H[:, j] - H[:, i]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        k = 4 // c.stride
        cols = np.arange(-c.cells // c.stride, 8 * k)
        col = np.tile(cols, c.layers * 12 * k)
        groups = dict(
            near=(col >= -4 * k) & (col < 0),
            rim=(col >= -k) & (col < 0),
            proximal=(col >= -8 * k) & (col < -4 * k),
            mounted=col >= 0,
        )
    else:
        if mat.get("type") != "neo-Hookean":
            raise ValueError("付着層は等方性基質です")
        direction = np.zeros((len(H), 3))
        params = (float(mat.findtext("E")), float(mat.findtext("v")), 0.0)
    for t in range(len(d.times)):
        u = fields["displacement", 0][t, nodes].astype(float)
        F = np.eye(3) + u.transpose(0, 2, 1)[:, None] @ grad
        stress, W = constitutive.response(F, direction, *params)
        J = np.linalg.det(F)
        mean = stress.mean(1)[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
        w = (dV * W).sum(1)
        raw = fields["stress", domain][t].astype(float)
        out = fields["element strain energy", domain][t, :, 0].astype(float)
        stats = dict(
            min_J=J.min(),
            max_J=J.max(),
            peak_W_MPa=W.max(),
            energy_N_mm=out.sum(),
            recomputed_N_mm=w.sum(),
            max_stress_error_MPa=abs(mean - raw).max(),
            peak_stress_MPa=abs(raw).max(),
            max_energy_error_N_mm=abs(w - out).max(),
            peak_element_energy_N_mm=abs(out).max(),
        )
        index = np.unravel_index(J.argmin(), J.shape)
        stats.update(element=int(index[0]) + 1, point=int(index[1]) + 1)
        if not np.isfinite(list(stats.values())).all():
            raise ValueError("局所応力または W が非有限値です")
        regions = []
        if domain == 1:
            regions = list(constitutive.regional_fields(F, direction, stress, W, dV, groups))
        yield stats, regions


def measure(ref, folder, c):
    d, mount, motion = build(ref, c)
    matched = ref[-1].get("matched", False)
    meta, info, raw = verify_output(folder / c.name, d, dict(test="matched" if matched else "bond", **asdict(c)))
    if info["returncode"]:
        raise ValueError(f"{c.name} 未完了")
    times, ix = xplt.state_times(raw / "solve.xplt", d.times)
    d.set_steps(times, ix)
    if not jobs.equilibrium_residual((raw / "solve.log").read_text(errors="replace"), times)["ok"]:
        raise ValueError(f"{c.name} 平衡条件未達")
    f = xplt.read(raw / "solve.xplt", times, deck=d)
    X = np.concatenate([part[0] for part in d.pieces.values()])
    grid = d.sheets["central"].nodes - 1
    mount = mount - 1
    fixed = mount[0].ravel()
    cut = grid[:, :, 0].ravel()
    u = f["displacement", 0].astype(float)
    x = u + X
    delta = np.linalg.norm(u[ix][:, grid[:, :, 0]] - motion, axis=-1).max()
    if max(delta, np.linalg.norm(u[:, fixed], axis=-1).max()) > 1e-6:
        raise ValueError("切断面または固定部で指定した変位と一致しません")
    F = -f["reaction forces", 0].astype(float)
    origin = footprints()["central"].grid()[3, 0]
    M = np.cross(x - origin, F)
    # 固定面だけが受け持つ反力と切断面の作用。自由節点の残差で相殺しない。
    netF = F[:, fixed].sum(1) + F[:, cut].sum(1)
    netM = M[:, fixed].sum(1) + M[:, cut].sum(1)
    force = np.linalg.norm(netF, axis=-1)
    moment = np.linalg.norm(netM, axis=-1)
    if force.max() > 0.01 or moment.max() > 0.04:
        raise ValueError(f"{c.name} 外力とモーメントのつり合いが不正です")
    work = work_steps(F[:, cut], x[:, cut])
    cumulative = np.r_[0.0, np.cumsum(work)]
    U = sum(f["element strain energy", i][:, :, 0].astype(float).sum(1) for i in range(1, 2 + int(bool(c.support))))
    residual = cumulative - U + U[0]
    fraction = np.max(abs(residual)) / np.abs(work).sum()
    transfer = {}
    if matched:
        parent = ref[0]
        central = parent["central"][:, :, :, -grid.shape[2] :]
        diff = np.linalg.norm(x[ix][:, grid[:: c.layers // 2]] - central, axis=-1).max()
        if c.support:
            diff = max(diff, np.linalg.norm(x[ix][:, mount] - parent["interface"], axis=-1).max())
        transfer = dict(
            parent_id=ref[-1]["parent"],
            parent_xplt_sha256=ref[-1]["xplt_sha256"],
            max_field_difference_mm=diff,
            max_parent_force_error_N=np.linalg.norm(F[ix][:, fixed].sum(1) - parent["force"], axis=1).max(),
            max_parent_moment_error_N_mm=np.linalg.norm(M[ix][:, fixed].sum(1) - parent["moment"], axis=1).max(),
        )
    fitted = support_fit(X, mount)
    central = material_history(d, f, X, c, 1)
    interface = material_history(d, f, X, c, 2) if c.support else None
    site = mount[-1]
    for t, (tendon, regions) in enumerate(central):
        bond = next(interface)[0] if interface else {}
        p1, p2 = bone_distances(x[t, grid], d.angles[t])
        if t:
            a, b = bone_distances((x[t - 1, grid] + x[t, grid]) / 2, (d.angles[t - 1] + d.angles[t]) / 2)
            p1, p2 = min(p1, a), min(p2, b)
        phase = "preload" if t < ix[PARENT.preload] else "flexion" if t <= d.angles.argmax() else "extension"
        for region in regions:
            yield dict(
                name=c.name,
                **asdict(c),
                phase=phase,
                angle_deg=d.angles[t],
                step=t,
                mandatory=int(t in ix),
                **region,
                **{"tendon_" + k: v for k, v in tendon.items()},
                **{"bond_" + k: v for k, v in (fitted | bond).items()},
                **{f"cut_force_{axis}_N": v for axis, v in zip("xyz", F[t, cut].sum(0), strict=True)},
                **{f"cut_moment_{axis}_N_mm": v for axis, v in zip("xyz", M[t, cut].sum(0), strict=True)},
                max_mount_motion_mm=np.linalg.norm(u[t, site], axis=-1).max(),
                proximal_edge_load_N=np.linalg.norm(F[t, mount[0, :, 0]].sum(0)),
                cut_work_N_mm=cumulative[t],
                balance_residual_N_mm=residual[t],
                peak_balance_fraction=fraction,
                cut_displacement_error_mm=delta,
                force_residual_N=force[t],
                moment_residual_N_mm=moment[t],
                p1_clearance_mm=p1,
                p2_clearance_mm=p2,
                **transfer,
                input_sha256=meta["input_sha256"],
                xplt_sha256=info["files"]["solve.xplt"],
            )


def collect(ref, folder, cases, out):
    if json.loads((folder / "source.json").read_text()) != ref[-1] or json.loads(
        (folder / "batch.json").read_text()
    ) != {"format": 1, "jobs": [c.name for c in cases]}:
        raise ValueError("全体モデルと局所試験の条件が一致しません")
    rows = [r for c in cases for r in measure(ref, folder, c)]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(min(r["p1_clearance_mm"], r["p2_clearance_mm"]) < -1e-6 or r["peak_balance_fraction"] > 0.02 for r in rows):
        raise SystemExit("切り出した腱と骨の交差か仕事誤差の超過を検出しました。出力は診断専用です")
    if ref[-1].get("matched") and any(
        r["layers"] == 2
        and (
            r["max_field_difference_mm"] > 1e-6
            or r["max_parent_force_error_N"] > 0.001
            or r["max_parent_moment_error_N_mm"] > 0.01
        )
        for r in rows
    ):
        raise SystemExit("同一離散化の親子で節点位置または支持反力が不一致です。出力は診断専用です")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--suite", choices=SUITES)
    mode.add_argument(
        "--matched",
        nargs="+",
        type=int,
        choices=(32, 64, 96),
        help="同じ付着条件の全体解から切り出す。最細分割での列数",
    )
    parser.add_argument("--collect", type=Path, help="一次出力と平衡を検査し、新しい CSV を作成")
    args = parser.parse_args()
    if args.matched:
        if len(set(args.matched)) != len(args.matched):
            parser.error("切断位置が重複しています")
        ref, cases = matched_reference(args.parent, args.matched)
    else:
        cases = SUITES[args.suite]
        ref = reference(args.parent, cycle=True, cells=max(c.cells for c in cases))
    if args.collect is None:
        prepare(ref, args.folder, cases)
    else:
        collect(ref, args.folder, cases, args.collect)


if __name__ == "__main__":
    main()
