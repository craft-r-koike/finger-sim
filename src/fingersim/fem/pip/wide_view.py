"""全組織の表面と標点を FEBio の保存状態から再生する単体 HTML。"""

import json
from pathlib import Path

import numpy as np

from .surfaces import boundary
from .viewer import RESOLUTION, encode, numbers

ASSETS = Path(__file__).with_name("viewer")


def meshes(d, u, scale):
    mesh = {}
    for bone, ids in d.bone_ids.items():
        ref, _, tri = d.pieces[bone]
        vertices = ref + u[:, ids - 1]
        mesh[bone] = dict(xyz=encode(vertices, scale), n=len(ids), faces=(tri - ids[0]).ravel().tolist())
    for name, s in d.sheets.items():
        ids = s.nodes.ravel()
        ref = s.reference.reshape(-1, 3)
        used, q, tri, _ = boundary(s.nodes.shape)
        # 側壁の中間層も含め、解析の表面検査と同じ四分割で描く。
        vertices = ref[used] + u[:, ids[used] - 1]
        inverse = np.full(len(ids), -1, int)
        inverse[used] = np.arange(len(used))
        marks = []
        support = name.startswith(("volar_plate", "collateral_", "dip_plate", "dip_collateral_"))
        if support or name.startswith(("fd", "edc", "central", "terminal", "band_", "orl_", "retinaculum")):
            grid = inverse.reshape(s.nodes.shape)
            spacing = max(1, round(2.8 / np.mean(np.linalg.norm(np.diff(s.reference[1], axis=1), axis=-1))))
            if support:
                spacing = 2
            for i in range(1, grid.shape[-1] - 1, spacing):
                loop = np.r_[grid[0, :, i], grid[1:, -1, i], grid[-1, -2::-1, i], grid[-2:0:-1, 0, i]]
                marks.extend(np.column_stack((loop, np.roll(loop, 1))).ravel().tolist())
        mesh[name] = dict(
            xyz=encode(vertices, scale), n=len(used), faces=tri.ravel().tolist(), quad=q.tolist(), marks=marks
        )
        if "fds" in d.sheets:
            # 参照配置で一度だけ選ぶ。追跡点は節点の局所番号を保存し全フレームで維持。
            marks_x = {"fdp": 4.0, "terminal": 24.5, "central": -12.0}
            grid = inverse.reshape(s.nodes.shape)
            if name in marks_x:
                layer = 0 if name == "fdp" else -1
                i = int(np.argmin(abs(s.reference[layer, 0, :, 0] - marks_x[name])))
                mesh[name]["tracker"] = [int(grid[layer, 0, i])]
            if name in ("volar_plate", "dip_plate"):
                mesh[name]["tracker"] = grid[1, 0].tolist()
        if name == "sheath":
            mesh[name].update(sheath_surface(d, inverse.reshape(s.nodes.shape), q, tri))
    return mesh


def sheath_surface(d, grid, q, tri):
    """同じ HEX8 の外面に材料線分を描く。端点は双一次面の形状関数で全時刻に追随する。"""
    from .sheath_metrics import partitions

    weight = partitions(d)
    region = weight.argmax(1)
    # 順に内面・外面・四側壁。側壁の所属は隣接する要素から取る。
    a = region.reshape(d.pulley_e.shape)
    # boundary() は 4 側壁を別々に列挙する。
    owners = np.concatenate(
        [region, region, *(np.tile(b, grid.shape[0] - 1) for b in (a[0], a[-1], a[:, 0], a[:, -1]))]
    )
    if len(owners) != len(q) or len(tri) != 4 * len(q):
        raise ValueError("腱鞘の面の所属が一致しません")
    ref = d.sheets["sheath"].reference[-1]
    marks = []
    for i, j, k in zip(*np.nonzero(d.pulley_ksi > 1), strict=True):
        pts = ref[i : i + 2, j : j + 2]
        jac = np.column_stack((np.diff(pts, axis=1).mean((0, 1)), np.diff(pts, axis=0).mean((0, 1))))
        coeff = np.linalg.lstsq(jac, d.pulley_axes[i, j, k], rcond=None)[0]
        u, v = coeff / np.max(abs(coeff)) * 0.43
        ids = grid[0, i : i + 2, j : j + 2].ravel()
        marks.append([*map(int, ids), round(float(u), 4), round(float(v), 4)])
    return dict(owners=owners.tolist(), fibers=marks)


def packet(trial):
    d = trial.deck
    u = trial.fields["displacement", 0]
    # 近位延長によって大きな滑走時は x が −65 mm を越えうる。
    scale = 250 if "sheath" in d.sheets else RESOLUTION
    mesh = meshes(d, u, scale)
    keys = (
        "fdp_input_N",
        "fds_total_input_N" if "fds" in d.sheets else "fds_each_input_N",
        "edc_input_N",
        "central_junction_N",
        "central_junction_dx_mm",
        "band_radial_junction_N",
        "band_ulnar_junction_N",
        "volar_plate_moment_N_mm",
        "pip_collaterals_moment_N_mm",
        "pip_support_moment_N_mm",
        "dip_plate_moment_N_mm",
        "dip_collaterals_moment_N_mm",
        "fdp_a3_slip_mm",
        "fdp_a4_slip_mm",
        "terminal_p2_slip_mm",
    )
    if "fds" in d.sheets:
        keys += ("fds_radial_junction_N", "fds_ulnar_junction_N", "volar_plate_edge_strain", "dip_plate_edge_strain")
    if "sheath" in d.sheets:
        keys += tuple(k for k in trial.series if k.startswith("pulley_") and k.endswith(("_normal_N", "_strain")))
    excess = [
        v["first_excess_s"]
        for k, v in (trial.checks or {}).items()
        if "sheath" in k and v.get("first_excess_s") is not None
    ]
    diagnostic = {}
    if d.case.penetration_penalty is not None:
        diagnostic = dict(
            penalty=d.case.penetration_penalty,
            gap=numbers(trial.series["sheath_peak_overlap_mm"]),
            normal=numbers(trial.series["sheath_total_normal_N"]),
            corner=numbers(trial.series["sheath_min_corner_ratio"]),
        )
    return dict(
        times=numbers(d.times),
        pip=numbers(d.angles),
        dip=numbers(d.dip_angles),
        scale=scale,
        pivot=d.dip_centers.tolist(),
        meshes=mesh,
        status=trial.row["status"],
        **({"penetration": diagnostic} if diagnostic else {}),
        **({"first_excess_s": min(excess)} if excess else {}),
        unloaded=d.case.variant == "unloaded",
        channels={k: numbers(trial.series[k]) for k in keys},
    )


def write_assembly(path, d):
    from .sheath import registration

    page = (ASSETS / "assembly.html").read_text("utf8")
    scene = (ASSETS / "scene.js").read_text("utf8")
    code = (ASSETS / "sheath.js").read_text("utf8")
    mesh = meshes(d, np.zeros((1, d.n, 3)), RESOLUTION)
    for m in mesh.values():
        m.pop("marks", None)
    data = json.dumps(
        dict(meshes=mesh, scale=RESOLUTION, **registration(d)),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    script = (ASSETS / "assembly.js").read_text("utf8")
    path.write_text(
        page.replace("@@SCENE@@", scene)
        .replace("@@SHEATH@@", code)
        .replace("@@CODE@@", script)
        .replace("@@DATA@@", data),
        encoding="utf8",
    )


def write_html(path, trial):
    page = (ASSETS / "wide.html").read_text("utf8")
    scene = (ASSETS / "scene.js").read_text("utf8")
    code = (ASSETS / "wide.js").read_text("utf8")
    if "sheath" in trial.deck.sheets:
        code = (ASSETS / "sheath.js").read_text("utf8") + "\n" + code
    data = json.dumps(packet(trial), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(
        page.replace("@@SCENE@@", scene).replace("@@CODE@@", code).replace("@@DATA@@", data), encoding="utf8"
    )
