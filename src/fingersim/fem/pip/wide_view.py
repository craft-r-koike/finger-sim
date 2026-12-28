"""全組織の表面と標点を FEBio の保存状態から再生する単体 HTML。"""

import json
from pathlib import Path

import numpy as np

from .surfaces import boundary
from .viewer import RESOLUTION, encode, numbers

ASSETS = Path(__file__).with_name("viewer")


def packet(trial):
    d = trial.deck
    u = trial.fields["displacement", 0]
    mesh = {}
    for bone, ids in d.bone_ids.items():
        ref, _, tri = d.pieces[bone]
        vertices = ref + u[:, ids - 1]
        mesh[bone] = dict(xyz=encode(vertices), n=len(ids), faces=(tri - ids[0]).ravel().tolist())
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
        mesh[name] = dict(xyz=encode(vertices), n=len(used), faces=tri.ravel().tolist(), quad=q.tolist(), marks=marks)
    keys = (
        "fdp_input_N",
        "fds_each_input_N",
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
    return dict(
        times=numbers(d.times),
        pip=numbers(d.angles),
        dip=numbers(d.dip_angles),
        scale=RESOLUTION,
        pivot=d.dip_centers.tolist(),
        meshes=mesh,
        status=trial.row["status"],
        unloaded=d.case.variant == "unloaded",
        channels={k: numbers(trial.series[k]) for k in keys},
    )


def write_html(path, trial):
    page = (ASSETS / "wide.html").read_text("utf8")
    scene = (ASSETS / "scene.js").read_text("utf8")
    code = (ASSETS / "wide.js").read_text("utf8")
    data = json.dumps(packet(trial), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.write_text(
        page.replace("@@SCENE@@", scene).replace("@@CODE@@", code).replace("@@DATA@@", data), encoding="utf8"
    )
