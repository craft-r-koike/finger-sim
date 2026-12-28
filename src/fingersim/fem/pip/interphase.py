"""中央索の骨側支持だけを変える局所立体。付着層の厚みと剛性は感度試験用。"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from .. import jobs
from .geometry import footprints, rotate
from .mechanics import history
from .model import PipCase, PipDeck, make_pip
from .submodel import PARENT, LocalCase, cut_motion, plot_fields
from .support import add_layer
from .support import bone_side as bone_side

MOUNT = replace(PARENT, central_mount="footprint")


@dataclass(frozen=True)
class Bond:
    layers: int  # 腱の厚さ方向の層数
    support: int  # 骨側の仮想層。0 は同じ下面を直接固定
    modulus: int  # MPa。0 は直接固定
    cells: int = 32  # 停止縁から切断面までの要素数
    stride: int = 1  # 初期形状と境界運動を同率で間引く

    def __post_init__(self):
        if self.cells not in (32, 64, 96) or self.stride not in (1, 2, 4) or self.layers not in (2, 4, 8):
            raise ValueError("局所モデルの分割が対象範囲外です")
        if (
            self.support not in (0, 1, 2, 4, 8)
            or self.modulus not in (0, 3, 6, 12)
            or bool(self.support) != bool(self.modulus)
        ):
            raise ValueError("骨側を固定する場合に限り付着層を省きます")

    @property
    def name(self):
        return f"t{self.layers}-b{self.support}-E{self.modulus}-c{self.cells}-s{self.stride}"


@cache
def footprint_grid():
    grid = make_pip(MOUNT).sheets["central"].reference.copy()
    grid.flags.writeable = False
    return grid


def matched_cases(parent, cells):
    """全体系と同じ骨側支持を切り出す。列数は最細分割換算。"""
    c = parent
    if c != replace(
        MOUNT,
        level=c.level,
        section_order=4,
        tensor_penalty=True,
        support_layers=c.support_layers,
        support_resolution=c.support_resolution,
        support_modulus=6 if c.support_layers else 0,
    ) or c.support_layers not in (0, 2):
        raise ValueError("区間 4 点・腱 2 層、直接または弾性 2 層の全付着立体が必要です")
    return [Bond(n, c.support_layers, c.support_modulus, length, 4 >> c.level) for length in cells for n in (2, 4, 8)]


def matched_reference(folder, cells):
    """解き直した全体モデルの無接触域、切断面変位、骨への荷重を P2 座標系に戻す。"""
    meta = json.loads((folder / "case.json").read_text())
    c = PipCase(**meta["case"])
    cases = matched_cases(c, cells)
    jobs.verify_registration(folder, meta)
    trial = jobs.read_trial(folder, c, meta)
    if trial.fields and "normal_gap" not in trial.checks:
        from .normal import inspect_trial

        inspect_trial(trial)
    if trial.row["status"] != "completed":
        raise ValueError("付着面を含む親モデルが単独検査を通過していません")
    d, f = trial.deck, trial.fields
    ix = d.base_indices
    tilt = -d.angles[ix]
    rows, cols = np.array(d.sheets["central"].nodes.shape[1:]) - 1
    depth = max(cells) // cases[0].stride + c.footprint_cells
    for group in (1, 3):
        load = f["fs normal load", group][:, : rows * cols, 0].reshape(-1, rows, cols)
        if np.any(load[:, :, -depth:]):
            raise ValueError("切断位置から先に骨接触荷重があります")
    positions = history(d, f, with_support=True)
    x = rotate(positions["central"][ix, :, :, -depth - 1 :], tilt[:, None, None, None])
    data = {"central": x}
    if c.support_layers:
        support = data["interface"] = rotate(positions["interface"][ix], tilt[:, None, None, None])
        fixed = d.attachment.nodes[0]
    else:
        support = x[:, :, :, -1 - c.footprint_cells :]
        fixed = d.sheets["central"].nodes[0, :, -1 - c.footprint_cells :]
    bottom = support[:, 0].reshape(len(ix), -1, 3)
    if np.linalg.norm(bottom - bottom[0], axis=-1).max() > 1e-6:
        raise ValueError("付着部の拘束面が骨の剛体運動と異なります")
    force = -f["reaction forces", 0][ix][:, fixed.ravel() - 1].astype(float)
    force = rotate(force, tilt[:, None])
    data["force"] = force.sum(1)
    data["moment"] = np.cross(bottom - footprints()["central"].grid()[3, 0], force).sum(1)
    source = dict(
        matched=True,
        parent=c.key,
        parent_status=trial.row["status"],
        parent_support=c.support_layers,
        input_sha256=meta["input_sha256"],
        xplt_sha256=trial.row["xplt_sha256"],
        stride=cases[0].stride,
        rows=int(rows),
        columns=max(cells),
        last_flexion_deg=90,
        contact_load_N=0.0,
    )
    if c.support_resolution != 8:
        source["support_resolution"] = c.support_resolution
    return (data, d.angles[ix], d.times[ix], source), cases


def bond_mesh(d, tendon, c, *, fitted=False, subdivisions=8):
    """旧局所試験の支持面は骨へ節点投影する。全体系は節点間のすき間も確保。"""
    start = c.cells // c.stride
    if not c.support:
        return tendon.nodes[:1, :, start:]
    return add_layer(d, tendon, start, c.support, c.modulus, fitted=fitted, subdivisions=subdivisions).nodes


def build(ref, c, *, exchange=False, support_resolution=None):
    parent, angles, times, meta = ref
    if c.cells > meta["columns"] or meta["last_flexion_deg"] != 90 or meta["contact_load_N"]:
        raise ValueError("切断面から先が無接触の 90° 往復が必要です")
    deck = PipDeck(LocalCase(times, angles, c.layers, "eas"))
    q = c.stride
    matched = meta.get("matched", False)
    n = meta.get("support_resolution", 8)
    if support_resolution is None:
        support_resolution = n if c.support else 8
    if type(support_resolution) is not int or support_resolution not in (8, 128, 2048):
        raise ValueError("支持面の区間分割が不正です")
    if (support_resolution != 8 and not c.support) or (support_resolution != n and not exchange):
        raise ValueError("支持面の区間分割を変更できるのは付着層を交換する試験のみです")
    if exchange and not matched:
        raise ValueError("固定法の交換には同じ初期形状と切断位置が必要です")
    if matched:
        if q != meta["stride"] or (
            not exchange and (c.support != meta["parent_support"] or (c.support and c.modulus != 6))
        ):
            raise ValueError("支持条件または面内分割が親モデルと異なります")
        start = -1 - (c.cells + MOUNT.footprint_cells) // q
        geom = parent["central"][0, :, :, start:]
        cut = parent["central"][:, :, :, start]
    else:
        geom = footprint_grid()[:, ::q, -(c.cells + MOUNT.footprint_cells + 1) :: q]
        # 親の同一材料点で定義された切断面に限定する。支持縁では新しい下面の法線を許す。
        cut = parent[:, :, ::q, -1 - c.cells]
    if not np.allclose(geom[:, :, 0], cut[0], atol=1e-9, rtol=0):
        raise ValueError("全体と局所で切断面の初期位置が異なります")
    s = deck.sheet("central", geom[-1], 0.62, back=geom[0])
    ids = bond_mesh(deck, s, c, fitted=matched, subdivisions=support_resolution)
    if matched:
        if not np.allclose(s.reference[:: c.layers // 2], geom, atol=1e-10, rtol=0):
            raise ValueError("親子で中央索の基準位置が異なります")
        if c.support and c.support == meta["parent_support"] and support_resolution == n:
            X = np.concatenate([part[0] for part in deck.pieces.values()])
            if not np.allclose(X[ids - 1], parent["interface"][0], atol=1e-10, rtol=0):
                raise ValueError("親子で付着層の基準位置が異なります")
    for axis in "xyz":
        deck.move(ids[0].ravel(), axis, 0)
    a = np.linspace(0, 2, c.layers + 1)
    i = np.minimum(1, a.astype(int))
    u = cut - cut[0]
    w = (a - i)[None, :, None, None]
    motion = (1 - w) * u[:, i] + w * u[:, i + 1]
    cut_motion(deck, s.nodes[:, :, 0], motion)
    plot_fields(deck, "hex")
    return deck, ids, motion
