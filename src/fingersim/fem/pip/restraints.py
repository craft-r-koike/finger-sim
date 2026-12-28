"""自由な PIP をまたぐ受動組織。無荷重の形状と付着だけを指定する。"""

from __future__ import annotations

import numpy as np

from . import constitutive
from .model import face

PLATE = "volar_plate"
COLLATERALS = ("collateral_radial", "collateral_ulnar")
PASSIVE = (PLATE, *COLLATERALS)


def plate_grid():
    """骨頭と屈筋の間。近位縁の両翼を基節骨、遠位縁を中節骨に結合する。"""
    # 浅指屈筋腱の外縁をまたぐ部分に接触の標本を増やす。
    half = np.r_[0, 0.55, 1.10, 1.65, np.linspace(1.8, 2.6, 9), 2.75, 3.3]
    x, y = np.meshgrid(np.linspace(-6.0, 4.1, 21), np.r_[-half[:0:-1], half])
    z = -3.58 + 1.96 * (np.minimum(x + 1.3, 0) / 4.7) ** 2
    z -= 0.54 * (y / 3.3) ** 2 * np.exp(-(((x + 0.25) / 3.15) ** 2))
    top = np.stack([x, y, z], -1)
    return top, top - [0, 0, 0.36]


def collateral_grid(side):
    """基節骨頭の側面から中節骨底へ広がる帯。両側で外向きの面をそろえる。"""
    u, t = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 9))
    if side < 0:
        t = t[::-1]
    x = -0.25 + 5.1 * u
    z = (1 - u) * (0.55 - 2.45 * t) + u * (-0.1 - 2.75 * t)
    proximal = (5.68 if side > 0 else 5.06) + 0.15 * t
    distal = 6.15 - 1.05 * t**2 if side > 0 else 5.55 - 0.78 * t**2
    y = side * ((1 - u) * proximal + u * distal + 0.20 * np.sin(np.pi * u))
    inner = np.stack([x, y, z], -1)
    return inner + [0, side * 0.40, 0], inner


def add_restraints(d, supports):
    if supports in ("all", "plate"):
        top, back = plate_grid()
        scale = d.drive.plate_scale
        plate = d.sheet(PLATE, top, 0.36, e=0.4, ksi=110 if scale == 1 else 110 * scale, back=back)
        wings = np.flatnonzero(abs(top[:, 0, 1]) >= 2.2)
        d.mount(plate, (wings, 0), 0)
        d.mount(plate, (slice(None), -1), 1)
        for name in ("p1", "p2"):
            # 柔らかい基質から計算される法線ペナルティだけを補正する。
            d.pair("plate_" + name, face(plate), (d.triangles[name], False), penalty_scale=4)
        fds = np.vstack([d.sheets["fds_" + s].surface().reshape(-1, 4) for s in ("radial", "ulnar")])
        # 幅の狭い腱を主面にし、掌側板の広い面上で投影先を探索する。
        if d.drive.plate_contact == "fds":
            d.pair("plate_fds", (fds, False), face(plate, True), mu=d.case.mu)
        else:
            d.pair("plate_fds", face(plate, True), (fds, False), mu=d.case.mu, penalty_scale=3)
    if supports in ("all", "collaterals"):
        for name, side in zip(COLLATERALS, (1, -1), strict=True):
            top, back = collateral_grid(side)
            scale = d.drive.collateral_scale
            ligament = d.sheet(name, top, 0.40, e=0.35, ksi=55 if scale == 1 else 55 * scale, back=back)
            d.mount(ligament, (slice(None), 0), 0)
            d.mount(ligament, (slice(None), -1), 1)
        inside = np.vstack([d.sheets[key].surface(True).reshape(-1, 4) for key in COLLATERALS])
        for name in ("p1", "p2"):
            d.pair("collateral_" + name, (inside, False), (d.triangles[name], False), penalty_scale=4)
        outer = np.vstack([d.sheets[key].surface().reshape(-1, 4) for key in COLLATERALS])
        ret = np.vstack([d.sheets["retinaculum_" + side].surface(True).reshape(-1, 4) for side in ("radial", "ulnar")])
        d.pair("collateral_retinaculum", (outer, False), (ret, False), penalty_scale=4)


def distal_response(deck, fields, name, *, centers=None):
    """骨の付着端に返るモーメント、線維伸びとエネルギー誤差。"""
    return attachment_response(deck, fields, name, centers=centers)[1:]


def attachment_response(deck, fields, name, *, centers=None, proximal=False):
    """指定端（既定は遠位端）の弾性力を、変位と材料則から仮想仕事で復元する。

    付着端に直接作用する接触力と質量項は含めない。+y は屈曲側。
    """
    sheet = deck.sheets[name]
    block = deck.mesh.find(f"Elements[@name='{name}']")
    conn = np.array([element.text.split(",") for element in block], dtype=int) - 1
    edge = np.isin(conn, sheet.nodes[:, :, 0 if proximal else -1] - 1)
    selected = np.flatnonzero(edge.any(1))
    ids, fixed = conn[selected], edge[selected]
    ref = np.concatenate([part[0] for part in deck.pieces.values()])[ids]
    grad, volume = constitutive.gradients(ref)
    start, end, params = constitutive.material(deck.mat.find(f"material[@name='{name}']"))
    axis = ref[:, end] - ref[:, start]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    domain = list(deck.pieces).index(name) + 1
    observed = fields["element strain energy", domain][:, selected, 0]
    resultant, torque, stretch, errors = [], [], [], []
    for step, displacement in enumerate(fields["displacement", 0]):
        u = displacement[ids].astype(float)
        F = np.eye(3) + u.transpose(0, 2, 1)[:, None] @ grad
        stress, energy = constitutive.response(F, axis, *params)
        # -∂W/∂x。同一節点に隣接する全要素の寄与を加える。
        P = (stress @ np.linalg.inv(F).swapaxes(-1, -2)) * np.linalg.det(F)[..., None, None]
        forces = -np.einsum("egij,egnj,eg->eni", P, grad, volume)
        resultant.append(forces[fixed].sum(0))
        center = 0 if centers is None else centers[step]
        moment = np.cross((ref + u)[fixed] - center, forces[fixed]).sum(0)
        torque.append(moment[1])
        stretch.append(np.max(np.linalg.norm(F @ axis[:, None, :, None], axis=2)))
        errors.append(abs((energy * volume).sum(1) - observed[step]).max())
    return np.asarray(resultant), np.asarray(torque), np.asarray(stretch), float(max(errors))
