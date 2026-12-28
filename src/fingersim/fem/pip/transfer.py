"""中央索の面付着で、腱・支持層・骨の三者の間で伝達される力と仕事を照合する。"""

from __future__ import annotations

import numpy as np

from .constitutive import domain_material, gradients, response
from .geometry import rotate
from .mechanics import work_steps


class AttachmentElements:
    """節点を共有する HEX8 の基準勾配を保存。応力から節点での内力を再構成する。"""

    def __init__(self, reference, cells, selected, law, *, entire=False):
        a, b, self.law = law
        self.nodes = np.asarray(selected)
        if np.unique(self.nodes).size != self.nodes.size:
            raise ValueError("節点の重複があります")
        indices = np.full(len(reference), -1, dtype=int)
        indices[self.nodes] = np.arange(self.nodes.size).reshape(self.nodes.shape)
        self.cells = cells if entire else cells[(indices[cells] >= 0).any(1)]
        index = indices[self.cells]
        self.take = index >= 0
        self.index = index[self.take]
        if np.unique(self.index).size != self.nodes.size:
            raise ValueError("付着部の節点が要素に含まれていません")
        X = reference[self.cells]
        self.direction = X[:, b] - X[:, a]
        self.direction /= np.linalg.norm(self.direction, axis=-1, keepdims=True)
        self.grad, self.dv = gradients(X)

    def elastic(self, displacement):
        F = np.eye(3) + displacement[self.cells].astype(float).transpose(0, 2, 1)[:, None] @ self.grad
        J = np.linalg.det(F)
        stress, W = response(F, self.direction, *self.law)
        # P = J σ F⁻ᵀ。各要素の W の位置微分を共有節点に加算する。
        P = stress @ np.linalg.inv(F).swapaxes(-1, -2) * (J * self.dv)[..., None, None]
        forces = np.einsum("egij,egaj->eai", P, self.grad)
        out = np.zeros((self.nodes.size, 3))
        np.add.at(out, self.index, forces[self.take])
        energy = np.sum(W * self.dv)
        if not np.isfinite(out).all() or not np.isfinite(energy):
            raise ValueError("付着部の内力・ひずみエネルギーが不正です")
        return out.reshape(*self.nodes.shape, 3), energy, J.min()


def block(d, name, reference, nodes):
    elements = d.mesh.find(f"Elements[@name='{name}']")
    if elements is None or elements.get("type") != "hex8":
        raise ValueError("面付着の立体要素が必要です")
    cells = np.array([e.text.split(",") for e in elements], dtype=int) - 1
    return AttachmentElements(reference, cells, nodes, domain_material(d, name), entire=name == "interface")


def virtual_masks(n, *, coordinates=None):
    """元の停止範囲 1.5 mm に対する共通の仮想変位。節点を含めるか除くかで領域を変えない。"""
    if n < 8:
        raise ValueError("長手材料座標の八分点が必要です")
    s = np.arange(n + 1) / n if coordinates is None else np.asarray(coordinates, float)
    if (
        s.shape != (n + 1,)
        or s[0] != 0
        or s[-1] != 1
        or not (np.diff(s) > 0).all()
        or not np.isin(np.arange(9) / 8, s).all()
    ):
        raise ValueError("長手材料座標の八分点が必要です")
    return {"eighth": np.maximum(1 - 8 * s, 0), "quarter": np.maximum(1 - 4 * s, 0), "half": np.maximum(1 - 2 * s, 0)}


def resultants(force, position, origin):
    """全て P2 座標系。列ごとの力とモーメントを幅方向で合計する。"""
    if (
        force.shape != position.shape
        or force.ndim != 4
        or force.shape[-1] != 3
        or not np.isfinite(position).all()
        or not np.isfinite(force).all()
    ):
        raise ValueError("貼付面の変位と節点力を確認してください")
    load = force.sum(1)
    moment = np.cross(position - origin, force).sum(1)
    if not np.allclose(
        moment[..., 1],
        ((position[..., 2] - origin[2]) * force[..., 0] - (position[..., 0] - origin[0]) * force[..., 2]).sum(1),
        atol=1e-13,
        rtol=1e-13,
    ):
        raise ValueError("付着面の回転に対する仕事が一致しません")
    data = {}
    for k, axis in enumerate("xyz"):
        f = load[..., k]
        data[f"force_{axis}_N"] = f.sum(1)
        data[f"moment_{axis}_N_mm"] = moment[..., k].sum(1)
        data[f"rim_{axis}_N"] = f[:, 0]
        for label, v in virtual_masks(f.shape[1] - 1).items():
            data[f"{label}_{axis}_N"] = f @ v
    # z 方向の合力だけでは、正負の反力が相殺し曲げを受け持つことが分からない。
    data["z_plus_N"] = np.maximum(load[..., 2], 0).sum(1)
    data["z_minus_N"] = np.minimum(load[..., 2], 0).sum(1)
    data["moment_y_from_x_N_mm"] = ((position[..., 2] - origin[2]) * force[..., 0]).sum((1, 2))
    data["moment_y_from_z_N_mm"] = -((position[..., 0] - origin[0]) * force[..., 2]).sum((1, 2))
    return load, moment, data


def energy_work(top, positions, energy):
    """中節骨に対して静止した系で、腱から支持層に流入した仕事を検算する。"""
    increments = work_steps(top.reshape(len(top), -1, 3), positions.reshape(len(top), -1, 3))
    amount = np.abs(increments).sum()
    work = np.r_[0, np.cumsum(increments)]
    residual = work - energy + energy[0]
    if not (amount > 0 and np.isfinite(amount) and np.isfinite(residual).all()):
        raise ValueError("支持層の仕事が検査できません")
    return work, residual, np.max(abs(residual)) / amount


def frame(points, angles):
    """非慣性項のない準静的試験の P2 座標系。"""
    return rotate(points, -angles[:, None, None])


def path_error(reference, measured, angles, knots, times):
    """指定点では剛体円弧に一致する。補助時刻の規定変位は両指定点を結ぶ弦。"""
    support_times, support_angles = knots
    right = np.searchsorted(support_times, times).clip(1, len(support_times) - 1)
    left = right - 1
    t = ((times - support_times[left]) / (support_times[right] - support_times[left]))[:, None, None, None]
    before = rotate(reference, support_angles[left, None, None])
    after = rotate(reference, support_angles[right, None, None])
    exact = frame((1 - t) * before + t * after, angles)
    return (
        np.linalg.norm(measured - exact, axis=-1).max(axis=(1, 2)),
        np.linalg.norm(exact - reference, axis=-1).max(axis=(1, 2)),
    )
