"""全体系の中央索と支持層。接合面を含む材料域を P2 座標に戻して局所立体と同じ量を測る。"""

from __future__ import annotations

import numpy as np

from . import bond_stress, constitutive, junction, volume
from .geometry import rotate
from .pressure import pressure_interval


def volume_minimum(material, cells, det, mask):
    """指定域の体積比。最小値の上界を与える位置は独立に微分して確かめる。"""
    minimum = volume.bound(material.base_det[mask], det[mask])
    idx = np.flatnonzero(mask)[minimum.index]
    r = minimum.location
    weights = 1 + (2 * r - 1) * constitutive.CORNERS
    dN = constitutive.CORNERS * weights[:, [1, 2, 0]] * weights[:, [2, 0, 1]] / 8
    a, b = material.reference[idx], cells[idx]
    value = np.linalg.det((b - b[0]).T @ dN) / np.linalg.det((a - a[0]).T @ dN)
    if not abs(value - minimum.upper) <= 1e-10:
        raise ValueError("体積比の検算に不一致があります")
    i, j, k = material.indices[idx] + r[::-1]
    n, m, h = material.shape
    return dict(
        full_lower_J=minimum.lower,
        full_upper_J=minimum.upper,
        full_depth=i / n,
        full_across=j / m,
        full_from_rim=(k - material.origin) / (h - material.origin),
    )


def profile_fields(material, x, mask, law, factors):
    """積分点の統計と要素内部を含む最小体積比。付着縁と切り出した全域を区別する。"""
    stats, (J, _, shear, W) = material.profile_rows(x, *law, factors, mask)
    cells = x[material.cells]
    det, integral = volume.determinants(cells)
    stats.update(volume_minimum(material, cells, det, mask))
    whole = stats.copy() if mask.all() else volume_minimum(material, cells, det, np.ones_like(mask))
    if (
        not np.allclose(J, integral / material.base_vol, atol=2e-10, rtol=2e-10)
        or stats["full_lower_J"] > J[mask].min() + 1e-10
        or whole["full_lower_J"] > min(J.min(), stats["full_upper_J"]) + 1e-10
    ):
        raise ValueError("体積比と積分点の検算が一致しません")
    whole = {k: v for k, v in whole.items() if k.startswith("full_")}
    whole.update(whole_min_J=J.min(), whole_energy_N_mm=np.sum(W * material.volume))
    field = {
        "gauss_J": J.min(1).reshape(material.shape).min(0),
        "shear_MPa": shear.max(1).reshape(material.shape).max(0),
        "energy_N_mm": (W * material.volume).sum(1).reshape(material.shape).sum(0),
    }
    return stats, whole, field


def tail_contact(trial, step, count, fields):
    """最後の 5.11875 mm と停止面 1.5 mm。組織全体の P95 とは別に保存する。"""
    d, f = trial.deck, trial.fields
    c = d.case
    q = d.sheets["central"]
    rows, columns = np.subtract(q.nodes.shape[1:], 1)
    result = {}
    for k, (name, ((faces, bottom), _)) in enumerate(d.contacts.items()):
        if bottom or not np.array_equal(faces.reshape(-1, 4)[: rows * columns], q.surface(True).reshape(-1, 4)):
            raise ValueError("背側の主面の向きまたは順番が一致しません")
        group = 2 * k + 1
        area, load = [
            f["fs " + key, group][step, : rows * columns, 0].astype(float).reshape(rows, columns)[:, -count:]
            for key in ("contact area", "normal load")
        ]
        rank = pressure_interval(area.ravel(), load.ravel())
        for key, values in (("area_mm2", area), ("load_N", load)):
            fields.setdefault(name[:2] + "_tail_" + key, []).append(values)
        record = dict(
            load_N=load.sum(),
            area_mm2=area.sum(),
            p95_MPa=rank and rank["p95_MPa"],
            face=rank and rank["face_id"],
            covered_N=load[:, -c.footprint_cells :].sum(),
        )
        result.update({name[:2] + "_tail_" + n: v for n, v in record.items()})
    return result


class Attachment:
    def __init__(self, d, order=8):
        c = d.case
        if d.attachment is None or c.volar or not c.layers or c.reverse or c.dynamic or c.mu or c.variant != "intact":
            raise ValueError("中節骨に弾性層で支持された背側立体が必要です")
        self.width = 2**c.level
        self.origin = 24 * self.width
        self.length = self.origin + c.footprint_cells
        self.X = X = np.concatenate([p[0] for p in d.pieces.values()])
        self.grid = g = d.sheets["central"].nodes[:, :, -1 - self.length :] - 1
        self.mount = b = d.attachment.nodes - 1
        if g.shape[1:] != (12 * self.width + 1, 32 * self.width + 1) or not np.array_equal(
            g[0, :, self.origin :], b[-1]
        ):
            raise ValueError("接合部の材料格子が一致しません")
        self.support = junction.Geometry(
            X,
            bond_stress.elements(b).reshape(-1, 8),
            b,
            grade=c.support_grade,
            compression=c.support_compression,
            distortion=c.support_distortion,
        )
        self.tendon = junction.Geometry(X, bond_stress.elements(g).reshape(-1, 8), g, origin=self.origin)
        for block in (self.support, self.tendon):
            block.base_det, block.base_vol = volume.determinants(block.reference)
            volume.bound(block.base_det, block.base_det)
        self.factors = self.support.profile(c.support_profile)
        E = constitutive.domain_material(d, "interface")[2][0]
        if not np.allclose(c.support_modulus * self.factors, E, atol=1e-11, rtol=1e-11):
            raise ValueError("支持層の材料分布の不一致です")
        self.interface = bond_stress.Interface(
            X, g, b, c.support_profile, c.support_modulus, order, support=self.support
        )
        self.order = order
        self.modulus = c.support_modulus

    def history(self, trial, rows, arrays):
        d, f = trial.deck, trial.fields
        fields = {}
        records = []
        for step, row in enumerate(rows):
            x = rotate(self.X + f["displacement", 0][step], -d.angles[step])
            if (
                not np.allclose(x[self.mount[-1]], arrays["tendon_position"][step], atol=1e-10, rtol=0)
                or not np.allclose(x[self.mount[0]], arrays["bone_position"][step], atol=1e-10, rtol=0)
                or row["step"] != step
                or row["time"] != d.times[step]
            ):
                raise ValueError("付着域の配置または時刻が不正です")
            info = tail_contact(trial, step, self.length, fields)
            for label, block, factor, law in (
                ("rim", self.tendon, np.ones_like(self.tendon.volume), (6.0, 144.0)),
                ("support", self.support, self.factors, (self.modulus, 0.0)),
            ):
                col = block.indices[:, 2]
                mask = col >= 0 if label == "support" else (col >= self.origin - self.width) & (col < self.origin)
                values, whole, data = profile_fields(block, x, mask, law, factor)
                info.update({label + "_" + n: v for n, v in values.items()})
                domain = "central" if label == "rim" else "support"
                info.update({domain + "_" + n: v for n, v in whole.items()})
                for key, value in data.items():
                    fields.setdefault(domain + "_" + key, []).append(value)
            if (
                abs(row["minimum_support_J"] - info["support_min_J"]) > 1e-8
                or abs(row["from_stress_field_N_mm"] - info["support_whole_energy_N_mm"]) > 1e-9
            ):
                raise ValueError("P2 座標に戻した材料の検算が一致しません")
            positive = min(info["central_full_lower_J"], info["rim_full_lower_J"], info["support_full_lower_J"]) > 0
            if positive:
                da, n, a, b = self.interface.vectors(x)
                total = arrays["tendon_force"][step].sum((0, 1))
                stress = bond_stress.compare(da, n, a, b, total)
                jump = (da * np.sum((a - b) ** 2, -1)).sum(1).reshape(self.interface.shape)
                info.update({"trace_" + k: v for k, v in stress.items()})
                frac = jump[:, : self.width].sum() / jump.sum() if jump.sum() > 1e-18 else None
                info.update(rim_jump_fraction=frac)
            else:
                jump = np.full(self.interface.shape, np.nan)
            fields.setdefault("jump_sq", []).append(jump)
            for key, grid in (("central", self.grid), ("support", self.mount)):
                fields.setdefault(key + "_x", []).append(x[grid])
            records.append(dict(**row, trace_order=self.order, positive=positive, **info))
        fields = {key: np.asarray(seq) for key, seq in fields.items()}
        fields.update(
            central_X=self.X[self.grid], support_X=self.X[self.mount], support_E_MPa=self.modulus * self.factors
        )
        return records, fields
