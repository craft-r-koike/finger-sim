"""連続体上の部位別の接触、滑走、二方向の線維と弾性エネルギー。"""

import numpy as np

from .constitutive import gradients, response
from .metrics import percentile95, weighted_slip
from .sheath import BANDS, FLEXORS

REGIONS = tuple(band.name for band in BANDS) + ("web",)


def partitions(d):
    """主面（鞘内面）の四角形順。A4/C3 も、薄い鞘も、同一面の寄与は計 1。"""
    q = d.pulley_weights.reshape(-1, len(BANDS))
    web = 1 - q.sum(axis=1)
    if not np.isfinite(q).all() or q.min() < 0 or web.min() < -1e-12 or np.any(q.sum(0) == 0):
        raise ValueError("腱鞘の領域配分が不正です")
    return np.column_stack([q, np.maximum(web, 0)])


def contact_regions(d, fields, series, checks, metrics, weights):
    summed = np.zeros((len(d.times), len(REGIONS)))
    error = 0.0
    for tendon in FLEXORS:
        key = "sheath_" + tendon
        surface = 2 * list(d.contacts).index(key) + 1
        raw_load, raw_slip, raw_area = (
            fields["fs " + field, surface][:, :, 0] for field in ("normal load", "normal slip", "contact area")
        )
        load, slip, area = (values @ weights for values in (raw_load, raw_slip, raw_area))
        summed += load
        for name, total in (("normal_N", load), ("area_mm2", area)):
            error = max(error, float(abs(total.sum(1) - series[key + "_" + name]).max()))
        for j, region in enumerate(REGIONS):
            prefix = tendon + "_" + region
            series[prefix + "_normal_N"] = load[:, j]
            series[prefix + "_area_mm2"] = area[:, j]
            mask = weights[:, j] > 0
            part = weights[mask, j]
            series[prefix + "_p95_MPa"] = percentile95(raw_load[:, mask] * part, raw_area[:, mask] * part)
            _, path = weighted_slip(slip[:, j : j + 1], load[:, j], 0)
            series[prefix + "_slip_mm"] = path
            series[prefix + "_contact"] = (load[:, j] > 0).astype(int)
            metrics[prefix + "_cycle_slip_mm"] = float(path[-1])
    checks["sheath_partition"] = dict(ok=error < 1e-5, max_abs_error=error)
    for region, total in zip(REGIONS, summed.T, strict=True):
        series["pulley_" + region + "_normal_N"] = total
        metrics["pulley_" + region + "_peak_normal_N"] = float(total.max())


def material_state(F, basis, modulus, ksi):
    """FEBio 入力と同じ材料の Cauchy 応力、基準体積あたりのエネルギーと伸長比。"""
    E = np.broadcast_to(modulus[:, None], F.shape[:2])
    stress, energy = response(F, basis[:, 0], E, 0.3, 0.0)
    J = np.linalg.det(F)
    stretches = []
    for j in range(2):
        n = F @ basis[:, None, j, :, None]
        sq = (n * n).sum((-1, -2))
        stretches.append(np.sqrt(sq))
        q = np.maximum(0, sq - 1)
        k = ksi[:, j, None]
        energy += k / 3 * np.expm1(q**3)
        stress += (2 * k * q**2 * np.exp(q**3) / J)[..., None, None] * (n @ n.swapaxes(-1, -2))
    return stress, energy, np.stack(stretches, axis=-1)


def elastic_regions(d, fields, series, checks, metrics, weights):
    """両方向の線維量を配分し、骨・板へ返る力は実際の結合節点で評価する。"""
    layer_count = d.case.layers
    block = d.mesh.find("Elements[@name='sheath']")
    ids = np.array([e.text.split(",") for e in block], int) - 1
    coords = np.vstack([part[0] for part in d.pieces.values()])
    ref = coords[ids]
    grad, vol = gradients(ref)
    basis = np.tile(d.pulley_axes.reshape(-1, 2, 3), (layer_count, 1, 1))
    ksi = np.tile(d.pulley_ksi.reshape(-1, 2), (layer_count, 1))
    modulus = np.tile(d.pulley_e.ravel(), layer_count)
    fractions = np.tile(weights, (layer_count, 1))
    domain = list(d.pieces).index("sheath") + 1
    actual = fields["element strain energy", domain][:, :, 0]
    error = 0.0
    # 一つの積分点に異なる二束。A4とC3は異なる方向の線維を指す。
    family = np.divide(ksi, ksi.sum(1, keepdims=True), out=np.zeros_like(ksi), where=ksi.sum(1, keepdims=True) > 0)
    mix = fractions[:, :-1, None] * family[:, None, :]
    for region, j in (("a4", 0), ("c3", 1)):
        k = REGIONS.index(region)
        mix[:, k, 1 - j] = 0
        mix[:, k, j] = fractions[:, k]
    measure = (mix * vol.sum(1)[:, None, None]).sum((0, 2))
    anchors = {}
    for key, band in (
        ("p1", "a1"),
        ("p1", "a2"),
        ("p2", "a4"),
        ("mcp_plate", "a1"),
        ("volar_plate", "a3"),
        ("dip_plate", "a5"),
    ):
        nodes = np.concatenate(d.anchors[key]) if key in d.anchors else d.sheets[key].nodes
        group = np.isin(ids, nodes - 1)
        if key == "p1":
            # 基節骨に剛結した二つの離れた領域を区別する。
            group &= (ref[..., 0] < -30) if band == "a1" else (ref[..., 0] >= -30)
        for side, mask in (("radial", ref[..., 1] > 0), ("ulnar", ref[..., 1] < 0)):
            anchors[f"{band}_{key}_{side}"] = group & mask
    for region in REGIONS:
        series["pulley_" + region + "_energy_N_mm"] = np.empty(len(d.times))
        if region != "web":
            series["pulley_" + region + "_strain"] = np.empty(len(d.times))
    for key in anchors:
        for component in ("elastic_N", "moment_y_N_mm"):
            series[f"sheath_{key}_{component}"] = np.empty(len(d.times))
    for i, displacement in enumerate(fields["displacement", 0]):
        F = np.eye(3) + displacement[ids].astype(float).transpose(0, 2, 1)[:, None] @ grad
        stress, energy, stretch = material_state(F, basis, modulus, ksi)
        cell = (energy * vol).sum(1)
        if not np.isfinite(cell).all() or not np.isfinite(actual[i]).all():
            raise ValueError("腱鞘のひずみエネルギーが非有限です")
        error = max(error, float(abs(cell - actual[i]).max()))
        for region, value in zip(REGIONS, cell @ fractions, strict=True):
            series["pulley_" + region + "_energy_N_mm"][i] = value
        extensions = ((stretch - 1) * vol[..., None]).sum(1)
        mean = (extensions[:, None, :] * mix).sum((0, 2)) / measure
        for band, value in zip(BANDS, mean, strict=True):
            series["pulley_" + band.name + "_strain"][i] = value
        P = stress @ np.linalg.inv(F).swapaxes(-1, -2) * np.linalg.det(F)[..., None, None]
        forces = -np.einsum("egij,egnj,eg->eni", P, grad, vol)
        for key, mask in anchors.items():
            series["sheath_" + key + "_elastic_N"][i] = np.linalg.norm(forces[mask].sum(0))
            pivot = d.dip_centers[i] if key.startswith("a5_") else 0.0
            arm = ref[mask] + displacement[ids[mask]] - pivot
            series["sheath_" + key + "_moment_y_N_mm"][i] = np.cross(arm, forces[mask])[:, 1].sum()
    checks["sheath_energy"] = dict(ok=error < 1e-5, max_error_N_mm=error)
    for band in BANDS:
        metrics["pulley_" + band.name + "_peak_strain"] = float(series["pulley_" + band.name + "_strain"].max())


def evaluate(d, fields, series, checks, metrics):
    weights = partitions(d)
    contact_regions(d, fields, series, checks, metrics, weights)
    elastic_regions(d, fields, series, checks, metrics, weights)
