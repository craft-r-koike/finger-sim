"""PIP の HEX8。保存された変位と参照配置から各積分点の応力とエネルギーを検算する。"""

from __future__ import annotations

import numpy as np

from .model import COMPRESSION, DISTORTION, STOPS

CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
COMPONENTS = ("xx", "yy", "zz", "xy", "yz", "xz")


def gradients(reference):
    """三重線形補間の ∂N/∂X と基準体積の重み。配列の順は要素、積分点、節点、成分。"""
    natural = CORNERS / np.sqrt(3)
    factors = 1 + natural[:, None] * CORNERS
    diff = CORNERS * factors[:, :, [1, 2, 0]] * factors[:, :, [2, 0, 1]] / 8
    jacobian = reference.transpose(0, 2, 1)[:, None] @ diff
    volume = np.linalg.det(jacobian)
    if np.any(volume <= 0) or not np.isfinite(volume).all():
        raise ValueError("基準 HEX8 の体積が正になりません")
    return diff @ np.linalg.inv(jacobian), volume


def _fiber_column(F, axis):
    """従来の要素単位の軸と、各積分点で定義した材料軸。"""
    if axis.ndim == 2:
        return axis[:, None, :, None]
    if axis.ndim != 3 or axis.shape != F.shape[:-1]:
        raise ValueError("積分点ごとの線維方向の配列が不正です")
    return axis[..., None]


def response(F, axis, E, v, ksi, compression=0.0, distortion=0.0):
    """圧縮可能な基質と引張線維（α=1, β=3, λ₀=1, μ_f=0）。Cauchy 応力と基準体積あたりの W。"""
    J = np.linalg.det(F)
    if np.any(J <= 0) or not np.isfinite(J).all():
        raise ValueError("変形後 HEX8 の体積が正になりません")
    log_j = np.log(J)
    mu, lam = E / (2 * (1 + v)), E * v / ((1 + v) * (1 - 2 * v))
    eye = np.eye(3)
    B = F @ F.swapaxes(-2, -1)
    n = F @ _fiber_column(F, axis)
    q = np.maximum((n * n).sum((-1, -2)) - 1, 0) if ksi else np.zeros_like(J)
    if np.ndim(mu) and (np.shape(mu) != J.shape or not np.all(np.isfinite(E) & (E > 0))):
        raise ValueError("積分点ごとの弾性率が不正です")
    vol = 0.5 * lam * log_j**2
    pressure = lam * log_j
    if compression:
        # 支持層の感度試験のみ。J < 1 で体積項を差し替える。基準状態で二階まで連続。
        if ksi != 0 or not (0 < compression <= 8):
            raise ValueError("体積圧縮の変更は等方支持層の範囲内だけで行います")
        t = -compression * np.minimum(log_j, 0)
        e = np.expm1(t)
        vol = np.where(J < 1, lam * (e - t) / compression**2, vol)
        pressure = np.where(J < 1, -lam * e / compression, pressure)
    matrix = np.asarray(mu)[..., None, None] * (B - eye) + pressure[..., None, None] * eye
    fiber = (2 * ksi * q**2 * np.exp(q**3))[..., None, None] * (n @ n.swapaxes(-2, -1))
    stress = (matrix + fiber) / J[..., None, None]
    W = mu * ((np.trace(B, axis1=-1, axis2=-2) - 3) / 2 - log_j) + vol + ksi / 3 * np.expm1(q**3)
    if distortion:
        if ksi != 0 or not (0 < distortion <= 8):
            raise ValueError("等容変形への追加抵抗は等方支持層にだけ与えます")
        # 体積変化を除いた左 Cauchy–Green テンソル。純粋な膨張・収縮で追加項はゼロ。
        iso = B * J[..., None, None] ** (-2 / 3)
        first = np.trace(iso, axis1=-1, axis2=-2)
        dev = iso - eye * (first / 3)[..., None, None]
        stress += (mu * distortion * (first - 3) / J)[..., None, None] * dev
        W += mu * distortion * (first - 3) ** 2 / 4
    return stress, W


def element_values(grad, volume, displacement, axis, E, v, ksi, compression=0.0, distortion=0.0):
    F = np.eye(3) + displacement.transpose(0, 2, 1)[:, None] @ grad
    stress, energy = response(F, axis, E, v, ksi, compression=compression, distortion=distortion)
    # FEBio の stress は 8 積分点の算術平均。element strain energy は基準体積積分。
    mean = stress.mean(axis=1)[:, [0, 1, 2, 0, 1, 0], [0, 1, 2, 1, 2, 2]]
    return mean, (volume * energy).sum(1)


def volume_option(mat):
    values = []
    for key, choices in (("fs_compression", COMPRESSION), ("fs_distortion", DISTORTION)):
        options = mat.findall(key)
        value = float(options[0].text) if options else 0.0
        if options and (len(options) != 1 or value not in choices[1:] or mat.get("name") != "interface"):
            raise ValueError("体積圧縮の指数または等容変形の係数が不正です")
        values.append(value)
    return tuple(values if values[1] else values[:1] if values[0] else ())


def material(mat):
    if mat.get("name") == "interface" and mat.get("type") == "neo-Hookean":
        if mat.find("E").get("type") == "map":
            raise ValueError("付着層の分布材料にはデッキ全体の検査が必要です")
        return 0, 1, (float(mat.findtext("E")), float(mat.findtext("v")), 0.0, *volume_option(mat))
    matrix, fiber = mat.findall("solid")
    if (
        mat.get("type") != "solid mixture"
        or matrix.get("type") != "neo-Hookean"
        or fiber.get("type") != "fiber-exp-pow"
        or fiber.find("fiber").get("type") != "local"
        or [float(fiber.findtext(k)) for k in ("alpha", "beta", "lam0", "mu")] != [1, 3, 1, 0]
    ):
        raise ValueError("応力の検算に非対応の PIP 材料です")
    start, end = (int(s) - 1 for s in fiber.findtext("fiber").split(","))
    return start, end, (float(matrix.findtext("E")), float(matrix.findtext("v")), float(fiber.findtext("ksi")))


def domain_material(d, name):
    """XML の各積分点の弾性率を読み返して材料座標・積分順と照合する。"""
    mat = d.mat.find(f"material[@name='{name}']")
    c = d.case
    options = volume_option(mat)
    expected = (c.support_compression, c.support_distortion) if name == "interface" else (0.0, 0.0)
    if (options + (0.0, 0.0))[:2] != expected:
        raise ValueError("計画と材料の体積圧縮の指数または等容変形の係数が異なります")
    if name != "interface" or (c.support_profile == "uniform" and c.support_grade == "constant"):
        return material(mat)
    from .junction import Geometry

    data = d.root.findall("MeshData/ElementData[@name='interface_modulus']")
    if (
        len(data) != 1
        or data[0].get("format") != "MAT_POINTS"
        or data[0].get("data_type") != "scalar"
        or data[0].get("elem_set") != "interface"
        or mat.get("type") != "neo-Hookean"
        or mat.find("E").get("type") != "map"
        or mat.findtext("E") != "interface_modulus"
        or float(mat.findtext("v")) != 0.3
    ):
        raise ValueError("付着層の弾性率分布と材料定義の対応が不正です")
    rows = list(data[0])
    if any(row.tag != "elem" or row.get("lid") != str(i) for i, row in enumerate(rows, 1)):
        raise ValueError("付着層の弾性率の要素番号が不正です")
    E = np.array([e.text.split(",") for e in rows], float)
    cells = np.array([e.text.split(",") for e in d.mesh.find("Elements[@name='interface']")], int) - 1
    X = np.concatenate([p[0] for p in d.pieces.values()])
    g = Geometry(X, cells, d.attachment.nodes - 1, grade=c.support_grade)
    ref = c.support_modulus * g.profile(c.support_profile)
    if E.shape != ref.shape or not np.allclose(E, ref, atol=1e-12, rtol=1e-12):
        raise ValueError("付着層の積分点の弾性率分布が一致しません")
    return 0, 1, (E, 0.3, 0.0, *volume_option(mat))


def difference(values, expected, states, d, ids, quantity, unit):
    if not np.isfinite(expected).all() or not np.isfinite(values).all():
        raise ValueError("応力またはひずみエネルギーが非有限値です")
    error = abs(values - expected)
    i, j, *k = np.unravel_index(error.argmax(), error.shape)
    maximum, reference = float(error.max()), float(abs(expected).max())
    step = states[i]
    row = {
        "peak_" + quantity + "_" + unit: reference,
        "max_abs_" + quantity + "_" + unit: maximum,
        "relative_" + quantity: maximum / reference if reference else None,
        quantity + "_element_id": int(ids[j]),
        quantity + "_phase": "extension" if step > d.angles.argmax() else "flexion",
        quantity + "_angle_deg": float(d.angles[step]),
    }
    if k:
        row["stress_component"] = COMPONENTS[k[0]]
    return row


def verify(trial):
    """単独検査を通った立体で必須姿勢の全要素を調べる。シェルの EAS 内部変数は復元しない。"""
    d = trial.deck
    if trial.row["status"] != "completed" or not d.case.layers:
        return
    ix = d.base_indices[d.case.preload :]
    states = ix[np.isin(d.angles[ix], STOPS)]
    xyz = np.concatenate([p[0] for p in d.pieces.values()])
    for domain, name in enumerate(d.deformable, 1):
        block = d.mesh.find(f"Elements[@name='{name}']")
        ids = [int(e.get("id")) for e in block]
        nodes = np.array([e.text.split(",") for e in block], dtype=int) - 1
        X = xyz[nodes]
        start, end, params = domain_material(d, name)
        direction = X[:, end] - X[:, start]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        grad, volume = gradients(X)
        stress, energy = [], []
        for step in states:
            # XPLT は単精度。大きな剛体回転を含むので勾配の積和は倍精度で計算する。
            u = trial.fields["displacement", 0][step, nodes].astype(float)
            s, w = element_values(grad, volume, u, direction, *params)
            stress.append(s)
            energy.append(w)
        observed_s = trial.fields["stress", domain][states].astype(float)
        observed_w = trial.fields["element strain energy", domain][states, :, 0].astype(float)
        yield dict(
            tissue=name,
            layers=d.case.support_layers if name == "interface" else d.case.layers,
            elements=len(ids),
            poses=len(states),
            gauss_points=len(ids) * len(states) * 8,
            **difference(np.array(stress), observed_s, states, d, ids, "stress", "MPa"),
            **difference(np.array(energy), observed_w, states, d, ids, "energy", "N_mm"),
            max_total_energy_difference_N_mm=float(abs((np.array(energy) - observed_w).sum(1)).max()),
        )


def gauss_components(F, axis, stress):
    """現在の線維方向の垂直応力と、同じ法線を持つ面でのせん断応力の大きさ。"""
    J = np.linalg.det(F)
    fiber = (F @ _fiber_column(F, axis))[..., 0]
    length = np.linalg.norm(fiber, axis=-1)
    direction = fiber / length[..., None]
    axial = np.einsum("...i,...ij,...j->...", direction, stress, direction)
    shear = np.linalg.norm((stress @ direction[..., None])[..., 0] - axial[..., None] * direction, axis=-1)
    return J, length, axial, shear


def regional_fields(F, axis, stress, energy, volume, groups):
    """按分前の積分点値を同じ材料領域で集計。局所最大も残す。"""
    J, length, axial, shear = gauss_components(F, axis, stress)
    # 各領域の基準体積。局所最大と領域平均を区別し、表裏や縁を除外しない。
    for name, mask in groups.items():
        weights = volume[mask]
        total = weights.sum()
        axial_local = axial[mask]
        yield dict(
            region=name,
            gauss_points=weights.size,
            volume_mm3=total,
            minimum_J=J[mask].min(),
            mean_J=(J[mask] * weights).sum() / total,
            mean_axial_MPa=(axial_local * weights).sum() / total,
            peak_tensile_MPa=axial_local.max(),
            peak_compressive_MPa=axial_local.min(),
            mean_shear_MPa=(shear[mask] * weights).sum() / total,
            peak_shear_MPa=shear[mask].max(),
            mean_fiber_strain=(length[mask] * weights).sum() / total - 1,
            peak_stretch=length[mask].max(),
            energy_N_mm=(energy[mask] * weights).sum(),
            peak_energy_MPa=energy[mask].max(),
        )
