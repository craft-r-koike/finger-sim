"""変形後の断面積分、支持反力の釣り合いと仕事。単位 N, mm, s, t。"""

from __future__ import annotations

import numpy as np

from ..contact_metrics import _volume_rule, axial_fields, jacobian_minimum
from ..solid import Layer, Solid
from . import edge_spacing
from .geometry import dip_origin, rotate
from .model import DENSITY, PLATE_TRAVEL, mounting_path

norm = np.linalg.norm
STATIONS = (16, 8, 0)  # 無荷重時に PIP 軸から近位へ何 mm の位置か


def bone_displacement(d, key, xyz):
    """剛体姿勢から各骨・付着位置の移動を復元。DIP は移動軸まわりの相対角。"""
    if key == "p1":
        return 0
    if key == "p2":
        return rotate(xyz, d.angles[:, None]) - xyz
    if key == "p3":
        local = rotate(xyz - getattr(d, "dip_axis", dip_origin()), (d.angles + d.dip_angles)[:, None])
        return d.dip_centers[:, None] + local - xyz
    raise ValueError(f"未知の骨です {key}")


def history(d, f, *, with_support=False):
    """実際の上下変位を使い、シェルのディレクターでも同じ下面を復元できることを確認。"""
    pos = {}
    for name, s in (d.deformable if with_support else d.sheets).items():
        x = s.reference[-len(s.nodes) :] + f["displacement", 0][:, s.nodes - 1]
        if not s.solid:
            back = s.reference[:1] + f["shell displacement", 0][:, s.nodes - 1]
            director = f["nodal shell director", 0][:, s.nodes - 1]
            if np.max(abs(x - back - director)) > 5e-6:
                raise ValueError(f"{name} シェル上下変位・厚みベクトルの不一致")
            x = np.concatenate([back, x], 1)
        if np.max(abs(x[0] - s.reference)) > 1e-6 or not np.isfinite(x).all():
            raise ValueError(f"{name} の初期形状または座標が不正です")
        pos[name] = x
    for key, ids in d.bone_ids.items():
        xyz = d.pieces[key][0]
        u = f["displacement", 0][:, ids - 1]
        expected = bone_displacement(d, key, xyz)
        if not np.isfinite(u).all() or np.max(abs(u - expected)) > 8e-6:
            raise ValueError(f"{key} の剛体姿勢と実変位の不一致")
    return pos


def vector(series, key, v, unit):
    for j, axis in enumerate("xyz"):
        series[f"{key}_{axis}_{unit}"] = v[:, j]


def station_travel(x, first):
    """基節骨の長軸に沿う移動量。荷重保持後を起点に、同じ材料点を追う。"""
    if not np.all(np.diff(x[0]) > 0) or x[0, 0] >= -max(STATIONS) or x[0, -1] <= 0:
        raise ValueError("基準配置で屈筋腱の標点を決められません")
    target = -np.array(STATIONS)
    j = np.searchsorted(x[0], target) - 1
    t = (target - x[0, j]) / (x[0, j + 1] - x[0, j])
    position = (1 - t) * x[:, j] + t * x[:, j + 1]
    return (position[first] - position).T


def crossings(line, angle):
    """断面を遠位向きに一度だけ横切ることを要求。節点一致を二重に数えない。"""
    p = rotate(line, -angle[:, None])[..., 0]
    bits = p > 0
    hit = bits[:, 1:] != bits[:, :-1]
    count = hit.sum(1)
    ok = (count == 1) & ~bits[:, 0] & bits[:, -1]
    row = np.arange(len(p))
    j = np.argmax(hit, axis=1)
    x = p[row, j]
    step = p[row, j + 1] - x
    u = np.divide(-x, step, out=np.zeros_like(x), where=ok)
    return j, u, ok


def project(stress, normal):
    xx, yy, zz, xy, yz, xz = np.moveaxis(stress, -1, 0)
    x, y, z = np.moveaxis(normal, -1, 0)
    return np.stack([xx * x + xy * y + xz * z, xy * x + yy * y + yz * z, xz * x + yz * y + zz * z], -1)


def section(grid, stress, j, u):
    """横断面中心を通る材料断面で σ·n da を積分。応力は層別の要素平均。"""
    row = np.arange(len(j))
    front = grid[row, :, :, j + 1]
    back = grid[row, :, :, j]
    face = back + (front - back) * u[:, None, None, None]
    a, b, c, d = face[:, :-1, :-1], face[:, :-1, 1:], face[:, 1:, 1:], face[:, 1:, :-1]
    area = 0.5 * np.cross(c - a, d - b)
    sigma = stress[row, :, :, j]
    traction = project(sigma, area)
    center = (a + b + c + d) * 0.25
    force = traction.sum((1, 2))
    moment = np.cross(center, traction).sum((1, 2))
    tangent = (front - back).mean((1, 2))
    tangent /= norm(tangent, axis=1, keepdims=True)
    return force, moment, (force * tangent).sum(1)


def arc(grid):
    """周方向の材料線の長さを無荷重時の長手方向の距離で台形積分する。"""
    length = norm(np.diff(grid, axis=1), axis=-1).sum(1)
    # A3 は両端に節点が集中する。各列に同じ重みを付けると端部の影響が過大になる。
    width = norm(np.diff(grid[0], axis=1), axis=-1).mean(0)
    return np.average(0.5 * (length[:, 1:] + length[:, :-1]), weights=width, axis=1)


def surface_strain(faces):
    """A3 表裏の各節点で、隣接する周方向の材料辺を基準長で重み付けする。"""
    length = norm(np.diff(faces, axis=2), axis=-1)
    if not np.isfinite(length).all() or np.any(length[0] <= 0):
        raise ValueError("A3 表面の周方向の辺長が不正です")
    sums = np.zeros(faces.shape[:-1])
    sums[:, :, :-1] += length
    sums[:, :, 1:] += length
    return sums / sums[0] - 1


def pulley_lengths(s, body, center):
    """無荷重時の各材料線を基準に、内面・中央面・外面と中央の一本の変化を区別。"""
    lines = norm(np.diff(center, axis=1), axis=-1).sum(1)
    # 旧集計も照合用として残し、全幅の平均や中央の一本との違いを検査できるようにする。
    lengths = {
        "a3": arc(center),
        "a3_inside": arc(body.top),
        "a3_outside": arc(body.back),
        "a3_centerline": lines[:, lines.shape[1] // 2],
        "a3_proximal_edge": lines[:, 0],
        "a3_distal_edge": lines[:, -1],
        "a3_index_mean": 0.5 * (lines[:, 1:] + lines[:, :-1]).mean(1),
    }
    for name, length in lengths.items():
        s[name + "_length_mm"] = length
        s[name + "_extension_mm"] = length - length[0]
        s[name + "_strain"] = length / length[0] - 1


def tendon_resultant(d, fields, name, grid, j, u, inertia):
    """近位片の自由物体図から切断面の合力・モーメントを求める。

    PIP で強く曲がる FDP では、厚み平均 Cauchy 応力と平均面積の積に大きな
    偏りがある。節点に割り付けられた離散力を切断要素の両側で積分し、隣接する
    列の中間を基準に内挿する。組織間で節点を共有しない掌側だけに適用。
    """
    ids = d.sheets[name].nodes
    loads = fields["fs front contact", 0][:, ids - 1].astype(float)
    if not d.case.layers:
        loads = np.concatenate([fields["fs back contact", 0][:, ids - 1], loads], 1)
    if inertia is not None:
        loads -= inertia
    for nodes, bottom, weights in d.grips:
        if nodes.flat[0] != ids.flat[0]:
            continue
        r = -fields["fs shell reactions" if bottom else "reaction forces", 0][:, nodes - 1].astype(float)
        r[..., 0] = -d.forces[:, None, None] * weights
        if d.case.layers:
            loads[:, :, :, 0] += r
        else:
            loads[:, int(not bottom), :, 0] += r[:, 0]
    fraction = np.clip((j + u)[:, None] - np.arange(grid.shape[3])[None, :] + 0.5, 0, 1)
    force = -np.einsum("nijkc,nk->nc", loads, fraction)
    moment = -np.einsum("nijkc,nk->nc", np.cross(grid, loads), fraction)
    row = np.arange(len(grid))
    directions = grid[row, :, :, j + 1] - grid[row, :, :, j]
    rows = edge_spacing.sample_rows(d.case, name)
    tangent = (directions if rows is None else directions[:, :, rows]).mean((1, 2))
    tangent /= norm(tangent, axis=1, keepdims=True)
    return force, moment, (force * tangent).sum(1)


def tissue_inertia(grid, times):
    """基準配置で積分した整合質量行列を各層の節点加速度に適用する。"""
    accel = generalized_inertia(grid, times)
    force = np.zeros_like(grid)
    for k in range(grid.shape[1] - 1):
        layer = Layer(grid[:1, k + 1], grid[:1, k])
        matrix = np.zeros((grid.shape[2] - 1, grid.shape[3] - 1, 8, 8))
        for t, r, s, vol in _volume_rule(layer):
            N = np.einsum("i,j,k->ijk", [1 - t, t], [1 - s, s], [1 - r, r]).ravel()
            matrix += DENSITY * vol[0, :, :, None, None] * np.outer(N, N)
        slices = [
            (slice(None), k + z, slice(y, grid.shape[2] - 1 + y), slice(x, grid.shape[3] - 1 + x))
            for z in range(2)
            for y in range(2)
            for x in range(2)
        ]
        # 細分した立体では全時刻を同時に 8 節点へ展開すると GB 単位の
        # 一時配列になる。要素行列と加算順序は保ったまま時刻だけ分ける。
        for start in range(0, len(grid), 16):
            batch = slice(start, start + 16)
            local = np.stack([accel[batch][b] for b in slices], axis=-2)
            mass_force = np.einsum("ijab,tijbc->tijac", matrix, local)
            for j, b in enumerate(slices):
                force[batch][b] += mass_force[..., j, :]
    return force


def reference_volume(body):
    """層、行、列ごとの初期体積。セル幅や厚さが一定とは仮定しない。"""
    return np.stack([sum(dv[0] for *_, dv in _volume_rule(Layer(z.top[:1], z.back[:1]))) for z in body.layers])


def pulley_layers(trial, record):
    """保存姿勢ごとの A3 の層内体積平均。外面から FDP 側へ並べる。"""
    d = trial.deck
    if not d.case.volar or record.row["status"] != "completed":
        return None
    s = record.series
    if not d.case.layers:
        # シェルから層ごとの応力は得られない。全厚で一つの代表値を保つ。
        return dict(
            volume_fraction=[1.0], stress_MPa=[s["a3_axial_MPa"].tolist()], strain=[s["a3_fiber_strain"].tolist()]
        )
    sheet = d.sheets["a3"]
    domain = list(d.sheets).index("a3") + 1
    steps = d.base_indices[d.case.preload :]
    times = np.r_[0, steps]
    x = sheet.reference + trial.fields["displacement", 0][times[:, None, None, None], sheet.nodes - 1]
    body = Solid(x, None)
    axial, strain = axial_fields(body, "sheath", trial.fields["stress", domain][times].astype(float))
    volume = reference_volume(body)
    weights = volume.sum((1, 2))
    fraction = weights / weights.sum()

    def mean(values, key):
        layers = np.einsum("ijkl,jkl->ji", values[1:], volume) / weights[:, None]
        if not np.allclose(fraction @ layers, s[key], rtol=1e-9, atol=1e-11):
            raise ValueError("A3 の層別出力が全厚での体積平均と一致しません")
        return layers.tolist()

    return dict(
        volume_fraction=fraction.tolist(),
        stress_MPa=mean(axial, "a3_axial_MPa"),
        strain=mean(strain, "a3_fiber_strain"),
    )


def tissue(d, f, positions, s, checks, inertias):
    minimum = np.full(len(d.times), np.inf)
    for i, (name, grid) in enumerate(positions.items(), 1):
        body = Solid(grid, None)
        for layer in body.layers:
            minimum = np.minimum(minimum, jacobian_minimum(layer))
        if name == "interface":
            # 等方性の仮想層には線維方向や関節軸での断面を定義しない。
            s["interface_minimum_volume_ratio"] = np.minimum.reduce([jacobian_minimum(layer) for layer in body.layers])
            relative = rotate(grid[:, -1], -d.angles[:, None, None]) - grid[0, -1]
            s["interface_motion_mm"] = norm(relative, axis=-1).max((1, 2))
            continue
        sheet = d.sheets[name]
        stress = f["stress", i].astype(float)
        # 比較する領域は参照状態の材料座標で指定する。
        axial, strain = axial_fields(body, "sheath" if sheet.axis == 1 else name, stress)
        mid = body.mid if sheet.solid else (body.top + body.back) / 2
        reference = mid[0, :, :, 0]
        x = 0.25 * (reference[:-1, :-1] + reference[1:, :-1] + reference[:-1, 1:] + reference[1:, 1:])
        region = abs(x) <= 3 if sheet.axis == 2 else np.ones_like(x, dtype=bool)
        if not np.any(region):
            raise ValueError(f"{name} の評価領域がありません")
        # 厚み・幅方向の不等分割も参照体積で重み付けする。
        weights = reference_volume(body)
        weights *= region
        weights /= weights.sum()
        s[name + "_fiber_strain"] = np.einsum("ijkl,jkl->i", strain, weights)
        s[name + "_axial_MPa"] = np.einsum("ijkl,jkl->i", axial, weights)
        if name == "a3":
            pulley_lengths(s, body, mid)
        if sheet.axis == 1:
            continue
        # 偶数分割した中央の材料線と、固定された横断面の交点は別々に追う。
        rows = edge_spacing.sample_rows(d.case, name)
        line = mid[:, mid.shape[1] // 2 if rows is None else rows[len(rows) // 2]]
        slope = d.angles * 0.5 if d.case.volar else np.zeros_like(d.angles)
        j, u, ok = crossings(line, slope)
        row = np.arange(len(line))
        point = line[row, j] * (1 - u[:, None]) + line[row, j + 1] * u[:, None]
        marker = line[:, j[0]] * (1 - u[0]) + line[:, j[0] + 1] * u[0]
        vector(s, name + "_marker", marker, "mm")
        # 白線の材料点から測定断面までの符号付き距離。界面で累積した滑走量とは区別。
        s[name + "_marker_offset_mm"] = rotate(marker, -slope)[:, 0]
        if name.startswith(("fds_", "band_")):
            sign = 1 if name.endswith("_radial") else -1
            ok &= sign * point[:, 1] > 0
        checks[name + "_section"] = dict(ok=bool(ok.all()), invalid_steps=np.flatnonzero(~ok).tolist())
        point[~ok] = np.nan
        vector(s, name + "_section", point, "mm")
        sigma = stress.reshape(*strain.shape, 6)
        r, m, fiber = section(grid, sigma, j, u)
        if d.case.volar:
            travel = station_travel(line[..., 0], d.base_indices[d.case.preload])
            for distance, values in zip(STATIONS, travel, strict=True):
                s[f"{name}_travel_p{distance}_mm"] = values
            s[name + "_mean_stress_tension_N"] = np.where(ok, fiber, np.nan)
            r, m, fiber = tendon_resultant(d, f, name, grid, j, u, inertias.get(name))
        r[~ok], m[~ok], fiber[~ok] = np.nan, np.nan, np.nan
        vector(s, name + "_section_force", r, "N")
        vector(s, name + "_section_moment", m, "N_mm")
        s[name + "_tension_N"] = fiber
        s[name + "_grip_dx_mm"] = line[:, 0, 0] - line[0, 0, 0]
    if d.case.volar:
        for distance in STATIONS:
            key = f"_travel_p{distance}_mm"
            fds = (s["fds_radial" + key] + s["fds_ulnar" + key]) / 2
            s[f"fdp_minus_fds_p{distance}_mm"] = s["fdp" + key] - fds
    s["minimum_volume_ratio"] = minimum
    checks["jacobian"] = dict(ok=bool(minimum.min() > 0), minimum_ratio=float(minimum.min()))


def generalized_inertia(x, t):
    """ρ∞=0、β=1、γ=1.5 の一般化 α 法。再試行で短くなった増分も含む。"""
    force = np.zeros_like(x)
    v = a = np.zeros_like(x[0])
    for i, dt in enumerate(np.diff(t), 1):
        new = ((x[i] - x[i - 1]) / dt - v) / dt + 0.5 * a
        force[i] = 2 * new - a
        v = v + dt * (1.5 * new - 0.5 * a)
        a = new
    return force


def plate_derivative(x, angle, travel=PLATE_TRAVEL):
    """掌側板支持の仮想変位 ∂x/∂θ。θ はラジアン。"""
    velocity = -travel * np.sin(np.deg2rad(angle))
    p = rotate(np.stack([0 * velocity, 0 * velocity, velocity], 1), angle * 0.5)
    return np.cross([0.0, 0.5, 0.0], x) + p[:, None, :]


def work_steps(force, position):
    return 0.5 * np.einsum("ijk,ijk->i", force[1:] + force[:-1], np.diff(position, axis=0))


def balance(d, fields, pos, s, checks, inertias):
    """解析領域は軟部組織全体。内部の接触力・仕事は両側を重ねて足さない。"""
    n = len(d.times)
    net = np.zeros((n, 3))
    moment = np.zeros_like(net)
    torque = np.zeros(n)
    step_work = np.zeros(n)
    work_variation = 0.0

    def add(key, x, f):
        nonlocal work_variation
        r = f.sum(1)
        m = np.cross(x, f).sum(1)
        net[:] += r
        moment[:] += m
        inc = work_steps(f, x)
        step_work[1:] += inc
        work_variation += np.sum(abs(inc))
        vector(s, key + "_reaction", r, "N")
        vector(s, key + "_moment", m, "N_mm")
        s[key + "_work_N_mm"] = np.r_[0.0, np.cumsum(inc)]
        return m[:, 1]

    xyz = np.concatenate([p[0] for p in d.pieces.values()])

    def boundary(ids, bottom):
        ids = ids.ravel() - 1
        x = xyz[ids] + fields["displacement", 0][:, ids]
        if bottom:
            x -= fields["nodal shell director", 0][:, ids]
        r = -fields["fs shell reactions" if bottom else "reaction forces", 0][:, ids].astype(float)
        return x, r

    mounts = {}
    error = 0.0
    for ids, bottom, p, fraction, _ in d.supports:
        x, r = boundary(ids, bottom)
        key = d.anchor_name(ids)
        if key == "interface":
            key = "central"  # 外力は P2 と付着層の境界の一回だけ。
        support_times, support_angles = d.case.mount_knots
        path = mounting_path(p, support_angles[:, None], fraction, d.case.plate_travel)
        if not np.array_equal(d.times, support_times):
            path = np.stack(
                [np.interp(d.times, support_times, line) for line in path.reshape(len(path), -1).T], 1
            ).reshape(x.shape)
        error = max(error, float(abs(x - path).max()))
        mounts.setdefault((key, fraction), []).append((x, r))
    checks["mounts"] = dict(ok=error < 6e-6, max_error_mm=error)
    for (key, fraction), parts in mounts.items():
        x, r = (np.concatenate(z, axis=1) for z in zip(*parts, strict=True))
        m = add(key + "_support", x, r)
        general = m if fraction == 1 else np.einsum("ijk,ijk->i", r, plate_derivative(x, d.angles, d.case.plate_travel))
        s[key + "_holding_N_mm"] = general
        torque += general
    if d.grips:
        for name in ("fdp", "fds_radial", "fds_ulnar"):
            parts = []
            for ids, bottom, w in d.grips:
                if not np.isin(ids.flat[0], d.sheets[name].nodes):
                    continue
                x, r = boundary(ids, bottom)
                r[:, :, 0] = -d.forces[:, None] * w.ravel()
                parts.append((x, r))
            x, r = (np.concatenate(z, axis=1) for z in zip(*parts, strict=True))
            add(name + "_grip", x, r)
            # x は各節点で独立に動く。端面の代表点は引張荷重と仕事共役な重心とし、
            # 予荷重終了後の 0° から近位へ動く方向を正とする。
            first = d.base_indices[d.case.preload]
            travel = np.average(x[first, :, 0] - x[:, :, 0], axis=1, weights=-r[first, :, 0])
            s[name + "_excursion_mm"] = travel
    else:
        i = list(d.pieces).index("carriage") + 1
        r = fields["rigid force", i].astype(float)
        p = fields["displacement", 0][:, d.pieces["carriage"][1][:1] - 1] + [-21 - d.case.extension, 0, 5]
        add("carriage", p, r)
        pure = fields["rigid torque", i][:, 0]
        moment += pure
        for j, axis in enumerate("xyz"):
            s[f"carriage_moment_{axis}_N_mm"] += pure[:, j]
        err = float(abs(r[:, 0, 0] + d.forces).max())
        checks["carriage"] = dict(ok=err < 1e-5, error_N=err)
    for key, ids in d.bone_ids.items():
        r = -fields["fs front contact", 0][:, ids - 1].astype(float)
        x = d.pieces[key][0] + fields["displacement", 0][:, ids - 1]
        m = add(key + "_bone", x, r)
        vector(s, key + "_on_bone", -r.sum(1), "N")
        if key == "p2":
            torque += m
    s["holding_N_mm"] = torque
    inertial_work = np.zeros(n)
    for name, inertial in inertias.items():
        grid = pos[name]
        net -= inertial.sum((1, 2, 3))
        moment -= np.cross(grid, inertial).sum((1, 2, 3))
        inertial_work[1:] += work_steps(inertial.reshape(n, -1, 3), grid.reshape(n, -1, 3))
    s["force_residual_N"] = norm(net, axis=1)
    s["moment_residual_N_mm"] = norm(moment, axis=1)
    ref = d.case.load
    for key, limit in (("force_residual_N", 0.01 * ref), ("moment_residual_N_mm", 0.01 * ref * 4)):
        peak = float(s[key].max())
        checks[key] = dict(ok=bool(peak <= limit), maximum=peak, limit=limit)

    def energy(field, domain):
        return fields[field, domain][:, :, 0].astype(float).sum(1)

    kinetic = sum(energy("element kinetic energy", i) for i in range(1, len(d.deformable) + 1))
    strain = np.zeros(n)
    for i, name in enumerate(d.deformable, 1):
        # R5 の fs eas energy は FEElasticEASShellDomain にのみ出力される。
        # ドメインの読込順による意図しない要素形式の変更もここで検出する。
        form = d.case.central_shell if name == "central" else d.case.peripheral_shell
        eas = not d.case.layers and form == "eas"
        if eas != (("fs eas energy", i) in fields):
            raise ValueError(f"{name} のシェル形式とひずみエネルギーの出力が一致しません")
        strain += energy("fs eas energy" if eas else "element strain energy", i)
    if d.attachment is not None:
        s["interface_energy_N_mm"] = energy("element strain energy", len(d.deformable))
    loss = sum(s[k + "_friction_N_mm"] for k in d.contacts)
    work = step_work.cumsum()
    residual = work - loss - (kinetic - kinetic[0]) - (strain - strain[0])
    s.update(
        external_work_N_mm=work,
        kinetic_N_mm=kinetic,
        elastic_energy_N_mm=strain,
        friction_loss_N_mm=loss,
        energy_residual_N_mm=residual,
    )
    peak = float(abs(residual).max())
    s["inertial_work_defect_N_mm"] = inertial_work.cumsum() - (kinetic - kinetic[0])
    total_variation = float(abs(step_work).sum())
    tol = max(1e-7, 0.02 * total_variation)
    checks["work_balance"] = dict(
        ok=bool(peak <= tol),
        peak_N_mm=peak,
        limit_N_mm=float(tol),
        variation_N_mm=total_variation,
        by_boundary_N_mm=float(work_variation),
    )
