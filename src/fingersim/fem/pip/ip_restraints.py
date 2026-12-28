"""二関節モデルの斜支靱帯、DIP の掌側板と側副靱帯。座標は無荷重時の mm。"""

import numpy as np

ORL = ("orl_radial", "orl_ulnar")
PLATE = "dip_plate"
COLLATERALS = ("dip_collateral_radial", "dip_collateral_ulnar")
LOCAL = (PLATE, *COLLATERALS)
CONFIGURATIONS = ("all", "local", "plate", "collaterals", "orl", "none")


def oblique_ligaments(d, radial, ulnar):
    """P1 側で支持する腱鞘の掌側縁から側索の外縁へ。縫合部の節点は全厚で共通。"""
    if d.drive.distal_supports not in ("all", "orl"):
        return
    for name, band, side in zip(ORL, (radial, ulnar), (1, -1), strict=True):
        # 側索の外縁 x=12〜15 mm。側索の厚み・法線を縫合前後で変えない。
        edge = -1 if side > 0 else 0
        x = band.reference[-1, edge, :, 0]
        window = slice(np.searchsorted(x, 12), np.searchsorted(x, 15, side="right"))
        end = band.reference[:, edge, window]
        ids = band.nodes[:, edge, window]
        u = np.linspace(0, 1, end.shape[1])
        # A2 から続く固定側のうち、横支靱帯の掌側で自由な帯になる部分を起始縁とする。
        start = np.stack((-0.6 + 2.15 * u, side * (9.8 - 0.60 * u), -3.15 + 0.20 * u), axis=-1)
        middle = end[1]
        normal = end[-1] - end[0]
        if side < 0:
            start, middle, normal, ids = start[::-1], middle[::-1], normal[::-1], ids[:, ::-1]
        t = np.linspace(0, 1, 23)[None, :, None]
        center = start[:, None] + t * (middle - start)[:, None]
        center[..., 1] += side * (0.70 if side > 0 else 0.18) * np.sin(np.pi * t[..., 0])
        offset = normal[:, None] / 2
        strip = d.sheet(name, center + offset, 0.50, e=4.0, ksi=800, back=center - offset)
        d.ties.append((strip.nodes[:, :, -1], ids))


def plate_grid():
    """中節骨頭の掌側から末節骨底へ。骨頭の非対称な横断形状に沿う。"""
    x, y = np.meshgrid(np.linspace(20.6, 28.6, 25), -0.28 + 1.66 * np.sin(np.linspace(-1.38, 1.38, 15)))
    z = -2.48 + 0.15 * y - 0.053 * y**2 + 1.15 * (np.minimum(x - 24, 0) / 3.4) ** 2
    s = np.maximum(x - 25, 0) / 3.6
    z += (0.083 * y**2 - 0.215) * s**2 * (3 - 2 * s)
    top = np.stack((x, y, z), -1)
    return top, top - [0, 0, 0.26]


def collateral_grid(side):
    """骨頭側面から同じ側の骨底掌側に斜走する一枚の帯。"""
    t, u = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 7))
    if side < 0:
        u = u[::-1]
    x = 24.45 + 5.15 * t
    z = (1 - t) * (0.60 - 1.55 * u) + t * (-0.20 - 1.55 * u)
    y0 = 4.65 if side > 0 else 4.98
    y1 = 4.22 - 0.84 * u if side > 0 else 5.38 - 0.12 * u
    y = side * (y0 * (1 - t) + y1 * t + 0.18 * np.sin(np.pi * t))
    inside = np.stack((x, y, z), -1)
    return inside + [0, side * 0.32, 0], inside


def add_local_supports(d):
    from .model import face

    config = d.drive.distal_supports
    for name in ORL:
        if name in d.sheets:
            side = name.removeprefix("orl_")
            d.pair(name + "_retinaculum", face(d.sheets[name], True), face(d.sheets["retinaculum_" + side]))
    if config in ("all", "local", "plate"):
        top, back = plate_grid()
        plate = d.sheet(PLATE, top, 0.26, e=0.40, ksi=110, back=back)
        wings = np.flatnonzero(abs(top[:, 0, 1] + 0.2) >= 1.1)
        d.mount(plate, (wings, 0), 1)
        d.anchor_distal(plate)
        for bone in ("p2", "p3"):
            d.pair("dip_plate_" + bone, face(plate), (d.triangles[bone], False), penalty_scale=4)
        d.pair("dip_plate_fdp", face(plate, True), face(d.sheets["fdp"]), mu=d.case.mu, penalty_scale=6)
    if config in ("all", "local", "collaterals"):
        for name, side in zip(COLLATERALS, (1, -1), strict=True):
            top, back = collateral_grid(side)
            strip = d.sheet(name, top, 0.32, e=0.35, ksi=55, back=back)
            d.mount(strip, (slice(None), 0), 1)
            d.anchor_distal(strip)
        inside = np.vstack([d.sheets[name].surface(True).reshape(-1, 4) for name in COLLATERALS])
        for bone in ("p2", "p3"):
            d.pair("dip_collateral_" + bone, (inside, False), (d.triangles[bone], False), penalty_scale=4)


def interface_pairs(sheets):
    """新設した帯の内面、側壁、周辺組織との接近を調べる組。"""
    for name in LOCAL:
        if name in sheets:
            yield name, "p2"
            yield name, "p3"
    if PLATE in sheets:
        yield PLATE, "fdp"
    for name in ORL:
        if name in sheets:
            suffix = name.removeprefix("orl_")
            yield name, "p1"
            yield name, "p2"
            yield name, "retinaculum_" + suffix
            if "collateral_" + suffix in sheets:
                yield name, "collateral_" + suffix


def inspect_surfaces(d, displacement, positions, checks, series):
    """表面の節点、辺中点、面中心を両方向から確認する。初期形状は交差を許さない。"""
    from .geometry import bones
    from .surfaces import closest_triangles, signed, surface

    pairs = list(interface_pairs(d.sheets))
    if not pairs:
        return
    tissues = {k for pair in pairs for k in pair if k in positions}
    gaps = {pair: [] for pair in pairs}
    for i, u in enumerate(displacement):
        mesh = {k: surface(positions[k][i]) for k in tissues}
        for bone in bones(distal=True):
            v = bone.vertices + u[d.bone_ids[bone.name] - 1]
            mesh[bone.name] = (v, bone.faces, v)
        for a, b in pairs:
            v, f, p = mesh[a]
            w, g, q = mesh[b]
            if i == 0:
                gap = min(signed(p, w, g).min(), signed(q, v, f).min())
                if gap > 0:
                    gap, _ = closest_triangles(v[f], w[g], gap)
            else:
                gap = 0.0
                for samples, vertices, faces in ((p, w, g), (q, v, f)):
                    mask = ((samples >= vertices.min(0)) & (samples <= vertices.max(0))).all(1)
                    if mask.any():
                        gap = min(gap, signed(samples[mask], vertices, faces).min())
            gaps[a, b].append(gap)
    for (a, b), values in gaps.items():
        limit = 0.05 * min(d.sheets[k].h for k in (a, b) if k in d.sheets)
        key = a + "_" + b + "_surface"
        overlap = series[key + "_overlap_mm"] = np.maximum(0, -np.array(values))
        checks[key] = dict(
            ok=bool(values[0] > 1e-8 and overlap.max() <= limit),
            clearance_mm=float(values[0]),
            max_overlap_mm=float(overlap.max()),
            limit_mm=limit,
        )
