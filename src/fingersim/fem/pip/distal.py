"""P2 とともに動く DIP 軸、末節骨と、その両側に停止する腱。単位は mm, N, s。"""

import numpy as np

from ..model import tag
from .geometry import bones, dip_origin


def terminal_tendon(d, ulnar, triangle, radial):
    """両側索・三角靱帯の全厚を単一の長手線維シートに縫合する。"""
    # 三角靱帯の両隅は既に側索へ結合済み。各節点は一度だけ列挙する。
    pieces = [(ulnar, slice(None)), (triangle, slice(1, -1)), (radial, slice(None))]
    seam = np.concatenate([part.nodes[:, rows, -1] for part, rows in pieces], axis=1)
    edge = np.concatenate([part.reference[-1, rows, -1] for part, rows in pieces])
    p3 = bones(distal=True)[2]
    # 背側骨底。幅は近位縁から連続させ、骨底中央に寄せる。
    y = np.linspace(-2.85, 1.85, len(edge))
    x = np.full_like(y, 28.8)
    h = 0.50
    end = np.stack([x, y, p3.surface(x, y, dorsal=True) + 0.07 + h], axis=-1)
    t = np.linspace(0, 1, 15)[None, :, None]
    top = edge[:, None] + t * (end[:, None] - edge[:, None])
    top[..., 2] += 0.36 * np.sin(np.pi * t[..., 0])
    terminal = d.sheet("terminal", top, h, back=top - [0, 0, h])
    d.ties.append((terminal.nodes[:, :, 0], seam))
    return terminal


def extend_fdp(top):
    """試験用切断面の手前から P3 掌側へ。PIP 周囲の断面は保つ。"""
    p3 = bones(distal=True)[2]
    # 関節面から約 3.6 mm 遠位を停止域の代表断面とする。
    end_x = 31.2
    y = np.linspace(-3.55, 2.25, len(top))
    z = p3.surface(end_x, y, dorsal=False) - 0.07
    j = np.searchsorted(top[0, :, 0], 11.0)
    start = top[:, j]
    t = np.linspace(0, 1, 41)[None, :]
    w = t**2 * (3 - 2 * t)
    x = start[:, 0:1] * (1 - t) + end_x * t
    y = start[:, 1:2] * (1 - w) + y[:, None] * w
    # 骨底の尺側の張り出しを回避。端点の座標を保ち、遠位寄りで掌側への膨らみを増す。
    z = start[:, 2:3] * (1 - w) + z[:, None] * w - (0.50 + 0.60 * t**4) * np.sin(np.pi * t)
    return np.concatenate([top[:, :j], np.stack([x, y, z], axis=-1)], axis=1)


def add_dip(d):
    """P3 の並進を P2 上の回転軸に連結。屈伸の相対回転は拘束しない。"""
    from .model import face

    p3 = d.bone(bones(distal=True)[2])
    joint = tag(d.rigid, "rigid_connector", type="rigid revolute joint", name="DIP")
    tag(joint, "body_a", d.rb["p2"])
    tag(joint, "body_b", d.rb["p3"])
    tag(joint, "joint_origin", getattr(d, "dip_axis", dip_origin()))
    tag(joint, "rotation_axis", "0,1,0")
    tag(joint, "transverse_axis", "1,0,0")
    tag(joint, "laugon", 0)
    tag(joint, "force_penalty", 2e5)
    damper = tag(d.rigid, "rigid_connector", type="rigid angular damper")
    tag(damper, "body_a", d.rb["p2"])
    tag(damper, "body_b", d.rb["p3"])
    tag(damper, "c", d.drive.dip_damping)
    terminal, fdp = d.sheets["terminal"], d.sheets["fdp"]
    d.pair("terminal_p3", face(terminal, True), (p3, False))
    for name in ("p2", "p3"):
        d.pair("fdp_" + name, face(fdp), (d.triangles[name], False))


def reference_clearance(deck):
    """無荷重の新設・延長部と骨の離隔。側壁も閉じ、辺同士の交差まで調べる。"""
    from .surfaces import closest_triangles, signed, surface

    gaps = {}
    for name in ("fdp", "terminal", "band_radial", "band_ulnar", "triangle"):
        v, f, points = surface(deck.sheets[name].reference)
        for bone in bones(distal=True)[1:]:
            gap = signed(points, bone.vertices, bone.faces).min()
            if gap > 0:
                gap, _ = closest_triangles(v[f], bone.vertices[bone.faces], gap)
            gaps[f"{name}_{bone.name}"] = float(gap)
    return gaps


def check_distal_surfaces(deck, displacement, positions, checks, metrics, series):
    """各保存時刻の骨間距離と、積分点間も含む腱表面標本の貫入を別に調べる。"""
    from .surfaces import closest_triangles, signed, surface

    initial = reference_clearance(deck)
    checks["dip_reference"] = dict(ok=min(initial.values()) > 1e-8, clearance_mm=initial)
    _, m, p = bones(distal=True)
    clearance = []
    overlap = {f"{name}_{b.name}": [] for name in ("terminal", "fdp") for b in (m, p)}
    for i, u in enumerate(displacement):
        a = m.vertices + u[deck.bone_ids["p2"] - 1]
        b = p.vertices + u[deck.bone_ids["p3"] - 1]
        # 頂点・面の距離を上界に、辺同士の接近と交差も検査する。
        gap = min(signed(a, b, p.faces).min(), signed(b, a, m.faces).min())
        if gap > 0:
            gap, _ = closest_triangles(a[m.faces], b[p.faces], gap)
        clearance.append(gap)
        for name in ("terminal", "fdp"):
            _, _, samples = surface(positions[name][i])
            for bone, v in ((m, a), (p, b)):
                inside = samples[((samples >= v.min(0)) & (samples <= v.max(0))).all(axis=1)]
                depth = max(0.0, -signed(inside, v, bone.faces).min()) if len(inside) else 0.0
                overlap[f"{name}_{bone.name}"].append(depth)
    series["dip_bone_clearance_mm"] = np.asarray(clearance)
    metrics["dip_min_clearance_mm"] = float(min(clearance))
    checks["dip_bones"] = dict(ok=bool(min(clearance) > 1e-8), min_clearance_mm=float(min(clearance)))
    for key, values in overlap.items():
        limit = min(0.05, 0.05 * deck.sheets[key.split("_")[0]].h)
        series[key + "_surface_overlap_mm"] = np.asarray(values)
        checks[key + "_surface"] = dict(
            ok=bool(max(values) <= limit), max_overlap_mm=float(max(values)), limit_mm=limit
        )
