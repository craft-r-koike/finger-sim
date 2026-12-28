"""PIP の付着位置と角度指定を、生成器を使わず FEBio 入力・登録表・元の骨面から照合する。"""

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import igl
import numpy as np

P2_SITES = {"central", "fds_radial", "fds_ulnar"}
PLATE = {"a3", "retinaculum_radial", "retinaculum_ulnar"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Cortex:
    def __init__(self, path):
        with np.load(path) as data:
            self.v, self.f = data["p2"].astype(float), data["p2_tri"].astype(np.int32)
        self.planes = {}
        # 交点の三角形内座標を連立方程式から独立に求める。軸 0 は yz、2 は xy に射影。
        for axis in (0, 2):
            xyz = np.roll(self.v[self.f], -(axis + 1), axis=2)
            m = np.swapaxes(xyz.copy(), 1, 2)
            m[:, 2] = 1
            keep = abs(np.linalg.det(m)) > 1e-10
            self.planes[axis] = np.linalg.inv(m[keep]), xyz[keep, :, 2]

    def surface(self, axis, a, b, high=False):
        inverse, z = self.planes[axis]
        weights = inverse @ np.array([a, b, 1.0])
        hit = weights.min(axis=1) > -1e-8
        require(hit.any(), "骨面の投影範囲外")
        values = np.sum(weights[hit] * z[hit], axis=1)
        return values.max() if high else values.min()

    def gap(self, x):
        sq, _, _ = igl.point_mesh_squared_distance(np.ascontiguousarray(x), self.v, self.f)
        return np.sqrt(sq)


def footprint(mesh, bone, tissue, name, case, mounts, row):
    central = name == "central"
    if central:
        x, y, length, width = 4.65, 0.0, 1.5, 3.3
    else:
        # PMC6535955, tables 2 and 3. 軸からみた y と投影の高さは本モデルの設定。
        y, offset, length, width = (2.15, 5.92, 5.49, 1.96) if name == "fds_radial" else (-2.15, 5.97, 5.52, 2.02)
        x = bone.surface(0, y, -2.6) + offset
    x += case["shift"]
    site = tissue["footprint"]
    expected = [x, y, length, width]
    require(
        np.allclose([site[k] for k in ("x", "y", "length", "width")], expected, atol=1e-9, rtol=0), "停止位置・寸法"
    )
    p = np.array(site["proximal_edge_on_bone_mm"])
    require(p.shape == (7, 3) and bone.gap(p).max() < 1e-9, "登録した近位縁が骨面上にない")
    require(
        np.max(abs(p[:, 0] - x)) < 1e-9 and np.max(abs(p[:, 1] - np.linspace(y - width / 2, y + width / 2, 7))) < 1e-9,
        "近位縁の方向・幅",
    )
    require(bool(mounts) == site["attached"] == (case["variant"] != "central-release"), "中央索の付着状態")
    row.update(
        x_mm=x,
        y_mm=y,
        center_z_mm=p[3, 2],
        length_x_mm=length,
        width_y_mm=width,
        edge_chords_mm=np.linalg.norm(np.diff(p, axis=0), axis=1).sum(),
    )
    layers, ny, nx = tissue["grid"]
    nodes = mesh.findall(f"Mesh/Nodes[@name='{name}']/node")
    ids = np.array([int(n.get("id")) for n in nodes]).reshape(layers, ny, nx)
    if not mounts:
        return ids[:, :, -1].ravel()
    require((len(mounts) == 2) == (layers == 1), "拘束面の個数")
    for m in mounts:
        require(np.array_equal(m["node_id"], ids[:, :, -1].ravel()), "遠位端の節点番号")
    xyz = np.fromstring(",".join(n.text for n in nodes), sep=",").reshape(layers, ny, nx, 3)
    X = np.vstack([m["reference_mm"] for m in sorted(mounts, key=lambda o: not o["shell_bottom"])]).reshape(-1, ny, 3)
    require(np.allclose(X[-layers:], xyz[:, :, -1], atol=2e-10, rtol=0), "遠位縁の実座標")
    # FEBio は隣接する各要素の隅で単位法線を作り、平均後は再正規化しない。
    dx = xyz[-1, :, -1] - xyz[-1, :, -2]
    dy = np.diff(xyz[-1, :, -1], axis=0)
    normal = np.zeros_like(dx)
    for adj in (slice(1, None), slice(None, -1)):
        face = np.cross(dx[adj], dy)
        normal[adj] += face / np.linalg.norm(face, axis=1)[:, None]
    normal[1:-1] /= 2
    h = tissue["thickness_mm"]
    require(np.allclose(X[-1] - X[0], normal * h, atol=2e-9, rtol=0), "厚さ方向のベクトル")
    yy = X[-1, :, 1]
    require(
        np.max(abs(X[-1, :, 0] - x)) < 1e-8
        and abs(yy[0] + width / 2 - y) < 1e-8
        and abs(yy[-1] - width / 2 - y) < 1e-8,
        "入力の停止縁",
    )
    z = np.array([bone.surface(2, x, t, central) for t in yy])
    fitted = central and case.get("extensor_profile", "surface") != "surface"
    expected_z = z + (h + (0.12 if fitted else 0.10) if central else -0.065)
    require(np.max(abs(X[-1, :, 2] - expected_z)) < (0.011 if fitted else 1e-8), "停止縁の高さ")
    inner = np.ascontiguousarray(X[0 if central else -1])
    require(np.max(abs(igl.winding_number(bone.v, bone.f, inner))) < 0.5, "停止縁が中節骨の内部にある")
    gap = bone.gap(inner)
    row.update(
        bone_facing_points=ny,
        gap_min_mm=gap.min(),
        gap_max_mm=gap.max(),
        nominal_thickness_mm=h,
        min_director_mm=np.min(np.linalg.norm(X[-1] - X[0], axis=1)),
    )


def prescribed(deck, subdivisions=1):
    sets = {n.get("name"): np.fromstring(n.text, dtype=int, sep=",") for n in deck.findall("Mesh/NodeSet")}
    curves = {n.get("id"): n for n in deck.findall("LoadData/load_controller")}
    cache = {}

    def values(bc):
        scale = float(bc.text)
        key = bc.get("lc")
        if key not in cache:
            curve = curves[key]
            require(curve.findtext("interpolate") == "LINEAR", "入力曲線の補間法")
            cache[key] = np.fromstring(",".join(v.text for v in curve.findall("points/pt")), sep=",").reshape(-1, 2).T
        time, value = cache[key]
        return time, scale * value

    rotation = deck.find("Rigid/rigid_bc[@type='rigid_rotation']")
    rb = deck.find("Material/material[@name='p2']").get("id")
    require(rotation.findtext("rb") == rb and rotation.findtext("dof") == "Rv", "中節骨の回転軸")
    t, a = values(rotation.find("value"))
    if subdivisions != 1:
        # 回転の指令はそのまま。付着節点の補間点でも同じ角度の剛体位置を検算する。
        extended = np.r_[
            np.concatenate(
                [
                    np.linspace(x, y, subdivisions if b != c else 1, endpoint=False)
                    for x, y, b, c in zip(t[:-1], t[1:], a[:-1], a[1:], strict=True)
                ]
            ),
            t[-1],
        ]
        a = np.interp(extended, t, a)
        t = extended
    dofs = {}
    for bc in deck.findall("Boundary/bc"):
        dof = bc.findtext("dof")
        if dof not in ("x", "y", "z", "sx", "sy", "sz"):
            continue
        q, v = values(bc.find("value"))
        require(
            np.array_equal(t, q)
            or (subdivisions != 1 and t.shape == q.shape and np.allclose(t, q, rtol=0, atol=1.0e-11))
            or (not v.any() and q[0] <= t[0] and q[-1] >= t[-1]),
            "支持点の角度刻み",
        )
        for node in sets[bc.get("node_set")]:
            require((node, dof) not in dofs, "二重の変位拘束")
            dofs[node, dof] = v if len(q) == len(t) else np.zeros_like(t)
    return a, dofs


def plate_edges(mesh, tissue, mounts, dofs):
    """A3 の周方向の両端だけを支持し、中央に変位を指定していないことを確認。"""
    nodes = mesh.findall("Mesh/Nodes[@name='a3']/node")
    grid = tissue["grid"]
    ids = np.array([int(n.get("id")) for n in nodes]).reshape(grid)
    edges = ids[:, [0, -1], :].ravel()
    require({m["shell_bottom"] for m in mounts} == ({False, True} if grid[0] == 1 else {False}), "A3 の支持面")
    require(all(np.array_equal(m["node_id"], edges) for m in mounts), "A3 の支持節点")
    interior = set(ids[:, 1:-1, :].ravel())
    require(not interior.intersection(i for i, _ in dofs), "A3 の内部に変位拘束がある")
    xyz = np.fromstring(",".join(n.text for n in nodes), sep=",").reshape(*grid, 3)
    ref = next(m["reference_mm"] for m in mounts if not m["shell_bottom"])
    require(np.allclose(ref, xyz[:, [0, -1]].reshape(-1, 3), rtol=0, atol=2e-10), "A3 の節点座標")


def motion(mounts, target, angle, dofs, travel):
    # x + iz で y 軸回りの剛体回転を計算。掌側板の支持点だけは半角の座標で並進も加える。
    worst = 0.0
    plate = target == "volar_plate"
    for m in mounts:
        require(m["target"] == target and m["fraction"] == (0.5 if plate else 1.0), "支持先と運動")
        s = "s" if m["shell_bottom"] else ""
        for i, (x, _y, z) in zip(m["node_id"], m["reference_mm"], strict=True):
            u, v, w = (dofs[i, s + k] for k in "xyz")
            pt = complex(x, z)
            expected = (
                (pt - 1j * travel * (1 - np.cos(angle))) * np.exp(-0.5j * angle) if plate else pt * np.exp(-1j * angle)
            )
            error = np.hypot(abs((pt + u + 1j * w) - expected), v)
            require(np.max(error) < 1e-8, "支持部の変位指定")
            worst = max(worst, error.max())
    return worst


def inspect(job, code, name, bone):
    meta = json.loads((job / "case.json").read_bytes())
    case = meta["case"]
    deck = (job / "input/model.feb").read_bytes()
    raw = (job / "input/registration.json").read_bytes()
    for data, k in [(deck, "input_sha256"), (raw, "registration_sha256")]:
        require(hashlib.sha256(data).hexdigest() == meta[k], k)
    r = json.loads(raw)
    require(code == r["case_id"], "登録表と入力の識別子")
    expected = (
        {"fdp", "fds_radial", "fds_ulnar", "a3"}
        if case["variant"] == "flexors"
        else {"central", "triangle", "band_radial", "band_ulnar", "retinaculum_radial", "retinaculum_ulnar"}
    )
    require(set(r["tissues"]) == expected, "登録組織の過不足")
    require(all(m["tissue"] in expected - {"triangle"} for m in r["mounts"]), "支持組織の過不足")
    mesh = ET.fromstring(deck)
    angle, dofs = prescribed(mesh, case.get("mount_substeps", 1))
    require(abs(np.rad2deg(angle.max()) - case["angle"]) < 1e-8 and angle[0] == angle[-1] == 0, "指定角度")
    for key, tissue in r["tissues"].items():
        if key == "triangle":
            continue
        mounts = [m for m in r["mounts"] if m["tissue"] == key]
        target = "P2" if key in P2_SITES else "volar_plate" if key in PLATE else "distal_grip"
        row = dict(
            name=name,
            tissue=key,
            target=target,
            attached=bool(mounts),
            driven_points=sum(len(m["node_id"]) for m in mounts),
            states=len(angle),
        )
        if key in P2_SITES:
            free = footprint(mesh, bone, tissue, key, case, mounts, row)
            if free is not None:
                require(not set(free).intersection(i for i, _ in dofs), "停止解除後も遠位端が拘束されている")
        else:
            require(mounts, "支持がない")
            if key == "a3":
                plate_edges(mesh, tissue, mounts, dofs)
        if mounts:
            row["max_motion_error_mm"] = motion(mounts, target, angle, dofs, case["plate_travel"])
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("batch", type=Path)
    cli.add_argument(
        "--bones", type=Path, default=Path(__file__).resolve().parents[1] / "src/fingersim/fem/pip/data/index.npz"
    )
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    bone = Cortex(args.bones)
    cases = json.loads((args.batch / "pip-input.json").read_bytes())["cases"]
    require(cases and len(set(cases.values())) == len(cases), "未指定または重複した試行")
    rows = []
    for name, code in cases.items():
        require(code.startswith("P01-") and Path(code).name == code, "入力フォルダ名")
        try:
            rows.extend(inspect(args.batch / code, code, name, bone))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    with args.out.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(
        len(cases),
        "trials,",
        len(rows),
        "support records,",
        sum(r.get("bone_facing_points", 0) for r in rows),
        "cortical samples",
    )


if __name__ == "__main__":
    main()
