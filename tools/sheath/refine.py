"""連続膜の元の四辺形を保ち、接触面とその直下の HEX8 を局所分割する。"""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from fingersim.fem.pip.constitutive import gradients
from fingersim.fem.pip.sheath import FLEXORS, stations
from fingersim.fem.pip.wide import WideCase, WideDeck

# 各増分内の反復・自動再試行は、標準モデルの設定を引き継ぐ。
RUNS = {
    "A": (4, 1, False),
    "B": (8, 1, False),
    "C": (16, 1, False),
    "D": (8, 2, False),
    "E": (8, 4, False),
    "F": (8, 2, True),
    "G": (8, 4, True),
}


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def values(ids):
    return ",".join(map(str, ids))


def patch_cells(shape):
    x = stations()
    if shape != (3, 17, len(x)):
        raise ValueError("連続膜の基準格子が変わっています")
    # 前回の標準試験での出口と、刻み半減試験で見えた PIP 遠位の局所貫入。
    # 付着・側壁には新しい節点を置かない。
    j, i = np.indices((shape[1] - 1, shape[2] - 1))
    return (j >= 5) & (j < 11) & (((x[i] >= 2.4) & (x[i] < 6.57)) | (x[i] >= 22.4))


def quad(grid, j, i, h):
    return [grid[j, i], grid[j, i + h], grid[j + h, i + h], grid[j + h, i]]


def divide(d, root, n):
    """厚さ2層を保持し、隣接する粗要素との境界上でだけ、変位を線形に補間。"""
    mesh = root.find("Mesh")
    sh = d.sheets["sheath"]
    mask = patch_cells(sh.nodes.shape)
    layers, ny, nx = sh.nodes.shape
    coarse = np.vstack([v[0] for v in d.pieces.values()])
    grid = np.zeros((layers, (ny - 1) * n + 1, (nx - 1) * n + 1), dtype=int)
    grid[:, ::n, ::n] = sh.nodes
    new_xyz, constraints = [], {}
    block = ET.Element("Nodes", name="sheath_refined")
    mesh.insert(list(mesh).index(mesh.find("Surface")), block)
    for j, i in np.argwhere(mask):
        for a in range(n + 1):
            for b in range(n + 1):
                y, x = j * n + a, i * n + b
                if grid[0, y, x]:
                    continue
                weights = np.array([(n - a) * (n - b), (n - a) * b, a * b, a * (n - b)]) / n**2
                edge = (
                    (a == 0 and not mask[j - 1, i])
                    or (a == n and not mask[j + 1, i])
                    or (b == 0 and not mask[j, i - 1])
                    or (b == n and i + 1 < nx - 1 and not mask[j, i + 1])
                )
                for k in range(layers):
                    parent = np.array(quad(sh.nodes[k], j, i, 1))
                    p = weights @ coarse[parent - 1]
                    node = d.n + len(new_xyz) + 1
                    new_xyz.append(p)
                    grid[k, y, x] = node
                    ET.SubElement(block, "node", id=str(node)).text = values(p)
                    if edge:
                        constraints[node] = [(int(c), float(w)) for c, w in zip(parent, weights, strict=True) if w]
    for node, child in constraints.items():
        if len(child) != 2 or sum(w for _, w in child) != 1:
            raise ValueError("粗細境界の補間係数が不正です")
        for dof in "xyz":
            bc = ET.SubElement(root.find("Boundary"), "bc", type="linear constraint")
            ET.SubElement(bc, "node").text = str(node)
            ET.SubElement(bc, "dof").text = dof
            for nid, w in child:
                sub = ET.SubElement(bc, "child_dof")
                ET.SubElement(sub, "node").text = str(nid)
                ET.SubElement(sub, "dof").text = dof
                ET.SubElement(sub, "value").text = str(w)

    ids = []
    parent_id = []
    for j, i in np.ndindex(mask.shape):
        h = 1 if mask[j, i] else n
        for a in range(0, n, h):
            for b in range(0, n, h):
                ids.append([quad(layer, n * j + a, n * i + b, h) for layer in grid])
                parent_id.append(j * (nx - 1) + i)
    faces = np.asarray(ids, int).transpose(1, 0, 2)
    if faces.min() < 1:
        raise ValueError("未定義の節点")
    cells = np.concatenate([faces[:-1], faces[1:]], axis=2).reshape(-1, 8)
    parents = np.concatenate([np.asarray(parent_id) + k * mask.size for k in range(layers - 1)])
    elems = mesh.find("Elements[@name='sheath']")
    original = np.array([c.text.split(",") for c in elems], int)
    coords = np.vstack([coarse, new_xyz])
    # 双一次面をそのまま分割し、元の HEX8 ごとに体積を照合する。
    v0 = gradients(coarse[original - 1])[1].sum(axis=1)
    v1 = gradients(coords[cells - 1])[1].sum(axis=1)
    discrepancy = np.abs(np.bincount(parents, weights=v1) - v0)
    if np.max(discrepancy) > 1e-11:
        raise ValueError("親要素の体積が変わりました")
    elems[:] = []
    for c in cells:
        ET.SubElement(elems, "elem").text = values(c)
    # 要素の通し番号だけ詰め直す。節点番号、組織、材料データの親子関係は固定。
    for eid, e in enumerate(mesh.findall("Elements/elem"), 1):
        e.set("id", str(eid))
    for field in root.find("MeshData"):
        if field.get("elem_set") != "sheath":
            raise ValueError("想定外の要素データです")
        old = [c.text for c in field]
        field[:] = []
        for lid, pos in enumerate(parents, 1):
            ET.SubElement(field, "elem", lid=str(lid)).text = old[pos]
    for tendon in FLEXORS:
        where = mesh.find(f"Surface[@name='sheath_{tendon}a']")
        where[:] = []
        for fid, face in enumerate(faces[-1], 1):
            ET.SubElement(where, "quad4", id=str(fid)).text = values(face)
    return dict(
        grid=grid,
        faces=faces,
        coords=coords,
        cells=cells,
        parents=parents,
        constraints=constraints,
        volume_error=float(discrepancy.max()),
        added=len(new_xyz),
        patches=int(mask.sum()),
    )


def time_grid(root, divisions, stop_ms):
    control = root.find("Control")
    if stop_ms < 39 or stop_ms % 3 or stop_ms > 600:
        raise ValueError("終了時刻は39〜600 msの3 msの倍数です")
    control.find("time_steps").text = str(stop_ms // 3)
    if control.find("time_stepper/dtmax").get("lc") != "1":
        raise ValueError("刻み制御が変わりました")
    pts = root.find("LoadData/load_controller[@id='1']/points")
    for i in reversed(range(11, stop_ms // 3)):
        for s in reversed(range(1, divisions)):
            pt = ET.Element("pt")
            pt.text = f"{(3000 * i + 3000 * s / divisions) / 1e6},0.003"
            pt.tail = pts[i].tail
            pts.insert(i + 1, pt)


def generate(label, stop_ms=39, *, native=False):
    nstep, n, aug = RUNS[label]
    d = WideDeck(WideCase(sheath="full"))
    src = d.xml()
    expected = Path(__file__).resolve().parents[2] / "docs/fem/measurements/ip-glide/standard-summary.json"
    if digest(src) != json.loads(expected.read_bytes())["input_sha256"]:
        raise ValueError("基準モデルと一致しません")
    root = ET.fromstring(src)
    time_grid(root, nstep, stop_ms)
    split = divide(d, root, n) if n > 1 else None
    for tendon in FLEXORS:
        pair = root.find(f"Contact/contact[@name='sheath_{tendon}']")
        if aug:
            pair.find("laugon").text = "1"
        if n > 1 and not native:
            pair.set("type", "refined-sliding-elastic")
    orig = ET.fromstring(src)
    for key in ("Material", "MeshDomains", "Rigid", "Loads", "Output"):
        if ET.tostring(root.find(key)) != ET.tostring(orig.find(key)):
            raise ValueError(key)
    for key in ("Mesh/Nodes", "Mesh/NodeSet", "Boundary/bc", "LoadData/load_controller"):
        new, old = root.findall(key), orig.findall(key)
        for j, item in enumerate(old):
            if key.startswith("LoadData") and j == 0:
                continue
            if ET.tostring(item) != ET.tostring(new[j]):
                raise ValueError(key)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    info = dict(
        format=1,
        trial=label,
        input_sha256=digest(data),
        reference_sha256=digest(src),
        duration_ms=stop_ms,
        fine_from_ms=33,
        max_interval_ms=3 / nstep,
        divisions=n,
        augmented=aug,
        extended_profile=bool(n > 1 and not native),
        penalty_N_mm3=42,
        base_nodes=d.n,
        original_nodes_and_attachments_identical=True,
        extra_nodes=split["added"] if split else 0,
        hanging_nodes=len(split["constraints"]) if split else 0,
        original_facets_refined=split["patches"] if split else 0,
        max_parent_volume_error_mm3=split["volume_error"] if split else 0,
        sheath_hex8=len(split["cells"]) if split else 3200,
    )
    return d, data, info, split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("trial", nargs="+", choices=RUNS)
    parser.add_argument("--stop-ms", type=int, default=39)
    parser.add_argument("--native", action="store_true", help="格子遷移部の行列拡張なしでの診断")
    args = parser.parse_args()
    for label in args.trial:
        folder = args.output / label
        _, data, info, _ = generate(label, args.stop_ms, native=args.native)
        (folder / "input").mkdir(parents=True, exist_ok=False)
        (folder / "input/model.feb").write_bytes(data)
        (folder / "case.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        print(info, flush=True)
