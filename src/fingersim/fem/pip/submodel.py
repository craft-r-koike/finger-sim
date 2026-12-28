"""PIP 全体の出力を出典とする切断面の境界値と、局所試験の入出力。"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from .. import jobs, worker
from ..model import tag
from .geometry import rotate
from .mechanics import history
from .model import PipCase

PARENT = PipCase(level=2, solid_layers=2)
CELLS = 32


def reference(folder, *, cycle=False, cells=CELLS):
    """一次出力の必須姿勢を P2 座標系に戻す。各姿勢で切り出す範囲が無接触か確認。"""
    meta = json.loads((folder / "case.json").read_text())
    if PipCase(**meta["case"]) != PARENT:
        raise ValueError("境界の出典は全付着・面内細分割・厚さ 2 層の基準立体です")
    jobs.verify_registration(folder, meta)
    trial = jobs.read_trial(folder, PARENT, meta)
    if trial.row["status"] != "completed":
        raise ValueError("全体モデルが単独検査を通過していません")
    d, f = trial.deck, trial.fields
    ids = d.base_indices if cycle else d.base_indices[: np.flatnonzero(PARENT.angles == 30)[0] + 1]
    # 全体の保存された追加刻みも含めて、切り出した部分に外力がないことを確認。
    through = slice(None, ids[-1] + 1)
    rows, cols = np.array(d.sheets["central"].nodes.shape[1:]) - 1
    for domain in (1, 3):
        normal = f["fs normal load", domain][through, : rows * cols, 0].reshape(-1, rows, cols)
        if np.any(normal[:, :, -cells:]):
            raise ValueError("局所モデルに無視できない骨接触があります")
    x = history(d, f)["central"][ids, :, :, -cells - 1 :]
    local = rotate(x, -d.angles[ids, None, None, None])
    if np.max(abs(local[..., -1, :] - local[0, ..., -1, :])) > 1e-6:
        raise ValueError("全体の停止端が P2 と同じ剛体運動をしていません")
    provenance = dict(
        parent=PARENT.key,
        parent_status=trial.row["status"],
        input_sha256=meta["input_sha256"],
        xplt_sha256=trial.row["xplt_sha256"],
        rows=int(rows),
        columns=cells,
        last_flexion_deg=90 if cycle else 30,
        contact_load_N=0.0,
    )
    return local, d.angles[ids], d.times[ids], provenance


@dataclass
class LocalCase:
    times: np.ndarray
    angles: np.ndarray
    layers: int
    central_shell: str
    layer_spacing = "uniform"
    volar_grid = "native"
    contact = True  # 全体と同じ Broyden・非対称接線を初期化。接触対は生成しない。
    dynamic = False

    @property
    def forces(self):
        return PARENT.forces[: len(self.times)]


def cut_motion(d, ids, u, bottom=False):
    paths = u.reshape(len(u), -1, 3).transpose(1, 2, 0)
    for node, motion in zip(ids.ravel(), paths, strict=True):
        for axis, values in zip("xyz", motion, strict=True):
            d.move([node], axis, 1, (bottom,), d.curve(d.times, values.round(11)))


def plot_fields(d, kind):
    layers = d.case.layers
    for item in (d.contact, d.loads, d.rigid):
        d.root.remove(item)
    plot = tag(d.output, "plotfile", type="febio")
    fields = ["displacement", "reaction forces", "stress"]
    if not layers:
        fields += ["shell displacement", "fs shell reactions", "nodal shell director"]
    fields += ["fs eas energy" if kind == "eas" else "element strain energy"]
    for key in fields:
        tag(plot, "var", type=key)
    tag(plot, "compression", 0)
    ET.indent(d.root)


def write_input(path, d, case):
    model = path / "input/model.feb"
    model.parent.mkdir(parents=True)
    model.write_bytes(d.xml())
    jobs.save(
        path / "case.json",
        dict(
            format=1,
            case=case,
            input_sha256=worker.digest(model),
            nodes=d.n,
            elements=d.ne,
            units=["N", "mm", "s", "t"],
        ),
    )


def verify_output(path, d, case):
    name = path.name
    meta = json.loads((path / "case.json").read_text())
    info = json.loads((path / "worker.json").read_text())
    raw = path / "raw"
    source = path / "input/model.feb"
    if worker.digest(source) != meta["input_sha256"] or source.read_bytes() != d.xml():
        raise ValueError(f"{name} の入力が切断面の運動と一致しません")
    if meta["case"] != case:
        raise ValueError(f"{name} の形式と分割の記録の不一致")
    if info["linear_solver"] != "pardiso":
        raise ValueError(f"{name} の線形ソルバが不一致です")
    for filename in ("solve.xplt", "solve.log", "console.txt"):
        if worker.digest(raw / filename) != info["files"][filename]:
            raise ValueError(f"{name} の一次出力が一致しません")
    return meta, info, raw
