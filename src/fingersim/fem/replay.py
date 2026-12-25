"""検査を通過した接触試験を、ソルバやサーバなしで読める HTML にする。"""

from __future__ import annotations

import base64
import gzip
import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import jobs
from .contact_metrics import axial_fields, body_history, simultaneous_mask
from .convergence import compare_trials
from .model import CONTACT_TESTS
from .solid import Solid


def packed(array):
    data = np.ascontiguousarray(array, dtype="<f4")
    return base64.b64encode(gzip.compress(data.tobytes(), compresslevel=3, mtime=0)).decode("ascii")


def comparison_records(packets):
    """同じ分割で刻み・荷重を変えた観測を、それぞれの入力に対応させて残す。"""
    matched = [p for p in packets if "solid" in p]
    counts = Counter(p["id"] for p in matched)
    result = {}
    for packet in matched:
        key = packet["id"]
        if counts[key] > 1:
            key += "-" + packet["input_sha256"]
        result[key] = dict(
            shell_input_sha256=packet["input_sha256"], **{k: v for k, v in packet["solid"].items() if k != "series"}
        )
    return result


def _packet(job, c, meta, reference=None):
    # 再生前に入力、一次ファイルのハッシュ、全増分の検査をやり直す。
    trial = jobs.read_trial(job, c, meta)
    row = trial.row
    if row["status"] != "completed":
        raise ValueError(f"{c.key} が不合格のため再生を中止しました")
    if c.solid_layers:
        raise ValueError("立体参照解は、対応するシェルと一緒に --reference で指定してください")
    deck, data, series = trial.deck, trial.fields, trial.series
    bodies = body_history(deck, data)
    parts = []
    for domain, (part, (xyz, ids, _)) in enumerate(deck.pieces.items(), 1):
        if part in bodies:
            q = bodies[part]
            vertices = np.stack([q.top, q.back], axis=1)
            fronts = data["fs front contact", 0][:, ids[-1] - 1]
            back_field = "fs front contact" if isinstance(q, Solid) else "fs back contact"
            backs = data[back_field, 0][:, ids[0] - 1]
        else:
            nodes = ids[::-1] - 1
            vertices = xyz[nodes - nodes.min()] + data["displacement", 0][:, nodes]
            fronts, backs = (data["fs front contact", 0][:, f] for f in nodes)
        contact = np.stack([fronts, backs], axis=1)
        loads = np.linalg.norm(contact, axis=-1)
        shared = None
        if part in {"superficial", "strip"}:
            shared = packed(simultaneous_mask(fronts, backs, skip_ends=part == "superficial"))
        local = None
        if c.test == "F09":
            stress, strain = axial_fields(bodies[part], part, data["stress", domain].astype(float))
            layers = 0
            if stress.ndim == 4:
                layers = stress.shape[1]
                stress, strain = stress.mean(axis=1), strain.mean(axis=1)
            local = dict(
                layers=layers,
                first=int(deck.mesh.findall("Elements")[domain - 1][0].get("id")),
                stress=packed(stress),
                strain=packed(strain),
                max_stress=float(np.max(np.abs(stress))),
                max_strain=float(np.max(np.abs(strain))),
                mass_mg=row["metrics"][part + "_mass_mg"],
            )
        parts.append(
            dict(
                id=part,
                local=local,
                rows=vertices.shape[2],
                cols=vertices.shape[3],
                points=packed(vertices),
                loads=packed(loads),
                shared=shared,
                first_node=int(ids.min()),
                vectors=packed(contact) if shared else None,
                peak=float(loads.max()),
            )
        )
    packet = dict(
        id=c.key,
        case=asdict(c),
        elements=deck.ne,
        nodes=deck.n,
        vreg=c.regularization,
        input_sha256=meta["input_sha256"],
        solver_patch=row.get("contact_patch_sha256"),
        maxIterations=row["max_contact_iterations"],
        parts=parts,
        times=c.times.tolist(),
        series={k: v.tolist() for k, v in series.items()},
    )
    if reference is not None:
        comparison = compare_trials(trial, reference, c.representation + "-vs-solid")
        transfer = comparison["transfer"]
        packet["solid"] = dict(
            layers=reference.deck.case.solid_layers,
            elements=reference.deck.ne,
            input_sha256=reference.row["input_sha256"],
            transfer_ok=transfer["ok"],
            distribution_ok=comparison["distribution"]["ok"],
            differences={k: v.get("relative_to_peak") for k, v in transfer["checks"].items()},
            series={k: v.tolist() for k, v in reference.series.items()},
        )
    return packet


def render(directories: list[Path], output: Path, *, reference: Path | list[Path] | None = None):
    """同じケースの荷重・摩擦・時刻刻みの異なる実行も比較可能。"""
    if output.suffix.lower() != ".html" or output.exists():
        raise ValueError("出力先に新しい .html ファイルを指定してください")
    packets = []
    references = {}
    used = set()
    for source in [reference] if isinstance(reference, Path) else reference or []:
        candidates = [
            x for x in jobs.batches(source) if x[1].test == "F09" and x[1].variant == "pull" and x[1].solid_layers
        ]
        if len(candidates) != 1:
            raise ValueError("--reference には立体の F09-pull を一つ含むバッチを指定してください")
        solid = jobs.read_trial(*candidates[0])
        if solid.row["status"] != "completed":
            raise ValueError("不合格の立体参照解は重ねられません")
        solid.fields = None
        key = replace(solid.deck.case, solid_layers=0)
        if key in references:
            raise ValueError("同じ条件の立体参照解が複数あります")
        references[key] = solid
    for root in directories:
        report = json.loads((root / "report.json").read_text("utf-8"))
        if not report["ok"]:
            raise ValueError(f"不合格の試行を含むバッチです {root}")
        for job, c, meta in jobs.batches(root):
            if c.test in CONTACT_TESTS:
                key = replace(c, sheath_layers=0)
                solid = references.get(key)
                match = solid is not None and c.sheath_layers in (0, solid.deck.case.solid_layers)
                if match:
                    used.add(key)
                packets.append(_packet(job, c, meta, solid if match else None))
    if not packets:
        raise ValueError("F07〜F09 の検査済みバッチを指定してください")
    if references.keys() != used:
        raise ValueError("同じ物性・荷重・形状・刻みのシェルがありません")
    packets.sort(key=lambda p: 0 if p["case"]["variant"] == "pull" else 1)
    folder = Path(__file__).with_name("viewer")
    template = (folder / "index.html").read_text("utf8")
    package = json.dumps(packets, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    result = (
        template.replace("/* STYLE */", (folder / "view.css").read_text("utf8"))
        .replace("/* CODE */", (folder / "view.js").read_text("utf8"))
        .replace("<!-- DATA -->", package)
    )
    with output.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(result)
    return comparison_records(packets)
