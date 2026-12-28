"""PIP の保存状態を自己完結 HTML にする。時系列の数値は表示座標の量子化前に求める。"""

from __future__ import annotations

import base64
import gzip
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .. import jobs
from . import edge_spacing, excursion
from .comparison import Observation, comparisons
from .geometry import bones, footprints
from .mechanics import STATIONS, history, pulley_layers, surface_strain
from .metrics import through_forces
from .model import PLATE_TRAVEL
from .pressure import primary_grids

RESOLUTION = 500  # 1 単位は 2 µm。x、y、z の絶対座標。
STRAIN_SCALE = 10000  # 0.01 パーセントポイント刻み


def encode(x, scale=RESOLUTION):
    scaled = np.rint(x * scale)
    if not np.isfinite(scaled).all() or np.max(abs(scaled)) > 32767:
        raise ValueError("PIP の表示範囲を超えています")
    coords = scaled.astype("<i2")
    coords[1:] = np.diff(coords, axis=0)
    return base64.b64encode(gzip.compress(coords.tobytes(), compresslevel=5, mtime=0)).decode("ascii")


def numbers(values):
    return [round(float(x), 8) if np.isfinite(x) else None for x in values]


def material_sections(grid, *, volar=False):
    """無荷重時の中央線で決めた要素番号と自然座標を全フレームで固定する。"""
    mid = grid.mean(0) if len(grid) == 2 else grid[len(grid) // 2]
    x = mid[mid.shape[0] // 2, :, 0]
    if np.any(np.diff(x) <= 0):
        raise ValueError("標点の基準線が単調ではありません")
    sites = [-p for p in STATIONS] + [6] if volar else [-8, 0, 6]
    return [
        dict(x=start, index=float(np.interp(start, x, np.arange(len(x))))) for start in sites if x[0] < start < x[-1]
    ]


def local_pressures(trial, record):
    """XPLT の接触中の主面だけを元の精度で格納。順位は曲線の値に照合する。"""
    d = trial.deck
    ix = d.base_indices[d.case.preload :]
    result = {}
    for index, (key, ((primary, _), _)) in enumerate(d.contacts.items()):
        if primary.shape[-1] != 4:
            continue
        groups = primary_grids(d, key)
        load, area = [trial.fields["fs " + k, 2 * index + 1][ix, :, 0] for k in ("normal load", "contact area")]
        if (
            area.shape != (len(ix), primary.size // 4)
            or load.shape != area.shape
            or not np.isfinite(area).all()
            or not np.isfinite(load).all()
            or np.any(area < 0)
            or np.any(load < 0)
            or np.any((area == 0) & (load != 0))
        ):
            raise ValueError("表示する接触面積または法線荷重が不正です")
        ranks, offsets, rows = [], [0], []
        for a, f, value in zip(area, load, record.series[key + "_p95_MPa"], strict=True):
            ids = np.flatnonzero(a > 0)
            ranks.append(None)
            offsets.append(offsets[-1] + len(ids))
            if not len(ids):
                if not np.isnan(value):
                    raise ValueError("離隔した面に面圧が記録されています")
                continue
            p = f[ids].astype(float) / a[ids]
            order = p.argsort()
            cumulative = a[ids[order]].astype(float).cumsum()
            at = order[np.searchsorted(cumulative, 0.95 * cumulative[-1])]
            if not np.isclose(p[at], value, atol=1e-12, rtol=1e-10):
                raise ValueError("表示する面の圧力と P95 の曲線が一致しません")
            ranks[-1] = int(ids[at])
            rows.append(np.column_stack([ids, f[ids], a[ids]]))
        raw = np.vstack(rows).astype("<f4").tobytes() if rows else b""
        result[key] = dict(
            parts=groups,
            count=area.shape[1],
            offsets=offsets,
            ranks=ranks,
            data=base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode("ascii"),
        )
    return result


def packet(trial, record, *, include_mesh=True):
    d = trial.deck
    c = d.case
    info = {
        k: trial.row.get(k)
        for k in (
            "id",
            "status",
            "reason",
            "last_angle_deg",
            "last_phase",
            "last_geometry",
            "process_s",
            "peak_rss_bytes",
            "threads",
            "steps",
            "extra_steps",
            "retries",
            "violations",
            "input_sha256",
            "metrics",
        )
    }
    result = dict(case=asdict(c), summary=info, checks=trial.checks)
    if not record.series:
        return result
    result.update(
        series={k: numbers(x) for k, x in record.series.items()},
        times=numbers(d.times[d.base_indices[c.preload :]]),
        excursion=list(excursion.comparison(record)),
        layers=pulley_layers(trial, record),
    )
    if not include_mesh:
        # 大規模な細分条件もグラフと数値では比較できるようにする。
        return result
    # 先頭は無荷重の参照形状。次から張力の立ち上げを終えた 0°〜最大角度〜0°。
    ix = np.r_[0, d.base_indices[c.preload :]]
    positions = history(d, trial.fields, with_support=True)
    shapes = {}
    for k, x in positions.items():
        # 立体モデルも実際の上面・下面を表示。内部節点は HDF5 に保存。
        faces = x[ix][:, [0, -1]]
        shapes[k] = dict(shape=faces.shape[1:4], data=encode(faces))
        if k == "a3":
            shapes[k]["strain"] = encode(surface_strain(faces), STRAIN_SCALE)
        if k == "fdp":
            push = through_forces(d.sheets[k], trial.fields, x)[ix[1:]]
            shapes[k]["push"] = base64.b64encode(
                gzip.compress(push.astype("<f4").tobytes(), compresslevel=5, mtime=0)
            ).decode("ascii")
        if k == "central":
            shapes[k]["rim"] = x.shape[3] - 1 - c.footprint_cells
        if d.deformable[k].axis == 2:
            rows = edge_spacing.sample_rows(c, k)
            if rows is not None:
                shapes[k]["midRow"] = int(rows[len(rows) // 2])
            shapes[k]["marks"] = material_sections(x[0] if rows is None else x[0][:, rows], volar=c.volar)
    result.update(
        mesh=shapes,
        pressure=local_pressures(trial, record),
        sites={k: p.grid().round(5).tolist() for k, p in footprints(c.shift).items() if k in d.sheets},
    )
    return result


def render(directories, output):
    if output.suffix.lower() != ".html":
        raise ValueError(".html の出力先を指定してください")
    if output.exists():
        raise FileExistsError(f"既存の結果を上書きしません {output}")
    records = []
    packets = []
    seen = set()
    for root in directories:
        for job, c, meta in jobs.batches(root):
            if c.test != "P01" or c.key in seen:
                raise ValueError("P01 の試験を重複なく指定してください")
            seen.add(c.key)
            trial = jobs.read_trial(job, c, meta)
            item = Observation.from_trial(trial)
            records.append(item)
            packets.append(packet(trial, item))
            del trial
    write_html(output, records, packets)


def write_html(output, records, packets, *, study=None):
    """検査済みの同一試行から生成した計測値と表示座標をまとめて保存する。"""
    if not any("mesh" in item for item in packets):
        raise ValueError("完走した P01 の保存状態がありません")
    pairs = comparisons(records)
    for pair in pairs:
        for value in pair.get("curves", {}).values():
            value.pop("errors", None)
        pair.pop("points", None)
    ct = [dict(name=b.name, v=b.vertices.round(5).ravel().tolist(), f=b.faces.ravel().tolist()) for b in bones()]
    data = json.dumps(
        dict(
            resolution=RESOLUTION,
            strainScale=STRAIN_SCALE,
            plateTravel=PLATE_TRAVEL,
            bones=ct,
            records=packets,
            pairs=pairs,
            study=study,
        ),
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).replace("<", "\\u003c")
    folder = Path(__file__).with_name("viewer")
    html = (folder / "index.html").read_text("utf8")
    for name in ("view.css", "scene.js", "contact-map.js", "pressure.js", "response.js", "view.js"):
        html = html.replace("/* " + name + " */", (folder / name).read_text("utf8"))
    with output.open("x", encoding="utf8", newline="\n") as fp:
        fp.write(html.replace("<!-- DATA -->", data))
