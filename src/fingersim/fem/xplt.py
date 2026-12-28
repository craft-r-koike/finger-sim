"""FEBio 4.13 の非圧縮 XPLT (0x35)。固定メッシュの試験で使う型だけ読む。"""

from __future__ import annotations

import mmap
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

import numpy as np


def chunks(block: memoryview) -> Iterator[tuple[int, memoryview]]:
    pos = 0
    while pos < len(block):
        if pos + 8 > len(block):
            raise ValueError("XPLT: truncated header")
        key, size = struct.unpack_from("<II", block, pos)
        pos += 8
        if pos + size > len(block):
            raise ValueError("XPLT: truncated data")
        yield key, block[pos : pos + size]
        pos += size


def entries(block):
    out = {}
    for k, v in chunks(block):
        if k in out:
            raise ValueError(f"XPLT: duplicate {k:x}")
        out[k] = v
    return out


def number(field):
    return struct.unpack("<I", field)[0]


def saved_times(path: Path) -> np.ndarray:
    """非圧縮データの状態時刻を列挙。時刻と計算の完了判定は呼び出し側で行う。"""
    found = []
    with path.open("rb") as fp, mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        if buf[:4] != b"BEF\0":
            raise ValueError("XPLT: invalid signature")
        pos = 4
        while pos < len(buf):
            if pos + 8 > len(buf):
                raise ValueError("XPLT: truncated header")
            key, size = struct.unpack_from("<II", buf, pos)
            pos += 8
            if pos + size > len(buf):
                raise ValueError("XPLT: truncated state")
            if key == 0x02000000:
                if size < 8:
                    raise ValueError("XPLT: missing state header")
                group, n = struct.unpack_from("<II", buf, pos)
                if group != 0x02010000 or n > size - 8:
                    raise ValueError("XPLT: malformed state header")
                hdr = entries(memoryview(buf[pos + 8 : pos + 8 + n]))
                try:
                    found.append(struct.unpack("<f", hdr[0x02010002])[0])
                except (KeyError, struct.error) as exc:
                    raise ValueError("XPLT: missing state time") from exc
            pos += size
    t = np.asarray(found)
    if not len(t) or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("XPLT: incomplete or nonmonotone times")
    return t


def state_times(path: Path, mandatory: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """自動刻みの追加点を残す。指定した折り返し・保存時刻は一つも省略させない。"""
    t = saved_times(path)
    if len(t) < len(mandatory) or not len(mandatory):
        raise ValueError("XPLT: incomplete or nonmonotone times")
    i = np.searchsorted(t, mandatory).clip(0, len(t) - 1)
    i -= (i > 0) & (abs(t[i - 1] - mandatory) < abs(t[i] - mandatory))
    if (
        i[0] != 0
        or i[-1] != len(t) - 1
        or np.any(np.diff(i) <= 0)
        or not np.allclose(t[i], mandatory, rtol=2e-7, atol=1e-9)
    ):
        raise ValueError("XPLT: missing prescribed time")
    t[i] = mandatory
    if np.any(np.diff(t) <= 0):
        raise ValueError("XPLT: ambiguous time")
    return t, i


def dictionary(header):
    root = entries(header)
    props = entries(root[0x01010000])
    if number(props[0x01010001]) != 0x35 or number(props[0x01010004]) != 0:
        raise ValueError("XPLT: need uncompressed 0x35")
    # Dictionary section -> corresponding state section (nodal, domain, surface).
    groups = {0x01023000: 0x02020300, 0x01024000: 0x02020400, 0x01025000: 0x02020500}
    variables = {}
    for group, items in chunks(root[0x01020000]):
        if group not in groups:
            continue
        for i, (_, block) in enumerate(chunks(items), 1):
            fields = entries(block)
            name = bytes(fields[0x01020004]).split(b"\0", 1)[0].decode("ascii")
            kind, fmt = number(fields[0x01020002]), number(fields[0x01020003])
            if kind not in (0, 1, 2) or fmt not in (0, 1, 3):
                raise ValueError(f"XPLT: unsupported format for {name}")
            variables[groups[group], i] = (name, (1, 3, 6)[kind])
    return variables


def verify_mesh(mesh, deck):
    """別の試験の出力や節点・面の並べ替えを検出。XPLT の結合は 0 始まり。"""
    sections = entries(mesh)
    coords = entries(sections[0x01041000])[0x01041200]
    table = np.frombuffer(coords, dtype=[("id", "<i4"), ("xyz", "<f4", (3,))])
    xyz = np.concatenate([part[0] for part in deck.pieces.values()]).astype(np.float32)
    if not np.array_equal(table["id"], np.arange(1, deck.n + 1)) or not np.array_equal(table["xyz"], xyz):
        raise ValueError("XPLT: reference geometry differs from input")
    for name, section, records in (("Elements", 0x01042000, 0x01042200), ("Surface", 0x01043000, 0x01043200)):
        parts = deck.mesh.findall(name)
        if not parts and section not in sections:
            continue
        for part, (_, body) in zip(parts, chunks(sections[section]), strict=True):
            for item, (_, data) in zip(part, chunks(entries(body)[records]), strict=True):
                conn = np.frombuffer(data, dtype="<i4")
                refs = [int(i) - 1 for i in item.text.split(",")]
                if name == "Surface" and conn[1] != len(refs):
                    raise ValueError("XPLT: unexpected contact face size")
                if conn[0] != int(item.get("id")) or conn[-len(refs) :].tolist() != refs:
                    raise ValueError(f"XPLT: connectivity mismatch in {name}")


def file_chunks(fp: BinaryIO) -> Iterator[tuple[int, memoryview]]:
    """上位ブロックごとに読む。全時刻の一次出力と同じ大きさのコピーを避ける。"""
    size = fp.seek(0, 2)
    fp.seek(0)
    if fp.read(4) != b"BEF\0":
        raise ValueError("XPLT: invalid signature")
    while fp.tell() < size:
        head = fp.read(8)
        if len(head) != 8:
            raise ValueError("XPLT: truncated header")
        key, length = struct.unpack("<II", head)
        if fp.tell() + length > size:
            raise ValueError("XPLT: truncated data")
        block = fp.read(length)
        if len(block) != length:
            raise ValueError("XPLT: truncated data")
        yield key, memoryview(block)


def read(path: Path, times: np.ndarray, *, deck=None) -> dict[tuple[str, int], np.ndarray]:
    """(変数名, 0=全節点 / 1始まりの領域・面番号) -> [時刻, 項目, 成分]。"""
    with path.open("rb") as fp:
        return _decode(file_chunks(fp), times, deck)


def _decode(blocks, times, deck):
    try:
        k, root = next(blocks)
        mesh_tag, mesh = next(blocks)
        if k != 0x01000000 or mesh_tag != 0x01040000:
            raise ValueError("XPLT: missing header/mesh")
        if deck is not None:
            verify_mesh(mesh, deck)
        variables = dictionary(root)
        arrays = {}
        count = 0
        for k, block in blocks:
            if k != 0x02000000 or count >= len(times):
                raise ValueError("XPLT: unexpected block or state")
            state = entries(block)
            hdr = entries(state[0x02010000])
            t = struct.unpack("<f", hdr[0x02010002])[0]
            if number(hdr[0x02010003]) or not np.isclose(t, times[count], rtol=2e-6, atol=1e-9):
                raise ValueError(f"XPLT: bad time or unconverged state {count} at {t}")
            present = set()
            for group, records in chunks(state[0x02020000]):
                for _, value in chunks(records):
                    rec = entries(value)
                    name, columns = variables[group, number(rec[0x02020002])]
                    for domain, payload in chunks(rec[0x02020003]):
                        key = (name, domain)
                        vec = np.frombuffer(payload, dtype="<f4").reshape(-1, columns)
                        if not len(vec) or key in present or not np.isfinite(vec).all():
                            raise ValueError(f"XPLT: invalid field {key}")
                        if not count:
                            arrays[key] = np.empty((len(times), *vec.shape), dtype=np.float32)
                        if arrays[key].shape[1:] != vec.shape:
                            raise ValueError(f"XPLT: shape changed for {key}")
                        arrays[key][count] = vec
                        present.add(key)
            if not present or present != arrays.keys():
                raise ValueError("XPLT: field missing")
            count += 1
    except (KeyError, StopIteration, struct.error) as exc:
        raise ValueError(f"XPLT: malformed or missing record {exc}") from exc
    if count != len(times):
        raise ValueError(f"XPLT: expected {len(times)} states, found {count}")
    return arrays
