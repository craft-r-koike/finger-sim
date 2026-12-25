"""試験片の独立な形状検査。xy 平面への射影が 1 対 1 の格子だけを対象とする。"""

from __future__ import annotations

import numpy as np


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _half_grid(x):
    """節点、各辺の中点、各要素中心を評価する。"""
    n, m = x.shape[1:3]
    samples = np.empty((len(x), 2 * n - 1, 2 * m - 1, 3))
    samples[:, ::2, ::2] = x
    samples[:, 1::2, ::2] = (x[:, 1:] + x[:, :-1]) / 2
    samples[:, :, 1::2] = (samples[:, :, 2::2] + samples[:, :, :-2:2]) / 2
    return samples.reshape(len(x), -1, 3)


def _height_gap(x, surface, orientation):
    """双一次要素の xy を Newton 法で反転し、押し込みを正にして z 差を返す。"""
    t, rows, cols = surface.shape[:3]
    du, dv = cols - 1, rows - 1
    p = _half_grid(x)
    frame = np.arange(t)[:, None]
    base = surface[:, 0, 0]
    u = (p[..., 0] - base[:, None, 0]) / (surface[:, 0, -1, 0] - base[:, 0])[:, None] * du
    v = (p[..., 1] - base[:, None, 1]) / (surface[:, -1, 0, 1] - base[:, 1])[:, None] * dv
    # 外側の点も端の双一次要素を延長して判別する。最近傍節点による丸めはしない。
    for _ in range(12):
        i = np.clip(u.astype(int), 0, du - 1)
        j = np.clip(v.astype(int), 0, dv - 1)
        r, s = (u - i)[..., None], (v - j)[..., None]
        a = surface[frame, j, i]
        b = surface[frame, j, i + 1] - a
        c = surface[frame, j + 1, i] - a
        d = surface[frame, j + 1, i + 1] - a - b - c
        xu, xv = b + d * s, c + d * r
        det = _cross(xu, xv)
        if np.any(det <= 1e-10) or not np.isfinite(det).all():
            raise ValueError("xy 面の反転または縮退により隙間を評価できません")
        err = p - (a + b * r + c * s + d * r * s)
        if np.max(np.abs(err[..., :2])) < 1e-8:
            break
        u += _cross(err, xv) / det
        v += _cross(xu, err) / det
    else:
        raise ValueError("接触面の座標の逆算が未収束です")
    inside = (u >= -1e-8) & (u <= du + 1e-8) & (v >= -1e-8) & (v <= dv + 1e-8)
    return np.where(inside, orientation * err[..., 2], -np.inf).max(axis=1)


def overlap_z(lower, upper):
    """両面から検査した z 方向の重なり。すべて離れていれば負。連続衝突判定は含まない。"""
    peak = []
    for start in range(0, len(lower), 16):
        low, high = lower[start : start + 16], upper[start : start + 16]
        value = np.maximum(_height_gap(low, high, 1), _height_gap(high, low, -1))
        if not np.isfinite(value).all():
            raise ValueError("xy 平面で接触対象の重なりがありません")
        peak.append(value)
    return np.concatenate(peak)
