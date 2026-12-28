"""近位端の移動と示指の標本実験との比較。接触面での滑走と区別する。"""

from __future__ import annotations

import numpy as np

# Franko et al. (2011) tables 1–2, index PIP, doi:10.1016/j.jbiomech.2011.04.025.
# 一次近似の傾き ± SEM [mm]、三次近似の微分 dS/dθ [mm] の係数、
# 後者の角度範囲 [rad]。示指の 2 腱についてだけ使用する。
REFERENCE = {
    "fdp": (10.71, 0.34, (15.3, -18.0, 14.5), (0.07, 1.20)),
    "fds": (9.07, 0.45, (17.9, -21.6, 13.9), (0.06, 1.20)),
}


def measured_change(tendon, a, b):
    """文献の近似式の定義域内だけで積分する。引張開始時の腱位置は不要。"""
    _, _, polynomial, (lo, hi) = REFERENCE[tendon]
    x, y = np.deg2rad([a, b])
    if not lo <= x < y <= hi:
        raise ValueError("示指の標本で報告された角度域を超えています")
    p = np.polyint(polynomial)
    return float(np.polyval(p, y) - np.polyval(p, x))


def comparison(obs):
    """同じ角度を使うため屈曲 0〜80° を 1° 間隔で保存した試行だけを比較する。"""
    c = obs.case
    if not c.volar or c.angle != 90 or c.increment > 1 or obs.row["status"] != "completed":
        return
    samples = obs.samples
    ix = np.array([samples[0, i] for i in range(81)])
    s = obs.series
    # FDS の 2 端面への試験荷重は等しい。一本の計測値との比較に両束の平均を使う。
    fds = (s["fds_radial_excursion_mm"] + s["fds_ulnar_excursion_mm"]) / 2
    for tendon, distance in (("fdp", s["fdp_excursion_mm"]), ("fds", fds)):
        y = distance[ix]
        theta = np.deg2rad(obs.angles[ix])
        if not np.isfinite(y).all() or np.ptp(y) == 0:
            raise ValueError("近位端の移動を角度に対して近似できません")
        slope, intercept = np.polyfit(theta, y, 1)
        err = y - (slope * theta + intercept)
        mean, sem = REFERENCE[tendon][:2]
        observed = measured_change(tendon, 15, 60)
        yield dict(
            tendon=tendon,
            load_N=c.load if tendon == "fdp" else 2 * c.fds_load,
            excursion_80_mm=y[80],
            excursion_90_mm=distance[samples[0, 90]],
            return_mm=distance[samples[1, 0]],
            slope_0_80_mm_per_rad=slope,
            intercept_mm=intercept,
            r_squared=1 - np.dot(err, err) / (len(y) * np.var(y)),
            franko_mean_mm_per_rad=mean,
            franko_sem_mm_per_rad=sem,
            slope_difference_fraction=slope / mean - 1,
            change_15_60_mm=y[60] - y[15],
            franko_fit_15_60_mm=observed,
            change_difference_mm=y[60] - y[15] - observed,
        )
