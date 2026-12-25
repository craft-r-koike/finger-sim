// 小さなプロット 2 枚: 関節角の時系列と、PIP–DIP の連動（位相図）。依存ライブラリなし。

const COLORS = { mcp: "#1f6feb", pip: "#d1242f", dip: "#1a7f37" };
const LABELS = { mcp: "MP", pip: "PIP", dip: "DIP" };

function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(40, rect.width), h = Math.max(40, rect.height);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function niceRange(lo, hi, minSpan) {
  if (!(hi > lo)) { lo -= 1; hi += 1; }
  const mid = (lo + hi) / 2;
  let span = Math.max(hi - lo, minSpan) * 1.15;
  const step = Math.pow(10, Math.floor(Math.log10(span / 4)));
  const mult = [1, 2, 5, 10].find((m) => span / (m * step) <= 5) || 10;
  const tick = mult * step;
  return { lo: Math.floor((mid - span / 2) / tick) * tick, hi: Math.ceil((mid + span / 2) / tick) * tick, tick };
}

function axes(ctx, box, xr, yr, fmtX) {
  const { l, t, w, h } = box;
  ctx.strokeStyle = "#e3e7ec"; ctx.fillStyle = "#6a7482"; ctx.lineWidth = 1; ctx.font = "10px sans-serif";
  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (let y = yr.lo; y <= yr.hi + 1e-9; y += yr.tick) {
    const py = t + h - ((y - yr.lo) / (yr.hi - yr.lo)) * h;
    ctx.beginPath(); ctx.moveTo(l, py); ctx.lineTo(l + w, py); ctx.stroke();
    ctx.fillText(String(Math.round(y * 100) / 100), l - 4, py);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (let x = Math.ceil(xr.lo / xr.tick) * xr.tick; x <= xr.hi + 1e-9; x += xr.tick) {
    const px = l + ((x - xr.lo) / (xr.hi - xr.lo)) * w;
    ctx.beginPath(); ctx.moveTo(px, t); ctx.lineTo(px, t + h); ctx.stroke();
    ctx.fillText(fmtX(x), px, t + h + 3);
  }
  ctx.strokeStyle = "#aab2bd"; ctx.strokeRect(l, t, w, h);
  ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
}

export class Plots {
  constructor(timeCanvas, phaseCanvas) {
    this.timeCanvas = timeCanvas;
    this.phaseCanvas = phaseCanvas;
    this.window = 10; // [s]
    this.clear();
  }

  clear() {
    this.t = []; this.mcp = []; this.pip = []; this.dip = [];
  }

  push(frame) {
    const t = frame.time;
    if (this.t.length && t < this.t[this.t.length - 1]) this.clear(); // リセットで時刻が戻った
    if (this.t.length && t - this.t[this.t.length - 1] < 0.004) return; // 250 Hz を上限に間引く
    this.t.push(t);
    for (const j of ["mcp", "pip", "dip"]) this[j].push(frame.joints[j].deg);
    while (this.t.length && this.t[0] < t - this.window) {
      this.t.shift(); this.mcp.shift(); this.pip.shift(); this.dip.shift();
    }
  }

  draw() {
    this._time();
    this._phase();
  }

  _time() {
    const { ctx, w, h } = fit(this.timeCanvas);
    const box = { l: 38, t: 8, w: w - 48, h: h - 28 };
    const n = this.t.length;
    if (n < 2) return;
    const t1 = this.t[n - 1], t0 = Math.max(this.t[0], t1 - this.window);
    let lo = Infinity, hi = -Infinity;
    for (const j of ["mcp", "pip", "dip"]) for (const v of this[j]) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const yr = niceRange(lo, hi, 20);
    const xr = { lo: t0, hi: Math.max(t1, t0 + 1), tick: 2 };
    axes(ctx, box, xr, yr, (x) => `${x.toFixed(0)} s`);
    const X = (x) => box.l + ((x - xr.lo) / (xr.hi - xr.lo)) * box.w;
    const Y = (y) => box.t + box.h - ((y - yr.lo) / (yr.hi - yr.lo)) * box.h;
    ctx.save(); ctx.beginPath(); ctx.rect(box.l, box.t, box.w, box.h); ctx.clip();
    ctx.lineWidth = 1.6;
    for (const j of ["mcp", "pip", "dip"]) {
      ctx.strokeStyle = COLORS[j]; ctx.beginPath();
      for (let i = 0; i < n; i++) { const px = X(this.t[i]), py = Y(this[j][i]); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); }
      ctx.stroke();
    }
    ctx.restore();
    let lx = box.l + 6;
    ctx.font = "11px sans-serif";
    for (const j of ["mcp", "pip", "dip"]) {
      ctx.fillStyle = COLORS[j]; ctx.fillRect(lx, box.t + 5, 10, 3);
      ctx.fillText(LABELS[j], lx + 13, box.t + 10); lx += 46;
    }
  }

  _phase() {
    const { ctx, w, h } = fit(this.phaseCanvas);
    const box = { l: 38, t: 8, w: w - 48, h: h - 28 };
    const n = this.t.length;
    if (n < 1) return;
    let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
    for (let i = 0; i < n; i++) {
      xlo = Math.min(xlo, this.pip[i]); xhi = Math.max(xhi, this.pip[i]);
      ylo = Math.min(ylo, this.dip[i]); yhi = Math.max(yhi, this.dip[i]);
    }
    const xr = niceRange(Math.min(xlo, 0), Math.max(xhi, 90), 30);
    const yr = niceRange(Math.min(ylo, 0), Math.max(yhi, 60), 30);
    axes(ctx, box, xr, yr, (x) => `${Math.round(x)}°`);
    const X = (x) => box.l + ((x - xr.lo) / (xr.hi - xr.lo)) * box.w;
    const Y = (y) => box.t + box.h - ((y - yr.lo) / (yr.hi - yr.lo)) * box.h;
    ctx.save(); ctx.beginPath(); ctx.rect(box.l, box.t, box.w, box.h); ctx.clip();
    ctx.strokeStyle = "rgba(120,80,170,0.75)"; ctx.lineWidth = 1.4; ctx.beginPath();
    for (let i = 0; i < n; i++) { const px = X(this.pip[i]), py = Y(this.dip[i]); if (i) ctx.lineTo(px, py); else ctx.moveTo(px, py); }
    ctx.stroke();
    ctx.fillStyle = "#6f42c1";
    ctx.beginPath(); ctx.arc(X(this.pip[n - 1]), Y(this.dip[n - 1]), 4, 0, 2 * Math.PI); ctx.fill();
    ctx.restore();
  }
}
