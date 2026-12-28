// 同じ FDP 材料列の両面に働く節点力。格子を展開して位置を選び、保存時刻を追跡する。
"use strict";
const touchColors = ["#e7eeef", "#007d71", "#8551b8", "#e6a018"];

class ContactMap {
  constructor() {
    this.map = document.getElementById("touchMap");
    this.map.onpointerdown = (e) => {
      this.map.setPointerCapture(e.pointerId);
      this.pick(e);
    };
    this.map.onpointermove = (e) => {
      if (this.map.hasPointerCapture(e.pointerId)) this.pick(e);
    };
    this.map.onkeydown = (e) => {
      const move = { ArrowUp: [1, 0], ArrowDown: [-1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.code];
      if (!move || !this.m) return;
      e.stopPropagation();
      e.preventDefault();
      this.point(this.row + move[0], this.col + move[1]);
    };
    document.getElementById("bestPoint").onclick = () => this.peak();
    document.getElementById("tracePoint").onchange = () => draw3D();
  }
  set(record) {
    const m = record.mesh.fdp;
    $("touchPanel").hidden = !m?.forces;
    if (this.m === m) return;
    this.m = m;
    if (!m) return;
    this.rows = m.shape[1];
    this.cols = m.shape[2];
    this.n = this.rows * this.cols;
    this.frames = record.times.length;
    if (m.forces.length !== 2 * this.frames * this.n)
      throw new Error("深指屈筋腱の節点力の寸法が一致しません");
    // 各節点・時刻の表裏の小さい方を選び、両面がともに強く押された位置を初期選択する。
    let best = 1e-6;
    this.peakFrame = null;
    this.bestIndex = 0;
    for (let i = 0; i < this.frames; i++) {
      for (let j = 1; j < this.rows - 1; j++) {
        const start = j * this.cols;
        for (let k = start + 1; k < start + this.cols - 1; k++) {
          const q = i * 2 * this.n + k;
          const force = Math.min(m.forces[q], m.forces[q + this.n]);
          if (force > best) {
            best = force;
            this.bestIndex = k;
            this.peakFrame = i;
          }
        }
      }
    }
    $("bestPoint").disabled = this.peakFrame == null;
    this.index = this.peakFrame == null ? Math.floor(this.n / 2) : this.bestIndex;
  }
  get row() {
    return Math.floor(this.index / this.cols);
  }
  get col() {
    return this.index % this.cols;
  }
  point(j, k) {
    const clamp = (v, n) => Math.max(1, Math.min(n - 2, v));
    this.index = clamp(j, this.rows) * this.cols + clamp(k, this.cols);
    redraw();
  }
  peak() {
    if (this.peakFrame == null) return;
    this.index = this.bestIndex;
    $("tracePoint").checked = true;
    choose(this.peakFrame);
  }
  geometry(w, h) {
    const x = 34,
      y = 8;
    const dx = (w - x - 8) / (this.cols - 2),
      dy = (h - y - 26) / (this.rows - 2);
    return { x, y, dx, dy };
  }
  pick(e) {
    if (!this.m || !active.loaded) return;
    const box = this.map.getBoundingClientRect();
    const { x, y, dx, dy } = this.geometry(box.width, box.height);
    this.point(
      this.rows - 2 - Math.floor((e.clientY - box.top - y) / dy),
      1 + Math.floor((e.clientX - box.left - x) / dx),
    );
  }
  materialPoint(i) {
    const v = frame(this.m, i),
      p = 3 * this.index;
    return [0, 1, 2].map((k) => 0.5 * (v[p + k] + v[p + k + 3 * this.n]));
  }
  marker() {
    if (!this.m || !$("tracePoint").checked || hidden.has("fdp") || this.m !== active.mesh.fdp) return;
    const g = $("labels").getContext("2d");
    const [x, y] = model.project(...this.materialPoint(frameNo));
    g.save();
    g.beginPath();
    g.arc(x, y, 6, 0, Math.PI * 2);
    g.fillStyle = "#f0b72b";
    g.fill();
    g.lineWidth = 3.5;
    g.strokeStyle = "#203c55";
    g.stroke();
    g.lineWidth = 1.5;
    g.strokeStyle = "#fff";
    g.stroke();
    g.restore();
  }
  draw() {
    if (!this.m || this.m !== active.mesh.fdp) return;
    const { g, w, h } = canvas2d(this.map);
    const { x, y, dx, dy } = this.geometry(w, h);
    const first = 2 * frameNo * this.n,
      f = this.m.forces;
    const left = (k) => x + (k - 1) * dx,
      top = (j) => y + (this.rows - 2 - j) * dy;
    const gap = dx > 6 ? 0.8 : 0.3;
    let both = 0;
    for (let j = 1; j < this.rows - 1; j++) {
      for (let k = 1; k < this.cols - 1; k++) {
        const p = first + j * this.cols + k;
        const state = Number(f[p] > 1e-6) + 2 * Number(f[p + this.n] > 1e-6);
        if (state === 3) both++;
        g.fillStyle = touchColors[state];
        g.fillRect(left(k), top(j), dx - gap, dy - gap);
      }
    }
    const u = left(this.col) + (dx - gap) / 2,
      v = top(this.row) + (dy - gap) / 2;
    g.beginPath();
    g.arc(u, v, Math.max(4.5, Math.min(dx, dy) * 0.65), 0, Math.PI * 2);
    g.strokeStyle = "#fff";
    g.lineWidth = 4;
    g.stroke();
    g.strokeStyle = "#112f44";
    g.lineWidth = 1.9;
    g.stroke();
    g.fillStyle = "#496472";
    g.font = "11px sans-serif";
    g.textAlign = "left";
    g.fillText("橈側", 1, y + 10);
    g.fillText("尺側", 1, h - 27);
    g.fillText("近位", x, h - 6);
    g.textAlign = "right";
    g.fillText("遠位", w - 7, h - 6);
    g.textAlign = "center";
    g.fillText("材料点を選択", w / 2, h - 6);
    $("touchStatus").textContent =
      branch(active, frameNo) + " " + active.series.angle_deg[frameNo] + "°　両面同時 " + both + " か所";
    const x0 = this.materialPoint(-1);
    $("nodeInfo").textContent =
      "選択点の無荷重時の位置　x = " +
      mm(x0[0], 2) +
      " mm　y = " +
      mm(x0[1], 2) +
      " mm　" +
      (active.case.solid_layers ? "立体の表裏の対応点" : "シェルの同一節点の表裏");
    this.chart();
  }
  chart() {
    const { g, w, h } = canvas2d($("nodeChart"));
    const x = (i) =>
      43 +
      ((w - 55) *
        (branch(active, i) === "屈曲"
          ? active.series.angle_deg[i]
          : 2 * active.case.angle - active.series.angle_deg[i])) /
        (2 * active.case.angle);
    const series = [0, 1].map((side) =>
      active.times.map((_, i) => 1e3 * this.m.forces[(2 * i + side) * this.n + this.index]),
    );
    const high = Math.max(0.01, ...series[0], ...series[1]) * 1.08;
    const low = Math.min(0, ...series[0], ...series[1]);
    const y = (v) => h - 25 - ((h - 36) * (v - low)) / (high - low);
    g.fillStyle = "#496472";
    g.font = "10px ui-monospace,monospace";
    g.textAlign = "right";
    for (const v of [low, (low + high) / 2, high]) {
      g.fillText(mm(v, high < 1 ? 2 : 1), 38, y(v) + 3);
      g.strokeStyle = "#dbe4e6";
      g.lineWidth = 0.8;
      g.beginPath();
      g.moveTo(43, y(v));
      g.lineTo(w - 12, y(v));
      g.stroke();
    }
    g.textAlign = "center";
    for (let i = 0; i <= 4; i++)
      g.fillText(active.case.angle * (1 - Math.abs(i - 2) / 2) + "°", 43 + ((w - 55) * i) / 4, h - 6);
    g.strokeStyle = "#607480";
    g.beginPath();
    g.moveTo(x(frameNo), 6);
    g.lineTo(x(frameNo), h - 24);
    g.stroke();
    series.forEach((s, index) => {
      g.strokeStyle = g.fillStyle = touchColors[index + 1];
      g.lineWidth = 2;
      g.beginPath();
      s.forEach((v, i) => g.lineTo(x(i), y(v)));
      g.stroke();
      g.beginPath();
      g.arc(x(frameNo), y(s[frameNo]), 3.6, 0, 2 * Math.PI);
      g.fill();
    });
    $("nodeReadout").innerHTML = series
      .map(
        (s, i) =>
          '<span style="color:' +
          touchColors[i + 1] +
          '">' +
          (i ? "A3 側" : "浅指側") +
          "　<b>" +
          mm(s[frameNo], 3) +
          "</b> mN</span>",
      )
      .join("");
  }
}
