"use strict";

// 変形前の同じ厚み範囲で比較する。円弧の外側と内側で初期体積が異なる。
function combineDepth(layers, count, key) {
  const w = layers.volume_fraction;
  const stride = w.length / count;
  if (stride === 1) return layers[key];
  if (!Number.isInteger(stride)) throw Error("A3 の厚さの区切りが一致しません");
  return Array.from({ length: count }, (_, i) => {
    const lo = i * stride;
    const block = w.slice(lo, lo + stride);
    const sum = block.reduce((a, b) => a + b, 0);
    return layers[key][lo].map((_, j) => block.reduce((a, b, k) => a + b * layers[key][lo + k][j], 0) / sum);
  });
}

// 一枚のシェルは内部の層を表示せず、全厚で一つの値として扱う。
class LayerPlot {
  constructor() {
    this.rows = [];
    $("through").ontoggle = () => this.draw();
    $("throughField").onchange = $("depthPair").onchange = () => this.layout();
    $("depthFrame").oninput = (e) => choose(+e.target.value);
  }

  set(run) {
    const group = run.layers
      ? measured
          .filter((r) => r.layers && same(r, run, ["solid_layers"]))
          .sort((a, b) => a.case.solid_layers - b.case.solid_layers)
      : [];
    $("through").hidden = !group.some((q) => q.case.solid_layers);
    $("depthFrame").max = run.times.length - 1;
    const pair = $("depthPair");
    pair.replaceChildren();
    option(pair, "各モデルの層ごと", "");
    this.group = group;
    for (const a of group) {
      const n = a.case.solid_layers;
      if (!n) continue;
      for (const b of group) {
        const m = b.case.solid_layers;
        if (m > n) option(pair, n + " 層と " + m + " 層を " + n + " 区間で比較", n + "-" + m);
      }
    }
    pair.hidden = pair.options.length === 1;
    this.layout();
  }

  layout() {
    const pair = $("depthPair").value;
    const [a, b] = pair.split("-").map(Number);
    const group = this.group.filter((r) => !pair || [a, b].includes(r.case.solid_layers));
    const key = $("throughField").value;
    $("throughRows").replaceChildren();
    this.rows = group.map((r) => {
      const values = combineDepth(r.layers, a || r.layers.volume_fraction.length, key);
      const row = document.createElement("div");
      row.className = "depthRow" + (r === active ? " chosen" : "");
      const name = document.createElement("b");
      name.textContent = form(r);
      const bars = document.createElement("div");
      const cells = values.map((_, i) => {
        const cell = document.createElement("span");
        cell.title = r.case.solid_layers
          ? "外側から " + (i + 1) + (pair ? " 区間目" : " 層目")
          : "シェルの全厚平均";
        bars.append(cell);
        return cell;
      });
      const mean = document.createElement("span");
      row.append(name, bars, mean);
      $("throughRows").append(row);
      return { r, mean, cells, values };
    });
    this.limit = Math.max(1e-9, ...this.group.map((r) => Math.max(...r.layers[key].flat().map(Math.abs))));
    $("depthLegend").hidden = !group.includes(active);
    $("depthDifference").hidden = !pair;
    if (pair) {
      const [first, second] = this.rows;
      this.delta = first.values[0].map((_, j) =>
        Math.max(...first.values.map((x, k) => Math.abs(x[j] - second.values[k][j]))),
      );
      const i = this.delta.indexOf(Math.max(...this.delta));
      $("depthWorst").textContent =
        "往復で最大の差　" +
        this.difference(i) +
        " ・ " +
        branch(active, i) +
        " " +
        active.series.angle_deg[i] +
        "°";
      $("depthWorst").onclick = () => {
        stop();
        choose(i);
      };
    }
    this.draw();
  }

  difference(i) {
    return $("throughField").value === "strain"
      ? mm(100 * this.delta[i], 4) + " ポイント"
      : mm(this.delta[i], 5) + " MPa";
  }

  draw() {
    if ($("through").hidden || !$("through").open || !this.rows.length) return;
    const key = $("throughField").value;
    const stress = key === "stress_MPa",
      factor = stress ? 1 : 100;
    const limit = this.limit;
    if (!$("depthDifference").hidden)
      $("depthNow").textContent = "この姿勢での最大絶対差　" + this.difference(frameNo);
    $("depthFrame").value = frameNo;
    $("throughPose").textContent =
      branch(active, frameNo) + " " + active.series.angle_deg[frameNo] + "°　FDP " + active.case.load + " N";
    $("depthKey").textContent =
      "橙は圧縮、青は引張　色の上限 ±" + mm(factor * limit) + (stress ? " MPa" : "%");
    for (const { r, mean, cells, values } of this.rows) {
      const total = r.series[stress ? "a3_axial_MPa" : "a3_fiber_strain"][frameNo];
      mean.textContent = "平均 " + mm(factor * total);
      cells.forEach((cell, i) => {
        const value = values[i][frameNo];
        cell.textContent = mm(factor * value);
        const c = value < 0 ? "206,93,23" : "26,104,166";
        cell.style.backgroundColor = "rgba(" + c + "," + (0.48 * Math.abs(value)) / limit + ")";
      });
    }
  }
}

// 一試行内での荷重・伸びの軌跡と、同じ保存姿勢における複数試行の差を分ける。
class ForcePlot {
  constructor() {
    this.canvas = $("forceLoop");
    this.canvas.onclick = (e) => {
      const box = this.canvas.getBoundingClientRect();
      const d = this.points.map(([x, y]) => Math.hypot(x + box.left - e.clientX, y + box.top - e.clientY));
      // 特に法線荷重の曲線は往路・復路が 1 画素以内に重なる。
      const tip = (d.length - 1) / 2;
      const sameBranch = this.extension ? d.slice(tip) : d.slice(0, tip + 1);
      const best = Math.min(...d),
        near = Math.min(...sameBranch);
      choose(near <= best + 1.5 ? sameBranch.indexOf(near) + (this.extension ? tip : 0) : d.indexOf(best));
    };
    this.extension = false;
    for (const button of [$("forceFlex"), $("forceExtend")])
      button.onclick = () => {
        this.extension = button === $("forceExtend");
        choose(nearest(active, active.series.angle_deg[frameNo], button.textContent));
      };
    $("forceFrame").oninput = (e) => choose(+e.target.value);
    $("forceAxis").onchange = () => this.draw();
  }

  set(runs) {
    this.runs = runs;
    $("forcePanel").hidden = runs.length < 2;
    $("pullBars").replaceChildren();
    if (runs.length < 2) return;
    $("forceFrame").max = active.times.length - 1;
    $("pullFixed").textContent = "FDP 荷重別の伸び　FDS 各 " + active.case.fds_load + " N";
    const extensions = runs.flatMap((q) => q.series.a3_extension_mm);
    this.lo = Math.min(0, ...extensions);
    this.hi = Math.max(0.001, ...extensions);
    this.bars = runs.map((r) => {
      const row = document.createElement("div");
      const load = document.createElement("span");
      load.textContent = r.case.load + " N";
      const track = document.createElement("div");
      const bar = document.createElement("i");
      if (r === active) bar.className = "chosen";
      track.append(bar);
      const value = document.createElement("b");
      row.append(load, track, value);
      $("pullBars").append(row);
      return { bar, value };
    });
  }

  draw() {
    if ($("forcePanel").hidden) return;
    const { g, w, h } = canvas2d(this.canvas);
    const s = active.series,
      axis = $("forceAxis"),
      x = s[axis.value],
      y = s.a3_extension_mm;
    const low = Math.min(0, ...x),
      high = Math.max(0.001, ...x);
    const px = (v) => 48 + ((w - 68) * (v - low)) / (high - low);
    const py = (v) => h - 38 - ((h - 65) * (v - this.lo)) / (this.hi - this.lo);
    g.font = "11px system-ui";
    g.fillStyle = "#526b74";
    g.textAlign = "left";
    g.lineWidth = 1;
    g.fillText("A3 の伸び (mm)", 4, 13);
    for (let k = 0; k <= 4; k++) {
      const a = low + ((high - low) * k) / 4,
        b = this.lo + ((this.hi - this.lo) * k) / 4;
      g.strokeStyle = "#dce4e3";
      g.beginPath();
      g.moveTo(px(low), py(b));
      g.lineTo(px(high), py(b));
      g.stroke();
      g.textAlign = "right";
      g.fillText(mm(b, 3), 41, py(b) + 4);
      g.textAlign = "center";
      g.fillText(mm(a, 2), px(a), h - 21);
    }
    g.fillText(axis.selectedOptions[0].text + " (N)", (w + 28) / 2, h - 3);
    this.points = x.map((v, i) => [px(v), py(y[i])]);
    const mid = (x.length - 1) / 2;
    if (frameNo !== mid) this.extension = frameNo > mid;
    $("forceFlex").setAttribute("aria-pressed", String(!this.extension));
    $("forceExtend").setAttribute("aria-pressed", String(this.extension));
    g.lineWidth = 2.2;
    g.lineJoin = "round";
    for (const [start, end, color] of [
      [0, mid, C[0]],
      [mid, x.length - 1, C[3]],
    ]) {
      g.strokeStyle = color;
      g.setLineDash(start ? [5, 3] : []);
      g.beginPath();
      for (let i = start; i <= end; i++) g.lineTo(...this.points[i]);
      g.stroke();
    }
    g.setLineDash([]);
    g.fillStyle = this.extension ? C[3] : C[0];
    g.strokeStyle = "white";
    g.beginPath();
    g.arc(...this.points[frameNo], 5.5, 0, Math.PI * 2);
    g.fill();
    g.stroke();
    $("forceFrame").value = frameNo;
    $("forceNow").textContent = mm(x[frameNo]) + " N ・ " + mm(y[frameNo], 4) + " mm";
    const values = this.runs.map((r) => r.series.a3_extension_mm[frameNo]);
    const pct = (v) => (100 * v) / (this.hi - this.lo) + "%";
    this.bars.forEach(({ bar, value }, j) => {
      const v = values[j];
      bar.style.left = pct(Math.min(0, v) - this.lo);
      bar.style.width = pct(Math.abs(v));
      value.textContent = mm(v, 4) + " mm";
    });
    const delta = values.at(-1) - values[0];
    $("pullDifference").textContent =
      this.runs[0].case.load +
      " → " +
      this.runs.at(-1).case.load +
      " N での差　" +
      (delta >= 0.00005 ? "+" : "") +
      mm(delta, 4) +
      " mm";
  }
}
