"use strict";
const faceTitles = {
  fds_radial_fdp: "橈側 FDS と FDP",
  fds_ulnar_fdp: "尺側 FDS と FDP",
  fdp_a3: "FDP と A3",
  fds_p2: "FDS と中節骨",
  p1_dorsal: "基節骨との接触",
  p2_dorsal: "中節骨との接触",
};

// 主面の行列番号で対応する区画を比較する。面内細分で増えた非共通領域は合算しない。
function pressureRegion(surface, other, picked, axis) {
  const part = surface.parts.find((p) => picked >= p.start && picked < p.end);
  const peer = other?.parts.find((p) => p.name === part.name);
  const identical = surface.layout === other?.layout;
  if (!peer || (!identical && !["level", "fdp_width_factor", "fdp_length_factor", "a3_refinement"].includes(axis))) return null;
  if (!!part.offset !== !!peer.offset || part.omit !== peer.omit) return null;
  const rows = Math.min(part.rows, peer.rows),
    cols = Math.min(part.cols, peer.cols) - 1;
  const specs = [part, peer].map((p) => ({ p, sy: p.rows / rows, sx: (p.cols - 1) / cols }));
  if (specs.some((q) => !Number.isInteger(q.sy) || !Number.isInteger(q.sx))) return null;
  const u = picked - part.start;
  const y = Math.floor(Math.floor(u / part.width) / specs[0].sy);
  const x = Math.floor((u % part.width) / specs[0].sx);
  if (x >= cols - part.omit) return null;
  return { x, y, rows, cols: cols - part.omit, specs };
}

function regionFaces(region, which, surface, time) {
  const { x, y, rows, cols } = region;
  const { p, sy, sx } = region.specs[which];
  const { offsets, values, ranks } = surface;
  const start = p.start,
    hits = new Map();
  let force = 0,
    area = 0,
    count = 0;
  for (let a = 3 * offsets[time]; a < 3 * offsets[time + 1]; a += 3) {
    const id = values[a];
    if (id < start || id >= p.end) continue;
    const v = values[a + 1],
      w = values[a + 2];
    const r = Math.floor((id - start) / p.width),
      c = (id - start) % p.width;
    hits.set(id, { force: v, area: w });
    if (Math.floor(r / sy) === y && Math.floor(c / sx) === x) {
      force += v;
      area += w;
      count++;
    }
  }
  return { p, sx, sy, rows, cols, rank: ranks[time], hits, force, area, count };
}

function regionCard(region, panel, name, color, chosen) {
  const { x, y } = region;
  const { p, rows, cols, sy, sx, rank, hits, force, area, count } = panel;
  const n = 5,
    size = 200,
    q = size / n;
  const x0 = Math.max(0, Math.min(cols - n, x - 2));
  const y0 = Math.max(0, Math.min(rows - n, y - 2));
  const dx = q / sx,
    dy = q / sy;
  let rects = "",
    points = "";
  for (let r = sy * y0; r < sy * Math.min(rows, y0 + n); r++) {
    for (let c = sx * x0; c < sx * Math.min(cols, x0 + n); c++) {
      const id = p.start + r * p.width + c,
        hit = hits.get(id);
      const X = c * dx - x0 * q,
        Y = r * dy - y0 * q;
      const value = hit ? hit.force / hit.area : null;
      const label =
        "面 " +
        (id + 1) +
        (hit
          ? "　" + mm(value, 5) + " MPa　" + mm(hit.force * 1000, 5) + " mN　" + mm(hit.area, 7) + " mm²"
          : "　非接触");
      const data = hit && chosen != null ? `data-face="${id}"` : "";
      rects += `<rect x="${X}" y="${Y}" width="${dx}" height="${dy}" fill="${hit ? color(value) : "#e8efef"}" stroke="#adc2c4" stroke-width="0.65" ${data}><title>${label}</title></rect>`;
      if (id === rank)
        points += `<circle cx="${X + dx / 2}" cy="${Y + dy / 2}" r="${Math.min(dx, dy) * 0.21}" fill="white" stroke="#162f40" stroke-width="1.5"/>`;
      if (id === chosen)
        points += `<rect x="${X + 1.5}" y="${Y + 1.5}" width="${dx - 3}" height="${dy - 3}" fill="none" stroke="white" stroke-width="1.6"/>`;
    }
  }
  const frame = `<rect x="${(x - x0) * q + 1}" y="${(y - y0) * q + 1}" width="${q - 2}" height="${q - 2}" stroke="#17303b" stroke-width="2" fill="none"/>`;
  return `<div><b>${name}　${sy} × ${sx} 面</b><svg viewBox="0 0 ${size} ${size}" role="img" aria-label="${name}の材料区画別面圧">${rects}<g pointer-events="none">${points}${frame}</g></svg>
   <b>${area ? mm(force / area, 5) + " MPa" : "非接触"}</b>
   <span>${mm(force * 1000, 5)} mN</span><span>${mm(area, 7)} mm²</span><span>うち接触 ${count} 面</span></div>`;
}

class FaceMap {
  async decode(r) {
    for (const surface of Object.values(r.pressure || {})) {
      if (surface.values) continue;
      surface.values = new Float32Array(await inflate(surface.data));
      let at = 0;
      surface.parts = surface.parts.map(([name, bottom, omit]) => {
        const [, rows, cols] = r.mesh[name].shape;
        const start = at;
        at += (rows - 1) * (cols - 1 - omit);
        return {
          name,
          start,
          end: at,
          cols,
          rows: rows - 1,
          omit,
          width: cols - 1 - omit,
          offset: bottom ? 0 : rows * cols,
        };
      });
      if (at !== surface.count || surface.values.length !== 3 * surface.offsets.at(-1))
        throw new Error("接触面の形状または時系列が一致しません");
      surface.layout = JSON.stringify(surface.parts);
    }
  }
  set(r, old) {
    const pair = $("pressurePair"),
      previous = pair.value;
    this.record = r;
    const names = Object.keys(r.pressure || {});
    $("pressureLabel").hidden = !names.length;
    if (!names.length) $("pressureShow").checked = false;
    if (!old || isV(r) !== isV(old) || !names.length) this.clearFocus();
    pair.replaceChildren();
    for (const k of names) option(pair, faceTitles[k], k);
    if (names.includes(previous)) pair.value = previous;
    $("pressureShow").onchange = () => {
      if (!$("pressureShow").checked) this.clearFocus();
      this.configure();
      redraw();
    };
    $("pressureFocus").onchange = () => {
      if ($("pressureFocus").checked) {
        this.view = { yaw: model.yaw, pitch: model.pitch, zoom: model.zoom, insertion: model.insertion };
        model.insertion = true;
        model.zoom = Math.min(18, 6 * 2 ** active.case.level);
        model.yaw = -0.15;
        model.pitch = (isV(active) ? -1 : 1) * 1.17;
      } else this.clearFocus();
      draw3D();
    };
    pair.onchange = () => {
      this.configure();
      redraw();
    };
    $("pressureFace").onchange = draw3D;
    $("pressureRegion").ontoggle = draw3D;
    $("regionGrids").onclick = (e) => {
      const id = e.target.closest("[data-face]")?.dataset.face;
      if (id == null) return;
      $("pressureFace").value = id;
      draw3D();
    };
    this.configure();
  }
  clearFocus() {
    $("pressureFocus").checked = false;
    if (this.view) Object.assign(model, this.view);
    this.view = null;
  }
  configure() {
    const previous = this.surface;
    this.lastCenter = null;
    this.key = $("pressurePair").value;
    this.surface = this.record.pressure?.[this.key];
    $("pressureStrip").hidden = !this.enabled();
    if (!this.enabled()) return;
    const s = this.surface,
      field = this.key + "_p95_MPa",
      face = $("pressureFace"),
      fixed = previous === s ? face.value : "";
    const signals = graphOptions(active).find((q) => q[3].some((x) => x[0] === field));
    if (signals) $("quantity").value = signals[0];
    const ids = new Set();
    for (let j = 0; j < s.values.length; j += 3) ids.add(s.values[j]);
    const peer = ref?.pressure?.[this.key];
    this.peer = peer?.layout === s.layout ? peer : null;
    if (this.peer) for (let j = 0; j < peer.values.length; j += 3) ids.add(peer.values[j]);
    face.replaceChildren();
    option(face, "P95 の面を追う", "");
    for (const k of [...ids].sort((a, b) => a - b)) {
      const p = s.parts.find((p) => p.end > k);
      option(face, "面 " + (k + 1) + "　" + partNames[p.name], k);
    }
    if (fixed !== "" && ids.has(Number(fixed))) face.value = fixed;
    const peak = Math.max(0.01, ...[active, ref].flatMap((r) => r?.series?.[field] || []).filter(Number.isFinite));
    this.limit = Math.ceil(peak * 10) / 10;
    $("pressureScale").textContent = "0　　" + this.limit.toFixed(1) + " MPa 以上";
    const jumpTo = $("pressureWorst");
    const comparison =
      ref && data.pairs.find((p) => [p.first, p.second].includes(id(active)) && [p.first, p.second].includes(id(ref)));
    this.axis = comparison?.axis;
    this.regionKey = null;
    const worst = comparison?.curves?.[field];
    const times = active.series[field];
    const peakIndex = times.reduce((k, v, i) => (Number.isFinite(v) && (k < 0 || v > times[k]) ? i : k), -1);
    jumpTo.disabled = peakIndex < 0;
    jumpTo.textContent = worst?.defined ? "照合との差が最大の姿勢" : "P95 最大の姿勢";
    jumpTo.onclick = () => {
      face.value = "";
      if (worst?.defined) jump(worst.angle_deg, worst.branch === "flexion" ? "屈曲" : "伸展");
      else if (peakIndex >= 0) jump(active.series.angle_deg[peakIndex], branch(active, peakIndex));
    };
  }
  enabled() {
    return active === this.record && this.surface && $("pressureShow").checked;
  }
  selected() {
    const face = $("pressureFace").value;
    return face === "" ? this.surface.ranks[frameNo] : Number(face);
  }
  corners(k) {
    const p = this.surface.parts.find((p) => k < p.end);
    const v = frame(active.mesh[p.name], frameNo);
    const at = k - p.start;
    const a = p.offset + Math.floor(at / p.width) * p.cols + (at % p.width);
    return [a, a + 1, a + p.cols + 1, a + p.cols].map((j) => v.subarray(j * 3, j * 3 + 3));
  }
  center() {
    if (!this.enabled() || !$("pressureFocus").checked) return null;
    const k = this.selected();
    if (k == null) return this.lastCenter ?? null;
    const q = this.corners(k);
    this.lastCenter = [0, 1, 2].map((j) => q.reduce((x, v) => x + v[j], 0) / 4);
    return this.lastCenter;
  }
  color(p) {
    const colors = [
      [37, 204, 235],
      [255, 240, 120],
      [249, 76, 35],
      [158, 12, 87],
    ];
    const x = Math.min(3, (3 * p) / this.limit),
      i = Math.min(2, Math.floor(x)),
      t = x - i;
    return "rgb(" + colors[i].map((v, j) => Math.round((1 - t) * v + t * colors[i + 1][j])).join(",") + ")";
  }
  draw() {
    if (!this.enabled()) return;
    const s = this.surface,
      k = this.selected(),
      g = $("labels").getContext("2d");
    const polygons = [];
    let chosen;
    const project = (i) => this.corners(i).map((v) => model.project(...v));
    const part = (i) => s.parts.find((p) => p.end > i);
    const previous = s.offsets[frameNo],
      next = s.offsets[frameNo + 1];
    for (let j = 3 * previous; j < 3 * next; j += 3) {
      const [i, force, area] = s.values.subarray(j, j + 3);
      if (i === k) chosen = { force, area };
      if (hidden.has(part(i).name)) continue;
      const q = project(i);
      polygons.push([q.reduce((v, p) => v + p[2], 0), q, force / area]);
    }
    const path = (q) => {
      g.beginPath();
      for (const [x, y] of q) g.lineTo(x, y);
      g.closePath();
    };
    g.save();
    g.lineJoin = "round";
    for (const [, q, p] of polygons.sort((a, b) => a[0] - b[0])) {
      path(q);
      g.fillStyle = this.color(p);
      g.fill();
      g.strokeStyle = "#142734aa";
      g.lineWidth = 0.65;
      g.stroke();
    }
    const value = this.key + "_p95_MPa";
    const label = (r, i) => {
      const at = r.pressure?.[this.key]?.ranks[i];
      const p = r.series[value]?.[i];
      return Number.isFinite(p) ? mm(p, 4) + " MPa" + (at != null ? "（面 " + (at + 1) + "）" : "") : "接触なし";
    };
    const j = sync(ref, frameNo);
    const peer = j >= 0 ? "　照合 " + label(ref, j) : "";
    $("pressureStatus").textContent =
      "面圧 P95　" + label(active, frameNo) + peer + "　接触 " + (next - previous) + " 面";
    let info = "接触なし";
    if (k != null) {
      const p = part(k);
      const hide = hidden.has(p.name);
      if (!hide) {
        const q = project(k);
        path(q);
        for (const [color, width] of [
          ["#142734", 4.0],
          ["white", 2],
        ]) {
          g.strokeStyle = color;
          g.lineWidth = width;
          g.stroke();
        }
      }
      info = partNames[p.name] + "　面 " + (k + 1) + (hide ? "（非表示）" : "");
      const describe = (v) =>
        v
          ? "　" + mm(v.force / v.area, 4) + " MPa　" + mm(v.force * 1000, 4) + " mN　" + mm(v.area, 6) + " mm²"
          : "　非接触";
      info += describe(chosen);
      if (j >= 0 && this.peer) {
        const { offsets, values } = this.peer;
        let matching;
        for (let a = offsets[j] * 3; a < offsets[j + 1] * 3; a += 3) {
          if (values[a] === k) matching = { force: values[a + 1], area: values[a + 2] };
        }
        info += "\n照合の同じ面番号" + describe(matching);
      }
    }
    $("pressureValues").textContent = info;
    if (this.regionKey !== frameNo + "-" + k || this.regionOpen !== $("pressureRegion").open) {
      this.regionKey = frameNo + "-" + k;
      this.regionOpen = $("pressureRegion").open;
      const other = ref?.pressure?.[this.key];
      const region = k != null && j >= 0 && other?.values && pressureRegion(s, other, k, this.axis);
      $("pressureRegion").hidden = !region;
      if (region && this.regionOpen) {
        const first = regionFaces(region, 0, s, frameNo);
        const second = regionFaces(region, 1, other, j);
        $("regionGrids").innerHTML =
          regionCard(region, first, "表示", (v) => this.color(v), k) +
          regionCard(region, second, "照合", (v) => this.color(v), null);
      }
    }
    g.restore();
  }
}
