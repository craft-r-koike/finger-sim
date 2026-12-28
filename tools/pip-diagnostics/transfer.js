"use strict";
const $ = (id) => document.getElementById(id);
const aColor = "#006e6b",
  bColor = "#9c4830",
  colors = [aColor, bColor];
const metrics = [
  ["moment_y_N_mm", "曲げモーメント My", "N·mm"],
  ["moment_y_from_z_N_mm", "My のうち Fz による分", "N·mm"],
  ["moment_y_from_x_N_mm", "My のうち Fx による分", "N·mm"],
  ["force_x_N", "長手方向の合力 Fx", "N"],
  ["force_z_N", "背掌方向の合力 Fz", "N"],
  ["z_plus_N", "Fz が正の列の合計", "N"],
  ["z_minus_N", "Fz が負の列の合計", "N"],
  ["rim_z_N", "近位端の 1 列 Fz", "N"],
  ["eighth_z_N", "近位 1/8 の仮想変位 Fz", "N"],
  ["quarter_z_N", "近位 1/4 の仮想変位 Fz", "N"],
  ["half_z_N", "近位 1/2 の仮想変位 Fz", "N"],
  ["rim_x_N", "近位端の 1 列 Fx", "N"],
  ["eighth_x_N", "近位 1/8 の仮想変位 Fx", "N"],
  ["quarter_x_N", "近位 1/4 の仮想変位 Fx", "N"],
  ["half_x_N", "近位 1/2 の仮想変位 Fx", "N"],
];
const local = [
  ["rim_minimum_J", "停止縁の直前の最小 J", ""],
  ["rim_peak_tensile_MPa", "停止縁の直前の最大引張応力", "MPa"],
  ["rim_peak_shear_MPa", "停止縁の直前の最大せん断応力", "MPa"],
  ["rim_mean_axial_MPa", "停止縁の直前の平均軸応力", "MPa"],
  ["near_mean_axial_MPa", "近位 4 列相当の平均軸応力", "MPa"],
  ["mounted_minimum_J", "付着域の最小 J", ""],
  ["max_mount_motion_mm", "付着面の最大相対変位", "μm", 1000],
  ["energy_N_mm", "支持層のひずみエネルギー", "N·mm"],
  ["work_N_mm", "支持層の累積仕事", "N·mm"],
  ["minimum_support_J", "支持層の最小 J", ""],
  ["max_site_contact_N", "共有節点の最大接触力", "μN", 1e6],
];
const checks = [
  ["force_error_N", "合力の最大差", "μN", 1e6],
  ["moment_error_N_mm", "モーメントの最大差", "μN·mm", 1e6],
  ["junction_residual_N", "共有点の最大残差", "μN", 1e6],
  ["max_site_contact_N", "共有節点の最大接触力", "μN", 1e6],
  ["chord_error_mm", "中間点で円弧からずれる距離の最大値", "μm", 1000],
  ["prescribed_error_mm", "規定変位との最大差", "μm", 1000],
  ["minimum_support_J", "支持層の最小 J", ""],
  ["work_error_ratio", "支持層の内力から求めた仕事の残差率", "%", 100],
  ["tendon_work_error_ratio", "中央索の内力と支持反力による仕事の残差率", "%", 100],
];
let data, at, peak, last, x, active;
const fmt = (x, n = 5) =>
  !Number.isFinite(x)
    ? "—"
    : Math.abs(x) < 0.5 * 10 ** -n
      ? x === 0 || Math.abs(x) < 1e-12
        ? "0"
        : x.toExponential(2)
      : x.toFixed(n);
const pose = (i) => (i <= peak ? "屈曲 " : "伸展 ") + data[0].angle[i] + "°";
function caption(d) {
  return [
    ["粗", "中", "細"][d.level] + "・中央索 " + d.layers + " 層",
    d.support ? d.modulus + " MPa 支持 " + d.support + " 層" : "直接固定",
    d.spacing === "graded" ? "表層細分" : "",
    d.order ? "区間 " + d.order + " 点" : d.points + " 点",
    d.penalty !== 1 ? "係数 " + d.penalty + "倍" : "",
    d.support && d.resolution !== 8 ? "骨面適合 " + d.resolution + " 分割" : "",
    d.substeps !== 1 ? "変位補間 " + d.substeps + " 分割" : "",
  ]
    .filter(Boolean)
    .join("　");
}
function info() {
  const [a, b] = active;
  const keys = {
    level: "面内分割",
    layers: "中央索の層数",
    support: "支持層数",
    modulus: "支持の弾性率",
    spacing: "厚さ方向の間隔",
    order: "区間積分",
    points: "積分点数",
    penalty: "接触係数",
    substeps: "変位の補間",
    resolution: "支持底面の適合分割",
  };
  const diff = Object.keys(keys)
    .filter((k) => a[k] !== b[k])
    .map((k) => keys[k]);
  $("changes").textContent = diff.length ? "異なる条件　" + diff.join("、") : "同一条件";
  $("sources").textContent = "";
  active.forEach((d, i) => {
    const p = document.createElement("p");
    p.className = i ? "b" : "a";
    p.textContent =
      (i ? "B" : "A") + "　" + d.id + "　" + d.steps + " 時刻（指定 " + d.mandatory + "）　SHA-256 " + d.sha;
    $("sources").append(p);
  });
}
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    scale = Math.min(3, window.devicePixelRatio || 1);
  el.width = w * scale;
  el.height = h * scale;
  const g = el.getContext("2d");
  g.scale(scale, scale);
  g.font = "11px system-ui,sans-serif";
  return { g, w, h };
}
function axes(id, lower, upper, bars) {
  const { g, w, h } = canvas(id),
    l = w < 400 ? 50 : 59,
    r = w - 10,
    b = h - (bars ? 25 : 9),
    t = 14;
  const y = (v) => b - ((v - lower) * (b - t)) / (upper - lower),
    xx = (v) => l + v * (r - l);
  const grid = [lower, (lower + upper) / 2, upper];
  if (lower < 0 && upper > 0 && !grid.some((v) => Math.abs(v) < 0.13 * (upper - lower))) grid.push(0);
  const n = upper - lower < 0.01 ? 4 : upper - lower < 0.1 ? 3 : 2;
  g.textAlign = "right";
  for (const v of grid) {
    g.fillStyle = "#526878";
    g.fillText(v.toFixed(n), l - 6, y(v) + 4);
    g.strokeStyle = "#d8e3e7";
    g.beginPath();
    g.moveTo(l, y(v));
    g.lineTo(r, y(v));
    g.stroke();
  }
  if (lower <= 0 && upper >= 0) {
    g.fillStyle = "#92a7b0";
    g.fillRect(l, y(0), r - l, 1);
  }
  return { g, w, h, l, r, t, b, y, xx };
}
function distribution() {
  const j = +$("component").value,
    unit = j === 4 ? "N·mm" : "N",
    side = $("side").value;
  const values = active.map((d) => d.sections[side][at].map((p) => p[j]));
  const all = values.flat(),
    lo = Math.min(0, ...all),
    hi = Math.max(0, ...all),
    pad = Math.max(1e-6, (hi - lo) * 0.08);
  values.forEach((series, k) => {
    const { g, l, r, b, xx, y } = axes("bar" + k, lo - pad, hi + pad, true),
      n = series.length;
    const unitW = (r - l) / n;
    series.forEach((v, i) => {
      const h = y(v) - y(0);
      g.fillStyle = colors[k];
      g.globalAlpha = v < 0 ? 0.56 : 1;
      g.fillRect(xx((i + 0.1) / n), y(0), unitW * 0.8, h);
    });
    g.globalAlpha = 1;
    g.fillStyle = "#526878";
    g.textAlign = "left";
    g.fillText("近位縁", l, b + 19);
    g.textAlign = "center";
    g.fillText("1/2", xx(0.5), b + 19);
    g.textAlign = "right";
    g.fillText("遠位端", r, b + 19);
    $("label" + k).textContent = n + " 列　合計 " + fmt(series.reduce((acc, q) => acc + q, 0)) + " " + unit;
  });
  $("hint").textContent =
    (side === "tendon" ? "付着面が中央索を支える向き" : "骨が付着部を支える向き") +
    "。両図の目盛は共通です。薄い棒は負の値です。" +
    (values[0].length !== values[1].length
      ? "列数が異なります。共通の材料範囲を比べるには下の「仮想変位」を選択してください。"
      : "");
}
function cycle() {
  const m = $("metric"),
    isLocal = m.selectedIndex >= metrics.length;
  const [key, , unit, factor = 1] = [...metrics, ...local][m.selectedIndex];
  const pref = isLocal ? "" : $("side").value + "_";
  const curves = active.map((d) => d.values[pref + key]?.map((v) => v * factor));
  const sample = curves.flatMap((d) => d || []);
  const lo = sample.length ? Math.min(...sample) : 0,
    hi = sample.length ? Math.max(...sample) : 0;
  const pad = Math.max((hi - lo) * 0.12, Math.abs(hi) * 0.001, 0.00001);
  const { g, l, r, t, b, xx, y } = axes("cycle", lo - pad, hi + pad, false);
  const line = (i, color) => {
    g.strokeStyle = color;
    g.beginPath();
    g.moveTo(xx(x[i]), t);
    g.lineTo(xx(x[i]), b);
    g.stroke();
  };
  g.setLineDash([3, 3]);
  line(peak, "#8da4ad");
  g.setLineDash([]);
  line(at, "#5b7382");
  $("cycle").track = { l, r };
  $("readout").textContent = "";
  curves.forEach((c, j) => {
    const label = document.createElement("span");
    label.className = j ? "b" : "a";
    label.textContent = (j ? "B　" : "A　") + (c ? fmt(c[at]) + " " + unit : "該当なし");
    $("readout").append(label);
    if (!c) return;
    g.strokeStyle = colors[j];
    g.lineWidth = 2.2;
    g.beginPath();
    g.setLineDash(j ? [6, 3] : []);
    c.forEach((v, i) => (i ? g.lineTo(xx(x[i]), y(v)) : g.moveTo(xx(x[i]), y(v))));
    g.stroke();
    g.setLineDash([]);
    g.fillStyle = colors[j];
    g.beginPath();
    g.arc(xx(x[at]), y(c[at]), 4, 0, Math.PI * 2);
    g.fill();
  });
  let text = "両方に支持層がある場合に比較できます。";
  if (curves.every(Boolean)) {
    const d = curves[0].map((v, i) => Math.abs(v - curves[1][i])),
      max = Math.max(...d);
    text = "往復の最大絶対差　" + fmt(max, 6) + " " + unit + (max >= 1e-12 ? "　" + pose(d.indexOf(max)) : "");
  }
  $("diff").textContent = (isLocal ? "" : $("side").selectedIndex ? "骨側　" : "腱側　") + text;
}
function fill(el, fields, read) {
  const tbody = $(el);
  tbody.textContent = "";
  const head = tbody.insertRow();
  ["量", "A", "B"].forEach((s, i) => {
    const th = document.createElement("th");
    th.textContent = s;
    th.className = ["", "a", "b"][i];
    head.append(th);
  });
  fields.forEach(([key, title, unit, scale = 1]) => {
    const row = tbody.insertRow();
    row.insertCell().textContent = title + (unit ? " (" + unit + ")" : "");
    for (const q of active) {
      const v = read(q, key);
      row.insertCell().textContent = Number.isFinite(v) ? fmt(v * scale, el === "audit" ? 6 : 5) : "—";
    }
  });
}
function go(i) {
  at = Math.min(last, Math.max(0, i));
  $("frame").value = at;
  $("pose").textContent = pose(at);
  $("prev").disabled = !at;
  $("next").disabled = at === last;
  distribution();
  cycle();
  fill("forces", metrics.slice(0, 11), (d, k) => d.values[$("side").value + "_" + k][at]);
  fill("local", local, (d, k) => d.values[k]?.[at]);
  junctionPlot.draw();
}
function change() {
  active = ["left", "right"].map((id) => data[+$(id).value]);
  info();
  fill("audit", checks, (d, k) => d.audit[k]);
  go(at);
}
async function init() {
  const input = Uint8Array.from(atob($("encoded").textContent), (c) => c.charCodeAt(0));
  const reader = new Blob([input]).stream().pipeThrough(new DecompressionStream("gzip"));
  const loaded = await new Response(reader).json();
  data = loaded.parents;
  last = data[0].angle.length - 1;
  peak = data[0].angle.indexOf(Math.max(...data[0].angle));
  x = data[0].angle.map((v, i) => (i <= peak ? v : 2 * data[0].angle[peak] - v) / (2 * data[0].angle[peak]));
  $("turn").textContent = data[0].angle[peak] + "°";
  $("frame").max = last;
  at = peak;
  for (const [key, id] of ["left", "right"].entries()) {
    data.forEach((o, i) => $(id).add(new Option(caption(o), i)));
    const wanted = data.findIndex(
      (d) =>
        d.level === 0 &&
        d.layers === 8 &&
        d.support === (key ? 2 : 0) &&
        d.modulus === (key ? 6 : 0) &&
        d.spacing === "uniform" &&
        d.order === 4,
    );
    $(id).selectedIndex = wanted === -1 ? Math.min(key, data.length - 1) : wanted;
    $(id).onchange = change;
    const fig = document.createElement("figure");
    fig.innerHTML =
      '<figcaption><b class="' +
      (key ? "b" : "a") +
      '">' +
      (key ? "B" : "A") +
      '</b><span id="label' +
      key +
      '"></span></figcaption><canvas id="bar' +
      key +
      '" role="img" aria-label="近位から遠位までの列の分布"></canvas>';
    $("plots").append(fig);
  }
  for (const [k, title] of [...metrics, ...local]) $("metric").add(new Option(title, k));
  $("frame").oninput = () => go(+$("frame").value);
  $("prev").onclick = () => go(at - 1);
  $("next").onclick = () => go(at + 1);
  $("first").onclick = () => go(0);
  $("turn").onclick = () => go(peak);
  $("last").onclick = () => go(last);
  $("side").onchange = () => go(at);
  $("component").onchange = distribution;
  $("metric").onchange = cycle;
  const jump = (e) => {
    const canvas = $("cycle"),
      { l, r } = canvas.track;
    const frac = (e.clientX - canvas.getBoundingClientRect().left - l) / (r - l);
    go(x.reduce((i, v, j) => (Math.abs(x[i] - frac) > Math.abs(v - frac) ? j : i), 0));
  };
  $("cycle").onpointerdown = jump;
  $("cycle").onpointermove = (e) => {
    if (e.buttons === 1) jump(e);
  };
  $("contents").hidden = false;
  junctionPlot.init(loaded.exchanges);
  change();
  window.addEventListener("resize", () => {
    distribution();
    cycle();
    junctionPlot.draw();
  });
  $("loading").hidden = true;
}
init().catch((err) => {
  $("loading").textContent = "表示できませんでした。" + err.message;
  throw err;
});
