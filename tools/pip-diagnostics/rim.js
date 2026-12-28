"use strict";
const $ = (id) => document.getElementById(id);
const { source, cases } = JSON.parse($("data").textContent);
const methods = ["penalty", "weighted"],
  labels = ["ペナルティ法", "混合法"],
  tones = ["#00776d", "#67539c"];
const metrics = [
  ["p95_MPa", "面圧 P95", "MPa", 1, 4],
  ["grouped_p95_MPa", "同一区画の P95", "MPa", 1, 4],
  ["load_N", "法線荷重", "mN", 1000, 3],
  ["area_mm2", "接触面積", "mm²", 1, 5],
  ["effective_area_mm2", "有効面積", "mm²", 1, 5],
  ["outer_load_fraction", "最外列の荷重比", "%", 100, 2],
  ["outer_area_fraction", "最外列の面積比", "%", 100, 2],
  ["parent_outer_fraction", "親の最外列の荷重比", "%", 100, 2],
  ["normal_upper_mm", "最大貫入の上界", "μm", 1000, 3],
  ["minimum_J", "最小 J", "", 1, 5],
];
const shapeOf = (r) =>
  r.height ? (r.uniform ? "全幅" : r.analytic ? "両縁・曲線" : "両縁") + " ＋" + r.height * 1000 + " μm" : "元の断面";
const unique = (arr) => Array.from(new Set(arr)),
  asc = (a, b) => a - b;
const gridName = (r) => {
  if (r.length === 1 && r.depth === 1 && r.parts === 1) return r.center === 1 ? "rim" : "all";
  const names = [r.rim === 1 || r.center === r.rim ? "全幅" : "最外列のみ"];
  if (r.length > 1) names.push("長手 ×" + r.length);
  if (r.depth > 1) names.push("厚み " + 2 * r.depth + " 層");
  if (r.parts > 1) names.push(["平面","半分補間","三次補間"][r.blend*2]+" ×" + r.parts);
  return names.join("・");
};
const byGrid = (r) =>
  gridName(r) === $("grid").value || (r.rim === 1 && gridName(r) === "rim" && $("grid").value === "all");
const options = (target, arr) => {
  $(target).replaceChildren(...arr.map(([id, name]) => new Option(name, id)));
};
options(
  "angle",
  unique(cases.map((r) => r.angle))
    .sort(asc)
    .map((a) => [a, a + "°"]),
);
options(
  "metric",
  metrics.map(([key, name, unit]) => [key, name + (unit ? "　" + unit : "")]),
);
const shapes = unique(
  cases
    .slice()
    .sort((a, b) => b.height - a.height || Number(a.uniform) - Number(b.uniform))
    .map(shapeOf),
);
const gridOptions = () => {
  const current = $("grid").value;
  const choices = unique(cases.filter((r) => r.angle === +$("angle").value).map(gridName));
  const presets = ["rim", "all"].filter((x) => choices.includes(x));
  options(
    "grid",
    [...presets, ...choices.filter((x) => !presets.includes(x))].map((x) => [
      x,
      { rim: "最外列のみ", all: "全幅" }[x] || x,
    ]),
  );
  if (choices.includes(current)) $("grid").value = current;
};
gridOptions();
const shapeOptions = () => {
  const selected = $("shape").value;
  options(
    "shape",
    shapes
      .filter((s) => cases.some((r) => r.angle === +$("angle").value && shapeOf(r) === s && byGrid(r)))
      .map((s) => [s, s]),
  );
  if ([...$("shape").options].some((o) => o.value === selected)) $("shape").value = selected;
};
shapeOptions();
if ([...$("shape").options].some((o) => o.value === "元の断面")) $("shape").value = "元の断面";
const fmt = (x, n = 3) => Number(x).toFixed(n);
let level = 32,
  coords = [];
const line = (x, y, u, v, c, w = 1, extra = "") =>
  '<line x1="' +
  x +
  '" y1="' +
  y +
  '" x2="' +
  u +
  '" y2="' +
  v +
  '" stroke="' +
  c +
  '" stroke-width="' +
  w +
  '" ' +
  extra +
  "/>";
const txt = (x, y, s, a = "middle") => '<text x="' + x + '" y="' + y + '" text-anchor="' + a + '">' + s + "</text>";
function chart(id, lines, ticks, range, top, precision, marker) {
  const el = $(id),
    W = el.clientWidth,
    H = el.clientHeight,
    left = W < 400 ? 54 : 69,
    w = W - left - 26,
    h = H - 50;
  const x = (t) => left + ((t - range[0]) / Math.max(1, range[1] - range[0])) * w;
  const y = (t) => 17 + h * (1 - t / top);
  let svg = "";
  for (let k = 0; k <= 4; k++) {
    const val = (k * top) / 4;
    svg += line(left, y(val), W - 22, y(val), "#dce5e6") + txt(left - 7, y(val) + 4, fmt(val, precision), "end");
  }
  for (const [t, s] of ticks) svg += txt(x(t), H - 10, s);
  if (marker != null) svg += line(x(marker), 9, x(marker), y(0), "#b36f29", 1.5, 'stroke-dasharray="4 4"');
  lines.forEach((pts, i) => {
    const color = tones[i];
    svg +=
      '<polyline points="' +
      pts.map(([a, b]) => x(a) + "," + y(b)).join(" ") +
      '" stroke="' +
      color +
      '" stroke-width="2.3" stroke-linejoin="round" fill="none" ' +
      (i ? 'stroke-dasharray="6 3"' : "") +
      "/>";
    if (id !== "plot") return;
    for (const [a, b] of pts) {
      const cx = x(a),
        cy = y(b),
        r = a === marker ? 6 : 4;
      const mark = i
        ? '<rect x="' +
          (cx - r * 0.82) +
          '" y="' +
          (cy - r * 0.82) +
          '" width="' +
          r * 1.64 +
          '" height="' +
          r * 1.64 +
          '" transform="rotate(45 ' +
          cx +
          " " +
          cy +
          ')"'
        : '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '"';
      svg +=
        mark +
        ' stroke="white" stroke-width="1.3" fill="' +
        color +
        '"><title>' +
        labels[i] +
        "　" +
        fmt(b, 4) +
        "</title>" +
        (i ? "</rect>" : "</circle>");
    }
  });
  el.setAttribute("viewBox", [0, 0, W, H].join(" "));
  el.innerHTML = svg;
  return x;
}
function card(r, i, k, metric, unit, factor, digits) {
  const el = $(methods[i]);
  if (!r) {
    el.textContent = labels[i] + "の該当する計算はありません";
    return;
  }
  const pairs = [
    ["面圧 P95", fmt(r.p95_MPa, 4) + " MPa"],
    ["法線荷重", fmt(1000 * r.load_N) + " mN"],
    ["接触面積", fmt(r.area_mm2, 5) + " mm²"],
    ["最外列の荷重比", fmt(100 * r.outer_load_fraction, 2) + "%"],
    ["親の最外列の荷重比", fmt(100 * r.parent_outer_fraction, 2) + "%"],
    ["P95 面の位置", "縁から " + Math.min(r.row + 1, r.rows - r.row) + " 列目"],
    ["有効面積", fmt(r.effective_area_mm2, 5) + " mm²"],
  ];
  const initial = { original: "親の運動", penalty: "同じ格子のペナルティ解", coarse: "一段粗い外縁の解" }[r.start];
  el.innerHTML =
    "<h2>" +
    labels[i] +
    "　<span class='hint'>幅 " +
    r.rows +
    " 列</span></h2><strong>" +
    fmt(r[k] * factor, digits) +
    " " +
    unit +
    "</strong>　<span class='hint'>" +
    metric +
    "</span><dl>" +
    pairs
      .filter(([a]) => a !== metric)
      .slice(0, 6)
      .map(([a, v]) => "<div><dt>" + a + "</dt><dd>" + v + "</dd></div>")
      .join("") +
    "</dl><p class='hint'>P95 の面は幅方向 " +
    (r.row + 1) +
    "、長手方向 " +
    (r.col + 1) +
    " 番。初期幅 " +
    fmt(r.p95_ref_width_mm * 1000, 2) +
    " μm。" +
    (r.open !== null ? "離隔側の荷重比 " + fmt(100 * r.open, 2) + "%。" : "") +
    "</p><p class='hint'>初期値は" +
    initial +
    "。釣り合い残差 " +
    r.solver_error_N.toExponential(2) +
    " N。</p>";
}
function drawSection(r, i, cap) {
  const m = methods[i],
    svg = $("view-" + m),
    subtitle = $("which-" + m),
    note = $("area-" + m);
  if (!r) {
    svg.replaceChildren();
    subtitle.textContent = "対象外";
    note.textContent = "";
    return;
  }
  const { trace, width, pressure } = r.section;
  const j = r.row,
    focus = (width[j] + width[j + 1]) / 2;
  const radius = Math.max(0.15, Math.abs(width[j + 1] - width[j]) * 1.6);
  const zoom = $("detail").checked;
  const lo = zoom ? focus - radius : Math.min(...width),
    hi = zoom ? focus + radius : Math.max(...width);
  const active = trace.filter((t) => t[1] >= lo && t[1] <= hi);
  const values = active.flatMap((t) => t.slice(2)).filter((x) => x != null);
  const pad = Math.max((Math.max(...values) - Math.min(...values)) * 0.12, 0.003);
  const bottom = Math.min(...values) - pad,
    top = Math.max(...values) + pad;
  const W = svg.clientWidth,
    H = svg.clientHeight,
    l = 52,
    h = W - 18;
  const X = (x) => l + ((x - lo) * (h - l)) / (hi - lo),
    Y = (v) => 24 + (109 * (top - v)) / (top - bottom),
    P = (v) => H - 31 - (55 * v) / cap;
  let s = txt(1, 13, "z　mm", "start") + txt(1, H - 98, "MPa", "start");
  const grid = (v, y, d) => line(l, y, h, y, "#dce5e6") + txt(l - 6, y + 4, fmt(v, d), "end");
  for (let k = 0; k <= 4; k++) {
    const z = bottom + ((top - bottom) * k) / 4;
    s += grid(z, Y(z), 3);
  }
  for (let k = 0; k < 3; k++) s += grid((k * cap) / 2, P((k * cap) / 2), cap >= 10 ? 1 : 2);
  const n = W < 420 ? 3 : 5;
  for (let k = 0; k <= n; k++) {
    const t = lo + ((hi - lo) * k) / n;
    s += line(X(t), 24, X(t), H - 30, "#dce5e6", 1, 'stroke-dasharray="2 4"') + txt(X(t), H - 12, fmt(t, 2));
  }
  s +=
    '<defs><clipPath id="slice-' +
    m +
    '"><rect x="' +
    l +
    '" width="' +
    (h - l) +
    '" height="' +
    H +
    '"/></clipPath></defs><g clip-path="url(#slice-' +
    m +
    ')">';
  const bar = (a, b, y, bottom, fill) =>
    '<rect x="' +
    Math.min(a, b) +
    '" width="' +
    Math.abs(b - a) +
    '" y="' +
    y +
    '" height="' +
    (bottom - y) +
    '" fill="' +
    fill +
    '"/>';
  s += bar(X(width[j]), X(width[j + 1]), 23, H - 31, "#fff0cd");
  for (const [index, c] of [
    [3, "#849697"],
    [2, tones[i]],
  ]) {
    let d = "",
      start = true;
    for (const pt of trace) {
      if (pt[index] == null) {
        start = true;
        continue;
      }
      d += (start ? "M" : "L") + X(pt[1]) + "," + Y(pt[index]);
      start = false;
    }
    s += '<path fill="none" stroke="' + c + '" stroke-width="2.15" d="' + d + '"/>';
  }
  pressure.forEach((p, k) => {
    if (p != null) s += bar(X(width[k]), X(width[k + 1]), P(p), P(0), k === j ? "#c46f14" : tones[i]);
  });
  svg.setAttribute("viewBox", [0, 0, W, H].join(" "));
  svg.innerHTML = s + "</g>";
  subtitle.textContent = "幅 " + (r.row + 1) + " / " + r.rows + "　長手 " + (r.col + 1) + " / " + 44 * r.length;
  note.textContent = "幅座標 y（mm）　順位面の中央 " + fmt(focus, 4) + " mm　P95 " + fmt(pressure[j], 4) + " MPa";
}
function cumulative(r, zoom) {
  if (!r) return [];
  let sum = 0,
    edges = [[0, 0]];
  const n = zoom ? r.rim : r.rows / 2;
  for (let i = 0; i < n; i++) {
    sum += r.force[i] + r.force[r.rows - i - 1];
    edges.push([i < r.rim ? (i + 1) / r.rim : 1 + (i + 1 - r.rim) / r.center, (100 * sum) / r.load_N]);
  }
  return edges;
}
function render() {
  const group = cases.filter((r) => r.angle === +$("angle").value && byGrid(r));
  const rows = group.filter((r) => shapeOf(r) === $("shape").value).sort((a, b) => a.rim - b.rim);
  const levels = unique(rows.map((r) => r.rim));
  if (!levels.includes(level)) level = levels.at(-1);
  const selected = methods.map((m) => rows.find((r) => r.rim === level && r.method === m));
  const menu = $("levels"),
    key = $("metric").value;
  const [k, label, unit, factor, digits] = metrics.find((m) => m[0] === key);
  const same = unique(group.filter((r) => r.rim === level).map(shapeOf));
  $("note").textContent = label + "（" + (unit || "無次元") + "）　横軸は元の最外列の分割数";
  const pts = methods.map((m) => rows.filter((r) => r.method === m).map((r) => [Math.log2(r.rim), r[k] * factor]));
  const peak = Math.max(...pts.flat().map((q) => q[1]));
  const top = unit === "%" ? 100 : peak === 0 ? 1 : peak * 1.09;
  const low = Math.log2(levels[0]),
    high = Math.log2(levels.at(-1));
  const ticks = levels.map((a) => [Math.log2(a), a]);
  const pos = chart(
    "plot",
    pts,
    ticks,
    high === low ? [low - 0.5, low + 0.5] : [low, high],
    top,
    Math.max(0, Math.min(5, 2 - Math.floor(Math.log10(top)))),
    Math.log2(level),
  );
  coords = levels.map((a) => [pos(Math.log2(a)), a]);
  menu.innerHTML =
    "<strong>詳しく見る分割数</strong>" +
    levels
      .map(
        (n) => '<button type="button" data-level="' + n + '" aria-pressed="' + (n === level) + '">' + n + "</button>",
      )
      .join("");
  const cap = Math.max(...selected.filter(Boolean).flatMap((r) => r.section.pressure));
  selected.forEach((r, i) => {
    card(r, i, k, label, unit, factor, digits);
    drawSection(r, i, cap);
  });
  const zoom = $("zoom").checked,
    extent = zoom ? 1 : 6;
  const step = zoom ? 0.25 : 1;
  const fticks = Array.from({ length: Math.round(extent / step) + 1 }, (_, i) => [i * step, i * step]);
  chart(
    "force",
    selected.map((r) => cumulative(r, zoom)),
    fticks,
    [0, extent],
    100,
    0,
    1 / level,
  );
  $("caption").textContent =
    "縦軸は法線荷重に占める累積の割合（%）。橙の線が細分後の最外列の内端です。" +
    (zoom ? "右端は細分前の最外列の内端です。" : "右端は幅の中心です。");
  $("table").innerHTML =
    "<table><thead><tr>" +
    ["初期形状", "解法", "P95　MPa", "面積　mm²", "荷重　mN", "最外列　%", "親の最外列　%", "最小 J", "試験名"]
      .map((s) => "<th>" + s + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    same
      .flatMap((s) =>
        group
          .filter((r) => r.rim === level && shapeOf(r) === s)
          .sort((a, b) => methods.indexOf(a.method) - methods.indexOf(b.method))
          .map((r) => {
            const i = methods.indexOf(r.method);
            return (
              '<tr class="' +
              (s === $("shape").value ? (i ? "two" : "one") + " active" : "") +
              '"><td><button type="button" data-shape="' +
              s +
              '">' +
              s +
              "</button></td>" +
              [
                labels[i],
                fmt(r.p95_MPa, 4),
                fmt(r.area_mm2, 5),
                fmt(r.load_N * 1000),
                fmt(100 * r.outer_load_fraction, 2),
                fmt(100 * r.parent_outer_fraction, 2),
                fmt(r.minimum_J, 5),
                r.trial.replaceAll("&", "&amp;").replaceAll("<", "&lt;"),
              ]
                .map((v) => "<td>" + v + "</td>")
                .join("") +
              "</tr>"
            );
          }),
      )
      .join("") +
    "</tbody></table>";
}
$("source").textContent =
  "表示中の資料は " +
  cases.length +
  " 件の抜き出し結果。各試験名は CSV と対応します。親は " +
  source.parent +
  "。変位の出力ファイルの SHA-256 は " +
  source.xplt_sha256 +
  "。";
for (const id of ["grid", "angle", "shape", "metric", "zoom", "detail"])
  $(id).addEventListener("change", () => {
    if (id === "angle") gridOptions();
    if (id === "angle" || id === "grid") shapeOptions();
    render();
  });
$("plot").addEventListener("click", (e) => {
  const x = e.clientX - $("plot").getBoundingClientRect().left;
  level = coords.slice().sort((a, b) => Math.abs(a[0] - x) - Math.abs(b[0] - x))[0][1];
  render();
});
$("levels").addEventListener("click", (e) => {
  if (!e.target.dataset.level) return;
  level = +e.target.dataset.level;
  render();
  $("levels").querySelector('[aria-pressed="true"]').focus({ preventScroll: true });
});
$("table").addEventListener("click", (e) => {
  if (!e.target.dataset.shape) return;
  $("shape").value = e.target.dataset.shape;
  render();
});
new ResizeObserver(render).observe($("plot"));
render();
