"use strict";
const $ = (id) => document.getElementById(id);
const packet = JSON.parse($("payload").textContent);
$("payload").remove();
const { states, model, pairs, tick } = packet;
const count = states.length,
  turn = states.findIndex((p) => p[1] === Math.max(...states.map((q) => q[1])));
const palette = ["#006a64", "#a44429"];
const names = {
  order: "区間の積分次数",
  width: "A3 の周方向",
  length: "A3 の長手方向",
  depth: "A3 の厚さ方向",
  scale: "法線係数",
  stride_width: "FDP の幅方向の間引き",
  stride_length: "FDP の長手方向の間引き",
  fdp_width_factor: "FDP の幅方向",
  fdp_length_factor: "FDP の長手方向",
  solid_layers: "全体の厚さ方向",
  penalty: "全体の接触係数",
  a3_refinement: "全体の A3 分割",
  section_order: "全体の積分次数",
};
const metrics = {
  p95_MPa: ["面圧 P95", "MPa", 1, 5],
  load_N: ["法線荷重", "N", 1, 5],
  area_mm2: ["接触面積", "mm²", 1, 4],
  a3_extension_mm: ["A3 の伸び", "mm", 1, 5],
  a3_strain: ["中央面の周方向ひずみ", "%", 100, 4],
  a3_inside_strain: ["内面の周方向ひずみ", "%", 100, 4],
  a3_outside_strain: ["外面の周方向ひずみ", "%", 100, 4],
  a3_proximal_edge_strain: ["近位縁の周方向ひずみ", "%", 100, 4],
  a3_distal_edge_strain: ["遠位縁の周方向ひずみ", "%", 100, 4],
  shear_N: ["せん断荷重の大きさの和", "N", 1, 5],
  cumulative_loss_N_mm: ["累積摩擦散逸", "N·mm", 1, 5],
  elastic_N_mm: ["弾性エネルギー", "N·mm", 1, 5],
  effective_area_mm2: ["実効面積", "mm²", 1, 5],
  grouped_p95_MPa: ["元の区画での P95", "MPa", 1, 5],
};
const axisNote = {
  width:
    "A3 の線維に沿って細分。FDP の動き、付着端、材料軸と元の面ごとの係数を固定しました。",
  length: "指の長手方向に A3 を細分。FDP の動きと付着端は同じです。",
  depth:
    "A3 だけの厚さ方向の分割を変え、同じ内外面と同じ FDP の動きから解き直しました。",
  order: "同じ節点と同じ材料で接触域内の積分次数だけを上げました。",
  scale: "面ごとの法線係数を一様に倍増し、同じ FDP の動きから解き直しました。",
  fdp_width_factor:
    "FDP の幅方向の分割を変えて全体の釣り合いを取り直し、それぞれの動きで A3 を再計算しました。",
  fdp_length_factor:
    "FDP の長手方向の分割を変えて全体の釣り合いを取り直し、それぞれの動きで A3 を再計算しました。",
};
const cards = [0, 1].map((i) => {
  const article = $("card").content.cloneNode(true).querySelector("article");
  $("views").append(article);
  const item = {};
  for (const k of [
    "title h3",
    "title strong",
    "numbers",
    "space",
    "mesh",
    "rank",
    "map",
    "detail",
    "condition",
  ]) {
    const el = article.querySelector("." + k);
    const name = k.split(" ").pop();
    el.id = name + i;
    item[name] = el;
  }
  return item;
});
let index = turn,
  metric = "p95_MPa",
  pair,
  rows,
  selection = null,
  zoom = 1,
  yaw = -0.14,
  pitch = 0.82,
  topPressure = 2,
  timer,
  scheduled = false;
const grouped = () => $("group").checked;
const clamp = (n, a, b) => Math.min(b, Math.max(a, n));
const display = (x, d = 4) =>
  x == null
    ? "—"
    : x !== 0 && Math.abs(x) < Math.pow(10, -d)
      ? x.toExponential(2)
      : x.toFixed(d);
const val = (number, k = metric, d = metrics[k][3]) =>
  number == null
    ? "未定義"
    : display(number * metrics[k][2], d) + " " + metrics[k][1];
const signed = (n, k = metric) => (n > 0 ? "+" : "") + val(n, k);
const label = (i) =>
  (states[i][0] === "flexion" ? "屈曲 " : "伸展 ") + states[i][1] + "°";
const option = (node, text, k) => node.add(new Option(text, k));
function condition(q, p) {
  const a = q.settings;
  switch (p.axis) {
    case "order":
      return a.order + " 点";
    case "depth":
      return a.depth * 2 + " 層";
    case "width":
      return q.n + " 分割";
    case "length":
      return q.m + " 分割";
    case "fdp_width_factor":
      return q.fdpGrid[0] + " 分割";
    case "fdp_length_factor":
      return q.fdpGrid[1] + " 分割";
    case "scale":
      return "×" + a.scale;
    case "stride_length":
    case "stride_width":
      return (
        q.fdpGrid[p.axis === "stride_width" ? 0 : 1] +
        " 分割" +
        (a[p.axis] === 1 ? "（全点）" : "（" + a[p.axis] + " 列おき）")
      );
    default:
      return q.name.replace(/^pul-/, "");
  }
}
function describe(p) {
  return (
    (names[p.axis] || p.axis) +
    "　" +
    condition(model[p.first], p) +
    " → " +
    condition(model[p.second], p)
  );
}
function setup() {
  const priority = [
    "width",
    "length",
    "depth",
    "order",
    "scale",
    "fdp_width_factor",
    "fdp_length_factor",
    "stride_width",
    "stride_length",
  ];
  const order = pairs
    .map((p, i) => i)
    .sort(
      (i, j) =>
        priority.indexOf(pairs[i].axis) - priority.indexOf(pairs[j].axis),
    );
  for (const i of order) option($("pair"), describe(pairs[i]), i);
  for (const [k, [s]] of Object.entries(metrics)) option($("metric"), s, k);
  $("step").max = count - 1;
  $("step").min = 0;
}
async function decode(data, kind) {
  const text = atob(data);
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i);
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  const a = new kind(await new Response(stream).arrayBuffer());
  if (a.length % count) throw Error("復号した時刻数が一致しません");
  if (kind === Int16Array) {
    const size = a.length / count;
    for (let i = size; i < a.length; i++) a[i] += a[i - size];
  }
  return a;
}
async function load(r) {
  for (const key of ["a3", "fdp", "surface"])
    r[key] = await decode(
      r[key],
      key === "surface" ? Float64Array : Int16Array,
    );
  if (
    r.a3.length !== count * 6 * (r.n + 1) * (r.m + 1) ||
    r.fdp.length !== count * 3 * 21 * 15 ||
    r.surface.length !== count * 2 * r.n * r.m
  )
    throw Error("節点と主面の数が一致しません");
  r.max = 0;
  for (let j = 0; j < r.surface.length; j += 2)
    if (r.surface[j] > 0)
      r.max = Math.max(r.max, r.surface[j + 1] / r.surface[j]);
}
function canvas(el) {
  const rect = el.getBoundingClientRect(),
    w = rect.width,
    h = rect.height,
    s = Math.min(2, window.devicePixelRatio || 1);
  const ctx = el.getContext("2d");
  if (el.width !== Math.round(w * s) || el.height !== Math.round(h * s)) {
    el.width = Math.round(w * s);
    el.height = Math.round(h * s);
  }
  ctx.setTransform(s, 0, 0, s, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px -apple-system, "Hiragino Sans", sans-serif';
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#4d6371";
  return { ctx, w, h };
}
function line(ctx, x1, y1, x2, y2, c, width = 1) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.strokeStyle = c;
  ctx.lineWidth = width;
  ctx.stroke();
}
function chart() {
  const el = $("graph"),
    { ctx, w, h } = canvas(el);
  const x0 = 55,
    x1 = w - 14,
    y0 = 17,
    y1 = h - 31;
  const f = (i) => x0 + ((x1 - x0) * i) / (count - 1);
  const data = rows.map((q) =>
    q.values[metric].map((v) => (v === null ? null : v * metrics[metric][2])),
  );
  const all = data.flat().filter((v) => v !== null);
  const ymin = Math.min(...all, 0),
    ymax = Math.max(...all, 0);
  const delta = ymax - ymin || 1;
  const y = (v) => y1 - ((y1 - y0) * (v - ymin)) / delta;
  ctx.fillStyle = "#f3f7f8";
  ctx.fillRect(f(turn), y0, x1 - f(turn), y1 - y0);
  for (let j = 0; j <= 4; j++) {
    const yy = ymin + (delta * j) / 4;
    line(ctx, x0, y(yy), x1, y(yy), "#dce5e9");
    ctx.textAlign = "right";
    ctx.fillStyle = "#445e6d";
    ctx.fillText(
      Number(
        yy.toFixed(delta < 0.01 ? 5 : delta < 0.1 ? 4 : delta < 1 ? 3 : 2),
      ).toString(),
      x0 - 8,
      y(yy),
    );
  }
  const ticks =
    w < 520
      ? [0, turn, count - 1]
      : [
          0,
          Math.floor(turn / 2),
          turn,
          Math.floor((turn + count - 1) / 2),
          count - 1,
        ];
  for (const j of ticks) {
    ctx.textAlign = j === 0 ? "left" : j === count - 1 ? "right" : "center";
    ctx.fillText(j === turn ? "90°" : label(j), f(j), h - 11);
  }
  data.forEach((a, t) => {
    ctx.beginPath();
    let previous = false;
    a.forEach((v, j) => {
      if (v !== null) {
        if (previous) ctx.lineTo(f(j), y(v));
        else ctx.moveTo(f(j), y(v));
      }
      previous = v !== null;
    });
    ctx.setLineDash(t ? [6, 3] : []);
    ctx.lineWidth = t ? 2 : 2.6;
    ctx.strokeStyle = palette[t];
    ctx.stroke();
  });
  ctx.setLineDash([]);
  line(ctx, f(index), y0 - 7, f(index), y1 + 3, "#3d5867", 1.2);
  data.forEach((a, t) => {
    if (a[index] == null) return;
    ctx.beginPath();
    ctx.arc(f(index), y(a[index]), t ? 3.2 : 5.2, 0, Math.PI * 2);
    ctx.fillStyle = palette[t];
    ctx.fill();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 1;
    ctx.stroke();
  });
  el.pos = (x) => Math.round(((x - x0) / (x1 - x0)) * (count - 1));
}
const stops = [
  [43, 100, 134],
  [56, 159, 164],
  [246, 215, 123],
  [218, 108, 54],
  [155, 36, 69],
];
const ramp = Array.from({ length: 256 }, (_, i) => {
  const t = (4 * i) / 255,
    k = Math.min(3, Math.floor(t));
  return (
    "rgb(" +
    stops[k]
      .map((v, j) => Math.round(v + (stops[k + 1][j] - v) * (t - k)))
      .join(",") +
    ")"
  );
});
function color(a, f) {
  return a > 0
    ? ramp[clamp(Math.round((f / a / topPressure) * 255), 0, 255)]
    : "#e0eaed";
}
function surface(r) {
  const n = grouped() ? 60 : r.n,
    m = grouped() ? 14 : r.m;
  const ry = r.n / n,
    rx = r.m / m,
    k = grouped() ? "grouped_face_id" : "face_id";
  const a = new Float64Array(n * m),
    f = new Float64Array(n * m);
  const base = 2 * index * r.n * r.m;
  for (let i = 0; i < r.n; i++)
    for (let j = 0; j < r.m; j++) {
      const d = Math.floor(i / ry) * m + Math.floor(j / rx),
        j0 = base + 2 * (i * r.m + j);
      a[d] += r.surface[j0];
      f[d] += r.surface[j0 + 1];
    }
  const p = r.values[k][index],
    rank = p == null ? -1 : p - 1,
    chosen = selection
      ? Math.min(n - 1, Math.floor(n * selection[0])) * m +
        Math.min(m - 1, Math.floor(selection[1] * m))
      : rank;
  const fill = Array.from(a, (v, i) => color(v, f[i]));
  return { a, f, n, m, ry, rx, rank, chosen, fill };
}
function heat(card, s) {
  const { n, m, rank, chosen, fill } = s;
  const el = card.map,
    { ctx, w, h } = canvas(el);
  const left = 35,
    right = w - 7,
    top = 11,
    bottom = h - 28;
  const dx = (right - left) / n,
    dy = (bottom - top) / m;
  for (let i = 0; i < n; i++)
    for (let j = 0; j < m; j++) {
      ctx.fillStyle = fill[i * m + j];
      ctx.fillRect(left + i * dx, top + j * dy, dx + 0.35, dy + 0.35);
    }
  ctx.lineWidth = 0.4;
  for (let i = 0; i <= n; i += Math.ceil(n / 100))
    line(ctx, left + i * dx, top, left + i * dx, bottom, "#fff7", 0.4);
  for (let i = 0; i <= m; i += Math.ceil(m / 28))
    line(ctx, left, top + i * dy, right, top + i * dy, "#fff7", 0.4);
  for (const k of chosen === rank ? [rank] : [rank, chosen]) {
    if (k < 0) continue;
    const x = left + Math.floor(k / m) * dx,
      y = top + (k % m) * dy;
    for (const [width, c] of [
      [4, "#fff"],
      [2, k === rank ? "#132235" : "#c40067"],
    ]) {
      ctx.strokeStyle = c;
      ctx.lineWidth = width;
      ctx.strokeRect(x - 1, y - 1, dx + 2, dy + 2);
    }
  }
  ctx.fillStyle = "#465d6c";
  ctx.textAlign = "left";
  ctx.fillText("近位", 1, top + 5);
  ctx.fillText("遠位", 1, bottom - 6);
  ctx.textAlign = "center";
  ctx.fillText("←  周方向  →", (left + right) / 2, h - 10);
  el.loc = (x, y) => [
    clamp((x - left) / (right - left), 0, 0.9999999),
    clamp((y - top) / (bottom - top), 0, 0.9999999),
  ];
}
function space(card, r, s) {
  const el = card.space,
    { ctx, w, h } = canvas(el);
  const { n, m, ry, rx, rank, chosen, fill } = s;
  const a = r.a3,
    fdp = r.fdp,
    sz = (r.n + 1) * (r.m + 1);
  const rot = [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)];
  const L = Math.min((w - 24) / 11.9, (h - 40) / 6.8) * zoom;
  const [sn, cs, st, ct] = rot;
  function point(x, y, z) {
    const u = cs * y + sn * x,
      v = cs * x - sn * y;
    return [
      w / 2 + u * L,
      (h - 20) / 2 + (st * v - ct * (z + 2)) * L,
      ct * v + st * (z + 2),
    ];
  }
  function xyz(arr, at) {
    return point(arr[at] * tick, arr[at + 1] * tick, arr[at + 2] * tick);
  }
  const xyzs = Array.from({ length: sz * 2 }, (_, i) =>
    xyz(a, 3 * (index * sz * 2 + i)),
  );
  const faces = [];
  function face(i, j, k, l, c, edge, center) {
    const pp = [xyzs[i], xyzs[j], xyzs[k], xyzs[l]];
    faces.push({
      pp,
      c,
      edge,
      z: (pp[0][2] + pp[1][2] + pp[2][2] + pp[3][2]) / 4,
      center,
    });
  }
  const dx = r.m + 1;
  for (let i = 0; i < r.n; i++)
    for (let j = 0; j < r.m; j++) {
      const k = i * dx + j,
        remap = Math.floor(i / ry) * m + Math.floor(j / rx);
      for (let t = 0; t < 2; t++) {
        const p = k + t * sz;
        face(
          p,
          p + 1,
          p + dx + 1,
          p + dx,
          t ? fill[remap] : "#bccfd6",
          t ? "#536e7a2c" : "#839ea62a",
          t && rank === remap,
        );
      }
      if (i === 0 || i === r.n - 1) {
        const p = k + (i === 0 ? 0 : dx);
        face(p, p + 1, p + 1 + sz, p + sz, "#7d9da6", "#69889050", false);
      }
      if (j === 0 || j === r.m - 1) {
        const p = k + (j === 0 ? 0 : 1);
        face(p, p + dx, p + dx + sz, p + sz, "#94b3bd", "#74969f50", false);
      }
    }
  faces.sort((a, b) => a.z - b.z);
  for (const { pp, c, edge, center } of faces) {
    ctx.beginPath();
    for (let i = 0; i < 4; i++) ctx.lineTo(pp[i][0], pp[i][1]);
    ctx.closePath();
    ctx.fillStyle = c;
    ctx.fill();
    ctx.lineWidth = center ? 1.3 : 0.75;
    ctx.strokeStyle = center ? "#19293c" : edge;
    ctx.stroke();
  }
  if ($("wire").checked) {
    const fg = Array.from({ length: 315 }, (_, k) =>
      xyz(fdp, 3 * (315 * index + k)),
    );
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, w, h - 25);
    ctx.clip();
    ctx.strokeStyle = "#1c385779";
    ctx.lineWidth = 0.8;
    for (let i = 0; i < 21; i++)
      for (let j = 0; j < 15; j++) {
        const k = i * 15 + j;
        for (let a of [i === 0 ? null : k - 15, j === 0 ? null : k - 1]) {
          if (a === null) continue;
          ctx.beginPath();
          ctx.moveTo(...fg[k].slice(0, 2));
          ctx.lineTo(...fg[a].slice(0, 2));
          ctx.stroke();
        }
      }
    ctx.restore();
  }
  if (chosen >= 0) {
    const i = Math.floor(chosen / m) * ry,
      j = (chosen % m) * rx;
    const pp = [0, ry * dx, rx, ry * dx + rx].map(
      (t) => xyzs[sz + i * dx + j + t],
    );
    const x = pp.reduce((v, p) => v + p[0] / 4, 0),
      y = pp.reduce((v, p) => v + p[1] / 4, 0);
    ctx.beginPath();
    ctx.arc(x, y, 4.3, 0, Math.PI * 2);
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.fillStyle = selection ? "#c40067" : "#132235";
    ctx.fill();
  }
  const x = w - 12 - L,
    y = h - 10;
  line(ctx, x, y, x + L, y, "#3c5967", 1.4);
  line(ctx, x, y - 3, x, y + 3, "#3c5967");
  line(ctx, x + L, y - 3, x + L, y + 3, "#3c5967");
  ctx.fillStyle = "#405d6c";
  ctx.textAlign = "right";
  ctx.fillText("1 mm", x - 6, y);
  ctx.textAlign = "left";
  ctx.fillText(
    $("wire").checked
      ? "FDP　列 " + (r.offset[index] + 1) + "–" + (r.offset[index] + 15)
      : "A3　内外面と端面",
    3,
    y,
  );
}

function updateCard(card, r, i) {
  const s = surface(r),
    v = (k) => r.values[k][index],
    settings = r.settings;
  card.h3.textContent =
    (i === 0 ? "A　" : "B　") +
    (names[pair.axis] || pair.axis) +
    "　" +
    condition(r, pair);
  card.strong.textContent = val(v(metric));
  card.numbers.replaceChildren();
  for (const [k, name, unit] of [
    ["p95_MPa", "P95", "MPa"],
    ["load_N", "法線荷重", "N"],
    ["area_mm2", "接触面積", "mm²"],
    ["a3_strain", "中央面ひずみ", "%"],
  ]) {
    const item = document.createElement("span"),
      num = document.createElement("b");
    item.textContent = name + " " + unit;
    num.textContent =
      v(k) === null ? "非接触" : display(v(k) * metrics[k][2], 4);
    item.append(num);
    card.numbers.append(item);
  }
  card.mesh.textContent =
    (grouped() ? "元の区画" : "主面") + "　" + s.n + " × " + s.m + " 面";
  card.rank.disabled = s.rank < 0;
  space(card, r, s);
  heat(card, s);
  const u = s.chosen,
    a = s.a[u],
    f = s.f[u],
    margin = (grouped() ? r.grouped : r.margin)[index];
  const at =
    s.rank >= 0
      ? "P95 は面 " +
        (s.rank + 1) +
        "　境界まで " +
        display(margin * 1e6, 2) +
        " µm²"
      : "P95 は未定義";
  card.detail.replaceChildren();
  if (u >= 0) {
    const b = document.createElement("b");
    b.textContent =
      "面 " + (u + 1) + "　" + (a > 0 ? val(f / a, "p95_MPa") : "非接触");
    card.detail.append(
      b,
      "　" + display(f * 1000, 4) + " mN　" + display(a * 1e6, 1) + " µm²",
      document.createElement("br"),
    );
  }
  card.detail.append(at);
  card.condition.textContent =
    r.name +
    "　A3 " +
    settings.depth * 2 +
    " 層・周 " +
    r.n +
    "・長手 " +
    r.m +
    "・区間 " +
    settings.order +
    " 点　" +
    (r.control ? "全体との照合用" : "局所細分・条件変更");
}
function update() {
  scheduled = false;
  $("pose").textContent = label(index);
  $("step").value = index;
  $("step").setAttribute("aria-valuetext", label(index));
  $("previous").disabled = index <= 0;
  $("next").disabled = index >= count - 1;
  const d = pair.metrics[metric],
    k = metrics[metric];
  $("graphLabel").textContent = k[0] + "　" + k[1];
  $("peak").textContent =
    d.relative === null ? "未定義" : display(100 * d.relative, 3) + "%";
  $("absolute").textContent =
    d.peak == null ? "両方での接触なし" : val(d.delta) + "　" + label(d.peak);
  $("worst").disabled = d.peak == null;
  const vs = rows.map((r) => r.values[metric][index]);
  $("delta").textContent =
    "B − A　" + (vs.includes(null) ? "比較なし" : signed(vs[1] - vs[0]));
  const data = pair.exchange?.metrics[metric]?.[index];
  const portions = metric === "p95_MPa" && pair.portions?.[index];
  $("extra").hidden = !data && !portions;
  if (portions)
    $("extra").textContent =
      "共通節点の動き " +
      signed(portions[0]) +
      "　節点間の変形 " +
      signed(portions[1]) +
      "　区画の広さ " +
      signed(portions[2]) +
      "　再積分との差 " +
      signed(portions[3]);
  if (data) {
    $("extra").textContent =
      (["load_N", "p95_MPa", "area_mm2"].includes(metric) ? "全体" : "局所") +
      "の差 " +
      signed(data[0]) +
      "　共通節点の運動 " +
      signed(data[1]) +
      "　追加節点 " +
      signed(data[2]) +
      "　再現誤差 " +
      signed(data[3]);
  }
  $("top").textContent = topPressure.toFixed(2) + " MPa";
  $("note").textContent =
    (axisNote[pair.axis] ||
      "親の記録を指定の間隔に戻し、FDP の面を組み直しました。") +
    "　" +
    (metric === "grouped_p95_MPa" ? "元の区画での値は診断専用です。" : "") +
    (d.unmatched ? "一方だけの接触 " + d.unmatched + " 姿勢。" : "");
  $("audit").textContent = rows
    .map(
      (r, i) =>
        (i === 0 ? "A" : "B") +
        "　" +
        (r.valid ? "局所検査通過" : "局所検査で棄却 " + r.reasons) +
        "　最小 J の下限 " +
        display(r.lower, 4) +
        "　貫入の上限 " +
        display(r.penetration * 1000, 2) +
        " µm　仕事誤差 " +
        display(r.work * 100, 3) +
        "%",
    )
    .join("　／　");
  chart();
  cards.forEach((c, i) => updateCard(c, rows[i], i));
}
function request() {
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(update);
  }
}
function stop() {
  if (timer) {
    clearInterval(timer);
    timer = null;
  }
  $("play").textContent = "再生";
}
function seek(i, auto = false) {
  if (!auto) stop();
  index = clamp(i, 0, count - 1);
  request();
}
function change(jump = false) {
  stop();
  pair = pairs[Number($("pair").value)];
  rows = [model[pair.first], model[pair.second]];
  metric = $("metric").value;
  if (!Object.hasOwn(pair.metrics, metric))
    throw Error("比較値が見つかりません");
  selection = null;
  topPressure = Math.ceil(4 * Math.max(...rows.map((r) => r.max), 0.01)) / 4;
  if (jump) index = pair.metrics[metric].peak ?? turn;
  request();
}
function drag(el, begin, motion = begin) {
  let prev = null;
  function move(e) {
    const p = el.getBoundingClientRect();
    const a = e.clientX - p.left,
      b = e.clientY - p.top;
    if (!prev) begin(a, b);
    else motion(a, b, a - prev[0], b - prev[1]);
    prev = [a, b];
  }
  el.addEventListener("pointerdown", (e) => {
    if (e.isPrimary) {
      stop();
      el.setPointerCapture(e.pointerId);
      prev = null;
      move(e);
    }
  });
  el.addEventListener("pointermove", (e) => {
    if (prev && el.hasPointerCapture(e.pointerId)) move(e);
  });
  el.addEventListener("lostpointercapture", () => {
    prev = null;
  });
}
function events() {
  $("pair").onchange = () => change(true);
  $("metric").onchange = () => {
    const chosen = $("metric").value;
    if (chosen === "grouped_p95_MPa" || chosen === "p95_MPa")
      $("group").checked = chosen === "grouped_p95_MPa";
    change(false);
  };
  $("step").oninput = () => seek(Number($("step").value));
  $("first").onclick = () => seek(0);
  $("turn").onclick = () => seek(turn);
  $("last").onclick = () => seek(count - 1);
  $("previous").onclick = () => seek(index - 1);
  $("next").onclick = () => seek(index + 1);
  $("worst").onclick = () => {
    selection = null;
    seek(pair.metrics[metric].peak ?? turn);
  };
  $("play").onclick = () => {
    if (timer) {
      stop();
      return;
    }
    $("play").textContent = "一時停止";
    if (index === count - 1) seek(0, true);
    timer = setInterval(() => {
      seek(index + 1, true);
      if (index === count - 1) stop();
    }, 100);
  };
  $("group").onchange = () => {
    if (metric === "grouped_p95_MPa" || metric === "p95_MPa")
      $("metric").value = grouped() ? "grouped_p95_MPa" : "p95_MPa";
    change(false);
  };
  $("wire").onchange = request;
  $("reset").onclick = () => {
    yaw = -0.14;
    pitch = 0.82;
    zoom = 1;
    request();
  };
  drag($("graph"), (x) => seek($("graph").pos(x)));
  for (const c of cards) {
    c.rank.onclick = () => {
      selection = null;
      request();
    };
    drag(c.map, (x, y) => {
      selection = c.map.loc(x, y);
      request();
    });
    drag(
      c.space,
      () => {},
      (x, y, dx, dy) => {
        yaw += dx * 0.012;
        pitch = clamp(pitch - dy * 0.012, -Math.PI / 2, Math.PI / 2);
        request();
      },
    );
  }
  window.addEventListener("resize", request);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
}
async function start() {
  setup();
  for (let i = 0; i < model.length; i++) {
    $("loading").textContent =
      "節点と面圧を読み込んでいます　" + (i + 1) + " / " + model.length;
    await load(model[i]);
  }
  $("contents").hidden = false;
  events();
  change(true);
  update();
  $("loading").hidden = true;
}
start().catch((e) => {
  $("loading").textContent = "記録を読み込めませんでした。" + e.message;
  console.error(e);
});
