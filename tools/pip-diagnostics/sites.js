"use strict";
const $ = (id) => document.getElementById(id);
const colors = ["#00776d", "#67539c"];
const palette = ["#b1e8db", "#46afa8", "#185b78", "#312858", "#a52548", "#f7a131"];
const rgb = palette.map((s) => [1, 3, 5].map((j) => parseInt(s.slice(j, j + 2), 16)));
const num = (x, k = 4) => (Number.isFinite(x) ? x.toFixed(k) : "—");
const pct = (x) => (x > 0 ? "+" : "") + num(x, 1) + "%";
const opt = (k, v) => '<option value="' + k + '">' + v + "</option>";
const bytes = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
let payload, group, views, peak, active, width, height, cell, mode, angle, selector;
function shade(t) {
  const u = Math.max(0, Math.min(1, t)) * (rgb.length - 1);
  const j = Math.min(rgb.length - 2, Math.floor(u));
  return "rgb(" + rgb[j].map((v, i) => Math.round(v + (u - j) * (rgb[j + 1][i] - v))).join(",") + ")";
}
function pose(key) {
  return (key[0] === "f" ? "屈曲 " : "伸展 ") + key.slice(1) + "°";
}
function name(g) {
  const m = g.support ? "弾性支持 " + g.modulus + " MPa" : g.mount === "footprint" ? "面で直接" : "全厚固定";
  const region = { short: "短", middle: "中", long: "長" }[g.span];
  return m + "　" + ["粗", "中", "細"][g.level] + "分割・" + g.layers + " 層　区間 " + region;
}
function label(surface) {
  if (surface.parts === 1) return "CT 由来の骨面";
  return (
    (surface.pn === 0 ? "平面細分" : surface.pn === 1 ? "曲面補間" : "曲面への変位 ½") +
    "　辺を " +
    surface.parts +
    " 等分"
  );
}
function stats(items) {
  return "<dl>" + items.map(([k, v]) => "<div><dt>" + k + "</dt><dd>" + v + "</dd></div>").join("") + "</dl>";
}
function buildPanel(i) {
  return (
    '<section class="panel card"><div class="chooser">' +
    '<label>骨の接触面<select id="surface' +
    i +
    '"></select></label><label>ペナルティ倍率<select id="k' +
    i +
    '"></select></label></div>' +
    '<div class="title"><h2 id="title' +
    i +
    '"></h2><strong id="p' +
    i +
    '"></strong></div>' +
    '<canvas id="map' +
    i +
    '" width="1024" height="640" tabindex="0" aria-label="投影荷重図。矢印キーで枠を移動"></canvas>' +
    '<div class="scale"><span></span>1 mm</div>' +
    '<div class="probe" id="probe' +
    i +
    '"></div><div id="stats' +
    i +
    '"></div></section>'
  );
}
function selectShape(i, reset = false) {
  const mesh = group.fields[$("surface" + i).value];
  const options = Object.keys(mesh.loads).sort((a, b) => a - b);
  const elem = $("k" + i),
    before = elem.value;
  elem.innerHTML = options.map((k) => opt(k, k + " 倍")).join("");
  elem.value =
    !reset && options.includes(before) ? before : i ? options.at(-1) : options.includes("1") ? "1" : options[0];
}
function selectParent() {
  group = payload.cases[+$("case").value];
  $("pose").innerHTML = group.poses.map((s) => opt(s, pose(s))).join("");
  const pick = group.mount === "footprint" ? "f66" : "f77";
  if (group.poses.includes(pick)) $("pose").value = pick;
  const choices = Object.entries(group.fields)
    .map(([k, v]) => opt(k, label(v)))
    .join("");
  for (const i of [0, 1]) {
    $("surface" + i).innerHTML = choices;
    selectShape(i, true);
  }
  update(true);
}
function project(x, y, z) {
  const [a, b, c] = payload.center;
  return [
    (angle.cos * (x - a) - angle.sin * (z - c)) / cell + width / 2,
    (b - y) / cell + height / 2,
    angle.sin * (x - a) + angle.cos * (z - c),
  ];
}
function compress(s, step) {
  const arr = new Float32Array(bytes(s).buffer);
  const area = new Float64Array(width * height),
    force = new Float64Array(area.length);
  for (let j = 0; j < arr.length; j += 3) {
    const x = (arr[j] % payload.grid[0]) / step;
    const y = Math.floor(arr[j] / payload.grid[0]) / step;
    const k = Math.floor(x) + width * Math.floor(y);
    force[k] += arr[j + 1];
    area[k] += arr[j + 2];
  }
  const signal = area.map((a, i) =>
    a === 0 ? 0 : mode === "force" ? force[i] * 1000 : mode === "pressure" ? force[i] / a : a,
  );
  return { area, force, signal };
}
function drawSurface(ctx, tri, px) {
  const q = tri
    .map((v) => v.map((x) => project(...x)))
    .filter(([a, b, c]) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0)
    .sort((a, b) => a[0][2] + a[1][2] + a[2][2] - b[0][2] - b[1][2] - b[2][2]);
  ctx.fillStyle = "#e5eeef";
  ctx.fillRect(0, 0, width * px, height * px);
  ctx.lineWidth = 1.2;
  for (const t of q) {
    const z = (t[0][2] + t[1][2] + t[2][2]) / 3;
    const b = Math.max(204, Math.min(244, Math.round(230 + 7 * z)));
    ctx.fillStyle = "rgb(" + [b, b + 3, b + 3] + ")";
    ctx.strokeStyle = $("mesh").checked ? "#a3b7bb" : ctx.fillStyle;
    ctx.beginPath();
    t.forEach(([u, v], i) => {
      if (!i) ctx.moveTo(u * px, v * px);
      else ctx.lineTo(u * px, v * px);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
}
function drawHeat(view) {
  const plate = document.createElement("canvas");
  plate.width = 1024;
  plate.height = 640;
  const ctx = plate.getContext("2d"),
    px = plate.width / width;
  drawSurface(ctx, payload.meshes[view.id], px);
  for (let j = 0; j < view.signal.length; j++)
    if (view.area[j] > 0) {
      ctx.fillStyle = shade(view.signal[j] / peak);
      ctx.fillRect((j % width) * px, Math.floor(j / width) * px, px, px);
    }
  const t = view.info;
  const [x, y] = project(t.center_x_mm, t.center_y_mm, t.center_z_mm);
  ctx.beginPath();
  ctx.moveTo(x * px - 13, y * px);
  ctx.lineTo(x * px + 13, y * px);
  ctx.moveTo(x * px, y * px - 13);
  ctx.lineTo(x * px, y * px + 13);
  ctx.strokeStyle = "white";
  ctx.lineWidth = 7;
  ctx.stroke();
  ctx.strokeStyle = "#0e1820";
  ctx.lineWidth = 3;
  ctx.stroke();
  view.plate = plate;
}
function marker(k) {
  active = Math.max(0, Math.min(width * height - 1, k));
  const x = active % width,
    y = Math.floor(active / width);
  views.forEach((v, i) => {
    const ctx = $("map" + i).getContext("2d");
    const px = v.plate.width / width;
    ctx.drawImage(v.plate, 0, 0);
    ctx.strokeStyle = "white";
    ctx.lineWidth = 7;
    ctx.strokeRect(x * px - 2, y * px - 2, px + 4, px + 4);
    ctx.strokeStyle = "#101621";
    ctx.lineWidth = 3;
    ctx.strokeRect(x * px - 2, y * px - 2, px + 4, px + 4);
    const a = v.area[active],
      f = v.force[active];
    $("probe" + i).innerHTML =
      "<span>選択枠　左から " +
      (x + 1) +
      "、上から " +
      (y + 1) +
      "</span>" +
      (a > 0
        ? "<b>" + num(f * 1000, 4) + " mN</b><b>" + num(a, 6) + " mm²</b><b>" + num(f / a, 4) + " MPa</b>"
        : "<b>接触点なし</b>");
  });
}
function markPeak() {
  const loads = views[0].force.map((x, j) => Math.max(x, views[1].force[j]));
  marker(loads.indexOf(Math.max(...loads)));
}
function update(reset = false) {
  const step = +$("size").value;
  [width, height] = payload.grid.map((t) => t / step);
  cell = step * payload.h;
  document.querySelectorAll(".scale span").forEach((el) => (el.style.width = 100 / (width * cell) + "%"));
  mode = $("metric").value;
  selector = +$("angle").value;
  const theta = (payload.angles[selector] * Math.PI) / 180;
  angle = { sin: Math.sin(theta), cos: Math.cos(theta) };
  const poseKey = $("pose").value;
  views = [0, 1].map((i) => {
    const id = $("surface" + i).value;
    const k = $("k" + i).value;
    const info = group.fields[id].loads[k][poseKey];
    $("title" + i).textContent = pose(poseKey) + "　" + k + " 倍";
    $("p" + i).textContent = "P95　" + num(info.solver_p95_MPa) + " MPa";
    $("stats" + i).innerHTML = stats([
      ["法線荷重 N", num(info.solver_load_N, 5)],
      ["接触面積 mm²", num(info.solver_area_mm2, 5)],
      ["有効面積 mm²", num(info.recheck.effective_area_mm2, 5)],
      ["骨の辺まで μm", num(info.recheck.original_edge_mm * 1000, 2)],
      ["腱の辺まで μm", num(info.recheck.tissue_edge_mm * 1000, 2)],
      ["P95 の主面", info.solver_face],
    ]);
    return { id, k, info, ...compress(info.bins[selector], step) };
  });
  peak = Math.max(...views.map((v) => Math.max(...v.signal)));
  const units = { force: "mN", pressure: "MPa", area: "mm²" };
  $("key").innerHTML =
    "0 <i style='background:linear-gradient(90deg," +
    palette.join(",") +
    ")'></i> " +
    num(peak, mode === "area" ? 5 : 3) +
    " " +
    units[mode] +
    "　左右共通";
  views.forEach(drawHeat);
  if (reset || !Number.isInteger(active)) markPeak();
  else marker(active);
  const [a, b] = views.map((v) => v.info);
  const delta = (x, y) => pct(100 * (y / x - 1));
  const motion = Math.hypot(...["x", "y", "z"].map((i) => b["center_" + i + "_mm"] - a["center_" + i + "_mm"]));
  $("effects").innerHTML = stats([
    ["法線荷重", delta(a.solver_load_N, b.solver_load_N)],
    ["接触面積", delta(a.solver_area_mm2, b.solver_area_mm2)],
    ["面圧 P95", delta(a.solver_p95_MPa, b.solver_p95_MPa)],
    ["重心の移動", num(1000 * motion, 2) + " μm"],
  ]);
  $("focus").textContent =
    "左から右への変化率です。いずれも " + pose(poseKey) + " の値で、往復曲線に対する判定とは別です。";
  let rows = "";
  for (const [id, g] of Object.entries(group.fields))
    for (const k of Object.keys(g.loads).sort((a, b) => a - b)) {
      const r = g.loads[k][poseKey];
      const i = views.findIndex((v) => v.id === id && v.k === k);
      rows +=
        '<tr class="' +
        (["one", "two"][i] || "") +
        '"><td>' +
        label(g) +
        "</td><td>" +
        k +
        "</td>" +
        [
          num(r.solver_load_N, 5),
          num(r.solver_area_mm2, 5),
          num(r.recheck.effective_area_mm2, 5),
          num(r.solver_p95_MPa, 5),
          num(1000 * r.recheck.original_edge_mm, 2),
          num(r.recheck.p95_MPa, 5),
        ]
          .map((v) => "<td>" + v + "</td>")
          .join("") +
        "</tr>";
    }
  $("matrix").innerHTML =
    "<table><thead><tr>" +
    ["骨面", "倍率", "荷重 N", "面積 mm²", "有効面積 mm²", "P95 MPa", "骨の辺まで μm", "再積分 P95 MPa"]
      .map((x) => "<th>" + x + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    rows +
    "</tbody></table>";
  $("sources").textContent =
    "全体の入力 " + group.parent + "。局所の一次出力 SHA-256（左・右） " + views.map((v) => v.info.uid).join("　");
}
async function boot() {
  const src = bytes($("packed").textContent.trim());
  const stream = new Blob([src]).stream().pipeThrough(new DecompressionStream("gzip"));
  payload = await new Response(stream).json();
  $("packed").remove();
  $("case").innerHTML = payload.cases.map((g, k) => opt(k, name(g))).join("");
  $("angle").innerHTML = payload.angles
    .map((a, i) => opt(i, a === 0 ? "背側 0°" : a === 90 ? "遠位 90°" : a + "°"))
    .join("");
  $("angle").value = "1";
  $("views").innerHTML = buildPanel(0) + buildPanel(1);
  for (const i of [0, 1]) {
    $("surface" + i).onchange = () => {
      selectShape(i);
      update();
    };
    $("k" + i).onchange = () => update();
    const canvas = $("map" + i);
    const inspect = (e) => {
      const r = canvas.getBoundingClientRect();
      const u = Math.floor(((e.clientX - r.left) * width) / r.width);
      const v = Math.floor(((e.clientY - r.top) * height) / r.height);
      if (u >= 0 && v >= 0 && u < width && v < height) marker(u + v * width);
    };
    canvas.onpointerdown = inspect;
    canvas.onpointermove = (e) => {
      if (e.buttons === 1) inspect(e);
    };
    canvas.onkeydown = (e) => {
      const shift = { ArrowUp: -width, ArrowDown: width, ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (shift) {
        e.preventDefault();
        marker(active + shift);
      }
    };
  }
  $("case").onchange = selectParent;
  for (const k of ["pose", "angle", "size"]) $(k).onchange = () => update(true);
  for (const k of ["metric", "mesh"]) $(k).onchange = () => update();
  $("peak").onclick = markPeak;
  selectParent();
  $("loading").hidden = true;
  $("main").hidden = false;
}
boot().catch((e) => {
  $("loading").textContent = "読み込めませんでした。新しいブラウザで開いてください。 " + e.message;
  console.error(e);
});
