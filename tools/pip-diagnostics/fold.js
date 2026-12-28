"use strict";
const el = (id) => document.getElementById(id),
  data = JSON.parse(el("data").textContent);
const poses = data.poses,
  meta = data.meta,
  turn = poses.findIndex((r) => r.angle_deg === 90);
const ink = "#173649",
  wet = "#006a68",
  warm = "#ae4428";
const multiply = (arr) => arr.reduce((a, b) => a * b, 1),
  Nt = multiply(data.tendon),
  Ns = multiply(data.support);
let XYZ,
  delta,
  timer,
  selected = turn,
  graph,
  across = 0.911;
async function unpack(value) {
  const bytes = Uint8Array.from(atob(value), (x) => x.charCodeAt(0));
  const stream = new Blob([bytes])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  const buf = await new Response(stream).arrayBuffer();
  if (buf.byteLength !== poses.length * (Nt + Ns) * 12)
    throw Error("表示データの大きさを確認してください。");
  return new Int32Array(buf);
}
function prepare(canvas) {
  const box = canvas.getBoundingClientRect(),
    dpr = Math.max(2, window.devicePixelRatio || 1);
  const w = box.width,
    h = box.height;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const c = canvas.getContext("2d");
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  c.font = "12px system-ui, sans-serif";
  c.lineWidth = 1;
  c.lineJoin = "round";
  c.lineCap = "round";
  c.fillStyle = ink;
  c.strokeStyle = ink;
  return { c, w, h };
}
function grid(fixed, tissue) {
  const dims = tissue ? data.tendon : data.support;
  const offset = selected * (Nt + Ns) + (tissue ? 0 : Nt);
  const node = (k, j, i) => {
    const a = 3 * (offset + (k * dims[1] + j) * dims[2] + i);
    return [0, 1, 2].map(
      (n) => (XYZ[a + n] + (fixed ? delta[a + n] : 0)) * data.tick,
    );
  };
  return { dims, node };
}
const interpolate = (a, b, u) => a.map((v, j) => (1 - u) * v + u * b[j]);
const center = (q) =>
  [0, 1, 2].map((i) => q.reduce((sum, p) => sum + p[i], 0) / q.length);
const ix = [
  [0, 1, 2, 3],
  [4, 5, 6, 7],
  [0, 1, 5, 4],
  [1, 2, 6, 5],
  [2, 3, 7, 6],
  [3, 0, 4, 7],
];
function loops(v, y) {
  // 元の四辺形を中心から 4 分割し、平面と三角形の交線を端点でつなぐ。
  const edges = [];
  for (const ids of ix) {
    const f = ids.map((i) => v[i]),
      mid = center(f);
    for (let n = 0; n < 4; n++) {
      const a = f[n],
        b = f[(n + 1) % 4],
        hit = [];
      for (const [p, q] of [
        [a, b],
        [b, mid],
        [mid, a],
      ]) {
        if (p[1] < y !== q[1] < y) {
          const u = (y - p[1]) / (q[1] - p[1]);
          hit.push([p[0] + u * (q[0] - p[0]), p[2] + u * (q[2] - p[2])]);
        }
      }
      if (hit.length === 2) edges.push(hit);
    }
  }
  const same = (a, b) =>
    Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])) < 1e-10;
  const output = [];
  while (edges.length) {
    const chain = edges.pop();
    while (edges.length && !same(chain[0], chain[chain.length - 1])) {
      const last = chain[chain.length - 1],
        k = edges.findIndex((e) => same(e[0], last) || same(e[1], last));
      if (k < 0) break;
      const pair = edges.splice(k, 1)[0];
      chain.push(same(pair[0], last) ? pair[1] : pair[0]);
    }
    if (chain.length >= 4 && same(chain[0], chain[chain.length - 1]))
      output.push(chain);
  }
  return output;
}
function layer(body, project, depth) {
  const [nz, ny, nx] = body.dims,
    n = body.node;
  const path = new Path2D();
  for (let k = 0; k < nz - 1; k++)
    for (let j = 0; j < ny - 1; j++)
      for (let i = 0; i < nx - 1; i++) {
        const v = [];
        for (let z = k; z <= k + 1; z++)
          v.push(
            n(z, j, i),
            n(z, j, i + 1),
            n(z, j + 1, i + 1),
            n(z, j + 1, i),
          );
        if (!v.some((p) => p[1] < depth) || v.every((p) => p[1] < depth))
          continue;
        for (const chain of loops(v, depth)) {
          const points = chain.map(project);
          path.moveTo(...points[0]);
          for (const p of points.slice(1)) path.lineTo(...p);
          path.closePath();
        }
      }
  return path;
}
function section(fixed) {
  const { c, w, h } = prepare(el(fixed ? "fixed" : "raw")),
    t = grid(fixed, true),
    s = grid(fixed, false);
  const a = across * (s.dims[1] - 1),
    j = Math.floor(a);
  const origin = interpolate(
    s.node(s.dims[0] - 1, j, 0),
    s.node(s.dims[0] - 1, j + 1, 0),
    a - j,
  );
  const span = +el("size").value,
    scale = (w * 1000) / span;
  const ax = 0.605 * w,
    ay = 0.42 * h;
  const project = ([x, z]) => [
    ax + (x - origin[0]) * scale,
    ay - (z - origin[2]) * scale,
  ];
  const tendon = layer(t, project, origin[1]),
    support = layer(s, project, origin[1]);
  function fill(path, bg, line) {
    c.fillStyle = bg;
    c.strokeStyle = line;
    c.lineWidth = 0.85;
    c.fill(path, "evenodd");
    c.stroke(path);
  }
  fill(tendon, "#c5e1f2", "#3875a0");
  fill(support, "#f6dda4", "#9d752a");
  c.save();
  c.clip(tendon, "evenodd");
  c.fillStyle = "#d64e32";
  c.fill(support, "evenodd");
  c.restore();
  c.beginPath();
  c.arc(ax, ay, 3.7, 0, Math.PI * 2);
  c.fillStyle = "white";
  c.fill();
  c.lineWidth = 1.6;
  c.strokeStyle = ink;
  c.stroke();
  const bar = span >= 100 ? 25 : span >= 40 ? 10 : 5;
  c.fillStyle = "#ffffffed";
  c.fillRect(8, h - 35, Math.max(71, (bar * scale) / 1000 + 14), 29);
  c.fillStyle = ink;
  c.fillRect(15, h - 15, (bar * scale) / 1000, 2);
  c.fillText(bar + " µm", 15, h - 20);
  el("scale" + Number(fixed)).innerHTML =
    "<span>近位 ←　→ 遠位</span><span>Y = " +
    origin[1].toFixed(5) +
    " mm</span>";
}
const asFixed = (x, d = 3) => Number(x).toFixed(d);
function range(lo, hi, table = false) {
  if (hi <= 1) return table ? "≤ 1" : "≤ 1 nm";
  const micro = !table && lo > 100;
  const scale = micro ? 1 : 100,
    decimals = micro ? 3 : 2;
  const low = Math.floor(lo * scale) / (micro ? 1000 : scale);
  const high = Math.ceil(hi * scale) / (micro ? 1000 : scale);
  return (
    asFixed(low, decimals) +
    "〜" +
    asFixed(high, decimals) +
    (table ? "" : micro ? " µm" : " nm") +
    (lo <= 1 ? "（未確定）" : "")
  );
}
const quantities = [
  ["before_bond_min_lower_J", "bond_min_lower_J", 1, "（変形前＝1）", 3],
  ["before_hex_lower_nm", "after_hex_lower_nm", 0.001, "µm", 4],
  ["before_p2_load_N", "p2_load_N", 1000, "mN", 4],
  ["before_rim_max_shear_MPa", "rim_max_shear_MPa", 1, "MPa", 5],
  [null, "rim_moment_N_mm", -1e6, "µN·mm", 4],
  [null, "max_shift_mm", 1000, "µm", 4],
];
function linechart() {
  const { c, w, h } = prepare(el("history"));
  const k = el("quantity").selectedIndex,
    [old, current, factor, unit, digits] = quantities[k];
  const values = (key) =>
    poses.map((r) => (k === 4 ? Math.abs(r[key] * factor) : r[key] * factor));
  const a = old ? values(old) : [],
    b = values(current),
    max = Math.max(...a, ...b, 1e-10) * 1.08;
  const L = 48,
    R = w - 12,
    T = 18,
    B = h - 30;
  const X = (i) => L + (i * (R - L)) / (poses.length - 1),
    Y = (v) => B - ((B - T) * v) / max;
  graph = { L, R };
  c.fillStyle = "#edf6f5";
  c.fillRect(X(turn), T, R - X(turn), B - T);
  c.textAlign = "right";
  c.fillStyle = "#506777";
  for (let i = 0; i <= 4; i++) {
    const v = (max * i) / 4,
      y = Y(v);
    c.fillText(asFixed(v, max >= 1 ? 2 : 3), L - 6, y + 4);
    c.strokeStyle = "#d4e0e5";
    c.beginPath();
    c.moveTo(L, y);
    c.lineTo(R, y);
    c.stroke();
  }
  c.textAlign = "center";
  for (const i of [0, turn, poses.length - 1]) {
    c.textAlign = i === 0 ? "left" : i === turn ? "center" : "right";
    c.fillText(
      i === 0 ? "屈曲 0°" : i === turn ? "90°" : "伸展 0°",
      X(i),
      B + 20,
    );
  }
  c.beginPath();
  c.strokeStyle = ink;
  c.moveTo(X(selected), T - 6);
  c.lineTo(X(selected), B);
  c.stroke();
  for (const [v, color, dash] of [
    [b, wet, []],
    [a, warm, [5, 4]],
  ]) {
    if (!v.length) continue;
    c.setLineDash(dash);
    c.strokeStyle = color;
    c.lineWidth = 2;
    c.beginPath();
    v.forEach((y, i) => (i ? c.lineTo(X(i), Y(y)) : c.moveTo(X(i), Y(y))));
    c.stroke();
    c.setLineDash([]);
    c.beginPath();
    c.arc(X(selected), Y(v[selected]), 3, 0, 2 * Math.PI);
    c.fillStyle = color;
    c.fill();
  }
  el("labels").innerHTML =
    (old ? '<i style="background:' + warm + '"></i> 拘束なし（破線）' : "") +
    '<i style="background:' +
    wet +
    '"></i> 片側条件';
  el("selected").textContent =
    (old ? asFixed(a[selected], digits) + " → " : "") +
    asFixed(b[selected], digits) +
    " " +
    unit;
}
function draw() {
  if (!XYZ) return;
  const r = poses[selected];
  el("pose").textContent = r.branch + " " + r.angle_deg + "°";
  el("frame").value = selected;
  el("prev").disabled = selected === 0;
  el("next").disabled = selected === poses.length - 1;
  el("percent").textContent = asFixed(across * 100, 1) + "%";
  for (let i = 0; i < 2; i++) {
    section(!!i);
    const before = i ? "" : "before_",
      s = i ? "after_" : "before_";
    const items = [
      ["重なり", range(r[s + "hex_lower_nm"], r[s + "hex_upper_nm"])],
      ["最小 J の下限", asFixed(r[before + "bond_min_lower_J"])],
      ["中節骨との荷重", asFixed(1000 * r[before + "p2_load_N"]) + " mN"],
    ];
    el("vals" + i).innerHTML = items
      .map(([a, b]) => "<div>" + a + "<b>" + b + "</b></div>")
      .join("");
  }
  const count =
    (r.before_tendon_recovered || 0) + (r.before_support_recovered || 0);
  const proof =
    r.before_tendon_inside === null
      ? ""
      : "補正前に相手の立体内部と確認できた標本点は " + count + " 点です。";
  const kind =
    (r.angular_constraints ? "辺で " + r.angular_constraints + " か所" : "") +
    (r.active_constraints > r.angular_constraints
      ? (r.angular_constraints ? "、" : "") +
        "面で " +
        (r.active_constraints - r.angular_constraints) +
        " か所"
      : "");
  el("detail").textContent =
    proof +
    (kind
      ? kind + "に反力が生じました。"
      : "片側条件による反力はありません。") +
    " 最大節点変位は " +
    asFixed(1000 * r.max_shift_mm) +
    " µm。縁まわりのモーメントの大きさは " +
    asFixed(1e6 * Math.abs(r.rim_moment_N_mm)) +
    " µN·mm です。";
  linechart();
}
function pause() {
  clearInterval(timer);
  timer = undefined;
  el("play").textContent = "再生";
  el("play").classList.remove("active");
}
function move(n) {
  pause();
  selected = Math.max(0, Math.min(n, poses.length - 1));
  draw();
}
function setwidth(n) {
  el("across").value = n;
  across = n / 100;
  draw();
}
async function init() {
  [XYZ, delta] = await Promise.all([unpack(data.before), unpack(data.change)]);
  el("frame").max = poses.length - 1;
  el("frame").oninput = (e) => move(+e.target.value);
  el("prev").onclick = () => move(selected - 1);
  el("next").onclick = () => move(selected + 1);
  el("first").onclick = () => move(0);
  el("turn").onclick = () => move(turn);
  el("last").onclick = () => move(poses.length - 1);
  el("play").onclick = () => {
    if (timer) {
      pause();
      return;
    }
    if (selected === poses.length - 1) move(0);
    el("play").textContent = "停止";
    el("play").classList.add("active");
    timer = setInterval(() => {
      selected++;
      if (selected >= poses.length - 1) pause();
      draw();
    }, 140);
  };
  el("across").oninput = (e) => setwidth(+e.target.value);
  el("inner").onclick = () => setwidth(50);
  el("edge").onclick = () => setwidth(91.1);
  el("size").onchange = draw;
  el("quantity").onchange = linechart;
  const pick = (e) =>
    move(
      Math.round(
        ((e.offsetX - graph.L) * (poses.length - 1)) / (graph.R - graph.L),
      ),
    );
  el("history").onpointerdown = pick;
  el("history").onpointermove = (e) => {
    if (e.buttons === 1) pick(e);
  };
  el("sweep").hidden = !data.variants.length;
  for (const v of data.variants) {
    const tr = document.createElement("tr");
    for (const text of [
      v.mode === "both" ? "点のみ" : "辺と点",
      v.density,
      asFixed(v.force, 4),
      asFixed(v.torque, 4),
      range(v.lo, v.hi, true),
    ]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    const td = document.createElement("td");
    td.innerHTML = v.accepted
      ? '<span class="tag pass">通過</span>'
      : '<span class="tag reject">棄却</span>';
    td.title = v.reason;
    tr.append(td);
    el("rows").append(tr);
  }
  const count = poses.filter((r) => r.before_mutual_mm < -1e-6).length;
  el("checks").textContent =
    "屈曲と伸展を区別した " +
    poses.length +
    " 姿勢を表示しています。外表面の標本点で 1 nm を超える重なりは " +
    count +
    " 姿勢から 0 姿勢になりました。補正後の最大仕事収支誤差は、予荷重を含む全往復で " +
    asFixed(100 * poses[0].including_wall_work_fraction) +
    "% です。";
  el("conditions").textContent =
    "中央索 " +
    meta.layers +
    " 層、支持層 " +
    meta.support +
    " 層。長手を " +
    meta.length +
    " 倍に細分し、骨側と腱側で硬さを変えた感度試験です。全体モデルの収束判定は別に行います。";
  el("contents").hidden = false;
  el("loading").hidden = true;
  draw();
  window.addEventListener("resize", draw);
}
init().catch((e) => {
  el("loading").hidden = false;
  el("loading").textContent = "表示できません。" + e.message;
  console.error(e);
});
