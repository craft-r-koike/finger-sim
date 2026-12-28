"use strict";
const $ = (name) => document.getElementById(name);
const data = JSON.parse($("data").textContent);
const titles = {
  cycle: "屈曲と伸展",
  relax: "伸筋を弱く維持",
  unloaded: "無荷重",
  custom: "指定した荷重履歴",
};
const descriptions = {
  extension: "伸筋だけを引いて荷重を保ち、除荷しています。負の角度が過伸展です。",
  cycle: "屈筋側を引いた後、屈筋の荷重を緩めながら伸筋側の荷重を増やします。",
  relax: "屈筋側は同じ履歴で緩め、伸筋側の荷重を初期の弱い値に保ちます。",
  unloaded: "どの腱にも引張力を与えない条件です。",
  custom: "CSV の荷重履歴を与えた試験です。",
};
const colors = { fdp: "#ff9466", fds: "#efc765", dorsal: "#54ddce", a3: "#c4a3fe" };
const passive = {
  volar_plate: "掌側板",
  collateral_radial: "橈側側副靱帯",
  collateral_ulnar: "尺側側副靱帯",
};
Object.assign(colors, { volar_plate: "#61b6ff", collateral_radial: "#ff8bba", collateral_ulnar: "#fabc72" });
const supportLabels = {
  all: "掌側板＋側副靱帯",
  plate: "掌側板のみ",
  collaterals: "側副靱帯のみ",
  none: "両方なし",
};
const angleColors = ["#7ce2ff", "#c5a1f8", "#ff8bba", "#ffb475"];
const forces = [
  ["FDP", "fdp_input_N", colors.fdp],
  ["FDS 各束", "fds_each_input_N", colors.fds],
  ["伸筋", "extensor_input_N", colors.dorsal],
];
const readings = [
  ["深指屈筋腱の断面張力", "fdp_tension_N", "N"],
  ["浅指屈筋腱・橈側", "fds_radial_tension_N", "N"],
  ["浅指屈筋腱・尺側", "fds_ulnar_tension_N", "N"],
  ["中央索の断面張力", "central_tension_N", "N"],
  ["A3 の伸び", "a3_extension_mm", "mm"],
  ["FDP と A3 の法線荷重", "fdp_a3_normal_N", "N"],
  ...Object.entries(passive).map(([k, label]) => [
    label + "・遠位端の最大線維伸長比",
    k + "_max_stretch",
    "倍",
  ]),
];
const { trials } = data;
const extensionTest = trials[0].variant === "extension";
const stiffnessTest = extensionTest && trials.length === 3;
const trialKey = (t) =>
  stiffnessTest ? ["base", "half", "stiff"][trials.indexOf(t)] : extensionTest ? t.supports : t.variant;
const trialName = (t) =>
  stiffnessTest
    ? ["基準", "伸筋荷重 ½", "線維剛性 2 倍"][trials.indexOf(t)]
    : extensionTest
      ? supportLabels[t.supports]
      : titles[t.variant];
let focusMode = false;
let active = trials[0],
  index = 0,
  playing = false,
  request = 0,
  last = 0,
  clock = 0,
  overview = true;
const scene = new ModelScene($("model"), $("labels"), draw);
const time = () => active.times[index];
const endTime = () => active.times.at(-1);
const ms = (t) => +(t * 1000).toFixed(2);
const deg = (a) => a.toFixed(2) + "°";
const peak = (t) => t.series.angle_deg.indexOf((extensionTest ? Math.min : Math.max)(...t.series.angle_deg));
function nearest(t, seconds) {
  const k = t.times.findIndex((s) => s >= seconds);
  if (k < 0) return t.times.length - 1;
  return k > 0 && seconds - t.times[k - 1] < t.times[k] - seconds ? k - 1 : k;
}

async function unpack(m, count) {
  const n = m.shape[1] * m.shape[2] * 6;
  const bytes = Uint8Array.from(atob(m.data), (c) => c.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  const delta = new Int16Array(await new Response(stream).arrayBuffer());
  if (delta.length !== count * n) throw Error("保存姿勢の数が一致しません");
  m.xyz = new Float32Array(delta.length);
  for (let i = 0; i < delta.length; ++i) {
    if (i >= n) delta[i] += delta[i - n];
    m.xyz[i] = delta[i] / data.resolution;
  }
  m.f = topology(m.shape[1], m.shape[2]).f;
  delete m.data;
}

function draw() {
  const angle = active.series.angle_deg[index];
  const items = data.bones.map((b) => ({
    v: b.name === "p2" ? rotated(b.v, angle) : b.v,
    f: b.f,
    color: palette[b.name],
  }));
  for (const [name, m] of Object.entries(active.mesh)) {
    const group = name.startsWith("fds_") ? "fds" : name in colors ? name : "dorsal";
    if (!$(group).checked || !m.xyz) continue;
    const width = m.shape[1] * m.shape[2] * 6;
    const color = name.startsWith("retinaculum") || name === "triangle" ? "#87baba" : colors[group];
    items.push({ v: m.xyz.subarray(index * width, (index + 1) * width), f: m.f, color });
  }
  scene.render(items, angle, false, false, focusMode ? [1, 0, -1] : [-4.8, 0, -1.2]);
  const g = $("labels").getContext("2d");
  const [x, y] = scene.project(0, 0, 0);
  g.save();
  g.strokeStyle = "#edf8ff";
  g.lineWidth = 1.5;
  g.fillStyle = "#102431";
  g.beginPath();
  g.arc(x, y, 4, 0, Math.PI * 2);
  g.fill();
  g.stroke();
  if (Math.abs(scene.pitch) < 0.8 && Math.abs(scene.yaw) < 0.7) {
    g.setLineDash([4, 4]);
    for (const a of [0, angle]) {
      const [toX, toY] = scene.project(...rotatePoint(28, 0, 0, a));
      g.beginPath();
      g.moveTo(x + 5, y);
      g.lineTo(toX, toY);
      g.stroke();
    }
  }
  g.restore();
  // 近位端への入力。伸筋側は共通把持部の合計を中央索の近位端に表示。
  for (const [name, group, key] of [
    ["central", "dorsal", "extensor_input_N"],
    ["fdp", "fdp", "fdp_input_N"],
    ["fds_radial", "fds", "fds_each_input_N"],
    ["fds_ulnar", "fds", "fds_each_input_N"],
  ]) {
    if (!$(group).checked || !active.mesh[name].xyz) continue;
    const m = active.mesh[name],
      [, rows, cols] = m.shape;
    const base = (index * 2 * rows + Math.floor(rows / 2)) * cols * 3;
    const p = [0, 1, 2].map((j) => (m.xyz[base + j] + m.xyz[base + j + rows * cols * 3]) / 2);
    const start = scene.project(...p);
    p[0] -= (11 * active.series[key][index]) / maxN;
    const dest = scene.project(...p);
    const dx = dest[0] - start[0],
      dy = dest[1] - start[1],
      length = Math.hypot(dx, dy);
    if (length < 4) continue;
    g.save();
    g.translate(start[0], start[1]);
    g.rotate(Math.atan2(dy, dx));
    g.fillStyle = g.strokeStyle = colors[group];
    g.lineWidth = 2.5;
    const head = Math.min(8, length * 0.55);
    g.beginPath();
    g.moveTo(0, 0);
    g.lineTo(length - head + 1, 0);
    g.stroke();
    g.beginPath();
    g.moveTo(length, 0);
    g.lineTo(length - head, -head / 2);
    g.lineTo(length - head, head / 2);
    g.fill();
    g.restore();
  }
}

const legs = ["solid", "dashed", "dotted", "dashed"];
function legend(id, lines) {
  const parent = $(id);
  parent.replaceChildren();
  for (const [j, line] of lines.entries()) {
    const span = document.createElement("span");
    const i = document.createElement("i");
    i.style.borderColor = line.color;
    i.style.borderTopStyle = legs[j];
    const b = document.createElement("b");
    b.textContent = line.format(line.v[nearest(line.trial, time())]);
    span.append(i, line.name, b);
    parent.append(span);
  }
}
function plot(id, lines, range) {
  const { g, w, h } = canvas2d($(id));
  const [min, max] = range;
  const W = w - 54,
    H = h - 36;
  const X = (s) => 34 + (W * s) / endTime();
  const Y = (v) => 12 + (H * (max - v)) / (max - min);
  g.font = "11px Segoe UI, sans-serif";
  g.fillStyle = "#a2bbc8";
  g.textAlign = "right";
  for (let j = 0; j <= 4; ++j) {
    const v = min + ((max - min) * j) / 4,
      y = Y(v);
    g.strokeStyle = "#304452";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(34, y);
    g.lineTo(w - 20, y);
    g.stroke();
    g.fillText(+v.toFixed(3), 29, y + 3);
  }
  g.textAlign = "center";
  for (let j = 0; j <= 4; ++j) {
    const t = (endTime() * j) / 4;
    g.fillText(ms(t) + (j === 4 ? " ms" : ""), X(t), h - 6);
  }
  function trace(l, j) {
    g.strokeStyle = l.color;
    g.lineWidth = l.trial === active ? 2.5 : 1.6;
    g.setLineDash([[], [7, 4], [2, 3], [10, 3, 2, 3]][j]);
    g.beginPath();
    for (let i = 0; i < l.v.length; ++i) g.lineTo(X(l.trial.times[i]), Y(l.v[i]));
    g.stroke();
  }
  lines.forEach((l, j) => {
    if (l.trial !== active) trace(l, j);
  });
  lines.forEach((l, j) => {
    if (l.trial === active) trace(l, j);
  });
  g.setLineDash([]);
  g.lineWidth = 1;
  g.strokeStyle = "#ccdee5aa";
  g.beginPath();
  g.moveTo(X(time()), 6);
  g.lineTo(X(time()), h - 22);
  g.stroke();
  for (const l of lines) {
    const i = nearest(l.trial, time());
    g.fillStyle = l.color;
    g.strokeStyle = "#081824";
    g.beginPath();
    g.arc(X(l.trial.times[i]), Y(l.v[i]), 4, 0, Math.PI * 2);
    g.fill();
    g.stroke();
  }
}
const angles = trials.map((t, i) => ({
  name: trialName(t),
  color: angleColors[i],
  trial: t,
  v: t.series.angle_deg,
  format: deg,
}));
const all = angles.flatMap((l) => l.v);
const angleRange = [
  Math.min(0, 5 * Math.floor(Math.min(...all) / 5)),
  Math.max(extensionTest ? 0 : 5, 5 * Math.ceil(Math.max(...all) / 5)),
];
if (angleRange[1] === angleRange[0]) angleRange[1] = 5;
const maxN = Math.max(...trials.flatMap((t) => forces.flatMap((f) => t.series[f[1]])));
const loadRange = [0, Math.max(0.2, Math.ceil(maxN * 5) * 0.2)];
function update() {
  const loads = forces.map(([name, key, color]) => ({
    name,
    color,
    trial: active,
    v: active.series[key],
    format: (v) => v.toFixed(3),
  }));
  $("scrub").value = index;
  $("time").value = ms(time()) + " ms";
  $("angle").textContent = deg(active.series.angle_deg[index]);
  $("angleLabel").textContent = active.series.angle_deg[index] < -0.001 ? "過伸展" : "屈曲角";
  legend("forceKeys", loads);
  legend("angleKeys", angles);
  plot("anglePlot", angles, angleRange);
  plot("forcePlot", loads, loadRange);
  for (const [, key, unit] of readings)
    $(key).textContent = active.series[key] ? active.series[key][index].toFixed(4) + " " + unit : "—";
  for (const key of [...Object.keys(passive), "passive"]) {
    const m = active.series[key + "_moment_N_mm"]?.[index];
    $(key + "Value").textContent = m == null ? "—" : (Math.abs(m) < 0.0005 ? 0 : m).toFixed(3);
  }
  draw();
}
function pause() {
  playing = false;
  cancelAnimationFrame(request);
  $("play").textContent = "再生";
}
function seek(i) {
  pause();
  overview = false;
  index = i;
  update();
}
function advance(now) {
  clock += ((now - last) / 1000) * Number($("speed").value);
  last = now;
  const next = nearest(active, clock);
  if (next !== index) {
    index = next;
    update();
  }
  if (clock >= endTime()) pause();
  else request = requestAnimationFrame(advance);
}
function choose(trial, i) {
  active = trial;
  for (const b of $("cases").children)
    b.setAttribute("aria-pressed", String(b.dataset.id === trialKey(trial)));
  for (const key of Object.keys(passive)) {
    const control = $(key);
    if (!control.disabled) control.dataset.visible = String(control.checked);
    control.disabled = !(key in trial.mesh);
    control.checked = !control.disabled && control.dataset.visible !== "false";
  }
  $("scales").textContent = "掌側板 " + trial.plateScale + " 倍、側副靱帯 " + trial.collateralScale + " 倍";
  $("description").textContent =
    descriptions[trial.variant] +
    " 支持条件は「" +
    supportLabels[trial.supports] +
    "」。角度は実変位から算出。ドラッグで回転、ホイールで拡大できます。";
  $("damping").textContent = trial.damping;
  $("peakValue").textContent = deg(trial.series.angle_deg[peak(trial)]);
  $("peakLabel").textContent = extensionTest ? "最大伸展" : "最大屈曲";
  $("endValue").textContent = deg(trial.series.angle_deg.at(-1));
  $("scrub").max = trial.times.length - 1;
  seek(i);
}
function view(kind) {
  scene.view(kind);
  if (focusMode) scene.zoom = 1.85;
  for (const b of document.querySelectorAll("[data-view]"))
    b.setAttribute("aria-pressed", String(b.dataset.view === kind));
  draw();
}
async function start() {
  for (const b of data.bones) {
    b.v = new Float32Array(b.v);
    b.f = new Uint32Array(b.f);
  }
  await Promise.all(trials.flatMap((t) => Object.values(t.mesh).map((m) => unpack(m, t.times.length))));
  for (const t of trials) {
    const b = document.createElement("button");
    b.dataset.id = trialKey(t);
    b.textContent = trialName(t);
    b.onclick = () => choose(t, nearest(t, time()));
    $("cases").append(b);
  }
  if (extensionTest) document.querySelector("h1").textContent = "PIP 過伸展と支持組織の働き";
  if (stiffnessTest) document.querySelector("h1").textContent = "PIP 過伸展と荷重・剛性の関係";
  for (const [key, label] of Object.entries({ ...passive, passive: "合計" })) {
    const item = document.createElement("div"),
      dot = document.createElement("i"),
      val = document.createElement("strong");
    val.id = key + "Value";
    dot.style.background = colors[key] || "#edf6f9";
    item.append(dot, label, val);
    $("moments").append(item);
  }
  for (const [label, key] of readings) {
    const dt = document.createElement("dt"),
      dd = document.createElement("dd");
    dt.textContent = label;
    dd.id = key;
    $("values").append(dt, dd);
  }
  $("scrub").oninput = () => seek(Number($("scrub").value));
  $("peak").onclick = () => seek(peak(active));
  $("end").onclick = () => seek(active.times.length - 1);
  $("reset").onclick = () => seek(0);
  $("play").onclick = () => {
    if (playing) return pause();
    if (overview || index === active.times.length - 1) seek(0);
    clock = time();
    last = performance.now();
    playing = true;
    $("play").textContent = "停止";
    request = requestAnimationFrame(advance);
  };
  for (const b of document.querySelectorAll("[data-view]")) b.onclick = () => view(b.dataset.view);
  let visible = [];
  const tissues = [$("dorsal"), $("fdp"), $("fds"), $("a3")];
  $("focus").onclick = () => {
    focusMode = !focusMode;
    if (focusMode) visible = tissues.map((el) => el.checked);
    tissues.forEach((el, i) => {
      el.checked = focusMode ? false : visible[i];
    });
    $("focus").setAttribute("aria-pressed", String(focusMode));
    $("focus").textContent = focusMode ? "全体に戻る" : "支持部を拡大";
    view(focusMode ? "zoom" : "side");
  };
  for (const b of document.querySelectorAll(".legend input")) b.onchange = draw;
  for (const cv of document.querySelectorAll(".plot")) {
    const move = (e) => {
      const u = (e.clientX - cv.getBoundingClientRect().left - 34) / (cv.clientWidth - 54);
      seek(nearest(active, u * endTime()));
    };
    cv.onpointerdown = (e) => {
      cv.setPointerCapture(e.pointerId);
      move(e);
    };
    cv.onpointermove = (e) => {
      if (cv.hasPointerCapture(e.pointerId)) move(e);
    };
  }
  view("side");
  choose(active, peak(active));
  overview = true;
  $("play").disabled = false;
  new ResizeObserver(update).observe(document.querySelector(".layout"));
}
start().catch((e) => {
  $("error").hidden = false;
  $("error").textContent = "再生データを開けません。" + e.message;
});
