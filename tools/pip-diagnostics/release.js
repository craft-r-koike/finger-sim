"use strict";
const $ = (id) => document.getElementById(id);
const { curves, origin, trials } = JSON.parse($("data").textContent);
const pairs = {
  fdp_a3: "FDP と A3",
  fds_radial_fdp: "橈側 FDS と FDP",
  fds_ulnar_fdp: "尺側 FDS と FDP",
  fds_p2: "FDS と中節骨",
};
const measures = {
  p95_MPa: ["面圧 P95", "MPa"],
  normal_N: ["法線荷重", "N"],
  area_mm2: ["接触面積", "mm²"],
  resultant_N: ["接触合力", "N"],
  slip_mm: ["累積滑走", "mm"],
};
const labels = {
  holding_N_mm: ["保持トルク", "N·mm"],
  external_work_N_mm: ["外力仕事", "N·mm"],
  a3_strain: ["A3 の平均ひずみ", "無次元"],
  fdp_tension_N: ["FDP の断面張力", "N"],
  fdp_fiber_strain: ["FDP の線維ひずみ", "無次元"],
  fdp_axial_MPa: ["FDP の軸応力", "MPa"],
};
const sides = ["a3_side", "inside", "fds_side"];
const names = ["A3側", "内部", "FDS側"];
const tags = [
  "すべて拘束",
  "A3側",
  "内部",
  "A3側・内部",
  "FDS側",
  "両表面",
  "内部・FDS側",
  "すべて自由",
];
const headings = [
  "幅を細分し、すべて拘束",
  ...names.map((n) => n + "を自由にする効果"),
];
const modeKey = (m) => (m < 0 ? "parent" : "release" + m);
const pretty = (n, sign = false, digits = 5) =>
  n == null
    ? "—"
    : (sign && n > 0 ? "+" : "") +
      (Math.abs(n) < 1e-13
        ? "0"
        : Math.abs(n) < 1e-4
          ? n.toExponential(2)
          : Number(n.toPrecision(digits)).toString()
      ).replaceAll("-", "−");
const delta = (a, b) => (a == null || b == null ? null : a - b);
let key = "fdp_a3_p95_MPa",
  mode = 1,
  index = 80,
  timer = null,
  peak = null;
const colors = ["#435f70", "#af4912", "#006b62"];
const element = (tag, parent, text = "", className = "") => {
  const el = document.createElement(tag);
  parent.append(el);
  el.textContent = text;
  el.className = className;
  return el;
};
function populate() {
  const add = (k, g) => {
    const option = element("option", g, labels[k][0] + "　" + labels[k][1]);
    option.value = k;
  };
  for (const [pair, label] of Object.entries(pairs)) {
    const group = element("optgroup", $("quantity"));
    group.label = label;
    for (const [type, [name, unit]] of Object.entries(measures)) {
      const k = pair + "_" + type;
      if (!curves[k]) continue;
      labels[k] = [label + "　" + name, unit];
      add(k, group);
    }
  }
  const group = element("optgroup", $("quantity"));
  group.label = "全体と組織の応答";
  for (const k of Object.keys(curves))
    if (!Object.keys(pairs).some((p) => k.startsWith(p + "_"))) add(k, group);
  $("quantity").value = key;
  names.forEach((name, j) => {
    const button = element("button", $("layers"), "", "layer");
    button.onclick = () => select(mode ^ (1 << j));
    element("span", button, name);
    const slot = element("div", button);
    slot.setAttribute("aria-hidden", "true");
    element("span", button);
  });
  const bound = trials.slice(1, -1);
  const limit = (k) =>
    pretty(Math.max(...bound.map((r) => Number(r[k]))), false, 4);
  $("proof").textContent =
    "部分または全拘束の7条件で、中点からのずれは最大 " +
    limit("tie_gap_mm") +
    " mm、拘束反力を戻した力の残差は最大 " +
    limit("full_balance_N") +
    " N。拘束による仕事の絶対値の累積は最大 " +
    limit("tie_work_N_mm") +
    " N·mm です。";
  $("source").textContent =
    "親の試行 " +
    origin.parent +
    "　区間積分 " +
    origin.order +
    " 点　XPLT SHA-256 " +
    origin.xplt;
}
function nodeLine(free) {
  let svg =
    '<svg viewBox="0 0 216 32" preserveAspectRatio="xMidYMid meet"><path d="M8 16H208" fill="none" stroke="#8197a4" stroke-width="1.5"/>';
  for (let i = 0; i < 9; i++) {
    const x = 8 + i * 25;
    svg +=
      i % 2
        ? '<circle cx="' +
          x +
          '" cy="16" r="6" stroke="' +
          (free ? "#006b62" : "#435f70") +
          '" stroke-width="2" fill="' +
          (free ? "#006b62" : "white") +
          '"/>'
        : '<rect x="' +
          (x - 5) +
          '" y="11" width="10" height="10" fill="#435f70" rx="1"/>';
  }
  return svg + "</svg>";
}
function select(m) {
  mode = m;
  update();
}
function cases(row, pressure) {
  const body = $("values");
  for (let m = -1; m < 8; m++) {
    const column = modeKey(m),
      v = row[column];
    let tr = body.children[m + 1];
    if (!tr) {
      tr = element("tr", body);
      const td = element("td", tr);
      if (m === -1) td.textContent = "元の幅";
      else {
        const btn = element("button", td, tags[m]);
        btn.onclick = () => select(m);
      }
      for (let c = 0; c < 3; c++) element("td", tr);
    }
    tr.classList.toggle("active", m === mode);
    const [head, actual, diff, face] = tr.cells;
    if (m >= 0)
      head.firstChild.setAttribute("aria-pressed", String(m === mode));
    actual.textContent = pretty(v);
    diff.textContent = m === -1 ? "基準" : pretty(delta(v, row.parent), true);
    face.hidden = !pressure;
    face.textContent = row["face_" + (m === -1 ? "parent" : m)] ?? "—";
  }
  $("face").hidden = $("faceNote").hidden = !pressure;
}
function terms(row) {
  const host = $("contributions");
  host.replaceChildren();
  const keys = ["tied_minus_parent", ...sides],
    limit = Math.max(...keys.map((k) => Math.abs(row[k] ?? 0)), 1e-30);
  keys.forEach((k, j) => {
    const box = element("div", host, "", "group"),
      line = element("div", box, "", "entry"),
      n = row[k];
    element("span", line, headings[j]);
    element("b", line, pretty(n, true));
    const span = element("span", element("div", box, "", "track"));
    const w = n == null ? 0 : (50 * Math.abs(n)) / limit;
    span.style.cssText =
      "width:" +
      w +
      "%;left:" +
      (n < 0 ? 50 - w : 50) +
      "%;background:" +
      colors[n < 0 ? 2 : 1];
    if (j)
      element(
        "small",
        box,
        n === null
          ? "比較できません"
          : pretty(row[k + "_min"], true) +
              " ～ " +
              pretty(row[k + "_max"], true),
      );
  });
  $("sum").textContent = pretty(row.total, true);
  $("missing").textContent =
    row.total == null || row.a3_side == null
      ? "非接触の条件に面圧は定義されないため、比較できない欄を空けています。"
      : "";
}
const stamp = (i) => (i <= 90 ? "屈曲 " : "伸展 ") + Math.min(i, 180 - i) + "°";
function quantity() {
  key = $("quantity").value;
  const [label, unit] = labels[key];
  $("metric").textContent = label;
  for (const id of ["unit", "unit2", "tableUnit"]) $(id).textContent = unit;
  const points = curves[key];
  peak = null;
  let den = 0,
    switched = 0;
  points.forEach((row, i) => {
    if ((row.parent == null) !== (row.release7 == null)) switched++;
    if (
      row.total != null &&
      (peak === null || Math.abs(row.total) > Math.abs(points[peak].total))
    )
      peak = i;
    den = Math.max(den, Math.abs(row.release7 ?? 0));
  });
  $("peak").disabled = peak === null;
  let comment = "元の幅とすべて自由の両方で比較できる値がありません。";
  if (peak !== null) {
    const dif = Math.abs(points[peak].total);
    comment =
      "元の幅とすべて自由の最大差は " +
      stamp(peak) +
      " で " +
      pretty(dif) +
      " " +
      unit +
      "。";
    if (den)
      comment += " 曲線差 " + pretty((100 * dif) / den, false, 4) + "%。";
  }
  if (switched) comment += " 接触有無の違いは " + switched + " 姿勢。";
  $("compare").textContent = comment;
  update();
}
function update() {
  $("angle").textContent = stamp(index);
  $("pose").value = index;
  $("pose").setAttribute("aria-valuetext", stamp(index));
  $("flip").disabled = index === 90;
  $("flip").textContent = index <= 90 ? "同じ角度の復路へ" : "同じ角度の往路へ";
  const row = curves[key][index],
    column = modeKey(mode);
  const pressure = key.endsWith("_p95_MPa"),
    value = row[column];
  Array.from($("layers").children).forEach((btn, j) => {
    const free = !!(mode & (1 << j));
    if (btn.getAttribute("aria-pressed") === String(free)) return;
    btn.setAttribute("aria-pressed", String(free));
    btn.children[1].innerHTML = nodeLine(free);
    btn.children[2].textContent = free ? "自由" : "拘束";
  });
  $("value").textContent = value === null ? "非接触" : pretty(value, false, 6);
  $("delta").textContent = pretty(delta(value, row.parent), true);
  $("selected").textContent =
    mode === 7 ? "選択もすべて自由" : mode ? tags[mode] + "が自由" : tags[mode];
  $("selected").hidden = mode === 7;
  $("context").textContent = pressure
    ? "接触面積 " +
      pretty(curves[key.replace(/p95_MPa$/, "area_mm2")][index][column]) +
      " mm²　法線荷重 " +
      pretty(curves[key.replace(/p95_MPa$/, "normal_N")][index][column]) +
      " N"
    : labels[key].join("　");
  cases(row, pressure);
  terms(row);
  plot();
}
function plot() {
  const canvas = $("plot"),
    w = canvas.clientWidth,
    h = canvas.clientHeight,
    ratio = window.devicePixelRatio || 1;
  if (w < 100 || h < 100) return;
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const c = canvas.getContext("2d");
  c.scale(ratio, ratio);
  const rows = curves[key],
    series = ["parent", "release7"];
  if (mode !== 7) series.push(modeKey(mode));
  const nums = rows
    .flatMap((row) => series.map((k) => row[k]))
    .filter((n) => n != null);
  let low = Math.min(0, ...nums),
    high = Math.max(0, ...nums);
  if (high === low) high = 1;
  const X = (j) => 56 + ((w - 70) * j) / 180,
    Y = (n) => 13 + ((h - 44) * (high - n)) / (high - low);
  const line = (a, b, d, e, color) => {
    c.beginPath();
    c.moveTo(a, b);
    c.lineTo(d, e);
    c.strokeStyle = color;
    c.stroke();
  };
  c.font = "12px system-ui";
  c.textBaseline = "middle";
  c.fillStyle = "#435f70";
  c.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const n = low + ((high - low) * i) / 4;
    line(X(0), Y(n), X(180), Y(n), "#dae5e8");
    c.fillText(pretty(n, false, 3), 50, Y(n), 47);
  }
  c.textAlign = "center";
  for (let j = 0; j <= 180; j += 45) {
    if (w < 400 && j % 90 !== 0) continue;
    line(X(j), Y(low), X(j), Y(high), j === 90 ? "#a9c4c9" : "#edf2f4");
    c.textAlign = j === 180 ? "right" : j === 0 ? "left" : "center";
    c.fillText(
      j === 0 ? "屈曲 0°" : j === 180 ? "伸展 0°" : Math.min(j, 180 - j) + "°",
      X(j),
      h - 13,
    );
  }
  series.forEach((k, i) => {
    c.strokeStyle = colors[i];
    c.lineWidth = i === 2 ? 2.25 : 1.7;
    c.lineJoin = "round";
    c.setLineDash(i === 0 ? [5, 3] : []);
    let newLine = true;
    c.beginPath();
    rows.forEach((row, j) => {
      const v = row[k];
      if (v == null) {
        newLine = true;
        return;
      }
      if (newLine) c.moveTo(X(j), Y(v));
      else c.lineTo(X(j), Y(v));
      newLine = false;
    });
    c.stroke();
    c.setLineDash([]);
    c.fillStyle = colors[i];
    rows.forEach((row, j) => {
      if (
        row[k] != null &&
        rows[j - 1]?.[k] == null &&
        rows[j + 1]?.[k] == null
      ) {
        c.beginPath();
        c.arc(X(j), Y(row[k]), 2, 0, 2 * Math.PI);
        c.fill();
      }
    });
  });
  c.lineWidth = 1;
  line(X(index), Y(low), X(index), Y(high), "#162f40");
  series.forEach((k, i) => {
    const v = rows[index][k];
    if (v == null) return;
    c.fillStyle = colors[i];
    c.strokeStyle = "white";
    c.lineWidth = 1.2;
    c.beginPath();
    c.arc(X(index), Y(v), 4, 0, 2 * Math.PI);
    c.fill();
    c.stroke();
  });
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "再生";
}
function seek(i) {
  stop();
  index = Math.min(180, Math.max(0, i));
  update();
}
function scrub(e) {
  const box = $("plot").getBoundingClientRect();
  seek(Math.round(((e.clientX - box.left - 56) / (box.width - 70)) * 180));
}
$("plot").onpointerdown = (e) => {
  if (e.button === 0) {
    e.currentTarget.setPointerCapture(e.pointerId);
    scrub(e);
  }
};
$("plot").onpointermove = (e) => {
  if (e.currentTarget.hasPointerCapture(e.pointerId)) scrub(e);
};
$("quantity").onchange = () => {
  stop();
  quantity();
};
$("peak").onclick = () => seek(peak);
$("flip").onclick = () => seek(180 - index);
$("pose").oninput = () => seek(+$("pose").value);
$("none").onclick = () => select(0);
$("all").onclick = () => select(7);
$("invert").onclick = () => select(7 - mode);
$("play").onclick = () => {
  if (timer !== null) {
    stop();
    return;
  }
  if (index >= 180) seek(0);
  $("play").textContent = "停止";
  timer = setInterval(() => {
    index++;
    update();
    if (index === 180) stop();
  }, 95);
};
$("download").onclick = () => {
  const rows = curves[key],
    keys = Object.keys(rows[0]);
  const table = [
    ["quantity", "phase", "angle_deg", ...keys],
    ...rows.map((r, i) => [
      key,
      i <= 90 ? "flexion" : "extension",
      Math.min(i, 180 - i),
      ...keys.map((k) => r[k]),
    ]),
  ];
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([table.map((r) => r.join(",")).join("\r\n") + "\r\n"], {
      type: "text/csv",
    }),
  );
  link.download = "PIP-FDP-" + key + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
window.addEventListener("resize", plot);
populate();
quantity();
