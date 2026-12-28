"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("payload").textContent);
const fields = {
  fds_radial_fdp: "橈側 FDS と FDP",
  fds_ulnar_fdp: "尺側 FDS と FDP",
  fdp_a3: "FDP と A3",
  fds_p2: "FDS と中節骨",
};
const names = [
  "共通節点の初期位置",
  "共通節点の変位",
  "追加節点の初期位置",
  "追加節点の変位",
  "法線剛性",
  "集計区画",
];
const show = (v, digits = 4, sign = false) =>
  v == null
    ? "—"
    : (sign && v >= 0.5 * 10 ** -digits ? "+" : "") +
      v
        .toFixed(digits)
        .replace(/^-0\.0+$/, (v) => v.slice(1))
        .replace("-", "−");
const fmt = (v) => show(v, 4, true);
const pose = (i) => (i <= 90 ? "屈曲 " : "伸展 ") + Math.min(i, 180 - i) + "°";
const bits = (n, len) => n.toString(2).padStart(len, "0");
const newChild = (parent, name, text = "", cls = "") => {
  const e = document.createElement(name);
  e.textContent = text;
  if (cls) e.className = cls;
  parent.append(e);
  return e;
};
let index = 41,
  mode = 60,
  timer = null,
  ordered = false;
let historyRows = [];
const rows = [],
  buttons = [],
  options = [];
data.forEach((q, i) => $("pair").add(new Option(q.name, i)));
for (const [k, v] of Object.entries(fields)) $("joint").add(new Option(v, k));
names.forEach((n, j) => {
  const label = newChild($("options"), "label");
  const el = newChild(label, "input");
  el.type = "checkbox";
  el.addEventListener("change", () => choose(mode ^ (32 >> j)));
  label.append(n);
  options.push(el);
});
for (let i = 0; i < 16; i++) {
  const tr = newChild($("lattice").tBodies[0], "tr");
  const th = newChild(tr, "th", bits(i, 4));
  th.scope = "row";
  for (let j = 0; j < 4; j++) {
    const id = i * 4 + j;
    const b = newChild(newChild(tr, "td"), "button");
    b.addEventListener("click", () => choose(id));
    buttons.push(b);
  }
  newChild(tr, "td");
  rows.push(tr);
}
function condition(k) {
  return names.filter((_, i) => k & (32 >> i)).join("・") || "すべてオフ";
}
function choose(id) {
  mode = id;
  render();
}
function stop() {
  if (timer != null) clearInterval(timer);
  timer = null;
  $("play").textContent = "再生";
}
function go(i) {
  index = Math.max(0, Math.min(180, i));
  $("time").value = index;
  render();
}
function select() {
  stop();
  const pair = data[+$("pair").value];
  historyRows = pair.curves[$("joint").value];
  $("source").textContent = pair.inputs
    .map((q, i) => (i ? "細分後　" : "細分前　") + q.key + "\n" + q.xplt)
    .join("\n");
  render();
}
function draw() {
  const c = $("plot"),
    w = c.clientWidth,
    h = c.clientHeight,
    d = window.devicePixelRatio || 1;
  if (!w || !h) return;
  c.width = Math.round(w * d);
  c.height = Math.round(h * d);
  const x = c.getContext("2d");
  x.scale(d, d);
  const left = 42,
    top = 12,
    right = w - 12,
    bottom = h - 37;
  const X = (i) => left + ((right - left) * i) / 180;
  const series = [(r) => r.a, (r) => r.b, (r) => r.v[mode]];
  const max = Math.max(...series.map((f) => Math.max(...historyRows.map(f))));
  const m = Math.max(0.1, Math.ceil(max * 10) / 10);
  const Y = (v) => bottom - ((bottom - top) * v) / m;
  x.font = "11px -apple-system, sans-serif";
  x.strokeStyle = "#dce6e8";
  x.fillStyle = "#516d79";
  x.lineWidth = 1;
  x.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const y = Y((m * i) / 4);
    x.beginPath();
    x.moveTo(left, y);
    x.lineTo(right, y);
    x.stroke();
    x.fillText(show((m * i) / 4, 2), left - 6, y + 4);
  }
  for (let i = 0; i <= 180; i += 45) {
    x.textAlign = i === 0 ? "left" : i === 180 ? "right" : "center";
    x.beginPath();
    x.moveTo(X(i), top);
    x.lineTo(X(i), bottom);
    x.stroke();
    x.fillText(
      (i === 0 ? "屈曲 " : i === 180 ? "伸展 " : "") +
        Math.min(i, 180 - i) +
        "°",
      X(i),
      h - 8,
    );
  }
  historyRows.forEach((r, i) => {
    if (r.gap.some((v) => v > r.limit)) {
      x.fillStyle = "#db8753";
      x.fillRect(X(i - 0.5), bottom + 5, (right - left) / 180 + 0.3, 5);
    }
  });
  x.strokeStyle = "#8299a3";
  x.beginPath();
  x.moveTo(X(index), top);
  x.lineTo(X(index), bottom);
  x.stroke();
  const colors = ["#a44c14", "#00685e", "#4159a6"];
  series.forEach((value, t) => {
    x.lineWidth = t < 2 ? 2 : 1.8;
    x.strokeStyle = colors[t];
    x.setLineDash(t === 2 ? [5, 4] : []);
    x.beginPath();
    let prior = false;
    historyRows.forEach((r, i) => {
      const v = value(r);
      if (v == null) {
        prior = false;
        return;
      }
      const u = X(i),
        y = Y(v);
      if (prior) x.lineTo(u, y);
      else {
        x.moveTo(u, y);
        x.lineTo(u + 0.1, y);
      }
      if (!prior && (i === 180 || value(historyRows[i + 1]) == null)) {
        x.fillStyle = colors[t];
        x.fillRect(u - 1, y - 1, 2, 2);
      }
      prior = true;
    });
    x.stroke();
    x.setLineDash([]);
    const v = value(historyRows[index]);
    if (v != null) {
      x.beginPath();
      x.fillStyle = colors[t];
      x.arc(X(index), Y(v), t === 2 ? 3 : 4, 0, Math.PI * 2);
      x.fill();
      x.strokeStyle = "white";
      x.lineWidth = 1;
      x.stroke();
    }
  });
}
function barPlot(r) {
  const a = $("bars");
  a.replaceChildren();
  const list = ordered ? r.kept : r.all;
  $("all").setAttribute("aria-pressed", !ordered);
  $("kept").setAttribute("aria-pressed", ordered);
  $("total").textContent = "";
  if (list) {
    const bound = Math.max(0.0001, ...list.flat().map(Math.abs)) * 1.04;
    const loc = (v) => 50 + (50 * v) / bound + "%";
    let line = newChild(a, "div", "", "term");
    newChild(line, "small", "要因");
    const grid = newChild(line, "span", "", "limit");
    for (const t of [-bound, 0, bound])
      newChild(grid, "span", t === 0 ? "0" : show(t, 2, true));
    newChild(line, "small", "平均");
    list.forEach(([mean, low, high], j) => {
      const row = newChild(a, "div", "", "term");
      row.title = names[j] + "　" + fmt(low) + " 〜 " + fmt(high) + " MPa";
      row.setAttribute("aria-label", row.title + "　平均 " + fmt(mean));
      newChild(row, "span", names[j]);
      const track = newChild(row, "span", "", "track"),
        bar = newChild(track, "i");
      bar.style.left = loc(low);
      bar.style.width = ((high - low) / bound) * 50 + "%";
      const dot = newChild(track, "span", "", mean < 0 ? "coarse" : "fine");
      dot.style.left = loc(mean);
      newChild(row, "b", fmt(mean), mean < 0 ? "coarse" : "fine");
    });
    const sum = list.reduce((x, t) => x + t[0], 0);
    const other = r.correction.reduce((a, b) => a + b, 0);
    $("total").textContent =
      "点は平均、線は最小〜最大。6項の和 " +
      fmt(sum) +
      " に積分・再分割・対象域の差 " +
      fmt(other) +
      " を加えると " +
      fmt(sum + other) +
      " MPa。";
  } else {
    const note = !r.all
      ? "非接触を含むため、6項の平均は算出できません。"
      : "全段階で貫入が上限内の順序がありません。";
    newChild(a, "p", note, "empty");
  }
  const n = r.gap.filter((v) => v > r.limit).length;
  $("notice").className = n ? "warn" : "";
  $("notice").textContent =
    "すべての段階で圧力を算出できた順序は " +
    r.count +
    " / 720。そのうち貫入が上限内の順序は " +
    r.safe +
    " 通り。" +
    (n ? "16形状のうち " + n + " 形状で上限を超えました。" : "");
}
function matrix(r) {
  const max = Math.max(...r.v, 0.001);
  rows.forEach((tr, i) => {
    const cell = tr.lastElementChild,
      over = r.gap[i] > r.limit;
    cell.textContent = (over ? "! " : "") + show(1000 * r.gap[i], 2);
    tr.className = over ? "warn" : "";
  });
  buttons.forEach((b, k) => {
    const q = r.v[k];
    b.textContent = show(q);
    b.setAttribute("aria-pressed", k === mode);
    b.style.background =
      q == null
        ? "#f3f5f6"
        : "rgba(20,127,123," + (0.03 + (0.24 * q) / max) + ")";
    b.title =
      condition(k) + "　" + (q == null ? "非接触" : show(q, 6) + " MPa");
    b.setAttribute("aria-label", b.title);
  });
  options.forEach((el, i) => {
    el.checked = !!(mode & (32 >> i));
  });
  const cell = $("chosen"),
    v = r.v[mode],
    gap = r.gap[mode >> 2];
  cell.replaceChildren();
  cell.className = gap > r.limit ? "warn" : "";
  newChild(cell, "strong", v == null ? "非接触" : show(v, 6) + " MPa");
  newChild(
    cell,
    "p",
    "形状と変位 " +
      bits(mode >> 2, 4) +
      "　" +
      (mode & 2 ? "細分後" : "元") +
      "の剛性　" +
      (mode & 1 ? "細区画" : "親区画"),
  );
  newChild(
    cell,
    "p",
    "貫入 " +
      show(gap * 1000, 3) +
      " µm　上限 " +
      show(r.limit * 1000, 3) +
      " µm" +
      (gap > r.limit ? "　上限超過" : ""),
  );
  const table = $("bounds").tBodies[0];
  table.replaceChildren();
  r.bounds.forEach((v, i) => {
    const tr = newChild(table, "tr");
    newChild(tr, "th", names[i]);
    v.forEach((q) => newChild(tr, "td", show(q * 1000, 3)));
  });
}
function render() {
  const r = historyRows[index];
  $("pose").textContent = pose(index);
  $("flip").disabled = index === 90;
  $("time").setAttribute("aria-valuetext", pose(index));
  $("a").textContent = show(r.a);
  $("b").textContent = show(r.b);
  $("delta").textContent = r.a == null || r.b == null ? "—" : fmt(r.b - r.a);
  const count = historyRows.filter((row) => row.all).length;
  const over = historyRows.filter((row) =>
    row.gap.some((v) => v > row.limit),
  ).length;
  $("coverage").textContent =
    "全64条件でP95を比較できるのは " +
    count +
    " / 181姿勢。" +
    (over
      ? over + " 姿勢で一部の形状が貫入上限を超えます。"
      : "全姿勢で標本の貫入は上限内です。") +
    "非接触は — と表示します。";
  barPlot(r);
  matrix(r);
  draw();
}
$("pair").onchange = $("joint").onchange = select;
$("time").oninput = () => {
  stop();
  go(+$("time").value);
};
$("peak").onclick = () => {
  stop();
  let best = -1,
    where = 0;
  historyRows.forEach((r, i) => {
    if (r.a != null && r.b != null && Math.abs(r.b - r.a) > best) {
      best = Math.abs(r.b - r.a);
      where = i;
    }
  });
  go(where);
};
$("flip").onclick = () => {
  stop();
  go(180 - index);
};
$("play").onclick = () => {
  if (timer != null) {
    stop();
    return;
  }
  if (index === 180) go(0);
  $("play").textContent = "停止";
  timer = setInterval(() => {
    go(index + 1);
    if (index >= 180) stop();
  }, 115);
};
for (const key of ["all", "kept"])
  $(key).onclick = () => {
    ordered = key === "kept";
    render();
  };
$("plot").onclick = (e) => {
  const rect = $("plot").getBoundingClientRect();
  stop();
  go(Math.round(((e.clientX - rect.left - 42) / (rect.width - 54)) * 180));
};
$("base").onclick = () => choose(0);
$("end").onclick = () => choose(63);
$("invert").onclick = () => choose(63 ^ mode);
window.addEventListener("resize", draw);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
select();
