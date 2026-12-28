"use strict";
const by = (id) => document.getElementById(id);
const axisLabel = {
  fds_w: "FDS 幅",
  fds_l: "FDS 長手",
  a3_c: "A3 周",
  a3_l: "A3 長手",
};
const pairs = {
  fds_radial_fdp: "橈側 FDS と FDP",
  fds_ulnar_fdp: "尺側 FDS と FDP",
  fds_p2: "FDS と中節骨",
  fdp_a3: "A3 と FDP",
};
const fmt = (v, n = 4) => (v == null ? "—" : v.toFixed(n));
const frac = (v, n = 2) => (v == null ? "—" : fmt(100 * v, n) + "%");
const namePose = (p) => (p[0] === "extension" ? "伸展 " : "屈曲 ") + p[1] + "°";
const tabs = [...document.querySelectorAll("[data-kind]")];
let inspectRow, inspectCol;
let seq,
  key,
  kind = "original",
  row,
  col,
  frame = 0,
  timer = null,
  setA,
  setB,
  grade,
  labels,
  dataset,
  nearest;
function select(id, options, chosen) {
  const input = by(id);
  input.replaceChildren(...options.map(([v, s]) => new Option(s, v)));
  input.value = String(chosen);
}
function stop() {
  clearInterval(timer);
  timer = null;
  by("play").textContent = "再生";
}
function datasetChanged() {
  stop();
  seq = data[+by("axis").value];
  const keys = Object.keys(seq.contacts);
  select(
    "pair",
    keys.map((k) => [k, pairs[k]]),
    keys.includes(key)
      ? key
      : keys.includes("fds_ulnar_fdp")
        ? "fds_ulnar_fdp"
        : keys[0],
  );
  select(
    "native",
    seq.ns.slice(1).map((n, j) => [j + 1, seq.ns[j] + " → " + n + " 倍"]),
    seq.ns.length - 1,
  );
  select(
    "partition",
    seq.levels
      .slice(1)
      .map((k, j) => [j + 1, seq.levels[j] + " → " + k + " 倍"]),
    seq.levels.length - 1,
  );
  by("frame").max = seq.points.length - 1;
  refresh(true);
}
function refresh(jump = false, selectedRow, selectedCol) {
  stop();
  key = by("pair").value;
  row = +by("native").value;
  col = +by("partition").value;
  inspectRow = selectedRow ?? row;
  inspectCol = selectedCol ?? col;
  dataset = seq.contacts[key];
  const fine = seq.ns[row],
    coarse = seq.ns[row - 1],
    k = seq.levels[col],
    q = seq.levels[col - 1];
  const metric = (tag) =>
    seq.grades.find(
      (r) =>
        r.kind === tag &&
        r.contact === key &&
        r.second_native === fine &&
        (tag === "original" || r.second_partition === k),
    );
  for (const b of tabs) {
    const tag = b.dataset.kind;
    const v = metric(tag);
    b.setAttribute("aria-pressed", String(tag === kind));
    b.querySelector("strong").textContent = frac(v.relative);
    b.title =
      "往復曲線の差　" +
      (v.defined ? namePose([v.branch, v.angle_deg]) : "共通接触なし");
  }
  grade = metric(kind);
  const curve = (i, j = null) =>
    dataset.values[i].map((v) => (j == null ? v[0] : (v[5][j]?.[0] ?? null)));
  switch (kind) {
    case "original":
      setA = curve(row - 1);
      setB = curve(row);
      labels = ["格子 " + coarse + " 倍", "格子 " + fine + " 倍"];
      break;
    case "motion":
      setA = curve(row - 1, col);
      setB = curve(row, col);
      labels = ["格子 " + coarse + " 倍", "格子 " + fine + " 倍"].map(
        (s) => s + "・区画 " + k + " 倍",
      );
      break;
    default:
      setA = curve(row, col - 1);
      setB = curve(row, col);
      labels = ["区画 " + q + " 倍", "区画 " + k + " 倍"].map(
        (s) => "格子 " + fine + " 倍・" + s,
      );
  }
  by("labelA").textContent = labels[0];
  by("labelB").textContent = labels[1];
  const status =
    kind === "original"
      ? grade.defined
        ? "この面圧曲線は" + (grade.original_ok ? "許容内" : "許容超過")
        : "比較なし"
      : "原因診断用";
  const peak = grade.defined
    ? namePose([grade.branch, grade.angle_deg]) +
      " で最大差 " +
      fmt(grade.max_abs, 5) +
      " MPa"
    : "共通接触なし";
  by("metric").textContent =
    status +
    "　" +
    peak +
    "。両方で接触したのは " +
    grade.common +
    " / " +
    grade.poses +
    " 姿勢、片側だけで接触したのは " +
    grade.unmatched +
    " 姿勢。";
  by("peak").disabled = !grade.defined;
  buildMatrix();
  if (jump && grade.defined) toPeak();
  else move(Math.min(frame, seq.points.length - 1));
}
function toPeak() {
  const i = seq.points.findIndex(
    (p) => p[0] === grade.branch && p[1] === grade.angle_deg,
  );
  if (i >= 0) move(i);
}
function buildMatrix() {
  const M = by("matrix");
  M.replaceChildren();
  function head(tr, text) {
    const h = document.createElement("th");
    h.textContent = text;
    tr.append(h);
  }
  const row = M.insertRow();
  head(row, "格子 ＼ 区画");
  for (const k of seq.levels) head(row, k + "倍");
  seq.ns.forEach((n, i) => {
    const r = M.insertRow();
    head(r, n + "倍");
    seq.levels.forEach((k, j) => {
      const btn = document.createElement("button");
      btn.onclick = () => {
        by("native").value = String(Math.max(i, 1));
        by("partition").value = String(Math.max(1, j));
        kind = i === 0 ? "motion" : "partition";
        if (!i && !j) kind = "original";
        refresh(false, i, j);
        by("matrix").rows[i + 1].cells[j + 1].firstChild.focus({
          preventScroll: true,
        });
      };
      r.insertCell().append(btn);
    });
  });
}
function move(value) {
  frame = +value;
  by("frame").value = frame;
  by("pose").textContent = namePose(seq.points[frame]);
  const a = setA[frame],
    b = setB[frame];
  const diff = a == null || b == null ? null : b - a;
  const display = [fmt(a), fmt(b), (diff > 0 ? "+" : "") + fmt(diff)];
  by("values")
    .querySelectorAll("strong")
    .forEach((el, i) => {
      const small = document.createElement("small");
      small.textContent = ["細分前", "細分後", "差"][i];
      el.replaceChildren(small, display[i]);
    });
  const [, p0, A, F, g, ps] = dataset.values[inspectRow][frame],
    v = ps[inspectCol];
  const ul = by("values2");
  ul.replaceChildren();
  function item(title, val) {
    const dt = document.createElement("dt"),
      dd = document.createElement("dd");
    dt.textContent = title;
    dd.textContent = val;
    ul.append(dt, dd);
  }
  item("接触面積", fmt(A, 6) + " mm²");
  item("法線荷重", fmt(F, 6) + " N");
  item("接触した区画数", v ? v[1] : "0");
  item("P95の区画が占める面積率", v ? frac(v[2]) : "—");
  item("順位の境界までの面積率", v ? frac(v[3], 3) : "—");
  item("区画平均の最大面圧", v ? fmt(v[7]) + " MPa" : "—");
  const details =
    seq.ns[inspectRow] + "倍の格子・" + seq.levels[inspectCol] + "倍の区画で";
  by("notes").textContent =
    (v
      ? details +
        "P95は " +
        fmt(v[0]) +
        " MPa。順位面は" +
        (v[5] + 1) +
        "行 " +
        (v[6] + 1) +
        "列目。"
      : details + "接触なし。") +
    (g > 1 ? " 積分点の貫入が上限を超えています。" : "");
  const max = Math.max(
    0,
    ...dataset.values.flatMap((a) => a[frame][5].map((v) => v?.[0] ?? 0)),
  );
  dataset.values.forEach((a, i) => {
    a[frame][5].forEach((v, j) => {
      const btn = by("matrix").rows[i + 1].cells[j + 1].firstChild;
      btn.title = "格子 " + seq.ns[i] + "倍・区画 " + seq.levels[j] + "倍";
      btn.textContent = v ? fmt(v[0]) : "—";
      btn.style.background = v
        ? "hsl(173 45% " + (97 - 30 * (v[0] / (max || 1))) + "%)"
        : "#f4f6f7";
      btn.setAttribute(
        "aria-label",
        btn.title + "　" + (v ? fmt(v[0]) + " MPa" : "接触なし"),
      );
      btn.setAttribute(
        "aria-pressed",
        String(i === inspectRow && j === inspectCol),
      );
    });
  });
  const saved = dataset.values[inspectRow][frame][0];
  by("regrade").textContent =
    "格子 " +
    seq.ns[inspectRow] +
    "倍で元の区画に戻したP95　" +
    fmt(p0, 7) +
    " MPa　／　元の解 " +
    fmt(saved, 7) +
    " MPa。再積分は各親面を " +
    seq.levels.at(-1) +
    " 等分し、区間 " +
    seq.order +
    " 点で計算。濃い色ほどこの姿勢での面圧が高い区画設定です。";
  plot();
}
function plot() {
  const el = by("plot"),
    w = el.clientWidth,
    h = el.clientHeight;
  if (w < 80 || h < 60) return;
  const d = window.devicePixelRatio || 1;
  el.width = w * d;
  el.height = h * d;
  const c = el.getContext("2d");
  c.scale(d, d);
  const peak = Math.max(...setA, ...setB, 1e-3) * 1.06;
  const left = 40,
    right = w - 12,
    bottom = h - 26,
    top = 10;
  const x = (i) => left + (i * (right - left)) / (seq.points.length - 1),
    y = (v) => bottom - (v * (bottom - top)) / peak;
  nearest = (a) =>
    Math.max(
      0,
      Math.min(
        seq.points.length - 1,
        Math.round(((a - left) * (seq.points.length - 1)) / (right - left)),
      ),
    );
  const line = (a, b, u, v, color) => {
    c.beginPath();
    c.lineWidth = 1;
    c.strokeStyle = color;
    c.moveTo(a, b);
    c.lineTo(u, v);
    c.stroke();
  };
  c.fillStyle = "#4a6678";
  c.font = "12px system-ui";
  c.textAlign = "right";
  for (let j = 0; j <= 4; j++) {
    const val = (j * peak) / 4;
    line(left, y(val), right, y(val), "#dae3e4");
    c.fillText(fmt(val, 2), left - 6, y(val) + 4);
  }
  for (let i = 0; i < 5; i++) {
    const pos = Math.round(((seq.points.length - 1) * i) / 4);
    c.textAlign = !i ? "left" : i === 4 ? "right" : "center";
    c.fillText(["屈曲 0°", "45°", "90°", "45°", "伸展 0°"][i], x(pos), h - 5);
  }
  line(x(frame), top, x(frame), bottom, "#486372");
  [setB, setA].forEach((values, k) => {
    c.beginPath();
    c.setLineDash(k ? [6, 4] : []);
    c.strokeStyle = k ? "#105c93" : "#a64015";
    c.lineWidth = k ? 2 : 2.4;
    let connected = false;
    values.forEach((v, i) => {
      if (v == null) {
        connected = false;
        return;
      }
      if (connected) c.lineTo(x(i), y(v));
      else c.moveTo(x(i), y(v));
      connected = true;
    });
    c.stroke();
    c.setLineDash([]);
    if (values[frame] != null) {
      c.beginPath();
      c.fillStyle = c.strokeStyle;
      c.arc(x(frame), y(values[frame]), k ? 3 : 5, 0, 2 * Math.PI);
      c.fill();
    }
  });
}
select(
  "axis",
  data.map((s, i) => [
    i,
    axisLabel[s.axis] + (s.spacing === "edge3" ? "・両縁の三次分割" : s.spacing === "registered" ? "・外縁を細分し CT に登録" : s.spacing === "dyadic" ? "・外縁の二倍刻み" : "・等間隔"),
  ]),
  0,
);
by("axis").onchange = datasetChanged;
by("pair").onchange = () => refresh(true);
by("native").onchange = by("partition").onchange = () => refresh();
tabs.forEach(
  (b) =>
    (b.onclick = () => {
      kind = b.dataset.kind;
      refresh(true);
    }),
);
by("frame").oninput = (e) => {
  stop();
  move(e.target.value);
};
by("peak").onclick = () => {
  stop();
  toPeak();
};
by("play").onclick = () => {
  if (timer) {
    stop();
    return;
  }
  by("play").textContent = "停止";
  timer = setInterval(() => move((frame + 1) % seq.points.length), 110);
};
by("flip").onclick = () => {
  stop();
  move(seq.points.length - 1 - frame);
};
by("plot").onclick = (e) => {
  stop();
  move(nearest(e.offsetX));
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
datasetChanged();
new ResizeObserver(plot).observe(by("plot").parentElement);
