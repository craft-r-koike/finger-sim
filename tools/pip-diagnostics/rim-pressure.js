"use strict";
const $ = (s) => document.getElementById(s);
const data = JSON.parse($("data").textContent),
  { grids, pairs } = data;
const state = { grouped: false, mean: false, pair: 0 };
const number = (v, n = 5) => v.toFixed(n).replace("-", "−");
const signed = (v) =>
  Math.abs(v) < 5e-7 ? "< 0.000001" : (v > 0 ? "+" : "") + number(v, 6);
const names = {
  width: "幅",
  length: "長手",
  tip: "付着縁",
  contact_split: "中節骨との接触部",
};
function gridText(g) {
  return (
    "幅端 " +
    g.width +
    "倍・内側 " +
    (g.interior || g.width) +
    "倍、骨接触部 " +
    (g.contact_split || 1) +
    "分割、付着縁 " +
    g.tip +
    "回半減"
  );
}
const maxPressure =
  Math.ceil(
    10 *
      Object.values(grids).reduce(
        (a, z) => z.samples.reduce((b, p) => Math.max(b, p[4]), a),
        0,
      ),
  ) / 10;
function color(n) {
  const palette = [
    [23, 104, 147],
    [25, 166, 168],
    [240, 205, 84],
    [195, 63, 30],
  ];
  const pos = Math.min(3, Math.max(0, (n / maxPressure) * 3)),
    i = Math.min(2, Math.floor(pos)),
    s = pos - i;
  return (
    "rgb(" +
    palette[i]
      .map((v, k) => Math.round(v * (1 - s) + palette[i + 1][k] * s))
      .join(",") +
    ")"
  );
}
function measure(pair, side) {
  const g = grids[side ? pair.b : pair.a];
  return [g, side && state.grouped ? pair.coarse : g];
}
const clip = (v, a, b) => Math.max(a, Math.min(b, v));
function panel(index) {
  const root = $("card").content.firstElementChild.cloneNode(true);
  $("cards").append(root);
  const find = (s) => root.querySelector("." + s);
  const plot = root.querySelector("canvas"),
    choice = find("face");
  let g,
    grid,
    hitAreas = [],
    palette;
  function paint() {
    const w = plot.clientWidth,
      h = plot.clientHeight,
      d = window.devicePixelRatio || 1;
    if (w < 100 || !g) return;
    plot.width = Math.round(w * d);
    plot.height = Math.round(h * d);
    const c = plot.getContext("2d");
    c.scale(d, d);
    const X = (x) => 45 + ((w - 57) * (x - 22.5)) / 1.1,
      Y = (y) => 22 + (h - 58) * (1 - y) * 10;
    const left = X(22.5),
      right = X(23.6),
      top = Y(1),
      bottom = Y(0.9);
    c.fillStyle = "#f2f7f8";
    c.fillRect(left, top, right - left, bottom - top);
    c.fillStyle = "#435f70";
    c.font = "12px system-ui";
    c.textAlign = "left";
    c.fillText("腱の外縁", left, 14);
    c.textAlign = "right";
    c.fillText("付着部へ →", right, 14);
    c.textBaseline = "middle";
    for (const n of [1, 0.975, 0.95, 0.925, 0.9]) {
      c.fillStyle = "#435f70";
      c.fillText(Number(n.toFixed(3)), left - 6, Y(n));
      c.fillStyle = "#dce6ea";
      c.fillRect(left, Y(n), right - left, 1);
    }
    c.textAlign = "center";
    for (let n = 0; n <= 10; n += 2) {
      const u = 22.5 + n / 10;
      if (w < 365 && n % 4 !== 0) continue;
      c.fillStyle = "#435f70";
      c.fillText(number(u, 1), X(u), bottom + 16);
      c.fillStyle = "#dce6ea";
      c.fillRect(X(u), top, 1, bottom - top);
    }
    c.save();
    c.beginPath();
    c.rect(left, top, right - left, bottom - top);
    c.clip();
    hitAreas = [];
    palette = new Map();
    for (const t of grid.tiles) {
      const [id, r0, r1, x0, x1] = t,
        b = [X(x0), Y(r1), X(x1) - X(x0), Y(r0) - Y(r1)];
      hitAreas.push([id, ...b]);
      palette.set(id, color(t[7]));
      c.lineWidth = 0.85;
      c.strokeStyle = "#869ba7";
      c.strokeRect(...b);
    }
    const list = state.mean
      ? g.samples.map((s) => {
          const item = grid.tiles.find(
            (t) => t[1] <= s[0] && s[0] <= t[2] && t[3] <= s[1] && s[1] <= t[4],
          );
          return [s, palette.get(item[0])];
        })
      : g.samples.map((s) => [s, color(s[4])]);
    for (const [s, fill] of list) {
      c.fillStyle = fill;
      c.beginPath();
      c.arc(
        X(s[1]),
        Y(s[0]),
        clip(Math.sqrt(s[2]) * 380, 0.8, 3.8),
        0,
        Math.PI * 2,
      );
      c.fill();
    }
    for (const [id, x, y, width, height] of hitAreas) {
      if (+choice.value !== id && grid.face !== id) continue;
      const base = grid.face === id;
      c.lineWidth = base ? 2 : 1.8;
      c.strokeStyle = base ? "#122c3f" : "#a42d74";
      c.setLineDash(base ? [] : [5, 3]);
      c.strokeRect(x, y, width, height);
    }
    c.restore();
    const t = grid.tiles.find((t) => t[0] === +choice.value);
    find("readout").textContent =
      "幅 " +
      number(t[1], 4) +
      " ～ " +
      number(t[2], 4) +
      "、長手 " +
      number(t[3], 4) +
      " ～ " +
      number(t[4], 4) +
      "。この面の接触面積は全体の " +
      number((100 * t[5]) / g.area, 2) +
      "%、法線荷重は " +
      number((100 * t[6]) / g.load, 2) +
      "%。";
  }
  choice.onchange = paint;
  plot.onclick = (e) => {
    const rect = plot.getBoundingClientRect(),
      x = e.clientX - rect.left,
      y = e.clientY - rect.top;
    const hit = hitAreas.find(
      ([, u, v, w, h]) => u <= x && x <= u + w && v <= y && y <= v + h,
    );
    if (hit) {
      choice.value = hit[0];
      paint();
    }
  };
  function show(p) {
    [g, grid] = measure(p, index);
    const desc = index
      ? state.grouped
        ? "細分後を元の区画に集計"
        : "細分後"
      : "細分前";
    find("label").textContent = desc;
    plot.setAttribute(
      "aria-label",
      desc + "　" + gridText(g) + "。太枠は面圧P95を担う面。",
    );
    find("p95").textContent = number(grid.p);
    find("area").textContent = number(g.area, 6);
    find("load").textContent = number(1e3 * g.load, 4);
    choice.replaceChildren();
    for (const t of [...grid.tiles].sort((a, b) => b[7] - a[7])) {
      choice.add(
        new Option(
          (t[0] === grid.face ? "P95　" : "") +
            "面 " +
            t[0] +
            "　" +
            number(t[7]) +
            " MPa",
          t[0],
        ),
      );
    }
    choice.value = grid.face;
    paint();
  }
  return { show, paint };
}
const views = [panel(0), panel(1)];
function view() {
  const p = pairs[state.pair],
    a = grids[p.a],
    b = grids[p.b];
  for (const [k, b] of Object.entries({
    native: !state.grouped,
    parent: state.grouped,
    points: !state.mean,
    faces: state.mean,
  }))
    $(k).setAttribute("aria-pressed", String(b));
  views.forEach((v) => v.show(p));
  $("modeNote").textContent =
    (state.mean
      ? "同じ面の積分点をその面の平均圧力で表示します。"
      : "点の位置は積分点、色はその点の圧力です。") +
    " 点の密度は接触面積を表しません。枠を選ぶと面ごとの荷重と面積が分かります。";
  const items = [
    ["細分前の形で再積分", "integration"],
    ["共通節点の運動", "common"],
    ["追加節点の変形", "detail"],
    ["集計する区画", "group"],
  ].map(([label, k]) => [label, p.terms[k + "_MPa"]]);
  const max = Math.max(...items.map(([, v]) => Math.abs(v)), 1e-8);
  $("terms").replaceChildren();
  for (const [label, v] of items) {
    const row = document.createElement("div");
    row.className = "term";
    row.textContent = label;
    const value = document.createElement("b");
    value.textContent = signed(v);
    row.append(value);
    const bar = document.createElement("div"),
      fill = document.createElement("span");
    bar.className = "bar";
    bar.append(fill);
    const w = (Math.abs(v) / max) * 50;
    fill.style.cssText =
      "width:" +
      w +
      "%;left:" +
      (v < 0 ? 50 - w : 50) +
      "%;background:" +
      (v < 0 ? "#006b62" : "#af4912");
    $("terms").append(row, bar);
  }
  $("total").textContent = signed(p.terms.difference_MPa);
  $("fine").textContent = number(b.p) + " MPa";
  $("coarse").textContent = number(p.coarse.p) + " MPa";
  $("explain").textContent =
    "元の区画で集計すると、細分前の解との差は " +
    signed(p.coarse.p - a.p) +
    " MPa です。";
  $("shear").textContent =
    "支持層の最大せん断応力は " +
    number(a.shear, 4) +
    " → " +
    number(b.shear, 4) +
    " MPa。体積平均は " +
    number(a.mean) +
    " → " +
    number(b.mean) +
    " MPa。";
  $("sources").textContent =
    "細分前　" +
    gridText(a) +
    "。細分後　" +
    gridText(b) +
    "。親の試行 " +
    data.checks.parent +
    "。";
}
$("pair").onchange = () => {
  state.pair = +$("pair").value;
  state.grouped = false;
  view();
};
$("native").onclick = () => {
  state.grouped = false;
  view();
};
$("parent").onclick = () => {
  state.grouped = true;
  view();
};
$("points").onclick = () => {
  state.mean = false;
  view();
};
$("faces").onclick = () => {
  state.mean = true;
  view();
};
$("download").onclick = () => {
  const p = pairs[state.pair],
    rows = [
      [
        "source_sha256",
        "side",
        "across",
        "column",
        "area_mm2",
        "normal_N",
        "pressure_MPa",
        "triangle",
        "native_face",
        "aggregate_face",
      ],
    ];
  for (const i of [0, 1]) {
    const [g, v] = measure(p, i);
    for (const s of g.samples) {
      const find = (t) =>
        t[1] <= s[0] && s[0] <= t[2] && t[3] <= s[1] && s[1] <= t[4];
      rows.push([
        i ? p.b : p.a,
        i ? "fine" : "coarse",
        ...s,
        g.tiles.find(find)[0],
        v.tiles.find(find)[0],
      ]);
    }
  }
  const a = document.createElement("a");
  a.download = "PIP-central-p2-" + p.axis + ".csv";
  a.href = URL.createObjectURL(
    new Blob([rows.map((r) => r.join(",")).join("\r\n") + "\r\n"], {
      type: "text/csv",
    }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};
for (const [k, n] of Object.entries(names)) {
  const group = document.createElement("optgroup");
  group.label = n;
  pairs.forEach((p, i) => {
    if (p.axis !== k) return;
    const a = grids[p.a],
      b = grids[p.b];
    if (
      k === "width" &&
      a.width === 1 &&
      b.width === 16 &&
      a.tip === 4 &&
      !a.contact_split
    )
      state.pair = i;
    const label =
      k === "width"
        ? "幅両端 " +
          a.width +
          "→" +
          b.width +
          " 倍、内側 " +
          (a.interior || a.width) +
          "→" +
          (b.interior || b.width) +
          " 倍、縁 " +
          a.tip +
          " 回、骨 " +
          (a.contact_split || 1) +
          "分割"
        : n +
          " " +
          (a[k] || 1) +
          "→" +
          (b[k] || 1) +
          (k === "tip" ? " 回半減" : "分割") +
          "、幅端 " +
          a.width +
          " 倍・内側 " +
          (a.interior || a.width) +
          " 倍";
    group.append(new Option(label, i));
  });
  if (group.children.length) $("pair").append(group);
}
$("pair").value = state.pair;
$("max").textContent = number(maxPressure, 1) + " MPa";
$("count").textContent =
  Object.keys(grids).length + " 条件　/　" + pairs.length + " 組の比較";
window.addEventListener("resize", () => views.forEach((v) => v.paint()));
view();
