"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const colors = ["#006d64", "#ac4c22"];
const palette = [
  "224272",
  "1a7c98",
  "40b4a6",
  "f4cf74",
  "e8753c",
  "972c4d",
].map((h) => h.match(/../g).map((v) => parseInt(v, 16)));
const ramp = Array.from({ length: 256 }, (_, j) => {
  const v = (j / 255) * (palette.length - 1),
    i = Math.min(Math.floor(v), palette.length - 2);
  return (
    "rgb(" +
    palette[i]
      .map((k, n) => Math.round(k + (v - i) * (palette[i + 1][n] - k)))
      .join(",") +
    ")"
  );
});
let group,
  index = 0,
  selected = null,
  timer = null,
  fit = true,
  horizontal = 0,
  vertical = 0,
  zoom = 1,
  scheduled = false;
let unpaired = [],
  names = [],
  drag = null,
  ceiling;
const maps = [[], []];
const fmt = (v, n = 4) => (Number.isFinite(v) ? v.toFixed(n) : "—");
const sign = (v, n = 4) =>
  Number.isFinite(v)
    ? (v > 0 ? "+" : v < 0 ? "−" : "") + fmt(Math.abs(v), n)
    : "—";
const point = () => group.series[index],
  shapes = (i) => group.frames.map((f) => f[i]);
const rank = (s, i) => group.frames[s][i].p;
const clamp = (a, l, u) => Math.min(u, Math.max(l, a));
const small = (v, n) =>
  v > 0 && v < 10 ** -n ? v.toExponential(2) : fmt(v, n);
const mm = (v) => (v == null ? "—" : fmt(v, 5) + " mm");
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    d = Math.min(2, window.devicePixelRatio || 1);
  el.width = w * d;
  el.height = h * d;
  const ctx = el.getContext("2d");
  ctx.scale(d, d);
  return { ctx, w, h };
}
function plot() {
  const { ctx: c, w, h } = canvas("plot"),
    last = group.series.length - 1;
  const left = 38,
    right = w - 9,
    low = h - 9,
    high = 14;
  const x = (i) => left + ((right - left) * i) / last,
    y = (v) => low - ((low - high) * v) / ceiling;
  c.font = "12px system-ui";
  c.fillStyle = "#526669";
  c.textAlign = "right";
  c.textBaseline = "middle";
  for (let i = 0; i < 5; i++) {
    const z = (ceiling * i) / 4;
    c.fillText(fmt(z, 2), left - 6, y(z));
    c.strokeStyle = "#d5e0dd";
    c.beginPath();
    c.moveTo(left, y(z));
    c.lineTo(right, y(z));
    c.stroke();
  }
  const top = group.series.findIndex((v) => v.angle === 90);
  c.setLineDash([4, 3]);
  c.beginPath();
  c.moveTo(x(top), high);
  c.lineTo(x(top), low);
  c.stroke();
  c.setLineDash([]);
  for (let s = 0; s < 2; s++) {
    c.lineWidth = 2;
    c.strokeStyle = colors[s];
    c.beginPath();
    let start = true;
    group.frames[s].forEach(({ p }, i) => {
      if (!p.length) {
        start = true;
        return;
      }
      if (start) c.moveTo(x(i), y(p[1]));
      else c.lineTo(x(i), y(p[1]));
      start = false;
    });
    c.stroke();
  }
  c.strokeStyle = "#1d3135";
  c.lineWidth = 1.2;
  c.beginPath();
  c.moveTo(x(index), high);
  c.lineTo(x(index), low);
  c.stroke();
  for (let s = 0; s < 2; s++) {
    const r = rank(s, index);
    if (r.length) {
      c.fillStyle = colors[s];
      c.strokeStyle = "#fff";
      c.beginPath();
      c.arc(x(index), y(r[1]), 4.5, 0, 2 * Math.PI);
      c.fill();
      c.stroke();
    }
  }
}
function paper() {
  const r = point(),
    q = r.base,
    v = r.fine;
  const frames = shapes(index);
  $("phase").textContent =
    (r.phase === "extension" ? "伸展 " : "屈曲 ") + r.angle + "°";
  $("range").value = index;
  $("range").setAttribute("aria-valuetext", $("phase").textContent);
  const d = frames[1].p[1] - frames[0].p[1],
    ok = Number.isFinite(d);
  $("diff").textContent = ok ? sign(d) + " MPa" : "比較なし";
  const scale = Math.max(...q.terms.map(Math.abs), 1e-10);
  $("bar").innerHTML = q.terms
    .map((v, i) => {
      const part = (50 * Math.abs(v)) / scale;
      return (
        '<div class="entry"><span>' +
        names[i] +
        "</span><b>" +
        sign(v) +
        '</b></div><div class="track"><i style="left:' +
        (v < 0 ? 50 - part : 50) +
        "%;width:" +
        part +
        "%;background:" +
        colors[+(v > 0)] +
        '"></i></div>'
      );
    })
    .join("");
  let msg = ok
    ? (Math.abs(d) > group.threshold
        ? "この姿勢の差は許容値を超えます。"
        : "この姿勢の差は許容内です。") +
      "許容値 " +
      fmt(group.threshold) +
      " MPa。"
    : frames.some((z) => z.p.length)
      ? "片方だけが接触しています。"
      : "どちらも接触していません。";
  if (ok && !q.terms.length)
    msg += " 組合せに非接触があり、三項への分解はできません。";
  if (q.terms.length && q.within < 6)
    msg += " 一部の順序で積分点の貫入が上限を超えます。";
  $("message").textContent = msg;
  const row = (label, p, a, b) =>
    "<tr><th>" +
    label +
    "</th><td>" +
    sign(p, 6) +
    "</td><td>" +
    sign(a, 6) +
    "</td><td>" +
    (b ? sign(b[0], 6) + " ～ " + sign(b[1], 6) : "—") +
    "</td></tr>";
  $("detail").innerHTML =
    names
      .map((label, i) => row(label, q.terms[i], v.terms[i], q.limits[i]))
      .join("") +
    row("再積分での差", q.change, v.change) +
    row("係数（両面を同時に交換）", q.two[0], v.two[0]) +
    row("両面の変形", q.two[1], v.two[1]);
  $("check").textContent =
    "単位は MPa。6 順序のうち、全ての途中経過で接触し、積分点の貫入が上限内の順序は 4 点で " +
    q.within +
    "、8 点で " +
    v.within +
    "。全組合せでの最大貫入は順に " +
    mm(q.gap) +
    "、" +
    mm(v.gap) +
    "（上限 " +
    mm(group.limit) +
    "）。";
  frames.forEach(({ p }, s) => {
    $("p" + s).textContent = p.length ? "P95　" + fmt(p[1]) + " MPa" : "非接触";
    $("raw" + s).textContent = p.length
      ? "面 " +
        p[0] +
        "　全接触面の合計 " +
        small(p[2], 4) +
        " N　" +
        small(p[3], 4) +
        " mm²"
      : "面圧は未定義";
  });
  readFace();
  redraw();
}
function readFace() {
  $("follow").disabled = selected === null;
  $("face").textContent =
    selected === null
      ? "白枠の位置は姿勢ごとに変わります。"
      : "面 " +
        group.ids[selected] +
        "　" +
        shapes(index)
          .map(({ active }, s) => {
            const a = active.find((r) => r[0] === selected);
            return (
              (s ? "2 倍 " : "公称 ") +
              (a
                ? fmt(a[2] / a[1]) +
                  " MPa（" +
                  small(a[2], 6) +
                  " N / " +
                  small(a[1], 6) +
                  " mm²）"
                : "非接触")
            );
          })
          .join("　");
}
const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((v, x, i) => v + x * b[i], 0);
const cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const unit = (a) => {
  const l = Math.hypot(...a);
  return a.map((v) => v / l);
};
const faceAt = (j, points) => group.cells[j].map((k) => points[k]);
function model() {
  const frames = shapes(index),
    points = frames.map(({ xyz }) =>
      Array.from({ length: xyz.length / 3 }, (_, i) =>
        xyz.slice(3 * i, 3 * i + 3).map((x) => x / 1e6),
      ),
    );
  const targets = frames
    .map(({ p }) => group.ids.indexOf(p[0]))
    .filter((i) => i >= 0);
  if (selected !== null) targets.unshift(selected);
  const aim = targets[0] ?? group.ids.indexOf(rank(0, group.peak)[0]);
  const [a, b, , d] = faceAt(aim, points[0]);
  const u = unit(sub(b, a)),
    z = unit(cross(u, sub(d, a))),
    v = cross(z, u);
  const ca = Math.cos(horizontal),
    sa = Math.sin(horizontal),
    ct = Math.cos(vertical),
    st = Math.sin(vertical);
  const raw = points.map((pts) =>
    pts.map((p) => {
      const q = sub(p, a),
        x = dot(q, u),
        y = dot(q, v),
        h = dot(q, z),
        t = h * ca - x * sa;
      return [x * ca + h * sa, y * ct - t * st, y * st + t * ct];
    }),
  );
  const close = fit && targets.length;
  const focus = close
    ? raw.flatMap((points) => targets.flatMap((j) => faceAt(j, points)))
    : raw.flat();
  const span = [0, 1].map((i) => {
    const values = focus.map((p) => p[i]),
      l = Math.min(...values),
      h = Math.max(...values);
    return [(l + h) / 2, h - l];
  });
  const margin = close
    ? Math.max(0.35, Math.hypot(...sub(b, a)), Math.hypot(...sub(d, a))) * 1.8
    : 0;
  const screens = ["m0", "m1"].map(canvas);
  const k =
    Math.min(
      ...screens.flatMap(({ w, h }) => [
        w / (span[0][1] + 2 * margin),
        h / (span[1][1] + 2 * margin),
      ]),
    ) *
    0.86 *
    zoom;
  screens.forEach(({ ctx: c, w, h }, s) => {
    const projected = raw[s].map((q) => [
      (q[0] - span[0][0]) * k + w / 2,
      (span[1][0] - q[1]) * k + h / 2,
      q[2],
    ]);
    const press = new Map(
      frames[s].active.map(([j, area, load]) => [j, load / area]),
    );
    const white = group.ids.indexOf(frames[s].p[0]);
    maps[s] = [];
    const shapes = [];
    for (let j = 0; j < group.cells.length; j++) {
      const p = faceAt(j, projected);
      if (
        p.every((t) => t[0] < -5) ||
        p.every((t) => t[0] > w + 5) ||
        p.every((t) => t[1] < -5) ||
        p.every((t) => t[1] > h + 5)
      )
        continue;
      const path = new Path2D();
      path.moveTo(p[0][0], p[0][1]);
      for (const q of p.slice(1)) path.lineTo(q[0], q[1]);
      path.closePath();
      shapes.push({
        j,
        path,
        depth: p.reduce((a, q) => a + q[2], 0),
        active: press.has(j),
      });
    }
    shapes.sort((a, b) => a.active - b.active || a.depth - b.depth);
    c.lineJoin = "round";
    for (const { j, path, active } of shapes) {
      c.fillStyle = active
        ? ramp[Math.round(255 * clamp(press.get(j) / ceiling, 0, 1))]
        : "#e3ebeaac";
      c.fill(path);
      c.lineWidth = 0.6;
      c.strokeStyle = active ? "#13334859" : "#a2b7b776";
      c.stroke(path);
      maps[s].push([j, path]);
    }
    for (const [j, path] of maps[s]) {
      if (j !== white && j !== selected) continue;
      c.strokeStyle = "#15292f";
      c.lineWidth = 4;
      c.stroke(path);
      c.strokeStyle = j === selected ? "#f6ff54" : "#fff";
      c.lineWidth = 2;
      c.stroke(path);
    }
    let length = 1;
    while (length * k > w / 4) length /= 2;
    while (length * k < w / 10) length *= 2;
    c.fillStyle = "#ffffffee";
    c.fillRect(7, h - 30, length * k + 74, 24);
    c.fillStyle = "#20373c";
    c.fillRect(14, h - 19, length * k, 2);
    c.font = "11px system-ui";
    c.textBaseline = "middle";
    c.fillText(length + " mm", 20 + length * k, h - 18);
  });
}
function redraw() {
  if (!scheduled)
    scheduled = requestAnimationFrame(() => {
      scheduled = false;
      plot();
      model();
    });
}
function jump(i) {
  index = clamp(i, 0, group.series.length - 1);
  $("back").disabled = !index;
  $("forward").disabled = index === group.series.length - 1;
  paper();
}
function reset() {
  horizontal = -0.16;
  vertical = 0.24;
  zoom = 1;
  redraw();
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "再生";
}
function choose() {
  stop();
  selected = null;
  group = data.groups[+$("group").value];
  const n = group.series.length;
  const a = group.names[group.which],
    b = group.names[1 - group.which];
  names = [
    "係数の変更",
    group.names[0] + " の変形",
    group.names[1] + " の変形",
  ];
  $("range").max = n - 1;
  $("relative").textContent = fmt(group.error * 100, 2) + "%";
  $("head").textContent = a + " の面圧分布";
  $("kn").textContent =
    "投影の主面は " +
    group.names[0] +
    "、相手は " +
    group.names[1] +
    "。" +
    a +
    " 側での集計。法線係数 " +
    fmt(group.kn, 3) +
    " → " +
    fmt(2 * group.kn, 3) +
    " MPa/mm。";
  $("group").title = a + "（" + b + " に接触）";
  unpaired = [];
  let common = 0,
    excess = 0;
  for (let i = 0; i < n; i++) {
    const p = shapes(i).filter((z) => z.p.length).length;
    if (p === 1) unpaired.push(i);
    if (p === 2) {
      common++;
      if (Math.abs(rank(1, i)[1] - rank(0, i)[1]) > group.threshold) excess++;
    }
  }
  $("count").textContent = common + " / " + n;
  $("exceed").textContent =
    "両条件で接触した " +
    common +
    " 姿勢のうち " +
    excess +
    " 姿勢で差が許容値を超えました。";
  $("unmatched").textContent = unpaired.length + " / " + n;
  $("missing").hidden = !unpaired.length;
  const high = Math.max(...group.frames.flat().map((z) => z.p[1] || 0));
  ceiling = Math.ceil(high * 5) / 5;
  $("max").textContent = fmt(ceiling, 1) + " MPa 以上";
  reset();
  jump(group.peak);
}
function surfaceControl(s) {
  const el = $("m" + s);
  function move(e) {
    if (!drag || drag.id !== e.pointerId) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) > 3) drag.moved = true;
    if (drag.moved) {
      horizontal = drag.a + dx * 0.011;
      vertical = drag.b - dy * 0.011;
      redraw();
    }
  }
  el.onpointerdown = (e) => {
    if (!e.isPrimary) return;
    stop();
    el.setPointerCapture(e.pointerId);
    drag = {
      id: e.pointerId,
      x: e.clientX,
      y: e.clientY,
      a: horizontal,
      b: vertical,
    };
  };
  el.onpointermove = move;
  el.onpointerup = (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    move(e);
    if (!drag.moved) {
      const c = el.getContext("2d"),
        r = el.getBoundingClientRect();
      const x = ((e.clientX - r.left) * el.width) / r.width,
        y = ((e.clientY - r.top) * el.height) / r.height;
      const hit = maps[s].findLast(([, path]) => c.isPointInPath(path, x, y));
      selected = hit ? hit[0] : null;
      readFace();
      redraw();
    }
    drag = null;
  };
  el.onpointercancel = () => {
    drag = null;
  };
  el.onkeydown = (e) => {
    const delta = {
      ArrowUp: [0, 0.12],
      ArrowDown: [0, -0.12],
      ArrowRight: [0.12, 0],
      ArrowLeft: [-0.12, 0],
    }[e.key];
    if (delta) {
      e.preventDefault();
      horizontal += delta[0];
      vertical += delta[1];
      redraw();
    }
  };
}
function run() {
  for (const [i, g] of data.groups.entries()) {
    const title = g.names[g.which] + "（" + g.names[1 - g.which] + " に接触）";
    $("group").add(
      new Option(title, i, false, g.contact === "fdp_a3" && !g.which),
    );
  }
  $("group").onchange = choose;
  $("plot").onclick = (e) => {
    stop();
    jump(
      Math.round(
        ((e.offsetX - 38) / ($("plot").clientWidth - 47)) *
          (group.series.length - 1),
      ),
    );
  };
  $("range").oninput = (e) => {
    stop();
    jump(+e.target.value);
  };
  $("back").onclick = () => {
    stop();
    jump(index - 1);
  };
  $("forward").onclick = () => {
    stop();
    jump(index + 1);
  };
  $("peak").onclick = () => {
    stop();
    jump(group.peak);
  };
  $("missing").onclick = () => {
    stop();
    jump(unpaired.find((i) => i > index) ?? unpaired[0]);
  };
  $("play").onclick = () => {
    if (timer) {
      stop();
      return;
    }
    if (index === group.series.length - 1) jump(0);
    $("play").textContent = "停止";
    timer = setInterval(() => {
      jump(index + 1);
      if (index === group.series.length - 1) stop();
    }, 115);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  $("follow").onclick = () => {
    selected = null;
    readFace();
    redraw();
  };
  $("mode").textContent = "全範囲";
  $("mode").onclick = () => {
    fit = !fit;
    zoom = 1;
    $("mode").textContent = fit ? "全範囲" : "順位面を拡大";
    redraw();
  };
  $("reset").onclick = reset;
  $("in").onclick = () => {
    zoom = clamp(zoom * 1.3, 0.18, 8);
    redraw();
  };
  $("out").onclick = () => {
    zoom = clamp(zoom / 1.3, 0.18, 8);
    redraw();
  };
  $("source").textContent = data.inputs
    .map((t) => t.key + "　" + t.xplt)
    .join("\n");
  [0, 1].forEach(surfaceControl);
  $("app").hidden = false;
  $("loading").hidden = true;
  window.addEventListener("resize", redraw);
  choose();
}
run();
