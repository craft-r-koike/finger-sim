"use strict";
const $ = (id) => document.getElementById(id);
const dataset = JSON.parse($("data").textContent);
const fixed = (v, n = 4) =>
  v == null || !Number.isFinite(v) ? "—" : v.toFixed(n);
const palette = [
  [44, 51, 99],
  [33, 101, 154],
  [35, 159, 160],
  [183, 199, 123],
  [251, 179, 73],
  [224, 94, 44],
  [145, 29, 60],
];
const rgb = (v) => "rgb(" + v.join(",") + ")";
const hues = Array.from({ length: 257 }, (_, j) => {
  const x = (j / 256) * (palette.length - 1),
    i = Math.min(Math.floor(x), palette.length - 2);
  return rgb(
    palette[i].map((v, k) => Math.round(v + (x - i) * (palette[i + 1][k] - v))),
  );
});
const lines = ["#00736b", "#a94619"];
let g,
  step,
  last,
  side = 0,
  focus = null,
  following = true,
  mode = "local",
  limit;
let yAngle = 0,
  xAngle = 0,
  clock = null,
  drag = null,
  scheduled = false;
const hitMaps = [[], []];
const panels = [];
const active = () => g.frames[step];
const phaseName = (f) =>
  (f.phase === "flexion" ? "屈曲 " : "伸展 ") + f.angle + "°";
const magnitude = (f) =>
  f.sides.every((s) => s.saved.length)
    ? Math.abs(f.sides[0].saved[1] - f.sides[1].saved[1])
    : null;
function maximumIndex(frames) {
  return frames.reduce(
    (best, f, i) =>
      (magnitude(f) ?? -1) > (magnitude(frames[best]) ?? -1) ? i : best,
    0,
  );
}
function sumFaces(group, frame) {
  const out = group.meshes.map((faces) =>
    faces.map(() => ({ a: 0, n: 0, p: null })),
  );
  for (const q of frame.edges)
    for (let i = 0; i < 2; i++) {
      const cell = out[i][q[i]];
      cell.a += q[2];
      cell.n += q[3];
    }
  for (const mesh of out)
    for (const cell of mesh) if (cell.a > 0) cell.p = cell.n / cell.a;
  return out;
}
function pairInfo(group, frame, s, ix) {
  const adjacent = frame.edges
    .filter((q) => q[s] === ix)
    .sort((a, b) => b[3] - a[3]);
  const picked = [new Set(), new Set()];
  if (ix !== null) picked[s].add(ix);
  for (const q of adjacent) picked[1 - s].add(q[1 - s]);
  return { adjacent, picked, values: sumFaces(group, frame) };
}
function canvas(id) {
  const el = $(id),
    w = el.clientWidth,
    h = el.clientHeight,
    r = Math.min(window.devicePixelRatio || 1, 2);
  if (el.width !== Math.round(w * r) || el.height !== Math.round(h * r)) {
    el.width = Math.round(w * r);
    el.height = Math.round(h * r);
  }
  const ctx = el.getContext("2d");
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}
function project(sets) {
  const points = active().xyz;
  const cy = Math.cos(yAngle),
    sy = Math.sin(yAngle),
    cx = Math.cos(xAngle),
    sx = Math.sin(xAngle);
  const view = points.map((nodes) =>
    nodes.map(([x, y, z]) => {
      const u = cy * x - sy * z,
        v = sy * x + cy * z;
      return [u, -cx * y + sx * v, cx * v + sx * y];
    }),
  );
  let x0 = Infinity,
    x1 = -Infinity,
    y0 = Infinity,
    y1 = -Infinity;
  const any = sets.picked.some((s) => s.size);
  view.forEach((pts, i) => {
    g.meshes[i].forEach((face, j) => {
      if (
        mode === "detail" && any
          ? !sets.picked[i].has(j)
          : mode !== "full" &&
            active().edges.length &&
            sets.values[i][j].p === null &&
            !sets.picked[i].has(j)
      )
        return;
      for (const k of face) {
        const [x, y] = pts[k];
        x0 = Math.min(x, x0);
        x1 = Math.max(x, x1);
        y0 = Math.min(y, y0);
        y1 = Math.max(y, y1);
      }
    });
  });
  const width = Math.min(...panels.map((p) => p.clientWidth)),
    height = panels[0].clientHeight;
  const scale =
    Math.min(
      (width - 24) / Math.max(0.15, x1 - x0),
      (height - 26) / Math.max(0.15, y1 - y0),
    ) * (mode === "detail" ? 0.71 : 0.95);
  return { view, scale, midX: (x0 + x1) / 2, midY: (y0 + y1) / 2 };
}
function paintMap(i, projection, sets) {
  const { view, scale, midX, midY } = projection;
  const { ctx, w, h } = canvas("map" + i),
    colors = sets.values[i];
  const proj = view[i].map(([x, y, z]) => [
    (x - midX) * scale + w / 2,
    (y - midY) * scale + h / 2,
    z,
  ]);
  const p95 = active().sides[i].saved[0] - 1;
  const mesh = [];
  g.meshes[i].forEach((q, j) => {
    const coords = q.map((x) => proj[x]);
    if (
      coords.every((p) => p[0] < 0) ||
      coords.every((p) => p[1] < 0) ||
      coords.every((p) => p[0] > w) ||
      coords.every((p) => p[1] > h)
    )
      return;
    const path = new Path2D();
    coords.forEach(([x, y], k) => (k ? path.lineTo(x, y) : path.moveTo(x, y)));
    path.closePath();
    mesh.push({ j, path, z: coords.reduce((sum, p) => sum + p[2], 0), coords });
  });
  mesh.sort((a, b) => a.z - b.z);
  hitMaps[i] = mesh;
  ctx.lineJoin = "round";
  for (const { j, path } of mesh) {
    const pressure = colors[j].p;
    if (pressure !== null) {
      ctx.fillStyle = hues[Math.min(256, Math.round((pressure / limit) * 256))];
      ctx.fill(path);
    }
    ctx.lineWidth = 0.55;
    ctx.strokeStyle = pressure !== null ? "#142c48b0" : "#7895a455";
    ctx.stroke(path);
  }
  for (const { j, path } of mesh) {
    const chosen = sets.picked[i].has(j);
    if (j !== p95 && !chosen) continue;
    ctx.strokeStyle = "#122735";
    ctx.lineWidth = chosen && j === p95 ? 7 : 4;
    ctx.stroke(path);
    if (j === p95) {
      ctx.strokeStyle = "white";
      ctx.lineWidth = chosen ? 5 : 2;
      ctx.stroke(path);
    }
    if (chosen) {
      ctx.strokeStyle = "#ffe541";
      ctx.lineWidth = 2;
      ctx.stroke(path);
    }
  }
  const mm =
    [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]
      .filter((u) => u * scale <= w * 0.2)
      .pop() || 0.01;
  ctx.fillStyle = "#ffffffe0";
  ctx.fillRect(4, h - 29, Math.max(62, mm * scale + 12), 25);
  ctx.fillStyle = "#122735";
  ctx.fillRect(10, h - 10, mm * scale, 2);
  ctx.font = "11px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(mm + " mm", 10, h - 14);
  if (!active().edges.length) {
    ctx.font = "15px system-ui";
    ctx.textAlign = "center";
    ctx.fillText("接触なし", w * 0.5, 25);
  }
}
function drawMaps() {
  const sets = pairInfo(g, active(), side, focus);
  const projection = project(sets);
  for (let i = 0; i < 2; i++) paintMap(i, projection, sets);
  return sets;
}

function graph() {
  const { ctx, w, h } = canvas("chart"),
    top = 21,
    bottom = h - 23,
    turn = g.frames.findIndex((f) => f.phase === "extension") - 1;
  const x = (j) => 52 + ((w - 94) * j) / last;
  const hi = Math.max(
    0.1,
    Math.ceil(
      10 *
        Math.max(
          ...g.frames.flatMap((f) => f.sides.map((s) => s.saved[1] || 0)),
        ),
    ) / 10,
  );
  const y = (p) => bottom - ((bottom - top) * p) / hi;
  ctx.font = "12px system-ui";
  ctx.fillStyle = "#52677a";
  ctx.textAlign = "right";
  ctx.fillText("MPa", 44, 13);
  for (const p of [0, hi / 2, hi]) {
    ctx.fillText(p.toFixed(2), 45, y(p) + 4);
    ctx.fillStyle = "#d6e1e3";
    ctx.fillRect(52, y(p), w - 94, 1);
    ctx.fillStyle = "#52677a";
  }
  ctx.textAlign = "center";
  ctx.fillText("屈曲 0°", x(0), h - 3);
  ctx.fillText("90°", x(turn), h - 3);
  ctx.fillText("伸展 0°", x(last), h - 3);
  ctx.fillStyle = "#c0cbd0";
  ctx.fillRect(x(turn), top, 1, bottom - top);
  ctx.fillStyle = "#253c46";
  ctx.fillRect(x(step) - 0.75, top, 1.5, bottom - top);
  for (let i = 0; i < 2; i++) {
    let prev = false;
    ctx.lineWidth = 2;
    ctx.strokeStyle = lines[i];
    ctx.fillStyle = lines[i];
    ctx.beginPath();
    g.frames.forEach((f, j) => {
      const v = f.sides[i].saved[1];
      if (v != null) {
        if (prev) ctx.lineTo(x(j), y(v));
        else ctx.moveTo(x(j), y(v));
      }
      prev = v != null;
    });
    ctx.stroke();
    const now = active().sides[i].saved[1];
    if (now != null) {
      ctx.beginPath();
      ctx.arc(x(step), y(now), 4.2, 0, 2 * Math.PI);
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }
    ctx.textAlign = "left";
    ctx.fillText("● " + g.labels[i], x(0) + 8 + i * 102, 13);
  }
}
function choose(s, j, track = false) {
  side = s;
  following = track;
  focus = j;
  update();
}
function inspect(sets) {
  const now = active(),
    other = 1 - side,
    picked = sets.values[side][focus];
  $("side").value = String(side);
  $("face").max = g.meshes[side].length;
  $("face").value = focus === null ? "" : focus + 1;
  $("follow").classList.toggle("active", following);
  $("follow").setAttribute("aria-pressed", String(following));
  $("selection").textContent =
    g.labels[side] +
    (focus === null ? "" : "　面 " + (focus + 1)) +
    "　／　" +
    (following ? "P95 を追跡" : "面番号を固定");
  $("description").textContent = picked?.a
    ? "面平均 " +
      fixed(picked.p, 5) +
      " MPa　接触 " +
      fixed(picked.a, 6) +
      " mm²　荷重 " +
      fixed(picked.n, 6) +
      " N　相手 " +
      sets.adjacent.length +
      " 面"
    : "この面に接触はありません";
  $("opposite").textContent = g.labels[other] + " 側の面";
  const body = $("links");
  body.replaceChildren();
  for (const q of sets.adjacent) {
    const j = q[other],
      row = body.insertRow(),
      button = document.createElement("button");
    const ranked = j + 1 === now.sides[other].saved[0];
    if (ranked) row.classList.add("ranked");
    button.textContent = j + 1 + (ranked ? "　P95" : "");
    button.onclick = () => choose(other, j);
    row.insertCell().append(button);
    for (const [value, n] of [
      [q[2], 7],
      [(100 * q[2]) / picked.a, 2],
      [q[3], 7],
      [(100 * q[3]) / picked.n, 2],
      [q[3] / q[2], 5],
      [sets.values[other][j].p, 5],
    ]) {
      row.insertCell().textContent = fixed(value, n);
    }
  }
  if (!sets.adjacent.length) {
    const td = body.insertRow().insertCell();
    td.colSpan = 7;
    td.textContent = "該当する相手面なし";
  }
  $("spread").textContent =
    "面ごとに平均すると消える面対間の圧力差（二乗平均平方根）　" +
    now.sides
      .map((s, i) => g.labels[i] + " " + fixed(s.rms, 5) + " MPa")
      .join("　／　");
}
function update() {
  const f = active();
  if (following)
    focus = f.sides[side].saved.length ? f.sides[side].saved[0] - 1 : null;
  $("count").textContent = f.edges.length + " 組";
  $("force").textContent = fixed(f.force) + " N";
  $("area").textContent = fixed(f.area) + " mm²";
  $("mean").textContent = fixed(f.force / f.area) + " MPa";
  $("pose").textContent = phaseName(f);
  $("frame").value = step;
  $("prev").disabled = step === 0;
  $("next").disabled = step === last;
  $("delta").textContent = "P95 の差　" + fixed(magnitude(f)) + " MPa";
  const messages = [];
  for (let i = 0; i < 2; i++) {
    const s = f.sides[i],
      saved = s.saved;
    $("tissue" + i).textContent = g.labels[i];
    $("rank" + i).textContent = saved.length
      ? "P95 の面 " + saved[0]
      : "接触なし";
    $("rank" + i).disabled = !saved.length;
    $("pressure" + i).textContent = fixed(saved[1]);
    $("stats" + i).textContent = saved.length
      ? fixed(saved[2], 6) + " mm²　" + fixed(saved[3], 6) + " N"
      : "";
    if (saved[0] !== s.replay[0])
      messages.push(
        g.labels[i] +
          " の P95 は保存記録で面 " +
          saved[0] +
          "、再積分で面 " +
          s.replay[0] +
          "。位置の照合は不一致です。",
      );
  }
  $("warn").textContent = messages.join("　");
  $("warn").hidden = !messages.length;
  $("detail").disabled = focus === null;
  inspect(drawMaps());
  graph();
}
function setStep(value) {
  step = Math.min(Math.max(0, Math.round(value)), last);
  update();
}
function reset() {
  xAngle = 0;
  yAngle = $("contact").value === "fdp_a3" ? 0.78 : 0;
}
function setMode(value) {
  mode = value;
  for (const v of ["local", "full", "detail"])
    $(v).setAttribute("aria-pressed", String(v === value));
}
function group() {
  pause();
  g = dataset.contacts[$("contact").value];
  side = 0;
  focus = null;
  following = true;
  $("side").replaceChildren(...g.labels.map((t, i) => new Option(t, i)));
  last = g.frames.length - 1;
  $("frame").max = last;
  let max = 0;
  for (const f of g.frames)
    for (const mesh of sumFaces(g, f))
      for (const cell of mesh) max = Math.max(max, cell.p || 0);
  limit = Math.max(0.1, Math.ceil(max * 10) / 10);
  $("high").textContent = limit.toFixed(1) + " MPa";
  reset();
  setMode("local");
  setStep(maximumIndex(g.frames));
}
function pause() {
  if (clock !== null) clearInterval(clock);
  clock = null;
  $("play").textContent = "再生";
}
function redraw() {
  if (!scheduled) {
    scheduled = true;
    requestAnimationFrame(() => {
      scheduled = false;
      drawMaps();
    });
  }
}
function initializeMap(i) {
  const article = document.createElement("article");
  article.innerHTML =
    '<div class="head"><h2 id="tissue' +
    i +
    '"></h2><span>P95　<b id="pressure' +
    i +
    '"></b> MPa</span></div>' +
    '<div class="subline"><button id="rank' +
    i +
    '"></button><small id="stats' +
    i +
    '"></small></div>' +
    '<canvas class="map" id="map' +
    i +
    '" aria-label="接触面の投影図 ' +
    (i + 1) +
    '"></canvas>';
  $("maps").append(article);
  $("rank" + i).onclick = () => choose(i, null, true);
  const el = $("map" + i);
  panels.push(el);
  el.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    pause();
    drag = {
      x: e.clientX,
      y: e.clientY,
      a: xAngle,
      b: yAngle,
      p: e.pointerId,
      moved: false,
    };
    el.setPointerCapture(e.pointerId);
  };
  el.onpointermove = (e) => {
    if (!drag || e.pointerId !== drag.p) return;
    const dx = e.clientX - drag.x,
      dy = e.clientY - drag.y;
    if (Math.hypot(dx, dy) < 4 && !drag.moved) return;
    drag.moved = true;
    xAngle = drag.a + dy * 0.011;
    yAngle = drag.b - dx * 0.011;
    redraw();
  };
  el.onpointerup = (e) => {
    if (!drag || e.pointerId !== drag.p) return;
    const moved = drag.moved;
    drag = null;
    if (moved) return;
    const ctx = el.getContext("2d"),
      r = el.getBoundingClientRect();
    ctx.save();
    ctx.resetTransform();
    const hits = hitMaps[i].filter((q) =>
      ctx.isPointInPath(q.path, e.clientX - r.left, e.clientY - r.top),
    );
    ctx.restore();
    const face =
      hits.filter((h) => active().edges.some((q) => q[i] === h.j)).pop() ||
      hits.pop();
    if (face) choose(i, face.j);
  };
  el.onpointercancel = () => {
    drag = null;
  };
}

function start() {
  let mismatch = 0,
    rows = 0;
  for (const [id, group] of Object.entries(dataset.contacts)) {
    $("contact").add(new Option(group.labels.join(" と "), id));
    for (const f of group.frames) {
      rows += f.edges.length;
      mismatch += f.sides.filter((s) => s.saved[0] !== s.replay[0]).length;
    }
  }
  $("source").textContent =
    dataset.job +
    "　立体 " +
    dataset.layers +
    " 層　区間積分 " +
    dataset.order +
    " 点　" +
    (dataset.precise ? "変位の丸め残差を復元" : "丸めた変位を使用") +
    "　面対延べ " +
    rows.toLocaleString("ja-JP") +
    " 組　P95 の面の不一致 " +
    mismatch +
    " 件。" +
    "　一次出力の SHA-256　" +
    dataset.source;
  $("bar").style.background =
    "linear-gradient(to right," + palette.map(rgb).join(",") + ")";
  for (let i = 0; i < 2; i++) initializeMap(i);
  $("contact").value = "fdp_a3";
  $("contact").onchange = group;
  $("side").onchange = () => choose(Number($("side").value), null, true);
  $("face").onchange = () => {
    const v = $("face").valueAsNumber;
    if ($("face").checkValidity() && Number.isInteger(v)) choose(side, v - 1);
    else update();
  };
  $("follow").onclick = () => choose(side, null, true);
  for (const name of ["detail", "local", "full"])
    $(name).onclick = () => {
      setMode(name);
      drawMaps();
    };
  $("reset").onclick = () => {
    reset();
    drawMaps();
  };
  $("frame").oninput = () => {
    pause();
    setStep($("frame").valueAsNumber);
  };
  $("chart").onclick = (e) => {
    pause();
    setStep((last * (e.offsetX - 52)) / ($("chart").clientWidth - 94));
  };
  $("next").onclick = () => {
    pause();
    setStep(step + 1);
  };
  $("prev").onclick = () => {
    pause();
    setStep(step - 1);
  };
  $("first").onclick = () => {
    pause();
    setStep(0);
  };
  $("turn").onclick = () => {
    pause();
    setStep(g.frames.findIndex((f) => f.angle === 90));
  };
  $("max").onclick = () => {
    pause();
    setStep(maximumIndex(g.frames));
  };
  $("play").onclick = () => {
    if (clock !== null) {
      pause();
      return;
    }
    if (step === last) setStep(0);
    $("play").textContent = "停止";
    clock = setInterval(() => {
      setStep(step + 1);
      if (step === last) pause();
    }, 100);
  };
  $("app").hidden = false;
  group();
  $("ready").hidden = !mismatch;
  if (mismatch)
    $("ready").textContent =
      "診断用　再積分で P95 の面が替わった記録が " + mismatch + " 件あります。";
  window.addEventListener("resize", () => {
    redraw();
    graph();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });
}
try {
  start();
} catch (error) {
  $("app").hidden = true;
  $("ready").hidden = false;
  $("ready").textContent = "記録を表示できません。" + error.message;
  throw error;
}
