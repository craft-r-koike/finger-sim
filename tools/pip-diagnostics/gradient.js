"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const ink = "#143449",
  sub = "#496577",
  teal = "#006b65",
  blue = "#365593",
  warm = "#ad4227";
const fmt = (x, n = 3) =>
  Math.abs(x) < 0.5 * 10 ** -n ? (0).toFixed(n) : x.toFixed(n);
const pct = (x) => fmt(100 * x, 1) + "%";
const vol = (f) => f[0] * f[1] * f[5];
const frameKey = (f) => f.phase + "/" + f.angle;
const pose = (f) =>
  (f.phase === "flexion"
    ? "屈曲 "
    : f.phase === "extension"
      ? "伸展 "
      : "予荷重 ") +
  Number(f.angle.toFixed(3)) +
  "°";
const argmin = (a, fn) => a.reduce((j, x, i) => (fn(x) < fn(a[j]) ? i : j), 0);
const sides = ["A", "B"];
const state = {
  models: [],
  frames: [],
  step: 0,
  timer: null,
  yaw: 0.81,
  pitch: 0.41,
  view: "free",
  linked: false,
  shown: [],
};
const trialKind = (u) =>
  u.frames.length > 1
    ? u.settings.model === "whole"
      ? "全体の往復"
      : "局所の往復"
    : "局所の屈曲 90°";
function desc(item) {
  const c = item.settings;
  return (
    (c.accepted ? "" : "棄却　") +
    (c.wall_contact
      ? (c.wall_shared ? "付着開始辺を含む" : "自由壁の接触あり") +
        (c.wall_density ? "・面" + c.wall_density : "") +
        (c.edge_density ? "・厚さ辺" + c.edge_density : "") +
        (c.free_stations ? "・稜上を滑走" : "") +
        (c.early_edges ? "・辺を早期追加" : "") +
        (c.track_active ? "・接触点継続" : "") +
        (c.predictor ? "・接線の安定化予測" : "") +
        (c.tendon_edges ? "・腱の横辺" : "") +
        (c.closing_only ? "・閉鎖側のみ" : "") +
        (c.continuous_rim ? "・辺内の極小" : "") +
        (c.wall_transverse ? "・横辺と曲面" : "") +
        (c.fan_ridges ? "・稜" : "") +
        (c.side_edges ? "・横辺" : "") +
        (c.width_density ? "・端の横方向" + c.width_density : "") +
        "　"
      : "") +
    (c.matrix_depth ? "基質移行 " + 100 * c.matrix_depth + "%　" : "") +
    (c.fiber_depth ? "線維移行 " + 100 * c.fiber_depth + "%　" : "") +
    (c.shape_depth ? "壁形状を表層" + c.shape_depth + "回で固定　" : "") +
    (c.resample_wall === 3
      ? "腱の接線・近位　"
      : c.resample_wall === 4
        ? "腱の接線・遠位　"
        : c.resample_wall === 2
          ? "腱に接する曲線　"
          : c.resample_wall
            ? "放物線を再標本化　"
            : "") +
    trialKind(item) +
    "　" +
    (c.model === "whole"
      ? "T" + c.layers + " S" + c.support
      : (c.interior
          ? "幅両端 W" + c.width + "・内側 W" + c.interior
          : "W" + c.width) +
        " L" +
        c.length +
        " S" +
        c.support) +
    (c.wall_depth
      ? (c.tendon_depth
          ? "（中央索の表層 " + c.tendon_depth + " 回、支持層の表層 "
          : "（表層 ") +
        c.tip_depth +
        " 回、層境界 " +
        c.wall_depth +
        " 回二等分、計 T" +
        c.fine_layers +
        " S" +
        c.fine_support +
        "）"
      : c.tip_depth
        ? "（両表層を " +
          c.tip_depth +
          " 回二等分、計 T" +
          (Number(c.layers) + 2 * (c.tendon_depth || c.tip_depth)) +
          " S" +
          (Number(c.support) + 2 * c.tip_depth) +
          "）"
        : "") +
    (c.contact_split ? "（骨接触部 " + c.contact_split + " 分割）" : "") +
    (c.tip ? "（付着縁を " + c.tip + " 回二等分）" : "") +
    (c.wall_layers ? "（壁 " + c.wall_layers + " 分割）" : "") +
    "　a " +
    c.compression +
    "　b " +
    c.distortion +
    "　q " +
    c.recess +
    (c.rule === "lobatto4" ? "　Lobatto" : "")
  );
}
const panels = sides.map((id, i) => {
  const p = $("panel").content.firstElementChild.cloneNode(true);
  $("columns").appendChild(p);
  const parts = {};
  for (const child of p.querySelectorAll("[class]"))
    parts[child.classList[0]] = child;
  parts.badge.textContent = id;
  parts.model.setAttribute("aria-label", id + "の条件");
  const groups = new Map();
  const labels = data.map(desc);
  const ordered = data
    .map((u, j) => [u, j])
    .sort(([a], [b]) => {
      const qa = a.settings,
        qb = b.settings;
      for (const prop of [
        "model",
        "recess",
        "compression",
        "distortion",
        "layers",
        "support",
        "wall_layers",
        "tip_depth",
        "tendon_depth",
        "wall_depth",
        "resample_wall",
        "shape_depth",
        "matrix_depth",
        "fiber_depth",
        "wall_contact",
        "wall_shared",
        "wall_density",
        "edge_density",
        "width_density",
        "side_edges",
        "fan_ridges",
        "wall_transverse",
        "continuous_rim",
        "closing_only",
        "tendon_edges",
        "track_active",
        "early_edges",
        "free_stations",
        "predictor",
        "tip",
        "width",
        "interior",
        "contact_split",
        "length",
        "rule",
      ]) {
        if (qa[prop] !== qb[prop]) return qa[prop] < qb[prop] ? -1 : 1;
      }
      return 0;
    });
  for (const [u, j] of ordered) {
    const k = trialKind(u);
    if (!groups.has(k)) {
      let g = document.createElement("optgroup");
      g.label = k;
      groups.set(k, g);
      parts.model.add(g);
    }
    let title = labels[j];
    if (labels.indexOf(title) !== labels.lastIndexOf(title))
      title += "　" + u.source.slice(0, 6);
    groups.get(k).appendChild(new Option(title, j));
  }
  parts.model.onchange = () => {
    state.linked = false;
    setModels(panels.map((x) => Number(x.model.value)));
  };
  parts.turn.onclick = () => {
    state.view = "side";
    drawCubes();
  };
  parts.home.onclick = resetAngle;
  parts.ring.onclick = (e) => {
    const box = parts.ring.getBoundingClientRect(),
      w = (e.clientX - box.left - 40) / (box.width - 51);
    const edges = state.frames[state.step][i].edge;
    let best = 0,
      d = Infinity;
    for (let j = 0; j < edges.length; j++) {
      const r = edges[j],
        x = 40 + r[0] * (box.width - 51) + (j % 2 ? -2 : 2);
      const dist = Math.abs(e.clientX - box.left - x);
      if (dist < d) {
        d = dist;
        best = j;
      }
    }
    if (w < -0.04 || w > 1.04) return;
    $("mode").value = "point";
    $("across").value = Math.round(edges[best][0] * Number($("across").max));
    $("side").value = best % 2 ? "-1" : "1";
    render();
  };
  let drag;
  parts.cube.onpointerdown = (e) => {
    if (state.view === "side") state.view = "free";
    drag = [e.clientX, e.clientY, state.yaw, state.pitch];
    parts.cube.setPointerCapture(e.pointerId);
  };
  parts.cube.onpointermove = (e) => {
    if (!drag) return;
    state.yaw = drag[2] + 0.012 * (e.clientX - drag[0]);
    state.pitch = Math.max(
      -1.45,
      Math.min(1.45, drag[3] + 0.012 * (e.clientY - drag[1])),
    );
    drawCubes();
  };
  parts.cube.onpointerup = parts.cube.onpointercancel = () => {
    drag = null;
  };
  return parts;
});
function resetAngle() {
  state.yaw = 0.81;
  state.pitch = 0.41;
  state.view = "free";
  drawCubes();
}
function stop() {
  if (state.timer !== null) clearInterval(state.timer);
  state.timer = null;
  $("play").textContent = "再生";
}
function go(i) {
  stop();
  state.step = Math.max(0, Math.min(state.frames.length - 1, i));
  render();
}
function setModels(indices, focus = "keep") {
  stop();
  const previous = state.frames[state.step]?.[0];
  state.models = indices.map((v, i) => {
    panels[i].model.value = String(v);
    return data[v];
  });
  const [a, b] = state.models;
  const eligible = (f) => f.mandatory && f.phase !== "preload";
  const right = new Map(b.frames.filter(eligible).map((f) => [frameKey(f), f]));
  state.frames = a.frames
    .filter((f) => eligible(f) && right.has(frameKey(f)))
    .map((f) => [f, right.get(frameKey(f))]);
  if (!state.frames.length) throw Error("共通姿勢がありません");
  const n = state.frames.length;
  $("step").max = n - 1;
  for (const k of ["step", "play", "bend", "prev", "next", "lowest"])
    $(k).disabled = n === 1;
  const across = +$("across").value / +$("across").max;
  $("across").max = 12 * Math.max(...state.models.map((m) => m.settings.width));
  $("across").value = Math.round(
    Number($("across").max) * (focus === "keep" ? across : 1 / 6),
  );
  $("timelineHint").textContent =
    n === 1
      ? onlyTip
        ? "屈曲 90° の単独試験です。棄却と表示された試験は、交差などの原因の確認に限ります。"
        : "90° の単独試験を含むため、その姿勢だけを照合します。往復を見るには両方で往復条件を選びます。"
      : n +
        " 共通姿勢　／　屈曲 0° → 90° → 伸展 0°　　左右キーで移動。グラフからも選択できます。";
  $("sources").replaceChildren();
  for (const [i, m] of state.models.entries()) {
    const w = m.frames[argmin(m.frames, (x) => vol(x.minimum))];
    const p = document.createElement("p"),
      code = document.createElement("code");
    p.textContent =
      sides[i] +
      "　" +
      m.settings.job +
      "、予荷重と追加増分を含む " +
      m.frames.length +
      " 状態中の最小 J は " +
      fmt(vol(w.minimum), 6) +
      "（" +
      pose(w) +
      "、保存番号 " +
      w.step +
      (w.mandatory ? "" : "、自動追加") +
      "）。";
    if (m.frames.length === 1)
      p.textContent = sides[i] + "　" + m.settings.job + "、屈曲 90° のみ。";
    code.textContent =
      "SHA-256　出所 " +
      m.source +
      "　最小点表 " +
      m.files[0] +
      "　付着縁表 " +
      m.files[1];
    $("sources").append(p, code);
  }
  let j =
    focus === "min"
      ? argmin(state.frames, (r) => vol(r[0].minimum))
      : focus === "bend"
        ? -1
        : state.frames.findIndex(
            (r) => previous && frameKey(r[0]) === frameKey(previous),
          );
  state.step = j < 0 ? state.frames.findIndex((r) => r[0].angle === 90) : j;
  render();
}
function select(f, i) {
  const mode = $("mode").value,
    edges = f.edge;
  let j = f.worst;
  if (mode === "point") {
    const at = +$("across").value / +$("across").max,
      dir = +$("side").value;
    j = argmin(edges, (r) => Math.abs(r[0] - at));
    if (j % 2 === 1 && dir === 1 && j + 1 < edges.length) j++;
    else if (j % 2 === 0 && dir === -1 && j > 0) j--;
  }
  const r = edges[j],
    support = r.slice(1, 7),
    tendon = [...r.slice(1, 4), ...r.slice(7)];
  const paired = mode !== "minimum" && state.linked && i === 1;
  const shape = mode === "minimum" ? f.minimum : paired ? tendon : support;
  return {
    shape,
    j,
    support,
    tendon,
    paired,
    at: r[0],
    point: mode === "minimum" ? f.point : [r[0], 1, 0],
  };
}
function prep(canvas) {
  const rect = canvas.getBoundingClientRect(),
    w = rect.width,
    h = rect.height,
    ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * ratio);
  canvas.height = Math.round(h * ratio);
  const g = canvas.getContext("2d");
  g.scale(ratio, ratio);
  g.font = "12px -apple-system,sans-serif";
  g.lineJoin = "round";
  g.lineCap = "round";
  const line = (xy, color, width = 1, dash = [], fill = null) => {
    g.beginPath();
    g.moveTo(...xy[0]);
    for (let j = 1; j < xy.length; j++) g.lineTo(...xy[j]);
    if (fill) {
      g.closePath();
      g.fillStyle = fill;
      g.fill();
    }
    g.setLineDash(dash);
    g.strokeStyle = color;
    g.lineWidth = width;
    g.stroke();
    g.setLineDash([]);
  };
  const label = (v, x, y, color = sub, align = "center") => {
    g.fillStyle = color;
    g.textAlign = align;
    g.fillText(v, x, y);
  };
  const dot = (x, y, color, r = 3) => {
    g.beginPath();
    g.arc(x, y, r, 0, Math.PI * 2);
    g.fillStyle = color;
    g.fill();
  };
  return { w, h, g, line, label, dot };
}
function projectCube(u) {
  const [a, b, s, dx, dy, dz] = u.shape;
  const yaw = state.view === "side" ? Math.atan2(-dy, dx) : state.yaw;
  const pitch = state.view === "side" ? 0 : state.pitch;
  const c = Math.cos(yaw),
    t = Math.sin(yaw),
    cp = Math.cos(pitch),
    sp = Math.sin(pitch);
  const proj = ([x, y, z]) => [x * c - y * t, -z * cp - (t * x + c * y) * sp];
  const xyz = Array.from({ length: 8 }, (_, i) => [
    i & 1,
    (i >> 1) & 1,
    (i >> 2) & 1,
  ]);
  const basis = xyz.map(proj),
    now = xyz.map(([x, y, z]) =>
      proj([x * a + y * s + z * dx, y * b + z * dy, z * dz]),
    );
  const foot = proj([0, 0, dz]),
    origin = proj([0, 0, 0]),
    top = proj([0, 0, 1]);
  const bounds = [0, 1].map((k) => {
    const p = [...basis, ...now, foot].map((v) => v[k]);
    return [Math.min(...p), Math.max(...p)];
  });
  return { basis, now, foot, origin, top, bounds, yaw };
}
function drawCubes() {
  if (state.shown.length !== 2) return;
  const sketches = state.shown.map(projectCube),
    canv = panels.map((p) => prep(p.cube));
  const scale = Math.min(
    ...sketches.flatMap(({ bounds }, i) =>
      bounds.map(
        ([lo, hi], k) =>
          [canv[i].w - 27, canv[i].h - 33][k] / Math.max(0.01, hi - lo),
      ),
    ),
  );
  sketches.forEach(({ basis, now, foot, origin, top, bounds, yaw }, i) => {
    const { line, label, dot, w, h } = canv[i];
    const screen = (p) =>
      p.map(
        (v, k) =>
          [w / 2, h / 2][k] + (v - (bounds[k][1] + bounds[k][0]) / 2) * scale,
      );
    const col = state.shown[i].paired ? warm : [teal, blue][i];
    const shell = (arr, shade, dash) => {
      for (let j = 0; j < 8; j++)
        for (let k of [1, 2, 4])
          if (!(j & k))
            line([screen(arr[j]), screen(arr[j + k])], shade, 1.15, dash);
    };
    shell(basis, "#aabac3", [4, 4]);
    const face = (arr, idx, fill, edge) =>
      line(
        idx.map((j) => screen(arr[j])),
        edge,
        1.3,
        [],
        fill,
      );
    face(now, [0, 1, 3, 2], col + "2d", col);
    face(now, [4, 5, 7, 6], col + "13", col);
    face(now, [0, 4, 5, 1], col + "0b", col);
    shell(now, col + "c0", []);
    const p = screen(origin),
      q = screen(now[4]),
      z = screen(foot);
    line([p, screen(top)], ink, 1.3, [2, 4]);
    line([z, q], warm, 1.15, [4, 3]);
    line([p, z], ink, 3.6);
    line([p, q], warm, 2.5);
    dot(...z, ink, 3.6);
    dot(...q, warm, 4);
    dot(...p, col, 3.6);
    if (i === 0 && state.view === "side") state.yaw = yaw;
    label(
      state.view === "side" ? "傾きを含む断面" : "ドラッグで回転",
      w - 2,
      h - 2,
      sub,
      "right",
    );
  });
}
function axes(c, limits) {
  const { line, label, w, h } = c;
  const [mn, mx] = limits,
    x = (t) => 40 + t * (w - 51),
    y = (v) => h - 24 - ((v - mn) / (mx - mn)) * (h - 39);
  for (let d = 0; d <= 4; d++) {
    let v = mn + ((mx - mn) * d) / 4;
    line(
      [
        [x(0), y(v)],
        [x(1), y(v)],
      ],
      "#dce6eb",
    );
    label(fmt(v, 2), x(0) - 5, y(v) + 4, sub, "right");
  }
  if (mn <= 0 && mx >= 0)
    line(
      [
        [x(0), y(0)],
        [x(1), y(0)],
      ],
      sub,
    );
  if (mn < 1 && mx > 1)
    line(
      [
        [x(0), y(1)],
        [x(1), y(1)],
      ],
      sub,
      1,
      [3, 3],
    );
  return { x, y };
}
function edgeJ(r) {
  return [r[1] * r[2] * r[6], r[1] * r[2] * r[9]];
}
function limits(arr) {
  return [
    Math.min(0, Math.floor(5 * Math.min(...arr)) / 5),
    Math.max(1.2, Math.ceil(5 * Math.max(...arr)) / 5),
  ];
}
function drawEdge(p, f, j, range) {
  const c = prep(p.ring),
    { line, label, dot, h } = c,
    { x, y } = axes(c, range);
  for (let q = 0; q <= 4; q++)
    label(
      q === 4 ? "100%" : String(q * 25),
      x(q / 4),
      h - 4,
      sub,
      q === 4 ? "right" : "center",
    );
  const marker = x(f.edge[j][0]) + (j % 2 ? -2 : 2);
  line(
    [
      [marker, 12],
      [marker, h - 24],
    ],
    ink,
    1.3,
    [3, 3],
  );
  for (let idx = 0; idx < f.edge.length; idx += 2) {
    for (let side = 0; side < 2; side++) {
      const pair = [idx, idx + 1].map((k) => [
        x(f.edge[k][0]) + (k % 2 ? -2 : 2),
        y(edgeJ(f.edge[k])[side]),
      ]);
      const col = side ? warm : teal;
      line(pair, col, 1.6);
      pair.forEach(([u, v], k) => {
        if (idx + k === j) dot(u, v, "#fff", 5);
        dot(u, v, col, idx + k === j ? 3.8 : 2);
      });
    }
  }
}
function tipHistory(c, title) {
  // Separate series by all fixed physical settings, including the free-wall contact law.
  const held = [
    "width",
    "length",
    "layers",
    "support",
    "resolution",
    "profile",
    "grade",
    "compression",
    "distortion",
    "recess",
    "interior",
    "contact_split",
    "rule",
    "tip_depth",
    "tendon_depth",
    "wall_depth",
    "resample_wall",
    "shape_depth",
    "matrix_depth",
    "fiber_depth",
    "wall_layers",
    "wall_contact",
    "wall_shared",
    "wall_density",
    "edge_density",
    "width_density",
    "side_edges",
    "fan_ridges",
    "wall_transverse",
    "continuous_rim",
    "closing_only",
    "tendon_edges",
    "track_active",
    "early_edges",
    "free_stations",
    "predictor",
    "order",
    "p2_order",
    "penalty",
  ];
  const series = state.models.map((m, i) =>
    data
      .flatMap((o, k) => {
        if (!held.every((key) => o.settings[key] === m.settings[key]))
          return [];
        return [
          {
            i,
            k,
            n: o.settings.tip,
            v: vol(select(o.frames[0], i).shape),
            valid: o.settings.accepted,
            active: o === m,
          },
        ];
      })
      .sort((a, b) => a.n - b.n),
  );
  const all = series.flat(),
    last = Math.max(1, ...all.map((q) => q.n));
  const { line, label, dot, h, w } = c,
    { x, y } = axes(c, limits(all.map((q) => q.v)));
  document.querySelector(".summary h2").textContent = title + " と付着縁の細分";
  for (let k = 0; k <= last; k++) {
    let u = x(k / last);
    line(
      [
        [u, 13],
        [u, h - 24],
      ],
      "#dce6eb",
    );
    if (w > 400 || k % 2 === 0 || k === last)
      label(
        String(k),
        u,
        h - 4,
        sub,
        k === 0 ? "left" : k === last ? "right" : "center",
      );
  }
  state.tipPoints = [];
  series.forEach((s, i) => {
    const color = i ? blue : teal;
    let prev = null;
    for (const t of s) {
      const u = x(t.n / last),
        v = y(t.v);
      if (t.valid && prev) line([prev, [u, v]], color, 2, i ? [6, 3] : []);
      prev = t.valid ? [u, v] : null;
      if (t.active) dot(u, v, "white", 8);
      if (t.valid) dot(u, v, color, t.active ? 5 : 2.8);
      else {
        const r = t.active ? 6 : 3.5;
        line(
          [
            [u - r, v - r],
            [u + r, v + r],
          ],
          color,
          2,
        );
        line(
          [
            [u - r, v + r],
            [u + r, v - r],
          ],
          color,
          2,
        );
      }
      if (t.active)
        label(
          sides[i] + " " + fmt(t.v),
          u + (u > w / 2 ? -10 : 10),
          Math.max(12, Math.min(h - 24, v + (i ? 18 : -10))),
          color,
          u > w / 2 ? "right" : "left",
        );
      state.tipPoints.push({ u, v, ...t });
    }
  });
  $("scope").textContent = "横軸は長手の二等分回数　／　A 実線　B 破線　× 棄却";
}
function history() {
  const c = prep($("series")),
    { line, label, dot, w, h } = c;
  const title =
    $("mode").value === "minimum"
      ? "支持層の最小 J"
      : $("mode").value === "point"
        ? "指定した幅の J"
        : "付着縁の隅の J";
  if (onlyTip) return tipHistory(c, title);
  document.querySelector(".summary h2").textContent = title;
  const sidesData = [0, 1].map((i) =>
    state.frames.map((f) => vol(select(f[i], i).shape)),
  );
  const { x, y } = axes(c, limits(sidesData.flat()));
  const count = state.frames.length;
  const cx = (j) => x(count === 1 ? 0.5 : j / (count - 1));
  const ticks = [];
  for (let j = 0; j < count; j++) {
    const f = state.frames[j][0];
    if ([0, 45, 90].includes(f.angle)) ticks.push(j);
  }
  for (const j of ticks) {
    const a = state.frames[j][0];
    line(
      [
        [cx(j), 13],
        [cx(j), h - 24],
      ],
      "#dce6eb",
    );
    label(
      w < 495 ? a.angle + "°" : pose(a),
      cx(j),
      h - 4,
      sub,
      count > 1 && j === count - 1
        ? "right"
        : count > 1 && j === 0
          ? "left"
          : "center",
    );
  }
  line(
    [
      [cx(state.step), 10],
      [cx(state.step), h - 22],
    ],
    ink,
    1.2,
    [4, 3],
  );
  for (const [i, seq] of sidesData.entries()) {
    const color = i ? blue : teal,
      points = seq.map((v, j) => [cx(j), y(v)]);
    if (count > 1) line(points, color, 2, i ? [6, 3] : []);
    const pt = points[state.step];
    dot(...pt, "white", 6);
    dot(...pt, color, 4.5 - i);
    const other = sidesData[1 - i][state.step],
      v = seq[state.step];
    const above = v === other ? !i : v > other;
    const align = pt[0] > w / 2 ? "right" : "left",
      u = pt[0] + (align === "right" ? -9 : 9);
    const level = Math.max(12, Math.min(h - 25, pt[1] + (above ? -9 : 18)));
    c.g.fillStyle = "rgba(255,255,255,.9)";
    c.g.fillRect(align === "right" ? u - 56 : u - 3, level - 11, 59, 15);
    label(sides[i] + " " + fmt(v), u, level, color, align);
  }
  $("scope").textContent =
    count === 1
      ? "共通の 90° のみ"
      : "A 実線　B 破線　／　横軸は指定姿勢の順番";
}

function qCell(k, val, special = false) {
  const d = document.createElement("div");
  const a = document.createElement("span"),
    b = document.createElement("strong");
  a.textContent = k;
  b.textContent = val;
  if (special) b.className = "warn";
  d.append(a, b);
  return d;
}
function render() {
  const pair = state.frames[state.step];
  $("step").value = state.step;
  $("angle").textContent = pose(pair[0]);
  $("pick").hidden = $("mode").value !== "point";
  $("width").textContent = pct(+$("across").value / +$("across").max);
  $("prev").disabled = state.step === 0;
  $("next").disabled = state.step === state.frames.length - 1;
  $("same").textContent = state.linked ? "両側の照合を解除" : "接着面の両側";
  $("same").setAttribute("aria-pressed", String(state.linked));
  $("lowest").textContent =
    $("mode").value === "minimum" ? "左の最小 J" : "指定点の最小 J";
  state.shown = pair.map(select);
  const range = limits(pair.flatMap((f) => f.edge.flatMap(edgeJ)));
  panels.forEach((p, i) => {
    const f = pair[i],
      m = state.models[i],
      q = m.settings;
    const { shape: v, point, at, j, paired } = state.shown[i];
    const [a, b, , s, t, h] = v,
      stretch = Math.hypot(s, t, h),
      tilt = (Math.atan2(Math.hypot(s, t), h) * 180) / Math.PI;
    const area = a * b,
      J = area * h;
    const label = paired ? "中央索" : "支持層";
    p.status.textContent = q.accepted ? "単独検査を通過" : "棄却・診断用";
    p.status.classList.toggle("rejected", !q.accepted);
    p.config.textContent =
      label +
      "　T" +
      (q.fine_layers || q.layers + 2 * (q.tendon_depth || q.tip_depth)) +
      " S" +
      (q.fine_support || q.support + 2 * q.tip_depth) +
      "　" +
      q.rule +
      "　" +
      (q.model === "whole" ? "全体解" : "端面変位を指定");
    p.equation.replaceChildren(
      qCell("体積比 J", fmt(J), J <= 0),
      qCell("面積比", fmt(area)),
      qCell("材料線の長さ", fmt(stretch)),
      qCell("傾きの余弦", fmt(h / stretch)),
    );
    p.numbers.replaceChildren();
    for (const [key, qty] of [
      ["傾き", fmt(tilt, 1) + "°"],
      ["厚さ倍率", fmt(h)],
      ["長手成分", fmt(s)],
      ["幅成分", fmt(t)],
      ["面の長手倍率", fmt(a)],
      ["面内の直交倍率", fmt(b)],
    ]) {
      const d = qCell(key, qty);
      if (key === "傾き") d.lastChild.classList.add("orange");
      p.numbers.appendChild(d);
    }
    p.sample.textContent = "破線　基準　／　橙　元の法線の像　／　紺　高さ";
    const spot =
      $("mode").value === "minimum"
        ? "支持層の最小点　要素 " + f.element
        : label +
          "の付着縁　幅要素 " +
          (Math.floor(j / 2) + 1) +
          "・" +
          (j % 2 ? "終点" : "始点");
    const first = document.createElement("span"),
      second = document.createElement("span");
    first.textContent = spot + "　／　J " + fmt(J, 6);
    second.textContent =
      "幅 " +
      pct(point[0]) +
      "　骨側から " +
      pct(point[1]) +
      "　近位縁から " +
      pct(point[2]);
    p.locator.replaceChildren(first, second);
    drawEdge(p, f, j, range);
    const [lo, hi] = edgeJ(f.edge[j]);
    p.edgeValues.textContent =
      ($("mode").value === "minimum" ? "稜線の最小点" : "稜線の選択点") +
      "　幅 " +
      pct(at) +
      "　支持層 " +
      fmt(lo, 4) +
      "　中央索 " +
      fmt(hi, 4);
  });
  drawCubes();
  history();
}
function match(options) {
  let found = data.findIndex((item) => {
    let u = item.settings;
    return (
      u.accepted &&
      u.model === "local" &&
      u.rule === "gauss4" &&
      u.recess === 0.25 &&
      u.layers === 4 &&
      u.support === 4 &&
      u.width === 1 &&
      u.compression === 2 &&
      options(item)
    );
  });
  return found;
}
const onlyTip =
  data.some((u) => u.settings.tip) && data.every((u) => u.frames.length === 1);
if (onlyTip) {
  const edgeWidth = [8, 16].map((w) =>
    data.findIndex(
      ({ settings: c }) =>
        c.accepted &&
        c.wall_shared &&
        c.wall_density === 4 &&
        c.tip === 4 &&
        !c.contact_split &&
        c.tip_depth === 2 &&
        c.wall_depth === 2 &&
        c.width === w &&
        c.interior === 1 &&
        c.length === 2 &&
        c.compression === 2 &&
        c.distortion === 0.25 &&
        c.recess === 0.25 &&
        c.grade === "bone" &&
        c.profile === "proximal" &&
        !c.resample_wall,
    ),
  );
  if (edgeWidth.every((i) => i >= 0)) {
    $("edgeWidth").hidden = false;
    $("edgeWidth").onclick = () => {
      state.linked = false;
      $("mode").value = "point";
      setModels(edgeWidth);
      $("across").value = (Number($("across").max) * 31) / 32;
      $("side").value = "1";
      render();
    };
  }
  $("compare").hidden = !data.some((m) => m.settings.wall_contact);
  $("compare").textContent = "自由壁の接触を比較";
  document.querySelector(".transport").hidden = true;
  $("series").setAttribute(
    "aria-label",
    "長手方向の二等分回数と体積比。点を押すと表示を変更",
  );
  document.querySelector(".summary .note").textContent =
    "点を押すと対応する側の格子を選べます。二等分で変わるのは付着縁に接する長手方向の区間です。棄却した条件は結線していません。支持層の最小点は格子により移動します。";
}
function preset(mode) {
  if (onlyTip) {
    const base = (n, d = 0, k = 0, wall = 0) =>
      data.findIndex((item) => {
        const s = item.settings;
        return (
          s.tip === n &&
          s.tip_depth === d &&
          s.wall_depth === k &&
          s.wall_contact === wall
        );
      });
    let left = base(0),
      right = base(6, 1, 1);
    if (mode === "bend") {
      left = base(6, 2);
      right = base(6, 2, 0, 1);
    }
    if (left < 0) left = 0;
    if (right < 0) right = Math.min(data.length - 1, left + 1);
    state.linked = false;
    $("mode").value = "minimum";
    setModels([left, right], mode);
    return;
  }
  const first = match(
    (r) =>
      r.settings.length === 32 &&
      r.settings.distortion === 0 &&
      r.frames.length > 1,
  );
  let right = match(
    (r) =>
      r.settings.length === 32 &&
      r.settings.distortion === 1 &&
      r.frames.length > 1,
  );
  if (mode === "bend" || right < 0)
    right = match(
      (r) => r.settings.length === 32 && r.settings.distortion === 1,
    );
  const i = first >= 0 ? first : 0;
  state.linked = false;
  $("mode").value = "minimum";
  if (mode === "min" && right >= 0 && data[right].frames.length === 1)
    right = match(
      (r) =>
        r.settings.length === 16 &&
        r.settings.distortion === 0 &&
        r.frames.length > 1,
    );
  setModels([i, right >= 0 ? right : Math.min(data.length - 1, i + 1)], mode);
}
$("inventory").textContent =
  data.length +
  " 条件　" +
  data.reduce((n, m) => m.frames.length + n, 0).toLocaleString("ja-JP") +
  " 状態";
$("mode").onchange = () => {
  if ($("mode").value === "minimum") state.linked = false;
  render();
};
$("same").onclick = () => {
  state.linked = !state.linked;
  if (state.linked) {
    state.previousModels = panels.map((p) => Number(p.model.value));
    if ($("mode").value === "minimum") $("mode").value = "rim";
    const i = Number(panels[0].model.value);
    setModels([i, i]);
  } else setModels(state.previousModels);
};
$("compare").onclick = () => preset("bend");
$("reset").onclick = () => {
  resetAngle();
  preset("min");
};
$("across").oninput = render;
$("side").onchange = render;
$("prev").onclick = () => go(state.step - 1);
$("next").onclick = () => go(state.step + 1);
$("step").oninput = () => go(+$("step").value);
$("play").onclick = () => {
  if (state.timer !== null) {
    stop();
    return;
  }
  $("play").textContent = "停止";
  state.timer = setInterval(() => {
    state.step = (state.step + 1) % state.frames.length;
    render();
  }, 155);
};
$("series").onclick = (e) => {
  const r = $("series").getBoundingClientRect();
  if (onlyTip) {
    const dist = (q) =>
      Math.hypot(e.clientX - r.left - q.u, e.clientY - r.top - q.v);
    const hit = state.tipPoints[argmin(state.tipPoints, dist)];
    if (hit && dist(hit) < 18) {
      const indexes = panels.map((p) => Number(p.model.value));
      if (state.linked) indexes.fill(hit.k);
      else indexes[hit.i] = hit.k;
      setModels(indexes);
    }
    return;
  }
  go(
    Math.round(
      ((e.clientX - r.left - 40) / (r.width - 51)) * (state.frames.length - 1),
    ),
  );
};
$("bend").onclick = () => go(state.frames.findIndex((r) => r[0].angle === 90));
$("lowest").onclick = () =>
  go(argmin(state.frames, (r) => vol(select(r[0], 0).shape)));
document.addEventListener("keydown", (e) => {
  if (
    /^(INPUT|SELECT|BUTTON)$/.test(e.target.tagName) ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey ||
    e.shiftKey
  )
    return;
  if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault();
    go(state.step + (e.key === "ArrowLeft" ? -1 : 1));
  }
});
$("download").onclick = () => {
  const keys = [
    "profile",
    "grade",
    "recess",
    "compression",
    "distortion",
    "rule",
    "order",
    "p2_order",
    "penalty",
    "width",
    "interior",
    "contact_split",
    "length",
    "tip",
    "tip_depth",
    "tendon_depth",
    "wall_depth",
    "resample_wall",
    "shape_depth",
    "matrix_depth",
    "fiber_depth",
    "wall_contact",
    "wall_shared",
    "wall_density",
    "edge_density",
    "width_density",
    "side_edges",
    "fan_ridges",
    "wall_transverse",
    "continuous_rim",
    "closing_only",
    "tendon_edges",
    "track_active",
    "early_edges",
    "free_stations",
    "predictor",
  ];
  let rows = [
    [
      "panel",
      "source_sha256",
      "accepted",
      "grid_tendon",
      "grid_support",
      ...keys,
      "phase",
      "angle_deg",
      "step",
      "mode",
      "location",
      "across",
      "depth",
      "from_rim",
      "cell",
      "corner",
      "axial",
      "transverse",
      "planar_shear",
      "axial_shear",
      "transverse_shear",
      "thickness",
      "area",
      "normal_stretch",
      "tilt_deg",
      "J",
      "minimum_lower_J",
      "support_edge_J",
      "tendon_edge_J",
    ],
  ];
  for (const pair of state.frames)
    pair.forEach((f, i) => {
      const m = state.models[i],
        u = select(f, i),
        v = u.shape,
        t = $("mode").value === "minimum";
      rows.push([
        sides[i],
        m.source,
        m.settings.accepted,
        m.settings.fine_layers ||
          m.settings.layers +
            2 * (m.settings.tendon_depth || m.settings.tip_depth),
        m.settings.fine_support ||
          m.settings.support + 2 * m.settings.tip_depth,
        ...keys.map((k) =>
          k === "interior" ? m.settings[k] || m.settings.width : m.settings[k],
        ),
        f.phase,
        f.angle,
        f.step,
        $("mode").value,
        u.paired ? "central" : "support",
        ...u.point,
        t ? f.element : Math.floor(u.j / 2) + 1,
        t ? "" : u.j % 2,
        ...v,
        v[0] * v[1],
        Math.hypot(...v.slice(3)),
        (Math.atan2(Math.hypot(v[3], v[4]), v[5]) * 180) / Math.PI,
        vol(v),
        f.lower,
        ...edgeJ(f.edge[u.j]),
      ]);
    });
  if (rows.some((row) => row.length !== rows[0].length))
    throw new Error("出力する列とデータが一致しません");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([rows.map((r) => r.join(",")).join("\n") + "\n"], {
      type: "text/csv",
    }),
  );
  a.download = "pip-attachment-gradient.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1200);
};
preset("min");
window.addEventListener("resize", render);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
