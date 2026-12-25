"use strict";
// The geometry comes from the recorded FEM states. No animation tween or new solve.
const $ = (id) => document.getElementById(id);
const records = JSON.parse($("data").textContent);
const comparingMeshes = records.length > 0 && records.every((r) => r.solid);
const cs = getComputedStyle(document.documentElement);
const token = (name) => cs.getPropertyValue("--" + name).trim();
const ink = token("ink"),
  muted = token("muted"),
  line = token("line");
const blue = token("deep"),
  teal = token("superficial"),
  purple = token("sheath"),
  red = token("force");
const tissue = {
  deep: ["深側の腱", blue],
  superficial: ["浅側の腱", teal],
  sheath: ["腱鞘", purple],
  strip: ["中央の膜", teal],
  upper: ["上板", purple],
  lower: ["下板", blue],
};
const names = {
  pull: "腱を引く",
  unloaded: "無荷重",
  "no-pair": "腱同士を離す",
  "no-sheath": "腱鞘を離す",
  frictionless: "両接触面の摩擦なし",
  squeeze: "両面圧縮",
  offset: "両面圧縮と上下移動",
  opposed: "両面の逆向き滑走",
  free: "両面の逆向き滑走・摩擦なし",
};
const optionText = (r) => {
  const c = r.case,
    pull = c.test === "F09" && c.variant !== "unloaded";
  return [
    c.test,
    names[c.variant],
    c.pulley_primary === "tendon" ? "浅側腱を主面" : "",
    pull ? c.pull_n.toFixed(2) + " N" : "",
    c.cycles > 1 ? c.cycles + " 周期" : "",
    c.sheath_layers ? "腱鞘のみ立体 " + c.sheath_layers + " 層" : "",
    Math.abs(c.dt * c.steps - 0.096) > 1e-9 ? format(c.dt * c.steps * 1000, 2) + " ms/周期" : "",
    c.test === "F09" && c.contact_scale !== 2 ? "ペナルティ " + c.contact_scale + "倍" : "",
    c.vreg !== null ? "正則化 " + c.vreg + " mm/s" : "",
    c.sheath_scale !== 1 ? "腱鞘の剛性 " + c.sheath_scale + "倍" : "",
    c.damping_s !== 240 ? "減衰 " + c.damping_s + "/s" : "",
    c.variant === "pull" && (c.tendon_mu !== 0.08 || c.sheath_mu !== 0.08)
      ? "腱間 μ " + c.tendon_mu + "・腱鞘 μ " + c.sheath_mu
      : "",
    (comparingMeshes
      ? r.elements.toLocaleString("ja-JP") + " 要素"
      : ["粗", "中", "細", "細分 3", "細分 4"][c.level]) +
      "・" +
      format(c.dt * 1000, 3) +
      " ms",
  ]
    .filter(Boolean)
    .join("　");
};
function format(n, digits) {
  const n1 = Math.abs(n) < 0.5 * 10 ** -digits ? 0 : n;
  return String(Number(n1.toFixed(digits)));
}
function toRGB(css) {
  return [1, 3, 5].map((i) => parseInt(css.slice(i, i + 2), 16) / 255);
}
const point = (p, f, side, i) => {
  const base = ((f * 2 + side) * p.rows * p.cols + i) * 3;
  return [p.xyz[base], p.xyz[base + 1], p.xyz[base + 2]];
};
function blend(a, b, x) {
  return a.map((v, i) => v + (b[i] - v) * x);
}
function shade(x) {
  x = Math.max(0, Math.min(1, x));
  const profile = [
    [196, 216, 231],
    [245, 188, 89],
    [183, 63, 50],
  ];
  return (x < 0.5 ? blend(profile[0], profile[1], x * 2) : blend(profile[1], profile[2], 2 * x - 1)).map(
    (a) => a / 255,
  );
}
function cssColor(c) {
  return "rgb(" + c.map((x) => Math.round(255 * x)).join(",") + ")";
}
async function unpack(encoded) {
  const bytes = Uint8Array.from(atob(encoded), (x) => x.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Float32Array(await new Response(stream).arrayBuffer());
}
function fit(canvas) {
  const box = canvas.getBoundingClientRect(),
    scale = Math.min(devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(box.width * scale)),
    h = Math.max(1, Math.round(box.height * scale));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  return [w / scale, h / scale, scale];
}
function draw2d(canvas) {
  const [w, h, s] = fit(canvas);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(s, 0, 0, s, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = '12px "Cascadia Mono",Consolas,monospace';
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.textBaseline = "middle";
  return [ctx, w, h];
}
function path(ctx, pts) {
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
}
function axis(ctx, x, y, dx, dy, label, color) {
  const n = Math.hypot(dx, dy) || 1;
  const ux = dx / n,
    uy = dy / n,
    px = x + dx,
    py = y + dy;
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = 1.6;
  path(ctx, [
    [x, y],
    [px, py],
    [px - ux * 5 - uy * 3, py - uy * 5 + ux * 3],
    [px, py],
    [px - ux * 5 + uy * 3, py - uy * 5 - ux * 3],
  ]);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillText(label, px + ux * 10, py + uy * 10);
}

function pullArrow(ctx, w, h, x, y, vx, vy) {
  const f = state.series.applied_N[idx];
  const norm = Math.hypot(vx, vy);
  if (f < 1e-5 || norm < 0.06 || x < 5 || x > w - 5 || y < 5 || y > h - 5) return;
  const ux = vx / norm,
    uy = vy / norm;
  const margin = (coord, span, dir) =>
    dir === 0 ? Infinity : (dir > 0 ? span - 6 - coord : coord - 6) / Math.abs(dir);
  const length = Math.min(15 + Math.min(1.2, f) * 38, margin(x, w, ux), margin(y, h, uy));
  if (length < 10) return;
  ctx.save();
  axis(ctx, x, y, ux * length, uy * length, "", red);
  ctx.beginPath();
  ctx.arc(x, y, 3.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.lineWidth = 1.4;
  ctx.strokeStyle = "white";
  ctx.stroke();
  const tx = Math.max(45, Math.min(w - 45, x + ux * length * 0.5));
  const ty = Math.min(h - 15, Math.max(15, y + uy * length * 0.5 + (uy >= 0 ? 20 : -20)));
  ctx.fillStyle = "#ffffffee";
  ctx.fillRect(tx - 40, ty - 10, 80, 20);
  ctx.fillStyle = red;
  ctx.font = 'bold 13px "Cascadia Mono",Consolas,monospace';
  ctx.fillText(f.toFixed(3) + " N", tx, ty);
  ctx.restore();
}

// Use the same shell top and back vertices to build the two surfaces and the rims.
function triangles(part) {
  const { cols: n, rows: m } = part,
    off = n * m,
    result = [];
  function face(a, b, c, d, edge = false) {
    // Each triangle contributes its first two edges. Omit the rendering diagonal of the Q4.
    result.push([a, b, c, edge], [c, d, a, edge]);
  }
  for (let j = 0; j < m - 1; j++)
    for (let i = 0; i < n - 1; i++) {
      const k = j * n + i,
        r = k + off;
      face(k, k + 1, k + n + 1, k + n);
      face(r, r + n, r + n + 1, r + 1);
      if (i === 0) face(k, k + n, r + n, r, true);
      if (i === n - 2) face(k + 1, r + 1, r + n + 1, k + n + 1, true);
      if (j === 0) face(k, r, r + 1, k + 1, true);
      if (j === m - 2) face(k + n, k + n + 1, r + n + 1, r + n, true);
    }
  return result;
}

let state = null,
  reference = null,
  idx = 0,
  profile = "overview",
  camera = "3d",
  hidden = new Set(),
  plots = [];
let yaw = -0.41,
  pitch = 0.43,
  zoom = 1,
  tokenId = 0,
  playing = false,
  raf = 0;
let glView = null;
const mainCanvas = $("solid");
function createGL(canvas) {
  const gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: true });
  if (!gl) return null;
  const program = gl.createProgram();
  const compile = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program, shader);
  };
  compile(
    gl.VERTEX_SHADER,
    "attribute vec3 pos;attribute vec3 rgb; varying vec3 col;void main(){gl_Position=vec4(pos,1.0);col=rgb;}",
  );
  compile(
    gl.FRAGMENT_SHADER,
    "precision mediump float; varying vec3 col; void main(){gl_FragColor=vec4(col,1.0);}",
  );
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error("WebGL link");
  gl.useProgram(program);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  for (const [name, offset] of [
    ["pos", 0],
    ["rgb", 12],
  ]) {
    const loc = gl.getAttribLocation(program, name);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 24, offset);
  }
  gl.enable(gl.DEPTH_TEST);
  gl.depthFunc(gl.LEQUAL);
  return function render() {
    const [w, h] = fit(canvas);
    const [guides] = draw2d($("forceGuide"));
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(237 / 255, 244 / 255, 248 / 255, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const co = Math.cos(yaw),
      si = Math.sin(yaw),
      cp = Math.cos(pitch),
      sp = Math.sin(pitch);
    const scale =
      zoom *
      Math.min(
        (w - 35) / (state.width * Math.abs(co) + 6 * Math.abs(si)),
        (h - 30) / ((state.width * Math.abs(si) + 6 * Math.abs(co)) * Math.abs(sp) + state.height * cp),
      );
    const vertices = [],
      mesh = [];
    for (const part of state.parts) {
      if (hidden.has(part.id)) continue;
      const count = part.rows * part.cols * 2,
        v = [],
        colors = [];
      const base = toRGB(tissue[part.id][1]);
      for (let i = 0; i < count; i++) {
        const p = (idx * count + i) * 3;
        const x = part.xyz[p] - 10,
          y = part.xyz[p + 1],
          z = part.xyz[p + 2] - state.zCenter;
        const xx = x * co + y * si,
          yy = y * co - x * si;
        v.push([(xx * scale * 2) / w, ((yy * sp + z * cp) * scale * 2) / h, (yy * cp - z * sp) / 30]);
        colors.push($("heat").checked ? shade(part.forces[idx * count + i] / state.maxLoad) : base);
      }
      if (part.id === "deep") {
        // The distributed load acts on both sides of the proximal edge.
        let x = 0,
          y = 0;
        for (let row = 0; row < part.rows; row++) {
          const weight = (row === 0 || row === part.rows - 1 ? 0.5 : 1) / (part.rows - 1);
          const p = blend(v[row * part.cols], v[count / 2 + row * part.cols], 0.5);
          x += weight * p[0];
          y += weight * p[1];
        }
        pullArrow(guides, w, h, ((x + 1) * w) / 2, ((1 - y) * h) / 2, -co, -si * sp);
      }
      for (const [a, b, c, edge] of part.faces) {
        const P = v[a],
          Q = v[b],
          R = v[c];
        const dx = [(Q[0] - P[0]) * w, (Q[1] - P[1]) * h, (Q[2] - P[2]) * 60 * scale];
        const dy = [(R[0] - P[0]) * w, (R[1] - P[1]) * h, (R[2] - P[2]) * 60 * scale];
        const nx = dx[1] * dy[2] - dx[2] * dy[1],
          ny = dx[2] * dy[0] - dx[0] * dy[2],
          nz = dx[0] * dy[1] - dx[1] * dy[0];
        const light = 0.7 + 0.36 * Math.abs((-0.3 * nx + 0.5 * ny - 0.8 * nz) / (Math.hypot(nx, ny, nz) || 1));
        const brightness = $("heat").checked ? (edge ? 0.84 : 1) : light * (edge ? 0.87 : 1);
        for (const j of [a, b, c]) {
          const rgb = colors[j];
          vertices.push(...v[j], rgb[0] * brightness, rgb[1] * brightness, rgb[2] * brightness);
        }
        if (!edge && !$("heat").checked) {
          for (const j of [a, b, b, c]) {
            const rgb = colors[j];
            mesh.push(...v[j], ...rgb.map((k) => k * 0.55 + 0.34));
          }
        }
      }
    }
    function batch(data, type) {
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
      gl.drawArrays(type, 0, data.length / 6);
    }
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1, 1);
    batch(vertices, gl.TRIANGLES);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    if (mesh.length) batch(mesh, gl.LINES);
  };
}

// Intersect deformed grid edges with x=10 mm (cross) or y=0 mm (side).
function contour(part, frame, cross, side) {
  const [rows, cols] = cross ? [part.rows, part.cols] : [part.cols, part.rows];
  const at = cross ? 10 : 0,
    axis = cross ? 0 : 1;
  const index = (r, c) => (cross ? r * cols + c : c * rows + r);
  const line = [];
  for (let i = 0; i < rows; i++) {
    let j = 0,
      p = point(part, frame, side, index(i, 0));
    while (j < cols - 1) {
      const q = point(part, frame, side, index(i, j + 1));
      if ((p[axis] - at) * (q[axis] - at) <= 1e-12) {
        const t = Math.max(0, Math.min(1, (at - p[axis]) / (q[axis] - p[axis] || 1)));
        const hit = blend(p, q, t);
        const base = (2 * frame + side) * part.rows * part.cols;
        const force = (1 - t) * part.forces[base + index(i, j)] + t * part.forces[base + index(i, j + 1)];
        line.push([hit[1 - axis], hit[2], force]);
        break;
      }
      j++;
      p = q;
    }
  }
  return line;
}
function section(canvas, cross) {
  const [ctx, w, h] = draw2d(canvas);
  const useHeat = camera !== "material" && $("heat").checked;
  const range = cross ? 6 : state.width,
    mid = cross ? 0 : 10;
  const s = Math.min((w - 48) / range, (h - 49) / state.height);
  const pos = ([a, b]) => [w / 2 + s * (a - mid), h / 2 - s * (b - state.zCenter)];
  const base = pos([mid, 0])[1];
  ctx.strokeStyle = line;
  ctx.lineWidth = 1;
  ctx.setLineDash([2, 4]);
  path(ctx, [
    [w / 2, 9],
    [w / 2, h - 24],
  ]);
  ctx.stroke();
  path(ctx, [
    [14, base],
    [w - 14, base],
  ]);
  ctx.stroke();
  ctx.setLineDash([]);
  for (const part of state.parts) {
    if (camera !== "material" && camera !== "faces" && hidden.has(part.id)) continue;
    const color = tissue[part.id][1];
    const upper = contour(part, idx, cross, 0),
      lower = contour(part, idx, cross, 1);
    if (!upper.length || !lower.length) continue;
    const loop = [...upper, ...lower.slice().reverse()];
    path(ctx, loop.map(pos));
    ctx.closePath();
    ctx.lineWidth = 1.3;
    ctx.fillStyle = color + "bb";
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.stroke();
    for (const points of [upper, lower]) {
      for (const q of points) {
        const [x, y] = pos(q);
        ctx.beginPath();
        ctx.arc(x, y, useHeat ? 3 : 1.6, 0, Math.PI * 2);
        ctx.fillStyle = useHeat ? cssColor(shade(q[2] / state.maxLoad)) : color;
        ctx.fill();
      }
    }
    if (part.id === "sheath" && cross) {
      for (const x of [0, upper.length - 1]) {
        const [ax, ay] = pos(blend(upper[x], lower[x], 0.5));
        ctx.fillStyle = ink;
        ctx.fillRect(ax - 3, ay - 7, 6, 14);
      }
    }
    if ($("initial").checked) {
      const p = contour(part, 0, cross, 0),
        q = contour(part, 0, cross, 1);
      ctx.lineWidth = 1;
      ctx.strokeStyle = muted;
      ctx.setLineDash([3, 4]);
      path(ctx, [...p, ...q.reverse()].map(pos));
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  const unit = s > 30 ? 1 : 2;
  ctx.strokeStyle = ctx.fillStyle = muted;
  ctx.lineWidth = 1;
  ctx.textAlign = "left";
  path(ctx, [
    [14, h - 19],
    [14, h - 14],
    [14 + unit * s, h - 14],
    [14 + unit * s, h - 19],
  ]);
  ctx.stroke();
  ctx.fillText(unit + " mm", 20 + unit * s, h - 15);
  if (!cross && state.case.test === "F09" && !hidden.has("deep")) {
    const deep = state.parts.find((p) => p.id === "deep");
    const [x, y] = pos(blend(contour(deep, idx, false, 0)[0], contour(deep, idx, false, 1)[0], 0.5));
    pullArrow(ctx, w, h, x, y, -1, 0);
  }
  if (!cross && state.case.test === "F08" && idx > 0) {
    for (const [key, sign] of [
      ["upper", -1],
      ["lower", 1],
    ]) {
      if (hidden.has(key)) continue;
      const a = state.series[key + "_plate_x_mm"];
      const d = a[idx] - a[idx - 1];
      if (Math.abs(d) > 1e-7)
        axis(ctx, w / 2, base + sign * 0.74 * s, Math.sign(d) * Math.min(w / 4, 45), 0, "", "white");
    }
  }
  ctx.textAlign = "right";
  ctx.fillStyle = muted;

  ctx.fillText(cross ? "y →   z ↑" : "x →   z ↑", w - 14, h - 15);
}

// The same material coordinates on both faces. Nodal loads are not pressure.
let probeIndex = 0,
  sites = [];
const sharedPart = () => state.parts.find((p) => p.shared);
function probeForce(p, frame, side, axis) {
  const index = (frame * 2 + side) * p.rows * p.cols + probeIndex;
  return p.contact[3 * index + axis];
}
const faceCanvas = $("faceMap");
faceCanvas.onpointerdown = (e) => {
  const rect = faceCanvas.getBoundingClientRect();
  const x = e.clientX - rect.left,
    y = e.clientY - rect.top;
  let best = Infinity;
  for (const [i, u, v] of sites) {
    const distance = (u - x) ** 2 + (v - y) ** 2;
    if (distance < best) {
      probeIndex = i;
      best = distance;
    }
  }
  faceMap();
};
faceCanvas.onkeydown = (e) => {
  const p = sharedPart();
  let x = probeIndex % p.cols,
    y = Math.floor(probeIndex / p.cols);
  if (e.key === "ArrowLeft") x = Math.max(0, x - 1);
  else if (e.key === "ArrowRight") x = Math.min(p.cols - 1, x + 1);
  else if (e.key === "ArrowUp") y = Math.min(p.rows - 1, y + 1);
  else if (e.key === "ArrowDown") y = Math.max(0, y - 1);
  else return;
  e.preventDefault();
  e.stopPropagation();
  probeIndex = y * p.cols + x;
  faceMap();
};
function faceMap() {
  const [ctx, w, h] = draw2d(faceCanvas);
  if (w < 50 || h < 100) return;
  const isTendon = state.case.test === "F09";
  const p = sharedPart();
  const n = p.rows * p.cols;
  sites = [];
  $("node").textContent = "節点 " + (p.first_node + probeIndex);
  const unit = Math.min((w - 38) / 21, (h / 2 - 39) / (isTendon ? 3.4 : 4.4));
  const project = (side, k) => {
    const q = point(p, idx, side, k);
    return [w / 2 + (q[0] - 10) * unit, h * (side ? 0.75 : 0.25) + 12 - q[1] * unit];
  };
  const load = (side, k) => p.forces[(idx * 2 + side) * n + k];
  for (const side of [0, 1]) {
    ctx.fillStyle = ink;
    ctx.textAlign = "left";
    ctx.font = 'bold 13px "Yu Gothic UI",sans-serif';
    const txt = side
      ? isTendon
        ? "下面  ·  深側の腱から"
        : "下面  ·  下板から"
      : isTendon
        ? "上面  ·  腱鞘から"
        : "上面  ·  上板から";
    ctx.fillText(txt, 17, (h * side) / 2 + 15);
    for (let j = 0; j < p.rows - 1; j++)
      for (let i = 0; i < p.cols - 1; i++) {
        const k = j * p.cols + i;
        const ids = [k, k + 1, k + 1 + p.cols, k + p.cols];
        path(
          ctx,
          ids.map((l) => project(side, l)),
        );
        ctx.closePath();
        ctx.fillStyle = cssColor(shade(ids.reduce((a, l) => a + load(side, l), 0) / (4 * state.maxLoad)));
        ctx.fill();
        ctx.lineWidth = 0.75;
        ctx.strokeStyle = "#f5f8fb";
        ctx.stroke();
      }
    for (let k = 0; k < n; k++) {
      const [x, y] = project(side, k);
      sites.push([k, x, y]);
      const shared = p.dual[idx * n + k];
      ctx.beginPath();
      ctx.arc(x, y, Math.min(5, ((unit * 3.6) / p.rows) * 0.32), 0, Math.PI * 2);
      ctx.fillStyle = cssColor(shade(load(side, k) / state.maxLoad));
      ctx.fill();
      if (shared) {
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
    const [x, y] = project(side, probeIndex);
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 4;
    ctx.strokeRect(x - 7, y - 7, 14, 14);
    ctx.strokeStyle = red;
    ctx.lineWidth = 2;
    ctx.strokeRect(x - 7, y - 7, 14, 14);
    const mN = (axis) => format(1000 * probeForce(p, idx, side, axis), 3);
    $(side ? "back" : "front").textContent =
      (side ? "下面" : "上面") + "  Fx " + mN(0) + "  Fz " + mN(2) + " mN";
  }
}

// Material coordinates stay fixed while the geometry in the cross section moves.
const localCanvas = $("materialMap");
let localSelection = { id: "sheath", index: 0 },
  boxes = [];
const localPart = () => state.parts.find((p) => p.id === localSelection.id);
const cellValue = (p, i, field) => p[field][i * (p.rows - 1) * (p.cols - 1) + localSelection.index];
function materialMap() {
  const [ctx, w, h] = draw2d(localCanvas);
  if (w < 120 || h < 100) return;
  const stacked = w < 530;
  const left = stacked ? w : Math.round(w * 0.61),
    half = stacked ? Math.round(h * 0.25) : h / 2;
  boxes = [];
  const colors = [
    [48, 119, 181],
    [249, 250, 247],
    [205, 71, 38],
  ];
  function heat(amount) {
    const sign = amount < 0 ? 0 : 2;
    return cssColor(blend(colors[1], colors[sign], Math.min(1, Math.abs(amount))).map((v) => v / 255));
  }
  function panel(id, x, y, width, height) {
    const p = state.parts.find((part) => part.id === id);
    const band = id === "sheath",
      field = band ? "strain" : "stress";
    const amp = band ? 100 : 1,
      limit = p.limit * amp;
    const cols = p.cols - 1,
      rows = p.rows - 1;
    const first = point(p, 0, 0, 0),
      last = point(p, 0, 0, p.cols * p.rows - 1);
    const aspect = (last[0] - first[0]) / (last[1] - first[1]);
    const bw = Math.min(width - 30, (height - 44) * aspect),
      bh = bw / aspect;
    const x0 = x + (width - bw) / 2,
      y0 = y + 32 + (height - 40 - bh) / 2;
    const dx = bw / cols,
      dy = bh / rows;
    boxes.push({ id, x0, y0, dx, dy, cols, rows });
    ctx.textAlign = "left";
    ctx.fillStyle = ink;
    ctx.font = 'bold 13px "Yu Gothic UI",sans-serif';
    ctx.fillText(tissue[id][0] + " · " + (band ? "幅方向の伸び率" : "軸応力"), x + 14, y + 15);
    ctx.textAlign = "right";
    ctx.fillStyle = muted;
    ctx.font = '12px "Cascadia Mono",Consolas,monospace';
    const unit = band ? "%" : " MPa";
    const label = "±" + format(limit, band ? 2 : 4) + unit;
    const barEnd = x + width - 22 - ctx.measureText(label).width;
    ctx.fillText(label, x + width - 14, y + 15);
    if (barEnd > x + 236) {
      const bar = ctx.createLinearGradient(barEnd - 66, 0, barEnd, 0);
      for (const v of [-1, 0, 1]) bar.addColorStop((v + 1) / 2, heat(v));
      ctx.fillStyle = bar;
      ctx.fillRect(barEnd - 66, y + 10, 66, 10);
    }
    for (let j = 0; j < rows; j++)
      for (let i = 0; i < cols; i++) {
        const cell = j * cols + i;
        const value = p[field][idx * cols * rows + cell];
        const px = x0 + i * dx,
          py = y0 + (rows - 1 - j) * dy;
        ctx.fillStyle = heat(value / p.limit);
        ctx.fillRect(px, py, dx + 0.5, dy + 0.5);
        ctx.strokeStyle = "#142d4328";
        ctx.lineWidth = 0.65;
        ctx.strokeRect(px, py, dx, dy);
      }
    if (id === localSelection.id) {
      const i = localSelection.index % cols,
        j = Math.floor(localSelection.index / cols);
      const px = x0 + i * dx,
        py = y0 + (rows - 1 - j) * dy;
      ctx.strokeStyle = "white";
      ctx.lineWidth = 4;
      ctx.strokeRect(px, py, dx, dy);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(px, py, dx, dy);
    }
  }
  panel("deep", 0, 0, left, half);
  panel("superficial", 0, half, left, half);
  if (stacked) panel("sheath", 0, half * 2, w, h - half * 2);
  else panel("sheath", left, 0, w - left, h);
  const p = localPart();
  $("elementId").textContent =
    tissue[p.id][0] +
    (p.local.layers ? "　厚さ " + p.local.layers + " 層平均・下面要素 " : "　要素 ") +
    (p.local.first + localSelection.index);
  $("elementStress").textContent = "軸応力 " + format(cellValue(p, idx, "stress"), 5) + " MPa";
  $("elementStrain").textContent = "伸び率 " + format(cellValue(p, idx, "strain") * 100, 4) + " %";
}
localCanvas.onpointerdown = (e) => {
  const { left, top } = localCanvas.getBoundingClientRect();
  for (const box of boxes) {
    const { x0, y0, dx, dy, cols, rows, id } = box;
    const x = Math.floor((e.clientX - left - x0) / dx),
      y = rows - 1 - Math.floor((e.clientY - top - y0) / dy);
    if (x >= 0 && x < cols && y >= 0 && y < rows) {
      localSelection = { id, index: y * cols + x };
      materialMap();
      return;
    }
  }
};
localCanvas.onkeydown = (e) => {
  const p = localPart(),
    nx = p.cols - 1,
    ny = p.rows - 1;
  let x = localSelection.index % nx,
    y = Math.floor(localSelection.index / nx);
  if (e.key === "PageUp" || e.key === "PageDown") {
    const next = state.parts[(state.parts.indexOf(p) + (e.key === "PageUp" ? 2 : 1)) % 3];
    localSelection = {
      id: next.id,
      index: Math.floor((next.rows - 1) / 2) * (next.cols - 1) + Math.floor((next.cols - 1) / 2),
    };
  } else {
    if (e.key === "ArrowLeft") x = Math.max(0, x - 1);
    else if (e.key === "ArrowRight") x = Math.min(nx - 1, x + 1);
    else if (e.key === "ArrowUp") y = Math.min(ny - 1, y + 1);
    else if (e.key === "ArrowDown") y = Math.max(0, y - 1);
    else return;
    localSelection.index = y * nx + x;
  }
  e.preventDefault();
  e.stopPropagation();
  materialMap();
};

function channels() {
  const a = state.case.test === "F09" ? "tendons" : "upper";
  const b = state.case.test === "F09" ? "pulley" : "lower";
  const pair = (key) => [
    [a + "_" + key, a === "tendons" ? "腱同士" : "上面", teal],
    [b + "_" + key, b === "pulley" ? "腱と腱鞘" : "下面", purple],
  ];
  const distance = pair(state.case.contact_fields >= 2 ? "slip_path_mm" : "weighted_sliding_mm");
  if (a === "tendons") {
    if (profile === "sliding")
      return [
        ["中央の標点間の相対移動", "mm", 4, pair("marker_dx_mm")],
        ["接触部の累積滑走距離", "mm", 4, distance],
        ["摩擦力の x 成分", "N", 5, pair("Tx_N")],
        ["摩擦の累積損失", "N·mm", 5, pair("friction_N_mm")],
      ];
    if (profile === "contact")
      return [
        [
          "腱鞘の幅方向の伸び率",
          "%",
          3,
          [
            ["sheath_top_strain", "外面", blue, 100],
            ["sheath_bottom_strain", "内面", red, 100],
            ["sheath_mid_strain", "中央", purple, 100],
          ],
        ],
        [
          "厚み中央の持ち上がり",
          "mm",
          4,
          [
            ["deep_lift_mm", "深側", blue],
            ["superficial_lift_mm", "浅側", teal],
            ["sheath_lift_mm", "腱鞘", purple],
          ],
        ],
        ["接触面積の推定", "mm²", 3, pair("area_mm2")],
        ["浅側の腱の鉛直荷重中心 Δx", "mm", 4, pair("load_center_dx_mm")],
      ];
    if (profile === "detail")
      return [
        [
          "平均軸応力",
          "MPa",
          4,
          [
            ["deep_axial_MPa", "深側", blue],
            ["superficial_axial_MPa", "浅側", teal],
            ["sheath_axial_MPa", "腱鞘", purple],
          ],
        ],
        ["摩擦の累積損失", "N·mm", 5, pair("friction_N_mm")],
        ["仕事の収支の残差", "N·mm", 6, [["energy_residual_N_mm", "残差", red]]],
        [
          "外力仕事と弾性エネルギー",
          "N·mm",
          4,
          [
            ["external_work_N_mm", "外力", red],
            ["elastic_energy_N_mm", "弾性", blue],
          ],
        ],
      ];
    return [
      [
        "深側の腱の引張力",
        "N",
        3,
        [
          ["applied_N", "引張端", red],
          ["deep_distal_x_N", "固定端", blue],
        ],
      ],
      ["腱鞘の中央線の伸び率", "%", 3, [["sheath_mid_strain", "厚み中央", purple, 100]]],
      ["法線荷重", "N", 4, pair("normal_N")],
      ["摩擦力の x 成分", "N", 5, pair("Tx_N")],
    ];
  }
  if (profile === "sliding")
    return [
      ["板と膜の相対移動", "mm", 4, pair("relative_mm")],
      ["接触部の累積滑走距離", "mm", 4, distance],
      ["摩擦力の x 成分", "N", 5, pair("Tx_N")],
      ["摩擦の累積損失", "N·mm", 5, pair("friction_N_mm")],
    ];
  if (profile === "detail")
    return [
      ["接触面積", "mm²", 3, pair("area_mm2")],
      ["摩擦の累積損失", "N·mm", 5, pair("friction_N_mm")],
      ["平板の移動量", "mm", 4, pair(state.case.test === "F07" ? "plate_z_mm" : "plate_x_mm")],
      ["接触圧の最大面平均", "MPa", 5, pair("max_face_pressure_MPa")],
    ];
  return [
    ["法線荷重", "N", 4, pair("normal_N")],
    ["摩擦力の x 成分", "N", 5, pair("Tx_N")],
    ["中央の膜の厚み", "mm", 5, [["thickness_mm", "面内平均", teal]], true],
    ["膜の中央面の移動量", "mm", 5, [["mid_shift_mm", "z 方向", blue]]],
  ];
}

function make(tag, parent, text) {
  const el = document.createElement(tag);
  if (text) el.textContent = text;
  parent.appendChild(el);
  return el;
}

// Plot pairs from the same recorded increment. A point can be selected in either branch.
function responseChart(sources, xKey, xTitle, yKey, yTitle, factor, xUnit, yUnit) {
  const card = make("figure", $("plots"));
  card.className = "plot response";
  const caption = make("figcaption", card);
  make("h3", caption, yTitle + " [" + yUnit + "]");
  const label = make("output", caption);
  const canvas = make("canvas", card);
  canvas.setAttribute("aria-label", xTitle + "と" + yTitle + "の関係");
  make("div", card, xTitle + " [" + xUnit + "]").className = "axisTitle";
  const lines = sources.map((r) => ({
    x: r.series[xKey],
    y: r.series[yKey].map((v) => v * factor),
    load: r.series.applied_N,
    ref: r !== state,
  }));
  const current = lines.at(-1);
  const limits = (key) => {
    const values = lines.flatMap((l) => l[key]);
    const a = Math.min(0, ...values),
      b = Math.max(0, ...values);
    const pad = Math.max(0.0001, (b - a) * 0.035);
    return [a - pad, b + pad];
  };
  const [x0, x1] = limits("x"),
    [y0, y1] = limits("y");
  let targets = [];
  function select(e) {
    const box = canvas.getBoundingClientRect();
    const x = e.clientX - box.left,
      y = e.clientY - box.top;
    let best = Infinity,
      chosen = idx;
    targets.forEach(([u, v], i) => {
      const d = (u - x) ** 2 + (v - y) ** 2;
      if (d < best || (d === best && Math.abs(i - idx) < Math.abs(chosen - idx))) {
        best = d;
        chosen = i;
      }
    });
    stop();
    setFrame(chosen);
  }
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    select(e);
  };
  canvas.onpointermove = (e) => {
    if (canvas.hasPointerCapture(e.pointerId)) select(e);
  };
  return () => {
    const [ctx, w, h] = draw2d(canvas);
    if (w < 120 || h < 100) return;
    label.textContent =
      format(current.x[idx], 4) + " " + xUnit + " → " + format(current.y[idx], 4) + " " + yUnit;
    const sx = (v) => 59 + ((w - 80) * (v - x0)) / (x1 - x0),
      sy = (v) => 10 + ((h - 36) * (y1 - v)) / (y1 - y0);
    ctx.font = '11px "Cascadia Mono",Consolas,monospace';
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const val = (Math.max(0, ...lines.map((a) => Math.max(...a.y))) * i) / 4;
      if (i > 0 && val === 0) break;
      ctx.strokeStyle = line;
      ctx.fillStyle = muted;
      ctx.lineWidth = 1;
      const y = sy(val);
      path(ctx, [
        [59, y],
        [w - 21, y],
      ]);
      ctx.stroke();
      ctx.fillText(format(val, 4), 51, y);
    }
    ctx.textAlign = "center";
    for (let i = 0; i <= 4; i++) {
      const val = (Math.max(0, ...lines.map((a) => Math.max(...a.x))) * i) / 4;
      if (i > 0 && val === 0) break;
      const x = sx(val);
      path(ctx, [
        [x, 10],
        [x, h - 26],
      ]);
      ctx.stroke();
      ctx.fillText(format(val, 3), x, h - 10);
    }
    for (const { x, y, load, ref } of lines) {
      const points = x.map((v, i) => [sx(v), sy(y[i])]);
      if (!ref) targets = points;
      ctx.lineWidth = ref ? 1.5 : 2;
      if (ref) {
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = muted;
        path(ctx, points);
        ctx.stroke();
        ctx.setLineDash([]);
        continue;
      }
      for (let i = 1; i < points.length; i++) {
        ctx.strokeStyle = load[i] > load[i - 1] ? blue : load[i] < load[i - 1] ? red : purple;
        ctx.globalAlpha = 0.8;
        path(ctx, [points[i - 1], points[i]]);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
      const [u, v] = points[idx];
      ctx.beginPath();
      ctx.arc(u, v, 5, 0, Math.PI * 2);
      ctx.fillStyle = ink;
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.stroke();
    }
  };
}

function rebuildCharts() {
  const compare = reference && state !== reference && state.case.test === "F09";
  $("compareLabel").hidden = !compare;
  $("baseline").textContent = state.solid
    ? "立体 " + state.solid.layers + " 層を破線で重ねる"
    : "基準を破線で重ねる";
  $("solidNote").hidden = !(state.solid && $("compare").checked);
  if (state.solid) {
    const verdict = (ok) => (ok ? "許容差内" : "許容差超過");
    const percent = (key) =>
      state.solid.differences[key] == null ? "—" : format(100 * state.solid.differences[key], 2) + "%";
    $("solidNote").textContent =
      (state.case.sheath_layers ? "実線は腱鞘だけ立体にした構成。" : "実線は全組織をシェルにした構成。") +
      "破線は同じ初期形状と材料の全立体参照解です。荷重伝達は" +
      verdict(state.solid.transfer_ok) +
      "、分布は" +
      verdict(state.solid.distribution_ok) +
      "です。腱鞘の最大差（参照ピーク比）は伸び率 " +
      percent("sheath_mid_strain") +
      "、滑走距離 " +
      percent("pulley_slip_path_mm") +
      "、軸応力 " +
      percent("sheath_axial_MPa") +
      "。";
  }
  const tabs = $("metricTabs");
  tabs.querySelector('[data-mode="sliding"]').hidden = state.case.test === "F07";
  tabs.querySelector('[data-mode="contact"]').hidden = state.case.test !== "F09";
  tabs.querySelector('[data-mode="response"]').hidden = state.case.test !== "F09";
  if (tabs.querySelector('[data-mode="' + profile + '"]').hidden) profile = "overview";
  $("measurementNote").hidden = profile !== "sliding" && profile !== "contact";
  $("measurementNote").textContent =
    profile === "sliding"
      ? state.case.contact_fields >= 2
        ? "滑走距離は、各増分で法線荷重を重みにして接触点の滑りを平均し、往復を足した値です。接触しない区間の移動は含みません。"
        : "滑走距離は各増分で摩擦力の大きさを重みにして接触部を平均し、往復を足した値です。摩擦が全く働かない場合は「—」で表示します。"
      : "伸び率は幅方向の弧長から求めます。荷重中心は初期の x 中央を原点とし、鉛直合力が 1 µN 以下のときは表示しません。接触面積にはメッシュや時間刻みによる差が残っています。";
  $("metricTabs").children[1].textContent = state.case.test === "F09" ? "応力と仕事" : "接触と仕事";
  selectButtons("metricTabs", "mode", profile);
  $("plots").replaceChildren();
  const sources = compare && $("compare").checked ? [reference, state] : [state];
  if (profile === "response") {
    $("measurementNote").hidden = false;
    $("measurementNote").textContent =
      "青は負荷、赤は除荷、紫は荷重一定。黒い点が現在の時刻です。グラフをクリックすると対応する時刻に移ります。各曲線は異なる組織間の力の伝わり方を示します。";
    plots = [
      responseChart(
        sources,
        "deep_axial_MPa",
        "深側の腱の平均軸応力",
        "sheath_mid_strain",
        "腱鞘の中央線の伸び率",
        100,
        "MPa",
        "%",
      ),
      responseChart(
        sources,
        "applied_N",
        "深側の腱の引張力",
        "pulley_normal_N",
        "腱鞘が受ける法線荷重",
        1,
        "N",
        "N",
      ),
    ];
    return;
  }
  plots = channels().map(([title, unit, precision, lines, zoomY]) => {
    const card = make("figure", $("plots"));
    card.className = "plot";
    const caption = make("figcaption", card);
    make("h3", caption, title + " [" + unit + "]");
    const paths = [];
    let hi = zoomY ? -Infinity : 0,
      lo = zoomY ? Infinity : 0;
    for (const [id, name, color, factor = 1] of lines) {
      const block = make("span", caption);
      block.className = "measure";
      make("i", block).style.color = color;
      make("span", block, name);
      const number = make("b", block);
      number.style.color = color;
      for (const source of sources) {
        const a = source.series[id].map((v) => (v === null ? null : v * factor));
        if (a.every((v) => v === null)) {
          if (source === state) number.textContent = "—";
          continue;
        }
        hi = Math.max(hi, ...a);
        lo = Math.min(lo, ...a);
        paths.push({ a, color, ref: source !== state, number });
      }
    }
    const canvas = make("canvas", card);
    canvas.setAttribute("aria-label", title + "の時刻歴");
    function seek(e) {
      const box = canvas.getBoundingClientRect();
      const x = (e.clientX - box.left - 67) / (box.width - 82);
      stop();
      setFrame(Math.round(x * (state.times.length - 1)));
    }
    canvas.addEventListener("pointerdown", (e) => {
      canvas.setPointerCapture(e.pointerId);
      seek(e);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (canvas.hasPointerCapture(e.pointerId)) seek(e);
    });
    return () => {
      const [ctx, w, h] = draw2d(canvas);
      const last = state.times.length - 1;
      const span = Math.max(hi - lo, 10 ** -precision * 4);
      const min = (hi + lo) / 2 - span * 0.56,
        max = (hi + lo) / 2 + span * 0.56;
      const sx = (i) => 67 + ((w - 82) * i) / last,
        sy = (y) => 9 + ((h - 34) * (max - y)) / (max - min);
      ctx.fillStyle = muted;
      ctx.font = '11px "Cascadia Mono",Consolas,monospace';
      ctx.textAlign = "right";
      for (let j = 0; j <= 3; j++) {
        const v = lo + ((hi - lo || span) * j) / 3;
        if (hi - lo < 10 ** -precision * 3) break;
        ctx.fillText(format(v, precision), 59, sy(v));
        path(ctx, [
          [67, sy(v)],
          [w - 15, sy(v)],
        ]);
        ctx.strokeStyle = line;
        ctx.lineWidth = 1;
        ctx.stroke();
      }
      if (min <= 0 && max >= 0) {
        path(ctx, [
          [67, sy(0)],
          [w - 15, sy(0)],
        ]);
        ctx.strokeStyle = "#b1c3d2";
        ctx.stroke();
        if (hi - lo < 10 ** -precision * 3) ctx.fillText("0", 59, sy(0));
      }
      const steps = w < 430 ? 4 : 6;
      for (let j = 0; j <= steps; j++) {
        const n = Math.round((last * j) / steps);
        ctx.textAlign = j === steps ? "right" : "center";
        ctx.fillStyle = muted;
        ctx.fillText(format(state.times[n] * 1000, 2) + (j === steps ? " ms" : ""), sx(n), h - 9);
      }
      if (w < 90 || h < 40) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(63, 0, w - 68, h - 17);
      ctx.clip();
      path(ctx, [
        [sx(idx), 4],
        [sx(idx), h - 20],
      ]);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 1;
      ctx.stroke();
      for (const series of paths) {
        const { color, a, number, ref } = series;
        ctx.setLineDash(ref ? [5, 4] : []);
        ctx.globalAlpha = ref ? 0.55 : 1;
        ctx.beginPath();
        let connected = false;
        for (let i = 0; i < a.length; i++) {
          if (a[i] === null) {
            connected = false;
            continue;
          }
          if (connected) ctx.lineTo(sx(i), sy(a[i]));
          else ctx.moveTo(sx(i), sy(a[i]));
          connected = true;
        }
        ctx.lineWidth = ref ? 1.5 : 2;
        ctx.strokeStyle = color;
        ctx.stroke();
        if (!ref) {
          if (a[idx] === null) {
            number.textContent = "—";
            continue;
          }
          const val = Math.abs(a[idx]) < 0.5 * 10 ** -precision ? 0 : a[idx];
          number.textContent = val.toFixed(precision);
          ctx.beginPath();
          ctx.arc(sx(idx), sy(val), 4, 0, Math.PI * 2);
          ctx.fillStyle = color;
          ctx.fill();
          ctx.strokeStyle = "white";
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }
      }
      ctx.restore();
    };
  });
}
function selectButtons(host, key, current) {
  for (const btn of $(host).querySelectorAll("button"))
    btn.setAttribute("aria-pressed", String(btn.dataset[key] === current));
}
function setCamera(value) {
  $("views").querySelector('[data-view="material"]').hidden = state.case.test !== "F09";
  if (value === "material" && state.case.test !== "F09") value = "faces";
  camera = value === "3d" && !glView ? "side" : value;
  mainCanvas.hidden = camera !== "3d";
  $("forceGuide").hidden = camera !== "3d";
  $("slice").hidden = camera !== "side";
  $("faceMap").hidden = camera !== "faces";
  localCanvas.hidden = camera !== "material";
  $("model").classList.toggle("material", camera === "material");
  $("selectedElement").hidden = camera !== "material";
  $("layers").hidden = camera === "faces" || camera === "material";
  $("probe").hidden = camera !== "faces";
  $("heat").parentElement.hidden = camera === "faces" || camera === "material";
  selectButtons("views", "view", camera);
  $("guide").textContent =
    camera === "material"
      ? "初期配置で要素を選択。赤は引張、青は圧縮。色の範囲は組織別。局所値は参考値です。"
      : camera === "faces"
        ? (state.case.test === "F09" ? "浅側の腱" : "中央の膜") +
          "　○ は両面接触　□ は選択中の節点。クリックか矢印キーで移動。CSV に表裏の力を保存"
        : camera === "3d"
          ? "ドラッグで回転・ホイールで拡大"
          : "幅中央の縦断面";
  $("reset").hidden = camera !== "3d";
  $("views").firstElementChild.hidden = !glView;
}
function scene() {
  if (!state || $("workspace").hidden) return;
  $("hotbar").hidden = camera === "material" || (!$("heat").checked && camera !== "faces");
  $("rangeLabel").textContent = state.maxLoad.toPrecision(3) + " N";
  if (camera === "3d") glView();
  else if (camera === "material") materialMap();
  else if (camera === "faces") faceMap();
  else section($("slice"), false);
  section($("cross"), true);
}
function setFrame(i) {
  if (!state) return;
  idx = Math.max(0, Math.min(i, state.times.length - 1));
  $("frame").value = idx;
  const ms = (state.times[idx] * 1000).toFixed(2);
  $("frame").setAttribute("aria-valuetext", ms + " ミリ秒");
  $("t").textContent = ms + " ms";
  $("prev").disabled = !idx;
  $("next").disabled = idx === state.times.length - 1;
  $("contactCount").textContent = state.series.simultaneous_nodes[idx];
  const coupled = state.case.test === "F09";
  $("gaugeName").textContent = coupled ? "腱鞘中央線の伸び" : "中央の膜の厚み";
  $("gaugeValue").textContent =
    (coupled ? state.series.sheath_extension_mm[idx] : state.series.thickness_mm[idx]).toFixed(4) + " mm";
  scene();
  plots.forEach((draw) => draw());
}
function stop() {
  cancelAnimationFrame(raf);
  playing = false;
  $("glyph").setAttribute("d", "M6 3L19 11L6 19Z");
  $("play").setAttribute("aria-label", "再生");
}
let factor = "force";
function loads() {
  const c = state.case;
  const candidates = records
    .map((item, i) => ({ i, c: item.case }))
    .filter(
      ({ c: q }) =>
        q.test === "F09" &&
        ["pull", "unloaded", "frictionless"].includes(q.variant) &&
        q.level === c.level &&
        q.dt === c.dt &&
        q.steps === c.steps &&
        q.cycles === c.cycles &&
        q.vreg === null &&
        q.damping_s === 240 &&
        q.sheath_layers === c.sheath_layers &&
        q.pulley_primary === c.pulley_primary &&
        q.contact_fields === c.contact_fields &&
        q.contact_scale === c.contact_scale,
    );
  const menu = $("factor");
  const groups = [
    [
      "force",
      "深側の腱の最大荷重",
      " N",
      (q) =>
        q.variant !== "frictionless" && q.sheath_scale === 1 && q.tendon_mu === 0.08 && q.sheath_mu === 0.08
          ? q.variant === "unloaded"
            ? 0
            : q.pull_n
          : null,
    ],
    [
      "tt",
      "腱同士の摩擦係数",
      "",
      (q) =>
        q.variant === "pull" && q.pull_n === 0.65 && q.sheath_scale === 1 && q.sheath_mu === 0.08
          ? q.tendon_mu
          : null,
    ],
    [
      "ts",
      "腱と腱鞘の摩擦係数",
      "",
      (q) =>
        q.variant === "pull" && q.pull_n === 0.65 && q.sheath_scale === 1 && q.tendon_mu === 0.08
          ? q.sheath_mu
          : null,
    ],
    [
      "both",
      "両接触面の摩擦係数",
      "",
      (q) =>
        q.pull_n === 0.65 && q.sheath_scale === 1 && q.variant !== "unloaded" && q.tendon_mu === q.sheath_mu
          ? q.variant === "frictionless"
            ? 0
            : q.tendon_mu
          : null,
    ],
    [
      "rigidity",
      "腱鞘の剛性倍率",
      " 倍",
      (q) =>
        q.variant === "pull" && q.pull_n === 0.65 && q.tendon_mu === 0.08 && q.sheath_mu === 0.08
          ? q.sheath_scale
          : null,
    ],
  ]
    .map(([key, name, unit, read]) => {
      const choices = candidates
        .map(({ i, c: q }) => ({ i, load: read(q) }))
        .filter((o) => o.load !== null)
        .sort((a, b) => a.load - b.load);
      return { key, name, unit, choices };
    })
    .filter(
      (g) => g.choices.length >= 3 && new Set(g.choices.map((opt) => opt.load)).size === g.choices.length,
    );
  $("levels").hidden = c.test !== "F09" || groups.length === 0;
  $("doses").replaceChildren();
  menu.replaceChildren();
  if ($("levels").hidden) return;
  for (const g of groups) menu.add(new Option(g.name, g.key));
  const current = groups.filter((g) => g.choices.some(({ i }) => records[i] === state));
  const options = current.length ? current : groups;
  const group = options.find((g) => g.key === factor) || options[0];
  menu.value = factor = group.key;
  for (const { i, load } of group.choices) {
    const btn = document.createElement("button");
    btn.textContent = format(load, 4) + group.unit;
    btn.setAttribute("aria-pressed", String(records[i] === state));
    btn.addEventListener("click", () => {
      $("case").value = String(i);
      choose(i);
    });
    $("doses").appendChild(btn);
  }
  menu.onchange = () => {
    factor = menu.value;
    const g = groups.find((q) => q.key === factor);
    const chosen =
      g.choices.find((o) => records[o.i] === state) ||
      g.choices.find((o) => {
        const p = records[o.i].case;
        return (
          p.variant === "pull" &&
          p.pull_n === 0.65 &&
          p.sheath_scale === 1 &&
          p.tendon_mu === 0.08 &&
          p.sheath_mu === 0.08
        );
      }) ||
      g.choices[0];
    $("case").value = String(chosen.i);
    choose(chosen.i);
  };
}
function play() {
  if (playing) {
    stop();
    return;
  }
  if (!state) return;
  if (idx === state.times.length - 1) setFrame(0);
  playing = true;
  $("glyph").setAttribute("d", "M5 3H9V19H5Z M13 3H17V19H13Z");
  $("play").setAttribute("aria-label", "一時停止");
  const t0 = performance.now(),
    start = idx;
  function advance(now) {
    if (!playing) return;
    const n = start + Math.floor(((now - t0) * Number($("speed").value)) / (1000 * state.case.dt));
    if (n !== idx) setFrame(n);
    if (idx === state.times.length - 1) stop();
    else raf = requestAnimationFrame(advance);
  }
  raf = requestAnimationFrame(advance);
}
function describe() {
  const c = state.case,
    coupled = c.test === "F09",
    free = c.variant === "frictionless";
  const header = coupled
    ? "腱の滑走と腱鞘の伸び"
    : c.test === "F07"
      ? "同一シェルの両面圧縮"
      : "同一シェルの両面滑走";
  $("pageTitle").textContent = header;
  document.title = "fingersim | " + header;
  $("description").textContent = coupled
    ? {
        unloaded: "深側を引かない対照試験。両方の接触判定は有効です。",
        "no-pair": "深側の腱を離した条件。引張力の伝達が腱間で途切れます。",
        "no-sheath": "腱鞘を離した条件。二本の腱の間では力が伝わります。",
        frictionless: "両面の動摩擦係数を 0 に設定。接触による押し付けは残ります。",
      }[c.variant] || "深側の腱だけを引いて戻します。浅側の腱と腱鞘は端を支持し、接触で生じる伸びを計算します。"
    : c.test === "F08"
      ? "上板と下板を逆向きに動かして戻します。縦断面の白い矢印は各板の移動方向です。"
      : "一枚の膜を上下から押し、両面の力を別々に記録します。";
  $("summary").textContent =
    state.elements.toLocaleString("ja-JP") +
    " 要素　/　" +
    state.times.length +
    " 状態　/　刻み " +
    format(c.dt * 1000, 3) +
    " ms";
  $("duration").textContent = "/ " + format(state.times.at(-1) * 1000, 3) + " ms";
  $("hash").textContent =
    "SHA-256  " + state.input_sha256 + (state.solid ? "　HEX8  " + state.solid.input_sha256 : "");
  $("conditions").replaceChildren();
  const values = [
    ["試験", state.id + "　/　解析値を補間せずに再生"],
    [
      "節点と要素",
      state.nodes.toLocaleString("ja-JP") +
        " 節点、" +
        state.elements.toLocaleString("ja-JP") +
        " 要素" +
        (state.solid
          ? "。比較に使用する全立体は " + state.solid.elements.toLocaleString("ja-JP") + " 要素"
          : ""),
    ],
    ["正則化速度", state.vreg + " mm/s"],
    ["接触反復", "最大 " + state.maxIterations + " 回。全増分で指定許容差内"],
  ];
  if (coupled) {
    values.push(
      [
        "要素",
        c.sheath_layers
          ? "腱は Q4EAS、腱鞘は HEX8 " + c.sheath_layers + " 層。腱鞘の分布図は厚さ方向の要素平均"
          : "三組織とも Q4EAS シェル",
      ],
      ["腱の引張力", (c.variant === "unloaded" ? 0 : c.pull_n) + " N（最大）"],
      ["摩擦係数", "腱同士 " + (free ? 0 : c.tendon_mu) + "　腱と腱鞘 " + (free ? 0 : c.sheath_mu)],
      ["腱鞘側の接触主面", c.pulley_primary === "tendon" ? "浅側の腱の上面" : "腱鞘の下面"],
      ["腱鞘の剛性倍率", c.sheath_scale],
      ["接触のペナルティ倍率", c.contact_scale],
      ["質量比例減衰", c.damping_s + " /s"],
      ["周期数", c.cycles],
      [
        "基準形状の質量",
        state.parts.map((p) => tissue[p.id][0] + " " + format(p.local.mass_mg, 3) + " mg").join("　"),
      ],
    );
  }
  for (const [name, value] of values) {
    const dt = document.createElement("dt"),
      dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    $("conditions").append(dt, dd);
  }
  $("notes").textContent =
    (coupled
      ? "横断面は変形後の x = 10 mm の位置。伸び率は腱鞘の厚み中央を幅方向にたどった材料線の長さの変化です。摩擦力は深側の腱と腱鞘がそれぞれ受ける力。平均軸応力は現在の材料線方向に投影した要素平均です。"
      : "上面・下面の摩擦力は膜が受ける力を表示します。") +
    "節点の接触力は各節点が受ける接触力の大きさで、圧力とは単位が異なります。表裏の図で輪郭のある節点は、両面から向かい合う z 方向の力が各 1 µN を超えています。接触面積と局所圧力にはメッシュによる差が残ります。変形倍率は 1 倍。値は合成材料に対する計算結果です。";
}
async function choose(which) {
  const seq = ++tokenId;
  stop();
  const next = records[which];
  const current = state ? idx / (state.times.length - 1) : 0.44;
  $("message").hidden = false;
  try {
    for (const part of next.parts) {
      if (!part.xyz) {
        [part.xyz, part.forces, part.dual, part.contact, part.stress, part.strain] = await Promise.all([
          unpack(part.points),
          unpack(part.loads),
          part.shared ? unpack(part.shared) : null,
          part.vectors ? unpack(part.vectors) : null,
          part.local ? unpack(part.local.stress) : null,
          part.local ? unpack(part.local.strain) : null,
        ]);
        part.faces = triangles(part);
        if (seq !== tokenId) return;
      }
    }
    if (seq !== tokenId) return;
    reference = records.find(
      (r) =>
        r.case.test === "F09" &&
        r.case.variant === "pull" &&
        r.case.pull_n === 0.65 &&
        r.case.sheath_scale === 1 &&
        r.case.level === next.case.level &&
        r.times.length === next.times.length &&
        r.case.dt === next.case.dt &&
        r.case.damping_s === 240 &&
        r.case.tendon_mu === 0.08 &&
        r.case.sheath_mu === 0.08 &&
        r.case.cycles === next.case.cycles &&
        r.case.sheath_layers === next.case.sheath_layers &&
        r.case.pulley_primary === next.case.pulley_primary &&
        r.case.contact_fields === next.case.contact_fields &&
        r.case.contact_scale === next.case.contact_scale &&
        r.case.vreg === null,
    );
    if (!state || state.case.test !== next.case.test || state.case.level !== next.case.level) {
      const p = next.parts.find((p) => p.shared);
      probeIndex = Math.floor((p.rows * p.cols) / 2);
      const band = next.parts.find((p) => p.id === "sheath");
      if (band)
        localSelection = {
          id: "sheath",
          index: Math.floor((band.rows - 1) / 2) * (band.cols - 1) + Math.floor((band.cols - 1) / 2),
        };
    }
    state = next;
    if (state.solid) reference = state.solid;
    if (state.case.test === "F09") {
      for (const p of state.parts) {
        const key = p.id === "sheath" ? "max_strain" : "max_stress";
        p.limit = Math.max(
          1e-5,
          ...records
            .filter((r) => r.case.test === "F09" && r.case.level === state.case.level)
            .map((r) => r.parts.find((q) => q.id === p.id).local[key]),
        );
      }
    }
    let z0 = Infinity,
      z1 = -Infinity;
    for (const part of state.parts)
      for (let j = 2; j < part.xyz.length; j += 3) {
        z0 = Math.min(z0, part.xyz[j]);
        z1 = Math.max(z1, part.xyz[j]);
      }
    state.width = state.case.test === "F09" ? 22 : 24;
    state.height = Math.max(1.8, z1 - z0);
    state.zCenter = (z0 + z1) / 2;
    state.maxLoad = Math.max(
      0.000001,
      ...records
        .filter((r) => r.case.test === state.case.test && r.case.level === state.case.level)
        .flatMap((r) => r.parts.filter((p) => !["upper", "lower"].includes(p.id)).map((p) => p.peak)),
    );
    hidden = new Set();
    $("layers").replaceChildren();
    for (const part of state.parts) {
      const label = document.createElement("label"),
        input = document.createElement("input");
      input.type = "checkbox";
      input.checked = true;
      input.addEventListener("change", () => {
        if (input.checked) hidden.delete(part.id);
        else hidden.add(part.id);
        scene();
      });
      label.style.setProperty("--color", tissue[part.id][1]);
      label.append(input, tissue[part.id][0]);
      $("layers").append(label);
    }
    $("frame").max = state.times.length - 1;
    $("message").hidden = true;
    $("workspace").hidden = false;
    describe();
    loads();
    setCamera(camera);
    rebuildCharts();
    setFrame(Math.round(current * (state.times.length - 1)));
  } catch (e) {
    $("workspace").hidden = true;
    $("message").textContent = "再生データの展開に失敗しました。新しい Edge または Chrome で開いてください。";
    console.error(e);
  }
}

for (const [i, record] of records.entries()) $("case").add(new Option(optionText(record), String(i)));
$("case").addEventListener("change", (e) => choose(Number(e.target.value)));
$("frame").addEventListener("input", (e) => {
  stop();
  setFrame(Number(e.target.value));
});
$("prev").onclick = () => {
  stop();
  setFrame(idx - 1);
};
$("next").onclick = () => {
  stop();
  setFrame(idx + 1);
};
$("play").onclick = play;
$("speed").onchange = () => {
  if (playing) {
    stop();
    play();
  }
};
$("reset").onclick = () => {
  yaw = -0.41;
  pitch = 0.43;
  zoom = 1;
  scene();
};
$("initial").onchange = scene;
$("heat").onchange = scene;
$("compare").onchange = () => {
  rebuildCharts();
  setFrame(idx);
};
$("views").onclick = (e) => {
  if (e.target.dataset.view) {
    setCamera(e.target.dataset.view);
    scene();
  }
};
$("metricTabs").onclick = (e) => {
  if (!e.target.dataset.mode) return;
  profile = e.target.dataset.mode;
  selectButtons("metricTabs", "mode", profile);
  rebuildCharts();
  setFrame(idx);
};
$("csv").onclick = () => {
  if (!state) return;
  const series = { ...state.series };
  let suffix = "";
  if (state.solid && $("compare").checked) {
    for (const [key, values] of Object.entries(state.solid.series))
      series["hex" + state.solid.layers + "_" + key] = values;
    suffix = "-hex" + state.solid.layers;
  }
  if (camera === "faces") {
    const p = sharedPart(),
      id = p.first_node + probeIndex;
    series.selected_node = state.times.map(() => id);
    series.selected_bilateral = state.times.map((_, t) => p.dual[t * p.rows * p.cols + probeIndex]);
    for (const [side, name] of ["front", "back"].entries()) {
      for (const [axis, component] of ["Fx", "Fy", "Fz"].entries()) {
        series["selected_" + name + "_" + component + "_N"] = state.times.map((_, t) =>
          probeForce(p, t, side, axis),
        );
      }
    }
    suffix += "-node-" + id;
  }
  if (camera === "material") {
    const p = localPart(),
      id = p.local.first + localSelection.index;
    series[p.local.layers ? "selected_column_first_element" : "selected_element"] = state.times.map(() => id);
    series.selected_axial_cauchy_MPa = state.times.map((_, t) => cellValue(p, t, "stress"));
    series.selected_material_line_strain = state.times.map((_, t) => cellValue(p, t, "strain"));
    suffix += "-" + p.id + "-" + id;
  }
  const keys = Object.keys(series);
  const csv = [
    "time_s," + keys.join(","),
    ...state.times.map((t, i) => [t, ...keys.map((k) => series[k][i])].join(",")),
  ].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.download = state.id + "-" + state.input_sha256.slice(0, 8) + suffix + ".csv";
  a.href = url;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
document.addEventListener("keydown", (e) => {
  if (!state || e.ctrlKey || e.metaKey || e.altKey || e.target.matches("button,input,select,summary")) return;
  if (e.code === "Space") {
    e.preventDefault();
    play();
  }
  if (["ArrowRight", "ArrowLeft"].includes(e.code)) {
    e.preventDefault();
    stop();
    setFrame(idx + (e.code === "ArrowRight" ? 1 : -1));
  }
});
let origin = null;
mainCanvas.onpointerdown = (e) => {
  mainCanvas.setPointerCapture(e.pointerId);
  origin = [e.clientX, e.clientY, yaw, pitch];
};
mainCanvas.onpointermove = (e) => {
  if (!origin || !mainCanvas.hasPointerCapture(e.pointerId)) return;
  yaw = origin[2] + 0.009 * (e.clientX - origin[0]);
  pitch = Math.max(-1.5, Math.min(1.5, origin[3] + 0.009 * (e.clientY - origin[1])));
  scene();
};
mainCanvas.onlostpointercapture = () => {
  origin = null;
};
mainCanvas.onwheel = (e) => {
  e.preventDefault();
  zoom = Math.min(3.5, Math.max(0.55, zoom * Math.exp(-e.deltaY * 0.001)));
  scene();
};
mainCanvas.addEventListener("webglcontextlost", (e) => {
  e.preventDefault();
  glView = null;
  setCamera("side");
  scene();
});
try {
  glView = createGL(mainCanvas);
} catch {
  glView = null;
}
new ResizeObserver(() => {
  if (state) setFrame(idx);
}).observe($("workspace"));
$("compare").checked = comparingMeshes;
choose(0);
