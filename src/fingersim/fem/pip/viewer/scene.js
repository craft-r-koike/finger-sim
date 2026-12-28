// 直交投影。座標は保存状態の両面をそのまま使い、剛体骨だけを指定角度で回す。
"use strict";
const rad = Math.PI / 180;
const palette = {
  p1: "#e0d8c4",
  p2: "#eee6d2",
  fdp: "#f48856",
  fds_radial: "#39c7b6",
  fds_ulnar: "#5fb7ee",
  a3: "#c5a1f8",
  central: "#f4ad58",
  interface: "#c48bfa",
  band_radial: "#3bcbb9",
  band_ulnar: "#57aff5",
  retinaculum_radial: "#a795e6",
  retinaculum_ulnar: "#a795e6",
  triangle: "#d783a3",
};
function rotatePoint(x, y, z, deg) {
  const c = Math.cos(deg * rad),
    s = Math.sin(deg * rad);
  return [c * x + s * z, y, -s * x + c * z];
}
function rotated(v, deg) {
  const c = Math.cos(deg * rad),
    s = Math.sin(deg * rad),
    out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i += 3) {
    out[i] = c * v[i] + s * v[i + 2];
    out[i + 1] = v[i + 1];
    out[i + 2] = c * v[i + 2] - s * v[i];
  }
  return out;
}
function rgb(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
}
const strainRGB = ["#3282f6", "#fff7cf", "#f23f29"].map(rgb);
function strainColors(m, index) {
  const n = m.shape[1] * m.shape[2] * 2,
    out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const value = m.stretch[n * (index + 1) + i];
    const t = Math.min(1, Math.abs(value) / 0.08);
    for (let j = 0; j < 3; j++) out[3 * i + j] = (1 - t) * strainRGB[1][j] + t * strainRGB[value < 0 ? 0 : 2][j];
  }
  return out;
}
function canvas2d(cv) {
  const d = Math.min(2, window.devicePixelRatio || 1),
    w = cv.clientWidth,
    h = cv.clientHeight;
  if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) {
    cv.width = Math.round(w * d);
    cv.height = Math.round(h * d);
  }
  const g = cv.getContext("2d");
  g.setTransform(d, 0, 0, d, 0, 0);
  g.clearRect(0, 0, w, h);
  return { g, w, h };
}
const meshes = new Map();
function topology(rows, cols, closed = true) {
  const key = rows + "-" + cols + "-" + closed;
  if (meshes.has(key)) return meshes.get(key);
  const tri = [],
    wire = [],
    n = rows * cols;
  function quad(a, b, c, d) {
    tri.push(a, b, c, a, c, d);
    wire.push(a, b, b, c);
  }
  for (let j = 0; j < rows - 1; j++)
    for (let i = 0; i < cols - 1; i++) {
      const a = j * cols + i,
        b = a + 1,
        c = b + cols,
        d = a + cols;
      if (closed) {
        quad(n + a, n + b, n + c, n + d);
        quad(d, c, b, a);
        if (!j) quad(a, b, b + n, a + n);
        if (j === rows - 2) quad(c, d, d + n, c + n);
        if (!i) quad(d, a, a + n, d + n);
        if (i === cols - 2) quad(b, c, c + n, b + n);
      } else quad(a, b, c, d);
    }
  const data = { f: new Uint32Array(tri), lines: new Uint32Array(wire) };
  meshes.set(key, data);
  return data;
}
function normals(v, f) {
  const n = new Float32Array(v.length);
  for (let i = 0; i < f.length; i += 3) {
    const a = 3 * f[i],
      b = 3 * f[i + 1],
      c = 3 * f[i + 2];
    const x = v[b] - v[a],
      y = v[b + 1] - v[a + 1],
      z = v[b + 2] - v[a + 2];
    const u = v[c] - v[a],
      w = v[c + 1] - v[a + 1],
      t = v[c + 2] - v[a + 2];
    const nx = y * t - z * w,
      ny = z * u - x * t,
      nz = x * w - y * u;
    for (const k of [a, b, c]) {
      n[k] += nx;
      n[k + 1] += ny;
      n[k + 2] += nz;
    }
  }
  return n;
}
function frame(m, i) {
  const len = m.shape[1] * m.shape[2] * 6;
  return m.xyz.subarray((i + 1) * len, (i + 2) * len);
}
// 標点は無負荷時の要素の局所座標に固定する。時間の補間は行わない。
function stripe(m, v, mark) {
  const [, rows, cols] = m.shape,
    vertices = new Float32Array(6 * rows),
    edges = [];
  const i = Math.floor(mark.index),
    u = mark.index - i;
  for (let j = 0; j < 2 * rows; j++) {
    const a = 3 * (j * cols + i);
    for (let k = 0; k < 3; k++) vertices[3 * j + k] = v[a + k] * (1 - u) + v[a + k + 3] * u;
    if ((j + 1) % rows) edges.push(j, j + 1);
  }
  edges.push(0, rows, rows - 1, 2 * rows - 1);
  return {
    v: vertices,
    lines: new Uint32Array(edges),
    color: mark.x === 0 ? "#ffffff" : mark.x === -16 ? "#ff96d4" : mark.x === -8 ? "#ffe27e" : "#ffecca",
    lift: 0.001,
    alpha: mark.x === 0 ? 1 : 0.8,
  };
}

// 閉曲面の三角形と平面の交線。交点は辺の番号で接続し、複数の閉曲線にも対応する。
// x = 0 の横断面、または y が一定の縦断面。表示用の両面と側壁をまとめて切る。
function sliceLoops(v, f, axis, offset) {
  const edges = new Map();
  const n = v.length / 3;
  const edge = (i, j) => {
    const key = i < j ? i * n + j : j * n + i;
    if (edges.has(key)) return edges.get(key);
    const a = i * 3,
      b = j * 3;
    const t = (offset - v[a + axis]) / (v[b + axis] - v[a + axis]);
    const q = (k) => (1 - t) * v[a + k] + t * v[b + k];
    const e = { x: q(1 - axis), z: q(2), links: [], visited: false };
    edges.set(key, e);
    return e;
  };
  for (let i = 0; i < f.length; i += 3) {
    const a = f[i],
      b = f[i + 1],
      c = f[i + 2];
    const p = v[a * 3 + axis] > offset,
      q = v[b * 3 + axis] > offset,
      r = v[c * 3 + axis] > offset;
    if (p === q && q === r) continue;
    const u = p !== q ? edge(a, b) : edge(a, c),
      w = q !== r ? edge(b, c) : edge(a, c);
    u.links.push(w);
    w.links.push(u);
  }
  const loops = [];
  for (const start of edges.values()) {
    if (start.visited) continue;
    let prev = null,
      pt = start;
    const points = [];
    while (pt && !pt.visited) {
      pt.visited = true;
      points.push([pt.x, pt.z]);
      const next = pt.links[0] === prev ? pt.links[1] : pt.links[0];
      prev = pt;
      pt = next;
    }
    if (pt === start && points.length >= 3) loops.push(points);
  }
  return loops;
}
class ModelScene {
  constructor(cv, hud, draw) {
    this.cv = cv;
    this.hud = hud;
    this.draw = draw;
    this.gl = cv.getContext("webgl2", {
      alpha: true,
      antialias: true,
      premultipliedAlpha: true,
      preserveDrawingBuffer: true,
    });
    if (this.gl) this.setup();
    this.view("3d");
    let last;
    cv.addEventListener("pointerdown", (e) => {
      cv.setPointerCapture(e.pointerId);
      last = [e.clientX, e.clientY];
    });
    cv.addEventListener("pointermove", (e) => {
      if (!cv.hasPointerCapture(e.pointerId) || !last) return;
      this.yaw += (e.clientX - last[0]) * 0.009;
      this.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2, this.pitch + (e.clientY - last[1]) * 0.009));
      last = [e.clientX, e.clientY];
      this.draw();
    });
    cv.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoomBy(Math.exp(-e.deltaY * 0.001));
      },
      { passive: false },
    );
  }
  view(kind) {
    this.yaw = kind === "3d" || kind === "zoom" ? -0.16 : 0;
    this.pitch = { palm: -Math.PI / 2, back: Math.PI / 2, side: 0, zoom: -0.28 }[kind] ?? -0.36;
    this.insertion = kind === "insertion";
    this.zoom = this.insertion ? 7.5 : kind === "zoom" ? 1.85 : 1;
    if (this.insertion) this.pitch = 0.09;
  }
  zoomBy(k) {
    this.zoom = Math.max(0.65, Math.min(this.insertion ? 18 : 4.8, this.zoom * k));
    this.draw();
  }
  setup() {
    const gl = this.gl;
    const shader = (type, src) => {
      const h = gl.createShader(type);
      gl.shaderSource(h, src);
      gl.compileShader(h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(h));
      return h;
    };
    const pr = gl.createProgram();
    gl.attachShader(
      pr,
      shader(
        gl.VERTEX_SHADER,
        `#version 300 es
    layout(location=0) in vec3 pos;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 tint;
    uniform mat3 basis;
    uniform vec3 center;
    uniform vec2 scale;
    uniform float lift;
    out vec3 N;
    out vec3 surfaceColor;
    void main(){
      vec3 p=basis*(pos-center);
      gl_Position=vec4(p.xy*scale,-p.z/75.-lift,1.);
      N=basis*normal;
      surfaceColor=tint;
    }`,
      ),
    );
    gl.attachShader(
      pr,
      shader(
        gl.FRAGMENT_SHADER,
        `#version 300 es
    precision highp float;
    uniform vec4 pigment;
    uniform bool flatColor;
    uniform bool showStrain;
    in vec3 N;
    in vec3 surfaceColor;
    out vec4 col;
    void main(){
      vec3 n=normalize(N);
      if(n.z<0.) n=-n;
      vec3 l=normalize(vec3(-.5,.8,1.));
      float edge=pow(1.-abs(n.z),2.8);
      float soft=.55+.47*max(dot(n,l),0.)+.08*max(dot(n,vec3(.6,-.6,.3)),0.);
      float spec=.16*pow(max(dot(n,normalize(l+vec3(0,0,1))),0.),28.);
      vec3 paint=pigment.rgb*soft+vec3(spec)+edge*vec3(.095,.135,.175);
      col=vec4(showStrain?surfaceColor:(flatColor?pigment.rgb:paint),pigment.a);
    }`,
      ),
    );
    gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(pr));
    gl.useProgram(pr);
    this.uni = Object.fromEntries(
      ["basis", "center", "scale", "lift", "pigment", "flatColor", "showStrain"].map((k) => [
        k,
        gl.getUniformLocation(pr, k),
      ]),
    );
    this.buf = [gl.createBuffer(), gl.createBuffer(), gl.createBuffer()];
    for (let i = 0; i < 3; i++) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[i]);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  paint(item) {
    const gl = this.gl,
      u = this.uni,
      lines = !item.f,
      idx = lines ? item.lines : item.f;
    const v = item.v;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[0]);
    gl.bufferData(gl.ARRAY_BUFFER, v, gl.STREAM_DRAW);
    if (lines) {
      gl.disableVertexAttribArray(1);
      gl.vertexAttrib3f(1, 0, 0, 1);
    } else {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[1]);
      gl.enableVertexAttribArray(1);
      gl.bufferData(gl.ARRAY_BUFFER, normals(v, item.f), gl.STREAM_DRAW);
    }
    gl.uniform1i(u.showStrain, item.colors ? 1 : 0);
    if (item.colors) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf[2]);
      gl.enableVertexAttribArray(2);
      gl.bufferData(gl.ARRAY_BUFFER, item.colors, gl.STREAM_DRAW);
    } else gl.disableVertexAttribArray(2);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STREAM_DRAW);
    gl.uniform4f(u.pigment, ...rgb(item.color), item.alpha ?? 1);
    gl.uniform1i(u.flatColor, lines ? 1 : 0);
    gl.uniform1f(u.lift, item.lift || 0);
    gl.drawElements(lines ? gl.LINES : gl.TRIANGLES, idx.length, gl.UNSIGNED_INT, 0);
  }
  // ファイルを開いたブラウザで WebGL2 が使えない場合も直交投影と断面を残す。
  fallback(items) {
    const { g } = canvas2d(this.cv);
    const tri = [],
      segments = [];
    for (const item of items) {
      const v = item.v,
        p = [];
      for (let i = 0; i < v.length; i += 3) p.push(this.project(v[i], v[i + 1], v[i + 2]));
      const f = item.f || item.lines;
      for (let k = 0; k < f.length; k += item.f ? 3 : 2) {
        const a = p[f[k]],
          b = p[f[k + 1]];
        if (!item.f) {
          segments.push([a, b, item]);
          continue;
        }
        const c = p[f[k + 2]];
        const cross = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if (cross > 0 && !item.lift) continue;
        const rgb = item.colors
          ? [0, 1, 2].map((j) =>
              Math.round(
                85 * (item.colors[f[k] * 3 + j] + item.colors[f[k + 1] * 3 + j] + item.colors[f[k + 2] * 3 + j]),
              ),
            )
          : null;
        tri.push([a, b, c, item, (a[2] + b[2] + c[2]) / 3 + (item.lift || 0) * 75, rgb]);
      }
    }
    tri.sort((a, b) => a[4] - b[4]);
    for (const [a, b, c, item, depth, color] of tri) {
      g.globalAlpha = item.alpha ?? 1;
      g.fillStyle = g.strokeStyle = color ? "rgb(" + color.join(",") + ")" : item.color;
      g.beginPath();
      g.moveTo(...a.slice(0, 2));
      g.lineTo(...b.slice(0, 2));
      g.lineTo(...c.slice(0, 2));
      g.closePath();
      g.lineWidth = 0.7;
      g.fill();
      g.stroke();
    }
    for (const [a, b, m] of segments) {
      g.globalAlpha = m.alpha ?? 0.8;
      g.strokeStyle = m.color;
      g.beginPath();
      g.moveTo(a[0], a[1]);
      g.lineTo(b[0], b[1]);
      g.stroke();
    }
    g.globalAlpha = 1;
  }
  render(items, angle, showSection, volar, target = null) {
    const gl = this.gl,
      cv = this.cv;
    const { g, w, h } = canvas2d(this.hud);
    const a = this.yaw,
      b = this.pitch,
      c = Math.cos(a),
      s = Math.sin(a),
      co = Math.cos(b),
      si = Math.sin(b);
    const M = [c, -s * si, s * co, s, c * si, -c * co, 0, co, si];
    const z0 = -6 * Math.sin(rad * angle),
      center = target ?? [-2.6 / this.zoom, 0, z0 / this.zoom];
    const scale = Math.min(w / 74, (h - 55) / 42) * this.zoom;
    this.project = (x, y, z) => {
      x -= center[0];
      y -= center[1];
      z -= center[2];
      return [
        w / 2 + (M[0] * x + M[3] * y) * scale,
        h / 2 - (M[1] * x + M[4] * y + M[7] * z) * scale,
        M[2] * x + M[5] * y + M[8] * z,
      ];
    };
    if (gl) {
      if (cv.width !== this.hud.width || cv.height !== this.hud.height) {
        cv.width = this.hud.width;
        cv.height = this.hud.height;
      }
      gl.viewport(0, 0, cv.width, cv.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix3fv(this.uni.basis, false, M);
      gl.uniform3fv(this.uni.center, center);
      gl.uniform2f(this.uni.scale, (2 * scale) / w, (2 * scale) / h);
      for (const item of items) this.paint(item);
    } else this.fallback(items);
    g.lineCap = "round";
    g.lineWidth = 1;
    g.strokeStyle = "#ccdee580";
    g.fillStyle = "#e1edf4";
    g.font = "11px -apple-system, sans-serif";
    const cutAngle = volar ? angle / 2 : 0;
    if (showSection && Math.abs(co) > 0.2) {
      let [x, y] = this.project(0, 0, 0);
      g.beginPath();
      g.arc(x, y, 4.8, 0, Math.PI * 2);
      g.strokeStyle = "#162e3f";
      g.lineWidth = 3;
      g.stroke();
      g.strokeStyle = "#edfafc";
      g.lineWidth = 1.35;
      g.stroke();
      g.setLineDash([3, 5]);
      g.strokeStyle = "#f4f9faa1";
      g.beginPath();
      for (const z of [-13, 9]) {
        [x, y] = this.project(...rotatePoint(0, 0, z, cutAngle));
        g.lineTo(x, y);
      }
      g.stroke();
      g.setLineDash([]);
    }
    const mm = scale > 70 ? 0.5 : scale > 20 ? 2 : 5;
    g.strokeStyle = "#cadde4cc";
    g.lineWidth = 1.4;
    const y = h - (w < 490 ? 73 : 63);
    g.beginPath();
    g.moveTo(21, y - 4);
    g.lineTo(21, y);
    g.lineTo(21 + scale * mm, y);
    g.lineTo(21 + scale * mm, y - 4);
    g.stroke();
    g.fillText(mm + " mm", 21, y - 8);
  }
}
