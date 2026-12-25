// 矢状面（側面）ビュー。モデルは x–z 平面内の運動だけを持つので、2D キャンバスで過不足なく描ける。
// 世界座標: +x = 遠位、+z = 背側、関節軸 = +y。画面: 右 = 遠位、上 = 背側。

const DEFAULT_VIEW = { cx: 0.012, cz: -0.022, span: 0.21 }; // 表示中心 [m] と横幅 [m]

function rotate(q, v) {
  // クォータニオン q = [w, x, y, z] でベクトル v を回す
  const [w, x, y, z] = q;
  const [vx, vy, vz] = v;
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)];
}

function rgba(c, alphaScale = 1) {
  const [r, g, b, a] = c;
  return `rgba(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)},${(a ?? 1) * alphaScale})`;
}

export class SagittalView {
  constructor(canvas, tip) {
    this.canvas = canvas;
    this.tip = tip;
    this.ctx = canvas.getContext("2d");
    this.view = { ...DEFAULT_VIEW };
    this.scene = null;
    this.frame = null;
    this.showSites = false;
    this.hover = null; // マウス位置 [css px]
    this._segments = []; // ヒットテスト用: {name, x0, y0, x1, y1}
    this._bindInput();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  setScene(scene) {
    this.scene = scene;
    this.stringInfo = new Map(scene.strings.map((s) => [s.name, s]));
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    this.w = Math.max(50, rect.width);
    this.h = Math.max(50, rect.height);
    this.canvas.width = Math.round(this.w * dpr);
    this.canvas.height = Math.round(this.h * dpr);
    this.dpr = dpr;
  }

  // ------------------------------------------------------------ 座標変換
  get scale() { return this.w / this.view.span; } // [px/m]
  sx(x) { return this.w / 2 + (x - this.view.cx) * this.scale; }
  sy(z) { return this.h / 2 - (z - this.view.cz) * this.scale; }

  bodyPoint(body, local) {
    const f = this.frame;
    const q = f.body_quat.slice(4 * body, 4 * body + 4);
    const p = rotate(q, local);
    return [p[0] + f.body_pos[3 * body], p[2] + f.body_pos[3 * body + 2]];
  }

  // ------------------------------------------------------------ 入力
  _bindInput() {
    const c = this.canvas;
    let drag = null;
    c.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, cx: this.view.cx, cz: this.view.cz };
      c.setPointerCapture(e.pointerId);
      c.classList.add("dragging");
    });
    c.addEventListener("pointermove", (e) => {
      const rect = c.getBoundingClientRect();
      this.hover = [e.clientX - rect.left, e.clientY - rect.top];
      if (!drag) return;
      this.view.cx = drag.cx - (e.clientX - drag.x) / this.scale;
      this.view.cz = drag.cz + (e.clientY - drag.y) / this.scale;
    });
    const end = () => { drag = null; c.classList.remove("dragging"); };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", () => { this.hover = null; this.tip.classList.add("hidden"); });
    c.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = c.getBoundingClientRect();
      const mx = e.clientX - rect.left, my = e.clientY - rect.top;
      const wx = this.view.cx + (mx - this.w / 2) / this.scale;
      const wz = this.view.cz - (my - this.h / 2) / this.scale;
      const k = Math.exp(e.deltaY * 0.0012);
      this.view.span = Math.min(0.6, Math.max(0.02, this.view.span * k));
      this.view.cx = wx - (mx - this.w / 2) / this.scale;
      this.view.cz = wz + (my - this.h / 2) / this.scale;
    }, { passive: false });
    c.addEventListener("dblclick", () => { this.view = { ...DEFAULT_VIEW }; });
  }

  // ------------------------------------------------------------ 描画
  draw() {
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    this._grid();
    const { scene, frame } = this;
    if (!scene || !frame || frame.epoch !== scene.epoch) return;
    this._gravity();
    this._geoms(0); // 骨
    if (this.showSites) { this._geoms(3); this._sites(); }
    this._rails();
    this._labelBoxes = [];
    this._strings();
    this._nodes();
    this._jointMarks();
    this._hover();
  }

  _grid() {
    const ctx = this.ctx;
    const step = 0.01; // 10 mm 方眼
    ctx.lineWidth = 1;
    ctx.strokeStyle = "#eceee9";
    ctx.beginPath();
    const x0 = Math.floor((this.view.cx - this.view.span / 2) / step) * step;
    for (let x = x0; this.sx(x) < this.w; x += step) { ctx.moveTo(this.sx(x), 0); ctx.lineTo(this.sx(x), this.h); }
    const zspan = this.h / this.scale;
    const z0 = Math.floor((this.view.cz - zspan / 2) / step) * step;
    for (let z = z0; this.sy(z) > 0; z += step) { ctx.moveTo(0, this.sy(z)); ctx.lineTo(this.w, this.sy(z)); }
    ctx.stroke();
    // 縮尺
    const px = 0.01 * this.scale;
    ctx.strokeStyle = "#8a93a0"; ctx.fillStyle = "#6a7482"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(14, this.h - 14); ctx.lineTo(14 + px, this.h - 14); ctx.stroke();
    ctx.font = "11px sans-serif"; ctx.fillText("10 mm", 14, this.h - 20);
    ctx.fillText("背側 ↑　　遠位 →", 14 + px + 14, this.h - 10);
  }

  _gravity() {
    const g = this.scene.scenario.options.gravity;
    const norm = Math.hypot(g[0], g[2]);
    const ctx = this.ctx;
    const ox = this.w - 46, oy = 44;
    ctx.fillStyle = "#6a7482"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(norm > 0 ? "重力" : "無重力", ox, 16);
    ctx.textAlign = "left";
    if (norm === 0) return;
    const dx = (g[0] / norm) * 20, dy = (-g[2] / norm) * 20;
    ctx.strokeStyle = "#6a7482"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(ox - dx * 0.6, oy - dy * 0.6); ctx.lineTo(ox + dx, oy + dy); ctx.stroke();
    const a = Math.atan2(dy, dx);
    ctx.beginPath();
    ctx.moveTo(ox + dx, oy + dy);
    ctx.lineTo(ox + dx - 7 * Math.cos(a - 0.5), oy + dy - 7 * Math.sin(a - 0.5));
    ctx.lineTo(ox + dx - 7 * Math.cos(a + 0.5), oy + dy - 7 * Math.sin(a + 0.5));
    ctx.closePath(); ctx.fill();
  }

  _geoms(group) {
    const ctx = this.ctx;
    for (const g of this.scene.geoms) {
      if (g.group !== group) continue;
      if (g.type === "capsule") {
        const axis = rotate(g.quat, [0, 0, g.size[1]]);
        const a = this.bodyPoint(g.body, [g.pos[0] - axis[0], g.pos[1] - axis[1], g.pos[2] - axis[2]]);
        const b = this.bodyPoint(g.body, [g.pos[0] + axis[0], g.pos[1] + axis[1], g.pos[2] + axis[2]]);
        ctx.lineCap = "round";
        ctx.strokeStyle = "#b9b29c"; ctx.lineWidth = 2 * g.size[0] * this.scale + 2;
        ctx.beginPath(); ctx.moveTo(this.sx(a[0]), this.sy(a[1])); ctx.lineTo(this.sx(b[0]), this.sy(b[1])); ctx.stroke();
        ctx.strokeStyle = rgba(g.rgba); ctx.lineWidth = 2 * g.size[0] * this.scale;
        ctx.beginPath(); ctx.moveTo(this.sx(a[0]), this.sy(a[1])); ctx.lineTo(this.sx(b[0]), this.sy(b[1])); ctx.stroke();
      } else if (g.type === "sphere" || g.type === "cylinder") {
        const p = this.bodyPoint(g.body, g.pos);
        ctx.beginPath(); ctx.arc(this.sx(p[0]), this.sy(p[1]), g.size[0] * this.scale, 0, 2 * Math.PI);
        if (g.type === "cylinder") { // ドラム（腱を巻き取る関節同軸の円筒）
          ctx.fillStyle = "rgba(90,140,210,0.10)"; ctx.fill();
          ctx.strokeStyle = "rgba(60,110,190,0.55)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
        } else {
          ctx.fillStyle = rgba(g.rgba); ctx.fill();
          ctx.strokeStyle = "#b9b29c"; ctx.lineWidth = 1; ctx.stroke();
        }
      }
    }
  }

  _sites() {
    const ctx = this.ctx;
    ctx.fillStyle = "#39424e";
    for (const s of this.scene.sites) {
      if (s.name.startsWith("rein_") || s.name.startsWith("n_")) continue;
      const p = this.bodyPoint(s.body, s.pos);
      ctx.beginPath(); ctx.arc(this.sx(p[0]), this.sy(p[1]), 2, 0, 2 * Math.PI); ctx.fill();
    }
  }

  _rails() {
    // ノードが滑るレール（骨の背面）。端は係留索で止まる。
    const ctx = this.ctx;
    const bodies = this.scene.bodies;
    ctx.strokeStyle = "rgba(120,120,120,0.55)"; ctx.lineWidth = 1.5; ctx.lineCap = "butt";
    for (const n of this.scene.nodes) {
      const b = bodies.indexOf(n.bone);
      const a = this.bodyPoint(b, [n.lo_mm / 1000, 0, n.z_mm / 1000]);
      const c = this.bodyPoint(b, [n.hi_mm / 1000, 0, n.z_mm / 1000]);
      ctx.beginPath(); ctx.moveTo(this.sx(a[0]), this.sy(a[1])); ctx.lineTo(this.sx(c[0]), this.sy(c[1])); ctx.stroke();
      for (const p of [a, c]) { ctx.beginPath(); ctx.arc(this.sx(p[0]), this.sy(p[1]), 2, 0, 2 * Math.PI); ctx.stroke(); }
    }
  }

  _strings() {
    const ctx = this.ctx;
    const paths = this.frame.paths || {};
    this._segments = [];
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    for (const [name, seg] of Object.entries(paths)) {
      const info = this.stringInfo.get(name);
      const st = this.frame.strings[name];
      if (!info || !st || info.structural) continue;
      const tension = st.tension;
      const taut = tension > 1e-3;
      ctx.strokeStyle = rgba(info.rgba, taut ? 1 : 0.45);
      ctx.lineWidth = taut ? 1.8 + 1.6 * Math.log10(1 + tension) : 1.2;
      ctx.setLineDash(taut ? [] : [4, 4]);
      ctx.beginPath();
      for (let i = 0; i + 5 < seg.length; i += 6) {
        const x0 = this.sx(seg[i]), y0 = this.sy(seg[i + 2]), x1 = this.sx(seg[i + 3]), y1 = this.sy(seg[i + 5]);
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        this._segments.push({ name, x0, y0, x1, y1 });
      }
      ctx.stroke();
      if (info.kind === "muscle" && seg.length >= 6) this._muscleArrow(seg, info, st);
    }
    ctx.setLineDash([]);
  }

  _muscleArrow(seg, info, st) {
    // 筋は「起始側から引く力源」。経路は停止 → 起始の順に定義してあるので、最後の線分の終点が起始。
    // そこに、引く向きの矢印と張力を描く。
    const n = seg.length;
    const [ex, ez, ix, iz] = [seg[n - 3], seg[n - 1], seg[n - 6], seg[n - 4]]; // (起始, その手前の点)
    const dx = ex - ix, dz = ez - iz, len = Math.hypot(dx, dz) || 1;
    const ux = dx / len, uy = -dz / len; // 画面座標での引く向き
    const x = this.sx(ex), y = this.sy(ez), ctx = this.ctx;
    const L = 10 + 6 * Math.log10(1 + st.tension);
    ctx.setLineDash([]); ctx.strokeStyle = ctx.fillStyle = rgba(info.rgba); ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + ux * L, y + uy * L); ctx.stroke();
    const a = Math.atan2(uy, ux), hx = x + ux * (L + 6), hy = y + uy * (L + 6);
    ctx.beginPath(); ctx.moveTo(hx, hy);
    ctx.lineTo(hx - 8 * Math.cos(a - 0.45), hy - 8 * Math.sin(a - 0.45));
    ctx.lineTo(hx - 8 * Math.cos(a + 0.45), hy - 8 * Math.sin(a + 0.45));
    ctx.closePath(); ctx.fill();
    ctx.font = "10px sans-serif";
    const short = { edc: "EDC", intrinsic: "内在筋", fdp: "FDP", fds: "FDS" }[info.name] || info.name;
    const text = `${short} ${st.tension.toFixed(1)} N`;
    // ラベルは矢印の先（引く側）に置き、他の筋のラベルと重なるときは下へずらす
    const w = ctx.measureText(text).width;
    const tx = ux <= 0 ? hx - w - 5 : hx + 5;
    let ty = hy + 3.5;
    const hit = (b) => tx < b.x + b.w + 2 && tx + w + 2 > b.x && ty - 10 < b.y + 12 && ty + 2 > b.y;
    for (let i = 0; i < 6 && this._labelBoxes.some(hit); i++) ty += 12;
    this._labelBoxes.push({ x: tx, y: ty - 10, w });
    ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.strokeText(text, tx, ty);
    ctx.fillText(text, tx, ty);
  }

  _nodes() {
    const ctx = this.ctx;
    const bodies = this.scene.bodies;
    for (const n of this.scene.nodes) {
      const b = bodies.indexOf(`node_${n.name}`);
      if (b < 0) continue;
      const p = this.bodyPoint(b, [0, 0, 0]);
      const atStop = this.frame.nodes[n.name]?.at_stop;
      ctx.beginPath(); ctx.arc(this.sx(p[0]), this.sy(p[1]), 4.5, 0, 2 * Math.PI);
      ctx.fillStyle = atStop ? "#c62828" : "#f2c230"; ctx.fill();
      ctx.strokeStyle = "#7a5c00"; ctx.lineWidth = 1; ctx.stroke();
      ctx.fillStyle = "#39424e"; ctx.font = "bold 10px sans-serif";
      ctx.fillText(n.name, this.sx(p[0]) + 6, this.sy(p[1]) - 6);
    }
  }

  _jointMarks() {
    const ctx = this.ctx;
    const bodies = this.scene.bodies;
    const map = { mcp: "pp", pip: "mp", dip: "dp" };
    const label = { mcp: "MP", pip: "PIP", dip: "DIP" };
    for (const j of this.scene.joints) {
      const b = bodies.indexOf(map[j]);
      const p = this.bodyPoint(b, [0, 0, 0]);
      const x = this.sx(p[0]), y = this.sy(p[1]);
      const jf = this.frame.joints[j];
      ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI);
      ctx.fillStyle = jf.locked ? "#c62828" : "#39424e"; ctx.fill();
      if (jf.locked) { // 保持中の関節は固定具の印
        ctx.strokeStyle = "#c62828"; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.stroke();
      }
      // 関節名は掌側に少し離して置く（腱と重ならないよう白縁を付ける）
      const q = this.frame.body_quat.slice(4 * b, 4 * b + 4);
      const down = rotate(q, [0, 0, -1]);
      const tx = x + down[0] * 26 - 10, ty = y - down[2] * 26 + 4;
      ctx.font = "bold 11px sans-serif"; ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.strokeText(label[j], tx, ty);
      ctx.fillStyle = "#39424e"; ctx.fillText(label[j], tx, ty);
    }
  }

  _hover() {
    const tip = this.tip;
    if (!this.hover) return;
    const [mx, my] = this.hover;
    let best = null, bestD = 7;
    for (const s of this._segments) {
      const dx = s.x1 - s.x0, dy = s.y1 - s.y0;
      const len2 = dx * dx + dy * dy || 1;
      const t = Math.max(0, Math.min(1, ((mx - s.x0) * dx + (my - s.y0) * dy) / len2));
      const d = Math.hypot(mx - (s.x0 + t * dx), my - (s.y0 + t * dy));
      if (d < bestD) { bestD = d; best = s.name; }
    }
    if (!best) { tip.classList.add("hidden"); return; }
    const st = this.frame.strings[best];
    const label = this.labels?.get(this.stringInfo.get(best).tissue) || best;
    const state = st.tension > 1e-3 ? `${st.tension.toFixed(2)} N` : "たるみ";
    tip.textContent = `${label}: ${state}（長さ ${st.length_mm.toFixed(1)} mm）`;
    tip.style.left = `${Math.min(mx + 14, this.w - 240)}px`;
    tip.style.top = `${my + 14}px`;
    tip.classList.remove("hidden");
  }
}
