"use strict";
const $ = (id) => document.getElementById(id);
const data = JSON.parse($("data").textContent);
$("data").remove();
const list = data.records,
  ready = list.filter((r) => r.mesh);
const measured = list.filter((r) => r.series);
const axisNames = {
  solid_layers: "立体の層数",
  central_shell: "中央索の要素形式",
  peripheral_shell: "側索・靱帯の要素形式",
  contact_points: "四角形の接触積分点数",
  section_order: "接触区間の積分点数",
  paired_contact: "両面からの接触積分",
  position_correction: "節点位置の残差記録",
  contact_tangent: "接触の接線",
  support_layers: "仮想付着層の分割",
  support_resolution: "骨面への適合分割",
  fdp_width_factor: "FDP 幅方向の分割",
  fdp_length_factor: "FDP 長手方向の分割",
  volar_grid: "掌側の初期形状",
  layer_spacing: "厚さ方向の節点配置",
  mount_substeps: "付着変位の補間分割",
  a3_refinement: "A3 の面内分割",
  tensor_penalty: "法線コンプライアンスの計算",
  nominal_penalty: "法線剛性の算出法",
  bone_level: "骨の分割",
  extension: "領域拡張",
  level: "面内分割",
  increment: "角度刻み",
  penalty: "接触係数",
  reverse: "接触主面",
  domain: "領域拡張",
  shell_solid: "シェルと立体",
};
const partNames = {
  fdp: "深指屈筋腱",
  fds_radial: "浅指屈筋腱・橈側",
  fds_ulnar: "浅指屈筋腱・尺側",
  a3: "A3 腱鞘",
  central: "中央索",
  interface: "仮想付着層",
  band_radial: "側索・橈側",
  band_ulnar: "側索・尺側",
  triangle: "三角靱帯",
  retinaculum_radial: "横支靱帯",
  retinaculum_ulnar: "横支靱帯",
};
const variants = {
  intact: "全付着",
  "central-release": "中央索の停止解除",
  "triangle-release": "三角靱帯の橈側解除",
  "transverse-release": "横支靱帯の橈側解除",
  flexors: "屈筋腱",
};
const contacts = {
  fds_radial_fdp: "浅・深指屈筋腱（橈側）",
  fds_ulnar_fdp: "浅・深指屈筋腱（尺側）",
  fdp_a3: "深指屈筋腱と A3",
  fds_p2: "浅指屈筋腱と中節骨",
  p1_dorsal: "背側と基節骨",
  p2_dorsal: "背側と中節骨",
};
const isV = (r) => r.case.variant === "flexors";
const gapName = (k) => {
  const [pair, tissue] = k.split("__");
  return tissue ? partNames[tissue] + "と" + (pair.startsWith("p1") ? "基節骨" : "中節骨") : contacts[pair];
};
const gapLabel = (k) => "法線貫入 ｜ " + gapName(k);
const gapKey = () =>
  Object.keys(active?.checks?.normal_gap?.groups || {}).find((k) => $("quantity").value === gapLabel(k));
const gapPhase = { preload: "荷重立ち上げ", flexion: "屈曲", extension: "伸展" };
const accepted = (r) => r.summary.status === "completed";
const id = (r) => r.summary.id;
const mm = (n, p = 3) => (n == null || !Number.isFinite(n) ? "—" : (Math.abs(n) < 0.5 * 10 ** -p ? 0 : n).toFixed(p));
const variantName = (r) => (isV(r) ? "FDP " + r.case.load + " N" : variants[r.case.variant]);
const form = (r) => (r.case.solid_layers ? "立体 " + r.case.solid_layers + " 層" : "シェル");
const mounts = {
  clamp: "停止縁の両面",
  edge: "停止縁の骨側",
  tail: "延長して停止縁の両面",
  footprint: "付着域の骨側全面",
};
const fdpSections = { mesh: "節点法線", facets: "既存面の細分", analytic: "解析法線" };
const fdsEdges = { base: "通常", refined: "縁を細分", rounded: "縁を細分・曲面化" };
const profiles = {
  surface: "骨面に沿う・0.62 / 0.50 mm",
  fitted: "断面近似・0.62 / 0.50 mm",
  qian: "断面近似・標本平均 1.20 mm",
};
const supportProfile = {
  uniform: "面内一様",
  soft_rim: "近位ほど軟らかい",
  stiff_rim: "近位ほど硬い",
  proportional: "層厚に比例",
  proximal: "近位 1/4 を軟化",
  distal: "遠位 1/4 を軟化",
};
const supportGrade = { constant: "厚さ方向一様", bone: "骨側が硬い", tendon: "腱側が硬い" };
const label = (r) => {
  const c = r.case,
    a = [variantName(r), form(r), c.increment + "°刻み"];
  if (!isV(r) && c.load !== 1) a.push("把持部 " + c.load + " N");
  if (isV(r) && c.fds_load !== 0.35) a.push("FDS 各 " + c.fds_load + " N");
  if (c.traction === "area") a.push("端面積で配分");
  if (c.slip_x) a.push("滑走の x 成分あり");
  if (c.sheath_scale !== 1) a.push("A3 剛性 ×" + c.sheath_scale);
  if (c.level) a.push("分割 " + c.level);
  if (c.central_grid === "cosine") a.push("中央索の旧分割");
  if (c.central_grid === "uniform") a.push("中央索の等間隔分割");
  if (c.peripheral_shell === "standard") a.push("全組織が標準シェル");
  else if (c.central_shell === "standard") a.push("中央索は標準シェル");
  if (c.support_layers) {
    a.push("仮想付着層 " + c.support_layers + " 層・平均 " + c.support_modulus + " MPa");
    if (c.support_recess) a.push("近位壁の後退比 " + c.support_recess);
    if (c.support_compression) a.push("圧縮指数 " + c.support_compression);
    if (c.support_distortion) a.push("等容係数 " + c.support_distortion);
    if (c.support_profile && c.support_profile !== "uniform") a.push(supportProfile[c.support_profile]);
    if (c.support_grade && c.support_grade !== "constant") a.push(supportGrade[c.support_grade]);
  } else if (c.central_mount && c.central_mount !== "clamp") a.push(mounts[c.central_mount] + "を固定");
  if (c.contact_points > 4) a.push("接触 " + c.contact_points + " 点");
  if (c.section_order) a.push("区間積分 " + c.section_order + " 点");
  if (c.paired_contact) a.push("両面から積分");
  if (c.position_correction) a.push("節点位置の残差あり");
  if (c.contact_tangent && c.contact_tangent !== "standard")
    a.push({ rim: "縁の微分", interior: "面内の微分", full: "面内と縁の微分" }[c.contact_tangent]);
  if (c.tensor_penalty) a.push("法線係数補正");
  if (c.nominal_penalty) a.push("公称厚さで固定");
  if (c.fdp_length_factor > 1) a.push("FDP 長手分割 ×" + c.fdp_length_factor);
  if (c.fdp_width_factor > 1) a.push("FDP 幅分割 ×" + c.fdp_width_factor);
  if (c.a3_refinement > 1) a.push("A3 面内分割 ×" + c.a3_refinement);
  if (c.fdp_section && c.fdp_section !== "mesh") a.push("FDP " + fdpSections[c.fdp_section]);
  if (c.fds_edges && c.fds_edges !== "base") a.push("FDS " + fdsEdges[c.fds_edges]);
  if (c.volar_grid === "fine") a.push("L2 の節点を抽出");
  if (c.volar_grid === "coarse") a.push("L0 の面を細分");
  if (c.layer_spacing === "graded") a.push("厚さ方向を表層で細分");
  if (c.support_layers) a.push("骨面への適合 " + (c.support_resolution || 8) + " 分割");
  if (c.mount_substeps > 1) a.push("付着変位を " + c.mount_substeps + " 分割");
  if (c.extensor_profile !== "surface") a.push(profiles[c.extensor_profile]);
  if (c.angle !== 90) a.push(c.angle + "°往復");
  if (c.bone_level) a.push("骨の分割 " + c.bone_level);
  if (c.extension) a.push("延長 " + c.extension + " mm");
  if (c.reverse) a.push("主従入替");
  if (c.penalty !== 1) a.push("接触 ×" + c.penalty);
  if (c.shift) a.push((c.shift > 0 ? "+" : "") + c.shift + " mm");
  if (c.plate_travel !== data.plateTravel) a.push("掌側板 " + c.plate_travel + " mm");
  if (c.dynamic) a.push("μ " + c.mu);
  return a.join(" · ");
};
function same(a, b, except = []) {
  const solidComparison = except.includes("solid_layers") && !!a.case.solid_layers !== !!b.case.solid_layers;
  return Object.keys(a.case).every(
    (k) =>
      except.includes(k) ||
      (solidComparison && ["central_shell", "peripheral_shell"].includes(k)) ||
      a.case[k] === b.case[k],
  );
}
function option(el, name, value) {
  el.add(new Option(name, value));
}
let active,
  ref,
  other,
  frameNo = 0,
  play = false,
  generation = 0,
  started = 0,
  raf = 0;
let hidden = new Set();
const touch = new ContactMap();
const faceMap = new FaceMap();
const forcePlot = new ForcePlot();
const layerPlot = new LayerPlot();
const boneSurfaces = data.bones.map((b) => ({
  v: new Float32Array(b.v),
  f: new Uint32Array(b.f),
  color: palette[b.name],
}));
function badge(r) {
  return r.summary.status === "failed" ? "未完了" : accepted(r) ? "単独検査 合格" : "単独検査 基準外";
}
function branch(r, i) {
  return i >= (r.times.length + 1) / 2 ? "伸展" : "屈曲";
}
function sync(r, i) {
  if (!r) return -1;
  const a = active.series.angle_deg[i],
    reverse = branch(active, i) === "伸展";
  return reverse ? r.series.angle_deg.lastIndexOf(a) : r.series.angle_deg.indexOf(a);
}
async function inflate(payload) {
  const bytes = Uint8Array.from(atob(payload), (c) => c.charCodeAt(0));
  const z = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(z).arrayBuffer();
}
async function unpackData(payload, n, scale) {
  const delta = new Int16Array(await inflate(payload));
  if (delta.length % n !== 0) throw new Error("変形データの寸法が一致しません");
  const result = new Float32Array(delta.length);
  for (let i = 0; i < delta.length; i++) {
    if (i >= n) delta[i] += delta[i - n];
    result[i] = delta[i] / scale;
  }
  return result;
}
async function unpack(m) {
  if (m.xyz && (!m.strain || m.stretch) && (!m.push || m.forces)) return;
  const n = m.shape[1] * m.shape[2] * 2;
  m.xyz = await unpackData(m.data, n * 3, data.resolution);
  if (m.strain) m.stretch = await unpackData(m.strain, n, data.strainScale);
  if (m.push) m.forces = new Float32Array(await inflate(m.push));
}
async function decode(r) {
  if (!r?.mesh || r.loaded) return;
  await Promise.all(Object.values(r.mesh).map(unpack));
  await faceMap.decode(r);
  r.loaded = true;
}
function labels(vol) {
  $("legend").replaceChildren();
  for (const k of Object.keys(active.mesh)) {
    if (k === "retinaculum_ulnar") continue;
    const b = document.createElement("button");
    b.innerHTML = '<i class="dot" style="background:' + palette[k] + '"></i>' + partNames[k];
    b.onclick = () => {
      const names = k === "retinaculum_radial" ? [k, "retinaculum_ulnar"] : [k];
      for (const key of names) {
        if (hidden.has(key)) hidden.delete(key);
        else hidden.add(key);
      }
      b.classList.toggle("off", hidden.has(k));
      redraw();
    };
    $("legend").append(b);
  }
  $("insertionView").hidden = vol;
  $("unloaded").hidden = !vol;
  $("heatLabel").hidden = !vol;
  $("crossTitle").textContent = vol ? "A3 と屈筋腱の断面" : "左右の側索の断面";
  $("plane").textContent = "PIP 軸を通る x = 0";
  $("slice").hidden = !vol;
  $("plane").hidden = vol;
}
function sceneParts(out, r, i, secondary = false, ghost = false) {
  if (!r?.loaded || i < 0) return;
  for (const [name, m] of Object.entries(r.mesh)) {
    if (hidden.has(name)) continue;
    const v = frame(m, i),
      q = topology(m.shape[1], m.shape[2]);
    const colors = !secondary && name === "a3" && m.stretch && $("heat").checked ? strainColors(m, i) : null;
    if (!ghost) out.push({ v, f: q.f, color: secondary ? "#92a2b0" : palette[name], colors });
    if (ghost || $("wire").checked)
      out.push({
        v,
        lines: q.lines,
        lift: ghost ? 0.0015 : 0.00025,
        color: ghost ? "#fcf4a1" : "#102731",
        alpha: ghost ? 0.65 : 0.37,
      });
    if (!secondary && !ghost && $("marker").checked && /^(fdp|fds_|central|band_)/.test(name)) {
      for (const mark of m.marks) out.push(stripe(m, v, mark));
    }
    if (
      !secondary &&
      !ghost &&
      $("anchor").checked &&
      name in r.sites &&
      !(name === "central" && r.case.variant === "central-release")
    ) {
      const site = r.sites[name];
      const v = rotated(new Float32Array(site.flat(2)), r.series.angle_deg[i]);
      out.push({ v, f: topology(site.length, site[0].length, false).f, lift: 0.0016, color: "#ffd358" });
    }
  }
}
function drawSupports() {
  const g = $("labels").getContext("2d");
  const project = (v, index) => model.project(v[3 * index], v[3 * index + 1], v[3 * index + 2]);
  g.save();
  g.lineJoin = "round";
  g.lineCap = "round";
  function paint() {
    g.lineWidth = 4;
    g.strokeStyle = "#10374ccc";
    g.stroke();
    g.lineWidth = 1.8;
    g.strokeStyle = "#ffeb99";
    g.stroke();
  }
  function pin(v, index) {
    const [x, y] = project(v, index);
    g.beginPath();
    g.rect(x - 3.2, y - 3.2, 6.4, 6.4);
    paint();
  }
  function pull(v, index, load) {
    const [x, y] = project(v, index);
    const end = [v[3 * index] - 6 * load, v[3 * index + 1], v[3 * index + 2]];
    const [xx, yy] = model.project(...end);
    const a = Math.atan2(yy - y, xx - x);
    g.beginPath();
    g.moveTo(x, y);
    g.lineTo(xx, yy);
    for (const d of [-0.45, 0.45]) {
      g.moveTo(xx, yy);
      g.lineTo(xx - 7 * Math.cos(a + d), yy - 7 * Math.sin(a + d));
    }
    paint();
  }
  for (const [k, m] of Object.entries(active.mesh)) {
    if (hidden.has(k)) continue;
    const v = frame(m, frameNo),
      [, rows, cols] = m.shape;
    const n = rows * cols;
    const center = new Float32Array(n * 3);
    for (let j = 0; j < 3 * n; j++) center[j] = 0.5 * (v[j] + v[j + 3 * n]);
    const mid = (m.midRow ?? (rows >> 1)) * cols;
    if (k === "interface") pin(v, mid + (cols >> 1));
    if (m.marks) {
      if (k !== "central") pin(center, mid + cols - 1);
      else if (active.case.variant !== "central-release" && !active.case.support_layers) {
        const c = active.case.central_mount;
        if (c === "footprint") pin(v, mid + Math.floor((m.rim + cols - 1) / 2));
        else pin(c === "edge" ? v : center, mid + m.rim);
      }
      if (isV(active)) pull(center, mid, k === "fdp" ? active.case.load : active.case.fds_load);
      if (k === "central") {
        // 背側三本には共通の一つの把持部から荷重を与える。
        const q = new Float32Array([center[mid * 3], 0, 5]);
        pull(q, 0, active.case.load);
      }
    }
    if (k === "a3" || k === "retinaculum_ulnar") pin(center, cols >> 1);
    if (k === "a3" || k === "retinaculum_radial") pin(center, n - 1 - (cols >> 1));
  }
  g.restore();
}
function draw3D() {
  if (!active?.loaded) return;
  const items = [],
    a = active.series.angle_deg[frameNo];
  $("strainScale").hidden = !isV(active) || !$("heat").checked || hidden.has("a3");
  if ($("bone").checked) {
    items.push(boneSurfaces[0], { ...boneSurfaces[1], v: rotated(boneSurfaces[1].v, a) });
  }
  if ($("combined").checked) sceneParts(items, other, sync(other, frameNo), true);
  sceneParts(items, active, frameNo);
  if ($("overlay").checked) sceneParts(items, ref, sync(ref, frameNo), false, true);
  let target = null;
  if (model.insertion && active.mesh.central) {
    const m = active.mesh.central,
      [, rows, cols] = m.shape,
      v = frame(m, frameNo);
    const j = 3 * ((rows >> 1) * cols + m.rim);
    target = [v[j], v[j + 1], v[j + 2]];
  }
  const focus = faceMap.center();
  if (focus) target = focus;
  model.render(items, a, !target && (!isV(active) || !Number($("slice").value)), isV(active), target);
  faceMap.draw();
  if ($("supports").checked) drawSupports();
  touch.marker();
  const k = gapKey();
  if (k && active.series[k + "_normal_lower_mm"]?.[frameNo] > 0) {
    const point = ["x", "y", "z"].map((axis) => active.series[k + "_normal_" + axis + "_mm"][frameNo]);
    const [x, y] = model.project(...point);
    const g = $("labels").getContext("2d");
    g.save();
    g.beginPath();
    g.arc(x, y, 6, 0, 2 * Math.PI);
    g.strokeStyle = "#203144";
    g.lineWidth = 5;
    g.stroke();
    g.strokeStyle = "#ff92bf";
    g.lineWidth = 2.7;
    g.stroke();
    g.restore();
  }
}
const model = new ModelScene($("scene"), $("labels"), draw3D);
function slicePath(g, v, f, offset, project) {
  const loops = sliceLoops(v, f, offset ? 1 : 0, offset);
  g.beginPath();
  for (const loop of loops) {
    g.moveTo(...project(...loop[0]));
    for (const p of loop.slice(1)) g.lineTo(...project(...p));
    g.closePath();
  }
}
function sliceMarks(g, m, v, offset, project) {
  const rows = m.shape[1];
  for (const mark of m.marks || []) {
    const { v: q, color } = stripe(m, v, mark);
    const points = [];
    for (let j = 0; j < 2 * rows; j++) {
      if ((j + 1) % rows === 0) continue;
      const i = 3 * j;
      if (q[i + 1] > offset === q[i + 4] > offset) continue;
      const t = (offset - q[i + 1]) / (q[i + 4] - q[i + 1]);
      points.push(project(q[i] * (1 - t) + q[i + 3] * t, q[i + 2] * (1 - t) + q[i + 5] * t));
    }
    if (points.length !== 2) continue;
    g.beginPath();
    g.moveTo(...points[0]);
    g.lineTo(...points[1]);
    g.lineWidth = mark.x === 0 ? 4 : 2.5;
    g.strokeStyle = "#274454";
    g.stroke();
    g.lineWidth -= 1.5;
    g.strokeStyle = color;
    g.stroke();
  }
}
function sectionLines(g, r, index, project, ghost, offset) {
  if (!r?.loaded || index < 0) return;
  const angle = isV(r) ? r.series.angle_deg[index] / 2 : 0;
  for (const [name, m] of Object.entries(r.mesh)) {
    if (hidden.has(name)) continue;
    const v = rotated(frame(m, index), -angle),
      [, rows, cols] = m.shape;
    slicePath(g, v, topology(rows, cols).f, offset, project);
    if (ghost) {
      g.setLineDash([4, 3]);
      g.strokeStyle = "#372b48";
      g.lineWidth = 1.25;
      g.stroke();
      g.setLineDash([]);
    } else {
      g.fillStyle = palette[name];
      g.fill("evenodd");
      g.strokeStyle = "#142c3888";
      g.lineWidth = 0.75;
      g.stroke();
      if (offset && $("marker").checked) sliceMarks(g, m, v, offset, project);
    }
  }
}
function crossSection() {
  const { g, w, h } = canvas2d($("section")),
    vol = isV(active),
    ang = active.series.angle_deg[frameNo];
  const offset = vol ? Number($("slice").value) : 0;
  const f = vol ? ang / 2 : 0,
    shift = active.case.plate_travel * (1 - Math.cos(ang * rad)),
    center = vol ? -5.5 - shift : 1.1;
  const scale = vol
    ? Math.min((w - 52) / (offset ? 20 : 11), (h - 31) / (offset ? 9 : 8.2))
    : Math.min((w - 43) / 20, (h - 28) / 13.7);
  const project = (y, z) => [w / 2 + y * scale, h / 2 - (z - center) * scale];
  $("cutInfo").hidden = !vol;
  $("cutInfo").textContent = offset ? "y = " + offset + " mm　白線は同じ材料点を追跡" : "PIP 軸を通る屈曲角の二等分面";
  g.save();
  g.beginPath();
  g.rect(0, 13, w, h - 26);
  g.clip();
  g.lineWidth = 0.8;
  g.strokeStyle = "#e3ebeb";
  const grid = vol && !offset ? 1 : 2;
  for (let i = -20; i <= 20; i += grid) {
    const [x, y] = project(i, i);
    g.beginPath();
    g.moveTo(x, 0);
    g.lineTo(x, h);
    g.moveTo(0, y);
    g.lineTo(w, y);
    g.stroke();
  }
  if ($("bone").checked) {
    for (const [bno, b] of boneSurfaces.entries()) {
      const v = rotated(b.v, ang * bno - f);
      slicePath(g, v, b.f, offset, project);
      g.fillStyle = b.color + "6a";
      g.fill("evenodd");
      g.strokeStyle = "#a89c84";
      g.lineWidth = 1.2;
      g.stroke();
    }
  }
  if (offset) {
    g.beginPath();
    g.moveTo(w / 2, 0);
    g.lineTo(w / 2, h);
    g.strokeStyle = "#728892";
    g.lineWidth = 1;
    g.setLineDash([3, 3]);
    g.stroke();
    g.setLineDash([]);
  }
  sectionLines(g, active, frameNo, project, false, offset);
  if (vol) {
    const m = active.mesh.a3,
      v = frame(m, -1),
      [, rows, cols] = m.shape;
    const length = active.series.a3_length_mm[frameNo],
      extension = active.series.a3_extension_mm[frameNo];
    $("length").textContent = "平均 " + mm(length - extension, 2) + " → " + mm(length, 2) + " mm";
    if ($("unstrained").checked && !hidden.has("a3")) {
      g.beginPath();
      g.setLineDash([3, 3]);
      // 参照中央面を同じ支持部の移動で表示。張力で生じた変形だけが輪郭に残る。
      if (offset) {
        const at = (j) => 0.5 * (v[j * cols * 3 + 1] + v[3 * (rows + j) * cols + 1]);
        let j = 0;
        while (j + 1 < rows - 1 && at(j + 1) < offset) j++;
        const t = (offset - at(j)) / (at(j + 1) - at(j));
        for (let k = 0; k < cols; k++) {
          const mid = (r, c) => 0.5 * (v[3 * (r * cols + k) + c] + v[3 * ((rows + r) * cols + k) + c]);
          const xz = (c) => (1 - t) * mid(j, c) + t * mid(j + 1, c);
          g.lineTo(...project(xz(0), xz(2) - shift));
        }
      } else {
        for (let j = 0; j < rows; j++) {
          const a = 3 * (j * cols + (cols >> 1)),
            b = a + 3 * rows * cols;
          g.lineTo(...project(0.5 * (v[a + 1] + v[b + 1]), 0.5 * (v[a + 2] + v[b + 2]) - shift));
        }
      }
      g.lineWidth = 1.45;
      g.strokeStyle = "#7031a9";
      g.stroke();
      g.setLineDash([]);
    }
  }
  if ($("overlay").checked) sectionLines(g, ref, sync(ref, frameNo), project, true, offset);
  g.restore();
  g.font = "11px -apple-system,sans-serif";
  g.fillStyle = "#526975";
  g.textAlign = "center";
  g.fillText("背側", w / 2, 11);
  g.fillText("掌側", w / 2, h - 2);
  g.fillText(offset ? "近位" : "尺側", 17, 11);
  g.fillText(offset ? "遠位" : "橈側", w - 17, 11);
  g.textAlign = "left";
  g.fillText(grid + " mm", 4, h - 2);
  g.strokeStyle = "#566f78";
  g.beginPath();
  g.moveTo(6, h - 16);
  g.lineTo(6 + grid * scale, h - 16);
  g.stroke();
}
const C = ["#008678", "#276ab3", "#c25b25", "#8551b8"];
const stationLabel = "標点の移動差（深指 − 浅指）";
const frictionLabel = "接触別の摩擦散逸";
const tendonPairs = [
  ["fds_radial_fdp_slip_mm", "橈側", C[0]],
  ["fds_ulnar_fdp_slip_mm", "尺側", C[1]],
];
const metricsV = [
  ["腱間の累積滑走", "mm", 1, tendonPairs],
  [
    "近位端の移動",
    "mm",
    1,
    [
      ["fdp_excursion_mm", "深指", C[2]],
      ["fds_radial_excursion_mm", "浅指・橈側", C[0]],
      ["fds_ulnar_excursion_mm", "浅指・尺側", C[1]],
    ],
  ],
  [
    "A3 の周方向ひずみ",
    "%",
    100,
    [
      ["a3_strain", "中央面", C[3]],
      ["a3_inside_strain", "内面", C[0]],
      ["a3_outside_strain", "外面", C[2]],
    ],
  ],
  [
    stationLabel,
    "mm",
    1,
    [
      ["fdp_minus_fds_p16_mm", "近位 16 mm", "#a12a6f"],
      ["fdp_minus_fds_p8_mm", "近位 8 mm", "#91590a"],
      ["fdp_minus_fds_p0_mm", "PIP 軸", C[1]],
    ],
  ],
  [
    "標点の長手位置",
    "mm",
    1,
    [
      ["fdp_marker_offset_mm", "深指屈筋腱", C[2]],
      ["fds_radial_marker_offset_mm", "浅・橈側", C[0]],
      ["fds_ulnar_marker_offset_mm", "浅・尺側", C[1]],
    ],
  ],
  [
    "A3 の伸び",
    "mm",
    1,
    [
      ["a3_extension_mm", "幅加重平均", C[3]],
      ["a3_centerline_extension_mm", "中央の標線", C[0]],
    ],
  ],
  [
    "A3 の位置別の伸び",
    "mm",
    1,
    [
      ["a3_proximal_edge_extension_mm", "近位縁", C[1]],
      ["a3_centerline_extension_mm", "中央", C[0]],
      ["a3_distal_edge_extension_mm", "遠位縁", C[2]],
    ],
  ],
  ["深指屈筋腱と A3 の滑走", "mm", 1, [["fdp_a3_slip_mm", "累積滑走", C[3]]]],
  [
    "腱の断面張力",
    "N",
    1,
    [
      ["fdp_tension_N", "深指屈筋腱", C[2]],
      ["fds_radial_tension_N", "浅・橈側", C[0]],
      ["fds_ulnar_tension_N", "浅・尺側", C[1]],
    ],
  ],
  [
    "接触荷重",
    "N",
    1,
    [
      ["fdp_a3_normal_N", "A3", C[3]],
      ["fds_radial_fdp_normal_N", "橈側", C[0]],
      ["fds_ulnar_fdp_normal_N", "尺側", C[1]],
    ],
  ],
  ["摩擦散逸", "N·mm", 1, [["friction_loss_N_mm", "累積", C[2]]]],
  [
    frictionLabel,
    "µJ",
    1000,
    [
      ["fds_radial_fdp_friction_N_mm", "浅指・橈側", C[0]],
      ["fds_ulnar_fdp_friction_N_mm", "浅指・尺側", C[1]],
      ["fdp_a3_friction_N_mm", "A3", C[3]],
    ],
  ],
  ["A3 の接触圧 P95", "MPa", 1, [["fdp_a3_p95_MPa", "面積加重", C[3]]]],
  ["FDS と中節骨の接触圧 P95", "MPa", 1, [["fds_p2_p95_MPa", "面積加重", C[1]]]],
  [
    "腱間の接触圧 P95",
    "MPa",
    1,
    [
      ["fds_radial_fdp_p95_MPa", "橈側", C[0]],
      ["fds_ulnar_fdp_p95_MPa", "尺側", C[1]],
    ],
  ],
  [
    "接触面積",
    "mm²",
    1,
    [
      ["fdp_a3_area_mm2", "A3", C[3]],
      ["fds_radial_fdp_area_mm2", "橈側", C[0]],
      ["fds_ulnar_fdp_area_mm2", "尺側", C[1]],
    ],
  ],
  ["両面で接触する位置の数", "箇所", 1, [["fdp_double_contact_nodes", "深指屈筋腱", C[2]]]],
];
const metricsD = [
  [
    "側索の背掌位置",
    "mm",
    1,
    [
      ["band_radial_section_z_mm", "橈側", C[0]],
      ["band_ulnar_section_z_mm", "尺側", C[1]],
    ],
  ],
  [
    "側索の橈尺位置",
    "mm",
    1,
    [
      ["band_radial_section_y_mm", "橈側", C[0]],
      ["band_ulnar_section_y_mm", "尺側", C[1]],
    ],
  ],
  [
    "側索の断面軸力",
    "N",
    1,
    [
      ["band_radial_tension_N", "橈側", C[0]],
      ["band_ulnar_tension_N", "尺側", C[1]],
    ],
  ],
  ["中央索の断面張力", "N", 1, [["central_tension_N", "中央索", C[2]]]],
  [
    "側索の線維ひずみ",
    "%",
    100,
    [
      ["band_radial_fiber_strain", "橈側", C[0]],
      ["band_ulnar_fiber_strain", "尺側", C[1]],
    ],
  ],
  [
    "骨との接触合力",
    "N",
    1,
    [
      ["p1_dorsal_resultant_N", "基節骨", C[0]],
      ["p2_dorsal_resultant_N", "中節骨", C[1]],
    ],
  ],
  [
    "骨との接触圧 P95",
    "MPa",
    1,
    [
      ["p1_dorsal_p95_MPa", "基節骨", C[0]],
      ["p2_dorsal_p95_MPa", "中節骨", C[1]],
    ],
  ],
  [
    "骨との接触面積",
    "mm²",
    1,
    [
      ["p1_dorsal_area_mm2", "基節骨", C[0]],
      ["p2_dorsal_area_mm2", "中節骨", C[1]],
    ],
  ],
];
const graphOptions = (r) => [
  ...(isV(r) ? metricsV : metricsD),
  ...(r.case.slip_x
    ? [
        [
          "腱間の滑走（符号付き x）",
          "mm",
          1,
          [
            ["fds_radial_fdp_slip_x_mm", "橈側", C[0]],
            ["fds_ulnar_fdp_slip_x_mm", "尺側", C[1]],
          ],
        ],
        ["深指と A3 の滑走（符号付き x）", "mm", 1, [["fdp_a3_slip_x_mm", "深指の相対移動", C[3]]]],
      ]
    : []),
  ["保持トルク", "N·mm", 1, [["holding_N_mm", "選択した機構", C[0]]]],
  ...(r.case.support_layers
    ? [
        ["中央索付着面の移動", "µm", 1000, [["interface_motion_mm", "P2 座標での最大値", C[1]]]],
        ["付着層の最小体積比", "倍", 1, [["interface_minimum_volume_ratio", "全積分点の最小値", C[1]]]],
        ["付着層のひずみエネルギー", "N·mm", 1, [["interface_energy_N_mm", "仮想付着層", C[1]]]],
      ]
    : []),
  [
    "仕事とエネルギー",
    "N·mm",
    1,
    [
      ["external_work_N_mm", "外力仕事", C[2]],
      ["elastic_energy_N_mm", "ひずみ", C[0]],
      ["energy_residual_N_mm", "残差", C[3]],
    ],
  ],
  ["めり込みの検査", "%", 100, [["surface_overlap_fraction", "許容値に対する割合", C[2]]]],
  ...Object.entries(r.checks?.normal_gap?.groups || {}).map(([k]) => [
    gapLabel(k),
    "µm",
    1000,
    [
      [k + "_normal_lower_mm", "面内の探索点", C[3]],
      [k + "_normal_solver_peak_mm", "積分点の最大", C[0]],
      [k + "_normal_limit_mm", "許容値", "#687386"],
    ],
  ]),
];
function chart() {
  const gap = gapKey();
  $("normalNote").hidden = !gap;
  if (gap) {
    const v = (field) => active.series[gap + "_normal_" + field]?.[frameNo];
    const face = v("lower_mm") > 0 && v("face_id"),
      limit = v("limit_mm");
    $("normalNote").textContent =
      "選択中の姿勢で、主面法線方向の最大貫入は " +
      mm(Math.floor(v("lower_mm") * 1e6) / 1000, 3) +
      "〜" +
      mm(Math.ceil(v("upper_mm") * 1e6) / 1000, 3) +
      " µm。許容値 " +
      mm(limit * 1000, 2) +
      " µm。" +
      (face
        ? " 桃色の輪は下限を確認した主面 " + face + " の点です。位置を示すため、奥にある点も表示します。"
        : " 内側にあると確認できた探索点はありません。") +
      " 保存座標を使った検算で、表示用の座標より細かく計算しています。";
  }
  $("stationNote").hidden = $("quantity").value !== stationLabel;
  $("frictionNote").hidden = !["摩擦散逸", frictionLabel].includes($("quantity").value);
  const { g, w, h } = canvas2d($("chart")),
    ax = active.case.angle;
  const [, unit, factor, lines] = graphOptions(active)[$("quantity").selectedIndex];
  let lo = 0,
    hi = 0;
  const datasets = [];
  for (const r of [active, ref]) {
    if (!r) continue;
    for (const [k, label, color] of lines) {
      if (!r.series[k]) continue;
      const values = r.series[k].map((x) => (x === null ? null : x * factor));
      datasets.push({ r, k, label, color, values });
      for (const v of values)
        if (v !== null) {
          lo = Math.min(v, lo);
          hi = Math.max(v, hi);
        }
    }
  }
  if (Math.abs(hi - lo) < 1e-8) hi = lo + 1;
  const range = hi - lo;
  lo -= 0.07 * range;
  hi += 0.07 * range;
  const xAt = (r, i) =>
    43 + ((w - 55) * (branch(r, i) === "屈曲" ? r.series.angle_deg[i] : 2 * ax - r.series.angle_deg[i])) / (2 * ax);
  const yAt = (v) => h - 25 - ((h - 36) * (v - lo)) / (hi - lo);
  g.font = "10px ui-monospace,monospace";
  g.textAlign = "right";
  for (let j = 0; j <= 3; j++) {
    const v = hi - 0.07 * range - (range * j) / 3,
      y = yAt(v);
    g.fillStyle = "#647781";
    g.fillText(mm(v, range < 0.1 ? 3 : range > 5 ? 1 : 2), 38, y + 3);
    g.beginPath();
    g.moveTo(43, y);
    g.lineTo(w - 12, y);
    g.strokeStyle = "#dce4e6";
    g.lineWidth = 0.8;
    g.stroke();
  }
  g.textAlign = "center";
  for (let i = 0; i <= 4; i++) {
    const x = 43 + ((w - 55) * i) / 4;
    g.fillText(String(ax * (1 - Math.abs(i - 2) / 2)) + "°", x, h - 7);
    if (i === 2) {
      g.beginPath();
      g.moveTo(x, 6);
      g.lineTo(x, h - 24);
      g.stroke();
    }
  }
  for (const { r, values, color } of datasets) {
    g.strokeStyle = color;
    g.lineWidth = r === ref ? 1.5 : 2.2;
    g.lineJoin = "round";
    g.setLineDash(r === ref ? [5, 4] : []);
    let pen = false;
    g.beginPath();
    for (let i = 0; i < values.length; i++) {
      if (values[i] === null) {
        pen = false;
        continue;
      }
      if (pen) g.lineTo(xAt(r, i), yAt(values[i]));
      else g.moveTo(xAt(r, i), yAt(values[i]));
      pen = true;
    }
    g.stroke();
  }
  const x = xAt(active, frameNo);
  g.setLineDash([]);
  g.strokeStyle = "#415767";
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(x, 6);
  g.lineTo(x, h - 24);
  g.stroke();
  $("readouts").replaceChildren();
  for (const { r, values, color, label } of datasets) {
    if (r !== active) continue;
    const value = values[frameNo];
    if (value !== null) {
      g.beginPath();
      g.arc(x, yAt(value), 4.3, 0, Math.PI * 2);
      g.fillStyle = color;
      g.fill();
      g.strokeStyle = "white";
      g.lineWidth = 1.3;
      g.stroke();
    }
    const b = document.createElement("div");
    b.innerHTML =
      '<p style="color:' +
      color +
      '">' +
      label +
      "</p><strong>" +
      mm(value, Math.abs(value) < 0.1 ? 3 : 2) +
      "</strong><small>" +
      unit +
      "</small>";
    $("readouts").append(b);
  }
  const key = (r) => {
    if (!ref || active.case.solid_layers !== ref.case.solid_layers) return form(r);
    if (active.case.variant !== ref.case.variant || active.case.load !== ref.case.load) return variantName(r);
    if (active.case.increment !== ref.case.increment) return r.case.increment + "°刻み";
    if (active.case.penalty !== ref.case.penalty) return "接触 ×" + r.case.penalty;
    if (active.case.contact_points !== ref.case.contact_points) return "接触 " + r.case.contact_points + " 点";
    if (active.case.support_layers !== ref.case.support_layers)
      return r.case.support_layers ? "付着層 " + r.case.support_layers + " 分割" : "直接固定";
    if (active.case.support_modulus !== ref.case.support_modulus) return r.case.support_modulus + " MPa";
    if (active.case.support_recess !== ref.case.support_recess) return "近位壁の後退比 " + (r.case.support_recess || 0);
    if (active.case.support_distortion !== ref.case.support_distortion) return "等容係数 " + (r.case.support_distortion || 0);
    if (active.case.support_compression !== ref.case.support_compression) return "圧縮指数 " + (r.case.support_compression || 0);
    if (active.case.support_profile !== ref.case.support_profile || active.case.support_grade !== ref.case.support_grade)
      return supportProfile[r.case.support_profile || "uniform"] + "・" + supportGrade[r.case.support_grade || "constant"];
    if (active.case.position_correction !== ref.case.position_correction)
      return r.case.position_correction ? "位置の残差あり" : "位置の残差なし";
    if (active.case.paired_contact !== ref.case.paired_contact)
      return r.case.paired_contact ? "両面から積分" : "主面から積分";
    if (active.case.contact_tangent !== ref.case.contact_tangent)
      return { rim: "縁の微分", interior: "面内の微分", full: "面内と縁の微分" }[r.case.contact_tangent] || "従来の接線";
    if (active.case.section_order !== ref.case.section_order)
      return r.case.section_order ? "区間 " + r.case.section_order + " 点" : "固定 4 点";
    if (active.case.support_resolution !== ref.case.support_resolution)
      return "骨面への適合 " + (r.case.support_resolution || 8) + " 分割";
    if (active.case.mount_substeps !== ref.case.mount_substeps)
      return "付着変位 " + (r.case.mount_substeps || 1) + " 分割";
    if (active.case.nominal_penalty !== ref.case.nominal_penalty)
      return r.case.nominal_penalty ? "公称厚さで固定" : "自動係数";
    if (active.case.tensor_penalty !== ref.case.tensor_penalty) return r.case.tensor_penalty ? "係数補正" : "元の係数";
    if (active.case.central_shell !== ref.case.central_shell)
      return r.case.central_shell === "standard" ? "標準シェル" : "EAS";
    if (active.case.peripheral_shell !== ref.case.peripheral_shell)
      return r.case.peripheral_shell === "standard" ? "側索・靱帯も標準" : "側索・靱帯は EAS";
    if (active.case.central_mount !== ref.case.central_mount) return mounts[r.case.central_mount];
    if (active.case.fdp_length_factor !== ref.case.fdp_length_factor) return "FDP 長手 ×" + (r.case.fdp_length_factor || 1);
    if (active.case.fdp_width_factor !== ref.case.fdp_width_factor) return "FDP 幅 ×" + r.case.fdp_width_factor;
    if (active.case.a3_refinement !== ref.case.a3_refinement) return "A3 面内 ×" + r.case.a3_refinement;
    if (active.case.fdp_section !== ref.case.fdp_section) return "FDP " + fdpSections[r.case.fdp_section];
    if (active.case.fds_edges !== ref.case.fds_edges) return "FDS " + fdsEdges[r.case.fds_edges];
    if (active.case.layer_spacing !== ref.case.layer_spacing)
      return r.case.layer_spacing === "graded" ? "表層で細分" : "等間隔";
    if (active.case.volar_grid !== ref.case.volar_grid)
      return { native: "各格子の形状", fine: "L2 から抽出", coarse: "L0 を細分" }[r.case.volar_grid];
    if (active.case.level !== ref.case.level) return "分割 " + r.case.level;
    if (active.case.bone_level !== ref.case.bone_level) return "骨の分割 " + r.case.bone_level;
    if (active.case.reverse !== ref.case.reverse) return r.case.reverse ? "入替" : "通常";
    if (active.case.extension !== ref.case.extension) return "延長 " + r.case.extension + " mm";
    if (active.case.plate_travel !== ref.case.plate_travel) return "掌側板 " + r.case.plate_travel + " mm";
    if (active.case.shift !== ref.case.shift) return "停止位置 " + r.case.shift + " mm";
    if (active.case.mu !== ref.case.mu) return "μ " + r.case.mu;
    if (active.case.dynamic !== ref.case.dynamic) return r.case.dynamic ? "動解析" : "準静的";
    if (active.case.central_grid !== ref.case.central_grid)
      return { nested: "辺を二等分", uniform: "等間隔", cosine: "旧分割" }[r.case.central_grid];
    if (active.case.extensor_profile !== ref.case.extensor_profile) return profiles[r.case.extensor_profile];
    if (active.case.sheath_scale !== ref.case.sheath_scale) return "A3 剛性 ×" + r.case.sheath_scale;
    if (active.case.traction !== ref.case.traction) return r.case.traction === "area" ? "実面積" : "要素座標";
    if (active.case.fds_load !== ref.case.fds_load) return "FDS 各 " + r.case.fds_load + " N";
    return r === active ? "選択中" : "照合";
  };
  const hasReference = datasets.some((item) => item.r === ref);
  $("keys").innerHTML =
    "<span><i></i>" +
    key(active) +
    "</span>" +
    (hasReference ? '<span><i class="dashed"></i>' + key(ref) + "</span>" : "");
  $("syncNote").hidden = !ref || (hasReference && sync(ref, frameNo) >= 0);
  $("syncNote").textContent = hasReference
    ? "照合側にはこの角度の保存状態がありません"
    : "照合側にはこの量の記録がありません";
}
function current() {
  const cols = isV(active)
    ? [
        ["a3_extension_mm", "A3 中央面の伸び（幅平均）", "mm", 1],
        ["a3_strain", "A3 周方向ひずみ（幅平均）", "%", 100],
        ["fdp_tension_N", "深指屈筋腱の断面張力", "N", 1],
        ["fdp_a3_normal_N", "A3 の法線荷重", "N", 1],
        ["fds_radial_fdp_slip_mm", "浅・深の累積滑走（橈側）", "mm", 1],
        ["fds_ulnar_fdp_slip_mm", "浅・深の累積滑走（尺側）", "mm", 1],
        ["fdp_a3_slip_mm", "深指屈筋腱と A3 の累積滑走", "mm", 1],
        ["holding_N_mm", "保持トルク", "N·mm", 1],
      ]
    : [
        ["band_radial_section_z_mm", "橈側の側索・背掌位置", "mm", 1],
        ["band_ulnar_section_z_mm", "尺側の側索・背掌位置", "mm", 1],
        ["central_tension_N", "中央索の断面張力", "N", 1],
        ["holding_N_mm", "保持トルク", "N·mm", 1],
        ["band_radial_tension_N", "橈側の側索の軸力", "N", 1],
        ["band_ulnar_tension_N", "尺側の側索の軸力", "N", 1],
        ["p1_dorsal_resultant_N", "基節骨への接触合力", "N", 1],
        ["p2_dorsal_resultant_N", "中節骨への接触合力", "N", 1],
      ];
  const ri = sync(ref, frameNo);
  $("values").innerHTML = cols
    .map(([key, title, unit, factor]) => {
      const val = (r, i) =>
        r?.series[key]?.[i] == null ? "—" : mm(r.series[key][i] * factor, key === "a3_extension_mm" ? 4 : 3);
      return (
        "<div><p>" +
        title +
        "</p><b>" +
        val(active, frameNo) +
        " " +
        unit +
        "</b>" +
        (ref ? "<small>照合　" + val(ref, ri) + " " + unit + "</small>" : "") +
        "</div>"
      );
    })
    .join("");
}
let responseRows = [],
  sensitivityRows = [];
// 荷重差そのものの分割依存性。左右で刻み・荷重履歴と FDS の張力を固定する。
function setLoadSensitivity(group) {
  sensitivityRows = [];
  $("sensitivityRows").replaceChildren();
  $("loadSensitivity").hidden = true;
  const fixed = group.filter((r) => r.case.fds_load === active.case.fds_load);
  if (fixed.length < 2) return;
  const lo = fixed[0].case.load,
    hi = fixed.at(-1).case.load;
  const settings = ["solid_layers", "level", "penalty"];
  const variants = measured
    .filter((q) => accepted(q) && same(active, q, ["load", ...settings]))
    .sort(
      (a, b) =>
        a.case.penalty - b.case.penalty || a.case.level - b.case.level || a.case.solid_layers - b.case.solid_layers,
    );
  for (const high of variants.filter((q) => q.case.load === hi)) {
    const low = variants.find((q) => q.case.load === lo && same(high, q, ["load"]));
    if (!low) continue;
    const row = $("sensitivityRows").insertRow();
    if (same(active, high, ["load"])) row.className = "chosen";
    row.insertCell().textContent = form(high);
    row.insertCell().textContent = ["粗", "中", "細"][high.case.level];
    row.insertCell().textContent = "×" + high.case.penalty;
    const cells = Array.from({ length: 3 }, () => row.insertCell());
    sensitivityRows.push({ high, low, cells });
  }
  $("loadSensitivity").hidden = sensitivityRows.length < 2;
  $("loadSensitivityTitle").textContent =
    "FDP " + lo + " → " + hi + " N での変化を分割ごとに比較（FDS 各 " + active.case.fds_load + " N）";
}
function setExcursion(r) {
  $("excursion").hidden = !r.excursion.length;
  $("excursionRows").replaceChildren();
  if (!r.excursion.length) return;
  const { fdp, fds } = Object.fromEntries(r.excursion.map((e) => [e.tendon, e.excursion_90_mm]));
  $("jointMotion").textContent =
    "屈曲 0 → 90°　深指 " +
    mm(fdp) +
    " mm、浅指 " +
    mm(fds) +
    " mm。浅指は 10° あたり平均 " +
    mm(fds / 9) +
    " mm、90° での移動量の差（深指 − 浅指）は " +
    mm(fdp - fds) +
    " mm です。";
  for (const e of r.excursion) {
    const row = $("excursionRows").insertRow();
    for (const value of [
      e.tendon === "fdp" ? "深指屈筋腱" : "浅指屈筋腱",
      mm(e.slope_0_80_mm_per_rad),
      mm(e.franko_mean_mm_per_rad, 2) + " ± " + mm(e.franko_sem_mm_per_rad, 2),
      mm(100 * e.slope_difference_fraction, 1) + "%",
      mm(e.change_15_60_mm),
      mm(e.franko_fit_15_60_mm),
    ])
      row.insertCell().textContent = value;
  }
}
function setLoadResponse() {
  const group =
    isV(active) && accepted(active)
      ? measured
          .filter((q) => accepted(q) && same(active, q, ["load", "fds_load"]))
          .sort((a, b) => b.case.fds_load - a.case.fds_load || a.case.load - b.case.load)
      : [];
  $("loadResponse").hidden = group.length < 2;
  $("loadRows").replaceChildren();
  setLoadSensitivity(group);
  forcePlot.set(group.filter((r) => r.case.fds_load === active.case.fds_load));
  responseRows = group.map((run) => {
    const row = $("loadRows").insertRow();
    const target = row.insertCell();
    if (run === active) {
      target.textContent = "選択中";
      row.className = "chosen";
    } else {
      if (run === ref) row.className = "compared";
      const button = document.createElement("button");
      button.textContent = run === ref ? "照合中" : "照合する";
      button.setAttribute("aria-label", "A3 の伸びを " + label(run) + " と照合");
      button.onclick = async () => {
        const source = active;
        $("quantity").value = "A3 の伸び";
        await select(source, run);
        if (active === source && ref === run) $("stage").scrollIntoView({ block: "center" });
      };
      target.append(button);
    }
    row.insertCell().textContent = run.case.load;
    row.insertCell().textContent = run.case.fds_load;
    const cells = Array.from({ length: 5 }, () => row.insertCell());
    return { run, cells };
  });
}
function loadResponse() {
  if ($("loadResponse").hidden) return;
  $("loadPose").textContent = branch(active, frameNo) + " " + active.series.angle_deg[frameNo] + "°";
  forcePlot.draw();
  for (const { run, cells } of responseRows) {
    // 荷重だけが異なる試験は指定保存角度列も同じ。
    const s = run.series;
    const values = [
      s.a3_extension_mm[frameNo],
      s.a3_strain[frameNo] * 100,
      s.fdp_a3_normal_N[frameNo],
      s.fds_radial_fdp_slip_mm[frameNo],
      s.fds_ulnar_fdp_slip_mm[frameNo],
    ];
    cells.forEach((cell, i) => (cell.textContent = mm(values[i], i === 0 ? 4 : 3)));
  }
  const keys = ["a3_extension_mm", "fds_radial_fdp_slip_mm", "fds_ulnar_fdp_slip_mm"];
  for (const { high, low, cells } of sensitivityRows) {
    keys.forEach((k, i) => {
      const delta = high.series[k][frameNo] - low.series[k][frameNo];
      cells[i].textContent = (delta >= 0.00005 ? "+" : "") + mm(delta, 4);
    });
  }
}
function redraw() {
  if (!active?.loaded) return;
  const a = active.series.angle_deg[frameNo];
  $("angle").textContent = +a.toFixed(2) + "°";
  $("phase").textContent = branch(active, frameNo);
  $("time").textContent = active.case.dynamic
    ? mm(active.times[frameNo] - active.times[0]) + " s　荷重保持後"
    : "準静的解析";
  $("slider").value = frameNo;
  draw3D();
  crossSection();
  chart();
  current();
  loadResponse();
  layerPlot.draw();
  touch.draw();
}
function stop() {
  play = false;
  cancelAnimationFrame(raf);
  $("play").textContent = "▶";
  $("play").setAttribute("aria-label", "再生");
}
function choose(i) {
  stop();
  frameNo = Math.max(0, Math.min(active.times.length - 1, i));
  redraw();
}
function nearest(r, a, branchName) {
  let best = 0,
    error = Infinity;
  r.series.angle_deg.forEach((v, i) => {
    const diff = Math.abs(v - a) + (branchName !== branch(r, i) && a !== r.case.angle ? 500 : 0);
    if (diff < error) {
      error = diff;
      best = i;
    }
  });
  return best;
}
function run(time) {
  if (!play) return;
  const duration = Number($("speed").value) * 1000;
  const phase = ((time - started) % duration) / duration;
  const n = Math.round((active.times.length - 1) * phase);
  if (n !== frameNo) {
    frameNo = n;
    redraw();
  }
  raf = requestAnimationFrame(run);
}
function toggle() {
  if (play) {
    stop();
    return;
  }
  if (!active?.loaded) return;
  play = true;
  $("play").textContent = "Ⅱ";
  $("play").setAttribute("aria-label", "一時停止");
  started = performance.now() - (frameNo / (active.times.length - 1)) * Number($("speed").value) * 1000;
  raf = requestAnimationFrame(run);
}
function jump(a, dir) {
  choose(nearest(active, a, dir));
  $("stage").scrollIntoView({ behavior: "smooth", block: "center" });
}
function milestones() {
  const bar = $("milestones");
  bar.replaceChildren();
  const action = (label, run) => {
    const b = document.createElement("button");
    b.textContent = label;
    b.onclick = run;
    bar.append(b);
  };
  for (const p of thicknessPairs) {
    const label = "A3 の面圧差　" + p.low.case.solid_layers + "→" + p.high.case.solid_layers + " 層";
    action(label, () => showThickness(p));
  }
  const gap = active.checks.normal_gap?.worst;
  if (gap && gap.phase !== "preload" && active.series.angle_deg.includes(gap.angle_deg))
    action("法線貫入を確認　" + gapPhase[gap.phase] + " " + gap.angle_deg + "°", () => {
      $("quantity").value = gapLabel(gap.group);
      $("slice").value = "0";
      jump(gap.angle_deg, gapPhase[gap.phase]);
    });
  if (isV(active)) {
    const lengths = active.series.a3_extension_mm;
    const i = lengths.indexOf(Math.max(...lengths)),
      a = active.series.angle_deg[i];
    action("A3 の最大伸び　" + mm(lengths[i], 4) + " mm ・ " + branch(active, i) + " " + a + "°", () => {
      $("quantity").value = "A3 の伸び";
      $("slice").value = "0";
      jump(a, branch(active, i));
    });
    action("腱間の滑走を縦断面で見る", () => {
      $("quantity").value = "腱間の累積滑走";
      $("slice").value = "1.5";
      $("marker").checked = true;
      jump(active.case.angle, "屈曲");
    });
    if (accepted(active) && loadControl(active))
      action("張力と A3 の伸びを比べる", () => {
        stop();
        $("loadResponse").scrollIntoView({ behavior: "smooth", block: "start" });
      });
    if (layerPlot.rows.length > 1)
      action("A3 の厚さ方向を比べる", () => {
        stop();
        $("through").open = true;
        layerPlot.draw();
        $("through").scrollIntoView({ behavior: "smooth", block: "center" });
      });
    const dx = ready.find((q) => q.case.slip_x && accepted(q) && same(active, q, ["slip_x"]));
    if (dx)
      action("滑走の向きを見る", async () => {
        if (active !== dx) await select(dx);
        if (active !== dx) return;
        $("quantity").value = "腱間の滑走（符号付き x）";
        $("slice").value = "1.5";
        $("marker").checked = true;
        jump(dx.case.angle, "屈曲");
      });
    for (const [key, tendon] of [
      ["load", "FDP"],
      ["fds_load", "FDS 各"],
    ]) {
      const load = loadControl(active, key);
      if (load)
        action(tendon + " " + load.case[key] + " N と比較", () => {
          $("quantity").value = "A3 の周方向ひずみ";
          select(active, load);
        });
    }
  } else {
    const profile = (name) =>
      ready.find((q) => accepted(q) && q.case.extensor_profile === name && same(q, active, ["extensor_profile"]));
    const thick = profile("qian"),
      thin = profile("fitted");
    if (thick && thin)
      action("中央索と側索の厚さを比較", async () => {
        $("quantity").value = "保持トルク";
        $("overlay").checked = true;
        await select(thick, thin);
        if (active === thick && ref === thin) jump(thick.case.angle, "屈曲");
      });
    for (const variant of ["central-release", "triangle-release", "transverse-release"]) {
      const released = ready.find(
        (q) => q.case.variant === variant && accepted(q) && same(q, active, ["variant", "angle"]),
      );
      const intact =
        released && ready.find((q) => accepted(q) && q.case.variant === "intact" && same(q, released, ["variant"]));
      if (intact)
        action(variants[variant] + "・" + released.case.angle + "°対照", async () => {
          $("quantity").value = variant === "central-release" ? "側索の断面軸力" : "側索の背掌位置";
          $("overlay").checked = true;
          await select(released, intact);
          if (active === released && ref === intact) jump(released.case.angle, "屈曲");
        });
    }
  }
  const available = ready
    .filter((q) => q !== active && accepted(q) && same(active, q, ["solid_layers"]))
    .sort((a, b) => b.case.solid_layers - a.case.solid_layers);
  const match = available.find((q) => !q.case.solid_layers || !active.case.solid_layers);
  const fine = available.find((q) => q.case.solid_layers === 8);
  if (fine && fine !== match)
    action("立体 8 層と照合", () => {
      $("overlay").checked = true;
      select(active, fine);
    });
  if (match)
    action(form(match) + " と照合", () => {
      $("overlay").checked = true;
      select(active, match);
    });
  if (!match && isV(active)) {
    const solid = ready
      .filter(
        (q) =>
          accepted(q) &&
          q.case.solid_layers > 0 &&
          same(active, q, ["solid_layers", "penalty"]) &&
          ready.some((p) => accepted(p) && !p.case.solid_layers && same(q, p, ["solid_layers"])),
      )
      .sort((a, b) => b.case.solid_layers - a.case.solid_layers)[0];
    if (solid) {
      const shell = ready.find((q) => accepted(q) && !q.case.solid_layers && same(solid, q, ["solid_layers"]));
      action("シェルと立体を照合（" + solid.case.solid_layers + " 層・接触 ×" + solid.case.penalty + "）", () => {
        $("overlay").checked = true;
        select(solid, shell);
      });
    }
  }
  bar.hidden = !bar.childElementCount;
}
const checkMark = (ok, text) => '<span class="status ' + (ok ? "" : "bad") + '">' + text + "</span>";
function loadControl(r, key = "load") {
  return measured
    .filter((q) => accepted(q) && same(r, q, [key]) && q.case[key] !== r.case[key])
    .sort((a, b) => Math.abs(b.case[key] - r.case[key]) - Math.abs(a.case[key] - r.case[key]))[0];
}
function convergence(s) {
  if (!s.scopes?.length) return;
  const axes = Object.keys(s.scopes[0].required);
  const box = $("convergence");
  box.hidden = false;
  box.innerHTML =
    "<table><thead><tr><th>基準条件の照合</th>" +
    axes.map((k) => "<th>" + axisNames[k] + "</th>").join("") +
    "</tr></thead><tbody></tbody></table>";
  for (const scope of s.scopes) {
    const tr = box.querySelector("tbody").insertRow();
    tr.insertCell().textContent = scope.label ?? (scope.variant === "flexors" ? "掌側" : "背側");
    for (const key of axes) {
      const ok = scope.required[key];
      tr.insertCell().innerHTML = ok == null ? "未評価" : checkMark(ok, ok ? "合格" : "未達");
    }
  }
}
function audit() {
  $("runs").replaceChildren();
  for (const r of list) {
    const tr = document.createElement("tr"),
      s = r.summary,
      m = s.metrics;
    const row = (v) => {
      const cell = tr.insertCell();
      cell.innerHTML = v;
      return cell;
    };
    if (r.series) {
      const b = document.createElement("button");
      b.textContent = label(r) + (r.mesh ? "" : " ｜ 数値で照合");
      b.onclick = () => {
        if (r.mesh) select(r);
        else {
          const candidates = ready.filter((q) => eligible(q, r));
          const a = candidates.includes(active) ? active : candidates[0];
          if (!a) return;
          select(a, r);
        }
        $("stage").scrollIntoView({ block: "center" });
      };
      b.disabled = !r.mesh && !ready.some((q) => eligible(q, r));
      row("").append(b);
    } else {
      const cell = row(label(r));
      const note = document.createElement("small");
      note.className = "reason";
      const phases = { preload: "荷重立上げ", flexion: "屈曲", extension: "伸展" };
      const phase = phases[s.last_phase] || "";
      const last = s.last_geometry;
      const parts = { ...partNames, p1: "基節骨", p2: "中節骨" };
      const pairName = (name) =>
        name
          ?.split("_into_")
          .map((k) => parts[k])
          .join(" / ");
      const contact = pairName(last?.pair);
      const [key, first] = Object.entries(last?.first_excess || {}).sort((a, b) => a[1].step - b[1].step)[0] || [];
      note.textContent =
        (s.last_angle_deg == null
          ? "収束姿勢なし"
          : "最終収束 " + phase + " " + mm(last?.angle_deg ?? s.last_angle_deg, 2) + "°") +
        (contact
          ? "　" +
            contact +
            "　貫入 " +
            mm(last.overlap_mm, 4) +
            " mm（上限 " +
            mm(last.limit_mm, last.limit_mm < 0.0001 ? 6 : 4) +
            " mm）"
          : "") +
        (last?.tissue
          ? "　この姿勢の最小体積比 " +
            mm(last.minimum_volume_ratio) +
            "（" +
            (parts[last.tissue] || last.tissue) +
            "）"
          : "") +
        (first
          ? "　貫入の初回超過 " + phases[first.phase] + " " + mm(first.angle_deg, 2) + "°（" + pairName(key) + "）"
          : "") +
        "　" +
        (s.reason || "");
      cell.append(note);
    }
    row(checkMark(accepted(r), badge(r)));
    const proof = r.checks?.normal_gap;
    row(
      m
        ? mm(m.max_overlap_fraction * 100, 1) +
            "%" +
            (proof
              ? " ／ " +
                (proof.unresolved ? "未確定" : mm((proof.worst.lower_mm / proof.worst.limit_mm) * 100, 2) + "%")
              : "")
        : "—",
    );
    row(mm(m?.minimum_volume_ratio));
    row(m ? mm((100 * m.max_work_error_N_mm) / m.work_variation_N_mm, 2) + "%" : "—");
    row(mm(s.process_s, 1) + " s");
    row(mm(s.peak_rss_bytes / 1048576, 0) + " MiB");
    $("runs").append(tr);
  }
  $("auditIntro").textContent =
    "単独検査は各計算の収束、変形、接触、力と仕事の検算です。シェルと立体の一致は別に判定します。最大貫入は各部位の上限に対する比の最大値です。";
  if (list.some((r) => r.checks?.normal_gap)) {
    $("auditIntro").textContent +=
      " 貫入欄で値が二つのときは従来の幾何検査と、主面の法線方向に探索した下限を順に示します。後者は面全体で上限も確認し、許容内と確認できない条件を棄却しました。";
    $("solverLabel").textContent = "FEBio 4.13　R5・接触積分の追加試験";
  }
  if (data.study) {
    const s = data.study;
    if (s.bone_clearance) {
      const b = s.bone_clearance.minimum;
      $("auditIntro").textContent += s.bone_clearance.ok
        ? "　骨の表面どうしは、0.25° ごとの最小距離が " +
          mm(b.angle_deg, 2) +
          "° の " +
          mm(b.triangle_gap_mm, 4) +
          " mm。指定回転の途中を含めた下限は " +
          mm(Math.floor(b.lower_bound_mm * 10000) / 10000, 4) +
          " mm です。軟骨は含みません。"
        : "　指定角度の間で骨の表面が離れていることを確認できませんでした。";
    }
    $("scope").innerHTML =
      "<b>全 " +
      s.total +
      " 条件中、単独合格 " +
      s.completed +
      "、基準外 " +
      s.rejected +
      "、未完了 " +
      s.failed +
      "。</b> " +
      "形状を再生できるのは " +
      ready.length +
      " 条件です。全条件の判定は trials.csv と p02.json に記録しています。";
    if (s.repeats)
      $("scope").textContent +=
        " 滑走の x 成分の記録を追加して再計算した " +
        s.repeats +
        " 組のうち、全共通系列が許容差内だったのは " +
        s.reproduced +
        " 組です。";
    const overall = $("overall");
    overall.hidden = false;
    overall.classList.toggle("bad", !s.full);
    overall.textContent = s.suite === "full"
      ? (s.full ? "P02 全項目合格" : "P02 未達")
      : (s.pair_ok === false ? "P02 未達（部分試験）" : "P02 一部の条件のみ");
    convergence(s);
  }
}
const fieldTitle = (k) => {
  const sections = {
    holding_N_mm: "保持トルク",
    a3_strain: "A3 中央面ひずみ",
    a3_extension_mm: "A3 中央面伸び",
    a3_inside_strain: "A3 内面ひずみ",
    a3_outside_strain: "A3 外面ひずみ",
    external_work_N_mm: "外力仕事",
    friction_loss_N_mm: "摩擦散逸",
    elastic_energy_N_mm: "ひずみエネルギー",
    a3_fiber_strain: "A3 線維ひずみ",
    a3_axial_MPa: "A3 線維方向応力",
  };
  if (k in sections) return sections[k];
  const suffixes = {
    tension_N: "断面軸力",
    fiber_strain: "線維ひずみ",
    axial_MPa: "線維方向応力",
    section_force_N: "断面合力",
    section_moment_N_mm: "断面モーメント",
    section_y_mm: "橈尺位置",
    section_z_mm: "背掌位置",
    resultant_N: "接触合力",
    p95_MPa: "面圧 P95",
    slip_mm: "累積滑走",
    slip_x_mm: "滑走の x 成分",
  };
  for (const [name, label] of Object.entries({ ...contacts, ...partNames })) {
    if (k.startsWith(name + "_") && suffixes[k.slice(name.length + 1)])
      return label + "　" + suffixes[k.slice(name.length + 1)];
  }
  return k;
};
function interval(v) {
  if (!v) return "なし";
  const [a, b] = v.map((x) => Number(x.toFixed(2)));
  return a === b ? a + "° 時点で接触" : a + " → " + b + "°";
}
function inspection() {
  Array.from($("runs").rows).forEach((tr, i) => {
    tr.classList.toggle("chosen", list[i] === active);
    tr.classList.toggle("compared", list[i] === ref);
  });
  const m = active.summary.metrics,
    checks = active.checks;
  const gaps = Object.values(checks.surface_overlap.pairs).sort((a, b) => b.mm / b.limit_mm - a.mm / a.limit_mm);
  const entries = [
    ["全体の力残差", m.force_residual_N.toExponential(2) + " N"],
    ["全体のモーメント残差", m.moment_residual_N_mm.toExponential(2) + " N·mm"],
    ["最大仕事残差", mm(m.max_work_error_N_mm, 5) + " N·mm / 許容 " + mm(checks.work_balance.limit_N_mm, 5)],
    ["保存状態", active.summary.steps + " 増分（追加 " + active.summary.extra_steps + "）"],
    ["骨の最小標本間隔", mm(checks.surface_overlap.min_bone_gap_mm) + " mm"],
    [
      "最大表面貫入 / 局所上限",
      gaps.length
        ? mm(gaps[0].mm, 5) + " / " + mm(gaps[0].limit_mm, 5) + " mm　" + mm(gaps[0].angle_deg, 1) + "°"
        : "貫入なし",
    ],
  ];
  if (checks.normal_gap) {
    const audit = checks.normal_gap,
      q = audit.worst;
    entries.push([
      "主面法線方向の貫入",
      gapName(q.group) +
        "　" +
        gapPhase[q.phase] +
        " " +
        mm(q.angle_deg, 2) +
        "°<br>" +
        mm(q.lower_mm, 6) +
        "〜" +
        mm(q.upper_mm, 6) +
        " mm　許容 " +
        mm(q.limit_mm, 5) +
        " mm<br>" +
        "積分点の最大 " +
        mm(q.solver_peak_mm, 6) +
        " mm<br>" +
        "検査領域 × 保存状態で超過 " +
        audit.exceeded +
        " 件、未確定 " +
        audit.unresolved +
        " 件",
    ]);
  }
  for (const [k, v] of Object.entries(contacts))
    if (checks[k + "_contact"]) {
      const p = checks[k + "_contact"];
      const start = p.onset_deg;
      entries.push([
        v,
        "最大接触荷重 " +
          mm(m[k + "_peak_load_N"]) +
          " N<br>最大接触面積 " +
          mm(m[k + "_peak_area_mm2"]) +
          " mm²" +
          "<br>積分点の最大貫入 " +
          mm(p.peak_overlap_mm, 5) +
          " mm" +
          "<br>接触開始（屈曲）　" +
          interval(start.flexion) +
          "<br>接触開始（伸展）　" +
          interval(start.extension),
      ]);
    }
  $("details").innerHTML = entries.map(([a, b]) => "<div><b>" + a + "</b>" + b + "</div>").join("");
  const diff = $("difference");
  diff.replaceChildren();
  if (!ref) return;
  const report = data.pairs.find(
    (p) => [p.first, p.second].includes(id(active)) && [p.first, p.second].includes(id(ref)),
  );
  if (!report?.curves) {
    diff.innerHTML =
      "<h3>条件の比較</h3><p class='note'>" +
      label(active) +
      " と " +
      label(ref) +
      " を同じ角度で比較しています。荷重・材料・付着条件の違いや、一度に複数の設定を変えた組は収束判定に含めません。</p>";
    return;
  }
  const otherLabel = label(list.find((r) => id(r) === report.second));
  const which = report.axis === "solid_layers" ? "シェル・立体と層数" : axisNames[report.axis];
  diff.innerHTML =
    "<h3>" +
    which +
    "の照合　" +
    checkMark(report.ok, report.ok ? "この一対は合格" : "基準外を含む") +
    "</h3>" +
    "<p class='note'>共通角度における最大絶対差を、基準側（" +
    otherLabel +
    "）のピークで規格化。角度を押すと該当する保存状態へ移ります。面圧は両方が接触中の点で比較します。</p>" +
    '<div class="tableBox"><table><thead><tr><th>観測量</th><th>最大絶対差</th><th>ピーク比</th><th>許容差</th><th>最大差の姿勢</th><th>判定</th></tr></thead><tbody></tbody></table></div>';
  const tbody = diff.querySelector("tbody");
  const contactRows = [];
  for (const [k, c] of Object.entries(report.curves)) {
    if (c.group === "contact" && k.endsWith("_onset_deg")) {
      const part = k.slice(0, -10),
        j = part.lastIndexOf("_");
      const side = part.slice(j + 1) === "extension" ? "伸展" : "屈曲";
      const changed = report.curves[part + "_state"];
      const missed = changed.angles_deg;
      const ok = c.ok && changed.ok;
      const [a, b] = report.first === id(active) ? [c.first, c.second] : [c.second, c.first];
      contactRows.push(
        "<tr><td>" +
          contacts[part.slice(0, j)] +
          "　" +
          side +
          "</td><td>" +
          interval(a) +
          "</td><td>" +
          interval(b) +
          "</td><td>" +
          (missed.length ? missed.length + " 点（最初 " + missed[0] + "°）" : "0 点") +
          "</td><td>" +
          checkMark(ok, ok ? "合格" : "基準外") +
          "</td></tr>",
      );
    }
    if (!c.defined) {
      if (c.group === "pressure" || (!c.ok && k === "holding_sign")) {
        const tr = tbody.insertRow();
        tr.innerHTML =
          "<td>" +
          (k === "holding_sign" ? "保持トルクの符号" : fieldTitle(k)) +
          "</td><td colspan='4'>" +
          (k === "holding_sign"
            ? c.reversals.length + " 点で反転"
            : "共通の接触点なし　不一致 " + c.unmatched + " 点") +
          "</td><td>" +
          (c.ok ? "対象外" : checkMark(false, "基準外")) +
          "</td>";
      }
      continue;
    }
    const unit = k.endsWith("_N_mm")
      ? "N·mm"
      : k.endsWith("_mm")
        ? "mm"
        : k.endsWith("_N")
          ? "N"
          : k.endsWith("_MPa")
            ? "MPa"
            : "%";
    const f = unit === "%" ? 100 : 1,
      dir = c.branch === "extension" ? "伸展" : "屈曲";
    const tr = tbody.insertRow();
    const mismatch =
      c.group === "pressure" && c.unmatched ? "<br><small>接触有無の不一致 " + c.unmatched + " 点</small>" : "";
    const pressure = c.group === "pressure" && c.first_area_mm2 != null;
    const valuesAtDifference = (prefix) =>
      mm(c[prefix + "_value"], 4) +
      " MPa・" +
      mm(c[prefix + "_normal_N"], 4) +
      " N・" +
      mm(c[prefix + "_area_mm2"], 3) +
      " mm²";
    const sides = report.first === id(active) ? ["first", "second"] : ["second", "first"];
    const context = pressure
      ? "<br><small>最大差の姿勢での面圧・法線荷重・面積<br>選択中　" +
        valuesAtDifference(sides[0]) +
        "<br>照合側　" +
        valuesAtDifference(sides[1]) +
        "</small>"
      : "";
    tr.innerHTML =
      "<td>" +
      fieldTitle(k) +
      mismatch +
      context +
      "</td><td>" +
      mm(c.max_abs * f, 4) +
      " " +
      unit +
      "</td><td>" +
      (c.relative == null ? "—" : mm(c.relative * 100, 2) + "%") +
      "</td><td>" +
      mm(c.limit * f, 4) +
      " " +
      unit +
      "</td><td><button>" +
      dir +
      " " +
      c.angle_deg +
      "°</button></td><td>" +
      checkMark(c.ok, c.ok ? "合格" : "基準外") +
      "</td>";
    tr.querySelector("button").onclick = () => {
      const index = graphOptions(active).findIndex((q) => q[3].some((x) => x[0] === k));
      if (index >= 0) $("quantity").selectedIndex = index;
      jump(c.angle_deg, dir);
    };
  }
  if (contactRows.length)
    diff.insertAdjacentHTML(
      "beforeend",
      "<h3>接触開始と接触状態</h3>" +
        "<p class='note'>各方向で合力が連続 2 点で 0.001 N を超える最初の区間。開始角差の許容は 2° です。持続接触のうち、相手の曲線の前後 2° 以内に接触がない点も調べます。</p>" +
        '<div class="tableBox"><table><thead><tr><th>接触組</th><th>選択中</th><th>照合側</th><th>対応がない点</th><th>判定</th></tr></thead><tbody>' +
        contactRows.join("") +
        "</tbody></table></div>",
    );
}
const eligible = (r, q) => q !== r && isV(q) === isV(r) && q.case.angle === r.case.angle;
function setView(view) {
  faceMap.clearFocus();
  model.view(view);
  for (const b of $("views").children) b.classList.toggle("active", b.dataset.view === view);
  draw3D();
}
async function select(r, reference = undefined) {
  stop();
  const stamp = ++generation,
    old = active,
    changed = !old || isV(old) !== isV(r);
  const a = old?.series.angle_deg[frameNo] ?? 60,
    dir = old ? branch(old, frameNo) : "屈曲";
  active = r;
  const vol = isV(r);
  frameNo = nearest(r, Math.min(a, r.case.angle), dir);
  $("busy").hidden = false;
  $("condition").replaceChildren();
  $("comparison").replaceChildren();
  for (const b of $("group").children) {
    const v = b.dataset.vol === "1";
    b.classList.toggle("active", v === vol);
    b.disabled = !ready.some((q) => isV(q) === v);
  }
  for (const q of ready.filter((q) => isV(q) === vol))
    option($("condition"), label(q) + (accepted(q) ? "" : " ＊"), id(q));
  $("condition").value = id(r);
  option($("comparison"), "なし", "");
  const candidates = measured.filter((q) => eligible(r, q));
  const changes = (q) => Object.keys(q.case).filter((k) => q.case[k] !== r.case[k]).length;
  candidates.sort((a, b) => changes(a) - changes(b) || rank(a) - rank(b));
  for (const q of candidates)
    option($("comparison"), label(q) + (q.mesh ? "" : " ｜ 数値のみ") + (accepted(q) ? "" : " ＊"), id(q));
  const peer = candidates.find(
    (q) => accepted(q) && q.mesh && same(r, q, ["solid_layers"]) && (!q.case.solid_layers || !r.case.solid_layers),
  );
  const control = loadControl(r);
  const otherLayers = candidates.find((q) => accepted(q) && q.mesh && same(r, q, ["solid_layers"]));
  const base = candidates.find((q) => accepted(q) && changes(q) === 1);
  ref =
    reference === undefined ? (r.case.penalty === 1 && control) || peer || control || otherLayers || base : reference;
  $("comparison").value = ref ? id(ref) : "";
  $("overlay").disabled = !ref?.mesh;
  if (!ref?.mesh) $("overlay").checked = false;
  const side = ready.filter(
    (q) =>
      isV(q) !== vol &&
      accepted(q) &&
      q.case.angle === r.case.angle &&
      ["intact", "flexors"].includes(q.case.variant) &&
      q.case.load === 1 &&
      !q.case.shift &&
      !q.case.extension &&
      q.case.penalty === 1 &&
      q.case.traction === "parametric" &&
      q.case.extensor_profile === "surface" &&
      q.case.sheath_scale === 1 &&
      !q.case.reverse &&
      q.case.plate_travel === r.case.plate_travel,
  );
  other = side.find((q) => r.series.angle_deg.every((a) => q.series.angle_deg.includes(a)));
  $("combined").disabled = !other;
  if (!other) $("combined").checked = false;
  if (
    changed ||
    old.case.slip_x !== r.case.slip_x ||
    !!old.case.support_layers !== !!r.case.support_layers ||
    !!old.checks.normal_gap !== !!r.checks.normal_gap
  ) {
    const previous = $("quantity").value;
    $("quantity").replaceChildren();
    for (const [key] of graphOptions(r)) option($("quantity"), key, key);
    if (!changed && graphOptions(r).some(([k]) => k === previous)) $("quantity").value = previous;
  }
  if (changed) {
    faceMap.clearFocus();
    model.view("3d");
    if (!vol) model.pitch = 0.41;
    for (const b of $("views").children) b.classList.toggle("active", b.dataset.view === "3d");
  }
  hidden.clear();
  labels(vol);
  $("status").textContent = badge(r);
  $("status").classList.toggle("bad", !accepted(r));
  const alerts = [r, ref].filter((q) => q && !accepted(q));
  $("warning").hidden = !alerts.length;
  $("warning").textContent = alerts
    .map(
      (q) =>
        (q === ref ? "照合側" : "選択中") +
        "は検査基準外です。" +
        (q.summary.violations.includes("surface_overlap") ? "組織の局所的な貫入が許容値を超えています。" : "") +
        (q.summary.violations.includes("normal_gap")
          ? q.checks.normal_gap.exceeded
            ? "主面法線方向の貫入が許容値を超えています。"
            : "主面法線方向の貫入が許容内か未確定です。"
          : "") +
        "数値は診断用です。",
    )
    .join(" ");
  $("slider").max = r.times.length - 1;
  $("peak").textContent = r.case.angle + "°";
  $("caption").textContent =
    (vol
      ? "深指屈筋腱 " +
        r.case.load +
        " N、浅指屈筋腱 各 " +
        r.case.fds_load +
        " N。滑走は荷重保持後の法線荷重加重平均を増分ごとに累積。A3 の伸びは無荷重時からの周長変化を、初期の長手方向の幅で加重平均しています。"
      : "共通把持部 " +
        r.case.load +
        " N。側索の位置は基節骨に固定した断面で測定。背側・橈側が正。断面軸力は引張を正、圧縮を負とします。" +
        (["transverse-release", "triangle-release"].includes(r.case.variant)
          ? "解除側の自由端には後退を仮定しています。"
          : "")) +
    "　灰色は同じ角度の反対面の別計算です。ドラッグで回転、ホイールで拡大。白線は無荷重時に断面を横切る材料点を追跡します。" +
    (vol ? " 標点の長手位置は断面から遠位を正とした距離です。" : "") +
    (r.case.slip_x
      ? " 滑走の x 成分は相手に対する深指屈筋腱の移動を基節骨の長軸へ投影した値です。遠位が正、近位が負です。"
      : "");
  layerPlot.set(r);
  milestones();
  setExcursion(r);
  setLoadResponse();
  inspection();
  try {
    await Promise.all([decode(r), decode(ref), $("combined").checked && decode(other)]);
    if (stamp !== generation) return;
    touch.set(r);
    faceMap.set(r, old);
    $("busy").hidden = true;
    redraw();
  } catch (e) {
    $("busy").textContent = "表示データの展開に失敗しました。最新の Chrome または Safari でお開きください。";
    console.error(e);
  }
}
$("play").onclick = toggle;
$("speed").onchange = () => {
  if (play) {
    stop();
    toggle();
  }
};
$("slider").oninput = (e) => choose(+e.target.value);
$("prev").onclick = () => choose(frameNo - 1);
$("next").onclick = () => choose(frameNo + 1);
$("quantity").onchange = redraw;
$("showExcursion").onclick = () => {
  $("quantity").value = "近位端の移動";
  jump(60, "屈曲");
};
$("showStations").onclick = () => {
  $("quantity").value = stationLabel;
  $("slice").value = "1.5";
  $("marker").checked = true;
  jump(active.case.angle, "屈曲");
};
$("slice").onchange = redraw;
$("condition").onchange = (e) => select(ready.find((r) => id(r) === e.target.value));
$("comparison").onchange = (e) => select(active, measured.find((r) => id(r) === e.target.value) || null);
for (const b of $("group").children) b.onclick = () => select(ready.find((q) => isV(q) === (b.dataset.vol === "1")));
for (const b of $("views").children) b.onclick = () => setView(b.dataset.view);
for (const key of ["bone", "marker", "wire", "anchor", "overlay", "unstrained", "heat", "supports"])
  $(key).onchange = redraw;
$("combined").onchange = async () => {
  if ($("combined").checked) await decode(other);
  redraw();
};
$("plus").onclick = () => model.zoomBy(1.25);
$("minus").onclick = () => model.zoomBy(0.8);
$("reset").onclick = () => setView("3d");
function seek(e) {
  const box = e.currentTarget.getBoundingClientRect();
  const u = Math.max(0, Math.min(1, (e.clientX - box.left - 43) / (box.width - 55)));
  choose(nearest(active, (1 - Math.abs(2 * u - 1)) * active.case.angle, u > 0.5 ? "伸展" : "屈曲"));
}
for (const el of [$("chart"), $("nodeChart")]) {
  el.onpointerdown = (e) => {
    el.setPointerCapture(e.pointerId);
    seek(e);
  };
  el.onpointermove = (e) => {
    if (el.hasPointerCapture(e.pointerId)) seek(e);
  };
}
document.addEventListener("keydown", (e) => {
  if (/INPUT|BUTTON|SELECT|SUMMARY/.test(e.target.tagName) || e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.code === "Space") {
    e.preventDefault();
    toggle();
  }
  if (e.code === "ArrowLeft") choose(frameNo - 1);
  if (e.code === "ArrowRight") choose(frameNo + 1);
});
window.addEventListener("resize", redraw);
function rank(r) {
  return (
    (!accepted(r) ? 1000 : 0) +
    (r.case.angle === 90 ? 0 : 200) +
    (r.case.slip_x ? 0.5 : 0) +
    (r.case.extensor_profile === "surface" ? 0 : 18) +
    (isV(r) ? 0 : 100) +
    (r.case.variant === "intact" || isV(r) ? 0 : 30) +
    (r.case.load === 1 ? 0 : 20) +
    (r.case.penalty === 1 && !r.case.reverse && r.case.shift === 0 && !r.case.extension && !r.case.bone_level
      ? 0
      : 15) +
    r.case.level * 3 +
    ((isV(r) &&
      (!r.case.dynamic ||
        r.case.mu !== 0.04 ||
        r.case.fds_load !== 0.35 ||
        r.case.traction !== "parametric" ||
        r.case.sheath_scale !== 1)) ||
    r.case.plate_travel !== data.plateTravel
      ? 10
      : 0) +
    (isV(r) ? Math.abs(r.case.solid_layers - 2) : r.case.solid_layers) +
    Math.abs(r.case.increment - (isV(r) ? 1 : 2))
  );
}
function pairedComparisons() {
  if (!["precision_controls", "paired_layers"].includes(data.study?.suite)) return [];
  const runs = new Map(ready.map((r) => [id(r), r]));
  const pairs = [];
  for (const p of data.pairs) {
    const low = runs.get(p.first),
      high = runs.get(p.second),
      diff = p.curves?.fdp_a3_p95_MPa;
    if (
      p.axis === "solid_layers" &&
      p.inputs_accepted &&
      diff?.defined &&
      low?.pressure?.fdp_a3 &&
      high?.pressure?.fdp_a3 &&
      low.case.penalty === 1 &&
      low.case.position_correction &&
      high.case.position_correction &&
      high.case.solid_layers === 2 * low.case.solid_layers
    )
      pairs.push({ low, high, diff });
  }
  return pairs.sort((a, b) => a.high.case.solid_layers - b.high.case.solid_layers);
}
async function showThickness({ low, high, diff }) {
  await select(high, low);
  if (active !== high || ref !== low || !high.loaded || !low.loaded) return;
  faceMap.clearFocus();
  $("pressureShow").checked = true;
  $("pressurePair").value = "fdp_a3";
  faceMap.configure();
  $("pressureFace").value = "";
  choose(nearest(active, diff.angle_deg, diff.branch === "flexion" ? "屈曲" : "伸展"));
}
ready.sort((a, b) => rank(a) - rank(b));
const thicknessPairs = pairedComparisons();
audit();
if (thicknessPairs.length) showThickness(thicknessPairs[thicknessPairs.length - 1]);
else select(ready[0]);
