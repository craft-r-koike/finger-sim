"use strict";
const $ = (id) => document.getElementById(id);
const signalNames = {
  J_raw: ["最小体積比 J", ""],
  jump_mm: ["尺側の上下面間距離の最大隣接差", "mm"],
  insertion_moment_y_N_mm: ["停止端の曲げモーメント", "N·mm"],
  cut_work_N_mm: ["切断面の仕事", "N·mm"],
  distal_axial_MPa: ["停止端付近の平均軸応力", "MPa"],
};
const forms = {
  eas: "元のシェル（EAS）",
  ans: "ANS のみ",
  standard: "標準シェル",
  hex1: "立体 1 層",
  hex2: "立体 2 層",
  hex4: "立体 4 層",
  hex8: "立体 8 層",
  "eas-width": "EAS・幅の分割数を半分",
  "eas-length": "EAS・長手の分割数を半分",
  "eas-both": "EAS・両方向の分割数を半分",
};
const surfaces = {
  fds_radial_fdp: "橈側 FDS / FDP",
  fds_ulnar_fdp: "尺側 FDS / FDP",
  fdp_a3: "FDP / A3",
  fds_p2: "FDS / 中節骨",
  p1_dorsal: "基節骨・背側",
  p2_dorsal: "中節骨・背側",
};
const axes = {
  level: "面内分割",
  bone_level: "骨面の分割",
  central_shell: "中央索の要素形式",
  peripheral_shell: "側索・靱帯の要素形式",
  solid_layers: "厚さ方向の層数",
  layer_spacing: "厚さ方向の節点配置",
  contact_points: "積分点数",
  section_order: "区間の積分次数",
  support_layers: "仮想付着層の分割",
  support_resolution: "支持底面の適合分割",
  extension: "近位への延長",
  tensor_penalty: "法線係数",
  nominal_penalty: "法線剛性の算出法",
  fdp_width_factor: "FDP の幅分割",
  a3_refinement: "A3 の分割",
  volar_grid: "掌側の初期形状",
  penalty: "ペナルティ",
  increment: "角度刻み",
  reverse: "主面の変更",
};
const contactNames = {
  p: ["面圧 P95", "MPa"],
  resultant: ["接触合力", "N"],
  force: ["法線荷重の総和", "N"],
  a: ["接触面積", "mm²"],
  gap: ["積分点の最大貫入", "mm"],
};
const driverNames = {
  short: ["立体の屈曲 30° まで", "2 層立体の境界変位を与えた試験。長手と幅の分割も別々に変えています。"],
  observed: [
    "停止直前までの実変位",
    "全体の従来シェルが停止する直前までの 45 姿勢。切断面と固定縁の実際の運動を中節骨座標系で再現します。",
  ],
  rigid: ["停止直前まで・固定縁の補間なし", "同じ切断面の実変位を与え、停止縁は中節骨と厳密に一緒に動かした対照です。"],
  global: ["停止直前まで・全体座標", "停止前の両端の実変位を全体座標で与え、表示時だけ中節骨の座標に戻しました。"],
  cycle: [
    "立体の 90° 往復",
    "2 層立体の往復で得た境界変位を与えた試験。EAS と ANS は途中停止したため、全姿勢を比較できる形式だけを表示します。",
  ],
};
const rules = [];
const method = () => rules[Number($("rule").value)];
const driver = () => $("driver").value;
const probes = () => (driver() === "short" ? data.local : data.localTrials[driver()]);
const workLabel = () => (["observed", "global"].includes(driver()) ? "両端の合計仕事" : "切断面の仕事");
const presets = {
  fds_radial_fdp: ["e48", "f10", "f59"],
  fds_ulnar_fdp: ["e44", "f6", "e62"],
  fdp_a3: ["f88", "e68", "f90"],
  fds_p2: ["f16", "f45", "f90"],
};
const colors = ["#00756a", "#6552a3"];
const fmt = (x, n = 3) => (Number.isFinite(x) ? x.toFixed(n) : "—");
const pose = (s) => (s[0] === "f" ? "屈曲 " : "伸展 ") + s.slice(1) + "°";
const localPose = (f, j) =>
  f.phase === "preload"
    ? "予荷重 " + j
    : (f.phase === "flexion" ? "屈曲 " : "伸展 ") + Number(f.angle_deg.toFixed(4)) + "°";
const esc = (v) => String(v).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const opt = (v, t) => `<option value="${esc(v)}">${esc(t)}</option>`;
const pairRows = (a) => a.map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join("");
const readouts = (items) =>
  `<dl class="readouts">${items.map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join("")}</dl>`;
const choice = () => [$("left").value, $("right").value];
const saved = { contact: 132 };
let data,
  tab = "contact",
  i = 132,
  signal,
  series,
  worst,
  xToIndex,
  frames;
function navigate(name) {
  if (!$("graphs").hidden) saved[tab] = i;
  tab = name;
  for (const btn of document.querySelectorAll("nav button")) btn.setAttribute("aria-pressed", btn.dataset.tab === name);
  $("graphs").hidden = ["table", "window", "edges"].includes(name);
  $("edges").hidden = name !== "edges";
  $("compareEdges").hidden = true;
  $("window").hidden = name !== "window";
  $("table").hidden = name !== "table";
  $("contact").hidden = name !== "contact";
  $("central").hidden = name !== "central";
  $("support").hidden = $("zoom").hidden = name !== "support";
  $("materialPicker").hidden = name !== "support" || !data.localization?.length;
  $("probeDetails").hidden = true;
  $("split").hidden = true;
  $("energy").hidden = true;
  $("projection").hidden = true;
  $("pickLabel").hidden = name !== "contact";
  if (name === "table") return renderTable();
  if (name === "window") return windowProbe.show();
  if (name === "edges") return edgeProbe.show();
  i = saved[tab] ?? data.local.eas.frames.length - 1;
  update();
}
function configurePair() {
  const key = $("pair").value;
  $("jump").innerHTML = presets[key].map((s) => opt(s, pose(s))).join("") + opt("custom", "他の保存姿勢");
  i = data.contacts[key].findIndex((x) => x.step === $("jump").value);
  update();
}
function update() {
  let keys;
  if (tab === "contact") {
    const { mode, group, integrated, label } = method();
    $("metric").querySelector('[value="resultant"]').disabled = integrated;
    if (integrated && $("metric").value === "resultant") $("metric").value = "force";
    signal = $("metric").value;
    frames = group.contacts[$("pair").value];
    series = [0, 1].map((j) => frames.map((f) => f.cases[mode][j][signal]));
    keys = group.layers.map((n) => "立体 " + n + " 層");
    const [name, unit] = contactNames[signal];
    $("plotTitle").textContent = name + " ［" + unit + "］";
    $("mapTitle").textContent = "接触した面の分布";
    const disposition = group.status
      ? group.status.map((v, j) => group.layers[j] + " 層 " + (v === "completed" ? "単独合格" : "棄却")).join("、")
      : "診断用";
    const rejected = group.status?.some((v) => v !== "completed");
    $("explain").className = "callout" + (integrated || rejected ? " warn" : "");
    $("explain").textContent =
      label +
      "　·　" +
      disposition +
      "。 " +
      (integrated
        ? "保存した節点位置と接触係数を固定して積分だけを変えました。この荷重で釣り合いを解き直していないため、合否には使いません。"
        : "同じ表面分割で厚さだけを変え、荷重を掛ける前から別々に解いています。" +
          (rejected ? "貫入などの単独検査で外れた条件を含むため、差は参考値です。" : ""));
  } else if (tab === "support") {
    keys = supportCurves();
  } else {
    signal = $("signal").value;
    const runs = probes();
    frames = runs[choice()[0]].frames;
    series = choice().map((k) => runs[k].frames.map((f) => f[signal]));
    keys = choice().map((k) => forms[k]);
    const [name, unit] = signalNames[signal];
    $("plotTitle").textContent = (signal === "cut_work_N_mm" ? workLabel() : name) + (unit ? " ［" + unit + "］" : "");
    $("mapTitle").textContent = "停止端付近の体積比 J";
    $("explain").className = "callout";
    $("explain").textContent =
      driverNames[driver()][1] + " 骨接触がない中央索の遠位 1.706 mm で要素の変形を比較します。";
    showEnergy();
  }
  $("keyA").textContent = keys[0];
  $("keyB").textContent = keys[1];
  const [a, b] = series;
  worst = 0;
  let error = -1,
    peak = 0;
  for (let j = 0; j < b.length; j++)
    if (a[j] != null && b[j] != null) {
      peak = Math.max(peak, Math.abs(b[j]));
      if (Math.abs(a[j] - b[j]) > error) {
        error = Math.abs(a[j] - b[j]);
        worst = j;
      }
    }
  const when = tab === "contact" ? pose(frames[worst].step) : localPose(frames[worst], worst);
  $("worst").textContent = `最大差 ${fmt(error, 4)}　${when}へ ↗`;
  if (tab === "contact") {
    const tol = Math.max(0.001, 0.05 * peak);
    const detail = method().integrated
      ? "固定形状の参考値"
      : ["p", "resultant"].includes(signal)
        ? "許容差 " + fmt(tol, 4) + " " + contactNames[signal][1]
        : "診断用";
    $("curveNotes").textContent =
      "ピーク比 " +
      (peak ? fmt((100 * error) / peak, 2) + "%" : "—") +
      "　／　" +
      detail +
      "　　面圧は両方が接触した姿勢だけを比較。分布図の色は面平均圧です。";
  } else if (tab === "support") {
    $("curveNotes").textContent =
      "全幅・全層の積分点を対象に、両モデルを同じ保存角で比較。図の幅位置を変えてもグラフと数値は変わりません。";
  } else {
    $("curveNotes").textContent = "横軸は予荷重を含む保存順。全体モデルと切り分けた局所試験です。";
  }
  $("index").max = frames.length - 1;
  go(i);
}
function go(value) {
  if ($("graphs").hidden) return;
  i = Math.max(0, Math.min(frames.length - 1, value));
  $("index").value = i;
  $("prev").disabled = i === 0;
  $("next").disabled = i === frames.length - 1;
  $("pose").textContent = tab === "contact" ? pose(frames[i].step) : localPose(frames[i], i);
  if (tab === "contact") {
    const step = frames[i].step;
    $("jump").value = presets[$("pair").value].includes(step) ? step : "custom";
    showContact(true);
  } else if (tab === "support") showSupport();
  else showCentral();
  chart();
}
function chart() {
  const box = $("chart"),
    w = box.clientWidth,
    h = box.clientHeight;
  if (!series || $("graphs").hidden || w < 96 || h < 60) return;
  const x0 = 52,
    end = w - 14,
    t = 17,
    base = h - 27;
  const n = series[0].length;
  const x = (j) => x0 + ((end - x0) * j) / (n - 1);
  xToIndex = (p) => Math.round(((p - x0) * (n - 1)) / (end - x0));
  const vals = series.flat().filter(Number.isFinite);
  let lo = ["J_raw", "minimum_J"].includes(signal) ? Math.min(...vals) - 0.015 : Math.min(...vals, 0);
  let hi = Math.max(...vals, 0);
  if (hi - lo < 0.00005) hi = lo + 0.00005;
  hi += 0.05 * (hi - lo);
  const y = (q) => t + ((hi - q) * (base - t)) / (hi - lo);
  const cycle = tab === "support" || (tab === "central" && driver() === "cycle");
  const border = tab === "contact" ? 90 : frames.findIndex((f) => f.phase === "flexion");
  const top = cycle ? frames.findIndex((f) => f.angle_deg === 90) : n - 1;
  let html =
    '<rect x="' +
    x(border) +
    '" y="' +
    t +
    '" width="' +
    (x(top) - x(border)) +
    '" height="' +
    (base - t) +
    '" fill="#f3f6f7"/>';
  for (let j = 0; j <= 4; j++) {
    const a = lo + ((hi - lo) * j) / 4;
    html += `<path d="M${x0},${y(a)} H${end}" stroke="#dee5e7"/><text x="${x0 - 8}" y="${y(a) + 4}" text-anchor="end">${fmt(a, hi - lo < 0.2 ? 3 : 2)}</text>`;
  }
  const ticks =
    tab === "contact"
      ? w < 520
        ? [0, 90, 180]
        : [0, 30, 60, 90, 120, 150, 180]
      : cycle
        ? w < 520
          ? [0, border, top, n - 1]
          : [0, border, Math.round((border + top) / 2), top, Math.round((top + n - 1) / 2), n - 1]
        : w < 520
          ? [0, border, n - 1]
          : [0, Math.floor(border / 2), border, Math.round((border + n - 1) / 2), n - 1];
  for (const j of ticks) {
    const s =
      tab === "contact"
        ? frames[j].step.slice(1) + "°"
        : j < border
          ? String(j)
          : Number(frames[j].angle_deg.toFixed(2)) + "°";
    html += '<text x="' + Math.min(end - 4, x(j)) + '" y="' + (h - 8) + '" text-anchor="middle">' + s + "</text>";
  }
  const titles = tab === "contact" ? ["屈曲", "伸展"] : cycle ? ["予荷重", "屈曲", "伸展"] : ["予荷重", "屈曲"];
  const edges = [0, border, top, n - 1];
  titles.forEach((s, k) => {
    html += '<text x="' + x((edges[k] + edges[k + 1]) / 2) + '" y="12" text-anchor="middle">' + s + "</text>";
  });

  html += `<path d="M${x(i)},${t} V${base}" stroke="#324a55" stroke-dasharray="3 2"/>`;
  series.forEach((a, j) => {
    let path = "";
    a.forEach((v, k) => {
      if (v != null) path += (k > 0 && a[k - 1] != null ? "L" : "M") + x(k).toFixed(2) + "," + y(v).toFixed(2);
    });
    html += `<path d="${path}" stroke="${colors[j]}" stroke-width="2.2" fill="none" ${j ? 'stroke-dasharray="6 3"' : ""}/>`;
    if (a[i] != null)
      html += `<circle cx="${x(i)}" cy="${y(a[i])}" r="4" fill="${colors[j]}" stroke="white" stroke-width="1.5"/>`;
  });
  box.innerHTML = `<svg role="img" aria-label="${esc($("plotTitle").textContent)}" viewBox="0 0 ${w} ${h}">${html}</svg>`;
}
function color(s, scale) {
  const u = Math.max(0, Math.min(3.9999, s * 4)),
    k = Math.floor(u);
  return "rgb(" + scale[k].map((v, j) => Math.round(v + (scale[k + 1][j] - v) * (u - k))).join(",") + ")";
}
const pColors = [
  [202, 232, 232],
  [57, 136, 137],
  [27, 64, 81],
  [232, 163, 66],
  [160, 58, 43],
];
const jColors = [
  [162, 52, 40],
  [229, 154, 50],
  [246, 234, 209],
  [180, 223, 217],
  [56, 130, 128],
];
function plotMap(el, m, n, paint, describe, rank, mark) {
  const scale = 8;
  el.width = n * scale;
  el.height = m * scale;
  const ctx = el.getContext("2d");
  for (let j = 0; j < m * n; j++) {
    ctx.fillStyle = paint(j);
    ctx.fillRect((j % n) * scale, (m - 1 - Math.floor(j / n)) * scale, scale, scale);
  }
  if (rank != null) {
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#131c26";
    ctx.strokeRect((rank % n) * scale + 0.5, (m - 1 - Math.floor(rank / n)) * scale + 0.5, scale - 1, scale - 1);
  }
  if (mark != null) {
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#f60062";
    ctx.strokeRect((mark % n) * scale - 1, (m - 1 - Math.floor(mark / n)) * scale - 1, scale + 2, scale + 2);
  }
  const peek = el.nextElementSibling;
  const show = (e) => {
    const r = el.getBoundingClientRect();
    const a = Math.floor(((e.clientX - r.left) * n) / r.width),
      b = m - 1 - Math.floor(((e.clientY - r.top) * m) / r.height);
    if (a >= 0 && a < n && b >= 0 && b < m) peek.textContent = describe(b * n + a);
  };
  el.onpointermove = el.onpointerdown = show;
  peek.textContent = describe(mark ?? rank ?? 0);
}
function drawFace(canvas, profile, side, max) {
  const ctx = canvas.getContext("2d"),
    sz = 256,
    dx = sz / side;
  canvas.width = canvas.height = sz;
  const binary = atob(profile.data),
    bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0)),
    raw = new DataView(bytes.buffer);
  for (let k = 0; k < side * side; k++) {
    const p = raw.getUint16(2 * k, true) / 1000;
    ctx.fillStyle = p ? color(p / max, pColors) : "#eaf0f1";
    ctx.fillRect((k % side) * dx, sz - dx * (1 + Math.floor(k / side)), dx, dx);
  }
  if (profile.active != null) {
    const pos = atob(profile.active);
    ctx.fillStyle = "#101d29";
    ctx.strokeStyle = "rgba(255,255,255,.85)";
    ctx.lineWidth = 1.2;
    for (let k = 0; k < pos.length; k += 2) {
      ctx.beginPath();
      ctx.arc(
        pos.charCodeAt(k),
        255 - pos.charCodeAt(k + 1),
        Math.max(1, Math.min(4, 32 / Math.sqrt(pos.length))),
        0,
        2 * Math.PI,
      );
      ctx.fill();
      ctx.stroke();
    }
    return;
  }
  const pts = [0.5 - 0.5 / Math.sqrt(3), 0.5 + 0.5 / Math.sqrt(3)];
  profile.dots.forEach((p, k) => {
    const x = pts[k % 2] * sz,
      y = sz - pts[Math.floor(k / 2)] * sz;
    ctx.beginPath();
    ctx.arc(x, y, 10, 0, 2 * Math.PI);
    ctx.fillStyle = p ? "#132634" : "white";
    ctx.fill();
    ctx.strokeStyle = p ? "white" : "#213746";
    ctx.lineWidth = 3;
    ctx.stroke();
  });
}
function orderLabel(parts, j) {
  return parts.axis === "solid_layers" ? (j ? "細分側" : "粗い側") : j ? "後者" : "前者";
}
function tailShare(parts) {
  const max = Math.ceil(Math.max(0.1, ...parts.shares.map((r) => r[1])) * 20 - 1e-10) / 20;
  const bars = parts.shares.map(([above, through, area], j) => {
    const x = (100 * above) / max,
      width = (100 * (through - above)) / max;
    return `<div class="tailLine">
      <strong style="color:${colors[j]}">${orderLabel(parts, j)}　面 ${parts.ids[j]}</strong>
      <div class="tailScale">
       <i style="left:${x}%;width:${width}%;background:${colors[j]}"></i>
       <em style="left:${5 / max}%"></em>
      </div>
      <span>${fmt(100 * above, 3)}–${fmt(100 * through, 3)}%　全接触 ${fmt(area, 4)} mm²</span>
    </div>`;
  });
  return `<div class="tail"><h3>面圧の高い順に足した接触面積</h3>
    ${bars.join("")}
    <div class="small">横軸は全接触面積の 0〜${Math.round(100 * max)}%。縦線の上位 5% を含む色帯が P95 を決めます。同じ圧力の面は一つの帯にまとめました。</div></div>`;
}
function sampleTable(parts) {
  if (!parts.samples) return "";
  const row = ([method, n, a, b]) => {
    const name = method === "solver" ? "求解時" : method === "section" ? "区間 " + n : n.toLocaleString("ja-JP");
    const cell = ([id, p, lo, hi], i) => {
      const change = id !== parts.ids[i];
      return (
        '<div class="' +
        (change ? "changed" : "") +
        '"><b>' +
        (change ? "＊" : "") +
        id +
        "</b>　" +
        fmt(p, 5) +
        "<span>境界まで " +
        fmt(Math.min(lo, hi) * 1e6, 2) +
        " μm²</span></div>"
      );
    };
    return "<div>" + name + "</div>" + cell(a, 0) + cell(b, 1);
  };
  const count = parts.samples.filter(([, , a, b]) => a[0] !== parts.ids[0] || b[0] !== parts.ids[1]).length;
  const message = count
    ? "求解時と異なる順位面を選んだ積分則が " + count + " 件あります。"
    : "比較したすべての積分則で順位面が一致しました。";
  return (
    '<details class="sampling"><summary>積分点数と順位の照合</summary><p class="small">' +
    message +
    " 同じ変形のまま区間積分と固定点で再計算しました。＊は順位面が変わった箇所です。</p>" +
    '<div class="sampleRows"><b>積分</b><b>' +
    orderLabel(parts, 0) +
    "　面・MPa</b><b>" +
    orderLabel(parts, 1) +
    "　面・MPa</b>" +
    parts.samples.map(row).join("") +
    "</div>" +
    '<p class="small">区間は各方向の積分点数、固定点は主面ごとの点数です。境界までの面積は、' +
    "95% の位置から選択面の累積面積の両端までのうち小さい方です。同じ圧力の面も個別に数えます。</p></details>"
  );
}
function signedBar(label, x, max) {
  const signed = (v) => (v > 0 ? "+" : "") + fmt(v, 5);
  const size = (50 * Math.abs(x)) / max;
  return `<div class="part"><span>${label}</span><span class="track"><i class="${x < 0 ? "dec" : "inc"}" style="margin-left:${x < 0 ? 50 - size : 50}%;width:${size}%"></i></span><span>${signed(x)}</span></div>`;
}
function rankBreakdown(parts, caption, contact) {
  const signed = (v) => (v > 0 ? "+" : "") + fmt(v, 5);
  const motion = parts.motion;
  const movement = motion?.values.map((v) => v[0]) ?? [];
  const max = Math.max(
    1e-8,
    ...[...(parts.field || []), ...(parts.face || []), ...(parts.whole || []), ...movement].map(Math.abs),
  );
  const panel = (title, labels, nums) =>
    nums ? `<div><h3>${title}</h3>${nums.map((v, k) => signedBar(labels[k], v, max)).join("")}</div>` : "";
  const primary = contact === "fdp_a3" ? "A3" : contact.startsWith("fds_") ? "FDS" : "背側組織";
  const equalSide = (a, b) => fmt(a, 5) + " → " + fmt(b, 5);
  const all = parts.whole
    ? `<div class="parts entire">
         ${panel("接触域全体での内訳", ["法線荷重の総和", "接触面積の総和", "圧力分布の変化"], parts.whole)}
         <div><h3>全体の平均面圧と P95 の関係</h3>
         <div class="range"><span>法線荷重の総和 N</span><span>${equalSide(parts.total[0][0], parts.total[1][0])}</span></div>
         <div class="range"><span>全接触面積 mm²</span><span>${equalSide(parts.total[0][1], parts.total[1][1])}</span></div>
         <div class="range"><span>P95 / 平均面圧</span><span>${equalSide(...parts.factor)}</span></div></div>
       </div><p class="small">平均面圧は法線荷重の総和を全接触面積で割った値です。P95 が変わる要因を、荷重、面積、平均に対する比の 3 つに分けました。圧力分布の変化には順位面の交代も含まれます。</p>`
    : "";
  const terms = ["中央面の移動", primary + "の長さ", primary + "の傾き", "FDP の長さ", "FDP の傾き"];
  const sensitivity = movement.length
    ? `<div class="parts motion">
        ${panel("変形形状の差　" + signed(parts.field[2]) + " MPa の内訳", terms, movement)}
        <div><h3>入れ替える順序による寄与の範囲（MPa）</h3>
          ${motion.values.map(([, lo, hi], i) => `<div class="range"><span>${terms[i]}</span><span>${signed(lo)} 〜 ${signed(hi)}</span></div>`).join("")}
        </div>
      </div><p class="small">長さと傾きは、厚さ中央の節点から同じ材料列の接触面までを結ぶ線で測ります。棒グラフはすべての入れ替え順で平均した寄与です。途中の形状は診断用で、力の釣り合いは取り直していません。</p>`
    : motion?.missing
      ? `<p class="small">形状を入れ替えた ${motion.size} 通りのうち ${motion.missing} 通りで接触が消えたため、変形の内訳は未定義です。</p>`
      : "";
  return `<div class="heading"><h2>面圧 P95 の差　${signed(parts.delta)} MPa</h2><span class="small">${esc(caption)}</span></div>
     <div class="parts">${panel("固定した変位で積分と係数を入れ替える", ["積分による差", "法線係数の効果", "変形形状の差"], parts.field)}
     ${panel("順位を決めた面を追う　" + parts.ids.join(" → "), ["面の法線荷重", "面の接触面積", "順位面の交代"], parts.face)}</div>
     <div class="small">${orderLabel(parts, 1)}から${orderLabel(parts, 0)}を引いた値です。各 3 項の合計は同じ P95 の差です。変形形状には、係数や積分則によって釣り合いが変化した影響も含みます。再積分は区間ごとに 8 点を使った診断値です。</div>
     ${all}
     ${sensitivity}
     ${tailShare(parts)}
     ${sampleTable(parts)}`;
}
function showContact(reset) {
  const frame = frames[i],
    a3 = $("pair").value === "fdp_a3",
    p2 = $("pair").value === "fds_p2",
    { mode, group } = method();
  const rhs = frame.cases[mode],
    faces = frame.profiles;
  $("split").hidden = !(frame.breakdown && mode === 0 && signal === "p");
  if (!$("split").hidden)
    $("split").innerHTML = rankBreakdown(
      frame.breakdown,
      pose(frame.step) + "　·　" + group.layers[1] + " 層 − " + group.layers[0] + " 層",
      $("pair").value,
    );
  if (data.edges?.length) edgeProbe.link(group, $("pair").value, i, mode);
  const def = rhs[0].rank || rhs[1].rank || faces[0]?.id;
  if (reset) {
    $("face").innerHTML = faces.length ? faces.map((f) => opt(f.id, "面 " + f.id)).join("") : opt(0, "接触なし");
    if (def) $("face").value = String(def);
    $("face").disabled = faces.length < 2;
  }
  const face = faces.find((f) => f.id === Number($("face").value));
  const max = Math.max(0.01, ...rhs.flatMap((c) => c.faces.map((v) => v[1])));
  const faceMax = face
    ? Math.max(
        0.01,
        ...face.items.map((o) => {
          const str = atob(o.data);
          let peak = 0;
          for (let j = 0; j < str.length; j += 2)
            peak = Math.max(peak, (str.charCodeAt(j) + 256 * str.charCodeAt(j + 1)) / 1000);
          return peak;
        }),
      )
    : 0;
  const m = a3 ? 14 : p2 ? 12 : 6,
    n = a3 ? 60 : p2 ? 53 : 54;
  function index(j) {
    return a3 ? n - 1 - Math.floor(j / 14) + (j % 14) * n : j;
  }
  function unmap(j) {
    return a3 ? (n - 1 - (j % n)) * 14 + Math.floor(j / n) : j;
  }
  rhs.forEach((c, j) => {
    const col = j === 0 ? "A" : "B",
      el = $("card" + col);
    const records = new Map(c.faces.map((row) => [row[0], row]));
    const q = face ? records.get(face.id) : null;
    const details = face
      ? [
          face.items[j].dots
            ? ["4 点中の接触点", face.items[j].dots.filter((p) => p > 0).length + " 点"]
            : ["元の積分則の接触点", atob(face.items[j].active).length / 2 + " 点"],
          ["面の法線荷重", fmt(q ? q[2] : 0, 6) + " N"],
          ["接触中の面積", fmt(q ? q[3] : 0, 6) + " mm²"],
          ["高圧側の累積", q ? fmt(q[5] * 100, 3) + "%" : "—"],
        ]
      : [];
    el.innerHTML =
      `<div class="name"><h2 style="color:${colors[j]}">立体 ${group.layers[j]} 層</h2><strong>${fmt(c.p, 4)} <small>MPa</small></strong></div>` +
      readouts([
        ["P95 を決めた面", c.rank ?? "—"],
        ["法線荷重 N", fmt(c.force, 5)],
        ["接触面積 mm²", fmt(c.a, 4)],
        ["最大貫入 mm", fmt(c.gap, 5)],
      ]) +
      `<canvas class="map ${a3 || p2 ? "a3" : ""}" aria-label="全主面の接触圧"></canvas><div class="peek"></div>
      <div class="scale"><span>${a3 ? "橈側 → 尺側" : "近位 → 遠位"}</span><span>0</span><i></i><span>${fmt(max, 2)} MPa</span></div>` +
      (face
        ? `<div class="expanded"><canvas aria-label="主面内の積分点"></canvas><table><tbody>${pairRows(details)}</tbody></table></div>`
        : "");
    const text = (k) => {
      const id = unmap(k) + 1,
        p = records.get(id);
      return (
        (p2 ? (id <= 318 ? "橈側 " : "尺側 ") : "") +
        `面 ${id}　` +
        (p ? `平均 ${fmt(p[1], 5)} MPa　　${fmt(p[2], 6)} N` : "非接触")
      );
    };
    plotMap(
      el.querySelector(".map"),
      m,
      n,
      (k) => {
        const v = records.get(unmap(k) + 1);
        return v ? color(v[1] / max, pColors) : "#eaf0f1";
      },
      text,
      c.rank ? index(c.rank - 1) : null,
      face ? index(face.id - 1) : null,
    );
    if (face) drawFace(el.querySelector(".expanded canvas"), face.items[j], frame.side, faceMax);
  });
  $("foot").textContent =
    "展開図の黒枠は P95 の面、赤枠は注目面。色は面平均の圧力、灰色は非接触を示します。" +
    (face
      ? `拡大図では同じ注目面の内部を ${frame.side} × ${frame.side} 点で再構成しました。黒丸は求解に使った積分則で再構成した接触点です。初回 4 点の白丸は非接触。拡大図の上限は両条件とも ${fmt(faceMax, 3)} MPa です。`
      : "");
  $("notes").innerHTML =
    `<p>橈側・尺側の浅指屈筋腱（FDS）と深指屈筋腱（FDP）、FDP と A3、FDS と中節骨の間を比較します。中節骨との接触は、上半分が尺側、下半分が橈側の FDS です。展開図は四角形の主面を要素番号順に並べたもので、各ますの画面上の大きさは実面積に比例しません。拡大図は局所面座標です。</p>
   <p>${group.layers[0]} 層と ${group.layers[1]} 層は同じ初期表面、荷重、摩擦、支持位置で別々に平衡を解いています。屈曲と伸展を分け、同じ角度で比較しました。面圧が未定義の姿勢は線を切っています。P95 の比較で許容する差は 0.001 MPa または ${group.layers[1]} 層のピークの 5% の大きい方です。</p>
   <p>注目面は各積分法の P95 の面と、再積分で最大貫入を観測した面から選べます。高圧側の累積は圧力の降順に、その面を含めたところまでの接触面積の割合です。再構成には単精度で保存された変位を使います。マーカーは求解時の積分則を用いて単精度変位から再投影した結果で、求解時にほぼゼロの隙間がある境界では差が生じる場合があります。</p>
   <p>法線荷重の総和は各面の法線力の大きさを加えた値。接触合力は摩擦も含めた主面全体の力ベクトルの大きさで、求解結果だけに表示します。積分点の最大貫入とは別に、単独検査では面内の貫入も調べます。</p><p>XPLT の SHA-256<br><code>${group.layers[0]} 層　${group.hashes[0]}<br>${group.layers[1]} 層　${group.hashes[1]}</code></p>`;
}
function edgePlot(edges) {
  const render = (s, t) =>
    s.map(([x, z], j) => (j ? "L" : "M") + ((x - 2.3) * 150).toFixed(2) + "," + ((5.9 - z) * 150).toFixed(2)).join("") +
    t
      .slice()
      .reverse()
      .map(([x, z]) => "L" + ((x - 2.3) * 150).toFixed(2) + "," + ((5.9 - z) * 150).toFixed(2))
      .join("") +
    "Z";
  const a = edges[0][0],
    b = edges[1][0];
  const guides = a
    .map(
      ([x, z], j) =>
        `<line x1="${(x - 2.3) * 150}" y1="${(5.9 - z) * 150}" x2="${(b[j][0] - 2.3) * 150}" y2="${(5.9 - b[j][1]) * 150}" stroke="#527e82" stroke-width=".65"/>`,
    )
    .join("");
  const minX = Math.min(...a.concat(b).map((p) => p[0])),
    maxZ = Math.max(...a.concat(b).map((p) => p[1]));
  const p0 = (minX - 2.3) * 150 - 8,
    p1 = (5.9 - maxZ) * 150 - 8;
  return `<svg viewBox="${p0} ${p1} 292 155" role="img" aria-label="尺側縁の長手断面"><path d="${render(a, b)}" fill="#e0efee" stroke="#225861" stroke-width="1.2"/>${guides}<path d="M${p0 + 8},${p1 + 144}h75" stroke="#243d46" stroke-width="2"/><text x="${p0 + 88}" y="${p1 + 148}" font-size="11" fill="#345861">0.5 mm</text></svg>`;
}
function showCentral() {
  showProjection();
  const visible = choice().flatMap((key) => probes()[key].frames[i].lengths?.slice(0, 2).flat() || []);
  const [baseLabel, unit] = signalNames[signal];
  const label = signal === "cut_work_N_mm" ? workLabel() : baseLabel;
  choice().forEach((key, j) => {
    const obj = probes()[key],
      f = obj.frames[i],
      el = $(j === 0 ? "cardA" : "cardB");
    const m = f.field.length,
      n = f.field[0].length;
    el.innerHTML =
      `<div class="name"><h2 style="color:${colors[j]}">${forms[key]}</h2><strong title="${label}">${fmt(f[signal], 4)} <small>${unit}</small></strong></div>` +
      readouts([
        ["幾何の最小 J", fmt(f.J_raw, 4)],
        ["厚さ補間後", fmt(f.J_normal, 4)],
        ["せん断も補間", fmt(f.J_ans, 4)],
      ]) +
      `<canvas class="map tissue" aria-label="要素ごとの最小体積比"></canvas><div class="peek"></div>
      <div class="scale"><span>切断面 → 停止端</span><span>0.50 以下</span><i class="j"></i><span>1.05 以上</span></div>
      <div class="specimen">${edgePlot(f.edges)}</div>
      <div class="small">尺側縁の上下面と厚さ方向の線　·　停止端は右</div>` +
      lengthPlot(f, visible, colors[j]) +
      readouts([
        ["E₁₃（節点）", fmt(f.E13_raw, 4)],
        ["E₁₃（補間）", fmt(f.E13_ans, 4)],
        ["仕事収支の誤差", fmt(obj.residual * 100, 3) + "%"],
      ]);
    const field = f.field.flat().map((q) => q / 10000);
    plotMap(
      el.querySelector(".map"),
      m,
      n,
      (k) => color((field[k] - 0.5) / 0.55, jColors),
      (k) => `行 ${Math.floor(k / n)}　列 ${k % n}　J = ${fmt(field[k], 4)}`,
      f.row * n + f.col,
      null,
    );
  });
  $("foot").textContent =
    "上の図は厚さ方向の全層・全積分点で最小の体積比を各要素に表示。横軸は長手、縦軸は幅の要素番号です。下端が尺側。黒枠の要素における補間値は原因を調べるための計算で、判定には節点から再構成した幾何の J を用います。";
  $("notes").innerHTML =
    `<p>選択中の条件では両面の運動を指定しており、境界に与えた運動の出典は上に示しています。幅方向 48、長手方向 32 要素が基本です。行と列は 0 から数えます。</p>
   <p>上下面の距離は対応する節点どうしの三次元の直線距離です。隣り合う列でこの距離がどれだけ違うかを調べます。長手の分割を変えた条件では、隣り合う節点の間隔も変わります。</p>
   <p>厚さ・横せん断のひずみを別の位置から補間する ANS と、追加のひずみ自由度も持つ EAS を分けて調べます。J は変形後体積を初期体積で割った値です。同じ積分点のひずみを順に補間し、対応する体積比も表示しました。EAS の追加モードを含むソルバ内部の体積比とは異なります。E₁₃ は長手・厚さ方向の共変せん断ひずみを基底長の積で割った成分です。</p>
   <p>停止端から長手 0.853 mm の領域で軸方向の応力を初期体積で平均しました。停止縁も動く再現では切断面と停止縁の両方を含めて境界の仕事を全増分で積算し、蓄積した弾性エネルギーと照合。仕事収支の誤差は全保存点の最大残差を仕事増分の絶対値の和で割ったものです。</p>`;
}
function renderTable() {
  $("peakSplit").hidden = true;
  const match = (row, k, v) => !$(k).value || $(k).value === v;
  const show = data.differences.filter(
    (r) =>
      r.defined === "True" &&
      match(r, "surface", r.quantity.slice(0, -8)) &&
      match(r, "axis", r.axis) &&
      match(r, "accepted", r.inputs_accepted),
  );
  $("count").textContent = `面圧 P95 の比較　${show.length} 件`;
  $("splitHint").hidden = !show.some((r) => r.breakdown);
  $("list").innerHTML = show
    .map((r, idx) => {
      const key = r.quantity.slice(0, -8);
      const valid = r.inputs_accepted === "True",
        ok = r.ok === "True";
      return `<tr><td>${esc(r.first)} → ${esc(r.second)}</td><td>${esc(axes[r.axis] || r.axis)}</td><td>${esc(surfaces[key] || key)}</td><td>${r.branch === "extension" ? "伸展" : "屈曲"} ${Number(r.angle_deg)}°</td>
    <td>${fmt(Number(r.max_abs), 5)}${r.breakdown ? `<button class="openSplit pill" data-line="${idx}">内訳</button>` : ""}</td><td>${r.relative ? fmt(Number(r.relative) * 100, 2) + "%" : "—"}</td>
    <td class="${!valid ? "" : ok ? "ok" : "fail"}">${!valid ? "入力棄却" : ok ? "差は許容内" : "許容外"}${r.diagnostic_only === "True" ? "（参考）" : r.diagnostic_only === "mixed" ? "（一部の試験群で参考）" : ""}</td></tr>`;
    })
    .join("");
  $("list").onclick = (e) => {
    if (e.target.dataset.line === undefined) return;
    const r = show[Number(e.target.dataset.line)];
    const key = r.quantity.slice(0, -8);
    const p = $("peakSplit");
    p.hidden = false;
    p.innerHTML =
      rankBreakdown(
        r.breakdown,
        (surfaces[key] || key) +
          " · " +
          (r.branch === "extension" ? "伸展" : "屈曲") +
          " " +
          Number(r.angle_deg) +
          "° · " +
          (r.inputs_accepted === "True" ? "単独合格の組" : "棄却を含む診断用"),
        key,
      ) + `<div class="case-id">${esc(r.second)} − ${esc(r.first)}</div><button class="pill">一覧の元の行へ</button>`;
    p.querySelector("button").onclick = () => {
      p.hidden = true;
      e.target.focus();
      e.target.scrollIntoView({ block: "center" });
    };
    p.scrollIntoView({ block: "center" });
  };
}
async function unpack(id) {
  const encoded = $(id).textContent.trim();
  let bytes;
  if (Uint8Array.fromBase64) bytes = Uint8Array.fromBase64(encoded);
  else {
    const raw = atob(encoded);
    bytes = new Uint8Array(raw.length);
    for (let j = 0; j < bytes.length; j++) bytes[j] = raw.charCodeAt(j);
  }
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}
async function selectRule() {
  const { group } = method();
  if (group.contacts) return update();
  $("graphs").inert = true;
  document.querySelector("nav").inert = true;
  $("rule").disabled = true;
  $("loading").hidden = false;
  try {
    group.contacts = await unpack(group.block);
    for (const other of data.others) if (other !== group) delete other.contacts;
    update();
    $("loading").hidden = true;
  } catch (e) {
    $("loading").textContent = "試験結果の読み込みに失敗しました。" + e.message;
    $("rule").value = "0";
    update();
  } finally {
    $("graphs").inert = false;
    document.querySelector("nav").inert = false;
    $("rule").disabled = false;
  }
}
async function init() {
  data = await unpack("data");
  if (data.contacts.fds_p2) $("pair").insertAdjacentHTML("beforeend", opt("fds_p2", "FDS と中節骨"));
  $("data").remove();
  if (data.supports?.length) setupSupport();
  if (data.window) windowProbe.setup(data.window);
  if (data.edges?.length) edgeProbe.setup(data.edges);
  if (data.differences?.length) {
    document.querySelector('[data-tab="table"]').hidden = false;
    const filters = { surface: [surfaces, (r) => r.quantity.slice(0, -8)], axis: [axes, (r) => r.axis] };
    for (const [id, [labels, get]] of Object.entries(filters)) {
      const choices = new Set(data.differences.map(get));
      $(id).innerHTML = opt("", "すべて") + Array.from(choices, (k) => opt(k, labels[k] || k)).join("");
      $(id).onchange = renderTable;
    }
    $("accepted").onchange = renderTable;
  }
  for (const group of [data, ...(data.others || [])]) {
    group.layers ??= [4, 8];
    const label =
      group.layers.join("→") +
      " 層　" +
      (group.order ? "区間 " + group.order + " 点" : "固定 " + (group.points || 4) + " 点") +
      (group.nominal ? "・公称厚さの係数" : group.tensor ? "・法線係数補正" : "・元の係数") +
      (group.graded ? "・厚み方向は表面を細分" : "");
    (group.methods || [0, 16384]).forEach((m, mode) => {
      rules.push({
        group,
        mode,
        integrated: m !== 0,
        label: label + (m === 0 ? " で求解" : m < 0 ? " → 区間 " + -m + " 点で再積分" : " → 16,384 点で再積分"),
      });
    });
  }
  $("rule").innerHTML = rules.map((r, i) => opt(i, r.label)).join("");
  $("driver").innerHTML = ["short", ...Object.keys(data.localTrials || {})]
    .map((k) => opt(k, driverNames[k][0]))
    .join("");
  if (
    [data.local, ...Object.values(data.localTrials || {})].every((runs) =>
      Object.values(runs).every((run) => run.frames.every((f) => f.lengths && Number.isFinite(f.jump_mm))),
    )
  )
    $("signal").insertAdjacentHTML("beforeend", opt("jump_mm", signalNames.jump_mm[0]));
  function chooseDriver() {
    const runs = probes();
    $("signal").querySelector('[value="cut_work_N_mm"]').textContent = workLabel();
    for (const id of ["left", "right"]) {
      $(id).innerHTML = Object.keys(runs)
        .map((k) => opt(k, forms[k]))
        .join("");
      $(id).onchange = update;
    }
    $("left").value = runs.eas ? "eas" : "hex4";
    $("right").value = "hex8";
    if (tab === "central") {
      i = driver() === "cycle" ? runs.hex8.frames.findIndex((f) => f.angle_deg === 90) : runs.hex8.frames.length - 1;
      update();
    }
  }
  chooseDriver();
  $("driver").onchange = chooseDriver;
  $("metric").onchange = update;
  $("index").oninput = (e) => go(Number(e.target.value));
  $("prev").onclick = () => go(i - 1);
  $("next").onclick = () => go(i + 1);
  $("worst").onclick = () => go(worst);
  $("pair").onchange = configurePair;
  $("jump").onchange = (e) => {
    const j = frames.findIndex((f) => f.step === e.target.value);
    if (j >= 0) go(j);
    else go(i);
  };
  $("rule").onchange = selectRule;
  $("signal").onchange = update;
  $("face").onchange = () => showContact(false);
  for (const btn of document.querySelectorAll("nav button")) btn.onclick = () => navigate(btn.dataset.tab);
  const pick = (e) => go(xToIndex(e.clientX - $("chart").getBoundingClientRect().left));
  $("chart").onpointerdown = pick;
  $("chart").onpointermove = (e) => {
    if (e.buttons === 1) pick(e);
  };
  new ResizeObserver(chart).observe($("chart"));
  $("graphs").hidden = false;
  configurePair();
  $("loading").hidden = true;
}
init().catch((e) => {
  $("loading").hidden = false;
  $("loading").textContent = "読み込めませんでした。新しい Chrome または Safari で開いてください。" + e.message;
  console.error(e);
});
