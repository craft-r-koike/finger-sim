"use strict";
const bondSignals = {
  minimum_J: ["最小体積比 J", "", 0.7, 1.05],
  peak_shear_MPa: ["最大せん断応力", "MPa", 0, 0.65],
  mean_axial_MPa: ["平均軸応力", "MPa", -1, 2],
  peak_tensile_MPa: ["最大軸応力", "MPa", 0, 3],
  peak_compressive_MPa: ["最小軸応力", "MPa", -1.5, 0.5],
  moment_y_N_mm: ["支持反力のモーメント", "N·mm"],
};
const supportChoice = () => ["baseModel", "bondModel"].map((id) => data.supports[Number($(id).value)]);
function mountTitle(s) {
  if (s.support) return `弾性支持 ${s.modulus} MPa・${s.support} 層` + (s.resolution > 8 ? `・骨面適合 ${s.resolution} 分割` : "");
  return s.mount === "footprint" ? "骨側を面固定" : "停止縁の全厚を固定";
}
function supportLabel(s) {
  return `腱 ${s.layers} 層${s.spacing === "graded" ? "（表層細分）" : ""}・${mountTitle(s)}`;
}
function calculation(s) {
  const method = s.order ? `区間 ${s.order} 点` : `固定 ${s.points} 点`;
  const mesh = ["粗", "中", "細"][s.level];
  return `${method}${s.tensor ? "・剛性補正" : ""}・面内${mesh}`;
}
const supportStatus = (s) => (s.status === "completed" ? "単独合格" : s.status === "rejected" ? "単独棄却" : "診断用");
function setupSupport() {
  document.querySelector('[data-tab="support"]').hidden = false;
  const options = data.supports.map((v, k) => opt(k, supportLabel(v) + "　" + calculation(v))).join("");
  const a = $("baseModel"),
    b = $("bondModel");
  a.innerHTML = b.innerHTML = options;
  a.selectedIndex = 0;
  b.selectedIndex = data.supports.length - 1;
  for (const order of [4, 0]) {
    const common = (s) =>
      s.mount === "footprint" &&
      s.layers === 2 &&
      s.level === 0 &&
      s.order === order &&
      s.points === 4 &&
      s.tensor === Boolean(order);
    const exact = data.supports.findIndex((s) => common(s) && !s.support);
    const bond = data.supports.findIndex((s) => common(s) && s.support === 2 && s.modulus === 6);
    if (exact >= 0 && bond >= 0) {
      a.selectedIndex = exact;
      b.selectedIndex = bond;
      break;
    }
  }
  saved.support = data.supports[0].frames.findIndex((f) => f.angle_deg === 90);
  $("bondSignal").innerHTML = Object.entries(bondSignals)
    .map(([k, [name]]) => opt(k, name))
    .join("");
  a.onchange = b.onchange = $("bondSignal").onchange = update;
  $("lane").onchange = showSupport;
  if (data.localization?.length) {
    const pick = $("probePair");
    pick.innerHTML =
      opt("", "比較する組を選択") +
      data.localization
        .map((p, index) => {
          const [l, r] = p.ids.map((id) => data.supports.find((s) => s.id === id));
          const layers =
            p.axis === "solid_layers"
              ? l.layers + " → " + r.layers + " 層" + (l.spacing === "graded" ? "（表層細分）" : "")
              : l.layers + " 層・等間隔 → 表層細分";
          return opt(index, layers + "　" + mountTitle(l) + "　" + calculation(l));
        })
        .join("");
    pick.onchange = () => {
      if (!pick.value) return;
      const p = data.localization[Number(pick.value)];
      [a, b].forEach((el, j) => (el.selectedIndex = data.supports.findIndex((s) => s.id === p.ids[j])));
      if (!p.curves[$("bondSignal").value]) $("bondSignal").value = "peak_tensile_MPa";
      update();
    };
  }
  $("zoom").onclick = () => {
    const zoom = $("zoom").getAttribute("aria-pressed") !== "true";
    $("zoom").setAttribute("aria-pressed", zoom);
    $("zoom").textContent = zoom ? "全体に戻す" : "骨側を拡大";
    showSupport();
  };
}
function supportCurves() {
  signal = $("bondSignal").value;
  const runs = supportChoice();
  frames = runs[0].frames;
  series = runs.map((s) => s.frames.map((f) => f[signal]));
  const [name, unit] = bondSignals[signal];
  $("plotTitle").textContent = name + (unit ? " ［" + unit + "］" : "");
  $("mapTitle").textContent = "中央索と中節骨の位置関係";
  const flagged = runs.some((s) => s.status === "rejected");
  $("explain").className = "callout" + (flagged ? " warn" : "");
  $("explain").textContent =
    runs.map((s, j) => `${j ? "B" : "A"}　${calculation(s)}　${supportStatus(s)}`).join("　／　") +
    "。全体で力を釣り合わせた立体モデルです。" +
    (flagged
      ? "単独検査を外れた試行があるため、差は参考値です。"
      : "支持方法や剛性の異なる組の差は感度として読みます。");
  return runs.map((s, j) => (j ? "B　" : "A　") + supportLabel(s));
}
// 各要素は幅方向中央での双一次断面。変位の倍率は水平・鉛直ともに 1。
function profileSVG(s, f, lane, zoom) {
  const v = f.views[lane],
    k = signal === "moment_y_N_mm" ? "minimum_J" : signal;
  const [name, unit, lo, hi] = bondSignals[k];
  const jMap = k === "minimum_J",
    scale = jMap ? jColors : pColors;
  const fields = v.maps[k],
    n = s.rim,
    cells = fields[0].length;
  const base = s.frames[0].views[lane];
  const ref = base.tissue[0][n];
  const span = zoom ? 1.35 : 3.95,
    px = 560 / span;
  const x0 = zoom ? ref[0] / 10000 - 0.54 : 2.5;
  const z0 = zoom ? ref[1] / 10000 - 0.22 : 4.06;
  const H = 322;
  const pt = (a) => [((a[0] / 10000 - x0) * px).toFixed(2), (H - (a[1] / 10000 - z0) * px).toFixed(2)];
  const poly = (arr) => arr.map(pt).join(" ");
  let paths = `<svg viewBox="0 0 560 ${H}" role="img" aria-label="中節骨基準の中央索の断面と${name}">`;
  const outline = v.bone.map((a, b) => (a ? (b === 0 || !v.bone[b - 1] ? "M" : "L") + pt(a) : "")).join("");
  paths += `<path d="${outline}" stroke="#856b50" fill="none" stroke-width="2" />`;
  const polygon = (p, q, t, value) => `<polygon points="${poly([p[t], p[t + 1], q[t + 1], q[t]])}" ${value}/>`;
  if (v.bond)
    for (let layer = 0; layer < v.bond.length - 1; layer++) {
      for (let col = 0; col < cells - n; col++)
        paths += polygon(v.bond[layer], v.bond[layer + 1], col, 'fill="#bbaddd" stroke="#61439f" stroke-width="0.8"');
    }
  for (const [layer, row] of fields.entries())
    for (const [col, value] of row.entries()) {
      const raw = value / 10000;
      const label = `腱の ${layer + 1} 層目　列 ${col - n}　${name} ${fmt(raw, 4)} ${unit}`;
      paths += polygon(
        v.tissue[layer],
        v.tissue[layer + 1],
        col,
        `fill="${color((raw - lo) / (hi - lo), scale)}" stroke="#214351" stroke-width="0.6" data-value="${label}"`,
      );
    }
  const first = v.tissue[0];
  const bar = zoom ? 0.2 : 0.5;
  paths += `<polyline points="${poly(base.tissue.at(-1))}" stroke-dasharray="5 3" stroke="#45667d" fill="none"/>
    <polyline points="${poly(v.tissue.map((row) => row[n]))}" stroke="#0b2533" stroke-width="2.2" fill="none" />
    <circle cx="${pt(first[n])[0]}" cy="${pt(first[n])[1]}" r="4" fill="#152e40" stroke="#fff" stroke-width="1.2"/>
    <g transform="translate(18,${H - 28})" fill="#162f3a">
    <rect x="-7" y="-13" width="${px * bar + 79}" height="27" rx="4" fill="#fff" opacity=".9"/>
    <path d="M0 0 h${px * bar}" stroke="#162f3a" stroke-width="2"/>
    <text x="${px * bar + 6}" y="5" font-size="14">${bar} mm</text></g></svg>`;
  return `<div class="profile">${paths}</div><div class="peek">${name}　·　各要素に触れて値を表示</div>
   <div class="scale"><span>近位 → 遠位</span><span>${lo} 以下</span><i ${jMap ? 'class="j"' : ""}></i><span>${hi} 以上 ${unit}</span></div>`;
}
function showSupport() {
  showProbe();
  const lane = Number($("lane").value);
  const zoom = $("zoom").getAttribute("aria-pressed") === "true";
  const [label, unit] = bondSignals[signal];
  supportChoice().forEach((s, j) => {
    const f = s.frames[i],
      el = $(j ? "cardB" : "cardA");
    el.innerHTML =
      `<div class="name"><h2 style="color:${colors[j]}">${supportLabel(s)}</h2>
       <strong title="${label}">${fmt(f[signal], 4)} <small>${unit}</small></strong></div>` +
      `<div class="small">${calculation(s)}　·　${supportStatus(s)}</div>` +
      readouts([
        ["腱の最小 J", fmt(f.minimum_J, 4)],
        ["平均軸応力", fmt(f.mean_axial_MPa, 3) + " MPa"],
        ["最大せん断", fmt(f.peak_shear_MPa, 3) + " MPa"],
      ]) +
      profileSVG(s, f, lane, zoom) +
      readouts([
        ["腱の最大軸応力", fmt(f.peak_tensile_MPa, 3) + " MPa"],
        ["支持層の最小 J", fmt(f.support_J, 4)],
        ["接着面の最大変位", f.motion_um == null ? "—" : fmt(f.motion_um, 1) + " µm"],
      ]) +
      `<div class="case-id">${esc(s.id)}</div>`;
    const panel = el.querySelector(".profile");
    panel.onpointermove = panel.onpointerdown = (e) => {
      if (e.target.dataset.value) panel.nextElementSibling.textContent = e.target.dataset.value;
    };
  });
  $("foot").textContent =
    "中節骨の座標系で幅方向の一列を側面から表示。太い黒線は停止縁、破線は無荷重時の腱上面、茶線は下縁直下での骨面、紫は仮定した支持層です。縦横同じ縮尺で、変位を増幅していません。";
  $("notes").innerHTML =
    `<p>停止縁の近位 0.853125 mm で、全幅・全層の 8 積分点から体積比の最小値と軸応力の極値、線維に垂直な面でのせん断応力の最大値を求めます。平均軸応力は基準体積で加重。支持反力のモーメントはこの領域の応力とは別に、停止縁中央の骨面を通る橈尺軸周りで計算しました。</p>
  <p>幅方向の縁では一番外側、中央付近では中心の橈側に隣接する要素列の中央を抽出。図の色は要素内の全積分点を同じ規則で集計した値です。モーメントを選ぶと J で着色します。列は停止縁から遠位側を 0 とし、近位を負、層は骨側を 1 としています。拡大時は同じ縁付近に表示を絞ります。</p>
  <p>骨の輪郭は、腱や支持層の下面の幅方向位置に合わせて中節骨上の高さを求めたものです。幅方向にずれた点も重ねるため、投影図では接触や貫入を判定できません。支持層の下面は骨に追随し、上面は中央索と節点を共有。接着面の変位は中節骨に対する全上面節点の初期位置からの距離の最大値です。層の厚みと材料特性は感度試験の仮定です。</p>`;
}

// 全幅にわたる極値と、同じ材料位置に限った追跡値を区別する。
function showProbe() {
  const box = $("probeDetails"),
    picker = $("probePair");
  const model = supportChoice();
  const pair = data.localization?.findIndex((p) => p.ids.every((id, j) => model[j].id === id)) ?? -1;
  picker.value = pair < 0 ? "" : String(pair);
  box.hidden = pair < 0;
  if (pair < 0) return;
  const curve = data.localization[pair].curves[signal];
  if (!curve) {
    box.innerHTML = "<p>積分点の影響は最小体積比、最大・最小軸応力、最大せん断応力を選択すると表示されます。</p>";
    return;
  }
  const r = curve[i],
    [label, unit] = bondSignals[signal];
  const max = Math.max(1e-10, Math.abs(r.field_change), Math.abs(r.position_change), Math.abs(r.difference));
  const loc = (side) => {
    const t = r[side + "_from_top_mm"],
      b = r[side + "_from_bottom_mm"];
    const depth = (t < b ? "上面から " : "骨側から ") + fmt(Math.min(t, b) * 1000, 2) + " µm";
    return depth + "　幅 " + (r[side + "_row"] + 1) + "、縁から " + (r[side + "_column_from_rim"] + 1) + " 列目";
  };
  box.innerHTML = `<div class="heading"><h2>変形と評価位置を分けて比較</h2>
    <span class="small">${label}　${unit}　·　${localPose(frames[i], i)}</span></div>
    <div class="parts">
     <div><h3>変形場と評価点を組み替えた極値</h3>
      <div class="probeGrid"><span></span><span>評価点 A</span><span>評価点 B</span>
      <b class="line-a">変形 A</b><b>${fmt(r.aa, 5)}</b><span>${fmt(r.ab, 5)}</span>
      <b class="line-b">変形 B</b><span>${fmt(r.ba, 5)}</span><b>${fmt(r.bb, 5)}</b></div>
     </div>
     <div><h3>元の差と内訳　B − A</h3>
      ${signedBar("元の差", r.difference, max)}
      ${signedBar("変形場の差", r.field_change, max)}
      ${signedBar("評価位置の差", r.position_change, max)}</div>
    </div>
    <div class="probeLines">
      <div><b class="line-a">A の極値位置</b>　${loc("first")}<br>同じ点を変形 B で評価　${fmt(r.second_at_first_peak, 5)} ${unit}</div>
      <div><b class="line-b">B の極値位置</b>　${loc("second")}<br>同じ点を変形 A で評価　${fmt(r.first_at_second_peak, 5)} ${unit}</div>
    </div>
    <p class="small">各欄で停止縁近位の全幅から極値を探し直しました。変形と評価位置を入れ替える二通りの順序で差を求め、平均しています。距離は初期配置で厚さ方向に測り、幅の列は尺側から数えます。予荷重開始時など同値の点がある場合はその一つを表示します。</p>`;
}
