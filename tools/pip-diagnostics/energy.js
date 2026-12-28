// 最終保存姿勢に限った仮想変形。全体の角度スライダーとは独立。
function showEnergy() {
  const paths = data.energyPaths?.[driver()];
  $("energy").hidden = !paths;
  if (!paths) return;
  const last = probes().standard.frames.at(-1);
  $("energyTitle").textContent = "両端を固定したときのひずみエネルギー　·　" + fmt(last.angle_deg, 3) + "°";
  const target = $("target"), slider = $("alpha");
  const labels = ["節点から直接", "厚さ伸びを補間", "横せん断も補間（ANS）"];
  const palette = ["#244653", "#a95016", "#00756a"];
  function plot(rows, cols, ind, title) {
    const w = 418, h = 160, x = (s) => 55 + s * 350;
    const values = rows.flatMap((r) => cols.map((c) => r[c]));
    const bottom = Math.min(...values), top = Math.max(...values);
    const y = (v) => h - 134 * (v - bottom) / (top - bottom || 1);
    let g = '<svg viewBox="0 0 ' + w + ' 191" role="img" aria-label="' + title + '">';
    for (let j = 0; j < 5; j++) {
      const v = bottom + (top - bottom) * j / 4;
      g += '<path d="M55 ' + y(v) + 'h350" stroke="#d5dfe2"/>';
      g += '<text x="49" y="' + (y(v) + 4) + '" text-anchor="end">' + fmt(v, 5) + "</text>";
      g += '<text x="' + x(j / 4) + '" y="181" text-anchor="middle">' + j * 25 + "</text>";
    }
    g += '<path d="M' + x(rows[ind][0]) + ' 21v144" stroke="#809399"/>';
    for (const c of cols) {
      const points = rows.map((r) => x(r[0]) + "," + y(r[c])).join(" ");
      const color = palette[c - 1];
      g += '<polyline fill="none" stroke-width="2.5" stroke="' + color + '" points="' + points + '"' +
        (c === 2 ? ' stroke-dasharray="5 4"' : "") + "/>";
      g += '<circle r="4" fill="' + color + '" cx="' + x(rows[ind][0]) + '" cy="' + y(rows[ind][c]) + '"/>';
    }
    return "<div><strong>" + title + "</strong>　［N·mm］" + g + "</svg></div>";
  }
  function redraw() {
    const rows = paths[target.value];
    const ind = Number(slider.value);
    const row = rows[ind];
    $("energyCharts").innerHTML =
      plot(rows, [1, 2, 3], ind, "補間前後の比較") +
      plot(rows, [3], ind, "ANS のみ縦軸を拡大");
    $("portion").textContent = target.value.toUpperCase() + " 解へ " + Number((row[0] * 100).toFixed(2)) + "%";
    $("energyValues").innerHTML =
      "<thead><tr><th>ひずみの求め方</th><th>標準シェルの形</th><th>選択した形</th><th>変化率</th></tr></thead><tbody>" +
      labels.map((title, j) => {
        const v = row[j + 1], initial = rows[0][j + 1];
        return '<tr><th style="color:' + palette[j] + '">' + title + "</th><td>" + fmt(initial, 6) +
          "</td><td>" + fmt(v, 6) + "</td><td>" + fmt((v / initial - 1) * 100, 2) + "%</td></tr>";
      }).join("") + "</tbody>";
    $("energyNote").textContent =
      "選択した形の幾何の最小 J は " + fmt(row[4], 4) +
      "。エネルギーは試験片全体の基準体積で積分しています。EAS の追加ひずみは含みません。";
  }
  function select() {
    slider.value = slider.max = paths[target.value].length - 1;
    redraw();
  }
  target.onchange = select;
  slider.oninput = redraw;
  select();
}

// 横から見た輪郭の短縮を含まない、上下面の節点間の直線距離。
function lengthPlot(f, values, color) {
  if (!f.lengths) return "";
  const max = Math.max(0.015, ...values.map((v) => Math.abs(v - 0.62))) * 1.08;
  const y = (v) => 55 - ((v - 0.62) / max) * 40;
  const curve = (lengths, ink, dash) => {
    const pts = lengths
      .map((v, j) => 50 + (j * 328) / (lengths.length - 1) + "," + y(v))
      .join(" ");
    return `<polyline points="${pts}" stroke="${ink}" fill="none" stroke-dasharray="${dash}" stroke-width="2"/>`;
  };
  const ticks = [-1, 0, 1].map((k) => {
    const v = 0.62 + k * max;
    return `<path d="M50 ${y(v)}h328" stroke="#d5dfe2"/><text x="45" y="${y(v)+4}" text-anchor="end">${fmt(v)}</text>`;
  });
  return `<div class="lengths">
    <div class="name"><span>上下面の距離 ［mm］</span><span>尺側の最大隣接差　<b>${fmt(f.jump_mm, 4)}</b></span></div>
    <svg viewBox="0 0 390 120" role="img" aria-label="上下面の対応する節点どうしの距離">
     ${ticks.join("")}${curve(f.lengths[0], color, "none")}${curve(f.lengths[1], "#657483", "5 3")}
     <text x="50" y="115">切断面</text><text x="378" y="115" text-anchor="end">停止端</text>
    </svg>
    <div class="small">実線は尺側縁、破線は幅の中央。左右で縦軸をそろえています。</div></div>`;
}

// どの成分だけを切り替えたかを明示し、4 対の曲線で同じ縦軸を使う。
function showProjection() {
  const experiment = data.projection?.[driver()];
  $("projection").hidden = !experiment;
  if (!experiment) return;
  const { states, bounds, failed, mismatches } = experiment;
  const control = $("prComponent"), measure = $("prMeasure");
  control.onchange = measure.onchange = showProjection;
  const bit = Number(control.value), field = Number(measure.value);
  const limit = frames.length - 1;
  const digits = field === 2 ? 6 : 5;
  const all = Object.values(states).flat().map((r) => r[field]);
  const min = Math.min(...all), max = Math.max(...all);
  const x = (step) => 59 + (step / limit) * 336;
  const y = (val) => 109 - (val - min) * 85 / (max - min || 1);
  const comps = ["厚さ伸び", "長手せん断", "幅せん断"];
  const cards = [];
  for (let a = 0; a < 8; a++) {
    if (a & bit) continue;
    const held = comps.filter((_, j) => a & (1 << j));
    const desc = held.length ? "共通の補間　" + held.join("・") : "他の成分は直接計算";
    const curves = [states[a], states[a | bit]];
    const values = curves.map((r) => r[i]?.[field]);
    const pointLabels = values.map((val, j) =>
      '<strong style="color:' + colors[j] + '">' + (Number.isFinite(val) ? fmt(val, digits) : "未完了") + "</strong>");
    let plot = '<svg viewBox="0 0 410 128" role="img" aria-label="' + desc + '">';
    for (const v of [min, (min + max) / 2, max]) {
      plot += '<path d="M59 ' + y(v) + 'H395" stroke="#d5dfe2"/><text x="53" y="' +
          (y(v) + 4) + '" text-anchor="end">' + fmt(v, field === 2 ? 4 : 3) + "</text>";
    }
    plot += '<path d="M' + x(i) + ' 15v102" stroke="#748d98"/>';
    curves.forEach((curve, j) => {
      const points = curve.map((r, k) => x(k) + "," + y(r[field]));
      plot += '<polyline points="' + points.join(" ") + '" stroke="' + colors[j] +
        '" stroke-width="2.6" fill="none"' + (j ? ' stroke-dasharray="6 3"' : "") + "/>";
      if (curve[i]) plot += '<circle cx="' + x(i) + '" cy="' + y(curve[i][field]) +
        '" r="' + (j ? 3 : 5) + '" fill="' + colors[j] + '"/>';
    });
    cards.push('<div><strong>' + desc + '</strong><div class="prPair">' + pointLabels.join(" → ") +
      '</div>' + plot + '</svg></div>');
  }
  $("prCases").innerHTML = cards.join("");
  $("prIndex").max = limit;
  $("prIndex").value = i;
  $("prIndex").oninput = (e) => go(Number(e.target.value));
  $("prPrev").disabled = i === 0;
  $("prNext").disabled = i === limit;
  $("prPrev").onclick = () => go(i - 1);
  $("prNext").onclick = () => go(i + 1);
  $("prPose").textContent = localPose(frames[i], i);
  $("prAlert").hidden = mismatches.length === 0;
  $("prAlert").replaceChildren();
  if (mismatches.length) {
    $("prAlert").append("FEBio と一致しなかった保存点があります。下図には独立計算の結果を示します。");
    for (const { code, step, errors } of mismatches) {
      const button = document.createElement("button");
      button.className = "pill";
      button.textContent = (code ? "ANS" : "標準") + " " + localPose(frames[step], step) +
        " を表示　節点差 " + fmt(errors[0], 6) + " mm";
      button.onclick = () => go(step);
      $("prAlert").append(" ", button);
    }
  }
  const unstable = Object.values(states).flat().filter((r) => !r[3]).length;
  $("prVerification").textContent =
    "両端の運動だけを入力した独立計算です。全成分を直接計算した場合と、3成分を補間した場合を、それぞれ標準シェルとANSの保存状態で照合しました。最大節点差 " +
    bounds[0].toExponential(2) + " mm、最大反力差 " + bounds[1].toExponential(2) + " N。" +
    "自由節点の最大残差 " + bounds[2].toExponential(2) + " N。" +
    (unstable ? "接線剛性の正定値性を確認できなかった状態が " + unstable + " 件あります。" : "") +
    (failed.length ? "途中停止した " + failed.length + " 条件の未完了部分は表示しません。" : "");
  showStability(experiment);
}

// 保存点を再平衡した検査。固有方向と別の平衡点までの距離は単位も意味も違う。
function showStability({tested, modes}) {
  const point = modes?.find(r => r.step === i);
  $("prMode").hidden = !point;
  if (!tested) return;
  $("prVerification").textContent += " FEBio の保存点近傍で平衡を再構成した " + tested +
    " 状態中、自由節点の接線剛性が正定値でないものは " + modes.length + " 件です。";
  if (!point) return;
  const {series, paths, steps} = point;
  const state = $("prState"), face = $("prSurface");
  const label = j => j === 0 ? "FEBio の元の解" : "別解 " + j;
  const current = Number(state.value);
  state.innerHTML = series.map((r,j) => opt(j, label(j))).join("");
  const n = series[current] ? current : 0;
  state.value = n;
  state.onchange = face.onchange = showProjection;
  const {stiffness, energy, field, probes} = series[n];
  const direction = n === 0;
  const diff = (energy - series[0].energy) * 1e6;
  const pathsToHere = paths.filter(r => ["backward","forward"].includes(r[0]));
  const tally = series.slice(1).map((_,j) => label(j + 1) + " に " +
    pathsToHere.filter(r => r[2] === j + 1).length + " 件").join("、");
  $("prModeTitle").textContent = forms[point.name] + "　" + $("prPose").textContent + " の安定性";
  $("prFinding").textContent =
    "元の解では、微小変位の正負どちらでもエネルギーが下がります。各方向から再び平衡を求めると " +
    (series.length - 1) + " 種類の解に到達しました。前後の保存点から刻みを変えて解いた " +
    pathsToHere.length + " 件では、" + tally + " 到達しました。";
  const grid = (headers, rows) => headers.map(x => "<b>" + x + "</b>").join("") +
    rows.flat().map(x => "<span>" + esc(x) + "</span>").join("");
  $("prLambda").textContent = "最小固有値 " + fmt(stiffness,7) + " N/mm" +
    (direction ? "（負）" : "　元の解とのエネルギー差 " + fmt(diff,4) + " nJ");
  $("prDif").innerHTML = grid(["振幅 μm","負側 pJ","正側 pJ","曲率 N/mm"],
    probes.slice().reverse().map(([h,minus,plus,d]) => [fmt(h*1e3,2),fmt(minus*1e9,4),fmt(plus*1e9,4),fmt(d,7)]));
  $("prMapLabel").textContent = direction ? "最小固有値に対応する変位の大きさ（正規化）" : "元の解からの節点変位の大きさ";
  const surface = field[Number(face.value)];
  const peak = Math.max(...field.flat(2)), r = surface.length, c = surface[0].length;
  const arr = surface.flat();
  const magnitude = x => direction ? fmt(x,5) : fmt(1000*x,4) + " μm";
  $("prMapMax").textContent = magnitude(peak);
  plotMap($("prMap"), r, c, j => color(arr[j] / (peak || 1), pColors),
    j => "長手 " + j % c + "　幅 " + Math.floor(j / c) + "　" + magnitude(arr[j]),
    arr.indexOf(Math.max(...arr)));
  $("prFEBio").hidden = !steps;
  if (!steps) return;
  $("prSteps").innerHTML = grid(["分割数","最小固有値 N/mm","元の解との差 μm","別解 1 との差 μm"],
    steps.map(([s,lam,d0,d1]) => [s,fmt(lam,7),fmt(d0*1000,5),fmt(d1*1000,5)]));
  $("prOutcome").textContent =
    "同じ両端の運動を与え、直前の区間だけを等分して再計算しました。差は同じ角度での最大節点距離です。";
}
