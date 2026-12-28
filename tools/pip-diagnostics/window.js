"use strict";

// 親の全体解と切り出し試験を、同じ指定角・主面番号のまま表示する。
const windowProbe = (() => {
  let source, group, at, scale, series, mode, active;
  const types = { pressure: ["面圧", "MPa"], area: ["接触面積率", "%"], force: ["法線荷重", "mN"] };
  const lengths = { short: "短い区間", middle: "中央の区間", long: "長い区間" };
  const unit = (i) => (group.penalty ? group.penalty[i] + " 倍" : group.layers[i] + " 層");
  const scalar = (c) => (mode === "pressure" ? c[2] / c[1] : mode === "area" ? (100 * c[1]) / c[3] : 1000 * c[2]);
  const fixed = (x) => (x > 0 ? "+" : "") + (x !== 0 && Math.abs(x) < 0.00001 ? x.toExponential(2) : fmt(x, 5));
  const from = (hex, end, u) => hex.map((x, i) => Math.round(x + u * (end[i] - x)));
  function shade(v) {
    const t = Math.max(0, Math.min(1, v / scale));
    const palette = [
      [224, 244, 246],
      [117, 194, 191],
      [23, 113, 126],
      [43, 58, 105],
      [97, 24, 88],
    ];
    const i = Math.min(3, Math.floor(4 * t));
    return `rgb(${from(palette[i], palette[i + 1], 4 * t - i).join(",")})`;
  }
  function setupName(c) {
    const mounting = c.support ? `弾性支持　${c.modulus} MPa` : c.mount === "footprint" ? "面で直接" : "全厚固定";
    const level = ["粗", "中", "細"][c.level];
    const spacing = c.spacing === "graded" ? "表層を細分" : "等間隔";
    return `${lengths[c.span]} / ${mounting} / ${level}・${spacing}`;
  }
  function pairLabel(c) {
    const axis = c.penalty ? "ペナルティ " + c.penalty.join(" → ") + " 倍" : c.layers.join(" → ") + " 層";
    return `${c.violations?.some(Boolean) ? "棄却を含む　" : ""}${axis}　${setupName(c)}`;
  }
  const scanName = (s) =>
    (s.axis === "penalty" ? `${s.layers} 層・${s.baseline} 倍` : `${s.baseline} 層`) + "　" + setupName(s);
  const activeScan = () => source.scans[+$("scanCase").value];
  function prepareScans() {
    if (!source.scans?.length) return;
    $("windowScan").hidden = false;
    $("scanCase").innerHTML = source.scans.map((s, i) => opt(i, scanName(s))).join("");
    $("scanCase").onchange = () => setScan();
    $("scanChange").onchange = paintScan;
    $("scanPose").onchange = () => {
      const [phase, angle] = activeScan().poses[+$("scanPose").value];
      const j = group?.poses.findIndex((p) => p.phase === phase && p.angle_deg === angle);
      if (j >= 0) goTo(j);
      else paintScan();
    };
  }
  function setScan(parent) {
    if (!source.scans?.length) return;
    if (parent) {
      const row = source.scans.findIndex(
        (s) => s.parent === parent && s.span === group.span && s.axis === (group.penalty ? "penalty" : "layers"),
      );
      if (row !== -1) $("scanCase").value = row;
    }
    const s = activeScan();
    const u = s.axis === "penalty" ? " 倍" : " 層";
    const pairs = [];
    s.trials.forEach((a, i) =>
      s.trials.forEach((b, j) => {
        if (i < j) pairs.push(opt(i + "-" + j, a.value + " → " + b.value + u));
      }),
    );
    $("scanChange").innerHTML = pairs.join("");
    const first = s.trials.findIndex((r) => r.value === s.baseline);
    $("scanChange").value = Math.max(0, Math.min(first, s.trials.length - 2)) + "-" + (s.trials.length - 1);
    $("scanPose").innerHTML = s.poses.map(([phase, angle_deg], i) => opt(i, localPose({ phase, angle_deg }))).join("");
    if (!parent) syncScan();
  }
  function syncScan() {
    if (!source.scans?.length) return;
    const pose = group?.poses[at];
    const row = activeScan().poses.findIndex(([phase, angle]) =>
      pose ? pose.phase === phase && pose.angle_deg === angle : angle === 90,
    );
    $("scanPose").selectedIndex = row;
    paintScan();
  }
  function paintScan() {
    const s = activeScan();
    const row = $("scanPose").selectedIndex;
    if (row < 0) {
      $("scanAngle").textContent = "この試験に同じ指定姿勢がありません";
      $("scanRows").replaceChildren();
      $("scanEffects").replaceChildren();
      return;
    }
    const [x, y] = $("scanChange").value.split("-").map(Number);
    const trials = s.trials.map((k) => source.results[k.id][row]);
    $("scanAngle").textContent = $("scanPose").selectedOptions[0].textContent;
    const names = [
      s.axis === "penalty" ? "倍率" : "層数",
      "法線荷重 N",
      "全接触面積 mm²",
      "P95 MPa",
      "面番号",
      "P95 / 平均",
      "貫入上界 mm",
    ];
    $("scanRows").innerHTML =
      `<table><thead><tr>${names.map((k) => "<th scope='col'>" + k + "</th>").join("")}</tr></thead><tbody>` +
      trials
        .map((t, i) => {
          const k = s.trials[i];
          const cells = [
            fmt(t.load, 5),
            fmt(t.area, 5),
            t.face ? fmt(t.p, 5) : "非接触",
            t.face ?? "—",
            t.face ? fmt((t.p * t.area) / t.load, 4) : "—",
            fmt(k.upper, 6),
          ];
          return `<tr class="${i === x ? "start" : i === y ? "end" : ""}"><th scope="row">${k.value}${k.violations ? ' <span class="fail">棄却</span>' : ""}</th>${cells.map((v) => "<td>" + v + "</td>").join("")}</tr>`;
        })
        .join("") +
      "</tbody></table>";
    const [a, b] = [trials[x], trials[y]];
    const alert = [x, y].map((j) => s.trials[j].violations).filter(Boolean);
    const warning = alert.length
      ? '<p class="callout warn">棄却した条件を含みます。' + esc(alert.join(" / ")) + "</p>"
      : "";
    const view = $("scanEffects");
    if (!a.face || !b.face) {
      view.innerHTML = warning + "<p>非接触の条件を含むため内訳は定義できません。</p>";
      return;
    }
    const delta = b.p - a.p;
    const logP = Math.log1p(delta / a.p);
    const mean = delta === 0 ? a.p : delta / logP;
    const force = mean * Math.log(b.load / a.load),
      area = -mean * Math.log(b.area / a.area);
    view.innerHTML =
      warning +
      readouts([
        ["P95 の差　MPa", fixed(delta)],
        ["法線荷重の寄与", fixed(force)],
        ["接触面積の寄与", fixed(area)],
        ["分布の寄与", fixed(delta - force - area)],
      ]);
  }
  function setup(obj) {
    source = obj;
    const pairs = obj.pairs;
    if (!pairs.length && !obj.scans?.length) return;
    document.querySelector('[data-tab="window"]').hidden = false;
    prepareScans();
    if (!pairs.length) {
      for (const node of $("window").children) node.hidden = node.id !== "windowScan";
      setScan();
      return;
    }
    $("windowPair").innerHTML = pairs.map((c, j) => opt(j, pairLabel(c))).join("");
    $("windowPair").onchange = select;
    $("windowMetric").onchange = paint;
    $("windowZoom").onclick = () => {
      const btn = $("windowZoom");
      const zoomed = btn.getAttribute("aria-pressed") !== "true";
      btn.setAttribute("aria-pressed", zoomed);
      btn.textContent = zoomed ? "切断面まで表示" : "同じ位置を拡大";
      paint();
    };
    $("windowFace").onchange = () => {
      active = Number($("windowFace").value);
      paint();
    };
    $("windowPrev").onclick = () => goTo(at - 1);
    $("windowNext").onclick = () => goTo(at + 1);
    $("windowIndex").oninput = (e) => goTo(Number(e.target.value));
    $("windowPeak").onclick = () => {
      active = 0;
      goTo(group.peak);
    };
    const pick = (e) => {
      const box = $("windowChart").getBoundingClientRect();
      const u = (e.clientX - box.left - 43) / Math.max(1, box.width - 61);
      goTo(Math.round(u * (group.poses.length - 1)));
    };
    $("windowChart").onpointerdown = pick;
    $("windowChart").onpointermove = (e) => {
      if (e.buttons === 1) pick(e);
    };
    new ResizeObserver(() => {
      if (group && tab === "window") draw();
    }).observe($("windowChart"));
  }
  function select() {
    group = source.pairs[Number($("windowPair").value)];
    series = group.subjects.map((id) => source.results[id]);
    const ids = new Set();
    for (const trials of series) for (const trial of trials) for (const c of trial.cells) ids.add(c[0]);
    $("windowFace").innerHTML =
      opt(0, "各条件の P95 面") +
      Array.from(ids)
        .sort((a, b) => a - b)
        .map((j) => opt(j, "面 " + j))
        .join("");
    const term = group.penalty ? "ペナルティ倍率" : "層数";
    const flagged = !!group.violations?.some(Boolean);
    $("windowIntro").classList.toggle("warn", flagged);
    $("windowIntro").textContent =
      (flagged ? "局所試験に棄却を含みます。寄与は診断専用です。" : "") +
      `基節骨と中央索の接触域で、全体モデルと切り出した立体の${term}を別々に変えました。全体の P95 曲線差は ${fmt(group.relative * 100, 2)}%。同じ行で両端の運動を揃え、同じ列で局所の${term}を揃えています。` +
      (group.penalty ? ` 厚さは全条件で ${group.layers[0]} 層です。` : "");
    $("winA").textContent = unit(0);
    $("winB").textContent = unit(1);
    $("windowIndex").max = group.poses.length - 1;
    setScan(group.parents?.[0]);
    active = 0;
    goTo(group.peak);
  }
  function goTo(n) {
    at = Math.max(0, Math.min(group.poses.length - 1, n));
    const pose = group.poses[at];
    $("windowIndex").value = at;
    $("windowPrev").disabled = at === 0;
    $("windowNext").disabled = at === group.poses.length - 1;
    $("windowPose").textContent = localPose(pose, at);
    syncScan();
    draw();
    paint();
  }
  function draw() {
    const box = $("windowChart"),
      W = box.clientWidth,
      H = box.clientHeight;
    if (!W || !H) return;
    const points = group.poses;
    const top = points.findIndex((p) => p.angle_deg === 90);
    const max = Math.max(...points.flatMap((p) => p.parents.filter(Number.isFinite))) * 1.09;
    const x = (j) => 43 + ((W - 61) * j) / (points.length - 1);
    const y = (val) => H - 23 - ((H - 46) * val) / max;
    const tick = (a, b, txt, align = "middle") =>
      `<text x="${a}" y="${b}" fill="#49616c" font-size="11" text-anchor="${align}">${txt}</text>`;
    let svg = tick(1, 11, "MPa", "start");
    svg += `<rect x="${x(top)}" width="${x(points.length - 1) - x(top)}" y="23" height="${H - 46}" fill="#f4f3fa"/>`;
    for (let j = 0; j <= 3; j++) {
      const h = y((max * j) / 3);
      svg += `<path d="M43 ${h} H${W - 18}" stroke="#d8e3e2" />` + tick(36, h + 4, fmt((max * j) / 3, 2), "end");
    }
    const ticks = W < 520 ? [0, 45, 90] : [0, 15, 30, 45, 60, 75, 90];
    points.forEach((p, j) => {
      if (ticks.includes(p.angle_deg)) svg += tick(x(j), H - 5, p.angle_deg + "°");
    });
    svg += tick(x(top / 2), 13, "屈曲") + tick(x((points.length - 1 + top) / 2), 13, "伸展");
    for (let side = 0; side < 2; side++) {
      let pen = false,
        path = "";
      points.forEach((p, j) => {
        const val = p.parents[side];
        if (Number.isFinite(val)) path += (pen ? "L" : "M") + x(j) + " " + y(val);
        pen = Number.isFinite(val);
      });
      svg += `<path d="${path}" stroke="${colors[side]}" stroke-dasharray="${side ? "6 3" : "none"}" stroke-width="2" stroke-linejoin="round" fill="none"/>`;
    }
    svg += `<path d="M${x(at)} 8 V${H - 19}" stroke="#142d34" stroke-dasharray="4 3"/>`;
    points[at].parents.forEach((v, k) => {
      if (Number.isFinite(v))
        svg += `<circle cx="${x(at)}" cy="${y(v)}" r="4" stroke="white" stroke-width="1.4" fill="${colors[k]}"/>`;
    });
    box.innerHTML = `<svg width="${W}" height="${H}" role="img" aria-label="親の面圧。空白は非接触。">${svg}</svg>`;
  }
  function map(q, center) {
    const w = group.last - group.first + 1,
      h = group.rows;
    const xy = (id) => [((id - 1) % group.columns) - group.first, h - 1 - Math.floor((id - 1) / group.columns)];
    const id = active || q.face;
    const cells = q.cells
      .map((c) => {
        const [x, y] = xy(c[0]);
        return `<rect x="${x}" y="${y}" width="1" height="1" fill="${shade(scalar(c))}" stroke="white" stroke-width=".04">
      <title>面 ${c[0]}　${fmt(scalar(c), 4)} ${types[mode][1]}</title></rect>`;
      })
      .join("");
    let marker = "";
    if (q.face) {
      const [x, y] = xy(q.face);
      marker = `<path d="M${x + 0.5} ${y - 0.12} l.62 .62 -.62 .62 -.62 -.62 Z" fill="#101c2c" stroke="white" stroke-width=".16"/>`;
    }
    if (active) {
      const [x, y] = xy(active);
      marker += `<path d="M${x + 0.5} 0V${h} M0 ${y + 0.5}H${w}" fill="none" stroke="#cf5927" stroke-width=".1" stroke-dasharray=".25 .16"/>
      <rect x="${x - 0.26}" y="${y - 0.26}" width="1.52" height="1.52" stroke="#f46c1f" stroke-width=".2" fill="none"/>`;
    }
    const probe = q.cells.find((c) => c[0] === id);
    const line = !id
      ? "非接触"
      : probe
        ? `<span>面 ${id}</span><span>${fmt(probe[2] / probe[1], 4)} MPa</span><span>${fmt(probe[1], 6)} mm²</span><span>${fmt(1000 * probe[2], 3)} mN</span>`
        : `面 ${id}　非接触`;
    let view = [0, 0, w, h];
    if (center && $("windowZoom").getAttribute("aria-pressed") === "true") {
      const [x, y] = xy(center);
      const width = Math.min(w, 14),
        height = Math.min(h, 5);
      view = [Math.min(w - width, Math.max(0, x - 7)), Math.min(h - height, Math.max(0, y - 2)), width, height];
    }
    return `<svg class="windowMap" viewBox="${view.join(" ")}" role="img" aria-label="中央索の材料面の分布">${cells}${marker}</svg>
    <div class="windowValue">${line}</div>`;
  }
  function pickCell(e) {
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(e.currentTarget.getScreenCTM().inverse());
    const j = group.first + Math.floor(p.x);
    const i = group.rows - 1 - Math.floor(p.y);
    const chosen = i * group.columns + j + 1;
    const elem = $("windowFace");
    elem.value = chosen;
    if (elem.selectedIndex < 0) elem.value = active;
    else {
      active = chosen === active ? 0 : chosen;
      paint();
    }
  }
  function paint() {
    const grids = series.map((s) => s[at]);
    mode = $("windowMetric").value;
    const all = grids.flatMap((g) => g.cells.map(scalar));
    scale = mode === "area" ? 100 : Math.max(0.000001, ...all);
    $("windowBar").innerHTML = all.length
      ? `0 <i></i> ${fmt(scale, 3)} ${types[mode][1]}`
      : "この姿勢では全条件で非接触";
    $("windowFace").value = active;
    const center = active || grids.find((g) => g.face)?.face;
    $("windowZoom").disabled = !center;
    $("windowCards").innerHTML = grids
      .map((q, k) => {
        const row = k >> 1,
          col = k % 2;
        return `<section><div class="windowHeading"><h3><b class="line-${row ? "b" : "a"}">両端 ${unit(row)}</b>
       <span>局所 ${unit(col)}</span></h3><strong>${Number.isFinite(q.p) ? fmt(q.p, 4) + " MPa" : "非接触"}</strong></div>
       ${group.violations?.[k] ? '<p class="callout warn">棄却　' + esc(group.violations[k]) + "</p>" : ""}
       <div class="small windowMeta"><span>P95 の面　${q.face ?? "—"}</span><span>総法線荷重　${fmt(q.load, 5)} N</span><span>接触面積　${fmt(q.area, 5)} mm²</span></div>
       ${map(q, center)}</section>`;
      })
      .join("");
    for (const node of document.querySelectorAll(".windowMap")) node.onclick = pickCell;
    const [a, b, c, d] = grids.map((q) => q.p),
      [p, q] = group.poses[at].parents;
    const box = $("windowSplit");
    if (![a, b, c, d, p, q].every(Number.isFinite)) {
      box.innerHTML = "<h2>面圧差の内訳</h2><p>非接触の条件があるため、この姿勢の差は分解しません。</p>";
      return;
    }
    const local = (b - a + (d - c)) / 2,
      ends = (c - a + (d - b)) / 2,
      residual = q - d - (p - a);
    box.innerHTML = `<h2>全体の面圧差　${fmt(p, 5)} → ${fmt(q, 5)} MPa</h2>
      ${readouts([
        ["全体の差", fixed(q - p)],
        [group.penalty ? "局所の倍率" : "局所分割", fixed(local)],
        ["両端の運動", fixed(ends)],
        ["親との再現差", fixed(residual)],
      ])}
      <p class="small">単位は MPa。${group.penalty ? "局所の倍率" : "局所分割"}を先に替えると ${fixed(b - a)}、後で替えると ${fixed(d - c)}。両順序を平均した値を示します。${group.penalty ? "それぞれの倍率で両端を固定し、材料の変形と接触を解き直しました。" : "局所分割には端面での材料座標の補間の影響も含まれます。"}</p>`;
  }
  return {
    setup,
    show() {
      if (!source.pairs.length) return;
      if (group) goTo(at);
      else select();
    },
  };
})();
