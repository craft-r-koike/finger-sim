"use strict";
const el = (id) => document.getElementById(id);
const data = JSON.parse(el("source").textContent);
const axes = {
  fdp_w: "FDP の幅",
  fdp_t: "FDP の厚さ",
  fdp_l: "FDP の長手",
  fds_w: "左右 FDS の幅",
  fds_t: "左右 FDS の厚さ",
  fds_l: "左右 FDS の長手",
  a3_t: "A3 の厚さ",
  a3_c: "A3 の周方向",
  a3_l: "A3 の長手",
  fdp_axis: "FDP の線維軸",
};
const pairs = {
  fdp_a3: ["A3", "FDP"],
  fds_radial_fdp: ["橈側 FDS", "FDP"],
  fds_ulnar_fdp: ["尺側 FDS", "FDP"],
  fds_p2: ["左右 FDS", "中節骨"],
};
const labels = {
  a3_extension_mm: "A3 の伸び（mm）",
  a3_strain: "A3 のひずみ（%）",
  fdp_tension_N: "FDP の断面張力（N）",
  fds_radial_tension_N: "橈側 FDS の断面張力（N）",
  fds_ulnar_tension_N: "尺側 FDS の断面張力（N）",
  holding_N_mm: "保持トルク（N·mm）",
  fdp_a3_slip_mm: "A3 と FDP の滑走（mm）",
  fds_radial_fdp_slip_mm: "橈側 FDS と FDP の滑走（mm）",
  fds_ulnar_fdp_slip_mm: "尺側 FDS と FDP の滑走（mm）",
};
const terms = {
  common: "共通節点の動き",
  detail: "追加節点の変形",
  grouping: "面の集計範囲",
  primary: "主面の動き",
  secondary: "相手面の動き",
  separate_detail: "追加節点の変形",
  separate_grouping: "面の集計範囲",
};
const ui = { pair: 0, key: "fdp_a3", step: 0, timer: null, linked: true };
const get = () => data.results[ui.pair],
  group = () => get().contacts[ui.key],
  current = () => group().samples[ui.step];
const text = (id, v) => {
  el(id).textContent = v;
};
const percent = (v) =>
  v == null
    ? "—"
    : (v === 0
        ? "0"
        : v < 0.001
          ? (100 * v).toPrecision(3)
          : (100 * v).toFixed(2)) + "%";
function fmt(v, n = 4, sign = false) {
  if (v == null || !Number.isFinite(v)) return "—";
  if (Math.abs(v) < 1e-12)
    return Math.abs(v) === 0 ? "0" : (v < 0 ? "−" : sign ? "+" : "") + "<10⁻¹²";
  let s =
    Math.abs(v) < 10 ** (-n + 1)
      ? Math.abs(v).toPrecision(3)
      : Math.abs(v).toFixed(n);
  return (v < 0 ? "−" : v > 0 && sign ? "+" : "") + s;
}
const diff = (v) => (v.some((x) => x === null) ? null : v[1] - v[0]);
const angleText = (p) => (p[0] ? "伸展 " : "屈曲 ") + p[1] + "°";
function variant(pair) {
  if (pair.axis === "fdp_axis") return ["親の軸", "再計算した軸"];
  return [pair.low + " 倍", pair.high + " 倍"];
}
const add = (node, tag, s, cls = "") => {
  const n = document.createElement(tag);
  if (s != null) n.textContent = s;
  if (cls) n.className = cls;
  node.append(n);
  return n;
};
function row(node, items, heading = false) {
  const tr = add(el(node), "tr");
  items.forEach((s, i) => add(tr, heading || !i ? "th" : "td", s));
}
const jointAxes = { width: "周・幅", length: "長手", thickness: "厚さ" };
const jointTissues = ["A3", "FDP", "左右FDS"];
const jointNames = Array.from({ length: 8 }, (_, i) =>
  i === 0
    ? "基準"
    : i === 7
      ? "全組織"
      : jointTissues.filter((_, j) => i & (1 << j)).join(" ＋ "),
);
const jointAvailable = Object.keys(data.joint ?? {}).length > 0;
function jointSeries() {
  return data.joint[el("jointAxis").value].curves[el("jointMetric").value];
}
function initJoint() {
  if (!jointAvailable) return;
  el("joint").hidden = false;
  for (const a of Object.keys(data.joint))
    el("jointAxis").add(new Option(jointAxes[a], a));
  const menu = el("jointMetric");
  for (const [key, pair] of Object.entries(pairs)) {
    for (const [suffix, name] of [
      ["_p95_MPa", " 面圧 P95（MPa）"],
      ["_normal_N", " 法線荷重（N）"],
      ["_area_mm2", " 接触面積（mm²）"],
    ])
      menu.add(new Option(pair.join("・") + name, key + suffix));
  }
  for (const [key, name] of Object.entries(labels))
    menu.add(new Option(name, key));
  for (const [i, n] of jointNames.entries())
    el("jointCase").add(new Option(n, i));
  el("jointCase").value = 7;
  el("jointPose").oninput = () => {
    stop();
    scrub(+el("jointPose").value);
  };
  for (const key of ["jointAxis", "jointMetric", "jointCase"])
    el(key).onchange = () => {
      stop();
      drawJoint();
    };
  el("jointPeak").onclick = () => {
    stop();
    scrub(jointSeries().peak ?? 0);
  };
  el("jointEffect").onclick = () => {
    stop();
    scrub(maxInteraction());
  };
  el("jointDownload").onclick = () => {
    const axis = el("jointAxis").value,
      metric = menu.value;
    const cols = [
      "axis",
      "quantity",
      "phase",
      "angle_deg",
      ...data.joint[axis].names,
      "difference",
      "independent",
      "interaction",
      "a3",
      "fdp",
      "fds",
    ];
    const rows = jointSeries().values.map((r, i) => [
      axis,
      metric,
      get().points[i][0] ? "extension" : "flexion",
      get().points[i][1],
      ...r,
    ]);
    const blob = new Blob(
      [[cols, ...rows].map((r) => r.join(",")).join("\n") + "\n"],
      { type: "text/csv" },
    );
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "pip-" + axis + "-" + metric + ".csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
}
function maxInteraction() {
  let best = null,
    size = -1;
  jointSeries().values.forEach((row, j) => {
    if (row[10] != null && Math.abs(row[10]) > size) {
      size = Math.abs(row[10]);
      best = j;
    }
  });
  return best;
}
function drawJoint() {
  if (!jointAvailable) return;
  const q = jointSeries(),
    a = q.values[ui.step],
    m = +el("jointCase").value,
    p = get().points[ui.step];
  const strain = el("jointMetric").value === "a3_strain",
    factor = strain ? 100 : 1;
  const at = (v) => (v == null ? null : v * factor);
  const format = (v, s = false) => fmt(at(v), 5, s);
  const delta = (i) => diff([a[0], a[i]]);
  text("jointAngle", angleText(p));
  el("jointPose").max = get().points.length - 1;
  el("jointPose").value = ui.step;
  el("jointPose").setAttribute("aria-valuetext", angleText(p));
  el("jointPeak").disabled = q.peak === null;
  el("jointEffect").disabled = maxInteraction() === null;
  text("jointBase", "基準　" + format(a[0]));
  text("jointNow", jointNames[m] + "　" + format(a[m]));
  plot(
    "jointPlot",
    [0, m].map((i) => q.values.map((r) => at(r[i]))),
  );
  el("jointCases").replaceChildren();
  for (const [i, name] of jointNames.entries()) {
    row("jointCases", [name, format(a[i]), format(delta(i), true)]);
    el("jointCases").lastChild.classList.toggle("highlight", i === m);
  }
  text(
    "jointScope",
    el("jointMetric").selectedOptions[0].text +
      (strain ? "　差はパーセントポイント" : ""),
  );
  el("jointContributions").replaceChildren();
  jointTissues.forEach((t, i) =>
    row("jointContributions", [
      t,
      format(delta(1 << i), true),
      format(a[11 + i], true),
    ]),
  );
  text("jointSolo", format(a[9], true));
  text("jointExtra", format(a[10], true));
  text("jointTotal", format(a[8], true));
  text(
    "jointNote",
    a[10] == null
      ? "非接触の条件があります。圧力差や寄与を求められない欄は — で示します。"
      : "交互作用は、全組織の変化と単独の効果の合計との差です。順序平均にはこの差も含まれます。",
  );
}
function init() {
  initJoint();
  data.results.forEach((pair, i) => {
    const name = axes[pair.axis] + "　" + variant(pair).join(" → ");
    el("pair").add(new Option(name, i));
  });
  for (const [key, value] of Object.entries(labels))
    el("observe").add(new Option(value, key));
  for (const [key, sides] of Object.entries(pairs)) {
    const button = add(el("contacts"), "button", sides.join(" ・ "));
    button.id = "tab-" + key;
    add(button, "b", "");
    button.onclick = () => {
      ui.linked = true;
      select(ui.pair, key);
    };
  }
  el("pair").onchange = () => select(Number(el("pair").value), ui.key);
  el("observe").onchange = () => {
    ui.linked = false;
    draw();
  };
  el("cross").onchange = draw;
  el("pose").oninput = () => {
    stop();
    scrub(Number(el("pose").value));
  };
  el("peak").onclick = () => {
    stop();
    scrub(group().peak ?? 0);
  };
  el("flip").onclick = () => {
    const a = get().points[ui.step];
    const i = get().points.findIndex((x) => x[0] !== a[0] && x[1] === a[1]);
    if (i >= 0) {
      stop();
      scrub(i);
    }
  };
  el("play").onclick = () => {
    if (ui.timer) {
      stop();
      return;
    }
    if (ui.step === get().points.length - 1) scrub(0);
    text("play", "停止");
    el("play").setAttribute("aria-label", "停止");
    ui.timer = setInterval(() => {
      scrub(ui.step + 1);
      if (ui.step === get().points.length - 1) stop();
    }, 135);
  };
  for (const id of ["pressure", "observation", "jointPlot"]) {
    const target = el(id);
    const point = (e) => {
      if (!target._range) return;
      const [start, w] = target._range;
      const x = e.clientX - target.getBoundingClientRect().left - start;
      stop();
      scrub(
        Math.round(Math.max(0, Math.min(1, x / w)) * (get().points.length - 1)),
      );
    };
    target.onpointerdown = (e) => {
      target.setPointerCapture(e.pointerId);
      point(e);
    };
    target.onpointermove = (e) => {
      if (target.hasPointerCapture(e.pointerId)) point(e);
    };
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("resize", draw);
  select(0, ui.key);
}
function stop() {
  clearInterval(ui.timer);
  ui.timer = null;
  text("play", "再生");
  el("play").setAttribute("aria-label", "再生");
}
function select(i, key) {
  stop();
  ui.pair = i;
  ui.key = key;
  const series = get();
  if (jointAvailable) {
    const direction = { c: "width", w: "width", t: "thickness", l: "length" }[
      series.axis.split("_")[1]
    ];
    if (data.joint[direction]) el("jointAxis").value = direction;
    el("jointMetric").value = key + "_p95_MPa";
  }
  el("pair").value = i;
  for (const [k, g] of Object.entries(series.contacts)) {
    const item = el("tab-" + k);
    item.setAttribute("aria-pressed", String(k === key));
    const b = item.querySelector("b");
    b.textContent = percent(g.grade.relative);
    b.className = g.grade.ok ? "" : "outside";
    item.title = g.grade.defined
      ? g.grade.ok
        ? "曲線差は許容内"
        : "曲線差が許容を超過"
      : "比較できる接触なし";
  }
  el("pose").max = series.points.length - 1;
  if (ui.linked)
    el("observe").value =
      key.startsWith("fds_") && key !== "fds_p2"
        ? key + "_slip_mm"
        : "a3_extension_mm";
  text(
    "origin",
    "親立体　" +
      data.parent[0] +
      "　｜　" +
      series.first +
      " → " +
      series.second +
      "　｜　" +
      series.points.length +
      " 姿勢",
  );
  el("peak").disabled = group().peak == null;
  scrub(group().peak ?? 0);
}
function scrub(step) {
  ui.step = Math.min(Math.max(0, step), get().points.length - 1);
  el("pose").value = ui.step;
  draw();
}
function plot(id, sets) {
  const canvas = el(id),
    dpr = Math.min(window.devicePixelRatio || 1, 3);
  const { width: W, height: H } = canvas.getBoundingClientRect();
  if (W < 90 || H < 60) return;
  const ctx = canvas.getContext("2d");
  if (
    canvas.width !== Math.round(W * dpr) ||
    canvas.height !== Math.round(H * dpr)
  ) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const left = W < 400 ? 47 : 55,
    top = 26,
    w = W - left - 16,
    h = H - top - 28;
  canvas._range = [left, w];
  const values = sets.flat().filter(Number.isFinite);
  if (!values.length) {
    ctx.fillStyle = "#40576c";
    ctx.fillText("この組に接触なし", left, top + 20);
    return;
  }
  const max = Math.max(...values, 0),
    min = Math.min(...values, 0),
    range = max - min || 1;
  const lo = min - range * 0.025,
    hi = max + range * 0.055;
  const X = (i) => left + (i * w) / (sets[0].length - 1),
    Y = (v) => top + (h * (hi - v)) / (hi - lo);
  const line = (x0, y0, x1, y1, clr, weight = 1) => {
    ctx.beginPath();
    ctx.strokeStyle = clr;
    ctx.lineWidth = weight;
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
  };
  const turn = get().points.findIndex((p) => p[1] === 90);
  ctx.fillStyle = "#f0f5f6";
  ctx.fillRect(X(turn), top, left + w - X(turn), h);
  ctx.font = "12px -apple-system, sans-serif";
  ctx.fillStyle = "#496277";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const value = min + (range * i) / 4,
      y = Y(value);
    line(left, y, left + w, y, "#d5e1e5");
    ctx.fillText(
      value === 0 ? "0" : Number(value.toPrecision(3)).toString(),
      left - 7,
      y,
      left - 9,
    );
  }
  ctx.textAlign = "center";
  for (const [i, s] of [
    [0, "0°"],
    [turn / 2, "45°"],
    [turn, "90°"],
    [(turn + sets[0].length - 1) / 2, "45°"],
    [sets[0].length - 1, "0°"],
  ]) {
    if (i === turn) line(X(i), top, X(i), top + h, "#b6cbd0");
    ctx.fillText(s, X(i), H - 12);
  }
  ctx.fillText("屈曲", X(turn / 2), 11);
  ctx.fillText("伸展", X((turn + sets[0].length - 1) / 2), 11);
  const color = ["#126289", "#b34c12"];
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  sets.forEach((a, j) => {
    ctx.strokeStyle = color[j];
    ctx.lineWidth = j ? 1.85 : 2.75;
    ctx.setLineDash(j ? [6, 3] : []);
    ctx.beginPath();
    let open = false;
    a.forEach((v, i) => {
      if (v == null) {
        open = false;
        return;
      }
      if (open) ctx.lineTo(X(i), Y(v));
      else ctx.moveTo(X(i), Y(v));
      open = true;
    });
    ctx.stroke();
    ctx.setLineDash([]);
  });
  line(X(ui.step), top, X(ui.step), top + h, "#172c38", 1.3);
  sets.forEach((a, j) => {
    if (a[ui.step] == null) return;
    ctx.fillStyle = color[j];
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(X(ui.step), Y(a[ui.step]), j ? 3.4 : 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });
}

function bars(s, crossed) {
  const panel = el("bars");
  panel.replaceChildren();
  const names = crossed
    ? ["primary", "secondary", "separate_detail", "separate_grouping"]
    : ["common", "detail", "grouping"];
  const idx = crossed ? 1 : 0;
  const hasPair = s.p.every(Number.isFinite);
  if (!hasPair || !s[names[0]]) {
    add(
      panel,
      "p",
      !hasPair
        ? s.p.every((p) => p == null)
          ? "この姿勢では両解とも非接触です。"
          : "片方だけ接触しているため、差は定義しません。"
        : "仮想配置に非接触の組が含まれます。この内訳は定義できません。",
    );
    text(
      "note",
      crossed && s.common
        ? "両面を同時に動かす場合の内訳は確認できます。"
        : "非接触の値を 0 MPa に置き換えていません。",
    );
    return;
  }
  const values = names.map((t) => [terms[t], s[t]]);
  for (const [key, label] of [
    ["partition_MPa", "再積分"],
    ["extra_MPa", "再現残差"],
  ]) {
    if (Math.abs(s[key]) > 1e-7) values.push([label, [s[key], s[key], s[key]]]);
  }
  values.push(["P95 の差", [diff(s.p), diff(s.p), diff(s.p)]]);
  const scale = Math.max(1e-10, ...values.flatMap((x) => x[1].map(Math.abs)));
  for (const [label, [v, lo, hi]] of values) {
    const div = add(
      panel,
      "div",
      "",
      "bar" + (label === "P95 の差" ? " total" : ""),
    );
    add(div, "span", label);
    const a = add(div, "span", "", "axis");
    const actual = add(a, "i", "", v < 0 ? "before" : "after");
    actual.style.left = 50 + (Math.min(0, v) * 50) / scale + "%";
    actual.style.width = (Math.abs(v) * 50) / scale + "%";
    const range = add(a, "em");
    range.style.left = 50 + (lo * 50) / scale + "%";
    range.style.width = ((hi - lo) * 50) / scale + "%";
    add(div, "b", fmt(v, 4, true));
    div.title =
      "交換順による範囲　" +
      fmt(lo, 5, true) +
      " ～ " +
      fmt(hi, 5, true) +
      " MPa";
  }
  const warn =
    s.gap[idx] > s.limit_mm
      ? "　注意　仮想配置の標本で貫入が許容を超えます。"
      : "";
  text(
    "note",
    "棒は全順序の平均、細線は順序で変わる範囲。左が低下、右が上昇です。" +
      (Math.abs(s.partition_MPa) <= 1e-7 && Math.abs(s.extra_MPa) <= 1e-7
        ? "　再積分差と再現残差は各 10⁻⁷ MPa 以下です。"
        : "") +
      warn,
  );
}
function draw() {
  drawJoint();
  const v = get(),
    g = group(),
    s = current(),
    names = variant(v),
    isAxis = v.axis === "fdp_axis",
    p = v.points[ui.step];
  const axesLabel = isAxis ? "線維軸の変更" : "細分";
  text("angle", angleText(p));
  el("pose").setAttribute("aria-valuetext", angleText(p));
  el("flip").disabled = !v.points.some((x) => x[0] !== p[0] && x[1] === p[1]);
  text("flip", p[0] ? "同角の屈曲へ" : "同角の伸展へ");
  const grade = g.grade;
  text(
    "grade",
    grade.defined
      ? "曲線差 " +
          percent(grade.relative) +
          (grade.ok ? "　許容内" : "　許容超過")
      : "P95 の比較対象なし",
  );
  el("grade").className = grade.ok ? "" : "fail";
  text("before", names[0] + "　" + fmt(s.p[0]));
  text("after", names[1] + "　" + fmt(s.p[1]));
  text("delta", "差　" + fmt(diff(s.p), 5, true));
  plot(
    "pressure",
    [0, 1].map((i) => g.samples.map((q) => q.p[i])),
  );
  text(
    "compare",
    (grade.defined
      ? "最大差は " +
        angleText(v.points[g.peak]) +
        " で " +
        fmt(grade.max_abs, 5) +
        " MPa。許容は " +
        fmt(grade.limit, 5) +
        " MPa。"
      : "") +
      "片側だけ接触する姿勢は " +
      grade.unmatched +
      " 件。",
  );
  const selected = el("observe").value,
    obs = v.curves[selected];
  const lines = obs.series.map((a) =>
    a.map((x) =>
      x === null ? null : x * (selected === "a3_strain" ? 100 : 1),
    ),
  );
  const y = lines.map((a) => a[ui.step]);
  text("obs1", names[0] + "　" + fmt(y[0]));
  text("obs2", names[1] + "　" + fmt(y[1]));
  text("obsDiff", "差　" + fmt(diff(y), 5, true));
  plot("observation", lines);
  text(
    "obsnote",
    "曲線差 " +
      percent(obs.grade.relative) +
      "　" +
      (obs.grade.ok ? "許容内。" : "許容超過。") +
      (selected.includes("slip")
        ? "各増分で接触中の法線荷重で重み付けし、予荷重終了後から距離を累積しました。"
        : selected.startsWith("a3_")
          ? "A3 の厚さ中央の弧長を長手方向で平均し、無荷重時と比較しました。"
          : selected.includes("tension")
            ? "PIP 軸を通る断面での張力です。"
            : "関節軸回りの支持反力から求めたトルクです。"),
  );
  const [primary, secondary] = pairs[ui.key];
  text(
    "direction",
    "主面は " +
      primary +
      "、相手面は " +
      secondary +
      "。差は" +
      axesLabel +
      "後から変更前を引いた値です。",
  );
  bars(s, el("cross").checked);
  el("thead").replaceChildren();
  el("faces").replaceChildren();
  row("thead", ["量", ...names], true);
  const values = [
    ["P95 の主面番号", s.face, 0],
    ["接触面積（mm²）", s.area, 5],
    ["法線荷重（N）", s.load, 5],
  ];
  for (const [label, a, digits] of values)
    row("faces", [
      label,
      ...a.map((x) => (digits ? fmt(x, digits) : (x ?? "—"))),
    ]);
  const motion = s.motion.map((x) => fmt(x * 1000, 3));
  text(
    "movement",
    "主面と相手面の最大変位差は、共通節点で " +
      motion[0] +
      " / " +
      motion[1] +
      " µm、追加節点の補間からのずれは " +
      motion[2] +
      " / " +
      motion[3] +
      " µm。",
  );
  el("matrix").replaceChildren();
  for (let i = 0; i < 8; i++) {
    const m = ["変更前", "相手面だけ変更", "主面だけ変更", "両面を変更"][
      Math.floor(i / 2)
    ];
    row("matrix", [
      m,
      i % 2 ? "あり" : "なし",
      fmt(s.values[i * 2], 6),
      fmt(s.values[i * 2 + 1], 6),
    ]);
  }
  text(
    "gap",
    "仮想配置を含む積分点での最大貫入は、両面を同時に動かす組で " +
      fmt(s.gap[0], 6) +
      " mm、全組で " +
      fmt(s.gap[1], 6) +
      " mm。許容は " +
      fmt(s.limit_mm, 6) +
      " mm。平衡解に行う面全域での検査とは区別します。",
  );
  text(
    "interaction",
    "共通節点の動きの交互作用　" +
      fmt(s.coupling_MPa, 6, true) +
      " MPa。追加の変形を加えずに元の区画で集計した交差差で、合計には加えません。",
  );
}
init();
