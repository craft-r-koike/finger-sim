"use strict";
const $ = (id) => document.getElementById(id);
const finite = Number.isFinite,
  fmt = (x, n = 4) => (finite(x) ? x.toFixed(n) : "—");
const sign = (x, n = 4) => (x > 0 ? "+" : "") + fmt(x, n);
const option = (id, name) => '<option value="' + id + '">' + name + "</option>";
const keys = {
  p95_MPa: ["面圧 P95", "MPa", 4],
  grouped_p95_MPa: ["同一区画の P95", "MPa", 4],
  load_N: ["法線荷重", "N", 4],
  area_mm2: ["接触面積", "mm²", 4],
  effective_area_mm2: ["有効面積", "mm²", 4],
  normal_upper_mm: ["最大貫入の上界", "mm", 5],
  mean_axial_MPa: ["平均軸応力", "MPa", 4],
  elastic_N_mm: ["ひずみエネルギー", "N·mm", 5],
  work_N_mm: ["両端からの仕事", "N·mm", 5],
  minimum_J: ["最小体積比", "", 4],
  loaded_open_fraction: ["離隔側の荷重割合", "%", 2, 100],
  weighted_abs_gap_mm: ["荷重で平均した絶対隙間", "μm", 3, 1000],
  lambda_max_MPa: ["節点乗数の最大値", "MPa", 4],
  lambda_min_MPa: ["節点乗数の最小値", "MPa", 4],
  peak_sample_pressure_MPa: ["積分点での最大面圧", "MPa", 4],
  loaded_open_peak_mm: ["荷重を伝える最大隙間", "μm", 3, 1000],
};
const colors = ["#00776d", "#67539c"];
const palette = ["c2eae3", "49b4af", "24668c", "423260", "b33550", "ffae43"].map((h) =>
  [0, 2, 4].map((j) => parseInt(h.slice(j, j + 2), 16)),
);
function shade(t) {
  const x = Math.min(1, Math.max(t, 0)) * (palette.length - 1),
    i = Math.min(Math.floor(x), palette.length - 2);
  return "rgb(" + palette[i].map((v, j) => Math.round(v + (x - i) * (palette[i + 1][j] - v))).join(",") + ")";
}
async function unpack(id) {
  const bytes = Uint8Array.from(atob($(id).textContent), (x) => x.charCodeAt(0));
  const pipe = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  if (id === "packed") return await new Response(pipe).json();
  const values = new DataView(await new Response(pipe).arrayBuffer()),
    frames = [];
  let offset = 0;
  function read() {
    const v = values.getFloat32(offset, true);
    offset += 4;
    return v;
  }
  while (offset < values.byteLength) {
    const fine = read(),
      base = read(),
      n = read(),
      cells = [];
    if (!Number.isInteger(n) || n < 0 || offset + n * 12 > values.byteLength) throw new Error("区画の記録が不正です");
    for (let i = 0; i < n; i++) cells.push([read(), read(), read()]);
    frames.push([fine < 0 ? null : fine, base < 0 ? null : base, cells]);
  }
  if (frames.length !== db.angles.length) throw new Error("指定姿勢の数と一致しません");
  return frames;
}
const cache = new Map();
function load(index) {
  if (!cache.has(index)) {
    if (cache.size >= 5) cache.delete(cache.keys().next().value);
    cache.set(index, unpack("m-" + index));
  }
  return cache.get(index);
}
function dl(pairs) {
  return "<dl>" + pairs.map(([key, val]) => "<div><dt>" + key + "</dt><dd>" + val + "</dd></div>").join("") + "</dl>";
}
let db,
  trials,
  left,
  right,
  maps,
  presets = [],
  pos,
  chart,
  id = 0,
  focus = [0.5, 0.5],
  follow = true;
const value = (r, key) => r.values[key]?.[pos] ?? null;
const selected = () => [trials[left], trials[right]];
const model = (d, w, l, k = 1, b = 1) => ({
  depth: d,
  width: w,
  length: l,
  bone_parts: b,
  order: 4,
  pn: b === 1 ? 0 : 1,
  ...(k === 0 ? { constant_MPa_mm: 200 } : { penalty: k }),
});
const find = (m) =>
  trials.findIndex((t) => m.lumped === t.model.lumped && Object.keys(m).every((k) => t.model[k] === m[k]));
const divided = (m) => [db.shape[0] * m.depth, db.shape[1] * m.width, db.shape[2] * m.length];
function title(r, long = false) {
  const m = r.model;
  const method = m.penalty
    ? "係数 " + m.penalty + " 倍"
    : (m.lumped === undefined ? "混合" : m.lumped ? "射影・対角" : "射影・整合") + " c=" + m.constant_MPa_mm;
  const bone = m.bone_parts === 1 ? "元の骨" : (m.pn ? "曲面" : "平面") + " ×" + m.bone_parts;
  const a = divided(m);
  return (
    (long ? a[0] + " 層　幅 " + a[1] + "　長手 " + a[2] : a.join(" × ")) +
    "　" +
    method +
    "　" +
    bone +
    (m.order !== 4 ? "　区間 " + m.order + " 点" : "")
  );
}
function setupPairs() {
  function add(name, x, y) {
    const a = find(x),
      b = find(y);
    if (a >= 0 && b >= 0) presets.push({ name, left: a, right: b });
  }
  add("面内分割　幅と長手をともに 2 倍", model(1, 1, 1), model(1, 2, 2));
  add("面内分割　幅と長手を 2 → 4 倍", model(1, 2, 2), model(1, 4, 4));
  for (let w of [1, 2, 4]) add("幅だけを " + w + " → " + 2 * w + " 倍", model(1, w, 1), model(1, w * 2, 1));
  for (let l of [1, 2, 4]) add("長手だけを " + l + " → " + 2 * l + " 倍", model(1, 1, l), model(1, 1, l * 2));
  for (let d of [1, 2])
    add("厚みだけを " + d * db.shape[0] + " → " + 2 * d * db.shape[0] + " 層", model(d, 1, 1), model(2 * d, 1, 1));
  for (let l of [1, 2, 4]) add("係数 1 → 2 倍　面内 " + l + " 倍", model(1, l, l), model(1, l, l, 2));
  for (let b of [2, 4, 8]) add("元の骨と曲面の対照　辺を " + b + " 分割", model(1, 1, 1), model(1, 1, 1, 1, b));
  for (let l of [1, 2, 4]) add("ペナルティ法と混合法　長手 " + l + " 倍", model(1, 1, l), model(1, 1, l, 0));
  for (let l of [1, 2, 4]) add("混合法　長手 " + l + " → " + 2 * l + " 倍", model(1, 1, l, 0), model(1, 1, l * 2, 0));
  for (let l of [1, 2, 4])
    add("混合法　面内 " + l + " → " + 2 * l + " 倍", model(1, l, l, 0), model(1, l * 2, l * 2, 0));
  for (let l of [1, 2])
    add(
      "混合法　c 100 → 400　長手 " + l + " 倍",
      { ...model(1, 1, l, 0), constant_MPa_mm: 100 },
      { ...model(1, 1, l, 0), constant_MPa_mm: 400 },
    );
  for (let l of [1, 2, 4]) {
    const base = model(1, l, l, 0),
      variant = (lumped, constant_MPa_mm = 200) => ({ ...base, lumped, constant_MPa_mm });
    add("節点と積分点での正部　面内 " + l + " 倍", base, variant(false));
    add("射影の整合・対角　面内 " + l + " 倍", variant(false), variant(true));
    for (let lumped of [false, true]) {
      const label = lumped ? "対角" : "整合";
      add("射影・" + label + "　面内 " + l + " → " + 2 * l + " 倍", variant(lumped), {
        ...variant(lumped),
        width: 2 * l,
        length: 2 * l,
      });
      for (let c of [25, 50, 100, 200, 400, 800, 1600])
        add(
          "射影・" + label + "　面内 " + l + " 倍　c " + c + " → " + 2 * c,
          variant(lumped, c),
          variant(lumped, 2 * c),
        );
    }
  }
  if (!presets.length) presets.push({ name: "保存条件を比較", left: 0, right: 1 });
  $("preset").innerHTML = presets.map((p, i) => option(i, p.name)).join("") + option("custom", "個別に選択中");
  $("preset").lastElementChild.disabled = true;
}
function compare() {
  const key = $("metric").value,
    scale = keys[key][3] || 1;
  const series = selected().map((t) =>
    db.angles.map((_, i) => {
      const x = t.values[key]?.[i];
      return finite(x) ? x * scale : null;
    }),
  );
  let peak = -1,
    max = -1,
    miss = 0,
    ref = 0;
  series[0].forEach((a, i) => {
    const b = series[1][i];
    if (finite(a) && finite(b)) ref = Math.max(ref, Math.abs(b));
    if (finite(a) && finite(b)) {
      const d = Math.abs(a - b);
      if (d > max) {
        peak = i;
        max = d;
      }
    } else if (finite(a) !== finite(b)) miss++;
  });
  return { series, peak, max, miss, ref, key };
}
function context(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    dpr = Math.min(devicePixelRatio || 1, 3);
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(canvas.width / w, 0, 0, canvas.height / h, 0, 0);
  ctx.font = "11px system-ui, sans-serif";
  ctx.textBaseline = "middle";
  return [ctx, w, h];
}
function plot() {
  const [g, w, h] = context($("plot"));
  const key = chart.key,
    [name, unit, precision] = keys[key];
  const vals = chart.series.flat().filter(finite);
  const lo = Math.min(0, ...vals),
    hi = Math.max(1e-9, ...vals);
  const xmin = w < 390 ? 44 : 56,
    xmax = w - 17,
    top = 19,
    height = h - 44;
  const X = (i) => xmin + ((xmax - xmin) * (i <= db.peak ? db.angles[i] : 180 - db.angles[i])) / 180;
  const Y = (p) => top + (height * (hi - p)) / (hi - lo);
  const line = (a, b, c, d, color, width = 1) => {
    g.beginPath();
    g.moveTo(a, b);
    g.lineTo(c, d);
    g.lineWidth = width;
    g.strokeStyle = color;
    g.stroke();
  };
  g.fillStyle = "#f6f8fb";
  g.fillRect(X(db.peak), top, xmax - X(db.peak), height);
  g.textAlign = "right";
  for (let i = 0; i <= 4; i++) {
    const t = lo + ((hi - lo) * i) / 4;
    line(xmin, Y(t), xmax, Y(t), "#e0e8ea");
    g.fillStyle = "#526976";
    g.fillText(Math.abs(t) < 1e-12 ? "0" : Number(t.toPrecision(3)).toString(), xmin - 6, Y(t));
  }
  g.textAlign = "center";
  for (let deg of w < 550 ? [0, 45, 90, 135, 180] : [0, 30, 60, 90, 120, 150, 180]) {
    const x = xmin + ((xmax - xmin) * deg) / 180;
    line(x, top, x, top + height, deg === 90 ? "#9caeb7" : "#edf3f3");
    g.fillStyle = "#415b68";
    g.fillText((deg > 90 ? 180 - deg : deg) + "°", x, h - 11);
  }
  g.fillText("屈曲", xmin + 0.25 * (xmax - xmin), 7);
  g.fillText("伸展", xmin + 0.75 * (xmax - xmin), 7);
  if (key === "normal_upper_mm") {
    const y = Y(0.031);
    if (y >= top) {
      g.setLineDash([3, 3]);
      line(xmin, y, xmax, y, "#b0391a");
      g.setLineDash([]);
    }
  }
  chart.series.forEach((series, j) => {
    g.strokeStyle = colors[j];
    g.lineWidth = 2.1;
    g.beginPath();
    let on = false;
    g.setLineDash(j ? [6, 3] : []);
    series.forEach((t, i) => {
      if (finite(t)) {
        if (on) g.lineTo(X(i), Y(t));
        else g.moveTo(X(i), Y(t));
        on = true;
      } else on = false;
    });
    g.stroke();
    g.setLineDash([]);
  });
  line(X(pos), top, X(pos), top + height, "#59656c", 1.1);
  chart.series.forEach((v, j) => {
    if (!finite(v[pos])) return;
    g.beginPath();
    g.arc(X(pos), Y(v[pos]), j ? 3 : 5.8, 0, Math.PI * 2);
    g.fillStyle = colors[j];
    g.fill();
    g.strokeStyle = "#fff";
    g.lineWidth = 1.3;
    g.stroke();
  });
  $("angle").textContent = (pos <= db.peak ? "屈曲 " : "伸展 ") + db.angles[pos] + "°";
  $("legend").innerHTML = chart.series
    .map(
      (v, j) =>
        '<strong style="color:' +
        colors[j] +
        '">' +
        (j ? "右 ┄ " : "左 ━ ") +
        fmt(v[pos], precision) +
        " " +
        unit +
        "</strong>",
    )
    .join("");
  $("error").textContent =
    chart.peak >= 0
      ? "最大差 " +
        (chart.max && chart.max < 1e-4 ? chart.max.toExponential(2) : fmt(chart.max, precision)) +
        " " +
        unit +
        (chart.ref
          ? " （" +
            (chart.max > 0 && chart.max / chart.ref < 0.00005
              ? ((100 * chart.max) / chart.ref).toExponential(2)
              : fmt((chart.max / chart.ref) * 100, 2)) +
            "%）"
          : "") +
        (chart.miss ? "　片側のみ " + chart.miss + " 姿勢" : "")
      : "両側で比較できる値がありません";
  $("plot").onclick = (e) => {
    const x = e.clientX - $("plot").getBoundingClientRect().left;
    move(db.angles.reduce((a, _, i) => (Math.abs(X(i) - x) < Math.abs(X(a) - x) ? i : a), 0));
  };
}
function faces(which) {
  const m = selected()[which].model;
  const [native, parent, entries] = maps[which][pos],
    grouped = $("group").checked;
  const width = db.shape[2] * (grouped ? 1 : m.length),
    height = db.shape[1] * (grouped ? 1 : m.width);
  const active = new Map();
  for (const [id, a, f] of entries) {
    const slot = grouped
      ? Math.floor(id / (width * m.length * m.width)) * width + Math.floor((id % (width * m.length)) / m.length)
      : id;
    let pair = active.get(slot);
    if (!pair) {
      pair = { a: 0, f: 0 };
      active.set(slot, pair);
    }
    pair.a += a;
    pair.f += f;
  }
  const vals = [...active.values()];
  for (const p of vals) p.x = $("load").checked ? p.f * 1000 : p.f / p.a;
  return { active, width, height, rank: grouped ? parent : native, max: vals.reduce((m, v) => Math.max(m, v.x), 0) };
}
function spatial() {
  const views = [faces(0), faces(1)],
    max = Math.max(...views.map((q) => q.max));
  const r = views[1],
    isLoad = $("load").checked;
  if (follow && finite(r.rank))
    focus = [((r.rank % r.width) + 0.5) / r.width, (Math.floor(r.rank / r.width) + 0.5) / r.height];
  $("scale").innerHTML = max ? "0<i></i>" + fmt(max, 3) + (isLoad ? " mN" : " MPa") : "両条件で離隔";
  $("locate").disabled = !finite(r.rank);
  $("locate").textContent = follow ? "右の P95 面を追跡中" : "右の P95 面を追う";
  $("locate").setAttribute("aria-pressed", String(follow));
  views.forEach((q, j) => {
    const canvas = $("map" + j),
      [g, w, h] = context(canvas);
    const dx = w / q.width,
      dy = h / q.height;
    const box = (k) => [dx * (k % q.width), h - dy * (Math.floor(k / q.width) + 1), dx, dy];
    for (const [k, v] of q.active) {
      g.fillStyle = shade(v.x / max);
      g.fillRect(...box(k));
    }
    g.beginPath();
    for (let x = 1; x < q.width; x++) {
      g.moveTo(x * dx, 0);
      g.lineTo(x * dx, h);
    }
    for (let y = 1; y < q.height; y++) {
      g.moveTo(0, y * dy);
      g.lineTo(w, y * dy);
    }
    g.strokeStyle = "#365f6d32";
    g.lineWidth = 0.5;
    g.stroke();
    if (finite(q.rank)) {
      let [x, y, a, b] = box(q.rank);
      g.strokeStyle = "#2e2536";
      g.lineWidth = 3.5;
      g.strokeRect(x, y, a, b);
      g.strokeStyle = "#ffb052";
      g.lineWidth = 2;
      g.strokeRect(x, y, a, b);
    }
    const x = focus[0] * w,
      y = (1 - focus[1]) * h;
    g.beginPath();
    g.moveTo(x - 8, y);
    g.lineTo(x + 8, y);
    g.moveTo(x, y - 8);
    g.lineTo(x, y + 8);
    g.strokeStyle = "#fff";
    g.lineWidth = 3;
    g.stroke();
    g.strokeStyle = "#051419";
    g.lineWidth = 1.4;
    g.stroke();
    const row = 1 + Math.floor(focus[1] * q.height),
      col = 1 + Math.floor(focus[0] * q.width);
    const v = q.active.get((row - 1) * q.width + col - 1);
    $("probe" + j).textContent =
      "尺側から " +
      row +
      " 行、近位から " +
      col +
      " 列　" +
      (v ? fmt(v.f / v.a) + " MPa　" + fmt(1000 * v.f, 3) + " mN　" + fmt(v.a, 5) + " mm²" : "荷重なし");
    canvas.onclick = (e) => {
      const b = canvas.getBoundingClientRect(),
        bound = (t) => Math.max(0, Math.min(0.999999, t));
      focus = [bound((e.clientX - b.left) / b.width), bound(1 - (e.clientY - b.top) / b.height)];
      follow = false;
      spatial();
    };
  });
}
const check = (t) =>
  t.accepted
    ? '<span class="pass">局所の単独検査を通過</span>'
    : '<span class="rej">棄却　' + (t.violations.includes("normal_gap") ? "貫入超過" : t.violations) + "</span>";
function readings() {
  const [a, b] = selected();
  [a, b].forEach((r, j) => {
    const v = (k) => value(r, k);
    $("status" + j).innerHTML = check(r) + "<span>往復の最大貫入上界 " + fmt(r.maxGap, 5) + " mm</span>";
    $("values" + j).innerHTML = dl([
      ["面圧 P95　MPa", fmt(v("p95_MPa"))],
      ["同一区画　MPa", fmt(v("grouped_p95_MPa"))],
      ["荷重　N", fmt(v("load_N"))],
      ["接触面積　mm²", fmt(v("area_mm2"))],
      ["貫入上界　mm", fmt(v("normal_upper_mm"), 5)],
      ["最小体積比", fmt(v("minimum_J"))],
      ...(r.model.penalty
        ? []
        : [
            ["離隔側荷重　%", finite(v("loaded_open_fraction")) ? fmt(v("loaded_open_fraction") * 100, 2) : "—"],
            ["平均 |隙間|　μm", finite(v("weighted_abs_gap_mm")) ? fmt(v("weighted_abs_gap_mm") * 1000, 3) : "—"],
            ["最大節点乗数　MPa", fmt(v("lambda_max_MPa"))],
            ...("lumped" in r.model
              ? [
                  ["最小節点乗数　MPa", fmt(v("lambda_min_MPa"))],
                  ["最大積分点圧　MPa", fmt(v("peak_sample_pressure_MPa"))],
                ]
              : []),
          ]),
    ]);
  });
  const p = value(a, "p95_MPa"),
    q = value(b, "p95_MPa"),
    A = value(a, "grouped_p95_MPa"),
    B = value(b, "grouped_p95_MPa");
  $("split").innerHTML = [p, q, A, B].every(finite)
    ? dl([
        ["左　MPa", fmt(p)],
        ["右　MPa", fmt(q)],
        ["実際の差　MPa", sign(q - p)],
        ["同一区画の差　MPa", sign(B - A)],
        ["区画の細かさによる差", sign(q - p - (B - A))],
      ])
    : "<p>この姿勢で両条件に共通する接触はありません。</p>";
  rectangle(a, b);
}
function rectangle(a, b) {
  const p = a.model,
    q = b.model;
  let small = Math.min(p.width, p.length, q.width, q.length),
    large = Math.max(p.width, p.length, q.width, q.length);
  if (small === large) {
    large = small * 2;
  }
  let ids = [];
  const grid = (s, t) =>
    [
      [s, s],
      [s, t],
      [t, s],
      [t, t],
    ].map(([width, length]) => find({ ...p, width, length }));
  ids = grid(small, large);
  if (ids.includes(-1)) ids = grid(1, 2);
  $("four").hidden = ids.includes(-1);
  if ($("four").hidden) return;
  const rows = ids.map((i) => trials[i]),
    v = rows.map((t) => value(t, "p95_MPa"));
  $("caseName").textContent =
    "以下は左の骨・厚み・接触条件での比較。" +
    title(a).split("　").slice(1).join("　") +
    "　" +
    (rows.every((t) => t.accepted) ? "4 条件とも局所の単独検査を通過" : "棄却例を含む診断");
  const choices = rows.map(
    (r, i) => ["元の分割", "長手だけ", "幅だけ", "幅と長手"][i] + "　" + divided(r.model).slice(1).join(" × "),
  );
  let html = dl(v.map((x, k) => [choices[k], fmt(x) + " MPa"]));
  if (v.every(finite)) {
    const width = (v[2] - v[0] + v[3] - v[1]) / 2,
      length = v[3] - v[0] - width;
    html +=
      '<div class="part"><span>幅 <b>' +
      sign(width) +
      "</b> MPa</span><span>長手 <b>" +
      sign(length) +
      "</b> MPa</span><span>交互作用 " +
      sign(v[3] - v[2] - v[1] + v[0]) +
      "</span></div>";
  }
  $("rectangle").innerHTML =
    html +
    ids
      .slice(1)
      .map(
        (n, i) =>
          '<button type="button" data-a="' +
          ids[0] +
          '" data-b="' +
          n +
          '">元と「' +
          choices[i + 1] +
          "」を比べる</button>",
      )
      .join(" ");
}
function table() {
  const rows = trials.map((r, i) => {
    const v = (k) => value(r, k);
    return (
      '<tr class="' +
      (left === i ? "one" : right === i ? "two" : "") +
      '"><td><button data-left="' +
      i +
      '" aria-label="' +
      i +
      ' 番の条件を左に表示">左</button><button data-right="' +
      i +
      '" aria-label="' +
      i +
      ' 番の条件を右に表示">右</button></td><td>' +
      title(r) +
      "</td><td>" +
      fmt(v("p95_MPa")) +
      "</td><td>" +
      fmt(v("load_N")) +
      "</td><td>" +
      fmt(v("area_mm2")) +
      "</td><td>" +
      fmt(r.maxGap, 5) +
      "</td><td>" +
      fmt(r.minJ) +
      "</td><td>" +
      fmt(r.work * 100, 4) +
      "</td><td>" +
      r.maxError.toExponential(2) +
      "</td><td>" +
      check(r) +
      "</td></tr>"
    );
  });
  $("matrix").innerHTML =
    "<table><thead><tr>" +
    [
      "表示",
      "層数 × 幅 × 長手　接触・骨形状",
      "P95 MPa",
      "荷重 N",
      "面積 mm²",
      "貫入 mm",
      "最小 J",
      "仕事誤差 %",
      "残差 N",
      "局所の検査",
    ]
      .map((x) => "<th>" + x + "</th>")
      .join("") +
    "</tr></thead><tbody>" +
    rows.join("") +
    "</tbody></table>";
}
function move(i) {
  if (!chart || !maps) return;
  pos = Math.max(0, Math.min(db.angles.length - 1, i));
  $("step").value = pos;
  $("step").setAttribute("aria-valuetext", (pos > db.peak ? "伸展" : "屈曲") + db.angles[pos] + " 度");
  $("mirror").textContent = pos > db.peak ? "同じ角度の往路" : "同じ角度の復路";
  $("mirror").disabled = pos === db.peak;
  $("prev").disabled = pos === 0;
  $("next").disabled = pos === db.angles.length - 1;
  plot();
  spatial();
  readings();
  table();
}
function failed(e) {
  $("loading").hidden = false;
  $("loading").textContent = "記録を展開できませんでした。" + e.message;
  console.error(e);
}
async function change(a, b, jump = false) {
  const request = ++id;
  $("main").setAttribute("aria-busy", "true");
  try {
    const result = await Promise.all([load(a), load(b)]);
    if (request !== id) return;
    maps = result;
    left = a;
    right = b;
    $("main").hidden = false;
    $("loading").hidden = true;
    $("sel0").value = a;
    $("sel1").value = b;
    const k = presets.findIndex((s) => s.left === a && s.right === b);
    $("preset").value = k >= 0 ? k : "custom";
    for (const opt of $("metric").options) opt.disabled = !selected().every((r) => opt.value in r.values);
    if ($("metric").selectedOptions[0].disabled) $("metric").value = "p95_MPa";
    chart = compare();
    $("peak").disabled = chart.peak < 0;
    if (jump) follow = true;
    move(jump && chart.peak >= 0 ? chart.peak : pos);
    $("main").setAttribute("aria-busy", "false");
  } catch (e) {
    failed(e);
  }
}
async function init() {
  db = await unpack("packed");
  trials = db.trials;
  pos = db.peak;
  $("source").textContent =
    "親の試験 " +
    db.source.parent +
    "。格子は厚み " +
    db.shape[0] +
    " 層、幅 " +
    db.shape[1] +
    " 分割、長手 " +
    db.shape[2] +
    " 分割から開始。両端の運動の出典（XPLT の SHA-256） " +
    db.source.xplt_sha256 +
    "。";
  $("scope").textContent =
    "全 " +
    trials.length +
    " 条件。面圧・荷重・面積は今の姿勢、貫入と残差は全履歴の最大値、J は全履歴の最小値です。左右のボタンで比較条件を切り替えます。";
  $("step").max = db.angles.length - 1;
  $("metric").innerHTML = Object.entries(keys)
    .map(([k, [n, u]]) => option(k, n + "　" + u))
    .join("");
  const options = trials.map((r, k) => option(k, title(r, true))).join("");
  $("views").innerHTML = ["左", "右"]
    .map(
      (s, j) =>
        '<section class="panel card"><label>' +
        s +
        'の条件<select id="sel' +
        j +
        '">' +
        options +
        '</select></label><div class="small" id="status' +
        j +
        '"></div><div class="scale"><span>近位</span>橈側<span>遠位</span></div><canvas id="map' +
        j +
        '" aria-label="' +
        s +
        'の条件の接触圧と荷重"></canvas><div class="readout" id="probe' +
        j +
        '"></div><div id="values' +
        j +
        '"></div></section>',
    )
    .join("");
  setupPairs();
  $("prev").onclick = () => move(pos - 1);
  $("next").onclick = () => move(pos + 1);
  $("step").oninput = () => move(Number($("step").value));
  $("mirror").onclick = () => move(db.angles.findIndex((a, i) => i !== pos && db.angles[pos] === a));
  $("locate").onclick = () => {
    follow = true;
    spatial();
  };
  $("group").onchange = $("load").onchange = spatial;
  $("peak").onclick = () => {
    follow = true;
    move(chart.peak);
  };
  $("metric").onchange = () => {
    chart = compare();
    $("peak").disabled = chart.peak < 0;
    plot();
  };
  $("preset").onchange = () => {
    const c = presets[Number($("preset").value)];
    change(c.left, c.right, true);
  };
  $("sel0").onchange = $("sel1").onchange = () => change(Number($("sel0").value), Number($("sel1").value));
  $("rectangle").onclick = (e) => {
    const d = e.target.dataset;
    if ("a" in d) change(+d.a, +d.b);
  };
  $("matrix").onclick = (e) => {
    const d = e.target.dataset;
    if ("left" in d || "right" in d) change(Number(d.left ?? left), Number(d.right ?? right));
  };
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "BUTTON", "SELECT"].includes(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      move(pos + (e.key === "ArrowLeft" ? -1 : 1));
    }
  });
  window.addEventListener("resize", () => {
    if (chart) {
      plot();
      spatial();
    }
  });
  await change(presets[0].left, presets[0].right, true);
}
init().catch(failed);
