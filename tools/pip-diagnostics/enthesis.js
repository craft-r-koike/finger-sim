"use strict";
const $ = (id) => document.getElementById(id);
const payload = JSON.parse($("payload").textContent);
$("payload").remove();
const profiles = {
  uniform: "均一",
  soft_rim: "遠位へ線形に増加",
  proximal: "近位 1/4 を軟化",
};
const gradients = {
  constant: "一定",
  bone: "骨側が硬い",
  tendon: "腱側が硬い",
};
const key = (r) =>
  r.profile + "-" + r.grade +
  (payload.recess ? "-" + r.recess : "") +
  (payload.compression ? "-" + r.compression : "") +
  (payload.distortion ? "-" + r.distortion : "");
const text = (r) => {
  const wall = payload.recess ? "後退 " + (100*r.recess) + "%" : "";
  if (payload.distortion) return "圧縮指数 " + r.compression + " ／ 等容係数 " + r.distortion;
  if (payload.compression) return "圧縮指数 " + r.compression + " ／ " + wall;
  return (wall ? wall + "　" : "") + profiles[r.profile] + " ／ " + gradients[r.grade];
};
const grid = (r) => r.layers + "・" + r.support;
const name = (r) => text(r) + "　" + r.layers + " 層・" + r.support + " 層";
const letters = ["A", "B"],
  colors = ["#006a64", "#a44429"];
const options = [
  [
    "support_full_lower_J",
    "支持層の最小 J（全域）",
    "",
    1,
    "支持層の各要素の内部、辺、隅を含みます。最小値が小さいほど、局所の体積が強く減っています。",
    "bond_min_lower_J",
  ],
  [
    "support_min_J",
    "支持層の最小 J（積分点）",
    "",
    1,
    "立体要素あたり 8 点で評価しました。点の間の圧縮を見逃す場合があります。",
  ],
  [
    "rim_max_shear_MPa",
    "付着縁の最大せん断応力",
    "MPa",
    1,
    "中央索の停止縁のすぐ近位 1 列の全積分点から、線維軸に対するせん断応力の最大値を求めました。",
  ],
  [
    "rim_full_lower_J",
    "付着縁の最小 J（全域）",
    "",
    1,
    "中央索の停止縁のすぐ近位 1 列について、要素内の最小体積比を推定しました。",
  ],
  [
    "rim_max_axial_MPa",
    "付着縁の最大軸応力",
    "MPa",
    1,
    "付着縁のすぐ近位 1 列で線維方向の応力の最大値を取っています。",
  ],
  [
    "central_full_lower_J",
    "中央索の最小 J（全域）",
    "",
    1,
    "付着域とその近位 5.11875 mm を合わせた中央索の最小体積比です。",
  ],
  [
    "support_max_shear_MPa",
    "支持層の最大せん断応力",
    "MPa",
    1,
    "支持層には線維を入れていません。長手方向を断面の基準軸に使いました。",
  ],
  [
    "support_max_W_MPa",
    "支持層の最大エネルギー密度",
    "MPa",
    1,
    "基準体積あたりのひずみエネルギー密度の最大値です。",
  ],
  [
    "support_whole_energy_N_mm",
    "支持層のひずみエネルギー",
    "N·mm",
    1,
    "全要素の基準体積で積分した値です。",
    "support_energy_N_mm",
  ],
  [
    "trace_rms_MPa",
    "接合面の面力差の実効値",
    "MPa",
    1,
    "中央索と支持層の側で別々に求めた面力の差の二乗を、現在面積で平均して平方根を取った値です。接合面での応力の連続性を調べる補助量です。",
  ],
  [
    "p2_tail_load_N",
    "中節骨への法線荷重",
    "mN",
    1000,
    "付着域とその近位 5.11875 mm に限った法線荷重の和です。背側組織全体の合力や接触開始角とは区別します。",
    "p2_load_N",
  ],
  [
    "p2_tail_area_mm2",
    "中節骨との接触面積",
    "mm²",
    1,
    "中央索の局所領域で接触した部分だけを現在面積で集計しました。",
    "p2_area_mm2",
  ],
  [
    "p2_tail_p95_MPa",
    "中節骨との面圧 P95",
    "MPa",
    1,
    "同じ局所領域で主面ごとの面圧を接触面積で重み付けしました。離隔した姿勢は未定義のため線を結びません。",
    "p2_p95_MPa",
  ],
  [
    "tendon_force_x_N",
    "付着面の長手方向合力",
    "N",
    1,
    "共有節点の中央索の内力から外側の接触力を引いた値です。",
    "site_force_x_N",
  ],
  [
    "tendon_moment_y_N_mm",
    "付着面の曲げモーメント",
    "N·mm",
    1,
    "付着面の近位縁を通る橈尺軸の周りで評価します。",
    "site_moment_y_N_mm",
  ],
  [
    "max_mount_motion_mm",
    "共有面の最大移動量",
    "µm",
    1000,
    "中節骨座標で付着面の節点の移動量の最大値を測りました。",
  ],
];
const maps = [
  [
    "積分点の最小 J",
    "J",
    1,
    "各区画で厚さ方向の全積分点から最小の体積比を表示します。要素の隅まで含む最小値は上の断面で確認できます。",
  ],
  [
    "最大せん断応力",
    "MPa",
    1,
    "区画内の全積分点で、支持層の長手方向に対するせん断応力が最大の点を選びました。",
  ],
  [
    "面力差の二乗の寄与",
    "%",
    100,
    "接合面全体の面力差の二乗積分のうち、この区画が占める割合です。区画ごとの値の合計が 100% になります。",
  ],
  [
    "中節骨との面圧",
    "MPa",
    1,
    "各主面の法線荷重を、その面で接触している現在面積で割りました。",
  ],
  ["中節骨への法線荷重", "mN", 1000, "各主面で積分した法線荷重です。"],
  [
    "中節骨との接触面積",
    "µm²",
    1e6,
    "各主面で接触している部分の現在面積です。",
  ],
];
const perFace = (d, k) => (k === 3 ? d[2] / d[1] : k === 4 ? d[2] : d[1]);
const entries = payload.entries,
  angles = entries[0].angles;
const turn = angles.indexOf(90),
  end = angles.length - 1;
let current = [],
  revision = 0,
  playing = null,
  mapBox = [],
  curveBox = null,
  cell = [0, 0],
  contactCell = null,
  scales = {};
const pose = (i) => (i <= turn ? "屈曲 " : "伸展 ") + angles[i] + "°";
const fmt = (v, n = 4) =>
  v == null ? "—" : v.toFixed(n).replace(/^-0\.0+$/, (s) => s.slice(1));
const signed = (v, n = 5) => (v >= 0 ? "+" : "") + fmt(v, n);
const opt = (s, v, t) => s.add(new Option(t, v));
function grids(i, choice) {
  const picker = $("grid" + i),
    prior = choice || picker.value;
  const found = entries
    .filter((r) => key(r) === $("material" + i).value)
    .sort((a, b) => a.layers - b.layers || a.support - b.support);
  picker.replaceChildren();
  for (const r of found)
    opt(picker, grid(r), r.layers + " 層・" + r.support + " 層");
  if (found.some((r) => grid(r) === prior)) picker.value = prior;
}
function delta(buf, start, count, size, signed) {
  const a = signed
    ? new Int16Array(buf, start, count * size)
    : new Uint16Array(buf, start, count * size);
  for (let j = size; j < a.length; j++) a[j] += a[j - size];
  return a;
}
async function decode(entry) {
  if (entry.binary) return entry;
  const zipped = Uint8Array.from(atob(entry.compressed), (c) =>
    c.charCodeAt(0),
  );
  const raw = await new Response(
    new Blob([zipped]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();
  if (raw.byteLength !== entry.decoded)
    throw new Error("保存した節点データの長さが一致しません");
  const n = angles.length,
    s = entry.xz;
  if (s !== 26 * (13 * (entry.layers + 1) + 9 * (entry.support + 1)))
    throw new Error("格子の形状が一致しません");
  const X = new Float32Array(raw, 0, s),
    u = delta(raw, 4 * s, n, s, true),
    field = delta(raw, (4 + 2 * n) * s, n, 288, false);
  const stats = [
    [Infinity, -Infinity],
    [Infinity, -Infinity],
    [Infinity, -Infinity],
  ];
  for (let i = 0; i < n; i++)
    for (let j = 0; j < 288; j++) {
      const b = stats[Math.floor(j / 96)],
        a = field[288 * i + j] * payload.field;
      b[0] = Math.min(b[0], a);
      b[1] = Math.max(b[1], a);
    }
  for (let k = 3; k < maps.length; k++) {
    let peak = 0;
    for (const row of entry.load)
      for (const face of row) peak = Math.max(peak, perFace(face, k));
    stats.push([0, peak]);
  }
  entry.binary = { X, u, field, stats };
  return entry;
}
function setup(c) {
  const w = c.clientWidth,
    h = c.clientHeight,
    scale = Math.min(devicePixelRatio || 1, 3);
  if (c.width !== Math.round(w * scale) || c.height !== Math.round(h * scale)) {
    c.width = Math.round(w * scale);
    c.height = Math.round(h * scale);
  }
  const g = c.getContext("2d");
  g.setTransform(scale, 0, 0, scale, 0, 0);
  g.clearRect(0, 0, w, h);
  g.lineJoin = "round";
  g.lineCap = "round";
  g.font = "12px -apple-system,BlinkMacSystemFont,'Hiragino Sans',sans-serif";
  g.fillStyle = "#47606d";
  g.textBaseline = "middle";
  return [g, w, h];
}
function path(g, pts, stroke, width = 1, fill = null) {
  g.beginPath();
  pts.forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
  if (fill) {
    g.closePath();
    g.fillStyle = fill;
    g.fill();
  }
  if (stroke) {
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.stroke();
  }
}
function label(g, t, x, y, align = "left", color = "#506876") {
  g.fillStyle = color;
  g.textAlign = align;
  g.fillText(t, x, y);
}
function node(r, i, band, k, y, x) {
  const offset = band ? (r.layers + 1) * 13 * 13 : 0;
  const j = 2 * (offset + (k * 13 + y) * (band ? 9 : 13) + x);
  const { X, u } = r.binary;
  return [0, 1].map(
    (a) => X[j + a] + (i < 0 ? 0 : u[i * r.xz + j + a] * payload.position),
  );
}
function bounds(i, y) {
  let a = [],
    b = [];
  for (const r of current)
    for (const f of [i, -1])
      for (const band of [0, 1]) {
        const count = band ? r.support : r.layers;
        for (const k of [0, count])
          for (let x = 0; x < (band ? 9 : 13); x++) {
            const p = node(r, f, band, k, y, x);
            a.push(p[0]);
            b.push(p[1]);
          }
      }
  if ($("zoom").checked) {
    const focus = current.map((r) => node(r, i, 1, r.support, y, 0));
    return [
      (focus[0][0] + focus[1][0]) / 2,
      (focus[0][1] + focus[1][1]) / 2,
      0.75,
      0.4,
    ];
  }
  return [
    (Math.max(...a) + Math.min(...a)) / 2,
    (Math.max(...b) + Math.min(...b)) / 2,
    Math.max(...a) - Math.min(...a),
    Math.max(...b) - Math.min(...b),
  ];
}
function section(r, j, t, y, box) {
  const [g, w, h] = setup($("section" + j));
  const [cx, cz, dx, dz] = box;
  const factor = Math.min((w - 28) / dx, (h - 42) / dz);
  const project = ([x, z]) => [
    w / 2 + (x - cx) * factor,
    h / 2 + (cz - z) * factor,
  ];
  const get = (band, k, x, i = t) => project(node(r, i, band, k, y, x));
  for (const band of [0, 1]) {
    const m = band ? r.support : r.layers,
      n = band ? 8 : 12;
    const z = band ? "#ae651e" : "#336e84";
    for (let k = 0; k < m; k++)
      for (let x = 0; x < n; x++) {
        const pts = [
          [k, x],
          [k, x + 1],
          [k + 1, x + 1],
          [k + 1, x],
        ].map(([l, s]) => get(band, l, s));
        path(g, pts, z, 0.55, band ? "#f9d4ad" : "#d3e9ee");
      }
    const seq = Array.from({ length: n + 1 }, (_, l) => l);
    for (const k of [0, m])
      path(
        g,
        seq.map((x) => get(band, k, x)),
        band && !k ? "#475a67" : z,
        band && !k ? 2.6 : 1,
      );
    const border = [
      ...seq.map((x) => get(band, 0, x, -1)),
      ...seq.reverse().map((x) => get(band, m, x, -1)),
      get(band, 0, 0, -1),
    ];
    g.setLineDash([4, 3]);
    path(g, border, "#687c86", 1);
    g.setLineDash([]);
  }
  const q = r.values,
    where = Math.round(q.support_full_across[t] * 12);
  if (y === where) {
    const l = q.support_full_depth[t] * r.support,
      s = q.support_full_from_rim[t] * 8;
    const a = Math.min(r.support - 1, Math.floor(l)),
      b = Math.min(7, Math.floor(s));
    const u = l - a,
      v = s - b;
    const points = [
      get(1, a, b),
      get(1, a + 1, b),
      get(1, a, b + 1),
      get(1, a + 1, b + 1),
    ];
    const [x, z] = [0, 1].map((h) =>
      points.reduce(
        (acc, p, i) => acc + p[h] * [1 - u, u][i % 2] * [1 - v, v][i >> 1],
        0,
      ),
    );
    path(
      g,
      [
        [x, z - 5],
        [x + 5, z],
        [x, z + 5],
        [x - 5, z],
      ],
      "#fff",
      1.1,
      "#982a16",
    );
  }
  const L = $("zoom").checked ? 0.1 : 0.5,
    x = 15,
    z = h - 16;
  path(
    g,
    [
      [x, z - 4],
      [x, z],
      [x + L * factor, z],
      [x + L * factor, z - 4],
    ],
    "#234654",
    1.4,
  );
  label(g, L + " mm", x + L * factor + 6, z - 2);
  label(g, "最小 J の列  " + where + " / 12", w - 10, 13, "right", "#7d361d");
}
function values(r, j, i) {
  const x = r.values;
  $("values" + j).innerHTML = [
    ["中央索のせん断", x.rim_max_shear_MPa[i], "MPa"],
    ["支持層の最小 J", x.support_full_lower_J[i], ""],
    ["積分点の最小 J", x.support_min_J[i], ""],
    ["面力差の実効値", x.trace_rms_MPa[i], "MPa"],
    ["中節骨の荷重", 1000 * x.p2_tail_load_N[i], "mN"],
    ["中節骨の面圧 P95", x.p2_tail_p95_MPa[i], "MPa"],
  ]
    .map(
      ([n, v, u]) =>
        "<span>" +
        n +
        "<strong>" +
        fmt(v) +
        "<small>" +
        (v == null ? "" : u) +
        "</small></strong></span>",
    )
    .join("");
}
const palette = [
  [222, 243, 242],
  [120, 192, 190],
  [25, 127, 131],
  [29, 64, 102],
];
function color(a) {
  const t = Math.max(0, Math.min(3, a * 3)),
    k = Math.min(2, Math.floor(t));
  return (
    "rgb(" +
    palette[k]
      .map((v, i) => Math.round(v + (t - k) * (palette[k + 1][i] - v)))
      .join(",") +
    ")"
  );
}
function map(r, j, t, y) {
  const [g, w, h] = setup($("map" + j)),
    k = Number($("map").value);
  const [, unit, m] = maps[k],
    contact = k >= 3,
    cols = contact ? 32 : 8,
    size = Math.min(32, (w - (contact ? 64 : 84)) / cols);
  const height = (h - 46) / 12,
    left = (w - size * cols) / 2,
    top = 21;
  const values = r.binary.field,
    a = scales.lo,
    b = scales.hi;
  mapBox[j] = { size, height, left, top, cols };
  const faces = r.load[t],
    find = (u, v) => faces.find((row) => row[0] === v * cols + u);
  const rank = r.values.p2_tail_face[t];
  const button = $("rank" + j);
  button.hidden = !contact;
  button.disabled = rank == null;
  button.textContent = rank == null ? "接触なし" : "P95 面 " + rank + " を選択";
  const sample = (u, v) => {
    if (!contact)
      return values[288 * t + 96 * k + 8 * v + u] * payload.field * m;
    const row = find(u, v);
    return row ? perFace(row, k) * m : null;
  };
  for (let v = 0; v < 12; v++)
    for (let u = 0; u < cols; u++) {
      const x = left + u * size,
        z = top + (11 - v) * height;
      const value = sample(u, v),
        power = (value - a) / (b - a);
      const c = color(k === 0 ? 1 - power : power);
      g.fillStyle = value == null ? (u >= 24 ? "#d5dce3" : "#f0f3f5") : c;
      g.fillRect(x, z, size - 0.8, height - 0.8);
    }
  const z = top + (12 - y) * height;
  path(
    g,
    [
      [left - 5, z],
      [left + size * cols + 5, z],
    ],
    "#fff",
    3.3,
  );
  path(
    g,
    [
      [left - 5, z],
      [left + size * cols + 5, z],
    ],
    "#a64520",
    1.7,
  );
  label(g, "橈側", left + (size * cols) / 2, 10, "center");
  label(g, "尺側", left + (size * cols) / 2, h - 11, "center");
  label(g, "近位", left - 8, h / 2, "right");
  label(g, "遠位", left + cols * size + 8, h / 2);
  if (contact) {
    label(g, "支持層", left + size * 28, h - 11, "center");
    path(
      g,
      [
        [left + size * 24, top],
        [left + size * 24, top + height * 12],
      ],
      "#657686",
      1.2,
    );
    if (rank != null) {
      const x = left + size * ((rank - 1) % cols),
        yy = top + height * (11 - Math.floor((rank - 1) / cols));
      g.strokeStyle = "#d6670a";
      g.lineWidth = 2.4;
      g.strokeRect(x - 1.3, yy - 1.3, size + 2, height + 2);
    }
    if (!contactCell) {
      $("cell" + j).textContent =
        rank == null
          ? "中節骨との接触なし"
          : faces.length +
            " 面で接触　P95 面 " +
            rank +
            "　" +
            fmt(r.values.p2_tail_p95_MPa[t]) +
            " MPa";
      return;
    }
  }
  const [u, v] = contact ? contactCell : cell;
  g.strokeStyle = "white";
  g.lineWidth = 2.5;
  g.strokeRect(
    left + size * u + 1,
    top + (11 - v) * height + 1,
    size - 2.6,
    height - 2.6,
  );
  g.strokeStyle = "#132c3b";
  g.lineWidth = 1;
  g.strokeRect(
    left + size * u,
    top + (11 - v) * height,
    size - 0.5,
    height - 0.5,
  );
  if (contact) {
    const q = find(u, v);
    $("cell" + j).textContent =
      "面 " +
      (v * cols + u + 1) +
      "　" +
      (q
        ? fmt(q[2] / q[1]) +
          " MPa　" +
          (q[2] * 1e3).toPrecision(4) +
          " mN　" +
          (q[1] * 1e6).toPrecision(4) +
          " µm²"
        : u >= 24
          ? "支持層と共有"
          : "接触なし");
    return;
  }
  $("cell" + j).textContent =
    "近位から " +
    (u + 1) +
    " 列、尺側から " +
    (v + 1) +
    " 行　" +
    fmt(sample(u, v), k === 2 ? 2 : 4) +
    (unit === "J" ? "" : " " + unit);
}
function scaleMap() {
  const k = Number($("map").value),
    [, unit, m, note] = maps[k];
  const q = current.map((r) => r.binary.stats[k]);
  const lo =
    k === 0 ? Math.floor(Math.min(...q.map((a) => a[0])) * 10) / 10 : 0;
  const hi = Math.max(
    lo + 0.1,
    Math.ceil(Math.max(...q.map((a) => a[1])) * m * 10) / 10,
  );
  scales = { lo, hi };
  const stops = palette.map((a) => "rgb(" + a.join(",") + ")");
  $("spectrum").style.background =
    "linear-gradient(to right," +
    (k === 0 ? stops.reverse() : stops).join(",") +
    ")";
  $("lo").textContent = fmt(lo, 1);
  $("hi").textContent = fmt(hi, 1) + " " + (unit === "J" ? "" : unit);
  $("mapHeading").textContent =
    k >= 3 ? "中央索と中節骨の接触" : "付着面の分布";
  if (k >= 3) {
    $("aboutMap").textContent =
      note +
      " 中央索の近位 5.11875 mm と付着部を 32 列 × 12 行で示します。橙枠はこの範囲の P95 面、右 8 列の灰色は支持層との共有面です。薄い灰色は非接触です。色の範囲は両条件の全往復で共通です。面を選ぶと両条件を同じ面番号で照合できます。";
    return;
  }
  $("aboutMap").textContent =
    note +
    " 8 列 × 12 行の同じ材料区画で示し、色の範囲は A・B の往復を通じて共通です。赤線は上の断面を通る節点列です。マスを選ぶと、その近傍の断面を表示します。";
}
function chart(t) {
  const [g, w, h] = setup($("curve")),
    [id, title, unit, m, note] = options[Number($("metric").value)];
  const data = current.map((r) =>
    r.values[id].map((v) => (v == null ? null : v * m)),
  );
  const all = data.flat().filter((v) => v != null);
  const max = Math.max(...all),
    min = Math.min(...all),
    l = 62,
    b = h - 29,
    u = 13,
    range = w - l - 17;
  const tick = (i) => l + (range * i) / end;
  curveBox = { l, range };
  $("live").innerHTML =
    data
      .map(
        (row, i) =>
          '<strong class="' +
          (i ? "b" : "a") +
          '">' +
          letters[i] +
          "　" +
          fmt(row[t], 5) +
          (row[t] == null ? "" : " " + unit) +
          "</strong>",
      )
      .join("") +
    (data[0][t] != null && data[1][t] != null
      ? "<span>B − A　" +
        signed(data[1][t] - data[0][t]) +
        " " +
        unit +
        "</span>"
      : "");
  $("aboutMetric").textContent = note + " 曲線上で姿勢を選択できます。";
  if (!all.length) {
    label(g, "選択した両条件で接触なし", w / 2, h / 2, "center");
    return;
  }
  const pad = Math.max((max - min) * 0.08, 0.00001),
    low = min - pad,
    high = max + pad;
  const at = (v) => b - ((v - low) / (high - low)) * (b - u);
  for (let i = 0; i <= 4; i++) {
    const v = low + ((high - low) * i) / 4,
      y = at(v);
    path(
      g,
      [
        [l, y],
        [w - 14, y],
      ],
      "#dce5e8",
    );
    label(
      g,
      fmt(v, high - low < 0.01 ? 5 : high - low < 0.1 ? 4 : 3),
      l - 8,
      y,
      "right",
    );
  }
  const ids = [0, angles.indexOf(45), turn, angles.lastIndexOf(45), end];
  ids.forEach((s, i) => {
    if (w < 435 && i % 2) return;
    const x = tick(s);
    path(
      g,
      [
        [x, u],
        [x, b],
      ],
      "#d5dfe2",
    );
    label(
      g,
      pose(s),
      x,
      h - 11,
      i === 0 ? "left" : i === 4 ? "right" : "center",
    );
  });
  path(
    g,
    [
      [tick(t), u],
      [tick(t), b],
    ],
    "#7e929b",
    1.4,
  );
  data.forEach((row, j) => {
    let pts = [];
    const emit = () => {
      if (pts.length === 1) {
        g.fillStyle = colors[j];
        g.beginPath();
        g.arc(...pts[0], 2, 0, 2 * Math.PI);
        g.fill();
      } else if (pts.length) path(g, pts, colors[j], 2.1);
      pts = [];
    };
    if (j) g.setLineDash([6, 3]);
    row.forEach((v, i) => (v === null ? emit() : pts.push([tick(i), at(v)])));
    emit();
    g.setLineDash([]);
    if (row[t] != null) {
      g.beginPath();
      g.arc(tick(t), at(row[t]), 4.4, 0, 2 * Math.PI);
      g.fillStyle = colors[j];
      g.fill();
      g.lineWidth = 1.25;
      g.strokeStyle = "#fff";
      g.stroke();
    }
  });
}

function rows() {
  const [a, b] = current;
  const changes = [];
  if (a.recess !== b.recess) changes.push("近位壁の後退量");
  if (a.distortion !== b.distortion) changes.push("支持層の等容係数");
  if (a.compression !== b.compression) changes.push("支持層の圧縮指数");
  if (a.profile !== b.profile) changes.push("長手方向の弾性率分布");
  if (a.grade !== b.grade) changes.push("厚さ方向の弾性率分布");
  if (a.layers !== b.layers) changes.push("中央索の層数");
  if (a.support !== b.support) changes.push("支持層の層数");
  $("comparison").textContent = changes.length
    ? "変更した条件　" +
      changes.join("、") +
      (changes.length > 1 ? "　複数の差を含む比較です。" : "")
    : "同じ条件を選択しています。";
  const available = payload.exchanges.filter(
    (r) =>
      Number(r.layers) === a.layers &&
      Number(r.support) === a.support &&
      grid(a) === grid(b),
  );
  $("cross").replaceChildren();
  for (const [id, label, unit, m, , metric] of options) {
    let sign = 1;
    const k = metric || id;
    const find = (x, y) =>
      available.find(
        (r) =>
          (!payload.recess || (+r.before_recess === x.recess && +r.after_recess === y.recess)) &&
          (!payload.distortion || (+r.before_distortion === x.distortion && +r.after_distortion === y.distortion)) &&
          (!payload.compression ||
            (+r.before_compression === x.compression && +r.after_compression === y.compression)) &&
          r.before_profile === x.profile &&
          r.before_grade === x.grade &&
          r.after_profile === y.profile &&
          r.after_grade === y.grade &&
          r.metric === k,
      );
    let r = find(a, b);
    if (!r) {
      r = find(b, a);
      sign = -1;
    }
    if (!r) continue;
    const tr = document.createElement("tr");
    for (const value of [
      label + (unit ? " (" + unit + ")" : ""),
      ...["change", "local", "motion", "reproduction"].map((n) =>
        signed(Number(r[n]) * m * sign, 6),
      ),
    ]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tr.append(cell);
    }
    $("cross").append(tr);
  }
  $("explanation").hidden = !$("cross").childElementCount;
  $("quality").replaceChildren();
  current.forEach((r, i) => {
    $("name" + i).textContent = letters[i] + "　" + name(r);
    const box = document.createElement("article"),
      link = payload.controls.find((v) => v.parent === r.id);
    box.className = i ? "b" : "a";
    const qa = link
      ? "局所往復 " +
        (link.accepted === "True" ? "照合済み" : "棄却") +
        "　最大節点差 " +
        Number(link.max_coincident_motion_mm).toExponential(2) +
        " mm"
      : "局所往復の照合表は未収録";
    const segments = [
      "条件 " +
        letters[i] +
        "　全 " +
        r.poses +
        " 状態、指定 " +
        r.prescribed +
        " 状態",
      "支持層の弾性率（積分点） " +
        fmt(r.E_min, 3) +
        " ～ " +
        fmt(r.E_max, 3) +
        " MPa",
      "力の残差 " +
        r.max_force_error_N.toExponential(2) +
        " N　仕事の誤差率 " +
        fmt(100 * r.max_work_error_ratio, 4) +
        "%",
      qa,
      r.id,
      "XPLT　" + r.xplt,
    ];
    segments.forEach((s, l) => {
      const v = document.createElement(l >= 4 ? "code" : "div");
      v.textContent = s;
      box.append(v);
      if (l === 4) box.append(document.createElement("br"));
    });
    $("quality").append(box);
  });
}
function draw() {
  if (current.length !== 2 || $("contents").hidden) return;
  const t = Number($("frame").value),
    y = Number($("slice").value),
    box = bounds(t, y);
  $("pose").textContent = pose(t);
  $("plane").textContent = y + " / 12";
  $("prev").disabled = t === 0;
  $("next").disabled = t === end;
  current.forEach((r, j) => {
    section(r, j, t, y, box);
    values(r, j, t);
    map(r, j, t, y);
  });
  chart(t);
}
function stop() {
  clearInterval(playing);
  playing = null;
  $("play").textContent = "再生";
}
function move(t) {
  stop();
  $("frame").value = t;
  draw();
}
function fail(e) {
  $("loading").hidden = false;
  $("loading").textContent = "比較データを表示できません。" + e.message;
  $("contents").hidden = true;
  console.error(e);
}
async function choose() {
  stop();
  const request = ++revision;
  const records = await Promise.all(
    [0, 1].map((i) =>
      decode(
        entries.find(
          (r) =>
            key(r) === $("material" + i).value &&
            grid(r) === $("grid" + i).value,
        ),
      ),
    ),
  );
  if (request !== revision) return;
  current = records;
  $("contents").hidden = false;
  $("loading").hidden = true;
  rows();
  scaleMap();
  draw();
}
function init() {
  const known = new Map(entries.map((r) => [key(r), text(r)]));
  ["support", "central"].forEach((_, i) => {
    const mat = $("material" + i);
    for (const [v, label] of known) opt(mat, v, label);
    const preferred = payload.distortion
      ? "proximal-bone-0.25-2-" + (i ? "1" : "0")
      : payload.compression
      ? "proximal-bone-0.25-" + (i ? "2" : "0")
      : payload.recess
        ? (i ? "proximal-bone-0.25" : "proximal-bone-0")
        : (i ? "proximal-bone" : "uniform-constant");
    mat.value = known.has(preferred)
      ? preferred
      : [...known.keys()][i ? known.size - 1 : 0];
    grids(i, "2・4");
    mat.onchange = () => {
      grids(i);
      choose().catch(fail);
    };
    $("grid" + i).onchange = () => choose().catch(fail);
    $("worst" + i).onclick = () => {
      stop();
      const v = Number($("frame").value),
        r = current[i].values;
      $("slice").value = Math.round(12 * r.support_full_across[v]);
      draw();
    };
    $("rank" + i).onclick = () => {
      const id = current[i].values.p2_tail_face[Number($("frame").value)];
      if (id == null) return;
      stop();
      const v = Math.floor((id - 1) / 32);
      contactCell = [(id - 1) % 32, v];
      $("slice").value = v >= 6 ? v + 1 : v;
      draw();
    };
    $("map" + i).onpointerdown = (e) => {
      const { left, top, size, height, cols } = mapBox[i];
      const u = Math.floor((e.offsetX - left) / size),
        v = 11 - Math.floor((e.offsetY - top) / height);
      if (u < 0 || u >= cols || v < 0 || v >= 12) return;
      stop();
      if (cols === 32) contactCell = [u, v];
      else cell = [u, v];
      $("slice").value = v >= 6 ? v + 1 : v;
      draw();
    };
  });
  maps.forEach(([n], k) => opt($("map"), k, n));
  options.forEach(([, n], k) => opt($("metric"), k, n));
  $("frame").max = end;
  $("frame").value = turn;
  $("map").onchange = () => {
    scaleMap();
    draw();
  };
  $("metric").onchange = draw;
  $("slice").oninput = draw;
  $("zoom").onchange = draw;
  $("frame").oninput = () => move($("frame").value);
  $("first").onclick = () => move(0);
  $("turn").onclick = () => move(turn);
  $("last").onclick = () => move(end);
  $("next").onclick = () => move(Number($("frame").value) + 1);
  $("prev").onclick = () => move(Number($("frame").value) - 1);
  $("play").onclick = () => {
    if (playing) {
      stop();
      return;
    }
    if (Number($("frame").value) === end) $("frame").value = 0;
    $("play").textContent = "停止";
    playing = setInterval(() => {
      $("frame").value = Number($("frame").value) + 1;
      draw();
      if (Number($("frame").value) === end) stop();
    }, 115);
  };
  $("curve").onpointerdown = (e) => {
    if (curveBox)
      move(Math.round(((e.offsetX - curveBox.l) / curveBox.range) * end));
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
  });
  window.addEventListener("resize", () => requestAnimationFrame(draw));
  choose().catch(fail);
}
init();
