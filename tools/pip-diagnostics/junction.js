"use strict";
// 端面変位と支持の両方を入れ替える試験。全体モデルから時間だけを共有する。
const junctionPlot = (() => {
  let readings;
  const obs = [
    ["rim_max_shear_MPa", "停止縁のせん断応力の最大値", "MPa"],
    ["rim_min_J", "停止縁の最小 J（積分点）", ""],
    ["rim_max_axial_MPa", "停止縁の最大引張応力", "MPa"],
    ["rim_mean_axial_MPa", "停止縁の平均軸応力", "MPa"],
    ["near_mean_axial_MPa", "近位 4 列相当の平均軸応力", "MPa"],
    ["site_force_x_N", "付着面の Fx", "N"],
    ["site_force_z_N", "付着面の Fz", "N"],
    ["site_moment_y_N_mm", "付着面の My", "N·mm"],
    ["site_rim_z_N", "近位端の 1 列 Fz", "N"],
    ["site_quarter_z_N", "近位 1/4 の仮想変位 Fz", "N"],
    ["cut_work_N_mm", "切断面の累積仕事", "N·mm"],
  ];
  const prof = { uniform: "一様", soft_rim: "近位ほど低い", stiff_rim: "近位ほど高い", proportional: "厚さに比例" };
  const tag = (q) =>
    [["粗", "中", "細"][q.level], "腱 " + q.layers + " 層", (q.cells * 0.0533203125).toFixed(2) + " mm"].join("　");
  const title = (q) =>
    [
      tag(q),
      q.parent_support ? "弾性支持の運動" : "直接固定の運動",
      q.support ? q.support + " 層 " + q.modulus + " MPa " + prof[q.profile] : "直接固定",
      q.passed ? "" : "診断用",
    ]
      .filter(Boolean)
      .join("　");
  const supportFields = [
    ["rim_max_shear_MPa", "中央索の停止縁のせん断応力 (MPa)"],
    ["rim_min_J", "停止縁の最小 J（積分点）"],
    ["support_min_J", "支持層の最小 J（積分点）"],
    ["support_min_J_s", "最小 J の長手位置 (%)", 100],
    ["support_min_J_depth", "最小 J の深さ (0–1)"],
    ["support_min_J_h_mm", "その位置の初期厚さ (μm)", 1000],
    ["support_max_shear_MPa", "支持層のせん断応力 (MPa)"],
    ["support_energy_N_mm", "支持層のエネルギー (N·mm)"],
    ["support_first_eighth_W_fraction", "うち近位 1/8 (%)", 100],
    ["site_moment_y_N_mm", "付着面の My (N·mm)"],
  ];
  function line(id, samples, legend, key) {
    const type = $("response").value;
    const unit = type === "energy_N_mm" ? "μN·mm" : type === "min_J" ? "" : "MPa";
    const curves = samples.map((d) => {
      const series = d.traces[key + "_" + type]?.[at];
      if (!series) return null;
      const cells = (8 * 4) / d.stride;
      const part = key === "central" ? series.slice(-cells * 2) : series;
      return part.map((v) => (type === "energy_N_mm" ? v * 1e6 : v));
    });
    $(legend).textContent = unit;
    const values = curves.flatMap((d) => d || []);
    const min = type === "min_J" ? Math.min(1, ...values) : 0,
      max = Math.max(type === "min_J" ? 1 : 0, ...values);
    const pad = Math.max((max - min) * 0.1, 1e-6);
    const { g, l, r, b, t, y, xx } = axes(id, min - pad, max + pad, true);
    g.fillStyle = "#526878";
    g.textAlign = "left";
    g.fillText(key === "central" ? "近位" : "付着縁", l, b + 19);
    g.textAlign = "right";
    g.fillText("遠位", r, b + 19);
    if (key === "central") {
      g.fillStyle = "#315067";
      g.textAlign = "center";
      g.fillText("付着縁", xx(0.5), b + 19);
      g.fillRect(xx(0.5), t, 1, b - t);
    }
    if (!values.length) {
      g.textAlign = "center";
      g.fillText("どちらも直接固定", xx(0.5), b * 0.38);
    }
    curves.forEach((curve, i) => {
      if (!curve) return;
      g.strokeStyle = colors[i];
      g.lineWidth = 2.3;
      g.setLineDash(i ? [6, 3] : []);
      g.beginPath();
      curve.forEach((v, j) => {
        const u = xx(j / curve.length);
        if (j === 0) g.moveTo(u, y(v));
        else g.lineTo(u, y(v));
        g.lineTo(xx((j + 1) / curve.length), y(v));
      });
      g.stroke();
    });
  }
  function describe(id, seq) {
    const box = $(id);
    box.textContent = "";
    seq.forEach((q) => {
      const p = document.createElement("p");
      p.textContent =
        title(q) +
        "　" +
        (q.matched ? "同条件の FEBio 解と照合" : "条件を変えた局所試験") +
        "　" +
        q.parent +
        "　SHA-256 " +
        q.fields_sha256 +
        (q.violations ? "　棄却 " + q.violations : "");
      box.append(p);
    });
  }
  function populate(id, rows) {
    const table = $(id);
    table.textContent = "";
    rows.forEach((row, j) => {
      const el = table.insertRow();
      for (const q of row) {
        const cell = document.createElement(j ? "td" : "th");
        cell.textContent = q;
        el.append(cell);
      }
    });
  }
  function draw() {
    if (!readings) return;
    const d = readings.groups[+$("group").value],
      seq = d.ids.map((i) => readings.samples[i]);
    const [k, , unit] = obs[$("measure").selectedIndex];
    const [a, b, c, e] = seq.map((q) => q.values[k][at]);
    populate("matrix", [
      ["端面運動の出所 " + unit, "直接固定", "弾性支持"],
      ["直接固定", fmt(a), fmt(b)],
      ["弾性支持", fmt(c), fmt(e)],
    ]);
    const terms = [
      ["局所の支持", (b - a + e - c) / 2],
      ["切断面の運動", (c - a + e - b) / 2],
      ["全変化", e - a],
      ["相互作用", e - c - b + a],
    ];
    $("terms").textContent =
      pose(at) +
      "　" +
      (d.passed ? "" : "棄却を含む診断　") +
      terms.map(([name, v]) => name + " " + (v > 0 ? "+" : "") + fmt(v) + " " + unit).join("　");
    describe("combos", seq);
    const samples = ["sample1", "sample2"].map((id) => readings.samples[+$(id).value]);
    line("tendonTrace", samples, "jT", "central");
    line("supportTrace", samples, "jS", "support");
    populate("regionalData", [
      ["量", "局所解 1", "局所解 2"],
      ...supportFields.map(([name, title, k = 1]) => [title, ...samples.map((q) => fmt(q.values[name]?.[at] * k))]),
    ]);
    describe("regionalInfo", samples);
  }
  function init(raw) {
    readings = raw;
    if (!readings) return;
    $("exchange").hidden = false;
    $("regional").hidden = false;
    raw.groups.forEach((q, i) => $("group").add(new Option(tag(q) + (q.passed ? "" : "　診断用"), i)));
    if (raw.samples.every((q) => "rim_full_min_J" in q.values)) {
      obs.push(["rim_full_min_J", "停止縁の最小 J（要素全域）", ""]);
      supportFields.splice(2, 0, ["rim_full_min_J", "停止縁の最小 J（要素全域）"]);
      supportFields.splice(
        7,
        0,
        ["support_full_min_J", "支持層の最小 J（要素全域）"],
        ["support_full_depth", "全域最小点の深さ (0–1)"],
        ["support_full_row", "全域最小点の幅方向格子座標"],
        ["support_full_column", "全域最小点の長手格子座標"],
      );
      $("volumeNote").hidden = false;
    }
    obs.forEach(([name, title]) => $("measure").add(new Option(title, name)));
    for (const id of ["sample1", "sample2"]) {
      raw.samples.forEach((q, i) => $(id).add(new Option(title(q), i)));
      const index = raw.samples.findIndex(
        (d) =>
          d.level === 0 &&
          d.layers === 4 &&
          d.cells === 32 &&
          d.parent_support === 2 &&
          d.support === 2 &&
          d.modulus === 6 &&
          d.profile === (id === "sample1" ? "uniform" : "soft_rim"),
      );
      $(id).selectedIndex = index < 0 ? raw.groups[0].ids[id === "sample1" ? 0 : 3] : index;
    }
    for (const id of ["group", "measure", "sample1", "sample2", "response"]) $(id).onchange = draw;
  }
  return { draw, init };
})();
