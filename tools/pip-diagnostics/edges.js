"use strict";

// 同じ姿勢の主面と相手面に対し、材料上の縁までの距離を別々に表示する。
const edgeProbe = (() => {
  const left = "eLeft",
    right = "eRight";
  const edgeNames = { base: "標準", refined: "縁を細分", rounded: "縁を丸めて細分" };
  const tissueNames = { fds_radial_fdp: "橈側 FDS", fds_ulnar_fdp: "尺側 FDS", fdp_a3: "A3" };
  const units = { distance: "μm", other: "μm", fraction: "%", p: "MPa", force: "N", area: "mm²" };
  const labels = { fixed: "求解時に P95 を担った面", p95: "再積分後に P95 を担う面", all: "接触域全体" };
  let entries,
    series,
    selection,
    peak,
    at = 87,
    band = 100,
    order = 8,
    zone,
    pair,
    metric,
    nearest;
  const position = (i) => pose(i <= 90 ? "f" + i : "e" + (180 - i));
  const row = (d) => d.re[order];
  const location = (d, side = 0) => row(d)[zone]?.[side];
  const ratio = (m) => m[[25, 50, 100, 200].indexOf(band) + 2] * 100;
  const percent = (t) => fmt(t, 1) + "%";
  const caption = (d) =>
    [
      ["粗", "中", "細"][d.level] + "・" + d.layers + "層",
      edgeNames[d.edge],
      "係数 " + d.penalty + "倍",
      d.load !== 1 ? "FDP " + d.load + " N" : "",
      d.order !== 4 ? "区間 " + d.order + " 点" : "",
      d.nominal ? "公称厚さ" : "",
      d.graded !== "uniform" ? "表層細分" : "",
      d.grid === "fine" ? "細分形状から抽出" : d.grid === "coarse" ? "粗い形状を再分割" : "",
      d.section === "analytic" ? "FDP 曲面" : d.section === "facets" ? "FDP 平面分割" : "",
      d.width > 1 ? "FDP 幅 " + d.width + "倍分割" : "",
      d.a3 > 1 ? "A3 " + d.a3 + "倍分割" : "",
      d.status !== "completed" ? "棄却" : "",
    ]
      .filter(Boolean)
      .join("　");
  function amount(d) {
    const m = location(d, metric === "other" ? 1 : 0);
    if (metric === "p") return d.p;
    if (metric === "force") return d.force;
    if (metric === "area") return d.a;
    if (!m) return null;
    return metric === "fraction" ? ratio(m) : m[0] * 1000;
  }
  function link(group, k, step, mode) {
    const match = group.ids.map((uid) => entries.findIndex((d) => d.uid === uid));
    const el = $("compareEdges");
    el.hidden = mode !== 0 || !tissueNames[k] || match.includes(-1);
    el.onclick = () => {
      at = step;
      $(left).value = String(match[0]);
      $(right).value = String(match[1]);
      $("ePair").value = k;
      $("eZone").value = "fixed";
      $("eMetric").value = "distance";
      navigate("edges");
      $("edges").scrollIntoView({ block: "start" });
    };
  }
  function setup(data) {
    entries = data;
    document.querySelector('[data-tab="edges"]').hidden = false;
    const choices = entries.map((d, i) => opt(i, caption(d))).join("");
    for (const id of [left, right]) $(id).innerHTML = choices;
    const find = (k) =>
      entries.findIndex(
        (d) =>
          d.layers === 2 &&
          d.penalty === k &&
          d.edge === "base" &&
          d.load === 1 &&
          d.order === 4 &&
          !d.nominal &&
          d.grid === "native" &&
          d.graded === "uniform" &&
          d.section === "mesh" &&
          d.a3 === 1 &&
          d.level === 0,
      );
    $(left).selectedIndex = Math.max(0, find(1));
    $(right).selectedIndex = find(2) >= 0 ? find(2) : Math.min(entries.length - 1, 1);
    for (const sel of document.querySelectorAll("#edges select")) sel.onchange = show;
    $("eIndex").oninput = (e) => goTo(+e.target.value);
    $("eNext").onclick = () => goTo(at + 1);
    $("ePrev").onclick = () => goTo(at - 1);
    $("eJump").onclick = () => goTo(peak);
    const canvas = $("eChart");
    const handle = (e) => goTo(nearest(e.clientX - canvas.getBoundingClientRect().left));
    canvas.onpointerdown = handle;
    canvas.onpointermove = (e) => {
      if (e.buttons === 1) handle(e);
    };
    new ResizeObserver(() => {
      if (!$("edges").hidden && series) draw();
    }).observe(canvas);
  }
  function show() {
    pair = $("ePair").value;
    zone = $("eZone").value;
    order = +$("eOrder").value;
    band = +$("eBand").value;
    metric = $("eMetric").value;
    selection = [left, right].map((id) => entries[+$(id).value]);
    series = selection.map((d) => d.contacts[pair].map(amount));
    let largest = -1,
      count = 0;
    peak = null;
    for (let j = 0; j < series[0].length; j++) {
      const x = series[0][j],
        y = series[1][j];
      if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
      const gap = Math.abs(y - x);
      count++;
      if (gap > largest) {
        peak = j;
        largest = gap;
      }
    }
    $("eTitle").textContent =
      tissueNames[pair] + " と FDP　" + $("eMetric").selectedOptions[0].label + "（" + units[metric] + "）";
    $("eLegend").innerHTML = selection
      .map((v, i) => '<span class="eLine">条件 ' + (i + 1) + "　" + caption(v) + "</span>")
      .join("");
    $("eJump").disabled = peak === null;
    $("eMatch").textContent =
      (peak === null
        ? "比較できる姿勢がありません。"
        : "両方に値がある " +
          count +
          " 姿勢での最大差は " +
          position(peak) +
          " の " +
          fmt(largest, metric === "p" || metric === "force" ? 6 : 3) +
          " " +
          units[metric] +
          "。") +
      (["force", "p", "area"].includes(metric)
        ? "この曲線は求解時の接触全域の値です。"
        : "接触点がない場合は線を切っています。") +
      " 曲線差の合否は再検証の一覧で確認できます。";
    $("eSource").textContent = selection
      .map((d, i) => "条件 " + (i + 1) + "　" + d.uid + "　SHA-256 " + d.sha)
      .join("\n");
    $("eScope").textContent =
      labels[zone] +
      "で、" +
      tissueNames[pair] +
      " の自由縁から " +
      band +
      " μm 以内にどれだけ荷重が集まったかを調べます。";
    const avg = (a) => a.reduce((u, x) => u + x, 0) / a.length;
    const mid = (a) => {
      const s = [...a].sort((a, b) => a - b);
      return (s[Math.floor((s.length - 1) / 2)] + s[Math.floor(s.length / 2)]) / 2;
    };
    const cols = [
      "条件",
      "接触姿勢",
      "位置を照合",
      "距離 ≦ " + band + " μm",
      "距離の中央値 μm",
      "縁の荷重比の平均",
      "順位面の交代",
      "P95 再積分差 MPa",
    ];
    $("eSummary").innerHTML =
      "<thead><tr>" +
      cols.map((t) => "<th>" + t + "</th>").join("") +
      "</tr></thead><tbody>" +
      entries
        .map((d, j) => {
          const frames = d.contacts[pair],
            active = frames.filter((x) => x.rank),
            measured = frames.map((x) => location(x)).filter(Boolean);
          const distances = measured.map((m) => m[0] * 1000);
          const errors = active.filter((s) => row(s).rank).map((s) => Math.abs(s.p - row(s).p));
          return (
            '<tr class="' +
            (selection[0] === d ? "eOne" : selection[1] === d ? "eTwo" : "") +
            '"><td>' +
            caption(d) +
            "</td>" +
            [
              active.length,
              measured.length,
              distances.filter((t) => t <= band).length,
              fmt(mid(distances), 2),
              percent(avg(measured.map(ratio))),
              active.filter((s) => row(s).rank && row(s).rank !== s.rank).length,
              fmt(Math.max(...errors), 6),
            ]
              .map((s) => "<td>" + s + "</td>")
              .join("") +
            "</tr>"
          );
        })
        .join("") +
      "</tbody>";
    $("eNotes").textContent =
      "各点から初期配置で同じ材料線の近い方の自由縁までの弦長を、法線荷重の大きさで平均します。FDS・FDP は幅方向、A3 は長手方向です。縁の荷重比はその範囲の荷重を選択域の全荷重で割り、姿勢ごとに求めています。表の中央値と平均は姿勢を等しく重み付けします。順位面の交代と P95 の最大絶対差は、求解時と区間 " +
      order +
      " 点での再積分を同じ姿勢で照合したものです。棄却例は原因の確認専用です。";
    goTo(at);
  }
  function goTo(step) {
    at = Math.min(180, Math.max(0, step));
    $("eIndex").value = at;
    $("ePrev").disabled = !at;
    $("eNext").disabled = at === 180;
    $("ePose").textContent = position(at);
    for (const [i, v] of selection.entries()) {
      const d = v.contacts[pair][at],
        q = row(d);
      const summary = [
        ["面圧 P95", d.rank ? fmt(d.p, 5) + " MPa" : "接触なし"],
        ["求解時の面", d.rank || "—"],
        ["照合時の面", q.rank || "—"],
      ];
      let html =
        '<div class="heading"><h2>条件 ' +
        (i + 1) +
        "　" +
        position(at) +
        '</h2><span class="' +
        (v.status === "completed" ? "" : "eRejected") +
        '">' +
        (v.status === "completed" ? "単独検査を通過" : "棄却・診断専用") +
        "</span></div>" +
        readouts(summary);
      if (!location(d))
        html += '<p class="small">' + (d.rank ? "照合時に該当する接触点がありません。" : "求解時に接触なし。") + "</p>";
      else {
        html += '<p class="small">' + labels[zone] + "　·　縁から " + band + " μm 以内の荷重比</p>";
        for (const [side, name] of [tissueNames[pair], "FDP"].entries()) {
          const z = location(d, side);
          html +=
            '<div class="eGauge"><b>' +
            name +
            '</b><div><span style="width:' +
            Math.min(100, ratio(z)) +
            '%"></span></div><strong>' +
            percent(ratio(z)) +
            "</strong></div>" +
            '<p class="small">自由縁まで ' +
            fmt(z[0] * 1000, 2) +
            " μm　要素の辺まで " +
            fmt(z[1] * 1000, 2) +
            " μm</p>";
        }
      }
      if (q.rank !== d.rank) html += '<p class="eRejected">求解時と再積分後で P95 を担う面が異なります。</p>';
      $(i ? "eB" : "eA").innerHTML = html;
    }
    draw();
  }
  function draw() {
    const el = $("eChart"),
      w = el.clientWidth,
      h = el.clientHeight;
    if (!w || !h) return;
    const r = Math.min(devicePixelRatio || 1, 2);
    el.width = w * r;
    el.height = h * r;
    const g = el.getContext("2d");
    g.scale(r, r);
    const hi = metric === "fraction" ? 100 : Math.max(0.00001, ...series.flat().filter(Number.isFinite)) * 1.07;
    const x = (j) => 52 + ((w - 72) * j) / 180,
      y = (v) => h - 30 - (v / hi) * (h - 45);
    nearest = (z) => Math.round(((z - 52) * 180) / (w - 72));
    g.fillStyle = "#f3f6f7";
    g.fillRect(x(90), y(hi), x(180) - x(90), y(0) - y(hi));
    g.font = "12px system-ui";
    g.textAlign = "right";
    for (let k = 0; k <= 4; k++) {
      const z = (k * hi) / 4;
      g.fillStyle = "#49626a";
      g.fillText(fmt(z, hi >= 100 ? 0 : hi >= 10 ? 1 : 2), x(0) - 6, y(z) + 4);
      g.strokeStyle = "#e1e8eb";
      g.beginPath();
      g.moveTo(x(0), y(z));
      g.lineTo(x(180), y(z));
      g.stroke();
    }
    for (const j of w > 500 ? [0, 30, 60, 90, 120, 150, 180] : [0, 90, 180]) {
      g.fillStyle = "#49626a";
      g.textAlign = j === 0 ? "left" : j === 180 ? "right" : "center";
      g.fillText(j === 0 ? "屈曲 0°" : j === 180 ? "伸展 0°" : Math.min(j, 180 - j) + "°", x(j), h - 8);
    }
    g.strokeStyle = "#758992";
    g.beginPath();
    g.moveTo(x(at), y(0));
    g.lineTo(x(at), y(hi));
    g.stroke();
    series.forEach((s, k) => {
      g.lineWidth = 2;
      g.strokeStyle = colors[k];
      g.beginPath();
      s.forEach((v, j) => {
        if (Number.isFinite(v)) Number.isFinite(s[j - 1]) ? g.lineTo(x(j), y(v)) : g.moveTo(x(j), y(v));
      });
      g.stroke();
      if (Number.isFinite(s[at])) {
        g.fillStyle = colors[k];
        g.beginPath();
        g.arc(x(at), y(s[at]), 5, 0, 2 * Math.PI);
        g.fill();
        g.strokeStyle = "white";
        g.stroke();
      }
    });
  }
  return { show, setup, link };
})();
