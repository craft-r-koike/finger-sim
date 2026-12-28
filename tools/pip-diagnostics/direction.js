"use strict";
const $ = (id) => document.getElementById(id),
  valid = Number.isFinite;
const fmt = (v, n = 5) => (valid(v) ? v.toFixed(n) : "—");
const sign = (v, n = 5) => (valid(v) ? (v > 0 ? "+" : "") + v.toFixed(n) : "—");
const shade = (v) => (valid(v) ? (v >= 0 ? "positive" : "negative") : "");
const schemes = ["#00766b", "#68549d"];
const option = (name, i) => new Option(name, String(i));
const M = ["MPa", "N", "mm²"];
let db,
  record,
  frames,
  metric,
  series,
  highest,
  idx = 0;
const label = (s) => (s[0] === "f" ? "屈曲 " : "伸展 ") + s.slice(1) + "°";
function trial() {
  record = db[$("trial").selectedIndex];
  const opts = record.orders.map((n) => option(n + " 点", n));
  $("order").replaceChildren(...opts);
  if (record.orders.includes(4)) $("order").value = "4";
  $("time").max = record.steps.length - 1;
  $("first").textContent = "A　" + record.first;
  $("second").textContent = "B　" + record.second;
  $("sources").textContent = Object.entries(record.source)
    .map(([k, v]) => k + "　XPLT SHA-256 " + v)
    .join("　／　");
  change();
}
function change() {
  frames = record.grid[$("tissue").value][$("order").value];
  metric = $("metric").selectedIndex;
  series = frames.map((r) => r.metrics[metric]);
  $("unit").textContent = M[metric];
  $("value").textContent = $("metric").selectedOptions[0].text + " (" + M[metric] + ")";
  let diff = -1,
    max = 0;
  highest = -1;
  for (let [i, [a, b]] of series.entries()) {
    if (valid(b)) max = Math.max(max, Math.abs(b));
    if (valid(a) && valid(b) && Math.abs(b - a) > diff) {
      highest = i;
      diff = Math.abs(b - a);
    }
  }
  $("peak").disabled = highest < 0;
  $("max").textContent =
    highest < 0 || !max
      ? "比較できる圧力なし"
      : "曲線差 " + fmt((100 * diff) / max, 3) + "%　" + label(record.steps[highest]);
  let same = $("tissue").value === "fds_p2";
  $("note").textContent =
    (record.flip
      ? same
        ? "この接触対では主面が同じです。"
        : "この接触対では、B は FDP を主面に使います。"
      : "A と B の主面は同じです。") +
    (record.constant ? "全接触対で A と B の法線係数を一致させています。" : "係数の条件は A と B で異なります。") +
    "曲線は求解時の保存値です。再積分の設定は内訳だけに使います。";
  show(highest >= 0 ? highest : idx);
}
function plot() {
  const canvas = $("chart"),
    g = canvas.getContext("2d");
  const W = canvas.clientWidth,
    H = canvas.clientHeight,
    pixel = window.devicePixelRatio || 1;
  canvas.width = Math.floor(pixel * W);
  canvas.height = Math.floor(pixel * H);
  g.scale(pixel, pixel);
  const top = 12,
    bottom = H - 29;
  const max = Math.max(...series.flatMap((q) => q.slice(0, 2)).filter(valid)) || 1;
  const x = (i) => 46 + ((W - 64) * i) / (series.length - 1),
    y = (v) => bottom - ((bottom - top) * v) / max;
  g.fillStyle = "#f0f6f6";
  g.fillRect(x(90), top, x(180) - x(90), bottom - top);
  g.font = "11px -apple-system, sans-serif";
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const n = (max * i) / 4;
    g.fillStyle = "#516770";
    g.fillText(fmt(n, max < 1 ? 3 : 2), 40, y(n));
    g.strokeStyle = "#d9e4e4";
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x(0), y(n));
    g.lineTo(x(series.length - 1), y(n));
    g.stroke();
  }
  g.textAlign = "center";
  for (let i = 0; i <= 180; i += W < 460 ? 45 : 30) {
    let text = record.steps[i].slice(1) + "°";
    if (i === 45 || i === 30) text = "屈曲 " + text;
    if (i === 135 || i === 150) text = "伸展 " + text;
    g.fillText(text, x(i), bottom + 16);
  }
  for (let k of [0, 1]) {
    g.strokeStyle = schemes[k];
    g.lineWidth = 2.2;
    g.setLineDash(k ? [6, 3] : []);
    g.beginPath();
    let prev = false;
    for (let i = 0; i < series.length; i++) {
      const q = series[i][k];
      if (valid(q)) {
        if (prev) g.lineTo(x(i), y(q));
        else g.moveTo(x(i), y(q));
      }
      prev = valid(q);
    }
    g.stroke();
  }
  g.setLineDash([]);
  g.beginPath();
  g.moveTo(x(idx), top);
  g.lineTo(x(idx), bottom);
  g.strokeStyle = "#18333c";
  g.lineWidth = 1.25;
  g.stroke();
  for (let k of [0, 1]) {
    if (!valid(series[idx][k])) continue;
    g.fillStyle = schemes[k];
    g.beginPath();
    g.arc(x(idx), y(series[idx][k]), k ? 3 : 5, 0, 2 * Math.PI);
    g.fill();
    g.lineWidth = 1;
    g.strokeStyle = "white";
    g.stroke();
  }
}
function show(i) {
  idx = Math.max(0, Math.min(series.length - 1, i));
  $("time").value = idx;
  $("angle").textContent = label(record.steps[idx]);
  $("prev").disabled = idx === 0;
  $("next").disabled = idx === series.length - 1;
  $("flip").disabled = idx === 90;
  const [a, b, ...all] = series[idx],
    terms = all.slice(0, 4),
    cube = all.slice(4);
  const sample = frames[idx],
    V = (s) => (s ? "B" : "A");
  const delta = valid(a) && valid(b) ? b - a : null;
  $("facts").innerHTML = ["A", "B", "B − A"]
    .map(
      (key, j) =>
        "<div>" +
        key +
        "　" +
        M[metric] +
        "<b class='" +
        (j === 0 ? "positive" : j === 1 ? "negative" : shade(delta)) +
        "'>" +
        (j < 2 ? fmt([a, b][j]) : sign(delta)) +
        "</b></div>",
    )
    .join("");
  const scale = Math.max(...terms.filter(valid).map(Math.abs), 1e-14);
  $("pieces").innerHTML = ["配置", "投影", "集計区画", "再構成差"]
    .map((name, k) => {
      let x = terms[k],
        f = valid(x) ? (50 * x) / scale : 0;
      return (
        "<div class='piece'><span>" +
        name +
        "</span><i><em class='" +
        shade(x) +
        "' style='left:" +
        (50 + Math.min(0, f)) +
        "%;width:" +
        Math.abs(f) +
        "%'></em></i><b>" +
        sign(x, k === 3 ? 7 : 5) +
        "</b></div>"
      );
    })
    .join("");
  document.querySelector("tbody").innerHTML = cube
    .map((v, k) => {
      let name = sample.surfaces[k % 2].toUpperCase();
      return (
        "<tr class='" +
        (k === 0 ? "a" : k === 7 ? "b" : "") +
        "'><td>" +
        V(k & 4) +
        "</td><td>" +
        V(k & 2) +
        "</td><td>" +
        V(k & 1) +
        " · " +
        name +
        "</td><td>" +
        fmt(v) +
        "</td><td>" +
        (sample.faces[k] ?? "—") +
        "</td></tr>"
      );
    })
    .join("");
  $("equivalent").textContent =
    "保存値の順位面は A " +
    (sample.original[0] ?? "—") +
    "、B " +
    (sample.original[1] ?? "—") +
    "。" +
    (cube.includes(null)
      ? "全組み合わせで接触していないため面圧の内訳は表示しません。"
      : "色付きは配置・投影・集計区画が揃った再積分です。表の順位面は、選択した物理量にかかわらず P95 の面です。");
  plot();
}
async function start() {
  const bytes = Uint8Array.from(atob($("data").textContent), (s) => s.charCodeAt(0));
  db = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).json();
  $("trial").replaceChildren(...db.map((r, i) => option(r.name, i)));
  $("trial").onchange = trial;
  $("metric").onchange = $("tissue").onchange = $("order").onchange = change;
  $("time").oninput = () => show(Number($("time").value));
  $("prev").onclick = () => show(idx - 1);
  $("next").onclick = () => show(idx + 1);
  $("peak").onclick = () => show(highest);
  $("flip").onclick = () => show(series.length - 1 - idx);
  $("chart").onclick = (e) => show(Math.round(((series.length - 1) * (e.offsetX - 46)) / (e.target.clientWidth - 64)));
  $("loading").hidden = true;
  document.querySelector("main").hidden = false;
  trial();
  window.addEventListener("resize", plot);
}
start().catch((e) => {
  $("loading").hidden = false;
  $("loading").textContent = "記録を読み込めませんでした。" + e.message;
  console.error(e);
});
