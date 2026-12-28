"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const $ = (id) => document.getElementById(id);
const keys = Object.keys(DATA);
let contact = keys[0],
  picked,
  charts = [];
const fmt = (n, d = 3) => n.toFixed(d),
  pose = (p) => (p.phase === "flexion" ? "屈曲" : "伸展") + p.angle + "°";
const label = (n) => (n === 1 ? "公称 1 倍" : n + " 倍");
const delta = (a, b) => (b > a ? "+" : "") + fmt(((b - a) / a) * 100, 1) + "%";
const metric = (k, a, b, d) =>
  `<dl><dt>${k}</dt><dd>${fmt(a, d)} → ${fmt(b, d)}<em>${delta(a, b)}</em></dd></dl>`;
const stops = [
  [123, 194, 181],
  [5, 112, 119],
  [25, 56, 105],
  [207, 80, 36],
];
function tone(pressure, hi) {
  const t = Math.min(1, Math.sqrt(pressure / hi)) * (stops.length - 1);
  const j = Math.min(stops.length - 2, Math.floor(t));
  return (
    "rgb(" +
    stops[j]
      .map((v, k) => Math.round(v + (t - j) * (stops[j + 1][k] - v)))
      .join(",") +
    ")"
  );
}
function surface(canvas, w, h) {
  const d = Math.max(1.5, window.devicePixelRatio || 1);
  canvas.width = Math.round(w * d);
  canvas.height = Math.round(h * d);
  const ctx = canvas.getContext("2d");
  ctx.scale(canvas.width / w, canvas.height / h);
  return ctx;
}
function map(canvas, layout, frame, hi) {
  const g = layout,
    transpose = contact === "fdp_a3",
    len = g.rows * g.cols;
  const nx = transpose ? g.rows : g.cols,
    ny = transpose ? g.cols : g.rows;
  const gap = 8,
    W = 548,
    H = 166,
    dx = W / nx,
    dy = (H - gap * (g.count - 1)) / (ny * g.count);
  const ctx = surface(canvas, W, H);
  function rect(id) {
    const row = Math.floor(((id - 1) % len) / g.cols),
      col = (id - 1) % g.cols,
      group = Math.floor((id - 1) / len);
    return [
      (transpose ? row : col) * dx,
      (transpose ? col : row) * dy + group * (ny * dy + gap),
      dx,
      dy,
    ];
  }
  const active = new Map(frame.cells.map((z) => [z[0], z]));
  function paint() {
    ctx.clearRect(0, 0, W, H);
    for (let i = 1; i <= len * g.count; i++) {
      const [x, y, w, h] = rect(i),
        cell = active.get(i);
      ctx.fillStyle = cell ? tone(cell[2] / cell[1], hi) : "#e7edeb";
      ctx.fillRect(x + 0.19, y + 0.19, w - 0.38, h - 0.38);
    }
    function ring(id, ink) {
      const [x, y, w, h] = rect(id);
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 3.8;
      ctx.strokeRect(x + 2, y + 2, w - 4, h - 4);
      ctx.strokeStyle = ink;
      ctx.lineWidth = 2;
      ctx.strokeRect(x + 1.2, y + 1.2, w - 2.4, h - 2.4);
    }
    if (picked !== undefined && picked !== frame.face) ring(picked, "#101b23");
    ring(frame.face, "#ffd05e");
  }
  function at(e) {
    const r = canvas.getBoundingClientRect(),
      x = ((e.clientX - r.left) * W) / r.width,
      y = ((e.clientY - r.top) * H) / r.height;
    const group = Math.floor(y / (ny * dy + gap)),
      j = Math.floor((y - group * (ny * dy + gap)) / dy),
      i = Math.floor(x / dx);
    if (i >= 0 && i < nx && j >= 0 && j < ny && group >= 0 && group < g.count)
      return 1 + group * len + (transpose ? i * g.cols + j : j * g.cols + i);
  }
  canvas.onpointermove = (e) => {
    if (e.pointerType === "mouse") inspect(at(e));
  };
  canvas.onpointerdown = (e) => inspect(at(e));
  canvas.onkeydown = (e) => {
    if (e.key === "Escape") {
      inspect();
      return;
    }
    const current = picked ?? frame.face;
    const steps = {
      ArrowLeft: transpose ? -g.cols : -1,
      ArrowRight: transpose ? g.cols : 1,
      ArrowUp: transpose ? -1 : -g.cols,
      ArrowDown: transpose ? 1 : g.cols,
    };
    if (e.key in steps) {
      e.preventDefault();
      inspect(Math.max(1, Math.min(current + steps[e.key], len * g.count)));
    }
    if (e.key === "Home") {
      e.preventDefault();
      inspect(frame.face);
    }
  };
  canvas.onfocus = () => inspect(frame.face);
  return { paint, active, frame };
}
function inspect(id) {
  picked = id;
  for (const m of charts) m.paint();
  $("inspect").textContent = id
    ? "面 " +
      id +
      "　" +
      charts
        .map((m) => {
          const d = m.active.get(id);
          return (
            label(m.frame.scale) +
            "　" +
            (d
              ? fmt(d[2] / d[1], 4) + " MPa・" + fmt(d[1], 6) + " mm²"
              : "非接触")
          );
        })
        .join("　／　")
    : "面を選択すると左右の値が表示されます。矢印キーで移動し、Home で順位面に戻ります。";
}
function plotSamples(canvas, frame, max) {
  const n = 224,
    pad = 6;
  const ctx = surface(canvas, n, n);
  ctx.fillStyle = "#eef3f0";
  ctx.fillRect(pad, pad, n - pad * 2, n - pad * 2);
  ctx.strokeStyle = "#bdcfcb";
  ctx.lineWidth = 0.75;
  for (let i = 0; i <= 4; i++) {
    const j = pad + ((n - pad * 2) * i) / 4;
    ctx.beginPath();
    ctx.moveTo(j, pad);
    ctx.lineTo(j, n - pad);
    ctx.moveTo(pad, j);
    ctx.lineTo(n - pad, j);
    ctx.stroke();
  }
  // 端点側の点も切り落とさない。同じ左右の比較で面積と法線荷重の比例係数を共有。
  for (const [u, v, , f, rev] of frame.cloud) {
    ctx.fillStyle = rev ? "rgba(190,77,32,.65)" : "rgba(1,96,101,.62)";
    ctx.beginPath();
    ctx.arc(
      pad + (n - pad * 2) * u,
      pad + (n - pad * 2) * v,
      5 * Math.sqrt(f / max),
      0,
      Math.PI * 2,
    );
    ctx.fill();
  }
}
function renderTables(series, a, b) {
  const [p, q] = [a.scale, b.scale];
  $("values").innerHTML =
    `<thead><tr><th>係数</th><th>接触面数</th><th>法線荷重 N</th><th>接触面積 mm²</th>
    <th>有効面積 mm²</th><th>P95 MPa</th><th>面番号</th><th>外縁の荷重比</th></tr></thead>
    <tbody>${series.values
      .map(
        (z) => `<tr class="${[p, q].includes(z.scale) ? "active" : ""}">
    <td>${z.scale} 倍${z.scale === p ? "<small>左</small>" : z.scale === q ? "<small>右</small>" : ""}</td>
    <td>${z.count}</td><td>${fmt(z.load, 5)}</td><td>${fmt(z.area, 5)}</td><td>${fmt(z.effective, 5)}</td>
    <td>${fmt(z.p95, 5)}</td><td>${z.face}</td><td>${fmt(100 * z.outer, 1)}%</td></tr>`,
      )
      .join("")}</tbody>`;
  $("cycles").innerHTML =
    `<thead><tr><th>係数の比較</th><th>最大差の姿勢</th><th>絶対差 MPa</th>
     <th>曲線差</th><th>P95 の判定</th></tr></thead><tbody>${series.peaks
       .map((c, j) => {
         const r = series.values[j].scale,
           s = series.values[j + 1].scale;
         return `<tr class="${r === p && s === q ? "active" : ""}"><td>${r} → ${s} 倍</td>
     <td>${pose(c)}</td><td>${fmt(c.delta, 5)}</td><td>${fmt(c.relative * 100, 2)}%</td>
     <td class="${c.passed ? "" : "bad"}">${c.passed ? "許容内" : "超過"}</td></tr>`;
       })
       .join("")}</tbody>`;
}
function detail(series, f, i) {
  const tags = series.labels;
  return `<article><canvas id="d${i}" aria-label="${label(f.scale)}、面 ${f.face} の積分点分布"></canvas>
  <div><b>${label(f.scale)} ・ 面 ${f.face}</b><dl>
    <dt>面圧</dt><dd>${fmt(f.p95, 4)} MPa</dd>
    <dt>面積</dt><dd>${fmt(f.face_area, 5)} mm²</dd>
    <dt>荷重</dt><dd>${fmt(f.face_load * 1000, 3)} mN</dd>
    <dt>積分点</dt><dd>${f.sample_count} 点</dd>
    <dt>${tags[0]} の辺</dt><dd>${fmt(f.primary, 1)} µm</dd>
    <dt>${tags[1]} の辺</dt><dd>${fmt(f.secondary, 1)} µm</dd>
  </dl></div></article>`;
}
function interaction(series) {
  const box = $("interactions");
  box.hidden = !series.effects;
  if (box.hidden) return;
  const keyName = (k) => DATA[k].labels.join(" ／ ");
  const cell = (r) => {
    const l = fmt(100 * r.low, 2),
      h = fmt(100 * r.high, 2),
      bounds = l === h ? l : l + "〜" + h;
    return `<td class="${r.failed ? "bad" : ""}" title="8 比較中 ${r.failed} 件が許容超過、接触有無の食い違いは各比較最大 ${r.unmatched} 姿勢">${bounds}${r.unmatched ? " ※" : ""}</td>`;
  };
  const order = series.effects.map((r) => r.axis);
  $("influence").innerHTML = `<thead><tr><th>測った P95 ↓</th>
    ${order.map((key) => `<th>${keyName(key)}</th>`).join("")}</tr></thead>
    <tbody>${order
      .map(
        (key) => `<tr class="${contact === key ? "active" : ""}">
    <td>${keyName(key)}</td>${DATA[key].effects.map(cell).join("")}</tr>`,
      )
      .join("")}</tbody>`;
  const detail = order.flatMap((k) =>
    DATA[k].partial.map(
      (d) =>
        keyName(k) + " は " + pose(d) + " で " + d.present + " 試行が接触。",
    ),
  );
  $("discrepancy").textContent = detail.length
    ? "※  16 試行の一部だけ接触する姿勢がある。" + detail.join(" ")
    : "";
}
let scan=null;
const signedValue=(x,d=5)=>x==null?"未算出":(x>0?"+":"")+fmt(x,d);
function scanPlot() {
  if(!scan)return;
  const svg=$("scanPlot"),w=svg.clientWidth,h=svg.clientHeight;
  if(!w||!h)return;
  const {points,edges}=scan, j=+$("scanSeek").value;
  const values=points.map(p=>p.p95_MPa);
  const high=Math.max(...values),low=Math.min(...values),span=Math.max(1e-6,high-low);
  const X=k=>44+(w-58)*(k-1),Y=p=>15+(h-46)*(high-p)/span;
  svg.setAttribute("viewBox","0 0 "+w+" "+h);
  const make=(type,attrs,text)=>{
    const e=document.createElementNS("http://www.w3.org/2000/svg",type);
    for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
    if(text!=null)e.textContent=text;
    svg.appendChild(e);
  };
  svg.replaceChildren();
  for(let i=0;i<=4;i++){
    let v=low+span*i/4,y=Y(v);
    make("line",{x1:X(1),x2:X(2),y1:y,y2:y,stroke:"#d4dfdd"});
    make("text",{x:37,y:y+4,"text-anchor":"end",fill:"#50666e","font-size":11},fmt(v,3));
    make("text",{x:X(1+i/4),y:h-6,"text-anchor":"middle",fill:"#50666e","font-size":11},String(1+i/4));
  }
  const first=X(points[j].k),last=X(points[j+1].k);
  make("rect",{x:first-4,y:6,width:last-first+8,height:h-27,rx:3,fill:"#f1c383","fill-opacity":.45});
  for(const [i,e] of edges.entries()){
    const a=points[i],b=points[i+1];
    make("line",{x1:X(a.k),x2:X(b.k),y1:Y(a.p95_MPa),y2:Y(b.p95_MPa),
      stroke:e.kind==="same"?"#006960":"#b5441a","stroke-width":i===j?3:2,
      "stroke-dasharray":e.kind==="same"?"none":"4,2"});
  }
  points.forEach((p,i)=>{
    const selected=i===j||i===j+1;
    make("circle",{cx:X(p.k),cy:Y(p.p95_MPa),r:selected?4.5:2,fill:selected?"#a3411b":"#006960",
      stroke:selected?"white":"none","stroke-width":1.5});
  });
  svg.onclick=e=>{
    const r=svg.getBoundingClientRect(),k=1+(e.clientX-r.left-44)/(w-58);
    const mid=i=>(points[i].k+points[i+1].k)/2;
    const j=edges.reduce((best,_,i)=>Math.abs(mid(i)-k)<Math.abs(mid(best)-k)?i:best,0);
    $("scanSeek").value=j;scanRead();
  };
}
function scanRead() {
  if(!scan)return;
  const i=+$("scanSeek").value,{points,edges}=scan;
  const a=points[i],b=points[i+1],edge=edges[i];
  $("backStep").disabled=!i;
  $("forwardStep").disabled=i===edges.length-1;
  $("nextChange").disabled=!edges.some(e=>e.kind!=="same");
  const pair=(k,d)=>fmt(a[k],d)+" → "+fmt(b[k],d);
  const moved=a.face!==b.face;
  $("scanRead").innerHTML=[
     ["法線係数の倍率",pair("k",6)],["P95　MPa",pair("p95_MPa",5)],
     ["順位面の番号",pair("face",0)],["接触面積　mm²",pair("area_mm2",5)]
  ].map(([k,v],j)=>'<dl class="'+(moved&&j===2?'moved':'')+'"><dt>'+k+'</dt><dd>'+v+'</dd></dl>').join("");
  const detail=edge.threshold;
  let text="法線荷重は "+pair("normal_N",5)+" N。";
  if(edge.fixed_MPa==null)text+="どちらかの面が片側で非接触のため、寄与は未算出。";
  else text+="面圧差 "+signedValue(edge.change_MPa)+" MPa のうち、同じ面の圧力変化が "+signedValue(edge.fixed_MPa)+
             " MPa、順位面の交代が "+signedValue(edge.selection_MPa)+" MPa。";
  if(detail) {
    const micro=x=>signedValue(x*1e6,3);
    text+="両端の P95 の中間値 "+fmt(detail.threshold_MPa,6)+" MPa 以下の面積から、全接触面積の 95% を引くと "+
       micro(detail.left_mm2)+" → "+micro(detail.right_mm2)+" µm²。両端で接触したうち、この中間値をまたぐ面は "+detail.crossing_faces+" 個。";
  }
  $("scanDetail").textContent=text;
  $("scanSeek").setAttribute("aria-valuetext",pair("k",6)+" 倍、面 "+pair("face",0));
  scanPlot();
}
function scanShow(series) {
  const available=series.paths;
  $("scan").hidden=$("scanLink").hidden=!available;
  if(!available){scan=null;return;}
  const select=$("scanRule"), names=Object.keys(available);
  const last=select.value;
  select.replaceChildren(...names.map(n=>new Option(n,n)));
  if(names.includes(last))select.value=last;
  function reset(){
    scan=available[select.value];
    const {points,edges,slopes,summary}=scan;
    $("scanSeek").max=edges.length-1;
    const mag=i=>edges[i].kind==="same"?-1:Math.abs(edges[i].change_MPa);
    $("scanSeek").value=edges.reduce((best,_,i)=>mag(i)>mag(best)?i:best,0);
    $("scanIntro").textContent=series.labels.join(" ／ ")+"　"+pose(series.peaks[0])+
        " の直前までの運動を固定。全接触の係数を変えて、この増分を "+points.length+
        " 条件で解き直した。点は平衡解、橙の破線は順位面が交代した "+summary.switches+
        " 区間。線は点を結んだもので、未計算区間の順位は未確認。全往復の合否には使わない。";
    $("scanNet").textContent=summary.missing?"途中で接触が失われ、寄与の総和は未確定。":
        "P95 の変化 "+signedValue(summary.change_MPa)+" MPa。各区間で同じ面の変化と面の交代を両順序で求め、平均して合計すると、"+
         "同じ面が "+signedValue(summary.fixed_MPa)+" MPa、面の交代が "+signedValue(summary.selection_MPa)+" MPa。";
    const terms={fdp_a3:["a3","fdp"],fds_radial_fdp:["fds_radial","fdp"],fds_ulnar_fdp:["fds_ulnar","fdp"],fds_p2:["fds_radial","fds_ulnar"]}[contact];
    const tissue={fdp:"FDP",a3:"A3",fds_radial:"FDS 橈側",fds_ulnar:"FDS 尺側"};
    $("scanSlope").innerHTML="<thead><tr>"+["倍率","面","変形を固定",...terms.map(t=>tissue[t]+" の変形"),"補正した接線","再平衡の差分"].map(t=>"<th>"+t+"</th>").join("")+
     "</tr></thead><tbody>"+slopes.filter(r=>r.h===2**-13).map(r=>"<tr><td>"+r.k+"</td><td>"+r.face+"</td>"+
        ["direct_MPa",...terms.map(t=>t+"_MPa"),"corrected_MPa","solved_fixed_MPa"].map(k=>"<td>"+signedValue(r[k],6)+"</td>").join("")+"</tr>").join("")+"</tbody>";
    scanRead();
  }
  select.onchange=reset;
  reset();
}
$("scanSeek").oninput=scanRead;
$("backStep").onclick=()=>{$("scanSeek").stepDown();scanRead()};
$("forwardStep").onclick=()=>{$("scanSeek").stepUp();scanRead()};
$("nextChange").onclick=()=>{
  const j=+$("scanSeek").value,events=scan.edges.map((e,i)=>e.kind!=="same"?i:-1).filter(i=>i>=0);
  $("scanSeek").value=events.find(i=>i>j)??events[0];
  scanRead();
};
$("scanCsv").onclick=()=>{
  const {points,edges,source}=scan;
  const headers=[...Object.keys(points[0]).map(k=>"left_"+k),...Object.keys(points[0]).map(k=>"right_"+k)];
  const keys=Object.keys(edges[0]).filter(k=>k!=="threshold");
  const extra=Object.keys(edges.find(e=>e.threshold)?.threshold||{});
  const lines=[["contact","pose","rule",...headers,...keys,...extra,"source_sha256"].join(",")];
  for(const [i,e] of edges.entries()){
    lines.push([contact,pose(DATA[contact].peaks[0]),$("scanRule").value,...Object.values(points[i]),...Object.values(points[i+1]),
        ...keys.map(k=>e[k]),...extra.map(k=>e.threshold?.[k]),source].join(","));
  }
  const url=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
  const link=document.createElement("a");
  link.href=url;link.download="pressure-change-"+contact+".csv";link.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
};
window.addEventListener("resize",scanPlot);

function show() {
  const s = DATA[contact],
    list = s.values,
    names = s.labels;
  const l = +$("left").value,
    r = +$("right").value,
    a = list[l],
    b = list[r],
    both = [a, b];
  for (const button of $("contacts").children)
    button.setAttribute("aria-pressed", button.value === contact);
  $("pair").textContent = names.join(" ／ ") + "　" + pose(s.peaks[0]);
  $("pose").textContent = "1 → 2 倍で面圧差が最大になった姿勢に固定";
  $("fixed").textContent = pose(s.peaks[0]) + " ・ 主面は " + names[0];
  $("result").innerHTML =
    metric("法線荷重 N", a.load, b.load, 4) +
    metric("接触面積 mm²", a.area, b.area, 4) +
    metric("有効面積 mm²", a.effective, b.effective, 4) +
    metric("面圧 P95 MPa", a.p95, b.p95, 3);
  const hi = Math.max(
    ...both.flatMap((f) => f.cells.map((cell) => cell[2] / cell[1])),
  );
  const top = Math.max(...both.flatMap((f) => f.cloud.map((pt) => pt[3])));
  $("legend").innerHTML =
    `面圧　0<i style="background:linear-gradient(90deg,${Array.from({ length: 33 }, (_, j) => tone(j / 32, 1)).join(",")})"></i>${fmt(hi, 2)} MPa （平方根目盛）`;
  $("maps").innerHTML = both
    .map(
      (f, i) => `<article><div class="sub"><b>${label(f.scale)}</b>
    <span>${f.count} 面が接触　P95 は面 ${f.face}</span></div>
    <canvas tabindex="0" id="m${i}" aria-label="${label(f.scale)}、${names[0]} の面圧図。矢印キーで面を選択"></canvas>
    <small>${contact === "fdp_a3" ? "横は A3 の周方向、縦は近位から遠位" : (contact === "fds_p2" ? "上段は橈側、下段は尺側。" : "") + "横は近位から遠位、縦は幅方向"}</small></article>`,
    )
    .join("");
  charts = both.map((f, i) => map($("m" + i), s.layout, f, hi));
  inspect(a.face);
  $("detail").innerHTML = both.map((f, i) => detail(s, f, i)).join("");
  both.forEach((f, i) => plotSamples($("d" + i), f, top));
  $("sampleNote").textContent =
    (contact === "fds_p2"
      ? "緑は主面からの投影。"
      : "緑は主面からの投影、橙は相手面からの投影。両方向を半分ずつ足した。") +
    "円の面積は各積分点の法線荷重に比例し、重なる点もある。主面の接触面積・荷重・面圧・点の配置は区間 4 点。辺までの距離は、区間 8 点で各側の最近辺までの距離を求め、法線荷重で重み付けした中央値。外縁の荷重比は、主面の最近辺が他の接触候補面と共有されていない点の荷重が、順位面の荷重に占める割合。";
  renderTables(s, a, b);
  interaction(s);
  scanShow(s);
  for (const option of $("left").options)
    option.disabled = +option.value === list.length - 1;
  for (const option of $("right").options)
    option.disabled = +option.value === 0;
}
for (const key of keys) {
  const button = document.createElement("button");
  button.type = "button";
  button.value = key;
  button.textContent = DATA[key].labels.join(" ／ ");
  button.onclick = () => {
    contact = key;
    show();
  };
  $("contacts").appendChild(button);
}
for (const id of ["left", "right"]) {
  const sel = $(id);
  DATA[contact].values.forEach((f, j) =>
    sel.add(new Option(label(f.scale), String(j))),
  );
  sel.value = id === "left" ? "0" : "1";
  sel.onchange = () => {
    if (+$("left").value >= +$("right").value) {
      if (id === "left") $("right").value = String(+sel.value + 1);
      else $("left").value = String(+sel.value - 1);
    }
    show();
  };
}
show();
