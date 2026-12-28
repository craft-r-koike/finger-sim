"use strict";
const $ = id => document.getElementById(id);
const letters = ["A", "B"], classes = ["first", "second"];
const terms = {edge:"要素の辺", parent:"親の方向", middle:"厚み中央", depth:"厚み積分点", material:"各積分点"};
const fmt = (value, n = 6) => Number(value).toFixed(n);
const sign = (v, n = 6) => (v > 0 ? "+" : v < 0 ? "−" : "") + fmt(Math.abs(v), n);
const exp = v => Number(v).toExponential(3);
const modeLabel = r => r.layers + "層・" + terms[r.mode];
let group, geo, pair, side = 0, flat = false, selected, sorted, picks, maximum;
const options = (a, b) => a.map((r, i) => '<option value="' + i + '">' + b(r, i) + "</option>").join("");
const which = (r, bit) => r.mask === null ? 1 : (r.mask >> bit) & 1;
const source = (r, bit) => geo.layers[which(r, bit)] + "層解";
const description = r => modeLabel(r) + "　両端 " + source(r, 0) + "　剛性 " + source(r, 2);
const face = (r, id) => r.faces.find(o => o.face === id);
const label = v => (v.spacing === "uniform" ? "等間隔" : "不等間隔") + "・" +
    (v.pose[0] === "f" ? "屈曲" : "伸展") + v.angle + "°";
const cell = (v, tag="td") => "<" + tag + ">" + v + "</" + tag + ">";
const heading = a => "<thead><tr>" + a.map(v=>cell(v,"th")).join("") + "</tr></thead>";
function controls() {
  const available = group.series.filter(r => !r.mask || r.mask === 2);
  const endOptions = options(geo.layers, n => n + "層解");
  $("choices").innerHTML = letters.map((l, i) =>
    '<div class="control ' + classes[i] + '"><b><span class="tag">' + l + '</span>条件</b>' +
    '<label>層分割・線維方向<select id="mode' + i + '">' + options(available, modeLabel) + '</select></label>' +
    '<label>両端の変位<select id="end' + i + '">' + endOptions + '</select></label>' +
    '<label>接触剛性<select id="k' + i + '">' + endOptions + '</select></label></div>').join("");
  for (const i of [0, 1]) {
    const mode = $("mode"+i), end = $("end"+i), k = $("k"+i);
    mode.value = available.findIndex(r => modeLabel(pair[i]) === modeLabel(r));
    end.value = which(pair[i],0);
    k.value = which(pair[i],2);
    end.disabled = k.disabled = pair[i].mask === null;
    mode.onchange = end.onchange = k.onchange = () => {
      const base = available[Number(mode.value)];
      end.disabled = k.disabled = base.mask === null;
      if (end.disabled) end.value = k.value = 1;
      pair[i] = base.mask === null ? base :
          group.series[base.mask | Number(end.value) | (Number(k.value)<<2)];
      refresh();
    };
  }
}
function compare() {
  const [a,b] = pair.map(q=>q.values);
  $("scores").innerHTML = pair.map(({values:v},i) =>
    '<div class="score ' + classes[i] + '"><span class="kpi">P95　面 ' + v.rank +
    '</span><div class="pressure"><strong>' + fmt(v.pressure, 5) + '</strong> <small>MPa</small></div>' +
    '<small>接触 ' + fmt(v.area,5) + ' mm²</small></div>').join("");
  const d = b.pressure - a.pressure;
  $("delta").innerHTML = 'P95 の差（B − A）　<b>' + sign(d) + ' MPa</b>';
  const same = face(pair[1], a.rank), move = same ? same.pressure - a.pressure : null;
  $("focus").textContent = (same ?
    "面 " + a.rank + " を追うと " + sign(move) + " MPa。" +
      (a.rank === b.rank ? "両条件で同じ面が P95 を決めます。" :
      "Bで面 " + b.rank + " に替わる分が " + sign(d - move) + " MPa です。") :
    "面 " + a.rank + " はBで非接触です。") + " この姿勢だけを比べた差です。";
  const share = pair.map(({values:v}) => 100 * v.high / v.area);
  const extent = Math.max(.001, ...share.map(t=>Math.abs(t-5))) * 1.16;
  $("meaning").textContent = "親の2解のP95の中点 " + fmt(a.cut) +
    " MPa を超えた面の合計です。全接触面積の5%を超えると、P95もこの区切りを超えます。";
  $("areaChart").innerHTML = pair.map(({values:v},i) => {
    const f = (share[i]-5) * 50 / extent;
    return '<div class="area ' + classes[i] + '"><div class="num"><b>' + letters[i] + '　' +
      fmt(share[i],6) + '%</b><span>5%との差　' + sign(v.margin,8) + ' mm²</span></div>' +
      '<div class="rail"><i style="left:'+(50+Math.min(f,0))+'%;width:'+Math.abs(f)+'%"></i>' +
      '<span style="left:'+(50+f)+'%"></span></div></div>';
  }).join("") + '<div class="ticks"><span>'+fmt(5-extent,5)+'%</span><span>5%</span><span>'+fmt(5+extent,5)+'%</span></div>';
  const ids = r => r.faces.filter(q => q.pressure > r.values.cut).map(q=>q.face).sort((a,b)=>a-b).join("、");
  const u = pair.map(ids);
  $("verdict").textContent = (u[0] === u[1] ?
      "高圧側の面はどちらも " + (u[0]||"なし") + "。" :
      "高圧側の面は A で " + (u[0]||"なし") + "、B で " + (u[1]||"なし") + "。") +
    ((a.margin>0) !== (b.margin>0) ? "面積が5%の境界をまたぎます。" : "面積は5%の境界をまたぎません。") +
    " 高圧側の面積差は " + sign(b.high-a.high,8) + " mm² です。";
  const intervals=pair.map(r=>{
    const q=face(r,r.values.rank);
    const preceding=r.faces.filter(v=>v.pressure>q.pressure).reduce((t,v)=>t+v.area,0);
    return [preceding,preceding+q.area].map(v=>fmt(100*v/r.values.area,6)).join(" ～ ") + "%";
  });
  $("position").innerHTML=letters.map((l,i)=>'<p><b>'+l+'　面 '+pair[i].values.rank+
    '</b>　'+intervals[i]+'</p>').join("");
  $("context").textContent = (a.rank===b.rank && (a.margin>0)!==(b.margin>0) ?
     "今回は同じ面の圧力が区切りをまたいでいます。面の交代はありません。" :
     a.rank!==b.rank ? "5%を含む区間が別の面に移っています。" : "5%を含む区間は同じ面にあります。");
  $("proof").innerHTML = pair.map(({proof:z, values:v, source:hash},i) =>
    '<p><b>' + letters[i] + "　" + description(pair[i]) + "</b><br>" + z.samples.toLocaleString("ja-JP") +
    " 点　残差 " + exp(v.force) + " N　最小 J " + fmt(v.minimum) +
    "　貫入上界 " + fmt(v.upper) + " mm<br>最大差　節点力 " + exp(z.max_nodal_N) +
    " N　面積 " + exp(z.max_area_mm2) + " mm²　投影 " + exp(z.projection_mm) +
    " mm<br>保存解 SHA-256　" + hash + "</p>").join("");
}
function rankRows() {
  const active = pair[side];
  const byId = new Set(pair.flatMap(r => r.faces.map(q => q.face)));
  sorted = [...byId].sort((a,b)=>(face(active,b)?.pressure??0)-(face(active,a)?.pressure??0)||a-b);
  $("selection").innerHTML = options(sorted, (id,i)=> "面 " + id + "　" + (face(active,id) ?
     "高圧側から " + (i+1) + " 位" : "非接触") );
  let total=0;
  $("tableNote").textContent = letters[side] + " の圧力が高い順です。高圧側の累積はこの面を含みます。行を選ぶと上の図と数値が連動します。";
  $("ranking").innerHTML = heading(["面","P95","面圧 A (MPa)","面圧 B (MPa)","面積 (mm²)","法線荷重 (N)","高圧側の累積 (%)","積分点数"]) +
    "<tbody>" + sorted.map(id=>{
      const q = face(active,id);
      total += q?.area || 0;
      const ranks = pair.map(({values:v},i) => v.rank === id ? '<span class="rank' + letters[i] + '">　' + letters[i] + '　</span>' : "");
      return '<tr data-id="' + id + '"><td><button>' + id + '</button></td>' + cell(ranks.join("")) +
          pair.map(r=>cell(face(r,id)?fmt(face(r,id).pressure):"—")).join("") +
          [q?fmt(q.area,8):"—", q?fmt(q.load,8):"—", q?fmt(100*total/active.values.area):"—", q?.samples||"—"].map(v=>cell(v)).join("") + "</tr>";
    }).join("")+"</tbody>";
}
function readout() {
  const i = sorted.indexOf(selected);
  $("selection").value = i;
  $("next").disabled = i >= sorted.length-1;
  $("prev").disabled = i <= 0;
  const tr = $("ranking").querySelector('[data-selected="true"]');
  if (tr) delete tr.dataset.selected;
  $("ranking").querySelector('[data-id="'+selected+'"]').dataset.selected = "true";
  const rows = [
    ["面圧 (MPa)",q=>fmt(q.pressure)],["面積 (mm²)",q=>fmt(q.area,8)],
    ["法線荷重 (N)",q=>fmt(q.load,8)],["最大貫入 (mm)",q=>fmt(q.peak,6)],
    ...["X","Y","Z"].map((a,i)=>["中心 "+a+" (mm)",q=>fmt(q.position[i],5)])
  ];
  $("readings").innerHTML = '<tr>'+["面 "+selected,...letters].map(v=>cell(v,"th")).join("")+"</tr>"+
     rows.map(([title, f])=>"<tr>"+cell(title)+pair.map(r=>{
       const q = face(r,selected);
       return cell(q ? f(q) : "—");
     }).join("")+"</tr>").join("");
  const r=pair[side], q=face(r,selected);
  $("triangles").textContent = q ? letters[side]+"　基節骨の三角形番号　"+q.triangles.join("、") : letters[side]+" では非接触です。";
  $("label").textContent = letters[side] + "　面 " + selected + "　" + (q ? fmt(q.pressure) + " MPa" : "非接触") +
    (selected === r.values.rank ? "　P95" : "");
  draw();
}
function pick(id) {
  if (!sorted.includes(id)) return;
  selected=id;
  $("follow").checked=false;
  readout();
}
function refresh() {
  compare();
  rankRows();
  if ($("follow").checked || !sorted.includes(selected)) selected=pair[side].values.rank;
  readout();
}
const canvas=$("scene"), ctx=canvas.getContext("2d");
const stops = [[55,115,200],[32,194,194],[239,219,101],[255,113,62]];
let yaw, tilt, zoom, drag, scheduled;
function reset() {yaw = .3; tilt = .93; zoom = 1; draw();}
function tint(p) {
  const t=Math.min(3,Math.max(0,3*p/maximum)), a=Math.min(2,Math.floor(t));
  return "rgb("+stops[a].map((u,i)=>Math.round(u+(stops[a+1][i]-u)*(t-a))).join(",")+")";
}
function path(points, fill, stroke, line=1) {
  ctx.beginPath();
  for (const [x,y] of points) ctx.lineTo(x,y);
  if (fill) {
    ctx.closePath(); ctx.fillStyle=fill; ctx.fill();
  }
  if (stroke) {ctx.lineWidth=line;ctx.strokeStyle=stroke;ctx.stroke();}
}
function circle(x,y,r,fill,stroke,width=1) {
  ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
  if (fill) {ctx.fillStyle=fill;ctx.fill();}
  if (stroke) {ctx.lineWidth=width;ctx.strokeStyle=stroke;ctx.stroke();}
}
function marker(x,y,size,rank) {
  const mark=(col,w)=>{
    if (rank) circle(x,y,size,null,col,w);
    else {ctx.lineWidth=w;ctx.strokeStyle=col;ctx.strokeRect(x-size,y-size,size*2,size*2);}
  };
  mark("#112534",4.6);mark(rank?"#fff":"#ffe373",2.15);
}
function plotBone(project,w,h) {
  const facets=[];
  for (const [k,bone] of [geo.p1,geo.p2].entries()) {
    const v=bone[0].map(project);
    for (const [ia,ib,ic] of bone[1]) {
      const a=v[ia],b=v[ib],c=v[ic];
      if (Math.min(a[0],b[0],c[0])>w || Math.max(a[0],b[0],c[0])<0 ||
          Math.min(a[1],b[1],c[1])>h || Math.max(a[1],b[1],c[1])<0) continue;
      const ax=b[0]-a[0],ay=b[1]-a[1],az=b[2]-a[2],bx=c[0]-a[0],by=c[1]-a[1],bz=c[2]-a[2];
      const nx=ay*bz-az*by,ny=az*bx-ax*bz,nz=ax*by-ay*bx;
      const mag=Math.hypot(nx,ny,nz);
      if (!mag) continue;
      const light=Math.max(0,Math.sign(nz)*(-.4*nx-.6*ny+.69*nz)/mag);
      const strength=(light*.68+.32*Math.abs(nz)/mag)*.72+.28;
      const color=(k?[168,191,193]:[217,211,186]).map((t,i)=>Math.round(t*strength+i*7));
      facets.push([a[2]+b[2]+c[2],a,b,c,"rgb("+color.join(",")+")"]);
    }
  }
  facets.sort((a,b)=>a[0]-b[0]);
  for(const [,a,b,c,rgb] of facets) path([a,b,c],rgb,rgb,.7);
}
function plot3d(r,w,h) {
  const x0=.85,y0=0,z0=3.02;
  const c=Math.cos(yaw),s=Math.sin(yaw),d=Math.cos(tilt),e=Math.sin(tilt);
  const m=Math.min(w/10.5,(h-138)/6.6)*zoom;
  const project=([x,y,z])=>{
    const a=x-x0,b=y-y0,t=z-z0,u=s*a-c*b;
    return [w*.5 + m*(c*a+s*b),h*.484 + m*(e*u-d*t),m*(d*u+e*t)];
  };
  if ($("boneToggle").checked) plotBone(project,w,h);
  const grid=r.points.map(project), n=geo.width+1, stride=(geo.rows+1)*n;
  const wire=$("gridToggle").checked;
  for (const k of [stride,0]) {
    const point=(i,j)=>grid[k+i*n+j];
    const border=[...Array.from({length:n},(_,i)=>point(0,i)), ...Array.from({length:geo.rows},(_,i)=>point(i+1,n-1)),
        ...Array.from({length:n-1},(_,i)=>point(geo.rows,n-2-i)),
        ...Array.from({length:geo.rows},(_,i)=>point(geo.rows-1-i,0))];
    path(border,k?"#59eff424":"#0433516b",k?"#8af4f3":"#0f4c5d",1.4);
    if (wire) {
      const ink=k?"#c2ffff50":"#0438426b";
      for (let i=1;i<geo.rows;++i) path(grid.slice(k+i*n,k+(i+1)*n),null,ink,.75);
      for (let j=1;j<n-1;++j) path(Array.from({length:geo.rows+1},(_,i)=>point(i,j)),null,ink,.75);
    }
  }
  if (wire) for (const iy of [0,geo.rows]) for (let j=0;j<n;j+=2) {
    const l=iy*n+j;
    path([grid[l],grid[l+stride]],null,"#ceffff82",.8);
  }
  const radius=Math.max(2.8,Math.min(7,m*.091));
  for(const q of [...r.faces].sort((a,b)=>a.pressure-b.pressure)) {
    const [x,y]=project(q.position);
    picks.push({x,y,id:q.face});
    circle(x,y,radius,tint(q.pressure),"#142a38cc",.7);
  }
  const span=m<45?2:1;
  const y=121;
  ctx.fillStyle="#eef9fd";ctx.textAlign="left";ctx.font="12px system-ui";
  const width=m*span;
  ctx.fillStyle="#082231c9";ctx.fillRect(14,y-27,width+18,34);
  ctx.fillStyle="#eef9fd";ctx.fillText(span+" mm",23,y-10);
  path([[23,y-4],[23,y],[23+width,y],[23+width,y-4]],null,"#eef9fd",1.5);
  return radius+3;
}
function plot2d(r,w,h) {
  const dx=(w-32)/geo.width, dy=Math.min((h-212)/geo.rows,dx*1.75);
  const off=h*.49-dy*geo.rows/2;
  const map = new Map(r.faces.map(q=>[q.local,q]));
  ctx.textAlign="left";ctx.fillStyle="#bedde7";ctx.font="12px system-ui";
  ctx.fillText("近位側",16,off-13);ctx.textAlign="right";ctx.fillText("遠位側",w-16,off-13);
  for (let i=0;i<geo.rows;++i) for (let j=0;j<geo.width;++j) {
    const q=map.get(i*geo.width+j), x=16+j*dx, y=off+(geo.rows-1-i)*dy;
    const seam=$("gridToggle").checked ? .9 : 0;
    ctx.fillStyle=q?tint(q.pressure):"#365461";ctx.fillRect(x,y,dx-seam,dy-seam);
    if (q) picks.push({x:x+dx/2,y:y+dy/2,id:q.face});
  }
  ctx.fillStyle="#bbd5df";
  ctx.fillText("無着色の面は非接触",w-16,off+dy*geo.rows+22);
  return Math.max(4,.53*Math.min(dx,dy));
}
function render() {
  scheduled=null;
  if (!geo) return;
  const w=canvas.clientWidth,h=canvas.clientHeight,dpr=Math.min(2,devicePixelRatio||1);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  ctx.setTransform(dpr,0,0,dpr,0,0);
  picks=[];
  const r=pair[side];
  const radius=flat?plot2d(r,w,h):plot3d(r,w,h);
  for (const [id,rank] of [[r.values.rank,true],[selected,false]]) {
    const t=picks.find(o=>o.id===id);
    if (t) marker(t.x,t.y,radius+(rank?0:3.5),rank);
  }
}
function draw() {if (!scheduled) scheduled=requestAnimationFrame(render);}
function orbit(a,b) {yaw+=a;tilt=Math.max(-1.55,Math.min(1.55,tilt+b));draw();}
function enlarge(f) {zoom=Math.min(3.5,Math.max(.24,zoom*f));draw();}
canvas.onpointerdown = e=>{
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,id:e.pointerId,yaw,tilt};
};
canvas.onpointermove=e=>{
  if (!drag || drag.id!==e.pointerId || flat) return;
  yaw=drag.yaw;tilt=drag.tilt;orbit(.008*(drag.x-e.clientX),.008*(e.clientY-drag.y));
};
canvas.onpointercancel=()=>drag=null;
canvas.onpointerup=e=>{
  if (drag?.id!==e.pointerId) return;
  if (Math.hypot(drag.x-e.clientX,drag.y-e.clientY)<5) {
    const dist=t=>Math.hypot(t.x-e.offsetX,t.y-e.offsetY);
    const q=picks.reduce((a,b)=>dist(a)<dist(b)?a:b);
    if (dist(q)<=16) pick(q.id);
  }
  drag=null;
};
canvas.onkeydown=e=>{
  const keys={ArrowLeft:[-.15,0],ArrowRight:[.15,0],ArrowUp:[0,.15],ArrowDown:[0,-.15]};
  if(!flat && keys[e.key]) {e.preventDefault();orbit(...keys[e.key]);}
};
$("plus").onclick=()=>enlarge(1.2);
$("minus").onclick=()=>enlarge(1/1.2);
$("reset").onclick=reset;
$("boneToggle").onchange=$("gridToggle").onchange=draw;
function pressed(id, attr, value) {
  $(id).querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset[attr]===value)));
}
$("tabs").onclick=e=>{
  if (!e.target.dataset.tab) return;
  flat=e.target.dataset.tab==="flat";
  pressed("tabs","tab",flat?"flat":"3d");
  $("tools").hidden=$("bone").hidden=flat;
  $("guide").textContent=flat?"マスを選んで面を追跡":"ドラッグで回転・点を選んで追跡";
  canvas.style.cursor=flat?"pointer":"grab";draw();
};
$("draw").onclick=e=>{
  if (!e.target.dataset.draw) return;
  side=Number(e.target.dataset.draw);
  pressed("draw","draw",String(side));refresh();
};
$("selection").onchange=()=>pick(sorted[Number($("selection").value)]);
$("prev").onclick=()=>pick(sorted[sorted.indexOf(selected)-1]);
$("next").onclick=()=>pick(sorted[sorted.indexOf(selected)+1]);
$("follow").onchange=()=>{if ($("follow").checked) refresh();};
$("ranking").onclick=e=>{
  const tr=e.target.closest("tr[data-id]");
  if (tr) pick(Number(tr.dataset.id));
};
$("csv").onclick=()=>{
  const lines=[["side","pose","angle_deg","spacing","layers","axis","end_source_layers","k_source_layers","P95_MPa",
    "rank_face","cut_MPa","margin_mm2","face","pressure_MPa","area_mm2","normal_N","center_x_mm","center_y_mm","center_z_mm",
    "peak_mm","samples","CT_triangles","sha256"].join(",")];
  pair.forEach((r,i)=>{
    for (const q of r.faces) lines.push([letters[i],geo.pose,geo.angle,geo.spacing,r.layers,r.mode,geo.layers[which(r,0)],geo.layers[which(r,2)],
      r.values.pressure,r.values.rank,r.values.cut,r.values.margin,q.face,q.pressure,q.area,q.load,...q.position,q.peak,q.samples,
      q.triangles.join(" "),r.source].join(","));
  });
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
  a.download="P95-"+geo.pose+"-"+geo.spacing+".csv";
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),10000);
};
$("terms").textContent="層分割は初期厚み方向です。「要素の辺」は各要素の基準辺に沿う長手方向を使い、両端の変位と接触剛性を別々に選べます。" +
   (groups.some(q=>q.series.length>8) ? "「親の方向」は粗い層の線維方向を引き継ぎ、「厚み中央」と「厚み積分点」は幅方向を基準辺側に保ち、厚み位置を替えます。「各積分点」は幅と厚みの両方で長手接線を評価します。これらの対照と追加の細分化では両端と剛性を細かい側の親解に固定しました。" : "");
$("series").innerHTML=options(groups,g=>label(g.geometry));
$("scores").className=$("choices").className="choice";
$("guide").textContent="ドラッグで回転・点を選んで追跡";
function start() {
  group=groups[Number($("series").value)];
  geo=group.geometry;
  maximum=Math.ceil(Math.max(...group.series.flatMap(r=>r.faces.map(q=>q.pressure)))*10)/10;
  $("range").textContent=fmt(maximum,1);
  side=0;
  pair=[group.series[0],group.series[7]];
  $("follow").checked=true;
  pressed("draw","draw","0");
  controls();reset();refresh();
}
$("series").onchange=$("origin").onclick=start;
new ResizeObserver(draw).observe(canvas);
start();
