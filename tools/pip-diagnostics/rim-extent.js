"use strict";
const $ = id => document.getElementById(id);
const all = q => Array.from(document.querySelectorAll(q));
const options = (data, f) => data.map((v,i) => '<option value="'+i+'">'+f(v,i)+'</option>').join("");
const captions=["長手","幅","厚さ"];
const fixed=(v,n=5)=>Number(v).toFixed(n);
const sci=(v,n=4)=>Number(v).toExponential(n);
const number=(v,n=5)=> v===0 ? "0" : v>=1e5 || Math.abs(v)<.001 ? sci(v,n-1) : String(+v.toPrecision(n));
const pct=v=>number(100*v)+"%";
const signed=n=>(n>1e-9?"+":"")+fixed(Math.abs(n)<1e-9?0:n,3);
const um3=(lo,hi)=>number(lo*1e9)+(lo===hi?"":" ～ "+number(hi*1e9));
const scale=(xs,k)=>xs.map(x=>k*x);
const add=(a,b)=>a.map((x,i)=>x+b[i]);
const diff=(a,b)=>a.map((x,i)=>x-b[i]);
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const mid=coords=>scale(coords.reduce(add,[0,0,0]),1/coords.length);
const point = (nodes,v) => {
  const [a,b,c]=v, shape=[(1-a)*(1-b),a*(1-b),a*b,(1-a)*b];
  return nodes.reduce((s,p,i)=>add(s,scale(p,shape[i%4]*(i<4?1-c:c))),[0,0,0]);
};
const bern=x=>[(1-x)**2,2*x*(1-x),x*x];
function ratio(cell,xyz) {
  const [u,v,w]=xyz.map(bern);
  let D=0,d=0,k=0;
  for(let i=0;i<3;i++) for(let j=0;j<3;j++) {
    const b=u[i]*v[j];
    for(let l=0;l<3;l++,k++) {
      const a=b*w[l];
      D+=cell.D[k]*a;
      d+=cell.d[k]*a;
    }
  }
  return d/D;
}
function color(a,b,t){
  return "rgb("+a.map((v,i)=>Math.round(v+(b[i]-v)*clamp(t))).join(",")+")";
}
const active=(type,value)=>all("[data-"+type+"]").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset[type]===value)));
let group, mesh, selected, row, site, layer, probe, pivot, pick=[];
let view="near", config="x", volume="initial", metric="shear_MPa", angle=.94, tilt=-.47;
const cellBy=id=>mesh.cells.find(c=>c.id===id);
const highest=()=>mesh.stations[order()];
const unit=()=>+$("limit").value;
const order=()=>+$("factor").value;
const fraction=c=>c.limits[unit()][1]/c.volume[0];
const lowerLabel=()=>group.common?"全格子で積分位置を統一":"各格子で積分区画を決定";
const setChoices=(id,n)=>{$(id).value=String(n);};
const label=g=>g.angle+"°　"+(g.material==="both"?"基質と線維を移行":"材料移行なし")+"　境界 "+g.boundary+"　"+(g.common?"共通積分":"各格子で積分");
const listName=c=>"要素 "+c.id+"　最小 J ≈ "+fixed(c.minimum[1],4)+(c.id===row.minimum_element?"　全体最小":"")+(c.id===row.peak_element?"　最大応力":"");
function setupSeries() {
  group=seriesData[+$("series").value];
  $("factor").innerHTML=options(group.factors,v=>v+" 倍");
  $("limit").innerHTML=options(group.limits,v=>"J < "+v);
  setChoices("limit",group.limits.indexOf(.1)<0?0:group.limits.indexOf(.1));
  setChoices("factor",group.factors.length-1);
  site=order();
  $("method").textContent=lowerLabel()+"。分割位置は骨側から数えた境界 "+group.boundary+" の両隣です。"+(group.angle===87 && group.factors.length===2?"8 倍は平衡に達せず、比較は 4 倍までです。":"");
  chooseMesh();
}
function chooseMesh(target="minimum") {
  mesh=group.meshes[order()];
  row=mesh.rows[unit()];
  const cells=[...mesh.cells].sort((a,b)=>a.minimum[1]-b.minimum[1]);
  $("which").innerHTML=cells.map(c=>'<option value="'+c.id+'">'+listName(c)+'</option>').join("");
  $("source").textContent="試行 "+row.trial+"　／　積分区画の照合値 "+row.plan.slice(0,16)+"…　／　力残差 "+sci(row.replay_force_N,2)+" N";
  if(target==="station")useStation(site);
  else selectCell(row.minimum_element);
}
function selectCell(id, position) {
  selected=cellBy(id);
  $("which").value=String(id);
  setProbe(position || selected.location);
  render();
}
function setProbe(v){
  probe=v.slice();
  layer=+$("axis").selectedIndex;
  $("offset").value=Math.round(probe[layer]*10000);
  pivot=point(selected[config],probe);
}
function useStation(i) {
  site=i;
  const t=mesh.stations[site];
  selectCell(t.element,t.local);
}
function metrics(){
  const r=row;
  const item=(label,body,note)=>"<article><span>"+label+"</span><b>"+body+"</b><span>"+note+"</span></article>";
  $("summary").innerHTML=item("圧縮域の初期体積　µm³",um3(r.initial_lower_mm3,r.initial_upper_mm3),"支持層に占める割合の上界 "+pct(r.initial_upper_fraction))+
    item("変形後の体積　µm³",um3(r.deformed_lower_mm3,r.deformed_upper_mm3),"条件を満たす積分点 "+r.gp_count.toLocaleString("ja-JP")+" 点")+
    item("最小 J",fixed(r.minimum_upper_J,6),"積分点に限ると "+fixed(r.minimum_gp_J,6))+
    item("最大せん断応力",fixed(r.peak_MPa,3)+" <small>MPa</small>","支持層の体積平均 "+fixed(r.mean_MPa,6)+" MPa");
  $("largest").disabled=r.initial_upper_mm3===0;
  const v=selected.limits[unit()];
  $("status").innerHTML="選択要素の最小 J　<strong>"+fixed(selected.minimum[1],6)+"</strong>　／　圧縮域の初期体積　<strong>"+um3(v[0],v[1])+" µm³</strong>";
  $("detail").textContent="要素 "+selected.id+" の材料座標　"+selected.range.map(([a,b],k)=>captions[k]+" "+fixed(a*100,4)+" ～ "+fixed(b*100,4)+"%").join("　／　")+"。厚さの 0% は骨側、100% は腱側。長手の 0% は付着開始面です。";
}
function tables(){
  const line=(a,k="td")=>a.map(s=>"<"+k+">"+s+"</"+k+">").join("");
  const head=a=>"<thead><tr>"+line(a,"th")+"</tr></thead>";
  $("volumes").innerHTML=head(["細分","下界 µm³","上界 µm³","点の和 µm³","点数"])+"<tbody>"+group.meshes.map((m,i)=>{
    const r=m.rows[unit()];
    return '<tr class="'+(i===order()?"on":"")+'">'+line(['<button data-go="'+i+'" aria-pressed="'+(i===order())+'">'+r.factor+'倍</button>',
      ...["lower","upper","gp"].map(k=>number(r[volume+"_"+k+"_mm3"]*1e9)),r.gp_count.toLocaleString("ja-JP")])+"</tr>";
  }).join("")+"</tbody>";
  const a=row[volume+"_lower_mm3"],b=row[volume+"_upper_mm3"];
  $("resolution").innerHTML=(volume==="initial"?"初期":"変形後")+"の支持層全体は <strong>"+fixed(row[volume+"_mm3"],7)+" mm³</strong>。"+(b>0?"圧縮域の体積の上下幅は上界の "+fixed(100*(1-a/b),3)+"%。":"この条件では該当する部分はありません。")+" 検査区画 "+row.boxes.toLocaleString("ja-JP")+" 個。"+firstShare();
  const name=metric==="shear_MPa"?"応力 MPa":metric==="J"?"体積比 J":"最小主伸長比";
  $("tracking").innerHTML=head([name,...group.factors.map(n=>"格子 "+n+"倍")])+"<tbody>"+group.factors.map((f,i)=>"<tr><td>"+f+"倍の点</td>"+
    group.meshes.map((m,j)=>'<td class="'+(i===j?"diag":"")+'"><button data-station="'+i+'" data-on="'+j+'" aria-pressed="'+(i===site&&j===order())+'">'+fixed(m.stations[i][metric],metric==="shear_MPa"?3:5)+"</button></td>").join("")+"</tr>").join("")+"</tbody>";
  const t=mesh.stations[site];
  $("contributions").innerHTML=group.factors[site]+"倍の最大点を "+row.factor+"倍で評価したせん断応力は <strong>"+fixed(t.shear_MPa,3)+" MPa</strong>。合成方向への寄与は、基質 "+signed(t.matrix_signed_MPa)+"、形状変化に対する追加抵抗 "+signed(t.distortion_signed_MPa)+"、線維 "+signed(t.fiber_signed_MPa)+" MPa。最小主伸長比 "+fixed(t.min_stretch,5)+"、位置の移動 "+number(t.movement_mm*1000)+" µm。";
}

function canvasInfo(el) {
  const w=el.clientWidth,h=el.clientHeight;
  const dpr=Math.min(2,window.devicePixelRatio||1);
  if(el.width!==Math.round(w*dpr)||el.height!==Math.round(h*dpr)){
    el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
  }
  const ctx=el.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
  ctx.font="12px system-ui,sans-serif";ctx.lineJoin="round";ctx.lineCap="round";
  return {w,h,ctx};
}
function line(ctx,pts,stroke,width,fill=null) {
  ctx.beginPath();ctx.moveTo(...pts[0]);pts.slice(1).forEach(p=>ctx.lineTo(...p));
  if(fill){ctx.closePath();ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}
}
const edges=[[0,1,2,3,0],[4,5,6,7,4],[0,4],[1,5],[2,6],[3,7]];
const faces=[[0,1,2,3],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];
function symbol(ctx,p,type){
  const [x,y]=p;ctx.beginPath();
  if(type==="peak"){
    ctx.moveTo(x,y-7);ctx.lineTo(x+7,y);ctx.lineTo(x,y+7);ctx.lineTo(x-7,y);ctx.closePath();
    ctx.fillStyle="#c64712";
  } else if(type==="minimum"){
    ctx.fillStyle="#6d3bb4";ctx.arc(x,y,5.5,0,2*Math.PI);
  } else {
    for (const v of ["white","#102c3c"]){
      const width=v==="white"?4:1.6;
      line(ctx,[[x-7,y],[x+7,y]],v,width);line(ctx,[[x,y-7],[x,y+7]],v,width);
    }
    return;
  }
  ctx.fill();ctx.lineWidth=1.6;ctx.strokeStyle="white";ctx.stroke();
}

function zoomSlab(nodes) {
  const X=selected.X;
  const side=Math.max(Math.hypot(...diff(X[1],X[0])),Math.hypot(...diff(X[4],X[0])));
  const span=Math.min(1,1.7*side/Math.hypot(...diff(X[3],X[0])));
  const left=clamp(probe[1]-span*.5,0,1-span);
  const right=left+span;
  const local=[[0,left,0],[1,left,0],[1,right,0],[0,right,0],
    [0,left,1],[1,left,1],[1,right,1],[0,right,1]];
  return {local,geom:local.map(v=>point(nodes,v)),left,right};
}
function surface(ctx,nodes,slab,rotate,project) {
  const quads=[],n=16;
  const local=slab.local;
  for(const face of faces) {
    const grid=[];
    for(let v=0;v<=n;v++)for(let u=0;u<=n;u++) {
      const f=u/n,g=v/n;
      const p=add(local[face[0]],add(scale(diff(local[face[1]],local[face[0]]),f),scale(diff(local[face[3]],local[face[0]]),g)));
      const pt=point(nodes,p);
      grid.push({point:project(pt),J:ratio(selected,p),z:rotate(pt)[2]});
    }
    for(let v=0;v<n;v++)for(let u=0;u<n;u++){
      const i=v*(n+1)+u;
      const points=[grid[i],grid[i+1],grid[i+n+2],grid[i+n+1]];
      const J=points.reduce((s,p)=>s+p.J,0)*.25;
      const tint=J<row.limit?color([145,39,36],[254,184,131],J/row.limit):
        color([207,231,237],[51,120,139],Math.log(J/row.limit)/Math.log(1.3/row.limit));
      quads.push({tint,z:points.reduce((s,p)=>s+p.z,0),pts:points.map(p=>p.point)});
    }
  }
  quads.sort((a,b)=>b.z-a.z);
  for(const q of quads)line(ctx,q.pts,q.tint,.75,q.tint);
}
function firstShare(){
  const v=mesh.cells.reduce((s,c)=>{
    const i=c.range[0][0]===0?0:2, a=c.limits[unit()];
    s[i]+=a[0];s[i+1]+=a[1];return s;
  },[0,0,0,0]);
  if(!v[1]&&!v[3])return "";
  const a=v[0]?100*v[0]/(v[0]+v[3]):0,b=v[1]?100*v[1]/(v[1]+v[2]):0;
  return " 圧縮域の初期体積のうち、付着開始面に接する最初の 1 列の割合は <strong>"+fixed(a,3)+(a===b?"":" ～ "+fixed(b,3))+"%</strong>。";
}

function scene(){
  const {w,h,ctx}=canvasInfo($("scene"));
  const whole=view==="rim";
  const wire=mesh.wire[config];
  const near=view==="near",slab=zoomSlab(selected[config]);
  const geom=near?slab.geom:selected[config];
  const co=Math.cos(angle),si=Math.sin(angle),ca=Math.cos(tilt),sa=Math.sin(tilt);
  const rotate=([x,y,z])=>[co*y+si*x,-ca*z-sa*(co*x-si*y),ca*(co*x-si*y)-sa*z];
  const extent=(whole?wire.flat():geom).map(rotate);
  const range=k=>{const v=extent.map(p=>p[k]);return [Math.min(...v),Math.max(...v)];};
  const [[x0,x1],[y0,y1]]=[range(0),range(1)];
  const zoom=Math.min((w-45)/Math.max(1e-10,x1-x0),(h-86)/Math.max(1e-10,y1-y0));
  const project=p=>{const [x,y]=rotate(p);return [(x-(x0+x1)*.5)*zoom+w/2,(y-(y0+y1)*.5)*zoom+h/2];};
  function drawCell(c,selectedCell) {
    const shape=c[config].map(project);
    const t=clamp((Math.log10(Math.max(fraction(c),1e-6))+5)/5);
    const tint=t<.5?color([245,220,200],[241,151,108],t*2):color([241,151,108],[173,48,40],t*2-1);
    if(fraction(c)>0) {
      ctx.globalAlpha=whole ? .48 : .16;
      for(const f of faces)line(ctx,f.map(i=>shape[i]),null,1,tint);
      ctx.globalAlpha=1;
    }
    const stroke=selectedCell?"#087a76":tint;
    for(const e of edges)line(ctx,e.map(i=>shape[i]),stroke,selectedCell?1.8:1.1);
    if(!selectedCell){
      const center=project(mid(c[config]));
      ctx.fillStyle=tint;ctx.beginPath();ctx.arc(...center,2.4,0,2*Math.PI);ctx.fill();
      pick.push({center,id:c.id,edges:edges.map(e=>e.map(i=>shape[i]))});
    }
  }
  pick=[];
  if(whole){
    for(const curve of wire)line(ctx,curve.map(project),"#a4bdc7",.72);
    const contacts=mesh.cells.filter(c=>fraction(c)>0 && c!==selected);
    contacts.sort((a,b)=>rotate(mid(b[config]))[2]-rotate(mid(a[config]))[2]);
    contacts.forEach(c=>drawCell(c,false));
  }
  if(near){
    surface(ctx,selected[config],slab,rotate,project);
    for(const e of edges)line(ctx,e.map(i=>project(geom[i])),"#19566190",1.1);
  } else drawCell(selected,true);
  if(!whole){
    const ij=[0,1,2].filter(v=>v!==layer);
    const points=[[0,0],[1,0],[1,1],[0,1]].map(pair=>{
      const v=probe.slice();ij.forEach((k,i)=>{v[k]=pair[i];});
      if(near&&layer===1)v[1]=(probe[1]-slab.left)/(slab.right-slab.left);
      return project(point(geom,v));
    });
    line(ctx,points,"#305a75",1.2,"#3c81ab30");
  }
  const inCrop=p=>!near||(p[1]>=slab.left&&p[1]<=slab.right);
  if(whole||(row.peak_element===selected.id&&inCrop(highest().local)))symbol(ctx,project(highest()[config]),"peak");
  if(whole||row.minimum_element===selected.id){
    const c=cellBy(row.minimum_element);
    if(inCrop(c.location))symbol(ctx,project(point(c[config],c.location)),"minimum");
  }
  symbol(ctx,project(pivot),"cross");
  const length=Math.min(110,w*.3)/zoom;
  const base=Math.pow(10,Math.floor(Math.log10(length)));
  const step=[5,2,1].map(v=>v*base).find(v=>v<=length)||base;
  line(ctx,[[15,h-22],[15,h-16],[15+step*zoom,h-16],[15+step*zoom,h-22]],"#23435a",1.2);
  ctx.fillStyle="#23435a";ctx.fillText(number(step*1000)+" µm",15,h-28);
  ctx.fillText((config==="X"?"初期形状":"変形後")+"　"+(whole?"自由壁と近傍":(near?"幅を切り出し　":"")+"要素 "+selected.id),14,22);
  ctx.textAlign="right";ctx.fillText("ドラッグで回転",w-13,h-15);
  $("scale").hidden=near;$("heat").hidden=!near;
  $("sceneKey").firstElementChild.hidden=near;
  $("explain").textContent=near?"要素幅の "+fixed(100*slab.left,3)+" ～ "+fixed(100*slab.right,3)+"% を実寸比で切り出しました。色は切り出した表面の J の標本、青枠は断面です。点と断面は奥側も透かして表示します。":"実寸比の平行投影。色は各要素の初期体積に占める圧縮域の割合の上界（対数目盛）です。要素全体が圧縮域とは限りません。"+(whole?"色付きの要素をクリックして選択できます。":"青枠は断面、＋は照会位置です。");
}
const dims=()=>[0,1,2].filter(i=>i!==layer);
let region;
function section(){
  const {w,h,ctx}=canvasInfo($("section"));
  const [i,j]=dims();
  const n=Math.floor(Math.min(w-75,h-65));
  const x=Math.max(40,Math.round(.5*(w-n)+7)),y=Math.round(.5*(h-n)-2);
  region={x,y,n};
  const img=document.createElement("canvas");
  img.width=n;img.height=n;
  const c=img.getContext("2d"),data=c.createImageData(n,n);
  const v=probe.slice();
  const limit=row.limit;
  // 点の行列式比。表示画素の平均は体積評価に用いない。
  const basis=Array.from({length:n},(_,k)=>bern(k/(n-1)));
  const poly=a=>{
    const E=bern(probe[layer]),b=new Array(9).fill(0);
    for(let k=0;k<27;k++){
      const m=[Math.floor(k/9),Math.floor(k/3)%3,k%3];
      b[m[i]*3+m[j]]+=a[k]*E[m[layer]];
    }
    return b;
  };
  const D=poly(selected.D),d=poly(selected.d);
  const value=(b,p,q)=>p[0]*(b[0]*q[0]+b[1]*q[1]+b[2]*q[2])+p[1]*(b[3]*q[0]+b[4]*q[1]+b[5]*q[2])+p[2]*(b[6]*q[0]+b[7]*q[1]+b[8]*q[2]);
  const hot0=[145,39,36],hot1=[254,184,131],cold0=[207,231,237],cold1=[51,120,139];
  for(let a=0,index=0;a<n;a++) for(let b=0;b<n;b++) {
    const p=basis[b],q=basis[n-1-a],J=value(d,p,q)/value(D,p,q);
    const hot=J<limit;
    const start=hot?hot0:cold0,end=hot?hot1:cold1;
    const t=hot?clamp(J/limit):clamp(Math.log(J/limit)/Math.log(1.3/limit));
    for(let k=0;k<3;k++)data.data[index++]=start[k]+t*(end[k]-start[k]);
    data.data[index++]=255;
  }
  c.putImageData(data,0,0);ctx.drawImage(img,x,y,n,n);
  ctx.strokeStyle="#5f8290";ctx.strokeRect(x-.5,y-.5,n+1,n+1);
  ctx.textAlign="center";ctx.fillStyle="#374e61";
  ctx.fillText(captions[i]+"方向　0 → 1",x+n*.5,y+n+22);
  ctx.save();ctx.translate(x-16,y+n*.5);ctx.rotate(-Math.PI/2);
  ctx.fillText(captions[j]+"方向　0 → 1",0,0);ctx.restore();
  const pos=u=>[x+u[i]*n,y+(1-u[j])*n];
  if(row.minimum_element===selected.id&&Math.abs(selected.location[layer]-v[layer])<1e-8)symbol(ctx,pos(selected.location),"minimum");
  if(row.peak_element===selected.id&&Math.abs(highest().local[layer]-v[layer])<1e-8)symbol(ctx,pos(highest().local),"peak");
  symbol(ctx,pos(v),"cross");
  const m=selected.range.map(([lo,hi],k)=>lo+(hi-lo)*v[k]);
  const J=ratio(selected,v);
  $("number").textContent=fixed(probe[layer],5);
  $("sectionInfo").innerHTML="<strong>J = "+fixed(J,7)+"</strong>　"+(J<limit?"J < "+limit+" の範囲内":"条件外")+"。各軸は要素内の 0 ～ 1 を等幅で表示。照会した材料点は "+m.map((z,k)=>captions[k]+" "+fixed(100*z,4)+"%").join("、")+"。";
}

function render(){
  metrics();tables();scene();section();
  for(const [k,v] of Object.entries({view,shape:config,vol:volume,metric}))active(k,v);
}
function updateProbe(){
  setProbe(probe);
  scene();section();
}
function csv(rows,filename){
  const keys=Object.keys(rows[0]);
  const quote=v=>'"'+String(v??"").replaceAll('"','""')+'"';
  const txt=[keys.map(quote).join(","),...rows.map(r=>keys.map(k=>quote(r[k])).join(","))].join("\r\n");
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob(["\uFEFF",txt],{type:"text/csv;charset=utf-8"}));
  link.download=filename+"-"+group.angle+"-"+group.boundary+".csv";
  document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
function bind(){
  $("series").innerHTML=options(seriesData,label);
  $("series").onchange=setupSeries;
  $("factor").onchange=()=>chooseMesh("station");
  $("limit").onchange=()=>{row=mesh.rows[unit()];render();};
  $("which").onchange=()=>selectCell(+$("which").value);
  $("lowest").onclick=()=>selectCell(row.minimum_element);
  $("peak").onclick=()=>useStation(order());
  $("largest").onclick=()=>selectCell(mesh.cells.reduce((a,b)=>a.limits[unit()][1]>=b.limits[unit()][1]?a:b).id);
  $("local").onclick=()=>selectCell(selected.id);
  $("cursor").onclick=()=>useStation(site);
  $("axis").onchange=updateProbe;
  $("offset").oninput=()=>{probe[layer]=+$("offset").value/10000;updateProbe();};
  $("download").onclick=()=>csv(group.meshes.flatMap(m=>m.rows),"volume");
  $("points").onclick=()=>csv(group.meshes.flatMap(m=>m.stations),"stations");
  $("reset").onclick=()=>{angle=.94;tilt=-.47;scene();};
  document.addEventListener("click",ev=>{
    const b=ev.target.closest("button");
    if(!b)return;
    const d=b.dataset;
    if(d.go!==undefined){setChoices("factor",d.go);chooseMesh("station");}
    if(d.station!==undefined){setChoices("factor",d.on);site=+d.station;chooseMesh("station");}
    if(d.view){view=d.view;render();}
    if(d.shape){config=d.shape;setProbe(probe);render();}
    if(d.metric){metric=d.metric;render();}
    if(d.vol){volume=d.vol;render();}
  });
  const three=$("scene"),flat=$("section");
  const coords=(el,ev)=>{const b=el.getBoundingClientRect();return [ev.clientX-b.left,ev.clientY-b.top];};
  const arrows={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]};
  three.onkeydown=e=>{
    const v=arrows[e.key];if(!v)return;
    e.preventDefault();angle+=.12*v[0];tilt+=.12*v[1];scene();
  };
  flat.onkeydown=e=>{
    const v=arrows[e.key];if(!v)return;
    e.preventDefault();dims().forEach((k,i)=>{probe[k]=clamp(probe[k]+v[i]*(e.shiftKey ? .05 : .005));});updateProbe();
  };
  let start=null;
  three.onpointerdown=e=>{
    start=[...coords(three,e),angle,tilt];
    three.setPointerCapture(e.pointerId);
  };
  three.onpointermove=e=>{
    if(!start)return;
    const [x,y]=coords(three,e);
    angle=start[2]+(x-start[0])*.012;tilt=start[3]-(y-start[1])*.012;scene();
  };
  three.onpointercancel=()=>{start=null;};
  three.onpointerup=e=>{
    if(!start)return;
    const [x,y]=coords(three,e);
    if(Math.hypot(x-start[0],y-start[1])<5){
      let best=12,id=null;
      for(const c of pick){
        for(const curve of c.edges)for(let i=1;i<curve.length;i++){
          const [a,b]=curve[i-1],dx=curve[i][0]-a,dy=curve[i][1]-b;
          const t=clamp(((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy||1));
          const score=Math.hypot(x-a-t*dx,y-b-t*dy);
          if(score<best){best=score;id=c.id;}
        }
      }
      if(id)selectCell(id);
    }
    start=null;
  };
  function inspect(e){
    const [a,b]=coords(flat,e);
    const [i,j]=dims();
    probe[i]=clamp((a-region.x)/region.n);
    probe[j]=1-clamp((b-region.y)/region.n);
    updateProbe();
  }
  flat.onpointerdown=e=>{flat.setPointerCapture(e.pointerId);inspect(e);};
  flat.onpointermove=e=>{if(flat.hasPointerCapture(e.pointerId))inspect(e);};
  window.addEventListener("resize",()=>{scene();section();});
  setupSeries();
}
bind();
