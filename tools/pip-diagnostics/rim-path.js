"use strict";
const $=id=>document.getElementById(id);
const orange="#b94519",teal="#007a76",faceNames=["長手","幅","厚さ"];
const material={plain:"移行なし",matrix:"基質",fiber:"線維",both:"基質と線維"};
const fmt=(x,k=3)=>(x!==0 && Math.abs(x)<Math.pow(10,-k))?x.toExponential(2):x.toFixed(k);
const mapMode=v=>v==="cubic"?"両端を細分":"通常";
const maxIndex=s=>s.frames.reduce((best,v,i,fs)=>v.lower_MPa>fs[best].lower_MPa?i:best,0);
function label(s){
 const path=s.refined?"再平衡後の往復":s.cycle?"元の往復":s.begin==="zero"?"無負荷から途中まで":s.reverse?"屈曲側を逆に追跡":"伸展側を追跡";
 const angles=s.cycle?"0° → 90° → 0°":s.frames[0].angle+"° → "+s.frames.at(-1).angle+"°";
 return (s.outer?"外縁を含む両側":s.bonded?(s.ridges?"両側と稜":"両側"):"自由側")+"　"+material[s.material]+"　長手 "+s.tip+"　"+path+"　"+angles;
}
const coordinate=(fs,j)=>fs.length===1 ? .5 : (fs[j].step-fs[0].step)/(fs.at(-1).step-fs[0].step);
function nearest(fs,a){
 return fs.reduce((k,_,i)=>Math.abs(coordinate(fs,i)-a)<Math.abs(coordinate(fs,k)-a)?i:k,0);
}
function intervalInfo(s,f){
 $("sweep").hidden=!s.coverage;
 if(!s.coverage)return;
 const n=s.frames.length-1,extra=s.frames.filter(v=>!Number.isInteger(v.step)).length;
 $("sweep").dataset.failed=String(!s.refined&&!!s.failed.length);
 $("sweepSummary").textContent=s.refined?
   "再平衡後　"+extra+" 姿勢を追加し、全 "+n+" 区間で重なりの上限が 10⁻⁶ mm 以下。壁面を含む往復の仕事誤差は "+fmt(s.work.wall*100,4)+"%。":
   "元の往復　"+(n+1)+" 姿勢を検査。姿勢間を直線でつないだ "+n+" 区間のうち "+s.failed.length+" 区間が不合格です。";
 const q=f.interval, first=s.frames[index-1];
 const selected=s.refined&&!Number.isInteger(f.step)?"追加した釣り合い姿勢。":"";
 if(q){
   const state=q.passed?"上限 "+q.upper.toExponential(4)+" mm":q.lower>1e-6?"下限 "+q.lower.toExponential(4)+" mm が許容値を超過":"上限が未確定";
   $("sweepHere").textContent=selected+first.angle+"° → "+f.angle+"° の重なりは "+state+"。体積比の下限は中央索 "+fmt(q.tendon_J,4)+"、支持層 "+fmt(q.support_J,4)+"。";
   const rows=[];
   for(const [side,name] of [["free","自由側"],["attached","接着側"]]){
     for(const [kind,desc] of [["hex","立体"],["mixed","混合"],["display","表示"]]){
       const a=q.areas[side+"_"+kind];
       rows.push([name,desc,a.lower.toExponential(4),a.upper.toExponential(4),({within:"範囲内",exceeded:"超過",unresolved:"未確定"})[a.status]]);
     }
   }
   table("sweepBounds",["側","面","下限 mm","上限 mm","判定"],rows.map(r=>[r[4]==="範囲内"?"":"chosen",r]));
 }else $("sweepHere").textContent="往復の開始姿勢です。";
 $("sweepDetails").hidden=!q;
 const jump=$("sweepJump");
 jump.hidden=!s.failed.length;
 jump.textContent=s.refined?"次の追加姿勢":"次の不合格区間";
 jump.onclick=()=>{
   const target=a=>s.refined?!Number.isInteger(a.step):s.failed.includes(a.step);
   const j=s.frames.findIndex((v,i)=>i>index&&target(v));
   go(j<0?s.frames.findIndex(target):j);
 };
 const k=series.findIndex(v=>v.source===s.source&&Boolean(v.refined)!==Boolean(s.refined));
 const other=$("sweepOther");
 other.hidden=k<0;other.textContent=s.refined?"元の姿勢で比較":"再平衡した往復で比較";
 other.onclick=()=>{$("case").selectedIndex=k;$("case").dispatchEvent(new Event("change"))};
}

let seriesIndex=0,index=series[0].cycle?maxIndex(series[0]):series[0].frames.length-1,side="maximum",az=.3,el=.53;
const cur=()=>series[seriesIndex], current=()=>cur().frames[index];
const minmax=(q,a,b)=>Math.max(a,Math.min(b,q));
function canvas(id){
 const c=$(id),w=c.clientWidth,h=c.clientHeight,r=Math.min(devicePixelRatio||1,3);
 if(c.width!==Math.round(w*r)||c.height!==Math.round(h*r)){c.width=Math.round(w*r);c.height=Math.round(h*r)}
 const ctx=c.getContext("2d");
 ctx.setTransform(r,0,0,r,0,0);ctx.clearRect(0,0,w,h);
 ctx.lineJoin="round";ctx.lineCap="round";ctx.font="12px -apple-system,sans-serif";
 return {ctx,w,h};
}
function line(ctx,points,color,width=1,dash=[]){
 ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));
 ctx.lineWidth=width;ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
}
function badge(ctx,p,a,shared){
 ctx.beginPath();ctx.arc(p[0],p[1],a?5:shared?9:6,0,Math.PI*2);
 ctx.fillStyle=a?orange:"white";ctx.fill();ctx.lineWidth=a?1.6:3;ctx.strokeStyle=a?"white":teal;ctx.stroke();
}
function graph(){
 const {ctx,w,h}=canvas("graph"), fs=cur().frames;
 const l=49,r=w-20,b=h-34,t=19;
 const raw=Math.max(.001,...fs.map(f=>f.upper_MPa)),power=10**Math.floor(Math.log10(raw));
 const hi=Math.ceil(raw/power*2)*power/2;
 const u=j=>l+coordinate(fs,j)*(r-l),v=y=>b-(b-t)*y/hi;
 if(cur().coverage)for(let j=1;j<fs.length;j++){
   const q=fs[j].interval;
   if(q&&(!q.passed||cur().refined&&cur().failed.includes(Math.ceil(fs[j].step)))){
     ctx.fillStyle=q.passed?"#ceece9":"#ffdecb";ctx.fillRect(u(j-1),t,u(j)-u(j-1),b-t);
   }
 }
 ctx.fillStyle="#4c636d";ctx.textAlign="right";
 for(let k=0;k<=4;k++){
   let y=hi*k/4;
   line(ctx,[[l,v(y)],[r,v(y)]],"#dce6e8");
   ctx.fillText(String(+y.toPrecision(3)),l-8,v(y)+4);
 }
 const cuts=Math.min(fs.length,w>440?7:4);
 ctx.textAlign="center";
 for(let j=0;j<cuts;j++){
   const i=nearest(fs,j/Math.max(1,cuts-1));
   ctx.fillText(fs[i].angle+"°",u(i),b+23);
 }
 const peak=fs.findIndex(f=>f.step===cur().peak);
 if(peak>0&&peak<fs.length-1){
   line(ctx,[[u(peak),t],[u(peak),b]],"#b6c9cc",1,[3,3]);
   ctx.fillText("90°",u(peak),13);
 }
 line(ctx,[[u(index),t],[u(index),b]],"#758a90",1);
 for(const [key,c,d] of [["lower_MPa",orange,[]],["fixed_MPa",teal,[6,5]]]){
   const points=fs.map((a,i)=>[u(i),v(a[key])]);
   line(ctx,points,c,2.4,d);
   if(fs.length<=22)for(let j=0;j<points.length;j++){ctx.fillStyle=c;ctx.beginPath();ctx.arc(...points[j],2.9,0,2*Math.PI);ctx.fill()}
 }
 const f=current();
 badge(ctx,[u(index),v(f.fixed_MPa)],false,Math.abs(v(f.lower_MPa)-v(f.fixed_MPa))<5);
 badge(ctx,[u(index),v(f.lower_MPa)],true);
}
function draw(){
 const {ctx,w,h}=canvas("solid"),f=current(),rest=$("rest").checked;
 const geo=rest?cur().reference:f;
 const xyz=rest?"reference_mm":"current_mm";
 const p=f.maximum.witness[xyz],q=f.fixed.witness[xyz];
 const sa=Math.sin(az),ca=Math.cos(az),se=Math.sin(el),ce=Math.cos(el);
 const proj=([x,y,z])=>[y*ca-x*sa,-(x*ca+y*sa)*se-z*ce,(x*ca+y*sa)*ce-z*se];
 const all=[...geo.wall.flat(),...geo.roof.flat(),p,q].map(proj);
 const ends=k=>{let t=all.map(v=>v[k]);return [Math.min(...t),Math.max(...t)]};
 const [L,R]=ends(0),[T,B]=ends(1);
 const s=Math.min((w-42)/(R-L),(h-54)/(B-T));
 const pos=A=>{let [x,y]=proj(A);return [(x-(L+R)/2)*s+w/2,(y-(T+B)/2)*s+(h-9)/2]};
 const cells=[];
 for(const [g,wall] of [[geo.roof,false],[geo.wall,true]]){
  for(let i=0;i<g.length-1;i++)for(let j=0;j<g[i].length-1;j++){
   const e=[g[i][j],g[i][j+1],g[i+1][j+1],g[i+1][j]];
   cells.push({pts:e.map(pos),depth:e.reduce((u,z)=>u+proj(z)[2],0),wall});
  }
 }
 for(const {pts,wall} of cells.sort((a,b)=>b.depth-a.depth)){
  ctx.beginPath();pts.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
  ctx.fillStyle=wall?"#b3d6cf":"#dfebef";ctx.fill();ctx.lineWidth=wall?.47:.7;ctx.strokeStyle=wall?"#538883aa":"#6b909f91";ctx.stroke();
 }
 line(ctx,geo.wall.at(-1).map(pos),"#21475a",1.6);
 const shared=Math.hypot(...pos(p).map((x,i)=>x-pos(q)[i]))<9;
 badge(ctx,pos(q),false,shared);badge(ctx,pos(p),true);
 const size=[1,.5,.2,.1,.05,.01].find(t=>t*s<Math.min(95,w*.29))||.01;
 ctx.fillStyle="#244251";ctx.textAlign="left";ctx.font="11px -apple-system,sans-serif";
 line(ctx,[[13,h-15],[13+size*s,h-15]],"#244251",2);
 ctx.fillText(size+" mm",18+size*s,h-11);
 ctx.textAlign="right";ctx.fillText("ドラッグで回転",w-11,h-11);
}
function paint(){graph();draw()}
function camera(n){
 const views={iso:[.3,.53],front:[0,0],top:[0,Math.PI/2]};
 if(n) [az,el]=views[n];
 for(const p of $("camera").children)p.setAttribute("aria-pressed",String(p.dataset.view===n));
 draw()
}
let anchor;
$("solid").onpointerdown=e=>{anchor=[e.clientX,e.clientY,az,el];e.target.setPointerCapture(e.pointerId)};
$("solid").onpointermove=e=>{if(!anchor)return;az=anchor[2]+.012*(anchor[0]-e.clientX);el=minmax(anchor[3]+.012*(e.clientY-anchor[1]),-1.57,1.57);camera()};
$("solid").onpointerup=$("solid").onpointercancel=$("solid").onlostpointercapture=()=>{anchor=undefined};
$("solid").onkeydown=e=>{if(!e.key.startsWith("Arrow"))return;e.preventDefault();az+=.14*((e.key==="ArrowRight")-(e.key==="ArrowLeft"));el=minmax(el+.14*((e.key==="ArrowUp")-(e.key==="ArrowDown")),-1.57,1.57);camera()};
$("graph").onpointerdown=e=>{let b=e.target.getBoundingClientRect();go(nearest(cur().frames,(e.clientX-b.left-49)/(b.width-69)))};
for(const p of $("camera").children)p.onclick=()=>camera(p.dataset.view);
$("rest").onchange=update;
function table(id,head,rows){
 const wrap=$(id);wrap.replaceChildren();
 if(!rows.length){wrap.textContent="この点は共有面にありません。";return}
 const t=document.createElement("table");
 const tr=t.createTHead().insertRow();
 for(const h of head){const a=document.createElement("th");a.scope="col";a.textContent=h;tr.append(a)}
 const body=t.createTBody();
 for(const [style,items] of rows){
  const row=body.insertRow();row.className=style;
  for(const entry of items)row.insertCell().textContent=entry;
 }
 wrap.append(t)
}
function details(){
 const f=current(),g=f[side];
 for(const p of $("side").children)p.setAttribute("aria-pressed",String(p.dataset.side===side));
 const coord=g.point.map(v=>fmt(100*v,3)+"%");
 $("where").textContent="付着の始まりから "+coord[0]+"　／　幅 "+coord[1]+"　／　骨からの深さ "+coord[2]+"。最小主伸長比は、変形で最も短くなる方向の長さの比です。";
 table("limits",["要素番号","せん断 MPa","軸応力 MPa","体積比 J","最小主伸長比","長手軸の伸長比"],g.sides.map(v=>{
   const match=v.element===f.maximum_element&&(side==="maximum"||f.kind!=="moved");
   const fixed=v.element===f.fixed_element&&(side==="fixed"||f.kind!=="moved");
   const title=v.element+(match?"　最大":"")+(fixed?"　基準":"");
   return [match?"chosen":fixed?"baseline":"",[title,fmt(v.shear_MPa),fmt(v.axial_MPa),fmt(v.J,5),fmt(v.stretches[2],5),fmt(v.length,5)]]
 }));
 const rules=g.faces[0]?.quadrature||[],sel=$("rule"),old=sel.value;
 sel.replaceChildren(...rules.map((q,i)=>new Option(mapMode(q.mapping)+"　"+q.order+" × "+q.order,i)));
 sel.disabled=!rules.length;
 sel.value=old!==""&&Number(old)<rules.length?old:String(rules.length-1);
 table("faces",["要素の組","隣の方向","面積 mm²","点での差 MPa","平均 MPa","二乗平均平方根 MPa","合力差 N"],g.faces.map(p=>{
  const q=p.quadrature[Number(sel.value)];
  return ["",[p.first+" / "+p.second,faceNames[p.axis],q.area_mm2.toExponential(3),fmt(p.traction_jump_MPa),fmt(q.mean_MPa,4),fmt(q.rms_MPa,4),q.net_N.toExponential(3)]]
 }));
}
function metric(id,x,unit="MPa"){
 const s=document.createElement("span");s.textContent=unit;
 $(id).replaceChildren(fmt(x)," ",s);
}
const exchange=series[0].exchange;
const effectNames={matrix:"基質の物性",fiber:"引張線維の物性",motion:"変形の違い",station:"最大点の移動"};
const signed=(x,n=4)=>(x>0?"+":"")+fmt(x,n);
const node=(type,text)=>{const e=document.createElement(type);if(text!=null)e.textContent=text;return e};
if(exchange){
 const pairs=exchange.samples[0].effects;
 $("changePair").replaceChildren(...pairs.map((e,j)=>new Option(material[e.first]+" → "+material[e.second],j)));
 $("changePair").value="2";
 $("changePair").onchange=contrast;
 $("commonTime").onclick=()=>go(cur().frames.findIndex(f=>f.step===Math.floor(current().step)));
 $("exchangeCsv").onclick=()=>{
    const cols=Object.keys(pairs[0]),extra=Object.keys(exchange.samples[0].response);
    const lines=[["step","time_s","angle_deg",...cols,...extra,"source_sha256"].join(",")];
    for(const r of exchange.samples)for(const pair of r.effects){
        const f=cur().frames.find(f=>f.step===r.step);
        lines.push([r.step,r.time,f.angle,...cols.map(k=>pair[k]),...extra.map(k=>r.response[k]),exchange.sha].join(","));
    }
    downloadTable("attachment-materials.csv",lines);
 };
}
function downloadTable(name,lines){
 const url=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
 const a=node("a");a.href=url;a.download=name;a.click();
 setTimeout(()=>URL.revokeObjectURL(url),1500);
}
if(exchange?.samples[0].extent){
 $("extent").hidden=false;
 $("configuration").onchange=$("limit").onchange=contrast;
 $("largestVolume").onclick=()=>{
   const s=cur(),j=exchange.sources.indexOf(s.source);
   const hi=q=>q.extent[j][+$("limit").value][$("configuration").value+"_upper_mm3"];
   const best=exchange.samples.reduce((a,b)=>hi(b)>hi(a)?b:a);
   if(hi(best)>0)go(s.frames.findIndex(v=>v.step===best.step));
 };
 $("extentCsv").onclick=()=>{
    const cols=Object.keys(exchange.samples[0].extent[0][0]);
    const lines=[["step","time_s","angle_deg","material",...cols,"source_sha256"].join(",")];
    for(const r of exchange.samples){
       const f=cur().frames.find(f=>f.step===r.step);
       for(const [j,values] of r.extent.entries()){
          const key=series.find(s=>s.source===exchange.sources[j]).material;
          for(const row of values)lines.push([r.step,r.time,f.angle,key,...cols.map(k=>row[k]),exchange.sha].join(","));
       }
    }
    downloadTable("attachment-volume.csv",lines);
 };
}
function showVolume(point,cases){
 if(!point.extent)return;
 const config=$("configuration").value,k=+$("limit").value;
 const volume=x=>x===0?"0":(x*1e9).toPrecision(4);
 const interval=(a,b)=>a===b?volume(a):volume(a)+" 〜 "+volume(b);
 const rows=point.extent.map(series=>series[k]),sel=exchange.sources.indexOf(cur().source);
 const own=rows[sel],hasVolume=exchange.samples.some(c=>c.extent[sel][k][config+"_upper_mm3"]>0);
 $("largestVolume").disabled=!hasVolume;
 $("volumeRows").replaceChildren(...rows.map((r,j)=>{
    const div=node("div"),lo=r[config+"_lower_mm3"],hi=r[config+"_upper_mm3"];
    if(j===sel)div.className="selected";
    div.append(node("small",material[series[cases[j]].material]),node("strong",interval(lo,hi)+" µm³"),
       node("small","積分点の集計　"+volume(r[config+"_gp_mm3"])+" µm³"),
       node("small","該当する積分点　"+r.gp_count),
       node("small","最小 J の要素　"+r.minimum_element),
       node("small","最大せん断の要素　"+r.peak_element));
    return div;
 }));
 $("volumeNote").textContent=material[cur().material]+"　最大せん断の要素に含まれる圧縮域は "+
    interval(own[config+"_peak_lower_mm3"],own[config+"_peak_upper_mm3"])+" µm³。応力最大点の J は "+
    fmt(own.peak_J,5)+"、支持層の全積分点での最小 J は "+fmt(own.minimum_gp_J,5)+" です。";
}
function contrast(){
 const s=cur(),f=current();
 $("contrast").hidden=!exchange||!exchange.sources.includes(s.source);
 if($("contrast").hidden)return;
 const added=!Number.isInteger(f.step);
 $("extraTime").hidden=!added;$("commonValues").hidden=added;
 if(added)return;
 const point=exchange.samples[f.step],e=point.effects[+$("changePair").value];
 $("comparisonTime").textContent=(f.step<s.peak?"屈曲側":f.step===s.peak?"折り返し":"伸展側")+" "+fmt(f.angle,1)+"°　"+fmt(point.time,4)+" s";
 const chosen=exchange.sources.map(src=>series.findIndex(t=>t.source===src&&!!t.refined===!!s.refined));
 const cases=chosen.map((k,j)=>k<0?series.findIndex(t=>t.source===exchange.sources[j]):k);
 showVolume(point,cases);
 const data=cases.map(k=>series[k].frames.find(z=>z.step===f.step));
 const peak=Math.max(...data.map(v=>v.lower_MPa));
 $("materials").replaceChildren(...data.map((v,j)=>{
   const btn=node("button"),target=series[cases[j]],track=node("span"),bar=node("i");
   btn.setAttribute("aria-pressed",String(target.source===s.source));
   btn.onclick=()=>{$("case").value=String(cases[j]);$("case").dispatchEvent(new Event("change"))};
   bar.style.width=(peak>0?v.lower_MPa/peak*100:0)+"%";track.append(bar);
   btn.append(node("small",material[target.material]),node("strong",fmt(v.lower_MPa,4)),track,
     node("small","平均 "+fmt(v.average_MPa,4)),node("small","体積比の下限 "+fmt(v.minimum_J,4)));
   return btn;
 }));
 $("sumChange").textContent="最大値の差　"+signed(e.change_MPa)+" MPa";
 const parts=Object.keys(effectNames);
 const scale=Math.max(...parts.map(k=>Math.abs(e[k+"_MPa"])));
 $("effectRows").replaceChildren(...parts.map(k=>{
    const row=node("div"),track=node("span"),bar=node("b"),label=node("div"),value=e[k+"_MPa"];
    track.className="deviation";
    const size=scale>0?Math.abs(value)*50/scale:0;
    bar.style.left=(value<0?50-size:50)+"%";bar.style.width=size+"%";
    bar.style.background=value<0?teal:orange;
    track.append(bar);
    label.append(node("strong",signed(value)),node("small",signed(e[k+"_min_MPa"],3)+" 〜 "+signed(e[k+"_max_MPa"],3)));
    row.append(node("span",effectNames[k]),track,label);
    return row;
 }));
 $("effectNote").textContent="単位は MPa。青緑は減少、橙は増加です。各項は同じ姿勢で条件を入れ替えたときの寄与です。独立した4回の力の測定ではありません。";
 const r=point.response;
 $("jointEffect").textContent="両方 − 基質 − 線維 ＋ 移行なし は "+signed(r.interaction_MPa,5)+" MPa。応力の上下界を含めると "+signed(r.interaction_lower_MPa,5)+" 〜 "+signed(r.interaction_upper_MPa,5)+" MPa です。";
}
function update(){
 const s=cur(),f=current(),last=s.frames.length-1,pred=s.predictions[String(f.step)];
 $("scrub").max=last;$("scrub").value=index;
 $("step").textContent=(f.step>s.peak?"伸展":f.step===s.peak?"折り返し":f.angle===0?"予荷重":"屈曲")+" "+f.angle+"°　 "+(index+1)+" / "+(last+1);
 $("prev").disabled=!index;$("next").disabled=index===last;
 metric("max",f.lower_MPa);metric("fixed",f.fixed_MPa);metric("diff",Math.max(0,f.lower_MPa-f.fixed_MPa));metric("volume",f.minimum_J,"");
 $("maxlabel").textContent="要素 "+f.maximum_element+"　上下限差 "+(f.upper_MPa-f.lower_MPa).toExponential(1);
 $("fixedlabel").textContent="要素 "+f.fixed_element+"　同じ材料点";
 $("which").textContent=({fixed:"点も要素側も同じ",other_side:"同じ点の別の要素側",moved:"最大となる材料点が移動"})[f.kind];
 $("mean").textContent="平均せん断 "+fmt(f.average_MPa,4)+" MPa";
 $("unit").textContent=$("rest").checked?"初期形状":"現在の形状";
 $("position").textContent=(f.kind==="other_side"?"二つの印は同じ点に重なります。":f.kind==="moved"?"両点の距離は初期形状で "+fmt(f.reference_distance_mm,4)+" mm、現在 "+fmt(f.current_distance_mm,4)+" mm。":"二つの評価点は一致しています。")+"　濃い線は接着の始まりです。";
 $("trend").textContent=(s.begin==="zero"?"無負荷から計算した順です。":s.reverse?"90°から屈曲側の姿勢を逆順に解いています。":"90°から伸展側の姿勢を順に解いています。")+"　グラフを選ぶと、その姿勢での位置と数値を確認できます。";
 if(s.coverage&&s.failed.length)$("trend").textContent+=" 色帯は"+(s.refined?"姿勢を追加した区間。":"基準を満たさなかった区間。");
 intervalInfo(s,f);
 $("range").dataset.bonded=String(Boolean(s.bonded));
 $("range").textContent=s.bonded?"自由側と接着側 "+s.bonded+" 列を同時に探索し、反力を解き直しています。"+(s.outer?" 厚さ方向の壁の辺と中央索の側縁、節点から壁への射影を含みます。":s.screened?" 接着側の横辺は実際の投影範囲も照合しています。":""):"旧条件の診断用です。自由側だけを探索したため、接着側での重なりを見逃す場合があります。";
 $("meta").textContent="長手の細分 "+s.tip+" 回、厚さの表層の細分 "+s.depth+" 回。中央索・支持層の積分は "+s.rules.join(" / ")+"、支持の区画を分ける比は "+s.ratio+"。"+(s.cycle?"往復の全保存姿勢を検査しました。"+(s.coverage?"":"姿勢間の重なりは別に確認が必要です。"):"局所の履歴で、全往復の判定には使いません。");
 $("check").textContent="保存番号 "+f.step+"、自由節点の力の残差 "+f.force_N.toExponential(3)+" N、反復 "+f.iterations+" / 32 回。"+(pred?(String(pred).startsWith("secant")?"前の2姿勢から予測しました。":"端面変位を "+pred+" 分割した補助反復を含みます。"):"")+" 0 回は保存済みの参照姿勢または初期姿勢です。";
 $("source").textContent="計算履歴 SHA-256　"+s.source;
 contrast();details();paint()
}
function go(i){
 index=minmax(i,0,cur().frames.length-1);update();
}
$("case").replaceChildren(...series.map((s,i)=>new Option(label(s),i)));
$("case").onchange=()=>{
 const f=current(),prior=cur();seriesIndex=Number($("case").value);
 const j=cur().frames.findIndex(v=>v.step===f.step);
 const k=cur().frames.findIndex(v=>v.angle===f.angle);
 $("rule").replaceChildren();
 go(j>=0?j:prior.source===cur().source?nearest(cur().frames,coordinate(prior.frames,index)):k>=0?k:cur().cycle?maxIndex(cur()):cur().frames.length-1)
};
$("peak").onclick=()=>go(maxIndex(cur()));
$("prev").onclick=()=>go(index-1);$("next").onclick=()=>go(index+1);
$("scrub").oninput=e=>go(Number(e.target.value));
for(const p of $("side").children)p.onclick=()=>{side=p.dataset.side;details()};
$("rule").onchange=details;
window.addEventListener("resize",paint);
camera("iso");update();
function openContrast(){
 const candidates=series.filter(s=>exchange.sources.includes(s.source)&&s.material==="fiber");
 const target=candidates.find(s=>s.refined)||candidates[0];
 const peak=target.frames.filter(f=>Number.isInteger(f.step)).reduce((a,b)=>b.lower_MPa>a.lower_MPa?b:a);
 $("case").selectedIndex=seriesIndex=series.indexOf(target);
 $("rule").replaceChildren();
 const k=exchange.samples[0].effects.findIndex(e=>e.first==="plain"&&e.second==="fiber");
 if(k>=0)$("changePair").selectedIndex=k;
 if(!$("extent").hidden)$("extent").open=true;
 go(target.frames.indexOf(peak));
 $("contrast").focus({preventScroll:true});
 $("contrast").scrollIntoView({block:"start"});
}
if(exchange){
 $("compareMaterials").hidden=false;
 $("compareMaterials").onclick=openContrast;
 if(location.hash==="#materials")openContrast();
}
