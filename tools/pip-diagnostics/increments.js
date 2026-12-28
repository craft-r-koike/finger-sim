"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
const axes=[
  {key:"fdp_t",name:"FDP 厚さ",symbol:"●",color:"#1264ac"},
  {key:"fdp_w",name:"FDP 幅",symbol:"◆",color:"#007263"},
  {key:"fdp_l",name:"FDP 長手",symbol:"■",color:"#b35516"},
  {key:"a3_t",name:"A3 厚さ",symbol:"▲",color:"#854e9a"}
];
const options=(list,toLabel)=>list.map(x=>'<option value="'+x+'">'+toLabel(x)+'</option>').join("");
const poseName=x=>(x[0]==="f"?"屈曲 ":"伸展 ")+x.slice(1)+"°";
const num=(x,d=4)=>x==null?"—":x.toFixed(d).replace("-","−");
const sign=(x,d=4)=>x==null?"—":(x>0?"+":"")+num(x,d);
const cls=x=>x>0?"asc":x<0?"desc":"";
const pair=(a,b,digits)=>num(a,digits)+' <span class="arrow">→</span> '+num(b,digits);
const cell=(caption,value)=>'<span><span class="cardtag">'+caption+'</span>'+value+'</span>';
const title=labels=>'<div class="grid head"><b>分割の方向</b><span>'+labels.join("</span><span>")+"</span></div>";
const levels=[1,2,4,8];
let selected=0;
$("pose").innerHTML=options(data.context.poses,poseName);
if(data.context.poses.includes("e73"))$("pose").value="e73";
$("scale").innerHTML=options(data.scales,s=>s+" 倍");
$("scale").disabled=data.scales.length===1;
$("scopeLabel").hidden=data.scales.length<2;
$("ref").textContent="元の立体　"+data.context.parent+"　/　XPLT の SHA-256　"+data.context.xplt;
function arrange(pose,k) {
  const subset=data.increments.filter(x=>x.pose===pose&&x.scale===k);
  return axes.map(a=>levels.map(n=>subset.find(x=>axes.every(b=>x[b.key]===(a===b?n:1)))));
}
function lineGraph(series,i0,i1) {
  const values=series.flat().map(r=>r.p95_MPa);
  const high=Math.max(...values),low=Math.min(...values);
  const tick=Math.max(.05,Math.ceil((high-low)/4/.05)*.05);
  const min=Math.max(0,Math.floor(low/tick)*tick),max=Math.max(min+tick*2,Math.ceil(high/tick)*tick);
  const X=k=>69+k*137, Y=v=>225-(v-min)/(max-min)*201;
  let content='<rect x="'+(X(i0)-13)+'" y="14" width="'+(X(i1)-X(i0)+26)+'" height="220" rx="7" fill="#f3f7f6"/>';
  const text=(x,y,str,anchor)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+str+'</text>';
  for(let n=0;n<=Math.round((max-min)/tick);n++){
    const v=min+n*tick,y=Y(v);
    content+='<path stroke="#d6e1df" d="M54 '+y+'h440"/>'+text(46,y+5,num(v,2),"end");
  }
  levels.forEach((n,j)=>{ content+=text(X(j),255,n+" 倍","middle"); });
  const draw=axes.map((_,i)=>i).sort((a,b)=>(a===selected)-(b===selected));
  for(const i of draw) {
    const a=axes[i], x=series[i];
    const xy=x.map((p,j)=>[X(j),Y(p.p95_MPa)]);
    content+='<g stroke="'+a.color+'" fill="'+a.color+'" opacity="'+(i===selected?1:.72)+'"><polyline points="'+xy.map(p=>p.join(",")).join(" ")+'" stroke-width="'+(i===selected?3.3:1.7)+'" fill="none"/>';
    xy.forEach(([u,v],j)=>{
      const shape=['<circle r="5"/>','<path d="M0 -6 L6 0 0 6 -6 0Z"/>','<rect x="-4.6" y="-4.6" width="9.2" height="9.2"/>','<path d="M0 -6 L5.8 4.2 -5.8 4.2Z"/>'][i];
      content+='<g transform="translate('+u+','+v+')" stroke="white" stroke-width="1.3"><title>'+a.name+'　'+levels[j]+' 倍　'+num(x[j].p95_MPa)+' MPa</title>'+shape+'</g>';
    });
    content+="</g>";
  }
  $("graph").innerHTML='<svg viewBox="0 0 508 267" role="img" aria-label="分割倍率ごとの面圧 P95。'+axes.map((a,i)=>a.name+' '+series[i].map(q=>num(q.p95_MPa)).join('、')).join('。')+'">'+content+'</svg>';
  $("legend").innerHTML=axes.map((a,i)=>'<button data-axis="'+i+'" aria-pressed="'+(i===selected)+'" style="--c:'+a.color+'"><span><i>'+a.symbol+'</i>'+a.name+'</span><b class="'+cls(series[i][i1].p95_MPa-series[i][i0].p95_MPa)+'">'+sign(series[i][i1].p95_MPa-series[i][i0].p95_MPa,3)+'</b></button>').join("");
}
function compare(a,b,e,ax,start,end) {
  $("target").textContent=ax.name;
  $("span").textContent=start+" → "+end+" 倍";
  $("big").innerHTML='<div class="price"><strong>'+pair(a.p95_MPa,b.p95_MPa,4)+'</strong><b class="'+cls(e.delta_MPa)+'">'+sign(e.delta_MPa)+' MPa</b></div>';
  const row=(title,unit,k,d=4)=>'<div class="metric"><span>'+title+'<small>'+unit+'</small></span><b>'+pair(a[k],b[k],d)+'</b></div>';
  $("measure").innerHTML=row("法線荷重","N","normal_N")+row("接触面積","mm²","area_mm2")+row("P95 面番号","","face_id",0)
    +row("A3 の応力との差","MPa","all_q4_mapped_primary_abs_diff_MPa")
    +row("FDP の応力との差","MPa","all_q4_mapped_secondary_abs_diff_MPa");
  const err=Math.max(...[a,b].map(x=>Math.abs(x.rank_q8_pressure_MPa-x.p95_MPa)));
  $("note").textContent=(e.switched?"P95 を担う面が交代しました。":"同じ面が P95 を担います。")+"2 条件で元の順位面を区間 4 点と 8 点で積分した差は最大 "+err.toExponential(2)+" MPa。応力との差は接触域全体での絶対差の面積平均です。";
}
function bars(effects) {
  const labels=["荷重","面積","同じ面での偏り","面の交代","P95 の差"];
  const keys=["load_part_MPa","area_part_MPa","profile_part_MPa","selection_part_MPa","delta_MPa"];
  const peak=Math.max(1e-12,...effects.flatMap(r=>keys.map(k=>Math.abs(r[k]??0))));
  $("terms").innerHTML=title(labels)+effects.map((r,i)=>{
    let s='<div class="grid'+(i===selected?' selected':'')+'"><b>'+axes[i].name+'</b>';
    keys.forEach((k,j)=>{
      const v=r[k],size=Math.abs(v||0)*50/peak;
      const html=v==null?"—":'<span class="'+cls(v)+'">'+sign(v)+'<span class="mark"><i style="width:'+size+'%;left:'+(v>=0?50:50-size)+'%"></i></span></span>';
      s+=cell(labels[j],html);
    });
    return s+"</div>";
  }).join("")+(effects.some(r=>!r.shared)?'<p class="help">— は交代前後で同じ面の圧力を定められない項目です。</p>':"");
}
function orderEffects(pose,k) {
  if(!data.paths)return;
  $("joint").hidden=false;
  const all=data.scales.length>1&&$("scope").value==="both";
  const rows=data.paths.filter(r=>r.pose===pose&&r.scale===(all?null:k));
  const top=rows[0];
  $("jointText").textContent="全ての方向で 1 倍から 2 倍へ。"+(all?"法線係数も 2 倍に変更。":"法線係数は "+k+" 倍に固定。")+"P95 は "+num(top.before_MPa)+" → "+num(top.after_MPa)+" MPa。"+top.orders+" 通りの変更順で、各項の寄与の平均と範囲を示します。単位は MPa です。";
  const peak=Math.max(1e-12,...rows.flatMap(r=>[Math.abs(r.min_MPa),Math.abs(r.max_MPa)]));
  const x=n=>50+50*n/peak;
  const labels=["最小","平均","最大","範囲と平均","面の交代"];
  $("paths").innerHTML=title(labels)+rows.map(r=>{
    const name=axes.find(a=>a.key===r.axis)?.name??"法線係数";
    const bar='<span class="mark"><i style="left:'+x(r.min_MPa)+'%;width:'+(x(r.max_MPa)-x(r.min_MPa))+'%"></i><em style="left:calc('+x(r.mean_MPa)+'% - 2px)"></em></span>';
    return '<div class="grid intervals"><b>'+name+'</b>'+[sign(r.min_MPa),'<b>'+sign(r.mean_MPa)+'</b>',sign(r.max_MPa),bar,r.changes+' / '+r.edges+' 組'].map((v,i)=>cell(labels[i],v)).join("")+'</div>';
  }).join("");
}
function historyRows(pose,k) {
  const find=r=>data.increments.find(x=>x.pose===pose&&x.scale===k&&x.trial===r.first);
  const rows=(data.history||[]).filter(r=>r.pose===pose&&find(r));
  $("history").hidden=!rows.length;
  const cols=["単独増分","往復","差"];
  $("loops").innerHTML='<div class="grid head loop"><b>分割</b><span>'+cols.join("</span><span>")+"</span></div>"+rows.map(r=>{
    const config=find(r);
    const label=axes.filter(a=>config[a.key]!==1).map(a=>a.name+" "+config[a.key]+" 倍").join("・")||"基準";
    return '<div class="grid loop"><b>'+label+'</b>'+[num(r.first_p95_MPa,5),num(r.second_p95_MPa,5),Math.abs(r.delta_MPa)<1e-5?r.delta_MPa.toExponential(2):sign(r.delta_MPa,5)].map((v,i)=>cell(cols[i],v)).join("")+"</div>";
  }).join("");
}
function update() {
  const pose=$("pose").value,k=Number($("scale").value);
  const [start,end]=$("level").value.split(",").map(Number),i0=levels.indexOf(start),i1=levels.indexOf(end);
  const series=arrange(pose,k);
  const effects=series.map(x=>data.effects.find(r=>r.pose===pose&&r.first===x[i0].trial&&r.second===x[i1].trial));
  $("caption").textContent=poseName(pose)+"　/　A3 上の共通区画";
  lineGraph(series,i0,i1);
  compare(series[selected][i0],series[selected][i1],effects[selected],axes[selected],start,end);
  bars(effects);
  orderEffects(pose,k);
  historyRows(pose,k);
}
$("legend").addEventListener("click",event=>{
  const button=event.target.closest("button");
  if(!button)return;
  selected=Number(button.dataset.axis);
  update();
  $("legend").children[selected].focus({preventScroll:true});
});
for(const id of ["pose","scale","level","scope"])$(id).addEventListener("change",update);
update();
