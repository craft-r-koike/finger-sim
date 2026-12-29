"use strict";
const $ = k=>document.getElementById(k);
const data=JSON.parse($("data").textContent);
const names={
 "総指伸筋の共通腱":"#f5a6ee","深指屈筋腱":"#ff875a","浅指屈筋腱":"#ebc762","中央索":"#63c5ff","側索":"#3fe0c4","終止腱":"#9ae677",
 "斜支靱帯":"#ff76a9","掌側板":"#59a2ff","側副靱帯":"#ffaf58","横支靱帯":"#c38deb","三角靱帯":"#6f8fde","滑車":"#b99afa"
};
const groups=["edc","fdp","fds","central","band","terminal","orl","plate","collateral","retinaculum","triangle","pulley"];
const label=k=>k.includes('collateral')?'collateral':k.includes('plate')?'plate':k.startsWith('a')?'pulley':k.split('_')[0];
const bone=k=>/^p[123]$/.test(k);
const color=k=>Object.values(names)[groups.indexOf(label(k))]??"#e3dac5";
$("keys").innerHTML=Object.entries(names).map(([n,c])=>'<span><i style="background:'+c+'"></i>'+n+'</span>').join("");
const ch=data.channels;
const fullSheath=!!data.meshes.sheath;
let regionSelect=null;
if(ch.fds_total_input_N){
  const parent=$("fds_each_input_N");
  parent.parentElement.firstChild.textContent="浅指屈筋腱 合計";
  parent.id="fds_total_input_N";
  if(ch.fds_radial_junction_N){
    const split=document.createElement("div");
    split.className="signals";
    split.innerHTML='<h2>浅指屈筋腱の分岐　計算値</h2>'+
      '<div>橈側束<b id="fds_radial_junction_N"></b></div>'+
      '<div>尺側束<b id="fds_ulnar_junction_N"></b></div>';
    document.querySelector("article .signals:nth-child(2)").after(split);
  }
}
if(fullSheath){
  document.querySelector("h1").firstChild.textContent="屈筋腱鞘 8 部位と総指伸筋　";
  document.title="屈筋腱鞘 8 部位と PIP・DIP の運動";
  regionSelect=document.createElement("select");
  regionSelect.setAttribute("aria-label","腱鞘の部位");
  for(const id of sheathIds.slice(0,8))regionSelect.add(new Option(id.toUpperCase(),id));
  regionSelect.value="a3";
  regionSelect.onchange=()=>draw();
  $("slide").replaceChildren(regionSelect,document.createTextNode(" "),$("fdp"));
  $("keys").lastChild.remove();
  sheathIds.forEach((id,k)=>{
    const tag=document.createElement("span");
    tag.innerHTML='<i style="background:'+sheathPalette[k]+'"></i>'+(id==="web"?"薄い鞘":id.toUpperCase());
    $("keys").append(tag);
  });
  $("note").textContent+="　A1 近位は仮の掌側板。浅指屈筋腱は分岐前の共通端を引く。白い短線は鞘の材料方向。";
}else if(ch.fds_total_input_N){
  document.querySelector("h1").firstChild.textContent="共通腱からの屈伸　／　2 か所の案内　";
  $("note").textContent+="　浅指屈筋腱と総指伸筋はそれぞれ共通端を引く。屈筋側は近位と中節の案内を用いた比較モデル。";
  $("slide").firstChild.textContent="深指屈筋腱と近位案内の累積滑走　";
}
const lateral=ch.band_radial_junction_N.map((r,j)=>r+ch.band_ulnar_junction_N[j]);
const peakLoad=Math.max(1,Math.ceil(Math.max(...ch.edc_input_N,...lateral,...ch.central_junction_N)));
const resistance=[[ch.pip_support_moment_N_mm,"#f6f9fa"],[ch.volar_plate_moment_N_mm,"#80baff"],[ch.pip_collaterals_moment_N_mm,"#ffb866"]];
const moments=resistance.flatMap(([v])=>v);
const peakMoment=Math.max(1,Math.ceil(Math.max(...moments)));
const lowMoment=Math.min(-.1*peakMoment,Math.min(...moments));
if(data.unloaded) $("flag").textContent="無荷重対照";
if(data.status!=="completed") $("flag").textContent="検証用・判定未達";
if(data.status==="failed") $("flag").textContent="未完了・収束区間のみ";
if(data.penetration){
  document.title="連続腱鞘 8 部位　／　貫入を許容した屈曲試験";
  document.querySelector("h1").firstChild.textContent="連続腱鞘 8 部位の屈曲　";
  $("flag").textContent=data.status==="failed"?"貫入許容・途中終了":"貫入許容・診断用";
  $("note").textContent="貫入は表示の打ち切りに使いません。腱と鞘の接触点における最大貫入と、鞘の要素角の最小体積比を表示。負の体積比は局所反転を示します。";
}
const verdict=$("flag").textContent;
if(data.first_excess_s!=null){
  $("note").textContent+="　鞘の表面貫入が許容値を初めて超えた保存時刻は "+(1000*data.first_excess_s).toFixed(3)+" ms。以降は診断用。";
}
const views=[...document.querySelectorAll('.pane')].map(p=>new ModelScene(...p.querySelectorAll('canvas'),()=>draw()));
let ready=false,i=0,pass=0,playing=false,elapsed=0,prev;
const total=data.times.length;
// 全保存状態から固定視野を作る。屈伸中も基節骨は画面上で静止する。
let low=Infinity,high=-Infinity;
function fullExtent(){
  for(const m of Object.values(data.meshes)){
    for(let j=2;j<m.coords.length;j+=3){
      low=Math.min(low,m.coords[j]);high=Math.max(high,m.coords[j]);
    }
  }
}
function annotate(view){
  const g=view.hud.getContext('2d');
  g.save();g.font='bold 16px sans-serif';g.textBaseline='middle';
  for(const [pt,name,color,dy] of [[[0,0,0],"PIP","#77dee7",-76],[data.pivot[i],"DIP","#f7bb82",57]]){
    const [x,y]=view.project(...pt),sgn=y<90?1:y>view.hud.clientHeight-102?-1:Math.sign(dy);
    const x1=x+40,y1=y+sgn*Math.abs(dy);
    g.beginPath();g.moveTo(x,y);g.lineTo(x1,y1);g.lineTo(x1+22,y1);
    g.lineWidth=3.3;g.strokeStyle="#06131d9e";g.stroke();g.lineWidth=1.1;g.strokeStyle=color;g.stroke();
    g.beginPath();g.arc(x,y,4.3,0,Math.PI*2);g.fillStyle="#09131d";g.fill();g.stroke();
    g.fillStyle="#09131de6";g.fillRect(x1+23,y1-12,44,24);
    g.fillStyle=color;g.fillText(name,x1+29,y1);
  }
  g.restore();
}
function trackMaterial(view,k,v,distal){
  const ids=data.meshes[k]?.tracker;
  if(!ids)return;
  const points=ids.map(id=>{
    const p=v.subarray(3*id,3*id+3);
    return view.project(...(distal?rotatePoint(...p,-data.pip[i]):p));
  });
  const g=view.hud.getContext("2d");
  g.save();
  if(points.length>1){
    g.beginPath();
    for(const [x,y] of points)g.lineTo(x,y);
    g.lineWidth=5;g.strokeStyle="#172739";g.stroke();
    g.lineWidth=2.6;g.strokeStyle="#ffe378";g.stroke();
  }
  for(const [x,y] of points.length>1?[points[0],points.at(-1)]:points){
    g.fillStyle="#ffe378";g.strokeStyle="#132031";g.lineWidth=2;
    g.beginPath();g.arc(x,y,points.length>1?4:6,0,Math.PI*2);g.fill();g.stroke();
  }
  g.restore();
}
$("scrub").max=total-1;
function setView(n){
  pass=n;
  const zoom=Math.min(data.penetration?.56:fullSheath?.65:.765,41/(high-low+8));
  const poses=[
    [[-.16,-.24,zoom],[.1,.13,1.86],[.11,-.84,1.6]],
    [[.13,.85,zoom*1.06],[.91,-.47,2.84],[.91,-.47,2.48]],
    [[.13,.85,zoom*1.06],[-.16,.55,1.85],[-.04,1.36,1.86]]
  ][n];
  views.forEach((s,k)=>{[s.yaw,s.pitch,s.zoom]=poses[k]});
  $("title").innerHTML=n?"背側と側索<span>基節骨を固定</span>":"全体像<span>基節骨を固定</span>";
  $("distal").innerHTML=(n===1?"DIP 掌側板・側副靱帯":"DIP 周囲")+"<span>中節骨を基準に表示</span>";
  $("dipSlide").style.display=n===1?"none":"block";
  $("dipSupport").style.display=n===1?"block":"none";
  $("zoom").innerHTML=["掌側の腱と滑車<span>PIP 周囲を拡大</span>","PIP 掌側板・側副靱帯<span>骨を透過、腱を非表示</span>","共通腱と三つの分岐<span>背側から拡大</span>"][n];
  $("side").textContent=["靱帯を拡大","分岐を拡大","掌側を拡大"][n];
  ["slide","support","junction"].forEach((k,j)=>$(k).style.display=j===n?"block":"none");
  $("branchTitle").style.display=n===1?"none":"block";
  $("supportTitle").style.display=n===1?"block":"none";
  if(document.body.classList.contains("glide"))filmView(n);
}

// 章ごとにカメラと注目組織だけを替える。骨・組織の座標、荷重、時刻は全章で共通。
function filmView(n){
  const chapters=["屈筋腱と終止腱の滑走","掌側板と側副靱帯の変形","総指伸筋からの張力分配"];
  const guide=fullSheath?"屈筋腱鞘 8 部位":"屈筋側の案内 2 か所";
  document.querySelector("header small").textContent="0"+(n+1)+"　/　03　　　右示指　・　FEBio　／　HEX8　　"+guide;
  document.querySelector("h1").firstChild.textContent=chapters[n]+"　";
  $("note").textContent=[
    "右の黄点は終止腱と深指屈筋腱の同じ節点を追跡。累積滑走は接触時の相対移動距離を法線荷重で重み付けして積算。",
    "黄線は掌側板の尺側縁。長さの変化は初期長に対する割合。下の数値は骨に返す弾性モーメントで屈曲方向が正。",
    "黄点は終止腱と中央索を追跡。総指伸筋と浅指屈筋腱は各共通端を牽引。分岐の軸力は変形から計算し、引張りが正。"
  ][n]+"　　負の関節角は過伸展。";
  const primary=views[0];
  primary.pitch=[-.28,.46,.86][n];
  primary.yaw=[-.11,.10,.15][n];
  primary.zoom=fullSheath?.67:.74;
  if(n===0){
    views[2].pitch=-.47;
    views[2].yaw=.05;
    views[2].zoom=1.60;
  }
  if(n===2)views[2].zoom=1.50;
}
async function unpack(m){
  const raw=Uint8Array.from(atob(m.xyz),c=>c.charCodeAt(0));
  const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  const a=new Int16Array(await new Response(stream).arrayBuffer()),size=m.n*3;
  if(a.length!==total*size)throw Error("座標数の不一致");
  for(let j=size;j<a.length;j++)a[j]+=a[j-size];
  m.coords=Float32Array.from(a,x=>x/data.scale);
  m.faces=new Uint32Array(m.faces);
  if(m.marks)m.marks=new Uint32Array(m.marks);
}
function geometry(m){
  const n=m.n*3,v=new Float32Array(n+(m.quad?.length??0)*3);
  v.set(m.coords.subarray(i*n,(i+1)*n));
  if(m.quad)m.quad.forEach((q,j)=>{
    for(const id of q)for(let a=0;a<3;a++)v[n+j*3+a]+=v[id*3+a]/4;
  });
  return v;
}
function items(pieces,focus){
  const out=[], translucent=[];
  for(const [k,p] of pieces){
    if(bone(k)&&!$('bone').checked)continue;
    if(focus===1&&pass===1&&!["p2","p3","dip_plate","dip_collateral_radial","dip_collateral_ulnar"].includes(k))continue;
    if(focus===1&&pass!==1&&!['p2','p3','triangle','band','terminal','plate','collateral','fdp','pulley','sheath'].includes(label(k)))continue;
    if(focus===2&&!pass&&!['p2','p1','plate','fdp','fds','pulley','sheath'].includes(label(k))&&!(fullSheath&&k==="p3"))continue;
    if(focus===2&&pass===1&&!["p1","p2","volar_plate","collateral_radial","collateral_ulnar"].includes(k))continue;
    if(focus===2&&pass===2&&!["edc","central","band","p1","retinaculum"].includes(label(k)))continue;
    const m=data.meshes[k];
    const v=focus===1?rotated(p,-data.pip[i]):p;
    if(k==="sheath"){
      translucent.push(...sheathItems(m,v,true,.76,sheathIds.indexOf(regionSelect.value)));
      continue;
    }
    if(focus!==0&&pass===1&&bone(k))translucent.push({v,f:m.faces,color:"#bed9f0",alpha:.16});
    else out.push({v,f:m.faces,color:color(k)});
    if(m.marks?.length)out.push({v,lines:m.marks,color:"#fff6da",alpha:.96,lift:.0015});
  }
  // 骨の最前面だけを半透明に合成するため、先に深度だけを書き込む。
  return out.concat(translucent.map(m=>({...m,alpha:0})),translucent);
}
function trace(id, curves, lo, hi, ticks){
  const {g,w,h}=canvas2d($(id));
  const x=t=>35+(w-50)*t/data.times.at(-1),y=a=>8+(h-30)*(hi-a)/(hi-lo);
  g.font="13px sans-serif";g.lineWidth=1;g.textAlign="left";
  g.fillStyle="#bbcfda";
  for (const z of ticks){
    g.strokeStyle=z===0?"#91aaba":"#405365";g.beginPath();g.moveTo(33,y(z));g.lineTo(w-14,y(z));g.stroke();
    if(id!=="plot"||z!==0)g.fillText(z,1,y(z)+4);
  }
  g.fillText("0",31,h-1);
  g.textAlign="right";g.fillText(Math.round(data.times.at(-1)*1000)+" ms",w-10,h-1);
  const t=x(data.times[i]);
  g.lineWidth=1.25;g.strokeStyle="#d7e6f3";g.beginPath();g.moveTo(t,2);g.lineTo(t,h-15);g.stroke();
  for(const [v,c] of curves){
    g.strokeStyle=g.fillStyle=c;g.lineWidth=2.4;
    g.beginPath();data.times.forEach((s,j)=>g.lineTo(x(s),y(v[j])));g.stroke();
    g.beginPath();g.arc(t,y(v[i]),4.2,0,Math.PI*2);g.fill();
  }
}
function draw(){
  if(!ready)return;
  $('scrub').value=i;
  const pieces=Object.entries(data.meshes).map(([k,m])=>[k,geometry(m)]);
  // 中節骨座標系での DIP 軸。節点の相対位置・変位は変えない。
  const target=rotatePoint(...data.pivot[i],-data.pip[i]);
  if(pass===1){target[0]+=1;target[2]-=2.2}
  const centers=[[0,0,(low+high)*.5],target,[[-5,0,-4],[1,0,-2.7],[-18,0,4]][pass]];
  if(data.penetration)centers[0][0]=-10;
  if(fullSheath && pass===0){
    const id=regionSelect.value,region=sheathIds.indexOf(id);
    const m=data.meshes.sheath,v=pieces.find(([k])=>k==="sheath")[1];
    const center=[0,0,0];
    let n=0;
    m.owners.forEach((k,j)=>{
      if(k!==region)return;
      for(const point of m.quad[j]){
        for(let a=0;a<3;a++)center[a]+=v[3*point+a];
        n++;
      }
    });
    if(n)centers[2]=center.map(x=>x/n);
    $("zoom").textContent=id.toUpperCase()+" 周囲　／　掌側の腱と腱鞘";
  }
  views.forEach((s,j)=>s.render(items(pieces,j),0,false,false,centers[j]));
  if(ch.volar_plate_edge_strain){
    const map=Object.fromEntries(pieces);
    trackMaterial(views[1],pass===1?"dip_plate":"terminal",map[pass===1?"dip_plate":"terminal"],true);
    const lower=["fdp","volar_plate","central"][pass];
    trackMaterial(views[2],lower,map[lower],false);
    if(pass===1){
      for(const [id,k,joint] of [["distal","dip_plate","DIP"],["zoom","volar_plate","PIP"]]){
        const strain=ch[k+"_edge_strain"][i]*100;
        $(id).innerHTML=joint+" 掌側板・側副靱帯<span style='color:#ffe378'>尺側縁 "+(strain>0?"+":"")+strain.toFixed(1)+"%</span>";
      }
    }
  }
  $("pip").textContent=data.pip[i].toFixed(1)+"°";
  $("dip").textContent=data.dip[i].toFixed(1)+"°";
  $("time").textContent=(data.times[i]*1000).toFixed(1)+" ms";
  if(data.first_excess_s!=null){
    $("flag").textContent=data.times[i]+1e-7>=data.first_excess_s?"診断用・貫入超過"+(data.status==="failed"?"・未完了":""):verdict;
  }
  if(data.penetration){
    const p=data.penetration;
    const info=document.querySelector(".pane .reading");
    info.style.color=p.corner[i]<=0?"#ffbc91":"#e8efff";
    info.textContent="最大貫入 "+p.gap[i].toFixed(3)+" mm　鞘の最小体積比 "+p.corner[i].toFixed(3)+(p.corner[i]<=0?"　局所反転":"");
  }
  for(const k of Object.keys(ch)){
      if(k.endsWith("_N")&&!k.startsWith("pulley_")){
        const decimals=k.startsWith("fds_")&&k.endsWith("_junction_N")?5:3;
        $(k).textContent=ch[k][i].toFixed(decimals).replace(/^-0\.0+$/,"0."+"0".repeat(decimals))+" N";
      }
  }
  $("fdp").textContent=fullSheath?sheathStatus(regionSelect.value,ch,i):data.channels.fdp_a3_slip_mm[i].toFixed(2)+" mm";
  $("terminal").textContent=data.channels.terminal_p2_slip_mm[i].toFixed(2)+" mm";
  $("travel").textContent=ch.central_junction_dx_mm[i].toFixed(2)+" mm";
  for(const [id,k] of [["plateMoment","volar_plate"],["ligamentMoment","pip_collaterals"],["dipPlate","dip_plate"],["dipLigament","dip_collaterals"]]){
    $(id).textContent=ch[k+"_moment_N_mm"][i].toFixed(3).replace("-0.000","0.000");
  }
  annotate(views[0]);
  trace("plot",[[data.pip,"#77dee7"],[data.dip,"#f7bb82"]],-35,100,[80,0,-10]);
  if(pass===1)trace("force",resistance,lowMoment,peakMoment,[peakMoment,0]);
  else trace("force",[[ch.edc_input_N,"#f5a6ee"],[ch.central_junction_N,"#63c5ff"],[lateral,"#3fe0c4"]],-.15,peakLoad,[peakLoad,0]);
}
function pause(){playing=false;$("play").textContent="再生"}
function seek(j){i=j;elapsed=data.times[j];draw()}
function tick(t){
  if(!playing)return;
  elapsed+=(t-prev)*data.times.at(-1)/11000;prev=t;
  while(i<total-1&&data.times[i+1]<=elapsed)i++;
  draw();
  if(i<total-1)requestAnimationFrame(tick);else pause();
}
$("play").onclick=()=>{
  if(playing)return pause();
  if(i===total-1)seek(0);
  prev=performance.now();playing=true;$("play").textContent="一時停止";requestAnimationFrame(tick);
};
$("scrub").oninput=e=>{pause();seek(+e.target.value)};
if(data.first_excess_s!=null){
  const j=data.times.findIndex(t=>t+1e-7>=data.first_excess_s);
  if(j>=0)$("jump").add(new Option("腱鞘の貫入超過　"+(1000*data.times[j]).toFixed(3)+" ms",j));
}
for (const key of ["pip","dip"]) {
  const values=data[key], peak=values.indexOf(Math.max(...values));
  const end=values.indexOf(Math.min(...values.slice(peak)),peak);
  for (const [description,j] of [["最大屈曲",peak],["最大伸展",end]]) {
    if(fullSheath && (data.unloaded || (description==="最大伸展" && end===peak)))continue;
    $("jump").add(new Option(key.toUpperCase()+" "+description+"  "+values[j].toFixed(2)+"°",j));
  }
}
$("jump").onchange=e=>{
  if(e.target.value==="")return;
  pause();seek(+e.target.value);e.target.selectedIndex=0;
};
for(const id of ["plot","force"]) $(id).onclick=e=>{
  const box=e.target.getBoundingClientRect();
  const t=(e.clientX-box.left-35)/(box.width-50)*data.times.at(-1);
  pause();seek(data.times.reduce((k,v,j)=>Math.abs(v-t)<Math.abs(data.times[k]-t)?j:k,0));
};
$("bone").onchange=draw;
$("reset").onclick=()=>{setView(pass);draw()};
$("side").onclick=()=>{setView((pass+1)%3);draw()};
window.addEventListener("resize",draw);
Promise.all(Object.values(data.meshes).map(unpack)).then(()=>{
  ready=true;fullExtent();setView(0);seek(0);pause();$("play").disabled=false;
  window.showState=(j,n=0)=>{if(n!==pass)setView(n);seek(j)};
});
