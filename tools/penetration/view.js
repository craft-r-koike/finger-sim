"use strict";
const $=key=>document.getElementById(key);
const state=JSON.parse($("data").textContent);
const separated=state.status==="verified";
const last=state.time_s.length-1;
const names=Object.keys(state.meshes);
const colors={p1:"#e9dfca",p2:"#f0e6ce",p3:"#f4ead4",fdp:"#ff794b",fds:"#f5c659",central:"#65c6ff",band:"#4fddc4",edc:"#f49ada",terminal:"#9be582",plate:"#739ff3",collateral:"#feab52",triangle:"#89aadd",orl:"#fc7db3",retinaculum:"#cd92f6"};
const label=k=>k.includes("collateral")?"collateral":k.includes("plate")?"plate":k.split("_")[0];
const scenes=Array.from(document.querySelectorAll(".pane"),p=>new ModelScene(...p.querySelectorAll("canvas"),draw));
let j=0,ready=false,playing=false,elapsed=0,prev=0;
$("method").textContent=state.native?"FEBio 4.13 R5　／　途中終了・保存済みの全状態":"独立した数値積分　／　FEBio 入力形状・近似解";
$("note").textContent=state.native?
 (state.status==="failed"?"貫入量で打ち切らず、最後の保存点まで表示。次の増分で求解不能。":"貫入許容で全保存点を表示。")+"最小体積比は全軟部組織での値。負のとき要素角が局所反転。":
 "貫入許容・診断用　　FEBio 本体の収束解ではありません。接触の近似と有限回の補正を使用。局所反転と力の残差があり、荷重の定量評価には使用できません。";
if(separated){
 $("method").textContent="連続膜の標準形状　／　接触障壁を使った独立の動解析";
 $("status").style.background="#123f40";
 $("status").style.color="#96f1d7";
 $("gapName").textContent="腱と鞘の離隔（三角形面）";
 $("forceName").textContent="屈筋腱から鞘への合力";
 $("gapTitle").textContent="腱と鞘の最小離隔（µm）";
 $("note").textContent="筋腱荷重による受動屈曲。離隔の表示上限は "+state.cutoff_um+" µm。保存点間も元の曲面の交差と要素の体積を検査。接触圧は実測と未照合。";
 state.gap_um=state.sheath_gap_mm.map(g=>1000*g);
}
for(const [tag,hue] of [...Object.entries({深指屈筋腱:colors.fdp,浅指屈筋腱:colors.fds,総指伸筋:colors.edc,中央索:colors.central,側索:colors.band,終止腱:colors.terminal,掌側板:colors.plate,側副靱帯:colors.collateral}),...sheathIds.map((key,i)=>[i===8?"薄い鞘":key.toUpperCase(),sheathPalette[i]])]){
 const node=document.createElement("span");node.innerHTML='<i style="background:'+hue+'"></i>'+tag;
 $("key").append(node);
}
async function unpack(m){
 const compressed=Uint8Array.from(atob(m.xyz),a=>a.charCodeAt(0));
 const stream=new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip"));
 const Format=state.bits===32?Int32Array:Int16Array;
 const delta=new Format(await new Response(stream).arrayBuffer());
 const n=m.n*3;
 if(delta.length!==n*(last+1))throw Error("保存時刻と組織座標の数が違います");
 for(let k=n;k<delta.length;k++)delta[k]+=delta[k-n];
 m.position=Float32Array.from(delta,x=>x/state.scale);
 m.faces=new Uint32Array(m.faces);
 if(m.marks)m.marks=new Uint32Array(m.marks);
}
function points(m){
 const count=3*m.n;
 const v=new Float32Array(count+3*(m.quad?.length||0));
 v.set(m.position.subarray(j*count,(j+1)*count));
 m.quad?.forEach((verts,t)=>{
  for(const id of verts)for(let a=0;a<3;a++)v[count+3*t+a]+=v[3*id+a]/4;
 });
 return v;
}
function panel(k,body,center){
 const normal=[],other=[];
 for(const [name,v0] of Object.entries(body)){
  const g=label(name);
  if(g.startsWith("p")&&name.length===2&&!$("bones").checked)continue;
  if(k===1&&!["p2","p3","plate","collateral","sheath","fdp","terminal","triangle","band"].includes(g))continue;
  if(k===2&&!["p1","p2","plate","sheath","fdp","fds","collateral"].includes(g))continue;
  const v=k===1?rotated(v0,-state.pip_deg[j]):v0;
  const m=state.meshes[name];
  if(g==="sheath"){
   other.push(...sheathItems(m,v,$("fiber").checked,$("clear").checked?.39:.83,-1));
  }else{
   normal.push({v,f:m.faces,color:colors[g]||"#bbc9dd"});
   if(m.marks?.length)normal.push({v,lines:m.marks,color:"#fff7d8",alpha:.95,lift:.001});
  }
 }
 const view=scenes[k];
 view.render(normal.concat(other),0,false,false,center);
 const ctx=view.hud.getContext("2d");
 ctx.save();
 if(k===0){
  for(const [point,s,c] of [[[0,0,0],"PIP","#72e3ef"],[state.pivot[j],"DIP","#ffbf7c"]]){
   const [x,y]=view.project(...point);
   const dest=y<104?y+65:s==="PIP"?y-68:y<view.hud.clientHeight-103?y+60:y-60;
   const dir=x+109>view.hud.clientWidth?-1:1, box=x+dir*55-(dir<0?48:0);
   ctx.strokeStyle=c;ctx.lineWidth=1.5;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+dir*33,dest);ctx.lineTo(x+dir*55,dest);ctx.stroke();
   ctx.fillStyle="#102333";ctx.fillRect(box,dest-14,48,28);
   ctx.fillStyle=c;ctx.font="bold 17px sans-serif";ctx.fillText(s,box+7,dest+6);
   ctx.beginPath();ctx.arc(x,y,4,0,Math.PI*2);ctx.fill();ctx.strokeStyle="#0c1525";ctx.stroke();
  }
 }else if(k===2){
  const pos=3*state.meshes.fdp.tracker[0];
  const [x,y]=view.project(...body.fdp.subarray(pos,pos+3));
  ctx.fillStyle="#ffe274";ctx.strokeStyle="#111b24";ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);ctx.fill();ctx.stroke();
 }
 ctx.restore();
}
function graph(id,curves,max,ticks){
 const {g,w,h}=canvas2d($(id));
 const x=t=>37+(w-58)*t/state.time_s[last], y=a=>6+(h-34)*(1-a/max);
 g.font="14px sans-serif";g.fillStyle="#acbfd3";g.textAlign="right";
 for(const tick of ticks){
   g.fillText(tick,30,y(tick)+5);g.strokeStyle=tick===80?"#7692ae":"#364b60";g.beginPath();g.moveTo(36,y(tick));g.lineTo(w-15,y(tick));g.stroke();
 }
 g.fillText((state.time_s[last]*1000).toFixed(1)+" ms",w-10,h-4);g.fillText("0",41,h-4);
 const tx=x(state.time_s[j]);
 g.lineWidth=1.5;g.strokeStyle="#cadaef";g.beginPath();g.moveTo(tx,2);g.lineTo(tx,h-25);g.stroke();
 for(const [values,c] of curves){
  g.lineWidth=2.6;g.strokeStyle=g.fillStyle=c;
  g.beginPath();state.time_s.forEach((t,i)=>g.lineTo(x(t),y(values[i])));g.stroke();
  g.beginPath();g.arc(tx,y(values[j]),4.6,0,Math.PI*2);g.fill();
 }
}
function draw(){
 if(!ready)return;
 const body=Object.fromEntries(names.map(k=>[k,points(state.meshes[k])]));
 panel(0,body,[-10,0,-11]);
 panel(1,body,rotatePoint(...state.pivot[j],-state.pip_deg[j]));
 panel(2,body,[-5,0,-5.5]);
 for(const [id,key,d,unit] of [["clock","time_s",2," ms"],["pip","pip_deg",2,"°"],["dip","dip_deg",2,"°"],["fdp","fdp_N",3," N"],["fds","fds_total_N",3," N"],["edc","edc_N",3," N"],["gap","sheath_gap_mm",3," mm"],["force","sheath_normal_N",3," N"],["corner","minimum_corner",3,""]]){
   $(id).textContent=(state[key][j]*(id==="clock"?1000:1)).toFixed(d)+unit;
 }
 const bad=state.minimum_corner[j]<=0;
 $("corner").style.color=bad?"#ffaf88":"#fcfcfc";
 $("status").textContent=separated?"交差・反転なし":"貫入許容　／　"+(bad?"要素角に反転あり":state.native?"診断用":"補助計算・未収束");
 if(separated)$("gap").textContent=(state.gap_um[j]>=state.cutoff_um?"≥ ":"")+state.gap_um[j].toFixed(2)+" µm";
 $("scrub").value=j;
 graph("rom",[[state.pip_deg,"#72e3ef"],[state.dip_deg,"#ffbf7c"]],Math.max(100,...state.pip_deg,...state.dip_deg),[0,40,80]);
 const high=separated?state.cutoff_um:Math.max(.1,Math.ceil(10*Math.max(...state.sheath_gap_mm))/10);
 graph("depth",[[separated?state.gap_um:state.sheath_gap_mm,"#ec99cf"]],high,[0,+(high/2).toFixed(2),high]);
}
function reset(palm=false){
 const poses=[[0,palm?-1.32:-.53,.56],[.15,-.17,1.55],[.10,-.57,1.64]];
 scenes.forEach((scene,k)=>[scene.yaw,scene.pitch,scene.zoom]=poses[k]);draw();
}
function pause(){playing=false;$("play").textContent="再生"}
function seek(i){j=i;elapsed=state.time_s[i];draw()}
function tick(now){
 if(!playing)return;
 elapsed+=(now-prev)*state.time_s[last]/14000;
 prev=now;
 while(j<last && state.time_s[j+1]<=elapsed)j++;
 draw();
 if(j===last)pause();else requestAnimationFrame(tick);
}
$("play").onclick=()=>{
 if(playing)return pause();
 if(j===last)seek(0);
 prev=performance.now();playing=true;$("play").textContent="一時停止";requestAnimationFrame(tick);
};
$("scrub").max=last;$("scrub").oninput=e=>{pause();seek(+e.target.value)};
$("reset").onclick=()=>reset();
$("palm").onclick=()=>reset(true);
for(const id of ["fiber","clear","bones"])$(id).onchange=draw;
for(const [name,values] of [["PIP",state.pip_deg],["DIP",state.dip_deg]]){
 const hit=values.findIndex(a=>a>=80);
 if(hit>=0)$("jump").add(new Option(name+" 80°到達",hit));
 $("jump").add(new Option(name+" 最大屈曲",values.indexOf(Math.max(...values))));
}
if(separated){
 const hit=state.pip_deg.findIndex((p,i)=>p>=80&&state.dip_deg[i]>=80);
 if(hit>=0)$("jump").add(new Option("両関節 80°到達",hit));
 $("jump").add(new Option("最小離隔",state.gap_um.indexOf(Math.min(...state.gap_um))));
}else $("jump").add(new Option("最大貫入",state.sheath_gap_mm.indexOf(Math.max(...state.sheath_gap_mm))));
$("jump").onchange=e=>{if(e.target.value==="")return;pause();seek(+e.target.value);e.target.selectedIndex=0};
window.addEventListener("resize",()=>reset());
Promise.all(Object.values(state.meshes).map(unpack)).then(()=>{ready=true;reset();window.frameAt=k=>seek(k)});
