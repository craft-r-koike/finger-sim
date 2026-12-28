"use strict";
const $ = k=>document.getElementById(k);
const data=JSON.parse($("data").textContent);
const names={
 "深指屈筋腱":"#ff875a","浅指屈筋腱":"#ebc762","中央索":"#63c5ff","側索":"#3fe0c4","終止腱":"#9ae677",
 "斜支靱帯":"#ff76a9","掌側板":"#59a2ff","側副靱帯":"#ffaf58","横支靱帯":"#c38deb","三角靱帯":"#6f8fde","滑車":"#b99afa"
};
const groups=["fdp","fds","central","band","terminal","orl","plate","collateral","retinaculum","triangle","pulley"];
const label=k=>k.includes('collateral')?'collateral':k.includes('plate')?'plate':k.startsWith('a')?'pulley':k.split('_')[0];
const bone=k=>/^p[123]$/.test(k);
const color=k=>Object.values(names)[groups.indexOf(label(k))]??"#e3dac5";
$("keys").innerHTML=Object.entries(names).map(([n,c])=>'<span><i style="background:'+c+'"></i>'+n+'</span>').join("");
const muscle=[["fdp","深指屈筋腱"],["fds_each","浅指屈筋腱 各束"],["central","中央索"],["lateral_total","側索 合計"]];
$("loads").innerHTML=muscle.map(([k,n])=>'<div>'+n+'<b id="'+k+'_force"></b></div>').join("");
if(data.status!=="completed") $("flag").textContent="検証用・判定未達";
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
  g.save();g.font='bold 15px Segoe UI';g.textBaseline='middle';
  for(const [pt,name,color,dy] of [[[0,0,0],"PIP","#77dee7",-76],[data.pivot[i],"DIP","#f7bb82",57]]){
    const [x,y]=view.project(...pt),sgn=y<90?1:y>view.hud.clientHeight-102?-1:Math.sign(dy);
    const x1=x+40,y1=y+sgn*Math.abs(dy);
    g.beginPath();g.moveTo(x,y);g.lineTo(x1,y1);g.lineTo(x1+22,y1);
    g.lineWidth=3.3;g.strokeStyle="#06131d9e";g.stroke();g.lineWidth=1.1;g.strokeStyle=color;g.stroke();
    g.beginPath();g.arc(x,y,4.3,0,Math.PI*2);g.fillStyle="#09131d";g.fill();g.stroke();
    g.fillStyle=color;g.fillText(name,x1+29,y1);
  }
  g.restore();
}
$("scrub").max=total-1;
function setView(n){
  pass=n;
  const zoom=Math.min(.765,41/(high-low+8));
  const poses=n?[[.19,.64,zoom],[-.16,-.55,1.85],[-.20,.14,1.83]]:[[-.16,-.24,zoom],[.1,.13,1.86],[.11,-.84,1.6]];
  views.forEach((s,k)=>{[s.yaw,s.pitch,s.zoom]=poses[k]});
  $("title").innerHTML=n?"背側と側索<span>基節骨を固定</span>":"全体像<span>基節骨を固定</span>";
  $("zoom").innerHTML=n?"側索と斜支靱帯<span>PIP 周囲を拡大</span>":"掌側の腱と滑車<span>PIP 周囲を拡大</span>";
  $("side").textContent=n?"掌側を拡大":"靱帯を拡大";
  $("slide").style.display=n?"none":"block";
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
  const out=[];
  for(const [k,p] of pieces){
    if(bone(k)&&!$('bone').checked)continue;
    if(focus===1&&!['p2','p3','triangle','band','terminal','plate','collateral','fdp','pulley'].includes(label(k)))continue;
    if(focus===2&&!pass&&!['p2','p1','plate','fdp','fds','pulley'].includes(label(k)))continue;
    if(focus===2&&pass&&['fdp','fds','pulley'].includes(label(k)))continue;
    const m=data.meshes[k];
    const v=focus===1?rotated(p,-data.pip[i]):p;
    out.push({v,f:m.faces,color:color(k)});
    if(m.marks?.length)out.push({v,lines:m.marks,color:"#fff6da",alpha:.96,lift:.0015});
  }
  return out;
}
function trace(){
  const {g,w,h}=canvas2d($("plot"));
  const x=t=>50+(w-65)*t/data.times.at(-1),y=a=>9+(h-19)*(100-a)/140;
  g.font="13px Segoe UI";g.lineWidth=1;
  for (let z of [80,0,-10]){
    g.strokeStyle=z===0?"#91aaba":"#516473";g.beginPath();g.moveTo(46,y(z));g.lineTo(w-8,y(z));g.stroke();
    if(z){g.fillStyle="#bbcfda";g.fillText(z+"°",8,y(z)+4)}
  }
  const t=x(data.times[i]);
  g.lineWidth=1.5;g.strokeStyle="#d7e6f3";g.beginPath();g.moveTo(t,2);g.lineTo(t,h-1);g.stroke();
  for(const [v,c] of [[data.pip,"#77dee7"],[data.dip,"#f7bb82"]]){
    g.strokeStyle=g.fillStyle=c;g.lineWidth=2.6;
    g.beginPath();data.times.forEach((s,j)=>g.lineTo(x(s),y(v[j])));g.stroke();
    g.beginPath();g.arc(t,y(v[i]),4.8,0,Math.PI*2);g.fill();
  }
}
function draw(){
  if(!ready)return;
  $('scrub').value=i;
  const pieces=Object.entries(data.meshes).map(([k,m])=>[k,geometry(m)]);
  // 中節骨座標系での DIP 軸。節点の相対位置・変位は変えない。
  const target=rotatePoint(...data.pivot[i],-data.pip[i]);
  const centers=[[0,0,(low+high)*.5],target,pass?[0,-5,-1]:[-5,0,-4]];
  views.forEach((s,j)=>s.render(items(pieces,j),0,false,false,centers[j]));
  $("pip").textContent=data.pip[i].toFixed(1)+"°";
  $("dip").textContent=data.dip[i].toFixed(1)+"°";
  $("time").textContent=(data.times[i]*1000).toFixed(1)+" ms";
  for(const [k] of muscle) $(k+"_force").textContent=data.channels[k+"_input_N"][i].toFixed(2)+" N";
  $("fdp").textContent=data.channels.fdp_a3_slip_mm[i].toFixed(2)+" mm";
  $("terminal").textContent=data.channels.terminal_p2_slip_mm[i].toFixed(2)+" mm";
  annotate(views[0]);trace();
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
for (const key of ["pip","dip"]) {
  const values=data[key], peak=values.indexOf(Math.max(...values));
  const end=values.indexOf(Math.min(...values.slice(peak)),peak);
  for (const [description,j] of [["最大屈曲",peak],["最大伸展",end]]) {
    $("jump").add(new Option(key.toUpperCase()+" "+description+"  "+values[j].toFixed(2)+"°",j));
  }
}
$("jump").onchange=e=>{
  if(e.target.value==="")return;
  pause();seek(+e.target.value);e.target.selectedIndex=0;
};
$("plot").onclick=e=>{
  const box=e.target.getBoundingClientRect();
  const t=(e.clientX-box.left-50)/(box.width-65)*data.times.at(-1);
  pause();seek(data.times.reduce((k,v,j)=>Math.abs(v-t)<Math.abs(data.times[k]-t)?j:k,0));
};
$("bone").onchange=draw;
$("reset").onclick=()=>{setView(pass);draw()};
$("side").onclick=()=>{setView(1-pass);draw()};
window.addEventListener("resize",draw);
Promise.all(Object.values(data.meshes).map(unpack)).then(()=>{
  ready=true;fullExtent();setView(0);seek(0);pause();$("play").disabled=false;
  window.showState=(j,n=0)=>{if(n!==pass)setView(n);seek(j)};
});
