"use strict";
const el=id=>document.getElementById(id);
const model=JSON.parse(el("data").textContent);
const locationNames=["MCP 仮掌側板と P1 基部","P1 の両側","A2 遠位に続く薄い鞘","PIP 掌側板の両翼","A3 と A4 の間の鞘","P2 の両側","A4 遠位からの移行部","DIP 掌側板の両翼"];
const stages=["骨と支持組織","空の腱鞘","FDP を挿入","FDP と FDS を挿入"];
let stage=1, selection=3, ready=false;
const view=new ModelScene(el("view"),el("hud"),draw);
const tissue=k=>/^p[123]$/.test(k)?"bone":k.includes("plate")?"plate":k.includes("collateral")?"collateral":k.startsWith("fds")?"fds":k==="fdp"?"fdp":k==="sheath"?"sheath":"dorsal";
const colors={bone:"#e6ddc9",plate:"#6798ec",collateral:"#c18feb",fdp:"#fa7d62",fds:"#ffda7f",dorsal:"#aec7d6"};
function parts(){
  return Object.entries(model.meshes).filter(([k])=>({
    bone:el("bone").checked,plate:true,collateral:true,dorsal:el("back").checked,
    fdp:stage>=2,fds:stage>=3,sheath:stage>=1
  })[tissue(k)]);
}
function drawSection(band,station){
  const {g,w,h}=canvas2d(el("cut"));
  const scale=Math.min((w-36)/22,(h-56)/19);
  const center=h/2+scale*1.5;
  g.fillStyle="#a9c5d7";g.font="13px sans-serif";
  g.textAlign="left";g.fillText("尺側",5,22);
  g.textAlign="right";g.fillText("橈側",w-5,22);
  g.textAlign="center";g.fillText("x = "+station.toFixed(2)+" mm",w/2,h-8);
  for(const [k,m] of parts()){
    const loops=sliceLoops(m.v,m.faces,0,station);
    if(!loops.length)continue;
    g.beginPath();
    for(const points of loops){
      points.forEach((pt,j)=>{
        const x=w/2+pt[0]*scale, y=center+pt[1]*scale;
        if(!j)g.moveTo(x,y);else g.lineTo(x,y);
      });
      g.closePath();
    }
    g.fillStyle=g.strokeStyle=k==="sheath"?sheathPalette[selection]:colors[tissue(k)];
    g.globalAlpha=k==="sheath"?1:.75;g.fill("evenodd");g.globalAlpha=1;
    g.lineWidth=k==="sheath"?1.5:.9;g.stroke();
  }
  el("focus").textContent=band.name.toUpperCase();
  el("focus").style.color=sheathPalette[selection];
  const angle=band.name==="a2"?"±60° → 90°":band.name==="c1"?"±60°":band.angle+"°";
  const thick=band.name==="a2"?"0.30 → 0.36":band.thickness.toFixed(3);
  el("measure").innerHTML="<dt>中央部の x 範囲</dt><dd>"+band.lo+" 〜 "+band.hi+"</dd><dt>公称厚さ</dt><dd>"+thick+" mm</dd><dt>主な線維方向</dt><dd>"+angle+"</dd>";
  el("link").textContent=locationNames[selection];
}
function draw(){
  if(!ready)return;
  const band=model.bands[selection],station=(band.lo+band.hi)/2;
  const body=parts().filter(([k])=>k!=="sheath").map(([k,m])=>({v:m.v,f:m.faces,color:colors[tissue(k)]}));
  if(stage>0){
    const m=model.meshes.sheath;
    body.push(...sheathItems(m,m.v,el("threads").checked,el("clear").checked?.31:1,selection));
  }
  view.render(body,0,false,false,[0,0,-1.5]);
  const g=el("hud").getContext("2d");
  if(stage>0){
    if(el("seats").checked){
      // 同じ節点の投影。奥側の結合も確認できるよう深度で隠さない。
      for (const [key,record] of Object.entries(model.attachment)){
        g.fillStyle=key.endsWith("plate")?"#ff97e6":"#eff697";
        g.strokeStyle="#081722";
        for(const pt of record.xyz_mm){
          const [x,y]=view.project(...pt);
          g.beginPath();g.arc(x,y,3.1,0,2*Math.PI);g.fill();g.stroke();
        }
      }
    }
    g.font="600 14px sans-serif";g.textAlign="center";
    model.bands.forEach((b,k)=>{
      if(el("hud").clientWidth<485&&selection!==k)return;
      const [x,y]=view.project(.5*(b.lo+b.hi),0,b.lo<-15?-9:-7);
      const dy=(k%2===0?-1:1)*Math.min(121,el("hud").clientHeight*.36);
      const target=Math.max(19,Math.min(el("hud").clientHeight-18,y+dy));
      g.strokeStyle=sheathPalette[k];g.lineWidth=k===selection?2:1;
      g.beginPath();g.moveTo(x,y);g.lineTo(x,target);g.stroke();
      g.fillStyle=k===selection?sheathPalette[k]:"#132b40";g.fillRect(x-14,target-11,28,22);
      g.fillStyle=k===selection?"#0a1722":"#f0f8fc";g.fillText(b.name.toUpperCase(),x,target+5);
    });
  }
  el("stage").textContent=stages[stage];
  for(const [name,chosen] of [["stages",stage],["bands",selection]]){
    [...el(name).children].forEach((b,k)=>b.setAttribute("aria-pressed",String(k===chosen)));
  }
  drawSection(band,station);
}
async function unpackMesh(m){
  const raw=Uint8Array.from(atob(m.xyz),c=>c.charCodeAt(0));
  const stream=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip"));
  const a=new Int16Array(await new Response(stream).arrayBuffer());
  const xyz=new Float32Array(a.length+(m.quad?.length??0)*3);
  for(let i=0;i<a.length;i++)xyz[i]=a[i]/model.scale;
  m.quad?.forEach((q,j)=>{
    for(const id of q)for(let k=0;k<3;k++)xyz[a.length+j*3+k]+=xyz[id*3+k]/4;
  });
  m.v=xyz;
  m.faces=new Uint32Array(m.faces);
}
function pose(pitch){
  const w=el("view").clientWidth,h=el("view").clientHeight;
  view.yaw=0;view.pitch=pitch;
  view.zoom=Math.min(w/98,(h-50)/25)/Math.min(w/74,(h-55)/42);draw();
}
model.bands.forEach((b,j)=>{
  const button=document.createElement("button");
  button.textContent=b.name.toUpperCase();
  button.style.setProperty("--col",sheathPalette[j]);
  button.onclick=()=>{selection=j;draw()};
  el("bands").append(button);
});
[...el("stages").children].forEach((b,j)=>b.onclick=()=>{stage=j;el("clear").checked=j>=2;draw()});
for(const [name,c] of [["骨",colors.bone],["掌側板",colors.plate],["側副靱帯",colors.collateral],["輪状部","#51c5c8"],["十字部",sheathPalette[2]],["薄い鞘",sheathPalette[8]],["FDP",colors.fdp],["FDS",colors.fds]]){
  const key=document.createElement("span");key.innerHTML='<i style="background:'+c+'"></i>'+name;
  el("legend").append(key);
}
for(const id of ["bone","back","threads","clear","seats"])el(id).onchange=draw;
for(const [name,c] of [["骨側の支持点","#eff697"],["掌側板との共有点","#ff97e6"]]){
  const key=document.createElement("span");
  key.innerHTML='<i style="background:'+c+';border-radius:50%"></i>'+name;
  key.hidden=true;
  el("legend").append(key);
  el("seats").addEventListener("change",()=>key.hidden=!el("seats").checked);
}
el("palm").onclick=()=>pose(-Math.PI/2);
el("lateral").onclick=()=>pose(0);
el("angle").onclick=()=>pose(-.62);
window.addEventListener("resize",()=>pose(view.pitch));
Promise.all(Object.values(model.meshes).map(unpackMesh)).then(()=>{ready=true;pose(-1.22)});
