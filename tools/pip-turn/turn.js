"use strict";
const el = id => document.getElementById(id);
const all = sel => Array.from(document.querySelectorAll(sel));
const press = (e,on)=>e.setAttribute("aria-pressed",String(on));
const active = id=>el(id).getAttribute("aria-pressed")==="true";
const colors=["#286fa4","#c05b30","#06786e"];
const fmt=(v,n=3)=>v.toFixed(n).replace(/^-/,"−");
const names=["A","B","C"];
const mark = (i)=>'<span class="dot" style="--color:'+colors[i]+'"></span>'+names[i];
const box=(name,value,unit)=>'<div class="datum"><span>'+name+'</span><strong>'+value+'</strong><small>'+unit+'</small></div>';
function decode(text){
 const bytes=atob(text), raw=new Uint8Array(bytes.length);
 for(let i=0;i<bytes.length;i++)raw[i]=bytes.charCodeAt(i);
 return new Float32Array(raw.buffer);
}
const data=experiment.conditions, bones3=experiment.body.bones, soft=experiment.body.soft;
for(const b of bones3){b.v=decode(b.v);b.f=new Uint32Array(b.f)}
for(const b of soft){b.f=new Uint32Array(b.f);b.lines=new Uint32Array(b.lines)}
let group=data[0], which=1, pathIndex=-1, view="focus", points=[];
const scene=new ModelScene(el("model"),el("hud"),drawModel);
function shown(){return pathIndex<0?group.equal[which]:group.curve[pathIndex]}
function parts(row){
 if(row.items)return row.items;
 const flat=decode(row.v), items=[];
 let offset=0;
 for(const b of soft){
    const n=3*b.n, Q=b.quads, v=new Float32Array(n+3*Q.length/4);
    v.set(flat.subarray(offset,offset+n));offset+=n;
    for(let j=0;j<Q.length;j+=4)for(let k=0;k<3;k++)
      v[n+3*j/4+k]=.25*(v[3*Q[j]+k]+v[3*Q[j+1]+k]+v[3*Q[j+2]+k]+v[3*Q[j+3]+k]);
    items.push({v,f:b.f,lines:b.lines,name:b.name,color:palette[b.name]});
 }
 if(offset!==flat.length)throw Error("節点数が異なります");
 row.items=items;return items;
}
function viewMode(kind){
 view=kind;
 if(kind==="full")scene.view("3d");
 else if(kind==="focus"){scene.view("insertion");scene.zoom=3.65;scene.pitch=.28;scene.yaw=Math.PI+.20}
 else{scene.view(kind);scene.zoom=1.55;if(kind==="side")scene.yaw=Math.PI}
 all("[data-view]").forEach(b=>press(b,b.dataset.view===kind));
 drawModel();
}
function drawModel(){
 const pose=shown(),items=[];
 if(active("bones"))for(const item of bones3)items.push({f:item.f,v:item.name==="p2"?rotated(item.v,pose.angle_deg):item.v,color:palette[item.name]});
 for(const item of parts(pose)){
   if(!active("sheets")&&!["band_radial","retinaculum_radial"].includes(item.name))continue;
   items.push(item);
   if(active("edges"))items.push({v:item.v,lines:item.lines,color:"#102a35",alpha:.45,lift:.0001});
 }
 const target=view==="focus"?group.origin:null;
 scene.render(items,pose.angle_deg,false,false,target);
 const cv=el("hud"),g=cv.getContext("2d"),w=cv.clientWidth,h=cv.clientHeight;
 if(active("other")){
    // 比較角での側索の幅の両縁だけを、奥行きに関係なく描く。
    group.equal.forEach((r,i)=>{
      if(r===pose || pathIndex>=0)return;
      const b=parts(r).find(s=>s.name==="band_radial"),v=b.v;
      const wire=soft.find(s=>s.name===b.name).outline;
      g.save();g.strokeStyle=["#79baf5","#ffb08a","#caf8ad"][i];g.lineWidth=1.15;g.setLineDash([5,4]);g.globalAlpha=.88;
      for(const ids of wire){
        g.beginPath();
        ids.forEach((id,j)=>{
         const a=scene.project(v[3*id],v[3*id+1],v[3*id+2]);
         if(!j)g.moveTo(a[0],a[1]);else g.lineTo(a[0],a[1]);
        });g.stroke();
      }g.restore()
    });
 }
 const [x,y]=scene.project(...pose.marker);
 if(x>2&&x<w-2&&y>2&&y<h-2){
    const left=x>w*.7,dx=left?-47:47,dy=y<h*.42?34:-39;
    g.save();g.beginPath();g.moveTo(x,y);g.lineTo(x+dx*.7,y+dy);g.lineTo(x+dx,y+dy);
    g.strokeStyle="#102636";g.lineWidth=3.5;g.stroke();g.lineWidth=1.4;g.strokeStyle="white";g.stroke();
    g.beginPath();g.arc(x,y,4.4,0,Math.PI*2);g.fillStyle="#172e40";g.fill();g.lineWidth=2.1;g.stroke();
    g.fillStyle="#142b3cf2";g.beginPath();g.roundRect(x+dx+(left?-56:0),y+dy-12,56,24,6);g.fill();
    g.fillStyle="#f4fafb";g.font="600 12px sans-serif";g.textAlign="center";g.fillText("観測点",x+dx+(left?-28:28),y+dy+4);g.restore();
 }
}
function chart(id,xmin,xmax,ymin,ymax,xtitle,ytitle,fx,fy){
 const {g,w,h}=canvas2d(el(id));
 const l=53,r=w-21,b=h-41,t=21;
 const x=a=>l+(r-l)*(a-xmin)/(xmax-xmin);
 const y=a=>b+(t-b)*(a-ymin)/(ymax-ymin);
 function draw(coords,color,width=1,dash=[]){
    g.save();g.beginPath();coords.forEach((p,i)=>{if(i)g.lineTo(...p);else g.moveTo(...p)});
    g.strokeStyle=color;g.lineWidth=width;g.setLineDash(dash);g.stroke();g.restore();
 }
 function dot(px,py,r,color,on){
    g.beginPath();g.arc(px,py,r,0,Math.PI*2);g.fillStyle=color;g.fill();
    g.strokeStyle="white";g.lineWidth=1.5;g.stroke();
    if(on){g.beginPath();g.arc(px,py,r+2,0,Math.PI*2);g.lineWidth=1.6;g.strokeStyle="#152d3c";g.stroke()}
 }
 g.textAlign="right";g.fillStyle="#566a76";g.font="11px -apple-system,sans-serif";
 for(let i=0;i<5;i++){
    const a=ymin+(ymax-ymin)*i/4,py=y(a);
    draw([[l,py],[r,py]],"#deE7e9");
    g.fillText(fmt(a,fy),l-8,py+3.5);
 }
 g.textAlign="center";
 const n=w>365?4:2;
 for(let i=0;i<=n;i++){
    const a=xmin+(xmax-xmin)*i/n,px=x(a);
    g.fillText(fmt(a,fx),px,b+15);
 }
 g.fillStyle="#394f5c";g.fillText(xtitle,(l+r)/2,h-4);g.textAlign="left";g.fillText(ytitle,4,10);
 return {x,y,draw,dot,l,r,b,t,g}
}
function drawCurve(){
 const frames=[...group.curve,...group.equal],sx=frames.map(r=>r.s_mm),ty=frames.map(r=>r.angle_deg);
 const a=Math.min(...sx),b=Math.max(...sx),c=Math.min(...ty),d=Math.max(...ty);
 const {x,y,draw,dot,l,r,g}=chart("curve",a-.045*(b-a),b+.045*(b-a),c-.09*(d-c),d+.09*(d-c),"観測方向の位置（mm）","屈曲角（°）",2,2);
 draw([[l,y(group.at)],[r,y(group.at)]],"#7995a1",1,[4,4]);
 const xy=t=>[x(t.s_mm),y(t.angle_deg)];
 points=frames.map(xy);
 const graph=group.curve.map(xy);draw(graph,"#127978",2.35);
 for(const [px,py]of graph){g.fillStyle="#095958";g.beginPath();g.arc(px,py,1.18,0,Math.PI*2);g.fill()}
 group.equal.forEach((t,i)=>{
    const [px,py]=xy(t);
    dot(px,py,6.2,colors[i],pathIndex<0&&which===i);
    g.fillStyle=colors[i];g.font="bold 12px sans-serif";g.textAlign="center";g.fillText(names[i],px,py-13);
 });
 if(pathIndex>=0)dot(...graph[pathIndex],5.4,"#183344",true);
}
function drawForces(){
 const r=group.equal[which],i=+el("amplitude").value,[h,f1,f2]=r.response[i];
 let D=[[0,0]];
 for(let j=0;j<=i;j++){
   const [q,a,b]=r.response[j];D.unshift([-q*1000,a*1000]);D.push([q*1000,b*1000]);
 }
 const ymax=1.10*Math.max(Math.abs(h*r.k*1000),...D.map(p=>Math.abs(p[1])));
 const {x,y,draw,dot,l,r:right,b,t}=chart("force",-1000*h,1000*h,-ymax,ymax,"指定変位（µm）","外力（mN）",h<.002?2:0,ymax<.1?3:2);
 draw([[l,y(0)],[right,y(0)]],"#99b0b8");
 draw([[x(0),t],[x(0),b]],"#a5b6bd");
 const xy=D.map(p=>[x(p[0]),y(p[1])]);
 draw(xy,colors[which],2.2);
 draw([[l,y(-1000*h*r.k)],[right,y(1000*h*r.k)]],"#1f4053",1.5,[5,4]);
 xy.forEach(p=>dot(...p,3.6,colors[which],false));
 el("extent").textContent="±"+fmt(h*1000,h<.001?1:0)+" µm";
 el("loadLabel").innerHTML=mark(which)+"　"+group.at+"°";
 el("chosen").textContent="解 "+names[which]+" の応答";
 el("stats").innerHTML=box("負側の外力",fmt(1000*f1),"mN")+box("正側の外力",fmt(1000*f2),"mN")+box("外力の差",fmt(1000*(f2-f1)),"mN");
 const status=Math.abs(f2-f1)>.001?"1 mN を超えます。":"1 mN 以下です。現行の絶対許容差では判別できません。";
 el("result").textContent="差は正側の外力から負側の外力を引いた値です。差の大きさは "+status;
}
function refresh(){
 const r=shown();
 el("readings").innerHTML=box(pathIndex<0?"解 "+names[which]+"　屈曲角":"経路の屈曲角",fmt(r.angle_deg,pathIndex<0?2:4),"°")+box("側索の位置",fmt(r.s_mm,4),"mm")+box("保持トルク",fmt(r.holding_N_mm,4),"N·mm");
 all("[data-equal]").forEach((b,i)=>press(b,pathIndex<0&&i===which));
 el("number").textContent=pathIndex<0?"同一角の解 "+names[which]:(pathIndex+1)+" / "+group.curve.length+" 点";
 el("point").value=pathIndex<0?group.curve.reduce((k,row,i)=>Math.abs(row.s_mm-r.s_mm)<Math.abs(group.curve[k].s_mm-r.s_mm)?i:k,0):pathIndex;
 drawModel();drawCurve();drawForces();
}
function choose(j){which=j;pathIndex=-1;refresh()}
function step(i){pathIndex=Math.min(group.curve.length-1,Math.max(0,i));refresh()}
function changeGroup(i){
 group=data[i];pathIndex=-1;which=1;
 all("[data-case]").forEach((e,k)=>press(e,i===k));
 const f=group.equal.map(x=>x.holding_N_mm);
 el("summary").innerHTML="屈曲 <b>"+group.at+"°</b>、把持部の荷重 <b>1 N</b>。同じ支持位置で釣り合う三つの解の間で、組織表面の節点位置は最大 <b>"+fmt(group.maxMove)+" mm</b>、保持トルクは最大 <b>"+fmt(Math.max(...f)-Math.min(...f))+" N·mm</b> 異なります。";
 el("solutions").innerHTML=group.equal.map((v,j)=>'<button class="row" data-equal="'+j+'"><span>'+mark(j)+'</span><span>'+fmt(v.s_mm,4)+'</span><span>'+fmt(v.holding_N_mm,4)+'</span><span class="'+(v.k<0?"neg":"")+'">'+fmt(v.k,5)+'</span></button>').join("");
 all("[data-equal]").forEach((b,j)=>b.onclick=()=>choose(j));
 el("point").max=group.curve.length-1;
 const R=group.curve.concat(group.equal);
 el("details").textContent="橈側側索の節点 "+group.node+"（層・幅・長手の添字 "+group.site.join(", ")+"）。追跡 "+group.curve.length+" 点と同一角の 3 解で、最大残差 "+Math.max(...R.map(x=>x.error_N)).toExponential(3)+" N、最小体積比の下界 "+fmt(Math.min(...R.map(x=>x.lower_J)),5)+"。経路での法線貫入の上界は許容値の最大 "+fmt(group.ratio*100,2)+"%。";
 el("checks").textContent="組織間接触の活性数　最大 "+Math.max(...R.map(x=>x.tissue_terms))+"\n検査記録 SHA-256　"+group.check;
 refresh();
}
el("cases").innerHTML=data.map((c,i)=>'<button data-case="'+i+'">'+c.at+'°</button>').join("");
all("[data-case]").forEach((b,i)=>b.onclick=()=>changeGroup(i));
all("[data-view]").forEach(b=>b.onclick=()=>viewMode(b.dataset.view));
for(const name of ["bones","sheets","edges","other"])el(name).onclick=()=>{press(el(name),!active(name));drawModel()};
el("point").oninput=e=>step(+e.target.value);
el("prev").onclick=()=>step(+el("point").value-1);
el("next").onclick=()=>step(+el("point").value+1);
el("plus").onclick=()=>scene.zoomBy(1.25);
el("minus").onclick=()=>scene.zoomBy(.8);
el("amplitude").oninput=drawForces;
el("curve").addEventListener("click",event=>{
 const d=el("curve").getBoundingClientRect(),x=event.clientX-d.left,y=event.clientY-d.top;
 const dist=p=>Math.hypot(p[0]-x,p[1]-y);
 const pick=points.slice(group.curve.length).findIndex(p=>dist(p)<9);
 if(pick>=0){choose(pick);return}
 const k=points.reduce((n,p,i)=>(dist(p)<dist(points[n])?i:n),0);
 if(k>=group.curve.length)choose(k-group.curve.length);else step(k);
});
window.addEventListener("resize",refresh);
viewMode("focus");changeGroup(0);
