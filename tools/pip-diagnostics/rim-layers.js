"use strict";
const $=id=>document.getElementById(id);
const f=(n,d=3)=>n==null?"—":n.toFixed(d);
const sign=n=>(n>0?"+":"")+f(n,5);
const percent=n=>f(100*n,4)+"%";
const label={plain:"移行なし",both:"基質と線維の移行",fiber:"線維の移行",matrix:"基質の移行"};
const info=r=>r.base.values;
function division(v){
 const a=v.bone_count??v.factor,b=v.tendon_count??v.factor;
 if(a===b&&a<v.factor)return "両側 "+a+" 等分（積分は "+v.factor+" 等分と共通）";
 return a===b?"両側 "+a+" 等分":"骨側 "+a+"、腱側 "+b+" 等分";
}
const setOptions=(id,options)=>$(id).replaceChildren(...options.map(([v,t])=>new Option(t,v)));
const conditions=new Map();
runs.forEach((r,i)=>{
 const v=info(r), key=v.angle_deg+"°　"+label[v.material];
 if(!conditions.has(key))conditions.set(key,[]);
 conditions.get(key).push(i);
});
setOptions("case",Array.from(conditions.keys(),k=>[k,k]));
function choose(){
 const list=conditions.get($("case").value);
 const prev=$("mesh").value!==""?info(runs[+$("mesh").value]):null;
 setOptions("mesh",list.map(i=>[i,"境界 "+info(runs[i]).boundary+"　"+division(info(runs[i]))]));
 const keep=list.find(i=>prev && division(info(runs[i]))===division(prev) && info(runs[i]).boundary===prev.boundary);
 if(keep!=null)$("mesh").value=keep;
 setMode();
}
function setMode(){
 const record=runs[+$("mesh").value];
 $("mode").disabled=!record.corrected;
 if(!record.corrected)$("mode").value="base";
 draw();
}
let metric="shear_MPa";
const labels={shear_MPa:"せん断応力（MPa）",J:"体積比 J",min_stretch:"最小主伸長比"};
const tone=["#176685","#b44820"];
const svgText=(x,y,t,size=14,anchor="start",fill="#162f3b")=>'<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" text-anchor="'+anchor+'">'+t+'</text>';
const line=(a,b,c,d,stroke="#d6e1e5")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+stroke+'"/>';
function svg(id,w,h,body){
 $(id).setAttribute("viewBox","0 0 "+w+" "+h);
 $(id).innerHTML=body;
}
function bars(p,names){
 const w=Math.max(270,Math.min(550,$("bars").getBoundingClientRect().width));
 const max=Math.max(...[0,1,6,7].map(i=>p[i][metric]),1e-12);
 const format=x=>f(x,metric==="shear_MPa"?3:5);
 let out=svgText(1,24,labels[metric],13);
 for(let i=0;i<2;i++){
  const y=55+102*i;
  out+=svgText(1,y,i?"新しい最大点":"元の最大点",14);
  for(let j=0;j<2;j++){
   const k=p[6*j+i][metric],yy=y+24+28*j;
   out+=svgText(1,yy,names[j],12,"start",tone[j]);
   out+='<rect x="57" y="'+(yy-11)+'" width="'+(w-141)+'" height="13" rx="2" fill="#f0f4f6"/>';
   out+='<rect x="57" y="'+(yy-11)+'" width="'+(k/max*(w-141))+'" height="13" rx="2" fill="'+tone[j]+'"/>';
   out+=svgText(w-1,yy,format(k),14,"end",tone[j]);
  }
 }
 svg("bars",w,233,out);
 const a=p[0].shear_MPa, b=p[6].shear_MPa,c=p[7].shear_MPa;
 $("point").textContent="元の最大点での変化は "+sign(b-a)+" MPa。変更後の解で新しい最大点に移ると、さらに "+sign(c-b)+" MPa 変わります。";
}
function map(p,corrected){
 const w=Math.max(258,Math.min(550,$("map").getBoundingClientRect().width)),l=42,t=34,h=120,b=t+h,r=w-20;
 const x=v=>l+v*(r-l),y=v=>b-v*h;
 let out=svgText(l,15,"中央索側",12)+svgText(3,b+4,"骨",12);
 for(let i=0;i<=4;i++){
   let u=i/4;
   out+=line(l,y(u),r,y(u))+line(x(u),t,x(u),b);
   if(i)out+=svgText(l-5,y(u)+4,i*25+"%",11,"end");
   out+=svgText(x(u),b+17,i*25+"%",11,"middle");
 }
 out+=svgText((r+l)/2,b+37,"幅方向",12,"middle");
 const a=p[0],z=p[7];
 const loc=[a,z];
 const near=Math.abs(x(a.width)-x(z.width))<9 && Math.abs(y(a.depth)-y(z.depth))<9;
 let text="";
 loc.forEach((q,i)=>{
   const color=tone[i],N=i?"新":"元";
   out+='<circle cx="'+x(q.width)+'" cy="'+y(q.depth)+'" r="'+(i?4:8)+'" fill="'+(i?color:"white")+'" stroke="'+color+'" stroke-width="2.4"/>';
   text+='<div class="'+(i?"b":"a")+'"><b>'+N+'の最大点</b>　幅 '+percent(q.width)+'　厚さ '+percent(q.depth)+'　長手 '+f(q.s,6)+'</div>';
 });
 svg("map",w,200,out);
 if(near)text+='<div>2点の印が重なっています。'+(corrected?"":"要素境界では観察する側も区別します。")+'</div>';
 $("locations").innerHTML=text;
}
function table(head,rows){
 const row=(d,k)=>"<tr>"+d.map(x=>"<"+k+">"+x+"</"+k+">").join("")+"</tr>";
 return "<thead>"+row(head,"th")+"</thead><tbody>"+rows.map(d=>row(d,"td")).join("")+"</tbody>";
}
const combinations=["baseline","bone","tendon","both"];
const splitNames=["基準","骨側だけ","腱側だけ","両側"];
function four(r,c){
 const data=r.simultaneous;
 $("sides").hidden=c||!data;
 if(c||!data)return;
 const effects=data.effects,q=effects.peak_MPa;
 const current=combinations.findIndex(n=>data.cases[n]===r.source);
 const count=info(r).factor;
 $("sidesInfo").textContent="同じ積分点で、骨側と腱側の分割を "+(count/2)+" から "+count+" に増やした4解です。列名を選ぶと、その解の詳細を確認できます。";
 const heads=combinations.map((n,i)=>'<button type="button" data-combo="'+n+'" aria-pressed="'+(i===current)+'">'+splitNames[i]+'</button>');
 const values=(key,dec=4)=>combinations.map(n=>f(effects[key]?.[n],dec));
 const places=data.points.map((row,i)=>[splitNames[i]+"の最大点",...row.map(t=>f(t[metric],5))]);
 const unit=metric==="shear_MPa"?" MPa":"";
 $("fourpoints").innerHTML=table([labels[metric],...heads],places);
 $("fourmetrics").innerHTML=table(["釣り合い後の値",...splitNames],[
    ["要素内の最大　MPa",...values("peak_MPa")],
    ["積分点での最大　MPa",...values("gp_MPa")],
    ["支持層の平均　MPa",...values("mean_MPa",6)],
    ["最小体積比の下限",...values("min_lower_J",6)],
    ["支持層のエネルギー　N·mm",...values("support_energy_N_mm",8)],
    ["中節骨側の P95　MPa",...values("p2_MPa",6)],
    ["中節骨側の法線荷重　N",...values("load_N",6)]]);
 for(const btn of $("fourpoints").querySelectorAll("button")){
    btn.onclick=()=>{$("mesh").value=String(runs.findIndex(v=>v.source===data.cases[btn.dataset.combo]));setMode()};
 }
 for(const btn of $("fourcontrols").children)btn.setAttribute("aria-pressed",String(btn.dataset.measure===metric));
 const rows=$("fourpoints").tBodies[0].rows;
 for(let i=0;i<4;i++)for(let j=0;j<4;j++){
   const cell=rows[i].cells[j+1],p=data.points[i][j];
   cell.className=(i===j?"diagonal ":"")+(j===current?"picked":"");
   cell.title="幅 "+percent(p.width)+"　深さ "+percent(p.depth)+"　要素 "+p.element;
 }
 const active=data.points[current][current];
 $("siteNote").textContent=splitNames[current]+"の最大点は、幅 "+percent(active.width)+"、骨からの厚さ "+percent(active.depth)+"。同じ位置での"+labels[metric]+"は基準で "+f(data.points[current][0][metric],5)+unit+"、両側細分で "+f(data.points[current][3][metric],5)+unit+"。";
 $("orderInfo").textContent="最大せん断応力の変化は "+sign(q.change)+" MPa。骨側だけを先に分けた変化は "+sign(q.bone_first)+" MPa、腱側を分けた後なら "+sign(q.bone_last)+" MPa。順序による差は "+sign(q.interaction)+" MPa です。";
 $("effects").innerHTML=table(["最大せん断応力の差　MPa","先に分割","後で分割","2順序の平均","平均の下限","平均の上限"],["bone","tendon"].map((name,i)=>[i?"腱側":"骨側",...["_first","_last","_effect","_effect_lower","_effect_upper"].map(k=>sign(q[name+k]))]));
}
for(const btn of $("fourcontrols").children)btn.onclick=()=>{metric=btn.dataset.measure;draw()};

function draw(){
 const record=runs[+$("mesh").value],c=$("mode").value==="corrected";
 four(record,c);
 const run=c?record.corrected:record.base,{values:v,points:p,effects:e}=run;
 const prefix=c?["fixed_","sampled_"]:["coarse_","fine_"];
 const name=c?["補正前","補正後"]:["分割前","分割後"];
 const quantity=(i,k)=>v[prefix[i]+k];
 const pair=(k,d)=>[0,1].map(i=>f(quantity(i,k),d)).join(" → ");
 $("method").textContent=c?"厚さ分割を固定し、新設節点の初期位置を元の壁の曲線上に置いて釣り合いを解き直しました。初期の最大移動量は "+f(1e6*v.maximum_mm,3)+" nm です。":"骨から数えて境界 "+v.boundary+" を挟む2層の分割は "+division(v)+" です。初期形状と体積積分の区画をそろえ、両方の格子で釣り合いを解き直しています。";
 const metrics=[["最大せん断応力（MPa）",pair("peak_MPa",3)],["最大値の差（MPa）",sign(v.delta_MPa)],["中節骨側の面圧 P95（MPa）",pair("p2_MPa",6)],["最小体積比 J の下限",pair("min_lower_J",5)]];
 $("metrics").innerHTML=metrics.map(([key,val])=>"<div><small>"+key+"</small><strong>"+val+"</strong></div>").join("");
 $("key").innerHTML=name.map((t,k)=>'<span class="'+(k?"b":"a")+'">'+t+'</span>').join("");
 for(const btn of document.querySelectorAll("[data-k]"))btn.setAttribute("aria-pressed",btn.dataset.k===metric);
 bars(p,name);map(p,c);
 $("mixInfo").textContent=c?"新しい節点の初期位置と、荷重を受けた後の位置を別々に入れ替えます。補正で変化した現在位置は最大 "+f(v.shift_mm*1000,5)+" µm です。":"両方の格子にある節点の動きと、追加した節点が元の要素の内挿から離れた分を分けます。変位の変化は共通節点側で最大 "+f(1000*v.common_shift_mm,5)+" µm、追加節点側で最大 "+f(v.added_shift_mm*1000,5)+" µm です。";
 const tags=c?["補正前の解","現在位置のみ補正後","初期位置のみ補正後","補正後の解"]:["分割前の解","追加節点のみ変更","共通節点のみ変更","分割後の解"];
 $("mix").innerHTML=table(["組合せ","元の点（MPa）","J","新しい点（MPa）","J"],tags.map((t,i)=>[t,f(p[2*i].shear_MPa,5),f(p[2*i].J,5),f(p[2*i+1].shear_MPa,5),f(p[2*i+1].J,5)]));
 const keys=c?[["初期位置","reference"],["現在位置","current"]]:[["共通節点","shared"],["追加節点","added"]];
 keys.push(["測定点","position"]);
 $("terms").innerHTML=Object.keys(e).length?table(["項目","最小（MPa）","平均（MPa）","最大（MPa）"],keys.map(([t,k])=>[t,...["_min","","_max"].map(a=>sign(e[k+a+"_MPa"]))])):"J が正でない組合せがあり、全順序での内訳を計算できません。";
 const props=[["最大せん断応力（MPa）","peak_MPa",6],["積分点の最大せん断応力（MPa）","gp_MPa",6],["体積平均せん断応力（MPa）","mean_MPa",8],["共有面での面力差（MPa）","max_jump_MPa",6],["支持層のひずみエネルギー（N·mm）","support_energy_N_mm",8],["中節骨側の荷重（N）","load_N",8],["中節骨側の面圧 P95（MPa）","p2_MPa",8],["反復回数","iterations",0]];
 $("detail").innerHTML=table(["指標",...name],props.map(([t,k,d])=>[t,f(quantity(0,k),d),f(quantity(1,k),d)]));
 $("source").textContent=[info(record).trial,"元の履歴　"+record.history,"厚さ細分　"+record.source,"照合結果　"+record.layer,record.series?"分割する側の比較　"+record.series:"",c?"壁の補正　"+record.contour:""].join("\n");
}
$("case").onchange=choose;
$("mesh").onchange=setMode;
$("mode").onchange=draw;
for(const btn of document.querySelectorAll("[data-k]"))btn.onclick=()=>{metric=btn.dataset.k;draw()};
window.addEventListener("resize",()=>requestAnimationFrame(draw));
choose();
