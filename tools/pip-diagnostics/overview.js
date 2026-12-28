"use strict";
(() => {
const find = id => document.getElementById(id);
const {studies,trials,guides,signals={},insertions=[],surface=[]} = JSON.parse(find("data").textContent);
const number = (v,n=3) => v == null || v === "" ? "—" : Number(v).toFixed(n);
const pct = (v,n=2) => v == null || v === "" ? "—" : number(100 * v,n)+"%";
const element = (name,text,cls) => {
  const e=document.createElement(name);
  if (text!=null) e.textContent=text;
  if (cls) e.className=cls;
  return e;
};
const link=(text,url,cls)=>{
  const a=element("a",text,cls);
  a.href=url;
  return a;
};
const choices=(menu,entries)=>{
  menu.replaceChildren(...entries.map(([value,label])=>new Option(label,value)));
};
const words={
  fdp_a3:"FDP と A3",fds_radial_fdp:"橈側 FDS と FDP",fds_ulnar_fdp:"尺側 FDS と FDP",
  fds_p2:"FDS と中節骨",p1_dorsal:"背側と基節骨",p2_dorsal:"背側と中節骨",
  extension:"領域の延長",central_shell:"中央索のシェル",peripheral_shell:"周囲のシェル",
  penalty:"接触係数",reverse:"主面の入替",level:"面内分割",bone_level:"骨面の分割",
  increment:"刻み",support_layers:"支持層数",support_resolution:"骨面の標本数",
  solid_layers:"厚さ分割",mount_substeps:"付着面の分割",contact_points:"接触積分点",
  fdp_section:"FDP の断面",section_order:"区間積分",fdp_width_factor:"FDP 幅",fdp_length_factor:"FDP 長手",
  a3_refinement:"A3 周方向",nominal_penalty:"公称係数",tensor_penalty:"係数の補正",
  paired_contact:"両面積分",contact_tangent:"接触接線",position_correction:"位置の保存精度",
  fds_edge_factor:"FDS 外縁",layer_spacing:"表層への分割",volar_grid:"掌側の格子",shell_solid:"シェルと立体"
};
function guide(g) {
  const a=link(null,g.url,"guide");
  const label=element("span",g.group);
  label.append(element("b","↗"));
  a.append(label,element("strong",g.title),element("p",g.caption));
  return a;
}
function library() {
  find("start").replaceChildren(...guides.slice(0,3).map(guide));
  const more=guides.slice(3);
  find("read").hidden=!more.length;
  const show=key=>{
    [...find("filters").children].forEach(b=>b.setAttribute("aria-pressed",b.textContent===key));
    find("guides").replaceChildren(...more.filter(g=>key==="すべて" || g.group===key).map(guide));
  };
  for(const s of new Set(["すべて",...more.map(g=>g.group)])) {
    const b=element("button",s);
    b.onclick=()=>show(s);
    find("filters").append(b);
  }
  show("すべて");
}
const statusNames={completed:"通過",rejected:"棄却",failed:"未完了"};
const statuses={completed:"good",rejected:"bad",failed:"other"};
const statusCount=(rows,s)=>rows.filter(r=>r.status===s).length;
const suiteNames=studies.map((s,i)=>[i,s.title]);
const all=Object.values(trials);
const aliases=Object.fromEntries(all.map(r=>[r.id,[...new Set(studies.map(s=>s.names[r.id]).filter(Boolean))]]));
find("count").textContent="同じ入力を1回と数え、掲載した試験群の合計は "+all.length+" 件。"+
  Object.keys(statusNames).map(k=>statusNames[k]+" "+statusCount(all,k)+" 件").join("、")+"。";
choices(find("list"),[["","全試験群"],...suiteNames]);
function trialsView(){
  const s=studies[find("list").value];
  const q=find("search").value.trim().toLowerCase();
  const which=find("status").value;
  const body=find("records");
  const details=find("report");
  const rows=all.filter(r=>(!s || s.names[r.id])&&(!which || r.status===which)&&
    [r.id,...aliases[r.id],r.reason,r.model,r.model==="flexors"?"掌側":"背側"].some(t=>t.toLowerCase().includes(q)));
  body.replaceChildren();
  details.replaceChildren(element("b",rows.length+" 件を表示"));
  if(s){
    const n=s.checks.length;
    details.append(element("span","単独検査を通った組 "+s.pairs.length+" 件、対象外 "+s.excluded+" 件"),
      element("span",n?"三段階 "+n+" 件のうち合格 "+s.checks.filter(c=>c.ok).length+" 件、未達 "+s.checks.filter(c=>!c.ok&&!c.reason).length+" 件、比較不能 "+s.checks.filter(c=>c.reason).length+" 件":"三段階の判定なし"));
    for(const [k,v] of [["pip.html","詳細"],["trials.csv","試行表"],["differences.csv","差の表"],["p02.json","判定記録"]]){
      if(s.links[k]) details.append(link(v+" ↗",s.links[k]));
    }
    if(n){
      const more=element("details",null,"sweeps");
      more.append(element("summary","三段階の試行と未達項目を確認"));
      for(const check of s.checks){
        const row=element("div");
        const label=check.reason?"比較不能":check.ok?"合格":"未達";
        const axis=words[check.axis]||check.axis;
        row.append(element("span",label,check.reason?"other":check.ok?"good":"bad"),
           element("b",axis+"　"+check.ids.map(id=>s.names[id]).join(" → ")));
        if(!check.ok){
          const why=check.reason || check.violations.map(k=>{
            if(!k.endsWith("_p95_MPa"))return words[k]||k;
            const pair=k.replace(/_p95_MPa$/,"");
            return (words[pair]||pair)+" の面圧 P95";
          }).join("、");
          row.append(element("p",why||"判定記録を参照"));
        }
        more.append(row);
      }
      details.append(more);
    }
  }
  for(const r of rows){
    const tr=element("tr");
    const label=element("td");
    const name=s?s.names[r.id]:aliases[r.id][0];
    const hours=r.runtime==null?"—":r.runtime>=3600?number(r.runtime/3600,2)+" 時間":number(r.runtime/60,1)+" 分";
    label.append(element("b",name),element("small",r.id+"　"+hours+" / "+r.threads+" スレッド"));
    if(r.reason)label.append(element("small",r.reason,"reason"));
    const status=element("td");
    status.append(element("span",statusNames[r.status],statuses[r.status]));
    const tissue=element("td",r.model==="flexors"?"掌側":"背側");
    tissue.append(element("small",r.layers?r.layers+" 層":"シェル"));
    tr.append(label,status,tissue,element("td",pct(r.gap,1)),element("td",pct(r.work,3)),
      element("td",r.memory==null?"—":number(r.memory/2**30,2)+" GiB"));
    body.append(tr);
  }
  if(!rows.length) {
    const r=element("tr"),d=element("td","該当する試行はありません。");
    d.colSpan=6;r.append(d);body.append(r);
  }
}
for(const name of ["list","status","search"])find(name).oninput=trialsView;
const suite=find("suite"),pair=find("pair"),metric=find("metric"),cursor=find("cursor"),graph=find("graph");
function current(){
  const s=studies[suite.value],p=s.pairs[pair.value];
  return [s,p,p?.pressure[metric.value]];
}
const pose=([e,a])=>(e?"伸展 ":"屈曲 ")+a+"°";
const name=(s,p)=>(words[p.axis]||p.axis)+" ｜ "+stepName(p.first,p.axis,s)+" → "+stepName(p.second,p.axis,s);
// 三段階は単独検査を通った同一の 3 入力だけを結ぶ。表示用に閾値を変えない。
const presets=[];
function linkedChoice(j,i,key){
  const s=studies[j],p=s.pairs[i];
  if(!p?.pressure[key])return;
  suite.value=j; changeStudy();
  pair.value=i; changePair();
  metric.value=key; changeMetric();
}
function addPresets(){
  const row=find("examples");
  const options=[
    ["両面積分・4→8 層","paired_layers","volar_precision_four","volar_precision_eight","fdp_a3"],
    ["接触係数・1→2 倍","precision_controls","volar_precision_two","volar_precision_stiff","fdp_a3"],
    ["基節骨・16→32 層","dorsal_layers","dorsal_footprint_section4_sixteen","dorsal_footprint_section4_thirty_two","p1_dorsal"],
    ["弾性支持・32→64 層","footprint_layers","dorsal_bond_section4_thirty_two","dorsal_bond_section4_sixty_four","p1_dorsal"],
    ["屈曲 86.5°・2→4 層","paired_steps","volar_precision_two_half_degree","volar_precision_four_half_degree","fdp_a3"],
    ["角度・1→0.5°","paired_steps","volar_precision_sixteen","volar_precision_sixteen_half_degree","fdp_a3"],
    ["断面形状・320 列","section_components","volar_section4_facets_x16","volar_section4_analytic_x16","fdp_a3"],
    ["外縁・8→16 倍","fds_margin","volar_section4_fds_margin_x8","volar_section4_fds_margin_x16","fds_p2"]
  ];
  for(const [text,study,a,b,key] of options){
    const j=studies.findIndex(s=>s.key===study);
    const s=studies[j];
    const i=s?.pairs.findIndex(p=>s.names[p.first]===a&&s.names[p.second]===b&&p.pressure[key]);
    if(i==null||i<0)continue;
    const button=element("button",text);
    button.onclick=()=>linkedChoice(j,i,key);
    presets.push({button,j,i,key});
    row.append(button);
  }
  row.hidden=!presets.length;
}
function stepName(id,axis,s){
  const r=trials[id];
  if(axis==="solid_layers")return r.layers?r.layers+" 層":"シェル";
  const v=r.settings?.[axis];
  if(v==null)return s.names[id];
  if(typeof v==="boolean")return v?"あり":"なし";
  if(axis==="layer_spacing")return v==="uniform"?"等間隔":"表層を細分";
  if(axis==="volar_grid")return ({native:"標準",coarse:"粗",fine:"細"})[v]||v;
  if(axis==="fdp_section")return ({mesh:"初期格子",facets:"直線",analytic_offset:"厚さ方向のみ",analytic_profile:"基準面のみ",analytic:"両方"})[v]||v;
  return v+({penalty:" 倍",increment:"°",support_layers:" 層",section_order:" 点",contact_points:" 点",
    fds_edge_factor:" 倍",fdp_width_factor:" 倍",fdp_length_factor:" 倍",a3_refinement:" 倍"}[axis]||"");
}
function chain(s,p,key){
  const pane=find("sequence");
  pane.replaceChildren();
  pane.hidden=true;
  for(const {button,j,i,key:k} of presets){
    button.setAttribute("aria-pressed",studies[j]===s&&s.pairs[i]===p&&key===k);
  }
  if(!p)return;
  const series=s.checks.filter(c=>c.axis===p.axis&&c.ids.includes(p.first)&&c.ids.includes(p.second));
  if(!series.length)return;
  pane.hidden=false;
  pane.append(element("strong","三段階の確認　"+(words[p.axis]||p.axis)+" ・ "+(words[key]||key)));
  for(const check of series){
    const group=element("div",null,"chain");
    const status=element("div",null,"series-result");
    group.append(status);
    const steps=check.ids.map(id=>stepName(id,p.axis,s));
    const marked=check.violations?.includes(key+"_p95_MPa");
    const ids=check.ids;
    const segments=[0,1].map(h=>s.pairs.findIndex(q=>q.first===ids[h]&&q.second===ids[h+1]));
    const valid=!check.reason&&segments.every(i=>s.pairs[i]?.pressure[key]);
    status.append(element("b",steps.join(" → ")));
    const label=check.reason?"比較不能":valid?(marked?"面圧は未達":"面圧は合格"):"面圧に欠測あり";
    status.append(element("span",label,!valid?"other":marked?"bad":"good"));
    const message=check.reason||(check.ok?"全項目合格":"全項目の判定は未達");
    status.append(element("small",message));
    status.title=ids.map(id=>s.names[id]).join(" → ");
    for(const [h,i] of segments.entries()){
      const q=s.pairs[i], v=q?.pressure[key];
      const btn=element("button",null,"stage");
      const tag=element("span",steps[h]+" → "+steps[h+1]);
      btn.append(tag);
      if(v){
        btn.setAttribute("aria-pressed",String(p===q));
        const t=Math.abs(v.samples[v.peak]);
        btn.append(element("b",pct(v.relative,3)+"　"+number(t,5)+" MPa"),
                   element("small",pose(q.points[v.peak])+"　許容 "+number(v.limit,5)+" MPa"));
        tag.append(element("span",v.ok?"許容内":"超過",v.ok?"good":"bad"));
        btn.title=name(s,q)+" の最大差を表示";
        btn.onclick=()=>{
          linkedChoice(suite.value,i,key);
          find("info").scrollIntoView({block:"start"});
          find("peak").focus({preventScroll:true});
        };
      }else{
        btn.append(element("small",q?"共通する面圧なし":"単独検査で対象外"));
        btn.disabled=true;
      }
      group.append(btn);
    }
    pane.append(group);
  }
  pane.append(element("p","中→細で許容内に入り、粗→中も許容内か、最大絶対差が縮小すればその項目は合格です。数値を選ぶと上の図が切り替わります。","note"));
}

// 同じ姿勢での差と、それぞれの曲線の最大差を分ける。補間や閾値の再設定はしない。
const gridCells=[];
function refinementGrid(axis){
  const [s,p]=current(), root=find("refinement"),key=metric.value;
  gridCells.length=0;
  root.hidden=!p||s.key!=="paired_steps";
  if(root.hidden)return;
  const layers=axis==="solid_layers";
  for(const [j,b] of [...find("refineAxis").children].entries()){
    b.setAttribute("aria-pressed",Number(!layers)===j);
    b.onclick=()=>{
      refinementGrid(j?"increment":"solid_layers");
      draw();
    };
  }
  find("gridContact").textContent=words[key]||key;
  const grid=find("refineGrid");
  grid.replaceChildren();
  const ids=Object.keys(s.names);
  const values=axis=>[...new Set(ids.map(k=>axis==="solid_layers"?trials[k].layers:trials[k].settings.increment))]
    .sort((a,b)=>axis==="solid_layers"?a-b:b-a);
  const h=values("solid_layers"),d=values("increment");
  const step=(a,b)=>a+"→"+b;
  const cols=layers?d.map(t=>t+"°"):d.slice(1).map((t,j)=>step(d[j],t)+"°");
  const rows=layers?h.slice(1).map((n,j)=>step(h[j],n)+" 層"):h.map(n=>n+" 層");
  grid.style.setProperty("--cols",cols.length);
  grid.append(element("span","層数","gridHead"));
  for(const label of cols)grid.append(element("span",label,"gridHead"));
  const byCase=new Map(ids.map(id=>[trials[id].layers+":"+trials[id].settings.increment,id]));
  for(const [i,r] of rows.entries()){
    grid.append(element("b",r,"gridRow"));
    for(const [j,c] of cols.entries()){
      const a=byCase.get(h[i]+":"+d[j]), b=byCase.get(h[i+Number(layers)]+":"+d[j+Number(!layers)]);
      const at=s.pairs.findIndex(v=>v.first===a&&v.second===b&&v.axis===axis);
      const q=s.pairs[at],v=q?.pressure[key];
      const btn=element("button",null,"gridItem");
      grid.append(btn);
      const what=r+"・"+c;
      if(!v){
        btn.textContent="比較なし";
        btn.disabled=true;
        btn.setAttribute("aria-label",what+" 比較なし");
        continue;
      }
      const where=pose(q.points[v.peak]);
      const top=element("span",null,"gridTop");
      top.append(element("b",v.reference?pct(v.relative):number(Math.abs(v.samples[v.peak]),4)+" MPa"),
                 element("small",v.ok?"許容内":"超過",v.ok?"good":"bad"));
      const output=element("span",null,"gridLive");
      btn.append(top,element("small","最大　"+where,"gridPose"),output);
      btn.setAttribute("aria-pressed",q===p);
      btn.title=what+" の最大差を表示";
      btn.onclick=()=>{
        linkedChoice(suite.value,at,key);
        find("info").scrollIntoView({block:"start"});
        find("peak").focus({preventScroll:true});
      };
      gridCells.push({btn,output,caption:what+" "+top.textContent+" "+where,
        at:new Map(q.points.map(([phase,t],n)=>[phase+":"+t,v.samples[n]]))});
    }
  }
}
function compareAt(point){
  if(!gridCells.length)return;
  const key=point.join(":"),here=pose(point);
  find("refineHere").textContent=here+" の差　B − A（MPa）";
  for(const {btn,output,at,caption} of gridCells){
    const value=at.get(key);
    const label=value===undefined?"刻み外":value===null?"未定義":
      (value<0?"+":value>0?"−":"")+number(Math.abs(value),5);
    output.textContent=label;
    output.classList.toggle("missing",value==null);
    btn.setAttribute("aria-label",caption+"　"+here+" の差 "+label+(value==null?"":" MPa"));
  }
}

function changeStudy(){
  const s=studies[suite.value];
  find("go").href=s.links["pip.html"] || s.links["differences.csv"];
  find("go").textContent=s.links["pip.html"] ? "試験群の詳細を開く ↗" : "比較表を開く（CSV）↗";
  find("go").title=s.source;
  const options=s.pairs.flatMap((p,i)=>Object.keys(p.pressure).length?[[i,name(s,p)]]:[]);
  const labels=options.map(([,label])=>label);
  choices(pair,options.map(([i,label])=>{
    const p=s.pairs[i];
    return [i,labels.indexOf(label)===labels.lastIndexOf(label)?label:label+" ｜ "+s.names[p.first]+" → "+s.names[p.second]];
  }));
  pair.disabled=!options.length;
  metric.disabled=!options.length;
  find("pressure").hidden=!options.length;
  find("empty").hidden=!!options.length;
  changePair();
}
function changePair(){
  const [,p]=current();
  const options=Object.keys(p?.pressure||{}).sort((a,b)=>
    Number(b==="fdp_a3")-Number(a==="fdp_a3") || Number(b==="p1_dorsal")-Number(a==="p1_dorsal"));
  choices(metric,options.map(k=>[k,words[k]||k]));
  pair.title=pair.selectedOptions[0]?.textContent||"";
  if(p)changeMetric();
  else {chain(current()[0],null,"");refinementGrid("");}
}
function changeMetric(){
  const [s,p,v]=current();
  const info=find("info"),meta=element("div",null,"meta");
  meta.append(element("span",v.ok?"面圧差は許容内":"面圧差が基準外",v.ok?"good":"bad"),
      element("span",p.ok?"全比較項目は許容内":"比較項目に超過あり"),
      element("span",p.diagnostic?"診断用の組":"単独検査を通過した2条件"));
  const ids=element("div","A　"+s.names[p.first]+"　→　B　"+s.names[p.second],"ids");
  info.replaceChildren(element("strong",name(s,p)),ids,meta);
  setupMotion(p);
  series=signals[p.first]&&signals[p.second]?[p.first,p.second].map(id=>
    p.points.map(([b,a])=>signals[id].rows[b+":"+Math.round(a*2)][metric.value])):[];
  plotMetric.hidden=!series.length;
  find("totalNote").hidden=plotMetric.hidden;
  if(plotMetric.hidden)graphType=0;
  cursor.max=v.samples.length-1;
  cursor.value=v.peak;
  chain(s,p,metric.value);
  refinementGrid(p.axis);
  draw();
}

const axes=["P95 の差の絶対値　MPa","面圧 P95　MPa","法線荷重　N","接触面積　mm²"];
const plotMetric=find("plotMetric");
let graphType=0, series=[];
for(const [i,button] of Array.from(plotMetric.children).entries()){
  button.onclick=()=>{graphType=i;draw()};
}
function showData(index,here) {
  const box=find("observed");
  box.hidden=!series.length;
  if(box.hidden)return;
  const table=element("table"),header=table.createTHead().insertRow(),body=table.createTBody();
  table.setAttribute("aria-label",here+" の接触");
  for(const [title,unit] of [["条件"],["面圧 P95","MPa"],["法線荷重","N"],["接触面積","mm²"]]){
    const th=element("th",title);
    th.scope="col";
    if(unit) th.append(element("span",unit));
    header.append(th);
  }
  for(const [j,values] of series.entries()){
    const tr=body.insertRow(),head=element("th",j?"B":"A");
    head.scope="row";
    tr.append(head);
    for(const [k,value] of values[index].entries()){
      const td=tr.insertCell();
      td.textContent=value===null?"非接触":number(value,k===0?5:4);
      if(value!=null)td.title=value.toString();
    }
  }
  box.replaceChildren(table);
}
// P95 = (F / A) × (P95 / 平均面圧)。集計には全接触面の荷重と面積を使う。
function pressureParts(a,b){
  if(![...a,...b].every(z=>Number.isFinite(z)&&z>0))return null;
  const delta=b.map((v,i)=>Math.abs(v-a[i])<a[i]/2?
    Math.log1p((v-a[i])/a[i]):Math.log(v)-Math.log(a[i]));
  const [dp,df,da]=delta, change=b[0]-a[0], scale=change===0?a[0]:change/dp;
  const terms=[scale*df,-scale*da,scale*(dp+da-df)];
  const ratio=[a,b].map(([p,f,s])=>p*s/f);
  const total=terms.reduce((v,w)=>v+w,0);
  if(![...terms,...ratio].every(Number.isFinite)||Math.abs(total-change)>2e-12*Math.max(1,...terms.map(Math.abs)))
    throw new Error("面圧の内訳の不一致");
  return {terms,ratio,change};
}
function showTerms(index,here){
  const section=find("decomposition");
  section.hidden=!series.length;
  if(section.hidden)return;
  find("partitionHere").textContent=here;
  const data=pressureParts(...series.map(s=>s[index]));
  const out=find("pressureTerms"),total=find("pressureTotal"),note=find("pressureShape");
  out.replaceChildren();
  total.hidden=!data;
  if(!data){
    out.append(element("p","両条件で正の面圧・荷重・面積が得られる姿勢で内訳を表示します。","noTerms"));
    note.textContent="";
    return;
  }
  const signed=x=>Math.abs(x)<.000005&&x!==0?(x>0?"+":"−")+Math.abs(x).toExponential(1):
    (x>0?"+":x<0?"−":"")+number(Math.abs(x),5);
  const max=Math.max(...data.terms.map(Math.abs));
  for(const [i,name] of ["法線荷重","接触面積","分布"].entries()){
    const row=element("div",null,"pressureRow"),v=data.terms[i];
    const box=element("div",null,"track"),bar=element("i");
    bar.className=v<0?"minus":"plus";
    bar.style.width=(max?50*Math.abs(v)/max:0)+"%";
    box.append(bar);
    const amount=element("span",signed(v));
    amount.title=String(v);
    row.append(element("span",name),box,amount);
    out.append(row);
  }
  total.replaceChildren(element("span","P95 の差　B − A"),element("b",signed(data.change)+" MPa"));
  note.textContent="P95 ÷ 平均面圧　"+data.ratio.map((x,j)=>(j?"B ":"A ")+number(x,3)).join(" → ");
}
function downloadCSV(lines,filename){
  const url=URL.createObjectURL(new Blob([lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"}));
  const a=link("CSV",url);
  a.download=filename;
  a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
find("pressureDownload").onclick=()=>{
  const [s,p,v]=current();
  if(!v||!series.length)return;
  const columns=["suite","first","second","axis","contact","phase","angle_deg",
    "first_p95_MPa","first_normal_N","first_area_mm2","second_p95_MPa","second_normal_N","second_area_mm2",
    "first_factor","second_factor","normal_effect_MPa","total_area_effect_MPa","distribution_effect_MPa",
    "second_minus_first_MPa","limit_MPa","peak"];
  const lines=[columns.join(",")];
  p.points.forEach(([e,angle],i)=>{
    const [a,b]=series.map(t=>t[i]),parts=pressureParts(a,b);
    lines.push([s.key,p.first,p.second,p.axis,metric.value,e?"extension":"flexion",angle,...a,...b,
      ...(parts?.ratio||[null,null]),...(parts?.terms||[null,null,null]),
      v.samples[i]==null?null:-v.samples[i],v.limit,Number(i===v.peak)].join(","));
  });
  downloadCSV(lines,"pressure-"+metric.value+"-"+p.first+"-"+p.second+".csv");
};

const motionLabels={
  fds_radial_fdp_slip_mm:["橈側 FDS・FDP 滑走","mm"],
  fds_ulnar_fdp_slip_mm:["尺側 FDS・FDP 滑走","mm"],
  fdp_a3_slip_mm:["FDP・A3 滑走","mm"],
  a3_extension_mm:["A3 の伸び","mm"],
  fdp_tension_N:["FDP 張力","N"],
  holding_N_mm:["保持トルク","N·mm"],
  central_tension_N:["中央索張力","N"],
  central_fiber_strain:["中央索の線維ひずみ","%"],
  band_radial_tension_N:["橈側側索張力","N"],
  band_ulnar_tension_N:["尺側側索張力","N"],
  band_radial_section_z_mm:["橈側側索の位置 z","mm"],
  band_ulnar_section_z_mm:["尺側側索の位置 z","mm"],
};
const motionMode=find("motionMode"),motionCursor=find("motionCursor"),motionChart=find("motionGraph");
let motionData=null,selectedMotion="",motionDifference=false;
const motionUnits=k=>motionLabels[k][1]==="%"?100:1;
const fine=x=>Math.abs(x)>0&&Math.abs(x)<0.00001?x.toExponential(2):number(x,5);
function setupMotion(p){
  const panel=find("motion");
  panel.hidden=!p?.motion;
  motionData=null;
  if(panel.hidden)return;
  const f="a3_extension_mm" in p.motion;
  find("motionTitle").textContent=f?"同じ姿勢で滑走・伸び・張力を比べる":"同じ姿勢で中央索と側索を比べる";
  find("motionMethod").textContent=f?
    "滑走は荷重保持後の 0° から、法線荷重で加重した相対移動距離を累積した値です。A3 の伸びは中央面の周長を初期の幅で平均し、無荷重長を引いた値です。":
    "側索の z は基節骨の断面で測った背掌方向の座標です。背側が正です。線維ひずみは百分率で示し、B−A はパーセントポイントです。CSV では無次元で保存します。";
  const keys=signals[p.first].names;
  if(!keys.includes(selectedMotion))selectedMotion=f?"a3_extension_mm":"central_tension_N";
  const rows=[p.first,p.second].map(uid=>p.points.map(([b,a])=>signals[uid].rows[b+":"+Math.round(a*2)].motion));
  const buttons=keys.map(k=>{
    const [label,unit]=motionLabels[k],v=p.motion[k],b=element("button");
    const diff=element("span"),grade=element("span",k.endsWith("_section_z_mm")?
      fine(v.max_abs)+" mm":pct(v.relative,3),v.ok?"good":"bad");
    grade.setAttribute("aria-label",grade.textContent+(v.ok?" 許容内":" 許容超過"));
    b.append(element("span",label+" "+unit),diff,grade);
    b.onclick=()=>{selectedMotion=k;draw();};
    return {b,diff};
  });
  motionData={keys,rows,buttons};
  find("motionItems").replaceChildren(...buttons.map(x=>x.b));
  motionCursor.max=p.points.length-1;
}
function showMotion(p,index,here){
  if(!motionData||!p.motion)return;
  const {keys,rows,buttons}=motionData;
  const k=selectedMotion,j=keys.indexOf(k),v=p.motion[k],scale=motionUnits(k);
  const [label,unit]=motionLabels[k];
  const values=rows.map(samples=>samples.map(row=>row[j]*scale));
  const diff=rows[0].map((a,i)=>Math.abs(rows[1][i][j]-a[j])*scale);
  const title=(motionDifference?"差の絶対値　":"")+label+"　"+unit;
  motionChart.setAttribute("aria-label",title+(motionDifference?" と許容値":" 条件 A と B"));
  find("motionUnit").textContent=title;
  for(const [i,b] of Array.from(motionMode.children).entries())b.setAttribute("aria-pressed",!!i===motionDifference);
  find("motionAB").hidden=motionDifference;
  find("motionLimit").hidden=!motionDifference;
  plot(motionChart,p.points,index,motionDifference?[diff]:values,motionDifference?v.limit*scale:null);
  motionCursor.value=index;
  motionCursor.setAttribute("aria-valuetext",here);
  find("motionHere").textContent=here;
  const pressure=p.pressure[metric.value],at=series.map(row=>row[index][0]);
  const mp=x=>x==null?"接触なし":number(x,5)+" MPa";
  find("motionPressure").replaceChildren(
    element("b",here+"　"+words[metric.value]+" の面圧 P95"),
    element("span","A "+mp(at[0])+"　→　B "+mp(at[1])),
    element("span","往復の差 "+pct(pressure.relative),pressure.ok?"good":"bad"));
  const amount=x=>fine(x)+" "+unit;
  find("motionValues").replaceChildren(
    element("strong","A　"+amount(values[0][index])),element("strong","B　"+amount(values[1][index])),
    element("span","絶対差　"+amount(diff[index])));
  find("motionGrade").replaceChildren(element("span",v.ok?"許容内":"許容超過",v.ok?"good":"bad"),
    document.createTextNode("　"+pose(p.points[v.peak])+" で最大 "+amount(v.max_abs*scale)+"　許容値 "+amount(v.limit*scale)));
  for(const [i,{b,diff}] of buttons.entries()){
    const delta=(rows[1][index][i]-rows[0][index][i])*motionUnits(keys[i]);
    diff.textContent=(delta>0?"+":"")+fine(delta);
    b.setAttribute("aria-pressed",i===j);
  }
}
Array.from(motionMode.children).forEach((b,i)=>b.onclick=()=>{motionDifference=!!i;draw();});
find("motionP95").onclick=()=>{cursor.value=current()[2].peak;draw();};
find("motionPeak").onclick=()=>{cursor.value=current()[1].motion[selectedMotion].peak;draw();};
find("motionDownload").onclick=()=>{
  const [s,p,v]=current();
  const {keys,rows}=motionData;
  const lines=[["suite","first","second","axis","contact","branch","angle_deg","first_p95_MPa","second_p95_MPa","p95_limit_MPa",
      "quantity","first_value","second_value","second_minus_first","max_abs","reference_peak","limit","ok","peak"].join(",")];
  p.points.forEach(([e,a],i)=>{
    const prefix=[s.key,p.first,p.second,p.axis,metric.value,e?"extension":"flexion",a,...series.map(x=>x[i][0]),v.limit];
    keys.forEach((k,j)=>{
      const [x,y]=rows.map(table=>table[i][j]),w=p.motion[k];
      lines.push([...prefix,k,x,y,y-x,w.max_abs,w.reference_peak,w.limit,Number(w.ok),Number(i===w.peak)].join(","));
    });
  });
  downloadCSV(lines,"motion-"+metric.value+"-"+p.first+"-"+p.second+".csv");
};

function draw(){
  const [,p,v]=current();
  if(!v||!graph.clientWidth)return;
  const index=+cursor.value;
  const maxDiff=Math.abs(v.samples[v.peak]);
  const diff=graphType===0;
  const curves=diff?[v.samples.map(u=>u==null?null:Math.abs(u))]:
    series.map(values=>values.map(a=>a[graphType-1]));
  for(const [i,b] of Array.from(plotMetric.children).entries())b.setAttribute("aria-pressed",i===graphType);
  find("unitName").textContent=axes[graphType];
  find("threshold").hidden=!diff;
  find("legend").hidden=diff;
  graph.setAttribute("aria-label","角度別の"+axes[graphType]+(diff?" と許容値":" 条件 A と B"));
  plot(graph,p.points,index,curves,diff?v.limit:null);
  const m=v.samples[index]===null?null:Math.abs(v.samples[index]);
  const here=pose(p.points[index]);
  cursor.setAttribute("aria-valuetext",here);
  find("now").textContent=here;
  showData(index,here);
  compareAt(p.points[index]);
  showTerms(index,here);
  showMotion(p,index,here);
  const rows=element("dl");
  for(const [label,value] of [
    ["許容値",number(v.limit,5)+" MPa"],
    ["最大差の姿勢",pose(p.points[v.peak])],
    ["最大差での面圧",number(v.first)+" → "+number(v.second)],
    ["曲線差",pct(v.relative)],["片側だけ接触",v.unmatched+" 姿勢"]]){
    rows.append(element("dt",label), element("dd",value));
  }
  find("value").replaceChildren(element("span",here+" の面圧差"),element("strong",m===null?"比較値なし":number(m,5)+" MPa"),
    element("small",m===null?"共通する接触がありません":index===v.peak?"往復中の最大差":"最大 "+number(maxDiff,5)+" MPa"),rows);
}
function plot(graph,points,index,curves,limit=null){
  if(!graph.clientWidth)return;
  const w=graph.clientWidth,h=208,x0=43,x1=w-10,y0=15,y1=h-34;
  const diff=limit!=null;
  const values=curves.flat().filter(v=>v!=null);
  const floor=Math.min(0,...values)*1.10;
  const ceil=Math.max(limit||0,...values)*1.13;
  const span=ceil-floor||1;
  const y=x=>y1-(y1-y0)*(x-floor)/span;
  const x=i=>x0+(x1-x0)*i/Math.max(1,points.length-1);
  graph.setAttribute("viewBox","0 0 "+w+" "+h);
  graph.replaceChildren();
  function svg(tag,attrs,text){
    const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
    for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
    if (text!=null)node.textContent=text;
    graph.append(node);
  }
  for(let i=0;i<=4;i++){
    const a=floor+span*i/4;
    svg("line",{x1:x0,x2:x1,y1:y(a),y2:y(a),stroke:"#dce4e0"});
    svg("text",{x:x0-6,y:y(a)+4,"text-anchor":"end"},a?number(a,span<0.01?4:span<1?3:2):0);
  }
  const mid=points.findIndex(s=>s[0]===1)-1;
  const locations=mid>0?[0,mid,points.length-1]:[0,points.length-1];
  for(const i of locations){
    const align=i===0?"start":i===mid?"middle":"end";
    svg("text",{x:x(i),y:y1+23,"text-anchor":align},i===mid?points[i][1]+"°":pose(points[i]));
  }
  if(mid>0)svg("line",{x1:x(mid),x2:x(mid),y1:y0,y2:y1,stroke:"#bbc9c6","stroke-dasharray":"3 3"});
  if(diff)svg("line",{x1:x0,x2:x1,y1:y(limit),y2:y(limit),stroke:"#b65528","stroke-width":1.5,"stroke-dasharray":"6 3"});
  const m=curves[0][index];
  svg("line",{x1:x(index),x2:x(index),y1:y0,y2:y1,stroke:"#172d32","stroke-opacity":.65});
  for(const [j,values] of curves.entries()){
    const color=j?"#5b52a3":"#006e64";
    let d="";
    for(const [i,u] of values.entries()){
      if(u==null)continue;
      d+=(values[i-1]==null?"M":"L")+x(i)+" "+y(u)+" ";
      if(values[i-1]==null&&values[i+1]==null)svg("circle",{cx:x(i),cy:y(u),r:2,fill:color});
    }
    svg("path",{d,stroke:color,"stroke-width":2,"stroke-dasharray":j?"5 3":"none",fill:"none","stroke-linejoin":"round"});
    if(values[index]!=null)svg("circle",{cx:x(index),cy:y(values[index]),r:j?3.4:5.5,stroke:"white",
      "stroke-width":j?1:2,fill:diff&&m>limit?"#a84323":color});
  }
}
function attachGraph(chart, slider, update) {
  const select=e=>{
    const rect=chart.getBoundingClientRect();
    slider.value=Math.round((e.clientX-rect.left-43)*Number(slider.max)/(rect.width-53));
    update();
  };
  chart.onpointerdown=e=>{chart.setPointerCapture(e.pointerId);select(e)};
  chart.onpointermove=e=>{if(chart.hasPointerCapture(e.pointerId))select(e)};
  slider.oninput=update;
  new ResizeObserver(update).observe(chart);
}
function surfaceView(){
  if(!surface.length)return;
  find("trace").hidden=find("traceLink").hidden=false;
  const axis=find("traceAxis"),zone=find("traceZone"),order=find("traceOrder");
  const labels={layers:"厚さ方向の層数",penalty:"接触剛性の倍率",width:"FDP の幅分割",curved:"FDP の幅分割と曲面補間"};
  const metrics=["pressure_MPa","primary_MPa","secondary_MPa"];
  const names=["面圧","A3 の法線応力","FDP の法線応力"];
  choices(axis,Object.entries(labels).filter(([key])=>surface.some(r=>r.axis===key)));
  function rows(){
    const baseline=axis.value==="width"||axis.value==="curved";
    return surface.filter(r=>r.zone===zone.value&&(r.axis===axis.value||
      (baseline&&r.axis==="penalty"&&r.level===1))).sort((a,b)=>a.level-b.level);
  }
  function draw(){
    const list=find("traceRows"),data=rows();
    list.replaceChildren();
    const values=data.flatMap(r=>[r.values,r.reintegrated].flatMap(t=>metrics.map(k=>t[k])));
    const lo=Math.floor(Math.min(0,...values)*10)/10;
    const hi=Math.ceil(Math.max(...values)*10)/10;
    const pos=v=>(v-lo)/(hi-lo)*100+"%";
    find("traceScale").textContent=number(lo,1)+" 〜 "+number(hi,1)+" MPa";
    for(const r of data){
      const s=r[order.value],row=element("div",null,"traceRow"),id=element("div");
      row.setAttribute("role","listitem");
      id.title=r.source;
      id.append(element("strong",axis.value==="layers"?r.level+" 層":"× "+r.level),
        element("small","面 #"+s.face));
      const bars=element("div",null,"traceBars"),info=element("div");
      for(const [i,k] of metrics.entries()){
        const v=s[k],line=element("div",null,"traceLine"),track=element("span"),bar=element("b");
        line.title=names[i]+"　"+number(v,6)+" MPa";
        line.setAttribute("role","img");
        line.setAttribute("aria-label",line.title);
        bar.style.left=pos(Math.min(0,v));
        bar.style.width=Math.abs(v)*100/(hi-lo)+"%";
        track.append(bar);
        if(lo<0){
          const zero=element("i");
          zero.style.left=pos(0);
          track.append(zero);
        }
        line.append(track,element("em",number(v,4)));
        bars.append(line);
      }
      info.append(element("small","接触 "+number(s.active_area_mm2,5)+" mm²"),
        element("small","法線力 "+number(s.normal_N,5)+" N"));
      row.append(id,bars,info);
      list.append(row);
    }
    const note={layers:"全体の立体で、厚さ方向の分割を変えました。",penalty:"2 層の連成モデルで、接触剛性だけを変えました。",
      width:"FDP の幅方向を線形補間で細分化しました。",curved:"1 倍は元の格子です。2 倍からは FDP の幅方向を曲面に沿って細分化しました。"};
    const change=Math.max(...data.map(r=>Math.abs(r.values.pressure_MPa-r.reintegrated.pressure_MPa)));
    const diff=change>0&&change<1e-6?change.toExponential(2):number(change,6);
    find("traceInfo").textContent=note[axis.value]+
      "表示した "+data.length+" 条件で、積分次数を上げたときの面圧差は最大 "+diff+" MPa です。";
  }
  axis.onchange=zone.onchange=order.onchange=draw;
  find("traceDownload").onclick=()=>{
    const data=rows(),keys=Object.keys(data[0].values);
    const lines=[["axis","factor","source","sha256","contact","pose","zone","order",...keys].join(",")];
    for(const r of data)for(const [k,n] of [["values",4],["reintegrated",8]]){
      lines.push([r.axis,r.level,r.source,r.sha,"fdp_a3","e73",r.zone,n,...keys.map(key=>r[k][key])].join(","));
    }
    downloadCSV(lines,"surface-e73-"+axis.value+"-"+zone.value+".csv");
  };
  draw();
}

function insertionView(){
  if(!insertions.length)return;
  find("insertion").hidden=false;
  find("tipLink").hidden=false;
  const fix=find("tipFix"), pair=find("tipPair"), metric=find("tipMetric");
  const chart=find("tipGraph"), slider=find("tipCursor");
  const fields={
    peak_tensile_MPa:"最大軸応力",
    minimum_J:"最小体積比 J",
    peak_shear_MPa:"最大せん断応力",
    peak_compressive_MPa:"最小軸応力",
    peak_energy_MPa:"最大ひずみエネルギー密度"
  };
  const support=t=>{
    const s=t.settings;
    return s.central_mount==="clamp"?"全厚固定":!s.support_layers?"面で直接固定":
      "弾性支持層 "+s.support_modulus+" MPa・"+s.support_layers+" 層";
  };
  const spacing=t=>t.settings.layer_spacing==="uniform"?"等間隔":"表層を細分";
  const title=p=>{
    const [a,b]=p.ids.map(id=>trials[id]);
    return p.axis==="solid_layers"?a.layers+" → "+b.layers+" 層　"+spacing(a):
      a.layers+" 層　"+spacing(a)+" → "+spacing(b);
  };
  const groups=insertions.map(p=>support(trials[p.ids[0]]));
  choices(fix,Array.from(new Set(groups),k=>[k,k]));
  choices(metric,Object.entries(fields));
  const current=()=>insertions[+pair.value];
  const turn=()=>current().points.findIndex(p=>p[0]===1)-1;
  const peak=()=>{
    const {aa,bb}=current().curves[metric.value];
    const distance=i=>Math.abs(aa[i]-bb[i]);
    return aa.reduce((j,_,i)=>distance(i)>distance(j)?i:j,0);
  };
  function row(values){
    const tr=element("tr");
    tr.append(...values.map(v=>element("td",v)));
    return tr;
  }
  const sign=x=>(x>0?"+":"")+number(x,5);
  function update(){
    const p=current(), name=metric.value, v=p.curves[name], i=+slider.value;
    const unit=name==="minimum_J"?"":name==="peak_energy_MPa"?" mJ/mm³":" MPa";
    const caption=fields[name]+unit, here=pose(p.points[i]);
    find("tipUnit").textContent=caption;
    chart.setAttribute("aria-label",caption+"　"+title(p));
    find("tipNow").textContent=here;
    slider.setAttribute("aria-valuetext",here);
    plot(chart,p.points,i,[v.aa,v.bb]);
    const dl=element("dl");
    for (const [label,value] of [
      ["A → B",number(v.aa[i],5)+" → "+number(v.bb[i],5)],
      ["変形の寄与",sign(v.field_change[i])],
      ["評価点の寄与",sign(v.position_change[i])],
      ["最大差の姿勢",pose(p.points[peak()])]
    ])dl.append(element("dt",label),element("dd",value));
    find("tipValue").replaceChildren(element("span",here+" の差　B − A"),
      element("strong",sign(v.bb[i]-v.aa[i])+unit),dl);
    const fmt=k=>number(v[k][i],5);
    find("tipExchange").replaceChildren(row(["変形 A",fmt("aa"),fmt("ab")]),row(["変形 B",fmt("ba"),fmt("bb")]));
    const depth=k=>["top","bottom"].map(d=>number(v[k+"_from_"+d+"_mm"][i]*1000,2)).join(" / ");
    find("tipPositions").replaceChildren(
      row(["A の極値点",depth("first"),fmt("aa"),fmt("second_at_first_peak")]),
      row(["B の極値点",depth("second"),fmt("first_at_second_peak"),fmt("bb")]));
    find("tipMean").textContent="同じ姿勢、領域全体の平均軸応力　"+p.means.map(t=>number(t[i],5)).join(" → ")+" MPa";
    find("tipIds").textContent="試行 ID　"+p.ids.join(" → ");
  }
  function changePair(){
    slider.max=current().points.length-1;
    slider.value=turn();
    update();
  }
  function group(){
    choices(pair,insertions.flatMap((p,i)=>groups[i]===fix.value?[[i,title(p)]]:[]));
    changePair();
  }
  function download(){
    const p=current(), cols=Object.keys(p.curves[metric.value]);
    const lines=[["first","second","axis","quantity","phase","angle_deg",...cols,
      "first_mean_axial_MPa","second_mean_axial_MPa"].join(",")];
    for(const [k,s] of Object.entries(p.curves))p.points.forEach(([e,a],i)=>{
      lines.push([...p.ids,p.axis,k,e?"extension":"flexion",a,...cols.map(c=>s[c][i]),...p.means.map(t=>t[i])].join(","));
    });
    downloadCSV(lines,"central-"+p.ids.join("-")+".csv");
  }
  find("tipDownload").onclick=download;
  find("tipTurn").onclick=()=>{slider.value=turn();update()};
  find("tipPeak").onclick=()=>{slider.value=peak();update()};
  fix.onchange=group;
  pair.onchange=changePair;
  metric.onchange=update;
  group();
  attachGraph(chart,slider,update);
}
find("peak").onclick=()=>{cursor.value=current()[2].peak;draw()};
metric.onchange=changeMetric;
suite.onchange=changeStudy;
pair.onchange=changePair;
library();
trialsView();
choices(suite,suiteNames);
addPresets();
changeStudy();
if(presets[0]?.key==="fdp_a3"&&studies[presets[0].j].key==="paired_layers")presets[0].button.click();
attachGraph(graph,cursor,draw);
attachGraph(motionChart,motionCursor,()=>{if(motionData&&current()[1]?.motion){cursor.value=motionCursor.value;draw();}});
surfaceView();
insertionView();
})();
