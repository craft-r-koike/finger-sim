"use strict";
const $ = id => document.getElementById(id);
const ids = ['plain','matrix','fiber','both'];
const title = {plain:'移行なし', matrix:'基質のみ', fiber:'線維のみ', both:'基質と線維'};
const options = pick => pick.map(([key,text])=>'<option value="'+key+'">'+text+'</option>').join('');
const num = (n,k=3)=>n.toFixed(k);
const pct = x=>num(x*100,2)+'%';
const sign = (x,k=3)=>(Math.abs(x)<.5*10**(-k)?num(0,k):(x>0?'+':'−')+num(Math.abs(x),k));
const MPa = x => num(x)+' MPa';
const file = d=> (d.distal?'遠位':'近位')+'側 / 長手 '+d.tip+' / '+d.rules.join(' × ')+' / '+num(d.ratio,2);
const plus = (v,b)=>v.map((q,k)=>q+b[k]);
const times = (v,t)=>v.map(q=>q*t);
const dot = (a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const mv = (m,v)=>m.map(row=>dot(row,v));
const cross = ([x,y,z],[p,q,r])=>[y*r-z*q,z*p-x*r,x*q-y*p];
const unit = a=>times(a,1/Math.hypot(...a));
const pi = Math.PI;
const views = {iso:[-.62,.41],side:[0,0],front:[-pi/2,0],top:[0,pi/2]};
let [yaw,pitch] = views.iso, frames=[];
function line(ctx,a,b,c,w,dash=[]){
  ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);
  ctx.strokeStyle=c;ctx.lineWidth=w;ctx.setLineDash(dash);ctx.stroke();ctx.setLineDash([]);
}
function camera(){
  const c=Math.cos(yaw), s=Math.sin(yaw), h=Math.cos(pitch), t=Math.sin(pitch);
  return [[c,s,0],[-s*t,c*t,h],[s*h,-c*h,t]];
}
function draw({canvas,geom,index},max){
  const width=canvas.clientWidth,height=canvas.clientHeight,dpr=Math.min(devicePixelRatio||1,3);
  if(!width || !height) return;
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  const ctx=canvas.getContext('2d'), rot=camera();
  ctx.scale(dpr,dpr);
  const r=Math.min((width-60)*.5,(height-22)*.5)/max;
  const project=v=>{let p=mv(rot,v);return [r*p[0],-r*p[1],r*p[2]]};
  const point=u=>project(mv(geom.F,u));
  ctx.save();ctx.translate(width*.5,height*.5);
  ctx.strokeStyle='#91a5ad';ctx.lineWidth=1.2;ctx.setLineDash([4,4]);
  ctx.beginPath();ctx.arc(0,0,r,0,2*pi);ctx.stroke();ctx.setLineDash([]);
  // 視線に垂直な2方向の写像 G。外周は G Gᵀ の固有値と固有方向から求める。
  const row=rot.map(v=>v.reduce((a,x,j)=>plus(a,times(geom.F[j],x)),[0,0,0]));
  const visible=unit(cross(row[0],row[1]));
  const a=dot(row[0],row[0]), b=-dot(row[0],row[1]), c=dot(row[1],row[1]);
  const theta=.5*Math.atan2(2*b,a-c), k=Math.hypot(a-c,2*b);
  const major=r*Math.sqrt((a+c+k)/2), minor=r*Math.sqrt(Math.max(0,(a+c-k)/2));
  const contour = new Path2D();
  contour.ellipse(0,0,major,minor,theta,0,2*pi);
  const ink=index?'#904416':'#205572';
  ctx.save();ctx.clip(contour);
  const grad=ctx.createRadialGradient(-.17*major,-.35*minor,0,0,0,major*1.08);
  grad.addColorStop(0,index?'#ffe5c2':'#c6e9f3');
  grad.addColorStop(1,index?'#da874d':'#4b90ae');
  ctx.fillStyle=grad;ctx.fill(contour);
  // 緯度・経度線は基準球上に配置し、法線の向きで奥側を除く。
  function wire(f){
    ctx.beginPath();let front=false;
    for(let i=0;i<=112;i++){
      const u=f(2*pi*i/112), here=dot(visible,u)>=-1e-9;
      if(here){const p=point(u);if(front)ctx.lineTo(...p.slice(0,2));else ctx.moveTo(...p.slice(0,2))}
      front=here;
    }
    ctx.strokeStyle=index?'#9942128c':'#154c6f8c';ctx.lineWidth=.85;ctx.stroke();
  }
  for(let i=-4;i<=4;i++){
    const z=Math.sin(i*pi/10),w=Math.cos(i*pi/10);
    wire(t=>[w*Math.cos(t),w*Math.sin(t),z]);
  }
  for(let j=0;j<10;j++){const f=pi*j/10;wire(t=>[Math.cos(t)*Math.cos(f),Math.cos(t)*Math.sin(f),Math.sin(t)])}
  ctx.restore();ctx.strokeStyle=ink;ctx.lineWidth=1.25;ctx.stroke(contour);
  const long=point(geom.axis), small=project(geom.min_after);
  for(const [v,t,w] of [[long,'#007970',2.5],[small,'#b93f3b',2]]){
     const u=times(v,-1);
     line(ctx,u,v,'#ffffffd9',w+2);
     line(ctx,u,v,t,w,v===small?[5,3]:[]);
  }
  const end=times(small,geom.stretches[2]);
  for(const dir of [-1,1]){
    ctx.beginPath();ctx.arc(dir*end[0],dir*end[1],3.4,0,2*pi);
    ctx.fillStyle='#b93f3b';ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=1;ctx.stroke();
  }
  ctx.restore();
  const base=[32,height-34];
  ctx.font='11px -apple-system, sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
  for(let i=0;i<3;i++){
    const d=[rot[0][i],-rot[1][i]];
    if(Math.hypot(...d)<.25)continue;
    line(ctx,base,plus(base,times(d,18)),'#678690',1.3);
    ctx.fillStyle='#486571';ctx.fillText(['x','y','z'][i],...plus(base,times(d,26)));
  }
}
function paint(){const max=Math.max(1.07,...frames.map(f=>f.geom.stretches[0]));frames.forEach(q=>draw(q,max))}
function noteView(k){for(const btn of $('camera').children)btn.setAttribute('aria-pressed',String(btn.dataset.camera===k))}
function rotate(canvas){
  let anchor=null;
  canvas.addEventListener('pointerdown',ev=>{
    if(!ev.isPrimary)return;
    canvas.setPointerCapture(ev.pointerId);anchor=[ev.clientX,ev.clientY,yaw,pitch];
  });
  canvas.addEventListener('pointermove',ev=>{
    if(!anchor||!ev.isPrimary||!canvas.hasPointerCapture(ev.pointerId))return;
    yaw=anchor[2]-(ev.clientX-anchor[0])*.012;
    pitch=Math.min(pi/2,Math.max(-pi/2,anchor[3]+(ev.clientY-anchor[1])*.012));
    noteView(null);paint();
  });
  canvas.addEventListener('lostpointercapture',()=>{anchor=null});
  canvas.addEventListener('keydown',ev=>{
    if(!['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(ev.key))return;
    ev.preventDefault();
    yaw+=ev.key==='ArrowRight'?.15:ev.key==='ArrowLeft'?-.15:0;
    pitch=Math.min(pi/2,Math.max(-pi/2,pitch+(ev.key==='ArrowUp'?.15:ev.key==='ArrowDown'?-.15:0)));
    noteView(null);paint();
  });
}
function table(head,rows){
  return '<table><thead><tr>'+head.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map((v,j)=>j?'<td'+(v.actual?' class="actual"':'')+'>'+(v.text??v)+'</td>':'<th scope="row">'+v+'</th>').join('')+'</tr>').join('')+'</tbody></table>';
}
function card(d,code,station,i){
  const g=d.geometry[code][station], w=d.witnesses.find(q=>q.motion===code&&q.material===code&&q.station===station);
  const el=document.createElement('article');el.className='frame';
  const stat=(label,v,u='')=>'<div><small>'+label+'</small><b>'+v+'</b><span class="unit">'+u+'</span></div>';
  el.innerHTML='<div class="head"><h3>'+title[code]+'</h3><span>要素 '+g.element.toLocaleString('ja-JP')+'　'+(code===station?'最大点':'指定点')+'</span></div>'+
   '<div class="stats">'+stat('せん断応力',num(w.shear_MPa),'MPa')+stat('体積比 J',num(g.J,4))+stat('最小伸長比',num(g.stretches[2],4))+'</div>'+
   '<canvas tabindex="0" role="img" aria-label="'+title[code]+'の変形。ドラッグまたは矢印キーで回転"></canvas>'+
   '<div class="inline"><span>主伸長比　大 → 小</span><b>'+g.stretches.map(x=>num(x,4)).join('　')+'</b></div>';
  $('pair').append(el);
  const canvas=el.querySelector('canvas');rotate(canvas);
  frames.push({canvas,geom:g,index:i});
  return w;
}
function comparisons(d,term,place){
  const [a,b]=[term.first,term.second], keys=['matrix','fiber','motion','station'];
  const max=Math.max(1e-12,...keys.map(k=>Math.abs(term[k+'_MPa'])));
  $('changeNote').textContent=title[a]+' → '+title[b]+'　'+sign(term.change_MPa)+' MPa';
  $('decompose').innerHTML=keys.map((k,i)=>{
    const x=term[k+'_MPa'],w=50*Math.abs(x)/max;
    return '<div class="part"><span>'+['基質','線維','変形場','評価位置'][i]+'</span><div class="track"><div class="'+(x>=0?'up':'down')+'" style="left:'+(x<0?50-w:50)+'%;width:'+w+'%"></div></div><b>'+sign(x)+'</b></div>';
  }).join('');
  const v=(m,l)=>d.witnesses.find(r=>r.motion===m&&r.material===l&&r.station===place).shear_MPa;
  $('cross').innerHTML=table(['変形 ＼ 材料',title[a],title[b]], [a,b].map(m=>[title[m],...[a,b].map(l=>({text:num(v(m,l),4),actual:m===l}))]));
  $('crossNote').textContent='要素 '+d.geometry[a][place].element+' の点、単位は MPa。緑は実際の組合せ。'+title[a]+'の変形を保ち、材料のみを変えた差は '+sign(v(a,b)-v(a,a),4)+' MPa です。';
  const agent=d.agents.find(r=>r.first===a&&r.second===b);
  $('fiberPanel').hidden=!agent;
  if(agent){
    const t=[a,b].map(x=>d.tension.find(r=>r.motion===x&&r.material===b));
    const p=[a,b].map(x=>d.portions.find(r=>r.station===x&&r.motion===x&&r.material===x));
    const h=['各条件の最大点',title[a],title[b]];
    const line=(label,f)=>[label,...p.map((z,i)=>f(z,t[i]))];
    $('fiber').innerHTML=table(h,[line('線維の伸長比',z=>num(z.fiber_stretch,5)),line('基本項のせん断 MPa',z=>num(z.base_MPa,4)),
      line('追加抵抗のせん断 MPa',z=>num(z.distortion_MPa,4)),line('引張線維のせん断 MPa',z=>num(z.fiber_MPa,5))])+
      table(['積分点での検査',title[a],title[b]],[line('最大点を含む要素',(_,z)=>z.peak_element),line('要素内の最大線維伸長比',(_,z)=>num(z.peak_max_stretch,5)),line('要素の線維エネルギー N·mm',(_,z)=>z.peak_energy_N_mm?z.peak_energy_N_mm.toExponential(2):'0'),line('移行域で伸長した体積割合',(_,z)=>pct(z.tensile_fraction))]);
    $('fiberNote').textContent='成分の大きさは方向が違う場合に単純加算できません。最大値の差を別に分解すると、体積 '+sign(agent.volume_MPa,5)+'、等容変形 '+sign(agent.isochoric_MPa,5)+'、線維の直接効果 '+sign(agent.fiber_MPa,5)+'、位置 '+sign(agent.station_MPa,5)+' MPa。変形の一部だけを入れ替える仮想状態を含む全24順序の平均です。';
  }
  $('shapePanel').hidden=d.changes.length===0;
  $('shape').innerHTML=table(['移行','係数','初期','材料の差','変形の差','位置の差','再平衡後','反復数'],[...d.changes].sort((a,b)=>ids.indexOf(a.material)-ids.indexOf(b.material)||a.coefficient-b.coefficient).map(r=>{
    const v=r.effects;
    return [title[r.material],'0.25 → '+r.coefficient,num(v.first_MPa),sign(v.direct_at_old_MPa),sign(v.motion_at_old_MPa),sign(v.shift_at_new_MPa),num(v.second_MPa),r.steps];
  }));
}
function update(){
  const d=casesData[Number($('study').value)],term=d.values[Number($('compare').value)];
  const site=$('station').value, a=term.first,b=term.second, separate=site==='peak';
  const p=separate?a:site,q=separate?b:site,ss=d.limits;
  $('studyInfo').textContent='中央索 各方向 '+d.rules[0]+' 点　/　支持層 各方向 '+d.rules[1]+' 点　/　区画の判定比 '+num(d.ratio,2)+'　/　共通 '+d.regions.toLocaleString('ja-JP')+' 区画　/　移行の深さ '+pct(d.depth);
  $('pair').replaceChildren();frames=[];
  const u=card(d,a,p,0),v=card(d,b,q,1);
  if(document.querySelector('[data-camera=minimum]').getAttribute('aria-pressed')==='true')document.querySelector('[data-camera=minimum]').click();else paint();
  const same=u.element===v.element&&d.points[ids.indexOf(p)].local.every((x,i)=>Math.abs(x-d.points[ids.indexOf(q)].local[i])<1e-10);
  $('insight').textContent=(same?'同じ材料点です。':'最大位置が移りました。')+'せん断応力の差は '+sign(v.shear_MPa-u.shear_MPa)+' MPa。最も圧縮された方向の長さは、初期の '+pct(frames[0].geom.stretches[2])+' から '+pct(frames[1].geom.stretches[2])+' へ変わりました。';
  const max=Math.max(...ss.map(x=>x.envelope_lower_MPa));
  $('cases').innerHTML=ss.map(x=>{
    const m=x.material,tone=a===m?'var(--a)':b===m?'var(--b)':'#819aac';
    const label='材料の移行 '+title[m]+'の最大点にそろえる';
    return '<button class="case" data-site="'+m+'" aria-pressed="'+(site===m)+'" title="'+label+'"><b>'+title[m]+'</b><div class="bar"><div style="width:'+100*x.envelope_lower_MPa/max+'%;background:'+tone+'"></div></div><span class="value">'+MPa(x.envelope_lower_MPa)+'</span><small>最大点の要素<b>'+x.element+'　J '+num(x.witness_J,3)+'</b></small><small>全域の J 下限<b>'+num(x.bond_min_lower_J,4)+'</b></small></button>';
  }).join('');
  $('boundNote').textContent='全域最大の上下限の幅は '+Math.max(...ss.map(r=>r.envelope_upper_MPa-r.envelope_lower_MPa)).toExponential(2)+' MPa 以下。再積分した力の残差は最大 '+Math.max(...ss.map(r=>r.force_residual_N)).toExponential(2)+' N。';
  comparisons(d,term,p);
  $('hashes').replaceChildren();
  for(const item of ['共通区画　'+d.id,'変形と引張線維　'+d.fiber,...d.changes.map(r=>title[r.material]+'　係数 '+r.coefficient+'　'+r.id)]){
    const line=document.createElement('div');line.textContent=item;$('hashes').append(line);
  }
}
$('camera').onclick=ev=>{
  const k=ev.target.dataset.camera;
  if(k==='minimum'){
    const [p,q]=frames.map(f=>f.geom.min_after);
    let n=cross(p,q);
    if(Math.hypot(...n)<1e-6)n=cross(p,Math.abs(p[0])>.95?[0,0,1]:[1,0,0]);
    n=times(unit(n),n[1]>0?-1:1);
    yaw=Math.atan2(n[0],-n[1]);pitch=Math.atan2(n[2],Math.hypot(n[0],n[1]));
    noteView(k);paint();return;
  }
  if(!views[k])return;
  [yaw,pitch]=views[k];noteView(k);paint();
};
$('cases').onclick=ev=>{
  const btn=ev.target.closest('button');if(!btn)return;
  $('station').value=btn.dataset.site;update();
  $('station').focus({preventScroll:true});
  if($('pair').getBoundingClientRect().top<0)$('station').scrollIntoView({block:'center'});
};
$('study').innerHTML=options(casesData.map((d,j)=>[j,file(d)]));
$('compare').innerHTML=options(casesData[0].values.map((x,j)=>[j,title[x.first]+' → '+title[x.second]]));
$('compare').value=String(casesData[0].values.findIndex(q=>q.first==='plain'&&q.second==='fiber'));
$('station').innerHTML=options([['peak','各条件の最大点'],...ids.map(m=>[m,title[m]+'の最大点に固定'])]);
for(const id of ['study','compare','station'])$(id).addEventListener('change',update);
window.addEventListener('resize',paint);
const resize=new ResizeObserver(paint);
resize.observe($('pair'));
update();
