"use strict";
// 色はその面の最大の体積配分。線維と力の計算では二方向と移行域の重みを保つ。
const sheathIds=["a1","a2","c1","a3","c2","a4","c3","a5","web"];
const sheathPalette=["#689bfd","#48ccb7","#ffb647","#64adff","#fb8b3c","#49c8b9","#ffad4a","#90bbff","#92a9ba"];

function sheathItems(m,v,showFibers,alpha=1,selected=-1){
  if(!m.groups){
    const groups=sheathIds.map(()=>[]);
    for(let j=0;j<m.faces.length;j+=3){
      const owner=m.owners[(j/3)%m.owners.length];
      groups[owner].push(m.faces[j],m.faces[j+1],m.faces[j+2]);
    }
    m.groups=groups.map(q=>new Uint32Array(q));
  }
  const items=m.groups.map((f,k)=>({v,f,color:sheathPalette[k],
    alpha:alpha*(k===8?.28:selected>=0&&selected!==k?.50:1)}));
  if(showFibers){
    const lines=new Float32Array(6*m.fibers.length);
    let n=0;
    for(const fiber of m.fibers){
      for(const sign of [-1,1]){
        const u=.5+sign*fiber[4],w=.5+sign*fiber[5];
        for(let k=0;k<3;k++){
          lines[n++]=(1-w)*((1-u)*v[3*fiber[0]+k]+u*v[3*fiber[1]+k])
                      +w*((1-u)*v[3*fiber[2]+k]+u*v[3*fiber[3]+k]);
        }
      }
    }
    items.push({v:lines,lines:Uint32Array.from({length:n/3},(_,i)=>i),color:"#f2fbff",alpha:.84,lift:.0008});
  }
  return items;
}

function sheathStatus(id,ch,i){
  const force=ch["pulley_"+id+"_normal_N"][i],strain=ch["pulley_"+id+"_strain"][i];
  return "法線荷重 "+force.toFixed(4)+" N　線維ひずみ "+(strain*100).toFixed(2)+"%";
}
