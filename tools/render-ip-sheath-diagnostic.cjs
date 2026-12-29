// 全8部位版の組み付けと未達条件を示す専用の診断映像。合格試験の renderer とは分ける。
// node tools/render-ip-sheath-diagnostic.cjs 標準荷重のディレクトリ 短負荷のディレクトリ 出力.mp4
// 標準荷重のディレクトリの代わりに --pulse-only で、短負荷の滑走と変形だけを拡大する。
"use strict";
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PWCORE || "playwright-core");

function recording(dir, protocol) {
  const read = name => JSON.parse(fs.readFileSync(path.join(dir,"analysis",name),"utf8"));
  const report = read("summary.json");
  if (report.case.sheath !== "full" || report.case.sheath_section !== "base" ||
      report.case.variant !== protocol || !["failed","rejected"].includes(report.status)) {
    throw Error("標準形状の全8部位・未達の2試験だけを指定してください");
  }
  const prefix = report.status === "failed";
  const row = prefix ? report.partial : report;
  if (!row || !row.checks || !row.violations.length) throw Error("保存時刻の検証記録がありません");
  return {dir, file:path.join(dir,"analysis",prefix?"partial.html":"motion.html"),report,row};
}

async function render(base, pulse, output) {
  const single = base==="--pulse-only";
  const trials = [single?null:recording(base,"hold"),recording(pulse,"pulse")];
  let slip;
  if(single){
    const {report}=trials[1];
    if(report.status!=="rejected" || report.violations.some(k=>!["pip","dip"].includes(k)))
      throw Error("短負荷の単独映像は可動域以外の検査を通過した場合のみ作成できます");
    const lines=fs.readFileSync(path.join(pulse,report.id,"results","series.csv"),"utf8").trim().split(/\r?\n/);
    const header=lines.shift().split(","),col=header.indexOf("fds_radial_fdp_slip_mm");
    slip=lines.map(line=>{
      const row=line.split(",");
      return [Number(row[0]),Number(row[col])];
    });
    if(Math.abs(slip.at(-1)[1]-report.metrics.fds_radial_fdp_cycle_slip_mm)>1e-6)
      throw Error("滑走履歴と最終値が一致しません");
  }
  if (!output || fs.existsSync(output)) throw Error("新しい MP4 のパスが必要です");
  const browser = await chromium.launch({channel:process.env.ROM_BROWSER||"chrome",headless:true,
    args:["--enable-unsafe-swiftshader"]});
  let encoder;
  try {
    const page = await browser.newPage({viewport:{width:1920,height:1080},offline:true});
    const errors = [];
    page.on("pageerror",e=>errors.push(String(e)));
    const fps = 30;
    encoder = spawn(process.env.FFMPEG||"ffmpeg",[
      "-loglevel","error","-n","-f","image2pipe","-framerate",String(fps),"-vcodec","png","-i","-",
      "-an","-c:v","libx264","-threads","3","-pix_fmt","yuv420p","-crf","16","-movflags","+faststart",output
    ],{stdio:["pipe","ignore","inherit"],windowsHide:true});
    const done=once(encoder,"close");
    encoder.stdin.on("error",e=>errors.push(String(e)));
    let frames=0;
    const parts=[];
    async function capture(count) {
      if (errors.length || !encoder.stdin.writable) throw Error(errors.join("\n")||"FFmpeg が終了しました");
      const image=await page.screenshot();
      for(let j=0;j<count;j++){
        if (!encoder.stdin.write(image)) await once(encoder.stdin,"drain");
        frames++;
      }
    }
    if(!single){
    await page.goto(pathToFileURL(path.resolve(base,"assembly.html")).href);
    await page.waitForFunction(()=>typeof ready!=="undefined"&&ready);
    await page.addStyleTag({content:`
      main{max-width:1880px;padding:32px 42px}body{font-size:19px}
      small,h2,#help,#note{font-size:18px}nav button{font-size:21px}
      #bands button{font-size:23px}#cut{height:330px}#scene{min-height:410px}
      #legend,#stage{font-size:19px}footer{font-size:16px}#help2{display:none}
    `});
    await page.evaluate(()=>{
      if(model.bands.length!==8 || model.section!=="base")throw Error("腱鞘の組み付けが不一致です");
      el("help").textContent="初期配置　／　組み付け順の確認　・　長さ mm";
      el("note").textContent="薄膜を含む連続した腱鞘。白線は補強線維の方向。A1 近位は基節骨に支持された仮の掌側板に結合。";
      document.querySelector("h1").textContent="右示指　／　8 部位の屈筋腱鞘";
    });
    await page.evaluate(()=>document.fonts.ready);
    for (const [step,region,angle,seats] of [[0,3,0,false],[1,3,-.55,true],[1,2,-Math.PI/2,false],[2,5,-1.26,false],[3,2,-1.40,false]]) {
      await page.evaluate(([step,region,angle,seats])=>{
        el("stages").children[step].click();el("bands").children[region].click();
        if(el("seats").checked!==seats)el("seats").click();
        pose(angle);
        if(document.body.scrollHeight>innerHeight)throw Error("組み付け画面に収まりません");
      },[step,region,angle,seats]);
      await capture(step===1?63:48);
    }
    parts.push({assembly_frames:frames});
    }
    for(const [chapter,source] of [...trials,trials[1]].entries()){
      if(!source)continue;
      const {file,report,row}=source;
      await page.goto(pathToFileURL(path.resolve(file)).href);
      await page.waitForFunction(()=>typeof window.showState==="function");
      const times=await page.evaluate(({chapter,status,n,slip})=>{
        if(!fullSheath || data.status!==status || data.times.length!==n || !ch.fds_total_input_N ||
          views.some(v=>!v.gl))throw Error("全腱鞘の保存状態と映像の対応が不正です");
        document.body.classList.add("film","glide");
        setView(chapter===2?1:0);
        document.querySelector("header small").textContent="診断用　／　可動域未達　　　右示指　・　FEBio　／　全 8 部位";
        document.querySelector("h1").firstChild.textContent=["標準荷重での屈曲　","短い屈筋負荷と伸筋への切り替え　","掌側板と側副靱帯の変形　"][chapter];
        $("flag").style.fontSize="21px";
        $("note").textContent=[
          "腱鞘と屈筋腱の表面貫入の上限は 0.004 mm。許容値を超えた時点からの運動は到達角の評価から除外。",
          "入力は近位端の腱荷重のみ。右の黄点は同じ節点を追跡。下段のプーリー荷重は腱と鞘の接触で生じた力。",
          "同じ短い負荷の試行を骨を透かして再生。黄線は掌側板の尺側縁。長さの変化は初期長に対する割合。"
        ][chapter];
        regionSelect.value=chapter?"a3":"a5";
        views[0].pitch=[-.66,-.17,.47][chapter];views[0].zoom=.76;
        if(chapter!==2)views[2].pitch=-.42;
        if(slip){
          if(slip.length!==n || slip.some(([t,s],j)=>!Number.isFinite(s)||Math.abs(t-data.times[j])>1e-7))
            throw Error("FDS と FDP の滑走量に対応する時刻がありません");
          window.contactSlip=slip;
          $("flag").textContent="屈曲目標未達";
          if(chapter===1){
            regionSelect.value="a2";
            views[2].pitch=-.70;views[2].zoom=2.35;
            $("note").textContent="黄点は同じ組織の節点を追跡。右下は浅指屈筋腱（FDS）橈側束と深指屈筋腱（FDP）の接触中の累積滑走。腱と鞘の接触荷重は全区間で 0 N。";
            $("slide").replaceChildren(document.createTextNode("FDS 橈側束と FDP の累積滑走　"),$("fdp"));
            // 初期表面から分岐域の FDP 節点を一つ選ぶ。移動中は番号を変えない。
            const m=data.meshes.fdp;
            let pos=0,nearest=Infinity;
            for(let k=0;k<m.n;k++){
              const r=Math.hypot(m.coords[3*k]+24,m.coords[3*k+1]-1.5,m.coords[3*k+2]+8);
              if(r<nearest){pos=k;nearest=r}
            }
            m.tracker=[pos];
          }
        }
        const panel=document.createElement("div");
        panel.id="regions";
        const ids=sheathIds.slice(0,8);
        panel.innerHTML='<div>プーリー<br>法線荷重 (N)<br>線維ひずみ (%)</div>'+ids.map((k,j)=>
          '<div><strong style="color:'+sheathPalette[j]+'">'+k.toUpperCase()+
          '</strong><br><span id="load-'+k+'"></span><br><span id="strain-'+k+'"></span></div>'
        ).join("");
        document.querySelector(".pane").append(panel);
        return data.times;
      },{chapter,status:report.status,n:row.states || report.steps+1,slip});
      await page.addStyleTag({content:`
        .glide section{height:644px}.glide .keys{font-size:17px;margin:14px 0;gap:5px 13px}
        .glide #flag{color:#ffbe74}.glide h1{font-size:33px}
        .glide .pane:first-child .reading{font-size:19px;padding:8px 14px;top:11px;bottom:auto}
        .glide .pane:first-child canvas{height:calc(100% - 110px)}
        #regions{position:absolute;bottom:0;width:100%;padding:10px 21px;
          background:#0d1c29;border-top:1px solid #344c61;display:grid;grid-template-columns:156px repeat(8,1fr);
          font:19px/1.55 "Segoe UI","Yu Gothic UI",sans-serif;text-align:right;color:#e4eef5}
        #regions>div:first-child{text-align:left;color:#afcde0}
        .glide #slide select{appearance:none;border:0;font-weight:bold;font-size:18px;color:#79e6d1}
      `});
      await page.evaluate(()=>document.fonts.ready);
      const start=frames;
      let first=-1;
      for(let j=0;j<times.length;j++){
        const excess=await page.evaluate(([j,chapter])=>{
          window.showState(j,chapter===2?1:0);
          if(window.contactSlip){
            $("pip").textContent=data.pip[j].toFixed(2)+"°";
            $("dip").textContent=data.dip[j].toFixed(2)+"°";
            if(chapter===1){
              $("zoom").textContent="A2 周囲　／　屈筋腱の分岐と滑走";
              $("fdp").textContent=window.contactSlip[j][1].toFixed(3)+" mm";
            }
          }
          for(const k of sheathIds.slice(0,8)){
            $("load-"+k).textContent=ch["pulley_"+k+"_normal_N"][j].toFixed(4);
            $("strain-"+k).textContent=(100*ch["pulley_"+k+"_strain"][j]).toFixed(3).replace("-0.000","0.000");
          }
          if(document.body.scrollHeight>innerHeight)throw Error("診断画面に収まりません");
          const over=data.first_excess_s!=null && data.times[j]+1e-7>=data.first_excess_s;
          const key=document.querySelector(".pane:first-child .reading");
          key.style.color=over?"#ffbd92":"#e1f4ff";
          key.style.background=over?"#622d23":"#102031ed";
          key.textContent=over?"貫入許容値を超過　／　以後は診断のみ":
            chapter?"5% 許容　｜　屈曲 ≧ 76°　　伸展 ≦ −9.5°":"白線は同一断面　・　黄点は追跡中の節点";
          return over;
        },[j,chapter]);
        if(excess && first<0)first=j;
        const dt=single?.0005:chapter?.0007:.00034;
        const step=j+1===times.length?1:Math.max(1,Math.round((times[j+1]-times[j])/dt));
        await capture(step+(j===0?24:j===times.length-1?55:j===first?38:0));
      }
      parts.push({id:report.id,status:report.status,states:times.length,first_excess_s:times[first]??null,frames:frames-start});
    }
    encoder.stdin.end();
    const [code]=await done;
    if(code || errors.length)throw Error(errors.join("\n")||"エンコードが終了しませんでした");
    console.log(JSON.stringify({parts,frames,fps,seconds:frames/fps}));
  }finally{
    if(encoder && encoder.exitCode===null)encoder.kill();
    await browser.close();
  }
}
render(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1});
