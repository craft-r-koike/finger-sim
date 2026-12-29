// 貫入許容専用。全保存点を1回以上再生し、FEBioの途中結果と独立近似を区別する。
"use strict";
const {spawn}=require("node:child_process");
const {once}=require("node:events");
const fs=require("node:fs");
const {pathToFileURL}=require("node:url");
const path=require("node:path");
const {chromium}=require(process.env.PWCORE||"playwright-core");
async function run(input,output){
  if(!input||!output||fs.existsSync(output))throw Error("入力の flexion.html と未使用の MP4 出力先を指定してください");
  const browser=await chromium.launch({channel:process.env.ROM_BROWSER||"chrome",headless:true,args:["--enable-unsafe-swiftshader"]});
  let encoder;
  try{
    const errors=[];
    const page=await browser.newPage({viewport:{width:1920,height:1080},offline:true});
    page.on("pageerror",e=>errors.push(String(e)));
    await page.goto(pathToFileURL(path.resolve(input)).href);
    await page.waitForFunction(()=>typeof window.frameAt==="function");
    const data=await page.evaluate(()=>{
      if(!state.meshes.sheath||scenes.some(s=>!s.gl)||!["failed","approximate","rejected","completed","verified"].includes(state.status))
        throw Error("連続膜の診断記録と WebGL2 が必要です");
      document.body.classList.add("film");
      return {t:state.time_s,native:state.native,kind:state.status,first:state.time_s.findIndex((t,i)=>state.pip_deg[i]>=80&&state.dip_deg[i]>=80)};
    });
    await page.evaluate(()=>document.fonts.ready);
    const fps=30;
    encoder=spawn(process.env.FFMPEG||"ffmpeg",[
      "-loglevel","error","-n","-f","image2pipe","-framerate",String(fps),"-vcodec","png","-i","-",
      "-an","-c:v","libx264","-threads","3","-pix_fmt","yuv420p","-crf","16","-movflags","+faststart",output
    ],{stdio:["pipe","ignore","inherit"],windowsHide:true});
    const done=once(encoder,"close");
    encoder.stdin.on("error",e=>errors.push(String(e)));
    let frames=0;
    for(let i=0;i<data.t.length;i++){
      await page.evaluate(i=>{
        if(!i)reset(false);
        window.frameAt(i);
        if(document.body.scrollWidth>innerWidth||document.body.scrollHeight>innerHeight)
          throw Error("画面が動画の範囲を超えました");
      },i);
      const image=await page.screenshot();
      const width=i===data.t.length-1?0:data.t[i+1]-data.t[i];
      const count=Math.max(1,Math.round(width/data.t.at(-1)*540))+(i===0?23:i===data.t.length-1?52:i===data.first?31:0);
      for(let j=0;j<count;j++){
        if(errors.length||!encoder.stdin.writable)throw Error(errors.join("\n")||"エンコーダ停止");
        if(!encoder.stdin.write(image))await once(encoder.stdin,"drain");
        frames++;
      }
    }
    encoder.stdin.end();
    const [code]=await done;
    if(code||errors.length)throw Error(errors.join("\n")||"動画の書き出しに失敗しました");
    console.log(JSON.stringify({native:data.native,kind:data.kind,states:data.t.length,frames,fps,seconds:frames/fps}));
  }finally{
    if(encoder&&encoder.exitCode===null)encoder.kill();
    await browser.close();
  }
}
run(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1});
