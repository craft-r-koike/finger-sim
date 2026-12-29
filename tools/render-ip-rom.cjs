// 保存した FEBio の各状態を必ず一度は描く。軟組織の補間・角度の補正は行わない。
// node tools/render-ip-rom.cjs motion.html motion.mp4
"use strict";
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const fs = require("node:fs");
const path = require("node:path");
const {pathToFileURL} = require("node:url");
const {chromium} = require(process.env.PWCORE || "playwright-core");

async function render(input, output, mode) {
  const glide=mode==="--glide";
  if (mode && !glide) throw Error("追加の表示指定には --glide を使用してください");
  if (!input || !output || !fs.existsSync(input) || fs.existsSync(output)) {
    throw Error("入力 HTML と新規 MP4 のパスを指定してください");
  }
  const browser = await chromium.launch({
    channel: process.env.ROM_BROWSER || "chrome", headless: true, args: ["--enable-unsafe-swiftshader"]
  });
  let encoder;
  try {
    const page = await browser.newPage({viewport: glide?{width:1920,height:1080}:{width:1600,height:960},offline:true});
    const errors = [];
    page.on("pageerror", e => errors.push(String(e)));
    await page.goto(pathToFileURL(path.resolve(input)).href);
    await page.waitForFunction(() => typeof window.showState === "function");
    const {times, peak, last} = await page.evaluate(glide => {
      if (data.status !== "completed" || views.some(s => !s.gl)) {
        throw Error("合格した検査結果と WebGL2 が必要です");
      }
      document.body.classList.add("film");
      if(glide){
        if(!ch.fds_total_input_N || !ch.fds_radial_junction_N || ![data.pip,data.dip].every(a=>{
          const j=a.indexOf(Math.max(...a));
          return a[j]>=80 && Math.min(...a.slice(j))<=-10;
        }))throw Error("共通腱と両関節の到達を確認できません");
        document.body.classList.add("glide");
      }
      return {times:data.times,peak:data.pip.indexOf(Math.max(...data.pip)),last:data.times.length-1};
    },glide);
    await page.evaluate(() => document.fonts.ready);
    const fps = 30;
    encoder = spawn(process.env.FFMPEG || "ffmpeg", [
      "-loglevel", "error", "-n", "-f", "image2pipe", "-framerate", String(fps),
      "-vcodec", "png", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
      "-threads", "3", "-pix_fmt", "yuv420p", "-crf", "16", "-movflags", "+faststart", output
    ], {stdio: ["pipe", "ignore", "inherit"], windowsHide: true});
    const finished = once(encoder, "close");
    encoder.stdin.on("error", e => errors.push(String(e)));
    const write = async frame => {
      if (errors.length || !encoder.stdin.writable) throw Error(errors.join("\n") || "FFmpeg が終了しました");
      if (!encoder.stdin.write(frame)) await once(encoder.stdin, "drain");
    };
    let frames = 0;
    const passes=glide?[0,1,2]:[0,1];
    for (const view of passes) {
      for (let i = 0; i < times.length; ++i) {
        await page.evaluate(([j,k,glide]) => {
          if(glide && !j)setView(k);
          window.showState(j,k);
          if(glide && (!j || j===total-1) && document.body.scrollHeight>innerHeight)
            throw Error("動画の高さに収まりません");
        }, [i,view,glide]);
        const frame = await page.screenshot();
        // 3 ms を 2 フレームに減速。自動細分された状態も 1 フレーム以上表示する。
        const repeated = i === times.length-1 ? 1 : Math.max(1, Math.round((times[i+1]-times[i])/0.0015));
        const rest = i === 0 || i === last ? 22 : i === peak ? 15 : 0;
        for (let j = 0; j < repeated + rest; j++) {
          await write(frame);
          frames++;
        }
      }
    }
    encoder.stdin.end();
    const [status] = await finished;
    if (status !== 0 || errors.length) throw Error("動画出力に失敗しました " + errors.join("\n"));
    console.log(JSON.stringify({states:times.length, views:passes.length, frames, fps, seconds:frames / fps}));
  } finally {
    if (encoder && encoder.exitCode === null) encoder.kill();
    await browser.close();
  }
}
render(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1});
