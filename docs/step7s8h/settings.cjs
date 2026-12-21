// Existing local Playwright only. Intercept every request, including external assets.
const { chromium } = require("playwright");
const path = require("node:path");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const root = path.resolve("app/ui/static");
const defaults = { NEXT_RUNTIME:"independent", NEXT_L1_MODEL_PATH:"models/gemma-4.gguf",
 NEXT_L2_MODEL_PATH:"models/Qwen3.5.gguf", MODEL_PATH:"shared.gguf", NEXT_L2_REMOTE_URL:"",
 NEXT_L1_CONTEXT_SIZE:4096,NEXT_L2_CONTEXT_SIZE:2048,NEXT_L2_IDLE_UNLOAD_SECONDS:60,
 NEXT_AUTO_DELEGATION:true,NEXT_ASYNC_DELEGATION:true,NEXT_L2_LAZY_LOAD:true,NEXT_L2_CONCURRENT:false,
 SHOW_INFERENCE_DETAILS:true };
(async()=>{
 const browser=await chromium.launch({headless:true,args:["--disable-gpu"]});
 try {
 const page=await browser.newPage({viewport:{width:860,height:560}});
 page.setDefaultTimeout(10000);
 const errors=[];
 page.on("crash",()=>console.log("renderer crashed"));
 page.on("close",()=>console.log("page closed"));

 page.on("pageerror",e=>errors.push(e.message));
 let values={...defaults}, locked=false, polls=0, saved=0;
 await page.route("**/*",async route=>{
   const req=route.request(), u=new URL(req.url()), name=u.pathname.slice(1)||"index.html";
   if(u.host!=="127.0.0.1:41376" || ["media","font"].includes(req.resourceType())) return route.abort();
   if(name==="api/runtime-settings"){
     const body=req.postDataJSON();
     if(body?.reset) values={...defaults};
     if(body?.changes){Object.assign(values,body.changes); saved++;}
     return route.fulfill({json:{values, overrides:locked?["NEXT_L2_CONCURRENT"]:[],
       configured:{mode:"independent"},effective:{mode:"independent"},restart_required:values.NEXT_L2_CONCURRENT,
       diagnostics:[{failure:"finding_exhausted",detail:"Request a shorter result.",sampled_tokens:1279}]}});
   }
   if(name==="health"){
     polls++;
     return route.fulfill({json:{status:"ok",runtime:"akane_next",model_loaded:true,
       inference:{l1:{ready:true,model:"gemma-4.gguf"},l2:{model:"Qwen3.5.gguf",lifecycle_state:"unloaded",
       concurrency_state:"disabled",concurrent_requested:false},background:"admission_required"}}});
   }
   if(name==="api/state") return route.fulfill({json:{session_id:"popup",messages:[],background_tasks:{runtime_epoch:"test"}}});
   if(name==="api/tasks") return route.fulfill({json:{runtime_epoch:"test",tasks:[{runtime_epoch:"test",task_id:"one",
     status:"failed",failure:"execution",terminal:{detail:"Request a shorter result."}}]}});
   if(name.startsWith("api/")) return route.fulfill({json:{messages:[],revision:0,tasks:[],runtime_epoch:"test",memories:[]}});
   const file=path.resolve(root,name);
   if(file.startsWith(root+path.sep)&&fs.existsSync(file)&&fs.statSync(file).isFile()&&fs.statSync(file).size<5000000) return route.fulfill({path:file});
   return route.fulfill({status:404,body:""});
 });
 await page.goto("http://127.0.0.1:41376/?popup_role=companion",{waitUntil:"domcontentloaded"});
 console.log("ready",await page.title(),errors);
 const panel=page.locator("#runtimeSettings"), toggle=page.locator("[name=NEXT_L2_CONCURRENT]");
 const open=page.locator("#runtimeSettingsOpen");
 await page.waitForSelector("#runtimeSettingsOpen[aria-expanded]");
 await open.focus();await page.keyboard.press("Enter");
 await toggle.waitFor({state:"visible"});
 const dims = () => panel.evaluate(p=>{
   const b=p.getBoundingClientRect();
   return {x:b.x,y:b.y,width:b.width,height:b.height,right:b.right,bottom:b.bottom,
     scroll:p.scrollHeight-p.clientHeight,overflow:p.scrollWidth-p.clientWidth};
 });
 if(process.env.AKANE_LAYOUT_SNAPSHOT) await page.screenshot({path:process.env.AKANE_LAYOUT_SNAPSHOT});
 const initial=await dims();
 console.log("main",initial);
 assert.ok(initial.x>=0 && initial.y>=0 && initial.right<=860 && initial.bottom<=560 && initial.overflow===0 && initial.scroll===0);
 assert.equal(await toggle.isChecked(),false);
 await toggle.focus();await page.keyboard.press("Space");
 const initialPolls=polls;
 await page.waitForTimeout(2300);
 assert.ok(polls>initialPolls && await toggle.isChecked());
 await page.locator("#runtimeSettingsForm [type=submit]").click();
 await page.getByText(/Restart required · Quit/).waitFor();
 assert.equal(saved,1);
 await page.locator("#runtimeAdvanced > summary").click();
 await page.locator("#runtimeLastFailure").getByText(/Request a shorter result/).waitFor();
 const idle=page.locator("[name=NEXT_L2_IDLE_UNLOAD_SECONDS]");
 await idle.fill("120");
 await page.locator("#runtimeSettingsForm [type=submit]").click();
 await page.waitForFunction(()=>!document.querySelector("#runtimeSettingsReset").disabled);
 assert.equal(values.NEXT_L2_IDLE_UNLOAD_SECONDS,120);
 await page.locator("#runtimeAdvanced details > summary").click();
 const detail=await dims();console.log("advanced",detail);assert.equal(detail.overflow,0);
 await page.locator("#runtimeCopy").click();
 await page.locator("#runtimeCopyStatus").getByText(/Copied|Select and copy/).waitFor();
 page.once("dialog",d=>d.accept());
 await page.locator("#runtimeSettingsReset").click();
 await page.waitForFunction(()=>!document.querySelector("[name=NEXT_L2_CONCURRENT]").checked);
 await page.waitForFunction(()=>!document.querySelector("#runtimeSettingsReset").disabled);
 await page.keyboard.press("Escape");
 assert.ok(await panel.isHidden());
 const warning=page.locator(".background-status-text[tabindex]");
 await warning.focus();
 const hint=page.locator("#analysisTooltip");
 await hint.waitFor({state:"visible"});
 assert.match(await hint.innerText(),/Request a shorter result/);
 assert.ok(await warning.evaluate(el=>el.scrollWidth<=el.clientWidth && el.scrollHeight<=el.parentElement.clientHeight));
 const box=await hint.boundingBox();
 assert.ok(box.x>=0 && box.y>=0 && box.x+box.width<=860 && box.y+box.height<=560);
 locked=true;
 await open.press("Enter");
 await page.waitForFunction(()=>document.querySelector("[name=NEXT_L2_CONCURRENT]").disabled);
 assert.deepEqual(errors,[]);
 console.log("PASS keyboard, polling, draft, save, idle, failure, copy, reset, lock");
 } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1;});
