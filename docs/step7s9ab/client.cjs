const { chromium } = require("playwright-core");
(async () => {
  const browser = await chromium.launch({args:["--autoplay-policy=no-user-gesture-required","--mute-audio"]});
  try {
    const page = await browser.newPage();
    await page.goto("http://127.0.0.1:"+process.argv[2]);
    const rows = {};
    for (const key of process.argv.slice(3)) {
      rows[key] = await page.evaluate(async key => {
        const now = () => performance.timeOrigin + performance.now();
        const row = {words:[], text:"", received:[], sources:[]};
        const original = AudioBufferSourceNode.prototype.start;
        const pending = [];
        AudioBufferSourceNode.prototype.start = function(t) {
          const ctx = this.context;
          const s = {scheduled:now(), lead:1000*(t-ctx.currentTime), t, duration:this.buffer.duration};
          row.sources.push(s);
          const meter = ctx.createAnalyser();
          meter.fftSize = 512;
          this.connect(meter);
          const samples = new Float32Array(512);
          const timer = setInterval(() => {
            meter.getFloatTimeDomainData(samples);
            if (samples.some(x=>Math.abs(x)>.01)) { s.signal = now(); clearInterval(timer); }
          }, 4);
          pending.push(new Promise(resolve=>this.addEventListener("ended",()=>{
            clearInterval(timer); s.end = now(); resolve();
          })));
          original.call(this,t);
        };
        akaneVoice.unlock();
        row.submit = now();
        const response = await fetch("/test/"+key);
        let buf = "";
        for await (const part of response.body.pipeThrough(new TextDecoderStream())) {
          const lines = (buf+part).split("\n");
          buf = lines.pop();
          for (const line of lines) {
            const e = JSON.parse(line);
            if (e.type==="audio") { row.received.push(now()); akaneVoice.play(e.pcm,e.rate); }
            if (e.type==="delta") { row.words.push(now()); row.text += e.content; }
            if (e.type==="done") row.done = now();
          }
        }
        await Promise.all(pending);
        AudioBufferSourceNode.prototype.start = original;
        return row;
      },key);
    }
    console.log(JSON.stringify(rows));
  } finally { await browser.close(); }
})();
