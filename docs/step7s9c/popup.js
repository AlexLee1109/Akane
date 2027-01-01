// Observe the native WebView without changing the Web Audio destination.
(() => {
  const rows = window.traceRows = [];
  const now = () => performance.now();
  let current;
  const receive = window.__akaneStreamEvent;
  window.__akaneStreamEvent = e => {
    const row = rows.find(r => r.id === e.request_id) || current;
    if (row) {
      row.id = e.request_id;
      if (e.type === 'audio') row.received.push(now());
      if (e.type === 'delta') {
        row.words.push(now());
        row.text += e.content;
      }
      if (['done', 'cancelled', 'error'].includes(e.type)) {
        row.terminal = e.type;
        row.reply = e.reply || e.error;
        row.done = now();
      }
    }
    receive(e);
  };
  const proto = AudioBufferSourceNode.prototype;
  const start = proto.start;
  const stop = proto.stop;
  const tracked = new WeakMap();
  proto.start = function(t) {
    const ctx = this.context;
    const source = {scheduled:now(), t, duration:this.buffer.duration,
                    lead:t-ctx.currentTime, state:ctx.state};
    tracked.set(this, source);
    current.sources.push(source);
    const meter = ctx.createAnalyser();
    meter.fftSize = 512;
    this.connect(meter);
    const buf = new Float32Array(512);
    const timer = setInterval(() => {
      meter.getFloatTimeDomainData(buf);
      if (buf.some(v => Math.abs(v) > .01)) {
        source.signal = now();
        clearInterval(timer);
      }
    }, 4);
    this.addEventListener('ended', () => {
      clearInterval(timer);
      source.end = now();
    });
    return start.call(this, t);
  };
  proto.stop = function(...args) {
    const s = tracked.get(this);
    if (s) s.stop = now();
    return stop.apply(this, args);
  };
  if (window.akaneMouth) {
    for (const op of ['push', 'stop']) {
      const orig = akaneMouth[op];
      akaneMouth[op] = (...args) => {
        if (current) current.mouth.push([op, now()]);
        return orig(...args);
      };
    }
  }
  window.submitProbe = message => {
    current = {submit:now(), message, sources:[], received:[], words:[], text:'', mouth:[]};
    rows.push(current);
    document.getElementById('messageInput').value = message;
    document.getElementById('composer').requestSubmit();
    return true;
  };
  return {mouth:!!window.akaneMouth, browser:navigator.userAgent};
})()
