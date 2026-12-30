const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const script = name => fs.readFileSync(require.resolve("../app/ui/static/" + name + ".js"), "utf8");

function setup() {
  const nodes = [], events = {}, mouth = [];
  class AudioContext {
    currentTime = 1;
    createBuffer(_, length, rate) {
      const data = new Float32Array(length);
      return {duration:length/rate, getChannelData:()=>data};
    }
    createBufferSource() {
      const node = {connect(){}, start(t){ this.t=t; }, stop(){ this.stopped=true; }};
      nodes.push(node);
      return node;
    }
  }
  const window = {
    addEventListener(name, fn) { events[name] = fn; },
    akaneMouth: {stop:()=>mouth.push("idle"), push:s=>mouth.push(s)}
  };
  const c = vm.createContext({window, AudioContext, atob, isQuitting:false, elements:{},
    finishSubtitle(){}, setSendingState(){}, presentStreamEvent(){}, activeTurn:null});
  vm.runInContext(script("voice"),c);
  const ui = script("app");
  vm.runInContext(ui.slice(ui.indexOf("function finishActiveTurn"),ui.indexOf("function presentStreamEvent")),c);
  function send(type, id="g", request_id="r") {
    c.handleStreamEvent({type,request_id,generation_id:id,pcm:"AID/fw==",rate:10,content:"Hi"},c.activeTurn);
  }
  c.activeTurn = {requestId:"r"};
  send("start");
  return {nodes, events, mouth, send, c};
}

test("signed PCM, contiguous scheduling, final mouth cleanup waits for playback", () => {
  const {nodes,mouth,send} = setup();
  send("audio"); send("delta"); send("audio"); send("done");
  assert.deepEqual([...nodes[0].buffer.getChannelData(0)],[-1,32767/32768]);
  assert.equal(nodes[0].t,1.02);
  assert.equal(nodes[1].t,1.22);
  nodes[0].onended();
  assert.deepEqual(mouth,["Hi"]);
  nodes[1].onended();
  assert.deepEqual(mouth,["Hi","idle"]);
});

test("late source completion cannot clear the next reply", () => {
  const {nodes,mouth,send,c} = setup();
  send("audio"); send("done");
  c.window.akaneVoice.stop();
  c.activeTurn = {requestId:"new"};
  send("start","new","new");
  send("audio"); send("audio","g","new");
  send("audio","new","new"); send("done","new","new");
  assert.equal(nodes.length,2);
  nodes[0].onended();
  assert.deepEqual(mouth,[]);
  nodes[1].onended();
  assert.deepEqual(mouth,["idle"]);
});

for (const cause of ["cancelled","error","disconnect","pagehide"]) {
  test(cause+" stops current and queued audio", () => {
    const {nodes,events,send,c} = setup();
    send("audio"); send("audio");
    c.activeTurn.mouthMuted = true;
    send("audio");
    if (cause==="disconnect") c.finishActiveTurn(c.activeTurn);
    else if (cause==="pagehide") events.pagehide();
    else send(cause);
    assert.equal(nodes.length,2);
    assert.ok(nodes.every(n=>n.stopped));
  });
}

for (const local of [false, true]) {
  test("Escape keeps late audio muted after " + (local ? "bridge" : "fetch") + " failure", async () => {
    const {nodes, mouth, send, c} = setup();
    const ui = script("app");
    const notices = [], calls = [];
    Object.assign(c, {SESSION_ID:"art", checkedTaskBridgePayload:r=>r, usesLocalTaskBridge:()=>local,
      apiFetch:async () => { throw Error("offline"); },
      callTaskBridge:async (...args) => { calls.push(args); throw Error("offline"); },
      showNotice:msg=>notices.push(msg)});
    c.window.pywebview = {api:{cancel_reply(){}}};
    vm.runInContext(ui.slice(ui.indexOf("async function cancelReply"), ui.indexOf(
      'window.addEventListener("keydown", event =>', ui.indexOf("async function cancelReply"))),c);
    send("audio");
    await c.cancelReply(c.activeTurn);
    send("audio"); send("delta"); send("done");
    assert.deepEqual(calls, local ? [["cancel_reply","art","r","g"]] : []);
    assert.deepEqual(notices, ["offline"]);
    assert.equal(nodes.length,1);
    assert.ok(nodes[0].stopped);
    assert.ok(mouth.every(action=>action==="idle"));
  });
}
