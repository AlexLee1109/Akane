const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

test("Web Audio queues PCM in order and stops pending buffers on cancel", () => {
  const starts = [], stops = [], samples = [];
  class AudioContext {
    currentTime = 1;
    state = "running";
    createBuffer(channels, length, rate) {
      return { duration: length / rate, getChannelData: () => ({ set: data => samples.push(...data) }) };
    }
    createBufferSource() {
      return { connect() {}, start(t) { starts.push(t); }, stop() { stops.push(true); } };
    }
  }
  const window = { addEventListener() {} };
  const file = path.join(__dirname, "../../app/ui/static/voice.js");
  vm.runInNewContext(fs.readFileSync(file, "utf8"), { window, AudioContext, atob });
  const pcm = Buffer.from([0, 128, 0, 64]).toString("base64");
  window.akaneVoice.play(pcm, 4);
  window.akaneVoice.play(pcm, 4);
  assert.deepEqual(starts, [1.05, 1.55]);
  assert.deepEqual(samples, [-1, .5, -1, .5]);
  window.akaneVoice.stop();
  assert.equal(stops.length, 2);
  window.akaneVoice.play(pcm, 4);
  assert.equal(starts[2], 1.05);
});
