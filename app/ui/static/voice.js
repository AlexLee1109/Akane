// Gapless playback of the 16-bit mono PCM chunks sent by the reply stream.
window.akaneVoice = (() => {
  let context = null;
  let nextStart = 0;
  const sources = new Set();

  function unlock() {
    context ||= new AudioContext();
    if (context.state === "suspended") void context.resume();
  }

  function play(base64, rate) {
    unlock();
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    const pcm = new Int16Array(bytes.buffer);
    const buffer = context.createBuffer(1, pcm.length, rate);
    buffer.getChannelData(0).set(Float32Array.from(pcm, (v) => v / 32768));
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    nextStart = Math.max(nextStart, context.currentTime + 0.05);
    source.start(nextStart);
    nextStart += buffer.duration;
    sources.add(source);
    source.onended = () => sources.delete(source);
  }

  function stop() {
    for (const source of sources) source.stop();
    sources.clear();
    nextStart = 0;
  }

  window.addEventListener("keydown", unlock);
  window.addEventListener("pointerdown", unlock);
  return { unlock, play, stop };
})();
