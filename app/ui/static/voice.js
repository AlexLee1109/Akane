// Gapless playback of the 16-bit mono PCM chunks sent by the reply stream.
window.akaneVoice = (() => {
  let context = null;
  let nextStart = 0;
  let onDrain = null;
  const sources = new Set();

  function unlock() {
    context ||= new AudioContext();
    if (context.state === "suspended") void context.resume();
  }

  function play(base64, rate) {
    unlock();
    const bytes = atob(base64);
    const buffer = context.createBuffer(1, bytes.length / 2, rate);
    const pcm = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) {
      const bits = bytes.charCodeAt(2 * i) | (bytes.charCodeAt(2 * i + 1) << 8);
      pcm[i] = ((bits << 16) >> 16) / 32768;
    }
    const source = context.createBufferSource();
    source.buffer = buffer;
    source.connect(context.destination);
    nextStart = Math.max(nextStart, context.currentTime + 0.02);
    source.start(nextStart);
    nextStart += buffer.duration;
    sources.add(source);
    source.onended = () => {
      if (!sources.delete(source) || sources.size) return;
      const callback = onDrain;
      onDrain = null;
      callback?.();
    };
  }

  function afterPlayback(callback) {
    if (sources.size) onDrain = callback;
    else callback();
  }

  function stop() {
    onDrain = null;
    for (const source of sources) source.stop();
    sources.clear();
    nextStart = 0;
  }

  window.addEventListener("keydown", unlock);
  window.addEventListener("pointerdown", unlock);
  window.addEventListener("pagehide", stop);
  return { unlock, play, stop, afterPlayback };
})();
