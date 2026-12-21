(() => {
  "use strict";

  // The local installer generates the frame table separately from this source file.
  const scriptUrl = document.currentScript.src;
  const data = document.createElement("script");
  data.src = new URL(".akane-mouth-v18/config.js", scriptUrl).href;
  data.addEventListener("load", () => {
    const config = window.__akaneMouthConfig;
    if (config) mount(config, scriptUrl);
  }, {once:true});
  document.head.append(data);

  function mount(config, scriptUrl) {
    const base = document.getElementById("characterArt");
    const wrap = document.getElementById("characterWrap");
    if (!base || !wrap || base.getAttribute("src") !== config.source) return;
    const {width, height, timeline, rect, cols, track} = config;
    const [x, y, w, h] = rect;
    const cacheUrl = new URL(`${config.cache}/`, scriptUrl);
    const frameUrl = i => new URL(`${String(i).padStart(3, "0")}.png`, cacheUrl).href;
    const frameLength = i => timeline[i][4] - (i ? timeline[i - 1][4] : 0);
    const n = timeline.length;

    function canvas() {
      const node = document.createElement("canvas");
      node.width = width;
      node.height = height;
      node.className = base.className;
      node.style.cssText = "position:absolute;right:0;bottom:0;pointer-events:none";
      node.setAttribute("aria-hidden", "true");
      return [node, node.getContext("2d", {alpha: true})];
    }

    function image(src) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error("Could not read Akane frame"));
        img.src = src;
      });
    }

    const [idleLayer, idle] = canvas();
    const [mouthLayer, mouth] = canvas();
    if (!idle || !mouth) return;
    idleLayer.dataset.akaneIdle = "";
    mouthLayer.dataset.akaneMouth = "";
    const lookahead = 5;
    const cache = new Map();
    let cursor = 0, timer = 0, deadline = 0, active = false, failed = false, atlas;
    let drawn = false, phraseIndex = 0, lastTime = 0;
    let aperture = 0, widthShape = 0, tilt = 0;
    const originalVisibility = base.style.visibility;
    let tokens = [];
    let beat = null;
    let beatEnd = 0;
    let lastSpeech = -Infinity;
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)");

    function stopMouth() {
      tokens = [];
      beat = null;
      beatEnd = 0;
      lastSpeech = -Infinity;
      phraseIndex = 0;
    }

    // Public text drives stylized visemes, not audio or word-accurate lip sync.
    function push(text) {
      if (failed || reduced?.matches || typeof text !== "string" || !text.trim()) return;
      lastSpeech = performance.now();
      const sounds = text.normalize("NFD").slice(0, 100).toLowerCase()
        .match(/[aeiouy]+|[mbp]|[.,:;!?]|\p{L}/gu) || [];
      let previous = -1;
      const hasVowel = sounds.some(sound => /^[aeiouy]/.test(sound));
      for (const sound of sounds) {
        if (tokens.length >= 5) break;
        if (/^[.,:;!?]$/.test(sound)) {
          if (previous !== 0) tokens.push([0, /[.!?]/.test(sound) ? 165 : 105, 0, 0]);
          previous = 0;
          continue;
        }
        if (/^[mbp]$/.test(sound)) {
          if (previous !== 0) tokens.push([0.04, 51, -0.10, 0]);
          previous = 0;
          continue;
        }
        let family;
        if (sound.startsWith("oo") || /^u/.test(sound)) family = 4;
        else if (/^o/.test(sound)) family = 3;
        else if (/^a/.test(sound)) family = 1;
        else if (/^[eiy]/.test(sound)) family = 2;
        else {
          // Hard and soft consonants mostly borrow the adjacent vowel.
          if (hasVowel) continue;
          family = 2;
        }
        if (family === previous) continue;
        previous = family;
        const j = phraseIndex++ % 5;
        const accent = [1.15, 0.86, 1.00, 0.83, 1.07][j];
        const profiles = [[0.56, 0.10], [0.39, 0.22], [0.47, -0.16], [0.32, -0.25]];
        const [amount, stretch] = profiles[family - 1];
        tokens.push([amount * accent, [116, 86, 109, 93, 119][j], stretch, j % 2 ? -0.05 : 0.07]);
      }
    }
    window.akaneMouth = {push, stop: stopMouth};

    function fail() {
      failed = true;
      stopMouth();
      if (timer) cancelAnimationFrame(timer);
      idleLayer.remove();
      mouthLayer.remove();
      if (active) {
        base.style.visibility = originalVisibility;
        if (base.src === frameUrl(0)) base.src = config.source;
      }
      active = false;
      cache.clear();
    }

    function preload(i) {
      if (cache.has(i)) return cache.get(i);
      const entry = {bitmap: null};
      entry.promise = image(frameUrl(i)).then(bitmap => {
        const [, , tw, th] = timeline[i];
        if (bitmap.naturalWidth !== tw || bitmap.naturalHeight !== th) {
          throw new Error("Incorrect Akane tile dimensions");
        }
        entry.bitmap = bitmap;
        return bitmap;
      }).catch(() => {
        fail();
        return null;
      });
      cache.set(i, entry);
      return entry;
    }

    function prime() {
      const keep = new Set();
      for (let j = 0; j <= lookahead; j++) {
        const i = (cursor + j) % n;
        keep.add(i);
        preload(i);
      }
      for (const i of cache.keys()) {
        if (!keep.has(i)) cache.delete(i);
      }
    }

    function drawIdle(i) {
      const bitmap = cache.get(i)?.bitmap;
      if (!bitmap) return false;
      const [tx, ty, tw, th] = timeline[i];
      // Approved APNG delta packets are SOURCE / no dispose, including alpha.
      idle.clearRect(tx, ty, tw, th);
      idle.drawImage(bitmap, tx, ty);
      return true;
    }

    function advanceMouth(now) {
      if (reduced?.matches || now - lastSpeech >= 550) stopMouth();
      if (now >= beatEnd) {
        beat = tokens.shift() || null;
        beatEnd = beat ? now + beat[1] : 0;
      }
      const dt = lastTime ? Math.max(0, Math.min(55, now - lastTime)) : 16;
      lastTime = now;
      const [amount, duration, stretch, slant] = beat || [0, 80, 0, 0];
      const tail = beat ? Math.min(1, Math.max(0, (beatEnd - now) / Math.min(42, duration))) : 0;
      // Join adjacent sounds with a little opening. Return to neutral at an actual pause.
      const target = amount * (0.52 + 0.48 * tail);
      aperture += (target - aperture) * (1 - Math.exp(-dt / (target > aperture ? 30 : 37)));
      widthShape += (stretch - widthShape) * (1 - Math.exp(-dt / 52));
      tilt += (slant - tilt) * (1 - Math.exp(-dt / 62));
    }

    function drawSpeech(i, opening, wform, side) {
      const a = track[i];
      if (!a || a.length !== 6) return;
      mouth.clearRect(x, y, w, h);
      const tileX = (i % cols) * w, tileY = Math.floor(i / cols) * h;
      mouth.drawImage(atlas, tileX, tileY, w, h, x, y, w, h);
      const cx = 14.5 + side;
      const half = 13.5 - Math.max(opening, 0.05) ** 0.55 * (4.1 - 6.6 * wform);
      const lx = cx - half, rx = cx + half;
      const ly = 2.5 + 2.85 * opening - side, ry = 2.47 + 2.75 * opening + side;
      const roundness = Math.min(0.94, opening * 1.42 + Math.max(0, -wform) * 0.75);
      const corner = half * (0.28 * (1 - roundness) + 0.02);
      const cornerLift = 1.26 * roundness - 0.92 * (1 - roundness);
      const top = 3.92 - 3.1 * opening, bottom = 4.85 + 8.75 * opening;
      const contour = new Path2D();
      contour.moveTo(lx, ly);
      contour.bezierCurveTo(lx + corner, ly - cornerLift, cx - half * 0.39, top + 0.18, cx, top);
      contour.bezierCurveTo(cx + half * 0.42, top - 0.01, rx - corner, ry - cornerLift * 0.95, rx, ry);
      contour.bezierCurveTo(rx - corner * 0.70, ry + 1.3 + 2.2 * opening, cx + half * 0.49, bottom - 0.1, cx + side * 0.8, bottom);
      contour.bezierCurveTo(cx - half * 0.48, bottom + 0.16, lx + corner * 0.71, ly + 1.25 + 2.1 * opening, lx, ly);
      contour.closePath();
      mouth.save();
      mouth.setTransform(...a);
      mouth.lineJoin = "round";
      mouth.lineWidth = 1.15;
      mouth.strokeStyle = "rgba(205,132,136,.22)";
      mouth.stroke(contour);
      const cavity = mouth.createLinearGradient(0, top, 0, bottom);
      cavity.addColorStop(0, "#a06a79");
      cavity.addColorStop(0.42, "#ca8791");
      cavity.addColorStop(1, "#e49fa5");
      mouth.fillStyle = cavity;
      mouth.fill(contour);
      mouth.lineWidth = 0.5;
      mouth.strokeStyle = "rgba(164,103,117,.64)";
      mouth.stroke(contour);
      mouth.clip(contour);
      const tint = mouth.createRadialGradient(cx+0.4, bottom-0.9, 0, cx+0.4, bottom-0.9, half*0.69);
      tint.addColorStop(0,"rgba(239,180,180,.36)");
      tint.addColorStop(1,"rgba(239,180,180,0)");
      mouth.fillStyle = tint;
      mouth.fillRect(0,0,29,16);
      mouth.restore();
      const f = Math.min(1, opening / 0.135);
      mouthLayer.style.opacity = String(f * f * (3 - 2 * f));
    }

    function tick(now) {
      if (!active || failed) return;
      if (!deadline) deadline = now + frameLength(cursor);
      let steps = 0;
      while (now >= deadline && steps++ < 4) {
        const next = (cursor + 1) % n;
        if (!drawIdle(next)) break;
        cursor = next;
        deadline += frameLength(cursor);
        prime();
      }
      if (now - deadline > 350) deadline = now + frameLength(cursor);
      advanceMouth(now);
      if (aperture > 0.008) {
        drawSpeech(cursor, aperture, widthShape, tilt);
        drawn = true;
      } else if (drawn) {
        mouth.clearRect(x, y, w, h);
        drawn = false;
      }
      timer = requestAnimationFrame(tick);
    }

    document.addEventListener("visibilitychange", () => {
      deadline = 0;
      if (document.hidden) stopMouth();
    });

    Promise.all([image(new URL("mouth.png", cacheUrl).href),
      ...[0, 1, 2].map(i => preload(i).promise)]).then(([sheet]) => {
      if (failed || base.getAttribute("src") !== config.source) return;
      if (sheet.naturalWidth !== cols * w || sheet.naturalHeight !== Math.ceil(n / cols) * h || !Array.isArray(track) || track.length !== n) {
        fail();
        return;
      }
      atlas = sheet;
      if (!drawIdle(0)) { fail(); return; }
      prime();
      base.after(idleLayer, mouthLayer);
      base.style.visibility = "hidden";
      // Preserve the original element's box and intrinsic dimensions for hitboxes and appearance.
      // The still tile prevents a second APNG decoder from running behind the canvas.
      base.src = frameUrl(0);
      active = true;
      timer = requestAnimationFrame(tick);
    }).catch(fail);
  }
})();
