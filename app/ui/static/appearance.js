/* UI-only appearance preference. Never sends model/runtime settings to the backend. */
(function () {
  "use strict";
  const base = document.getElementById("characterArt");
  const jacket = document.getElementById("characterJacket");
  const toggle = document.getElementById("settingsJacketToggle");
  const status = document.getElementById("settingsAppearanceStatus");
  if (!base || !jacket || !toggle || !status) return;

  const key = "akane.appearance.jacket.v1";
  let preferred = true;
  let storageAvailable = true;
  try { preferred = window.localStorage.getItem(key) !== "off"; }
  catch { storageAvailable = false; }

  let fallback = false;
  let jacketFailed = false;
  const loaded = image => image.complete && image.naturalWidth > 0;
  const render = () => {
    const ready = !fallback && !jacketFailed && loaded(base) && loaded(jacket);
    const aligned = ready && base.naturalWidth === jacket.naturalWidth && base.naturalHeight === jacket.naturalHeight;
    toggle.disabled = !aligned;
    toggle.checked = preferred;
    jacket.hidden = !aligned || !preferred;
    status.textContent = fallback ? "New character artwork unavailable. Using the original model."
      : jacketFailed ? "Jacket artwork unavailable."
      : ready && !aligned ? "Jacket and base must have matching dimensions."
      : !ready ? "Loading outfit artwork…"
      : !storageAvailable ? "Appearance changes apply for this window only."
      : "";
  };
  const baseError = () => {
    if (!fallback) {
      fallback = true;
      base.src = "../../../images/vtuber_model_legacy.png";
    }
    render();
  };
  const jacketError = () => { jacketFailed = true; render(); };
  base.addEventListener("load", render);
  base.addEventListener("error", baseError);
  jacket.addEventListener("load", render);
  jacket.addEventListener("error", jacketError);
  toggle.addEventListener("change", () => {
    if (toggle.disabled) { render(); return; }
    preferred = toggle.checked;
    try { window.localStorage.setItem(key, preferred ? "on" : "off"); }
    catch { storageAvailable = false; }
    render();
  });
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) {
      preferred = event.newValue !== "off";
      render();
    }
  });
  // Handle cached images and failures that occurred before deferred JS ran.
  if (base.complete && !base.naturalWidth) baseError();
  if (jacket.complete && !jacket.naturalWidth) jacketError();
  render();
})();
