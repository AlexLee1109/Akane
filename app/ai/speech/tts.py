"""Optional Kokoro speech, controlled by the local settings interface."""
import base64
import json
import tempfile
import os
import queue
import re
import threading
import time
from pathlib import Path


MODELS = Path(__file__).resolve().parents[3] / 'models'
_PREFERENCE = MODELS.parent / '.akane-tts.json'
_preference_lock = threading.Lock()


def enabled():
    with _preference_lock:
        try:
            value = json.loads(_PREFERENCE.read_text(encoding='utf-8'))['enabled']
            if type(value) is bool:
                return value
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return os.environ.get('AKANE_TTS', 'true').lower() == 'true'


def set_enabled(value):
    if type(value) is not bool:
        raise ValueError('Voice output must be a boolean.')
    with _preference_lock:
        path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                    dir=_PREFERENCE.parent, prefix='.akane-tts-', delete=False) as handle:
                path = Path(handle.name)
                json.dump({'enabled': value}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(path, _PREFERENCE)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
    return value

VOICE = {'af_bella': .45, 'jf_tebukuro': .40, 'af_nova': .15}
SPEED = 1.05
_voice = None

_SENTENCE = re.compile(r'[.!?…]+["\')\]*]*\s+|\n+')
_engine = None
_lock = threading.Lock()


def engine():
    """Load Kokoro once. It runs on the CPU, leaving Metal to llama.cpp."""
    global _engine
    with _lock:
        if _engine is None:
            from kokoro_onnx import Kokoro
            _engine = Kokoro(str(MODELS / 'kokoro-v1.0.onnx'), str(MODELS / 'voices-v1.0.bin'))
        return _engine


def voice_style():
    global _voice
    if _voice is None:
        import numpy as np
        model = engine()
        _voice = sum(model.get_voice_style(name) * weight
                     for name, weight in VOICE.items()).astype(np.float32)
    return _voice


def synthesize(text):
    model = engine()
    # Kokoro accepts phonemes directly; override only the name, not the UI text.
    parts = re.split(r'(\bAkane\b)', text, flags=re.IGNORECASE)
    phonemes = ' '.join('akane' if part.lower() == 'akane' else
                       model.tokenizer.phonemize(part, lang='en-us')
                       for part in parts if part)
    samples, rate = model.create(phonemes, voice=voice_style(), speed=SPEED,
                                 lang='en-us', is_phonemes=True)
    return samples, rate


def split_ready(buffer, first=False):
    chunks = []
    while (match := _SENTENCE.search(buffer)):
        end = match.end()
        chunks.append(buffer[:end])
        buffer = buffer[end:]
    return chunks, buffer


class SpeechStream:
    """One reply: push() text as it arrives, audio comes out through emit()."""

    def __init__(self, emit, emit_text):
        self._emit = emit
        self._emit_text = emit_text
        self._presentation = queue.Queue()
        self._presenter = threading.Thread(target=self._present, daemon=True)
        self._buffer = ''
        self._first = True
        self._queue = queue.Queue()
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name='AkaneTTS')
        self._thread.start()
        self._presenter.start()

    def push(self, text):
        chunks, self._buffer = split_ready(self._buffer + text, self._first)
        for chunk in chunks:
            self._first = False
            self._queue.put(chunk)

    def finish(self):
        """Speak what is left and wait until all audio has been emitted."""
        self._queue.put(self._buffer)
        self._buffer = ''
        self._queue.put(None)
        self._thread.join()
        self._presentation.put(None)
        self._presenter.join()

    def stop(self):
        self._stopped.set()
        self._presentation.put(None)
        self._queue.put(None)

    def _present(self):
        first = True
        deadline = None
        interval = .20
        while (item := self._presentation.get()) is not None:
            raw, duration = item
            if self._stopped.is_set():
                return
            # Preserve every character, but emit at most one word per event.
            words = re.findall(r'\s*\S+|\s+$', raw)
            if not words:
                continue
            if first:
                if duration and self._stopped.wait(.08):
                    return
                deadline = time.monotonic()
                first = False
            if duration:
                count = max(1, sum(bool(word.strip()) for word in words))
                interval = max(.06, duration / count)
            for word in words:
                if self._stopped.wait(max(0, deadline - time.monotonic())):
                    return
                self._emit_text(word)
                # Keep a continuous clock across sentence boundaries; never
                # burst overdue words after a synthesis stall.
                deadline = max(deadline, time.monotonic()) + interval

    def _run(self):
        while (raw := self._queue.get()) is not None and not self._stopped.is_set():
            text = re.sub(r'[*_`#>~]|[\U0001F000-\U0001FAFF\u2600-\u27BF]', '', raw).strip()
            duration = 0
            try:
                if any(c.isalnum() for c in text):
                    import numpy as np
                    samples, rate = synthesize(text)
                    pcm = (np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes()
                    if not self._stopped.is_set():
                        self._emit(pcm=base64.b64encode(pcm).decode('ascii'), rate=rate)
                        duration = len(samples) / rate
            except Exception as error:
                print(f'[Akane:tts] {type(error).__name__}: {error}', flush=True)
            if not self._stopped.is_set():
                self._presentation.put((raw, duration))
