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
_TITLE = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|a\.m|p\.m)\.$", re.I)
_CLAUSE = re.compile(r"[,;]\s+(?=\S+\s+\S+\s+\S)")
_DOLLARS = re.compile(r"(?<![\w$])\$(0|[1-9][0-9]{0,5})(?:\.([0-9]{2}))?(?!\w|[.,][0-9])")
_NAME = re.compile(r"\bAkane(?:['’]s)?\b", re.I)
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


def _amount(match):
    dollars, cents = int(match[1]), int(match[2] or 0)
    whole = f"{dollars} dollar" + ("" if dollars == 1 else "s")
    if not cents:
        return whole
    fraction = f"{cents} cent" + ("" if cents == 1 else "s")
    return f"{whole} and {fraction}" if dollars else fraction


def _phonemes(text, tokenizer):
    text = _DOLLARS.sub(_amount, text)
    parts = []
    start = 0
    for name in _NAME.finditer(text):
        if text[start:name.start()].strip():
            parts.append(tokenizer.phonemize(text[start:name.start()], lang='en-us'))
        # A detached possessive is otherwise read as the letter S.
        parts.append('akane' if len(name[0]) == 5 else 'akanez')
        start = name.end()
    if text[start:].strip():
        parts.append(tokenizer.phonemize(text[start:], lang='en-us'))
    return ' '.join(parts)


def synthesize(text):
    model = engine()
    phonemes = _phonemes(text, model.tokenizer)
    samples, rate = model.create(phonemes, voice=voice_style(), speed=SPEED,
                                 lang='en-us', is_phonemes=True)
    return samples, rate


def split_ready(buffer, first=False):
    chunks = []
    start = 0
    for match in _SENTENCE.finditer(buffer):
        if match[0].startswith('.') and _TITLE.search(buffer, start, match.start()+1):
            continue
        chunks.append(buffer[start:match.end()])
        start = match.end()
    buffer = buffer[start:]
    # Only a substantial opening clause, with enough following context to
    # avoid leaving a one-word tail. Prefer an already complete sentence.
    if first and not chunks:
        for match in _CLAUSE.finditer(buffer):
            if len(buffer[:match.start()].split()) >= 9:
                chunks.append(buffer[:match.end()])
                buffer = buffer[match.end():]
                break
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
        deadline = 0
        while (item := self._presentation.get()) is not None:
            raw, duration = item
            if self._stopped.is_set():
                return
            # Keep trailing whitespace with the last word, without giving
            # it a beat. Currency occupies more speech than one display word.
            words = re.findall(r'\s*\S+(?:\s+\Z)?|\s+\Z', raw)
            if not words:
                continue
            weights = [len(_DOLLARS.sub(_amount, word).split()) for word in words]
            interval = duration / max(1, sum(weights)) if duration else .20
            deadline = max(deadline, time.monotonic() + (.06 if duration else 0))
            for word, weight in zip(words, weights):
                if self._stopped.wait(max(0, deadline - time.monotonic())):
                    return
                self._emit_text(word)
                deadline += interval * weight

    def _run(self):
        # Overlap one-time CPU initialization with generation.
        if _engine is None:
            try:
                engine()
            except Exception:
                pass  # Synthesis below reports failures and preserves text.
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
