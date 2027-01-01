"""Two clean processes sharing only a temporary test profile and voice file."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import traceback

here = Path(__file__).resolve().parent
if len(sys.argv)==2:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d).resolve()
        for key in (('first',) if sys.argv[1].startswith('Escape') else ('first','restart')):
            subprocess.run([sys.executable,__file__,sys.argv[1],key,str(root)],check=True,timeout=225)
    sys.exit()

label, mode, path = sys.argv[1:]
root = Path(path)
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port = sock.getsockname()[1]
os.environ.update(HOME=path, AKANE_NEXT_DATA_DIR=str(root/'memory'), AKANE_NEXT_L2_CONCURRENT='false',
                  AKANE_SERVER_PORT=str(port), AKANE_POPUP_BACKEND_URL=f'http://127.0.0.1:{port}',
                  AKANE_POPUP_SESSION_ID='desktop' if mode=='first' else 'other')
from app.ai.speech import tts
from app.ai.inference import resources as r
from app.ui.popup import PopupApp, SETTINGS

tts._PREFERENCE = root/'.akane-tts.json'
if mode=='first':
    tts.set_enabled(True)
assert tts.enabled() and not SETTINGS.next_l2_concurrent and not os.getenv('LLAMA_CPP_LIB_PATH')
out = (here/f'{label}-{mode}.json').open('x')
for role, f in SETTINGS.model_files():
    r.check_model_holders(f, name=role)
m = r.mac_memory()
p = r.OPTIMIZED_NATIVE_MEMORY
p.check(m, m, entry=True, allocation_bytes=p.gemma_allocation_bytes)
assert m.free_file_bytes >= p.gemma_allocation_bytes
report = {'mode':mode, 'start':str(m)}


check = r.NativeMemoryPolicy.check


def monitored(self, reading, baseline, **kw):
    check(self, reading, baseline, **kw)
    if kw.get('entry') and kw.get('allocation_bytes') == self.qwen_allocation_bytes:
        report['worker_admission'] = str(reading)
        if reading.free_file_bytes is None or reading.free_file_bytes < 6200*2**20:
            raise r.L2ResourceError('Observer deferred worker below the continuation margin.')


r.NativeMemoryPolicy.check = monitored


class Trial(PopupApp):
    def _on_start(self):
        try:
            super()._on_start()
            self.test()
            report['complete'] = True
        except Exception:
            report['error'] = traceback.format_exc()
            traceback.print_exc()
        finally:
            try:
                report['rows'] = self.windows['companion'].evaluate_js('window.traceRows || []')
            finally:
                self.close_all_windows()

    def test(self):
        evaluate = self.windows['companion'].evaluate_js

        def wait(expr, timeout=25):
            start = time.monotonic()
            while not evaluate('Boolean('+expr+')'):
                if time.monotonic()-start > timeout:
                    raise TimeoutError(expr)
                time.sleep(.04)

        def toggle(wanted):
            evaluate("document.getElementById('runtimeSettingsOpen').click()")
            wait("!document.getElementById('settingsTtsEnabled').disabled")
            evaluate("document.getElementById('settingsTtsEnabled').click()")
            wait("document.getElementById('settingsTtsStatus').textContent.includes('Saved')")
            assert tts.enabled() is wanted
            evaluate("document.getElementById('runtimeSettingsClose').click()")

        def submit(text):
            assert evaluate('submitProbe('+json.dumps(text)+')')

        wait('window.pywebview?.api?.send_message_stream && window.akaneVoice && window.__akaneStreamEvent && document.readyState==="complete"', 40)
        time.sleep(1)
        report['ui'] = evaluate((here/'popup.js').read_text())
        last = 'traceRows[traceRows.length-1]'
        if mode=='first':
            submit('I just started a watercolor of a lighthouse by the sea.')
            wait(last+'.terminal')
            if evaluate(last+'.sources[0]?.state==="running"'):
                wait(last+'.sources.every(s=>s.end)')
            else:
                evaluate("window.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))")
            submit('Why does a browser queue audio? Two short sentences.')
            wait(last+'.sources.length')
            time.sleep(.22)
            evaluate("window.dispatchEvent(new KeyboardEvent('keydown',{key:'Escape'}))")
            wait(last+'.terminal')
            report['cancel_notice'] = evaluate("document.getElementById('notice').textContent")
            toggle(False)
            submit('Say hello in two words.')
            wait(last+'.terminal')
            toggle(True)
            submit('What color would you paint the sky? One sentence.')
            wait(last+'.terminal')
            submit('What about the water? Keep it short.')
            wait(last+'.terminal')
        else:
            report['old_count'] = len(self.api.chat_state('desktop')['messages'])
            report['new_count'] = len(self.api.chat_state('other')['messages'])
            submit('In the background, compare five $8 passes with a $45 group ticket and tell me which is cheaper and by how much.')
            wait(last+'.terminal')
            deadline = time.monotonic()+155
            while time.monotonic()<deadline:
                jobs = self.api.list_background_tasks('other').get('tasks',[])
                if not jobs or jobs[0]['status'] in ('consumed','cancelled','failed'):
                    report['tasks'] = jobs
                    break
                time.sleep(.4)
            report['delivered'] = self.api.chat_state('other')['messages']
            report['old_after'] = len(self.api.chat_state('desktop')['messages'])
        if evaluate(last+'.sources[0]?.state==="running"'):
            wait(last+'.sources.every(s=>s.end)')
        time.sleep(.5)


from app.ui.popup import WindowApi
original_cancel = WindowApi.cancel_reply


def scoped_cancel(self, session_id, request_id, generation_id):
    result = original_cancel(self, session_id, request_id, generation_id)
    report['bridge_cancel'] = result
    return result


WindowApi.cancel_reply = scoped_cancel
trial = Trial()
assert trial.server is not None
trial.run()
report['end'] = str(r.mac_memory())
json.dump(report, out, indent=2)
out.close()
for role, f in SETTINGS.model_files():
    r.check_model_holders(f, name=role)
assert report.get('complete')
