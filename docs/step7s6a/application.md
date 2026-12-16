# Settings, dependencies and workspace boundary

## Inputs and consumers

core/config.py builds SETTINGS on import. In the following table each ordinary key accepts AKANE_ + key, then bare environment, then same-name app.secrets.local_secrets attribute. Runtime keys next take validated JSON preference then default. Explicit overrides block settings edits. CLI mode wins over APP_MODE. No dotenv loader. Process key-name check found no matching prefixed or bare variables. Local Python assignments included APP_MODE, MODEL_PATH, POPUP_BACKEND_URL and SERVER_API_TOKEN. Names only checked by AST, no values logged or code evaluated for that check. No default preferences file found. Clean export verified override order for auto and concurrency with synthetic values.

| Keys | Default / consumer |
| --- | --- |
| APP_MODE, SERVER_HOST, SERVER_PORT | popup, 127.0.0.1, 8000 → main and uvicorn. Invalid integer falls back, range checked. |
| SERVER_API_TOKEN, CORS_ALLOWED_ORIGINS, POPUP_BACKEND_URL | Empty token, HTTP 127.0.0.1 and localhost at configured port plus null, HTTP loopback at port. API middleware, popup health/bridge. |
| MAX_INPUT_CHARS, TIMING | 8000 minimum clamp 256, false. HTTP size bound and popup/adapter timing. |
| DATA_DIR | data under project root. Legacy collision guard only. See storage plan. |
| NEXT_RUNTIME, MODEL_PATH | independent, shared Qwen path. Shared uses one model at 4096. |
| NEXT_L1_MODEL_PATH, NEXT_L2_MODEL_PATH | models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf and models/Qwen3.5-9B-Q4_K_M.gguf. Paths expand home, relative to source project root. No local L2 file for remote. |
| NEXT_L1_CONTEXT_SIZE, NEXT_L2_CONTEXT_SIZE | 4096/2048, each ≥2048 in independent mode. Role, path, context and lazy flags determine qualification. |
| NEXT_AUTO_DELEGATION, NEXT_ASYNC_DELEGATION | true/true. Adapter derives async from independent + both. Explicit false disables automatic, preserves manual. Terminal DEFAULT_AUTODELEGATION false is distinct. |
| NEXT_L2_LAZY_LOAD, NEXT_L2_CONCURRENT | true/true for fresh independent local asynchronous app. Omitted lazy inferred false for remote or auto synchronous. Local exclusive Metal requires lazy at startup. Concurrency also requires native support, local handoff, contexts within ceilings and safe admission. **G.6 set AKANE_NEXT_L2_CONCURRENT=false.** |
| NEXT_L2_THINKING | Preference type exemplar false. Absence becomes None → on for qualified lazy local pair with auto and async. Explicit value gated by independent, local, auto and async. Never flatten these three states. L1 disabled. |
| NEXT_L2_REMOTE_URL, SHOW_INFERENCE_DETAILS | Empty, true. Remote requires independent, nonlazy and async if auto. Display option belongs to UI. |
| NEXT_L2_REMOTE_TOKEN, NEXT_L2_REMOTE_TIMEOUT | Empty, 20s, ≤120. Remote transport and readiness, validated token. |
| NEXT_L2_IDLE_UNLOAD_SECONDS, NEXT_L2_EXECUTION_SECONDS | 60 positive finite idle, qualified deliberate 120 else 75 (override ceilings 120/90). Local schedule/load eligibility gates apply. |

Count 13 runtime JSON keys (NEXT_RUNTIME through SHOW_INFERENCE_DETAILS rows), 13 additional ordinary keys (nine through DATA_DIR and four timeout/secret keys), each with two environment spellings. Four prefixed-only inputs are AKANE_NEXT_DATA_DIR (resolver), AKANE_NEXT_REFRESH_SECONDS (adapter periodic default 300), AKANE_POPUP_SESSION_ID (window query) and AKANE_L2_WORKER_TOKEN (standalone worker). No aliases for these. CLI flags in execution map. Popup URL fields popup_role/full, session_id/popup, api_base and api_token (both empty by default) are browser inputs. Never log authentication values. Automatic policy also sets segment size 4 and advanced_memory true. Thresholds, sampling and context policy remain domain constants, not new user settings.

Default next_data_directory uses app/memory. Preferences use app/runtime/runtime-settings.json or custom .settings sibling. Strict typed keys, bounded size, no-follow, atomic publish. Adapter.runtime_preferences compares active and configured values and prompt hashes. Header validation except display-only edits. Reset clears saved values, retains overrides. Distinguish pending restart from effective state. Consolidate Settings field defaults and runtime_preference_view in app/config.py with one tested resolver. Keep input validation distinct from resolved combination validation, typed defaults distinct from implicit choices and file validation distinct from loaded metadata. Move URL/token validation to a light remote protocol module. Preserve aliases until usage evidence and documented retirement. No evidence to drop a user setting.

## Dependency decisions

Python ≥3.11, observed 3.13 venv. pyproject setuptools ≥68 build only (absent from pip list), FastAPI ≥0.141.1,<1 and uvicorn ≥0.52.1,<1 installed at lower bounds. FastAPI routes/encoders use Starlette (also direct ClientDisconnect in worker) and Pydantic ecosystem, uvicorn needs click and h11. Keep both and audit direct Starlette import against supported FastAPI range. No independent replacement HTTP client needed. Remote uses stdlib http.client, popup urllib. JSON, hashes, UUIDs, locks and filesystem are stdlib, POSIX fcntl and descriptor semantics constrain platforms.

Native extra llama-cpp-python==0.3.38 installed. Actual local startup requires Metal binding and configured GGUFs. Jinja2, numpy, diskcache, typing_extensions are transitive, no independent removal. Popup extra pywebview ≥6.2.1,<7 installed 6.2.1 with bottle, proxy_tools and Darwin PyObjC frameworks including Cocoa/Quartz/WebKit/Security/UniformTypeIdentifiers. AppKit, PyObjCTools.AppHelper, objc and Foundation are dynamic/platform consumers. Semantic retrieval loads system NaturalLanguage via NSBundle, NLEmbedding English revision 1, falls back when unavailable. Server-only installs may lack semantic support without PyObjC. Verify degraded and provisioned cases. macOS system counters and lsof are real runtime prerequisites for guarded local operation.

Test extra pytest ≥8,<10 installed 9.1.1, stdlib unittest, Node built-in test runner and local GGUF vocabularies. Workspace requirements.txt repeats pytest. Establish tested pytest/subtest support before collapsing this alternate install instruction. Website npm build separate. No runtime imports of discord.py, aiohttp or orjson found, installed environment is broader than project declarations. Do not uninstall them. No confirmed redundant declared runtime dependency. Development scripts have their own imports and synthetic data. Keep package discovery and data declarations synchronized with every move.

Runtime-only archive of app + pyproject with no tests/scripts/docs/.agents loaded packaged prompts, constructed FastAPI with 26 routes and ran diagnostic. No direct runtime reads/imports of those development trees found. Inspect.getsource in diagnostics targets implementations. No weighted startup, wheel installation or live window in this smoke check. Module-relative root calculation would resolve inside site-packages on install. Verify resource lookup and writable paths before distribution.

## Local work excluded from the baseline

| Modified path | +/− | Preserve and reconcile before related moves |
| --- | --- | --- |
| app/ai/conversation/native.py | 12/0 | Slot-guarded clear_conversation_context resets prefix, sampler, binding and metrics. F |
| app/companion/next_adapter.py | 157/39 | Host construction split, full forget drain, lease and post-reset reconstruction. E/F/G |
| app/companion/server.py | 7/3 | Settings forget_all, rejects /forget_me. Tracked chat_result handles /clear, /reset_chat and /forget_me, last also clears approved memory. G |
| app/ui/assets.py | 6/0 | Six SVG mappings. G |
| app/ui/popup.py | 4/1 | 180s reset timeout and unknown-outcome warning. G |
| app/ui/static/app.js | 35/16 | Chat and memory/reset state integration. G |
| app/ui/static/index.html | 73/30 | Appearance, jacket and controls. G |
| app/ui/static/runtime-settings.js | 94/47 | Tabs, memory actions and confirmation handling. G |
| app/ui/static/styles.css | 113/3 | Controls/layout styles. G |

Untracked app/companion/memory_reset.py (57) purges a drained flat store with borrowed server lease, lock verification and no-follow operations. No purge tested. Never apply it to a shared legacy destination. Five ignored UI inputs total 597 lines, aether-frost.css plus .config/.layout/.readability CSS and appearance.js (localStorage jacket preference). Eight untracked images include lowercase vtuber_model.png and new SVGs. Jacket file absent in observed listing. Do not stage or delete any. Validate local fallback, reset failure, busy, stale requests and reload separately with disposable roots when that work is authorized.

**Distribution gap.** Tracked index already links ignored aether-frost.css and Vtuber_model.png. Tracked styles reference Input Bar.png, Send_button.png and three akane-* SVGs. No tracked root images. server:441 allows six static names and legacy PNG map, then optional website/dist fallback. Popup file:// and HTTP resolution differ. Wheel glob may capture ignored static files from dirty builds while omitting root images. akane.icns is tracked binary and used by popup. local_secrets.py.example is a template, excluded from wheel. Test case-sensitive installs, both popup and HTTP assets, CSP/origin/bridge expectations and website absence. Reconcile actual artwork and supported aliases before trimming. Preserve appearance.
