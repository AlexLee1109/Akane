# Akane

Akane is a local-first AI companion built to combine natural conversation,
on-demand analytical reasoning and persistent memory. The current application
runs local GGUF models through llama.cpp and provides a streaming macOS desktop
popup and a loopback server. Akane is currently text-based; speech, avatar
animation, vision, gaming and autonomous tool use are future work.

[Project website](https://alexlee1109.github.io/Akane/)

## Architecture

| Layer | Responsibility | Default implementation |
| --- | --- | --- |
| L1 | Personality, dialogue, routing and finding synthesis | Gemma 4 E4B QAT UD-Q4_K_XL |
| L2 | On-demand analytical reasoning | Qwen3.5-9B Q4_K_M |
| L3 | Persistent conversation history, approved memories, summaries and attributed findings | Application-owned JSON storage and contextual retrieval |

```text
User ↔ L1 (Gemma)
        ↕       ↘
        L3  ←  L2 (Qwen, on demand)
```

The application mediates every layer interaction. L1 can answer directly or
request authorized analytical work. L2 receives the actual current user request
and permitted contextual evidence; it cannot independently alter personal
memory or conversation history. Validated findings are archived and automatically
delivered through L1 as assistant-only continuations, not synthetic user turns.
The status indicator reflects the actual task lifecycle. Native model ownership,
resource admission, authorization and persistence are application responsibilities.

## Running locally

Use Python 3.11 or newer and the pinned Metal build of `llama-cpp-python`
0.3.38 on Apple Silicon. Install the local extras in an isolated environment.

```bash
python3 -m venv .venv
CMAKE_ARGS="-DGGML_METAL=ON" .venv/bin/python -m pip install --no-binary llama-cpp-python -e '.[native,popup,test]'
```

Akane looks for the following local
GGUF files. Model files are not bundled with the repository.

```text
models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf
models/Qwen3.5-9B-Q4_K_M.gguf
```

From the repository root, with the project's dependencies installed in `.venv`:

```bash
.venv/bin/python -m app popup
# Or start the standalone loopback server:
.venv/bin/python -m app server
```

To require protected sequential execution explicitly, start the backend with

```bash
AKANE_NEXT_L2_CONCURRENT=false .venv/bin/python -m app popup
```

Apply the setting to the backend process and restart an existing backend before
changing modes. The popup may reuse an already-running compatible server.
The 18 GiB M3 Pro uses protected sequential execution. Gemma is parked for
Qwen and restored after Qwen releases its model. A new turn during that gap
requests reclaim and stays a draft until Gemma is ready. The default concurrent
setting allows only a qualified pair under live memory checks. No pair is
enabled in this release. The [7S8F handoff](docs/STEP7S8F_PRODUCTION_RUNTIME_HANDOFF.md)
records the pressure stop and the measured service gap.

Verified local text profiles use lazy lookup of Gemma's large embedding table
and reserve a single output row for each model. They keep the original 512/256
batch sizes. Unsupported artifacts or bindings retain stock settings for
unverified features. The three overrides below are independent backend
settings. They apply on restart. Local Gemma also uses its profile when the
existing worker runs on a separate host.

## Configuration

See [`app/config.py`](app/config.py) for the authoritative settings and
validation. For ordinary settings the first defined value wins, in order
from the AKANE-prefixed environment variable through the bare environment name,
local Python settings, saved preferences for runtime keys, and the default.
An empty override still takes precedence. Configure
role-specific model paths instead of the legacy shared model path when using
independent model ownership.

| Setting | Purpose |
| --- | --- |
| `AKANE_NEXT_L1_MODEL_PATH` | Foreground GGUF path |
| `AKANE_NEXT_L2_MODEL_PATH` | Reasoning GGUF path |
| `AKANE_NEXT_L1_CONTEXT_SIZE` | L1 context capacity (qualified: 4096) |
| `AKANE_NEXT_L2_CONTEXT_SIZE` | L2 context capacity (qualified: 2048) |
| `AKANE_NEXT_L1_EMBEDDING` | Request `on` (default) or `auto` for stock embedding loading |
| `AKANE_NEXT_L1_OUTPUTS` | Request `last` (default) or `stock` for Gemma's output reservation |
| `AKANE_NEXT_L2_OUTPUTS` | Request `last` (default) or `stock` for local Qwen's output reservation |
| `AKANE_NEXT_AUTO_DELEGATION=false` | Disable automatic delegation |
| `AKANE_NEXT_L2_CONCURRENT=false` | Select protected sequential operation |
| `AKANE_NEXT_L2_IDLE_UNLOAD_SECONDS` | Idle retained-worker eviction interval |
| `AKANE_NEXT_DATA_DIR` | Override the L3 storage directory |

The qualified Gemma configuration has thinking disabled and a 256-token ordinary
reply cap. The isolated acknowledgment has 64 positions and automatic finding
delivery has 384. Qwen has 1024 private positions including closure, 256 final
positions including termination, a 72-second private deadline and a 120-second
execution deadline. See the [7S5C qualification](docs/STEP7S5C_ANALYTICAL_REASONING_HANDOFF.md)
for measured reasoning limits.
Do not commit local secrets, models, logs or private runtime data.

For a fresh checkout use `secrets/local_secrets.py.example` as a guide.
Existing `app/secrets/local_secrets.py` remains supported. Default preferences
stay in `app/runtime/` unless `runtime/` is present. To change private locations,
stop Akane, make an independent protected backup and move the single Python
settings file or entire preferences directory offline to the corresponding
root location. Preserve permissions and verify settings after restart.
Duplicate locations block startup. To roll back, stop and move the same
item back before restarting. Custom stores keep their sibling `.settings`
directory. Storage relocation never performs this settings cutover.

### Separate-host reasoning

Run `python -m app.ai.reasoning.remote --model /path/to/qwen.gguf` on a separate resource host.
This replaces `app.ai.background.remote_worker` with the same arguments. Default bind is
127.0.0.1 port 8099. A non-loopback bind requires both `--tls-cert` and `--tls-key`.
Set `AKANE_L2_WORKER_TOKEN` privately on the worker and the matching
`AKANE_NEXT_L2_REMOTE_TOKEN` on the client. Use a random secret of 32–256 printable
ASCII characters without spaces. Configure `AKANE_NEXT_L2_REMOTE_URL` on the client
with the HTTPS origin. The worker probes inference before serving authenticated
requests. The client retains task and persistence authority.

## Persistence

Fresh installations use `data/`. An existing flat `app/memory/` stays active until
explicit offline migration. The application validates
profile and session bindings, preserves source attribution and commits findings
and consumption markers durably. Runtime preferences are separate.

```text
data/
  profile.json
  memories.json
  sessions/popup.json
  findings/popup.json
  summaries/
app/runtime/runtime-settings.json
```

Other sessions and explicitly selected multi-profile stores use their scoped
filenames and directories. For older `akane_next/data/` or `app/memory/data/`
stores, stop all clients and flatten the single old profile first.

```bash
.venv/bin/python -m app.ai.memory.migration flatten
```

For an authorized flat-store move, stop every Akane version and editor,
keep a private backup and check that `data/` is absent. Resolve explicit
`AKANE_NEXT_DATA_DIR` overrides first. Custom profiles and their sibling
settings stay in place. Never point legacy `DATA_DIR` at the managed store.

Run `.venv/bin/python -m app.ai.memory.migration migrate` from the checkout.
After interruption, keep clients stopped and rerun the same command. To
return the latest validated profile to `app/memory/`, run
`.venv/bin/python -m app.ai.memory.migration rollback` offline with this version.
Keep `.akane-storage/` private and intact. It contains the activation record,
backups and parked originals, including historical data. Never merge roots or
delete a directory to resolve a conflict. See the [L3 handoff](docs/STEP7S6E_MEMORY_SIMPLIFICATION_HANDOFF.md)
for reader limitations and verification.

### Private desktop installation

The public source and wheel lack the local avatar, generated mouth frames, appearance
scripts and six icons. Use your existing authorized popup checkout with the matching
UI edits. Review local UI code first. The following stages committed runtime code with
the local UI overlay in a **new private directory** outside the repository. Use Python
3.11.4 or newer with tar extraction filters, pip, setuptools and wheel. Install the
runtime, popup and native dependencies in the target environment separately.

```sh
python scripts/build_local_popup.py /private/path/akane-popup
python -m pip wheel --no-index --no-build-isolation --no-deps /private/path/akane-popup -w /private/path/wheels
python -m pip install --no-index --no-deps /private/path/wheels/akane_companion-*.whl
```

Keep the source and wheel private. Supply models and configuration separately.
Missing required files stop staging. The optional jacket, installation metadata,
website assets, private settings, weights and chat data are excluded.

## Repository structure

```text
app/
  ai/             L1 conversation, L2 background reasoning, L3 continuity
  session.py      Application lifetime and session coordination
  server.py       Loopback HTTP and ASGI (app.server:APP)
  config.py       Typed configuration and preference resolution
  ui/             Desktop popup and streaming frontend
  memory/         Earlier flat store, when present (ignored)
  runtime/        Private preferences (ignored)
data/             Managed profile (ignored)
docs/             Implementation and qualification handoffs
scripts/          Development and verification helpers
website/          Public project website
models/           Local GGUF files (ignored)
```

## Development status

Phase 7S4 qualified the protected sequential pipeline, including actual-model
reasoning, automatic finding delivery, restart recovery and synthesis with newer
user corrections. Independent scheduling exists, but simultaneous native
inference on the 18 GiB Mac remains hardware-qualification deferred. Automatic
routing accuracy is the next intelligence milestone; controlled routing used
for infrastructure tests is not evidence of unforced delegation accuracy.

| Phase | Planned work |
| --- | --- |
| 7S5 | Routing accuracy, contextual retrieval, reasoning and analytical memory |
| 7S6 | Deletion-first codebase consolidation |
| 7S7 | Natural conversation and personality |
| 7S8 | Memory efficiency and heterogeneous inference qualification |
| 8 | Local streaming speech, full-duplex interaction, voice and avatar |
| 7C | Authorized tool use, including read-only repository intelligence |
| 9 | Visual perception, gaming, proactive behavior and autonomy |

Qualification evidence: [L3 reliability](docs/STEP7S6E_MEMORY_SIMPLIFICATION_HANDOFF.md),
[automatic delivery](docs/STEP7S4BE_HANDOFF.md), and
[native inference and synthesis](docs/STEP7S4CD_HANDOFF.md).
