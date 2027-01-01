"""Central, typed runtime configuration for Akane."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit

from app.ai.reasoning.remote import remote_worker_url, validate_worker_token
from app.ai.memory.files import _active_root, _check_path, _within, _publish, _read, _root
from app.ai.inference.model import validate_gguf_files


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _private_path(root, name):
    """Use a prepared root location or the existing app location, never both."""
    current, legacy = root / name, root / 'app' / name
    if not os.path.lexists(current):
        return legacy
    _check_path(current)
    if os.path.lexists(legacy):
        raise ValueError(f'Conflicting private locations for {name}.')
    return current


def _load_local(root):
    path = _private_path(root, 'secrets/local_secrets.py')
    if not path.exists():
        return None
    # Resolve relative to the installation, never via a working-directory import.
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location('app.secrets.local_secrets', path)
    local = module_from_spec(spec)
    spec.loader.exec_module(local)
    return local


_local_secrets = _load_local(PROJECT_ROOT)
_GEMMA_PATH = 'models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf'
_QWEN_PATH = 'models/Qwen3.5-9B-Q4_K_M.gguf'
_MODEL_PATH_SETTINGS = {'L1': 'AKANE_NEXT_L1_MODEL_PATH', 'L2': 'AKANE_NEXT_L2_MODEL_PATH', 'Shared': 'AKANE_MODEL_PATH'}
_LOCAL_L2_EXECUTION_SECONDS = 75.0
_QUALIFIED_L2_EXECUTION_SECONDS = 120.0
_CONCURRENT_L2_EXECUTION_SECONDS = 144.0
_PREFERENCE_FILE = 'runtime-settings.json'
_RUNTIME_DEFAULTS = {
    'NEXT_RUNTIME': 'independent',
    'MODEL_PATH': _QWEN_PATH,
    'NEXT_L1_MODEL_PATH': 'models/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf',
    'NEXT_L2_MODEL_PATH': _QWEN_PATH,
    'NEXT_L1_CONTEXT_SIZE': 4096,
    'NEXT_L2_CONTEXT_SIZE': 2048,
    'NEXT_L2_THINKING': False,
    'NEXT_AUTO_DELEGATION': True,
    'NEXT_ASYNC_DELEGATION': True,
    'NEXT_L2_LAZY_LOAD': True,
    'NEXT_L2_IDLE_UNLOAD_SECONDS': 60,
    'NEXT_L2_CONCURRENT': False,
    'NEXT_L2_REMOTE_URL': '',
    'SHOW_INFERENCE_DETAILS': True,
}


def _override(name):
    return os.environ.get(f'AKANE_{name}', os.environ.get(name, getattr(_local_secrets, name, None)))


def _raw(name: str, default: str = "") -> str:
    value = _override(name)
    return str(default if value is None else value).strip()


def coerce_bool(value: object, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value or "").strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return default


def _integer(name: str, default: int) -> int:
    try:
        return int(_raw(name, str(default)))
    except ValueError:
        return default


def _strings(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(part.strip() for part in _raw(name, default).split(",") if part.strip())


def _path(root: Path, value: str) -> Path:
    return root / Path(value).expanduser()


def _context_size(name: str, value) -> int:
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f'AKANE_{name} must be an integer.') from error


@dataclass(frozen=True, slots=True)
class Settings:
    project_root: Path
    data_dir: Path
    app_mode: str
    server_host: str
    server_port: int
    server_api_token: str = field(repr=False)
    cors_allowed_origins: tuple[str, ...]
    popup_backend_url: str
    model_path: str
    max_input_chars: int
    timing_enabled: bool
    next_auto_delegation: bool = _RUNTIME_DEFAULTS['NEXT_AUTO_DELEGATION']
    next_runtime: str = _RUNTIME_DEFAULTS['NEXT_RUNTIME']
    next_l1_model_path: Path | None = None
    next_l2_model_path: Path | None = None
    next_l1_context_size: int = _RUNTIME_DEFAULTS['NEXT_L1_CONTEXT_SIZE']
    next_l2_context_size: int = _RUNTIME_DEFAULTS['NEXT_L2_CONTEXT_SIZE']
    next_async_delegation: bool = _RUNTIME_DEFAULTS['NEXT_ASYNC_DELEGATION']
    next_l2_lazy_load: bool = _RUNTIME_DEFAULTS['NEXT_L2_LAZY_LOAD']
    next_l2_concurrent: bool = _RUNTIME_DEFAULTS['NEXT_L2_CONCURRENT']
    next_l2_idle_unload_seconds: float = 60.0
    next_l2_remote_url: str = _RUNTIME_DEFAULTS['NEXT_L2_REMOTE_URL']
    next_l2_remote_token: str = field(default='', repr=False)
    next_l2_remote_timeout: float = 20.0
    next_l2_execution_seconds: float | None = None
    next_l2_thinking: bool | None = None
    next_l1_embedding: str = 'on'
    next_l1_outputs: str = 'last'
    next_l2_outputs: str = 'last'

    @property
    def deliberate_l2(self) -> bool:
        enabled = self.qualified_local_l2 if self.next_l2_thinking is None else self.next_l2_thinking
        return (enabled and self.next_runtime == 'independent'
                and not self.next_l2_remote_url and self.next_auto_delegation and self.next_async_delegation)

    @property
    def l2_execution_seconds(self) -> float:
        if self.next_l2_execution_seconds is not None:
            return self.next_l2_execution_seconds
        if self.qualified_local_l2 and self.deliberate_l2:
            return self.qualified_execution_limit
        return _LOCAL_L2_EXECUTION_SECONDS

    @property
    def qualified_execution_limit(self):
        return _CONCURRENT_L2_EXECUTION_SECONDS if self.next_l2_concurrent else _QUALIFIED_L2_EXECUTION_SECONDS

    @property
    def qualified_local_l2(self) -> bool:
        return (self.next_runtime == 'independent' and not self.next_l2_remote_url
                and self.next_l2_lazy_load
                and self.next_l1_model_path == self.project_root / _GEMMA_PATH
                and self.next_l2_model_path == self.project_root / _QWEN_PATH
                and (self.next_l1_context_size, self.next_l2_context_size) == (4096, 2048))

    def validate(self) -> None:
        if self.next_l1_embedding not in ('on', 'auto'):
            raise ValueError('AKANE_NEXT_L1_EMBEDDING must be on or auto.')
        if self.next_l1_outputs not in ('last', 'stock'):
            raise ValueError('AKANE_NEXT_L1_OUTPUTS must be last or stock.')
        if self.next_l2_outputs not in ('last', 'stock'):
            raise ValueError('AKANE_NEXT_L2_OUTPUTS must be last or stock.')
        if not 1 <= self.server_port <= 65535:
            raise ValueError("AKANE_SERVER_PORT must be between 1 and 65535.")
        if self.max_input_chars < 1:
            raise ValueError("AKANE_MAX_INPUT_CHARS must be positive.")
        if self.next_runtime not in ('shared', 'independent'):
            raise ValueError('AKANE_NEXT_RUNTIME must be shared or independent.')
        if self.next_l2_remote_url:
            remote_worker_url(self.next_l2_remote_url)
            validate_worker_token(self.next_l2_remote_token)
            if self.next_runtime != 'independent' or self.next_l2_lazy_load or (
                    self.next_auto_delegation and not self.next_async_delegation):
                raise ValueError('Remote L2 requires independent runtime and asynchronous automatic delegation when enabled.')
            timeout = self.next_l2_remote_timeout
            if type(timeout) not in (int, float) or not isfinite(timeout) or not 0 < timeout <= 120:
                raise ValueError('Remote L2 timeout must be positive and at most 120 seconds.')
        elif self.next_runtime == 'independent' and self.next_auto_delegation and self.next_async_delegation:
            timeout = self.l2_execution_seconds
            ceiling = self.qualified_execution_limit if self.qualified_local_l2 and self.deliberate_l2 else 90
            if type(timeout) not in (int, float) or not isfinite(timeout) or not 0 < timeout <= ceiling:
                raise ValueError(f'AKANE_NEXT_L2_EXECUTION_SECONDS must be positive and at most {ceiling:g} seconds.')
        if self.next_runtime == 'independent':
            for role, path, context in (
                ('L1', self.next_l1_model_path, self.next_l1_context_size),
                ('L2', self.next_l2_model_path, self.next_l2_context_size),
            ):
                if path is None and (role != 'L2' or not self.next_l2_remote_url):
                    raise ValueError(f'AKANE_NEXT_{role}_MODEL_PATH is required in independent mode.')
                if type(context) is not int or context < 2048:
                    raise ValueError(f'AKANE_NEXT_{role}_CONTEXT_SIZE must be an integer of at least 2048.')
            if self.next_l2_lazy_load:
                if self.next_auto_delegation and not self.next_async_delegation:
                    raise ValueError('Lazy L2 automatic delegation requires AKANE_NEXT_ASYNC_DELEGATION=true.')
                timeout = self.next_l2_idle_unload_seconds
                if type(timeout) not in (int, float) or not isfinite(timeout) or timeout <= 0:
                    raise ValueError('AKANE_NEXT_L2_IDLE_UNLOAD_SECONDS must be finite and positive.')

    def model_files(self):
        if self.next_runtime == 'shared':
            return (('Shared', Path(self.model_path)),)
        primary = (('L1', self.next_l1_model_path),)
        if self.next_l2_remote_url:
            return primary
        return (*primary, ('L2', self.next_l2_model_path))

    def validate_model_files(self) -> None:
        """Check every configured local model before construction."""
        validate_gguf_files((role, path, _MODEL_PATH_SETTINGS[role]) for role, path in self.model_files())

    def runtime_configuration(self):
        independent = self.next_runtime == 'independent'
        remote = bool(self.next_l2_remote_url)
        return {
            'mode': self.next_runtime,
            'l1_model_path': str(self.next_l1_model_path) if independent else self.model_path,
            'l2_model_path': None if remote else str(self.next_l2_model_path) if independent else self.model_path,
            'l1_context_size': self.next_l1_context_size if independent else 4096,
            'l2_context_size': None if remote else self.next_l2_context_size if independent else 4096,
            'l1_thinking': False,
            'l2_thinking': self.deliberate_l2,
            'automatic': self.next_auto_delegation,
            'asynchronous': independent and self.next_auto_delegation and self.next_async_delegation,
            'lazy': independent and self.next_l2_lazy_load,
            'idle_unload_seconds': self.next_l2_idle_unload_seconds if independent and self.next_l2_lazy_load else None,
            'concurrent': independent and self.next_l2_lazy_load and self.next_l2_concurrent and not remote,
            'l2_backend': 'remote' if remote else 'local',
            'remote_url': self.next_l2_remote_url,
        }


def validate_storage_path(root: Path, directory: Path) -> bool:
    """Identify managed roots and keep explicit legacy namespaces disjoint."""
    _check_path(directory)
    legacy = _path(root, _raw('DATA_DIR', 'data') or 'data')
    defaults = (root / 'app/memory', root / 'data')
    managed = directory in defaults
    reserved = [root / name for name in ('app/runtime', 'runtime', 'secrets', 'akane_next/data', '.akane-storage',
                                        'app/.memory-migration', 'app/secrets')]
    if not managed:
        reserved.extend(defaults)
    if _override('DATA_DIR') is not None:
        _check_path(legacy)
        reserved.append(legacy)
    if any(_within(directory, path) or _within(path, directory) for path in reserved):
        raise ValueError('Akane storage overlaps a protected directory.')
    return managed


def next_data_directory(root: Path) -> Path:
    override = os.environ.get('AKANE_NEXT_DATA_DIR')
    if override is None:
        directory = _active_root(root)
        validate_storage_path(root, directory)
        return directory
    directory = _path(root, override)
    if validate_storage_path(root, directory) and directory != _active_root(root):
        raise ValueError('Update AKANE_NEXT_DATA_DIR to the active store.')
    return directory


def next_preferences_directory(root: Path) -> Path:
    override = os.environ.get('AKANE_NEXT_DATA_DIR')
    if override is None or _path(root, override) in (root / 'app/memory', root / 'data'):
        return _private_path(root, 'runtime')
    directory = _path(root, override)
    validate_storage_path(root, directory)
    if os.path.lexists(directory / _PREFERENCE_FILE):
        raise ValueError('Move runtime-settings.json out of the custom L3 store to its .settings sibling before startup.')
    sibling = directory.parent / (directory.name + '.settings')
    validate_storage_path(root, sibling)
    return sibling


def _validate_preferences(values) -> None:
    if not isinstance(values, dict):
        raise ValueError('Runtime preferences must be an object.')
    for key, value in values.items():
        if key not in _RUNTIME_DEFAULTS or type(value) is not type(_RUNTIME_DEFAULTS[key]):
            raise ValueError('Unknown runtime preference or incorrect value type.')
        if isinstance(value, str) and (len(value) > 4096 or '\0' in value):
            raise ValueError('Invalid runtime preference text.')
        if key == 'NEXT_RUNTIME' and value not in ('independent', 'shared'):
            raise ValueError('Select independent or shared runtime.')
        if key == 'NEXT_L2_IDLE_UNLOAD_SECONDS' and not 1 <= value <= 86400:
            raise ValueError('Set idle unload between 1 and 86400 seconds.')
        if key.endswith('_CONTEXT_SIZE') and value < 2048:
            raise ValueError('Context size must be at least 2048 tokens.')
        if key in ('MODEL_PATH', 'NEXT_L1_MODEL_PATH', 'NEXT_L2_MODEL_PATH') and not value.strip():
            raise ValueError('Model paths cannot be empty.')
        if key == 'NEXT_L2_REMOTE_URL' and value.strip():
            remote_worker_url(value.strip())


def read_runtime_preferences(directory: Path) -> dict:
    if not os.path.lexists(directory):
        return {}
    parent = _root(directory)
    try:
        try:
            values = _read(parent, _PREFERENCE_FILE, limit=32768)
        except FileNotFoundError:
            return {}
    finally:
        os.close(parent)
    _validate_preferences(values)
    return values


def write_runtime_preferences(directory: Path, values: dict) -> None:
    _validate_preferences(values)
    content = json.dumps(values, indent=2, ensure_ascii=False) + '\n'
    if len(content) > 32768:
        raise ValueError('Runtime preferences are too large.')
    parent = _root(directory)
    try:
        _publish(parent, _PREFERENCE_FILE, values, None)
    finally:
        os.close(parent)


def runtime_preference_view(preferences: dict) -> tuple[dict, list[str]]:
    overrides, values = [], {}
    for name, default in _RUNTIME_DEFAULTS.items():
        value = _override(name)
        if value is not None:
            overrides.append(name)
            values[name] = str(value).strip()
        else:
            values[name] = preferences.get(name, default)
        if isinstance(default, bool) and isinstance(values[name], str):
            raw = values[name].casefold()
            if raw not in {'', '1', '0', 'true', 'false', 'yes', 'no', 'on', 'off'}:
                raise ValueError(f'AKANE_{name} must be true or false.')
            values[name] = coerce_bool(raw)
    lazy = 'NEXT_L2_LAZY_LOAD'
    if lazy not in preferences and lazy not in overrides:
        # Existing remote and synchronous profiles have no implicit lazy owner.
        values[lazy] = not (values['NEXT_L2_REMOTE_URL'] or
                            (values['NEXT_AUTO_DELEGATION'] and not values['NEXT_ASYNC_DELEGATION']))
    return values, overrides


def load_settings(preferences: dict | None = None) -> Settings:
    if preferences is None:
        preferences = read_runtime_preferences(next_preferences_directory(PROJECT_ROOT))
    else:
        _validate_preferences(preferences)
    return _settings(*runtime_preference_view(preferences), preferences)


def _settings(values, overrides, preferences):
    root = PROJECT_ROOT
    data_dir = _path(root, _raw("DATA_DIR", "data") or "data")
    model_path = str(_path(root, values['MODEL_PATH'].strip() or _QWEN_PATH))
    runtime = values['NEXT_RUNTIME'].strip().casefold()
    next_options = {'next_l2_lazy_load': False}
    remote = (values['NEXT_L2_REMOTE_URL'].strip()
              if runtime == 'independent' or _override('NEXT_L2_REMOTE_URL') is not None else '')
    if remote:
        try:
            timeout = float(_raw('NEXT_L2_REMOTE_TIMEOUT', '20'))
        except ValueError as error:
            raise ValueError('Invalid remote L2 timeout.') from error
        next_options.update(next_l2_remote_url=remote, next_l2_remote_token=_raw('NEXT_L2_REMOTE_TOKEN'),
                            next_l2_remote_timeout=timeout)
    if runtime == 'independent':
        l1_path, l2_path = (values[name].strip() for name in ('NEXT_L1_MODEL_PATH', 'NEXT_L2_MODEL_PATH'))
        next_options.update(next_l1_model_path=_path(root, l1_path) if l1_path else None,
                            next_l2_model_path=_path(root, l2_path) if l2_path and not remote else None,
                            next_l1_context_size=_context_size('NEXT_L1_CONTEXT_SIZE', values['NEXT_L1_CONTEXT_SIZE']),
                            next_l2_context_size=_context_size('NEXT_L2_CONTEXT_SIZE', values['NEXT_L2_CONTEXT_SIZE']))
        if (not remote and values['NEXT_AUTO_DELEGATION'] and values['NEXT_ASYNC_DELEGATION']
                and _override('NEXT_L2_EXECUTION_SECONDS') is not None):
            try:
                next_options['next_l2_execution_seconds'] = float(
                    _raw('NEXT_L2_EXECUTION_SECONDS', str(_LOCAL_L2_EXECUTION_SECONDS)))
            except ValueError as error:
                raise ValueError('AKANE_NEXT_L2_EXECUTION_SECONDS must be a number.') from error
        if values['NEXT_L2_LAZY_LOAD'] and (not remote or _override('NEXT_L2_LAZY_LOAD') is not None):
            try:
                idle_seconds = float(values['NEXT_L2_IDLE_UNLOAD_SECONDS'])
            except ValueError as error:
                raise ValueError('AKANE_NEXT_L2_IDLE_UNLOAD_SECONDS must be finite and positive.') from error
            next_options.update(next_l2_lazy_load=True, next_l2_idle_unload_seconds=idle_seconds)
    thinking_key = 'NEXT_L2_THINKING'
    server_port = _integer("SERVER_PORT", 8000)
    settings = Settings(
        project_root=root,
        data_dir=data_dir,
        app_mode=(_raw("APP_MODE", "popup") or "popup").casefold(),
        server_host=_raw("SERVER_HOST", "127.0.0.1") or "127.0.0.1",
        server_port=server_port,
        server_api_token=_raw("SERVER_API_TOKEN"),
        cors_allowed_origins=_strings("CORS_ALLOWED_ORIGINS", f"http://127.0.0.1:{server_port},http://localhost:{server_port},null"),
        popup_backend_url=_raw("POPUP_BACKEND_URL", f"http://127.0.0.1:{server_port}").rstrip("/"),
        model_path=model_path,
        max_input_chars=max(256, _integer("MAX_INPUT_CHARS", 8000)),
        timing_enabled=coerce_bool(_raw("TIMING"), False),
        next_auto_delegation=values['NEXT_AUTO_DELEGATION'],
        next_runtime=runtime,
        next_async_delegation=runtime == 'independent' and values['NEXT_ASYNC_DELEGATION'],
        next_l2_concurrent=values['NEXT_L2_CONCURRENT'],
        next_l1_embedding=_raw('NEXT_L1_EMBEDDING', 'on').casefold(),
        next_l1_outputs=_raw('NEXT_L1_OUTPUTS', 'last').casefold(),
        next_l2_outputs=_raw('NEXT_L2_OUTPUTS', 'last').casefold(),
        next_l2_thinking=values[thinking_key] if thinking_key in preferences or thinking_key in overrides else None,
        **next_options,
    )
    settings.validate()
    return settings


def runtime_preferences(directory, active, changes=None, *, reset=False):
    saved = read_runtime_preferences(directory)
    if changes and any(key in _RUNTIME_DEFAULTS and _override(key) is not None for key in changes):
        raise ValueError('An environment or local configuration override owns that setting.')
    candidate = {} if reset else {**saved, **(changes or {})}
    _validate_preferences(candidate)
    values, overrides = runtime_preference_view(candidate)
    configured = _settings(values, overrides, candidate)
    if reset or changes is not None:
        if reset or set(changes) - {'SHOW_INFERENCE_DETAILS'}:
            try:
                configured.validate_model_files()
            except OSError as error:
                raise ValueError(str(error)) from error
        write_runtime_preferences(directory, candidate)
    effective = active.runtime_configuration()
    pending = configured.runtime_configuration()
    return {'values': values, 'overrides': overrides, 'configured': pending,
            'saved_concurrent': candidate.get('NEXT_L2_CONCURRENT', False),
            'effective': effective, 'restart_required': effective != pending}


SETTINGS = load_settings()


def popup_backend_is_local() -> bool:
    hostname = (urlsplit(SETTINGS.popup_backend_url).hostname or "").strip().casefold()
    return hostname in {"", "127.0.0.1", "localhost", "0.0.0.0", "::1"}
