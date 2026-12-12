#!/usr/bin/env python3
"""Launch Codex with a model from llama.cpp, Ollama, LM Studio, or the standard OpenAI provider."""

from contextlib import contextmanager
from datetime import date
import fcntl
from getpass import GetPassWarning, getpass
from hashlib import sha256
from http.client import HTTPException
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from warnings import catch_warnings, simplefilter

LAUNCHER_VERSION = "0.8.0"
LOOPBACK_URLS = ("http://127.0.0.1:8080/v1", "http://127.0.0.1:9931/v1")
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
DEFAULT_CONFIG = {
    "llama_base_url": None,
    "discovery_timeout_seconds": 3,
    "inference_timeout_seconds": 300,
    "require_cuda": True,
    "sandbox_mode": "workspace-write",
    "network_access": True,
}
LOCAL_PROVIDER = "llama_windows"
LLAMA_KEY_ENV = "LLAMA_API_KEY"
LOCAL_CONTEXT_WINDOW = 32768
LOCAL_COMPACT_LIMIT = 24576
LOCAL_NAMES = {"llama-3.1-8b": "Llama 3.1 8B", "qwen3.8-flash-next": "Qwen3.8 Flash Next"}
LOCAL_INSTRUCTIONS = (
    "You are Codex, a coding assistant. Help the user complete their requested task. "
    "Inspect relevant files before editing. Use the supplied tools when needed. "
    "Follow user and project instructions. Preserve unrelated changes. "
    "Verify your work and report actual results. Do not claim a command ran unless it did."
)


def codex_command():
    command = shutil.which("codex")
    if not command or command.lower().endswith((".exe", ".cmd")) or command.startswith("/mnt/"):
        raise RuntimeError("Install the Linux Codex CLI and make sure codex is on PATH.")
    return command


def local_arguments(catalog_path, base_url, model, *, authenticated=False):
    provider = f"model_providers.{LOCAL_PROVIDER}"
    settings = {
        "model_provider": LOCAL_PROVIDER,
        "model_catalog_json": str(catalog_path),
        "model_context_window": LOCAL_CONTEXT_WINDOW,
        "model_auto_compact_token_limit": LOCAL_COMPACT_LIMIT,
        f"{provider}.name": "llama.cpp",
        f"{provider}.base_url": base_url,
        f"{provider}.wire_api": "responses",
        f"{provider}.requires_openai_auth": False,
        f"{provider}.stream_idle_timeout_ms": 300000,
    }
    if authenticated:
        settings[f"{provider}.env_key"] = LLAMA_KEY_ENV
    arguments = []
    for key, value in settings.items():
        arguments.extend(["-c", f"{key}={json.dumps(value, ensure_ascii=False)}"])
    return [*arguments, "--model", model]


def local_catalog(models):
    return {"models": [
        {
            "slug": model,
            "display_name": name,
            "description": "Local model on the llama.cpp server",
            "base_instructions": LOCAL_INSTRUCTIONS,
            "supported_reasoning_levels": [],
            "shell_type": "shell_command",
            "visibility": "list",
            "supported_in_api": True,
            "priority": index,
            "support_verbosity": False,
            "supports_reasoning_summaries": False,
            "supports_parallel_tool_calls": False,
            "input_modalities": ["text"],
            "context_window": LOCAL_CONTEXT_WINDOW,
            "truncation_policy": {"mode": "tokens", "limit": 10000},
            "experimental_supported_tools": [],
        }
        for index, (model, name) in enumerate(models.items())
    ]}


def object_fields(value):
    return value if isinstance(value, dict) else {}


def valid_model_id(value):
    return isinstance(value, str) and bool(value.strip()) and value.isprintable()


def terminal_text(value):
    return "".join(character if character.isprintable() else ascii(character)[1:-1]
                   for character in str(value))


@contextmanager
def loading(message):
    message = terminal_text(message)
    if not sys.stderr.isatty():
        print(message, file=sys.stderr, flush=True)
        yield
        return

    width = max(8, shutil.get_terminal_size().columns - 3)
    if len(message) > width:
        message = message[:width - 1] + "…"
    finished = Event()

    def animate():
        frames = "|/-\\"
        frame = 0
        while not finished.wait(0.1):
            frame = (frame + 1) % len(frames)
            print(f"\r{frames[frame]} {message}", end="", file=sys.stderr, flush=True)

    print(f"| {message}", end="", file=sys.stderr, flush=True)
    animation = Thread(target=animate, daemon=True)
    animation.start()
    try:
        yield
    finally:
        finished.set()
        animation.join()
        print("\r\033[2K", end="", file=sys.stderr, flush=True)


def normalize_url(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter an HTTP or HTTPS llama.cpp URL.")
    url = value.strip().rstrip("/")
    if any(character.isspace() or not character.isprintable() for character in url):
        raise ValueError("Remove whitespace and control characters from the server URL.")
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"} or not parts.hostname
        or parts.username is not None or "?" in url or "#" in url or "\\" in url
    ):
        raise ValueError("Use an HTTP or HTTPS URL without credentials, a query, or a fragment.")
    if parts.port == 0 or parts.netloc.endswith(":"):
        raise ValueError("Use a server port between 1 and 65535.")
    return url if parts.path else url + "/v1"


def normalize_ollama_host(value):
    try:
        url = normalize_url(value)
    except ValueError:
        raise ValueError(
            "Use an HTTP or HTTPS Ollama URL (for example http://192.168.1.10:11434)."
        ) from None
    return url[: -len("/v1")] if url.endswith("/v1") else url


def normalize_ollama_hosts(answer):
    parts = [part for part in answer.split(",") if part.strip()]
    if not parts:
        raise ValueError("Enter at least one Ollama URL, separated by commas.")
    hosts = list(dict.fromkeys(normalize_ollama_host(part) for part in parts))
    if len(hosts) != len(parts):
        raise ValueError("Remove duplicate Ollama URLs.")
    return hosts


def normalize_llama_host(value):
    try:
        return normalize_url(value)
    except ValueError:
        raise ValueError(
            "Use an HTTP or HTTPS llama.cpp URL (for example http://192.168.1.10:8080)."
        ) from None


def normalize_llama_hosts(answer):
    parts = [part for part in answer.split(",") if part.strip()]
    if not parts:
        raise ValueError("Enter at least one llama.cpp URL, separated by commas.")
    hosts = list(dict.fromkeys(normalize_llama_host(part) for part in parts))
    if len(hosts) != len(parts):
        raise ValueError("Remove duplicate llama.cpp URLs.")
    return hosts


def config_path():
    override = os.environ.get("CODEX_LOCAL_CONFIG")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local" / "share" / "codex-local" / "config.json"


def read_config(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return dict(DEFAULT_CONFIG)
    except (ValueError, RecursionError) as error:
        raise ValueError(f"Invalid JSON in {path}. {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON settings object in {path}.")
    return data


@contextmanager
def update_config(path):
    # Lock a separate file so atomic replacement does not change the lock inode.
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = read_config(path)
        yield data
        write_json(path, data)


def profile_settings(data, name):
    profiles = data.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("The launcher config's profiles value must be a JSON object.")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a profile name containing letters, digits, dots, hyphens, or underscores.")
    if name == "default":
        return data
    if name not in profiles:
        raise ValueError(f"Launcher profile {name!r} does not exist. Use --profile-config to create it.")
    settings = profiles[name]
    if not isinstance(settings, dict):
        raise ValueError(f"Settings for {name!r} must be a JSON object.")
    return settings


def effective_config(data, name, *, local=True):
    settings = profile_settings(data, name)
    config = {key: settings.get(key, data.get(key, default)) for key, default in DEFAULT_CONFIG.items()}
    if local:
        for key in ("discovery_timeout_seconds", "inference_timeout_seconds"):
            value = config[key]
            if type(value) not in (int, float) or not 0 < value <= 86400:
                raise ValueError(f"{key} in profile {name!r} must be greater than 0 and at most 86400 seconds.")
        if config["llama_base_url"] is not None:
            config["llama_base_url"] = normalize_url(config["llama_base_url"])
    for key in (("require_cuda", "network_access") if local else ("network_access",)):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} in profile {name!r} must be true or false.")
    if config["sandbox_mode"] not in ("read-only", "workspace-write", "danger-full-access"):
        raise ValueError(f"Invalid sandbox_mode in profile {name!r}.")
    for spec in SETTINGS:
        key = spec["key"]
        if key in DEFAULT_CONFIG:
            continue
        value = settings.get(key, data.get(key))
        if value is not None:
            validate_setting(spec, value, name)
            if spec.get("type") == "urls":
                value = [normalize_ollama_host(item) for item in value]
            elif spec.get("type") == "llama_urls":
                value = [normalize_llama_host(item) for item in value]
        config[key] = value
    return config


def edit_profile(data, name, assignments):
    if name != "default" and assignments:
        profiles = data.setdefault("profiles", {})
        if not isinstance(profiles, dict):
            raise ValueError("The launcher config's profiles value must be a JSON object.")
        profiles.setdefault(name, {})
    settings = profile_settings(data, name)
    known = known_settings()
    specs = {spec["key"]: spec for spec in SETTINGS}
    for assignment in assignments:
        key, separator, value = assignment.partition("=")
        if not separator or key not in known:
            raise ValueError(f"Expected setting=value. Settings: {', '.join(known)}.")
        if value == "inherit":
            settings.pop(key, None)
            continue
        try:
            value = json.loads(value)
        except ValueError:
            pass
        if isinstance(value, str) and specs.get(key, {}).get("type") == "urls":
            value = normalize_ollama_hosts(value)
        elif isinstance(value, str) and specs.get(key, {}).get("type") == "llama_urls":
            value = normalize_llama_hosts(value)
        settings[key] = None if key == "llama_base_url" and value == "auto" else value
    return effective_config(data, name)


def sandbox_arguments(config):
    arguments = ["-c", f"sandbox_mode={json.dumps(config['sandbox_mode'])}"]
    if config["sandbox_mode"] == "workspace-write":
        enabled = json.dumps(config["network_access"])
        arguments.extend(["-c", f"sandbox_workspace_write.network_access={enabled}"])
    return arguments


SETTINGS = [
    {
        "key": "approval_policy",
        "label": "Approval policy",
        "group": "common",
        "help": "When Codex asks permission before running commands. 'never' auto-approves everything.",
        "choices": ["untrusted", "on-request", "never"],
        "codex": True,
    },
    {
        "key": "model_reasoning_effort",
        "label": "Reasoning effort",
        "group": "common",
        "help": "How much thinking the model does per response. Higher is slower and costlier.",
        "choices": ["none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra", "persistent"],
        "codex": True,
    },
    {
        "key": "sandbox_mode",
        "label": "Sandbox mode",
        "group": "common",
        "help": "Filesystem access for the agent. danger-full-access removes all write protection.",
        "choices": ["read-only", "workspace-write", "danger-full-access"],
    },
    {
        "key": "network_access",
        "label": "Network access",
        "group": "common",
        "help": "Allow network access while sandbox_mode is workspace-write.",
        "type": "bool",
    },
    {
        "key": "web_search",
        "label": "Web search mode",
        "group": "common",
        "help": "How the agent may use web search. 'live' performs real searches; 'disabled' turns search off.",
        "choices": ["disabled", "cached", "indexed", "live"],
        "codex": True,
    },
    {
        "key": "check_for_update_on_startup",
        "label": "Update check",
        "group": "common",
        "help": "Let the Codex CLI check for updates when it starts.",
        "type": "bool",
        "codex": True,
    },
    {
        "key": "hide_agent_reasoning",
        "label": "Hide agent reasoning",
        "group": "common",
        "help": "Hide the agent's reasoning summaries from the interface.",
        "type": "bool",
        "codex": True,
    },
    {
        "key": "tui.animations",
        "label": "Interface animations",
        "group": "common",
        "help": "Show animated transitions in the terminal interface.",
        "type": "bool",
        "codex": True,
    },
    {
        "key": "model",
        "label": "Model",
        "group": "model",
        "help": "Default model for OpenAI launches. Leave inherited to pick a model at launch.",
        "type": "str",
        "codex": True,
    },
    {
        "key": "model_reasoning_summary",
        "label": "Reasoning summary",
        "group": "model",
        "help": "How much reasoning detail the interface shows.",
        "choices": ["auto", "concise", "detailed", "none"],
        "codex": True,
    },
    {
        "key": "model_verbosity",
        "label": "Verbosity",
        "group": "model",
        "help": "How verbose the model's responses are.",
        "choices": ["low", "medium", "high"],
        "codex": True,
    },
    {
        "key": "model_context_window",
        "label": "Context window (tokens)",
        "group": "model",
        "help": "Override the model's context window size in tokens.",
        "type": "int",
        "codex": True,
    },
    {
        "key": "model_auto_compact_token_limit",
        "label": "Auto-compact limit (tokens)",
        "group": "model",
        "help": "Compact the conversation automatically once it exceeds this token count.",
        "type": "int",
        "codex": True,
    },
    {
        "key": "service_tier",
        "label": "Service tier",
        "group": "model",
        "help": "Route requests through a service tier: 'fast' for priority, 'flex' for slower batch pricing.",
        "choices": ["fast", "flex"],
        "codex": True,
    },
    {
        "key": "log_dir",
        "label": "Log directory",
        "group": "advanced",
        "help": "Directory where the Codex CLI writes session logs. Inherited uses the default.",
        "type": "str",
        "codex": True,
    },
    {
        "key": "tui.show_tooltips",
        "label": "Interface tooltips",
        "group": "advanced",
        "help": "Show tooltips for key hints in the terminal interface.",
        "type": "bool",
        "codex": True,
    },
    {
        "key": "tui.auto_recap",
        "label": "Auto recap",
        "group": "advanced",
        "help": "Automatically show a recap when resuming a conversation.",
        "type": "bool",
        "codex": True,
    },
    {
        "key": "oss_provider",
        "label": "Local OSS provider",
        "group": "servers",
        "help": "Backend used with --oss: ollama (port 11434) or lmstudio (port 1234). Unset lets Codex choose.",
        "choices": ["ollama", "lmstudio"],
        "codex": True,
    },
    {
        "key": "ollama_hosts",
        "label": "Ollama instances",
        "group": "servers",
        "help": (
            "Comma-separated URLs of Ollama servers for --oss, for example "
            "http://192.168.1.10:11434,http://127.0.0.1:11434. With several instances "
            "codex-local asks which one to use; the first is the default."
        ),
        "type": "urls",
    },
    {
        "key": "llama_hosts",
        "label": "llama.cpp instances",
        "group": "servers",
        "help": (
            "Comma-separated URLs of llama.cpp servers, for example "
            "http://192.168.1.10:8080,http://127.0.0.1:8080. Used when llama_base_url is not set; "
            "with several instances codex-local asks which one to use."
        ),
        "type": "llama_urls",
    },
    {
        "key": "discovery_timeout_seconds",
        "label": "Discovery timeout (seconds)",
        "group": "advanced",
        "help": "How long to wait when probing the local model endpoint.",
        "type": "number",
    },
    {
        "key": "inference_timeout_seconds",
        "label": "Inference timeout (seconds)",
        "group": "advanced",
        "help": "How long to wait for a response from the local model.",
        "type": "number",
    },
    {
        "key": "require_cuda",
        "label": "Require CUDA",
        "group": "advanced",
        "help": "Refuse to launch local models unless a CUDA-capable GPU is detected.",
        "type": "bool",
    },
]


def known_settings():
    return list(dict.fromkeys([*DEFAULT_CONFIG, *(spec["key"] for spec in SETTINGS)]))


def parse_setting(spec, answer):
    answer = answer.strip()
    if not answer:
        raise ValueError("Enter a value, i to inherit the default, or q to cancel.")
    if "choices" in spec:
        choices = spec["choices"]
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]
        lowered = answer.lower()
        if lowered in choices:
            return lowered
        listed = ", ".join(f"{index}: {choice}" for index, choice in enumerate(choices, start=1))
        raise ValueError(f"Choose one of {listed} or enter a number from 1 to {len(choices)}.")
    kind = spec.get("type", "str")
    if kind == "bool":
        lowered = answer.lower()
        if lowered in ("y", "yes", "true", "on", "1"):
            return True
        if lowered in ("n", "no", "false", "off", "0"):
            return False
        raise ValueError("Enter y or n.")
    if kind in ("int", "number"):
        try:
            return int(answer) if kind == "int" else float(answer)
        except ValueError:
            raise ValueError("Enter a number.") from None
    if kind == "urls":
        return normalize_ollama_hosts(answer)
    if kind == "llama_urls":
        return normalize_llama_hosts(answer)
    if not answer.isprintable():
        raise ValueError("Enter text.")
    return answer


def setting_display(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, list):
        return ", ".join(terminal_text(item) for item in value)
    return terminal_text(value)


def validate_setting(spec, value, profile):
    key = spec["key"]
    where = f"{key} in profile {profile!r}"
    if "choices" in spec:
        if not isinstance(value, str) or value not in spec["choices"]:
            raise ValueError(f"{where} must be one of: {', '.join(spec['choices'])}.")
        return
    kind = spec.get("type", "str")
    if kind == "bool":
        if type(value) is not bool:
            raise ValueError(f"{where} must be true or false.")
    elif kind == "int":
        if type(value) is not int or value <= 0:
            raise ValueError(f"{where} must be a positive whole number.")
    elif kind == "number":
        if type(value) not in (int, float) or not 0 < value <= 86400:
            raise ValueError(f"{where} must be greater than 0 and at most 86400 seconds.")
    elif kind == "urls":
        if not isinstance(value, list) or not value:
            raise ValueError(f"{where} must be a list of Ollama URLs.")
        try:
            hosts = [normalize_ollama_host(item) for item in value]
        except ValueError:
            raise ValueError(f"{where} must contain HTTP or HTTPS Ollama URLs.") from None
        if len(set(hosts)) != len(hosts):
            raise ValueError(f"{where} must not contain duplicate URLs.")
    elif kind == "llama_urls":
        if not isinstance(value, list) or not value:
            raise ValueError(f"{where} must be a list of llama.cpp URLs.")
        try:
            hosts = [normalize_llama_host(item) for item in value]
        except ValueError:
            raise ValueError(f"{where} must contain HTTP or HTTPS llama.cpp URLs.") from None
        if len(set(hosts)) != len(hosts):
            raise ValueError(f"{where} must not contain duplicate URLs.")
    elif not valid_model_id(value):
        raise ValueError(f"{where} must be non-empty text.")


def setting_arguments(config):
    arguments = []
    for spec in SETTINGS:
        if not spec.get("codex"):
            continue
        value = config.get(spec["key"])
        if value is None:
            continue
        arguments.extend(["-c", f"{spec['key']}={json.dumps(value, ensure_ascii=False)}"])
    return arguments


def configure_settings(path, profile):
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError(
            "Interactive configuration needs a terminal. Set values non-interactively with: "
            f"codex-local --profile-config {profile} setting=value"
        )
    with update_config(path) as data:
        if profile != "default":
            profiles = data.setdefault("profiles", {})
            if not isinstance(profiles, dict):
                raise ValueError("The launcher config's profiles value must be a JSON object.")
            profiles.setdefault(profile, {})
        settings = profile_settings(data, profile)
        entries = []
        for title, group in (
            ("Common settings", "common"),
            ("Model settings", "model"),
            ("Server instances", "servers"),
            ("Advanced settings", "advanced"),
        ):
            specs = [spec for spec in SETTINGS if spec["group"] == group]
            print(f"\n{title}")
            for spec in specs:
                entries.append(spec)
                current = settings.get(spec["key"], data.get(spec["key"]))
                state = setting_display(current) if current is not None else "inherit"
                print(f"  {len(entries)}. {spec['label']} [{state}] ({spec['key']})")
        print("\n  Enter a number to change a setting, q to finish and save.")
        while True:
            try:
                answer = input("Settings> ").strip()
            except EOFError:
                print()
                break
            if answer.lower() in ("q", "quit", "done", ""):
                break
            if not answer.isdigit() or not 1 <= int(answer) <= len(entries):
                print(f"Enter a number from 1 to {len(entries)}, or q to finish.")
                continue
            spec = entries[int(answer) - 1]
            print(f"\n{spec['label']} ({spec['key']})")
            print(f"  {spec['help']}")
            if "choices" in spec:
                for index, choice in enumerate(spec["choices"], start=1):
                    print(f"    {index}. {choice}")
                prompt = "Choose"
            elif spec.get("type", "str") == "bool":
                prompt = "Enter y or n"
            else:
                prompt = "Enter value"
            while True:
                try:
                    value_answer = input(f"{prompt} (i to inherit, q to cancel)> ").strip()
                except EOFError:
                    print()
                    value_answer = "q"
                if value_answer.lower() == "q":
                    break
                if value_answer.lower() == "i":
                    settings.pop(spec["key"], None)
                    print(f"  {spec['key']} now inherits the default.")
                    break
                try:
                    value = parse_setting(spec, value_answer)
                except ValueError as error:
                    print(f"  {error}")
                    continue
                settings[spec["key"]] = value
                print(f"  {spec['key']} = {setting_display(value)}")
                break
        effective_config(data, profile, local=False)
    print(f"Saved launcher profile {profile!r} to {path}.")


def start_request(operation, *args, timeout, **kwargs):
    result = Queue(maxsize=1)
    deadline = monotonic() + timeout

    def run():
        try:
            result.put(operation(*args, timeout=timeout, **kwargs))
        except (OSError, RuntimeError, ValueError) as error:
            result.put(error)

    Thread(target=run, daemon=True).start()

    def finish():
        try:
            value = result.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            raise TimeoutError(f"Timed out after {timeout:g}s.") from None
        if isinstance(value, Exception):
            raise value
        return value

    return finish


class AuthenticationError(RuntimeError):
    pass


class DiscoveryError(RuntimeError):
    def __init__(self, failures, auth_url):
        self.auth_url = auth_url
        self.setup_command = None
        self.windows_command = None
        message = "Could not reach a llama.cpp model endpoint.\n" + "\n".join(failures)
        if auth_url:
            self.setup_command = f"codex-local --setup {shlex.quote(auth_url)}"
            message += (
                f"\nSet {LLAMA_KEY_ENV} to the key configured on the llama.cpp server, then run this command.\n\n"
                + self.setup_command
            )
            if is_wsl():
                self.windows_command = windows_test_command(auth_url)
                message += f"\n\nTo inspect the HTTP response in Windows PowerShell, run this command.\n\n{self.windows_command}"
        super().__init__(message)


def find_server(opener, urls, timeout):
    failures = []
    auth_url = None
    with loading(f"Checking llama.cpp models at {', '.join(urls)}…"):
        requests = [start_request(server_models, opener, url, timeout=timeout) for url in urls]
        for url, finish in zip(urls, requests):
            try:
                return url, finish()
            except (OSError, RuntimeError, ValueError) as error:
                failures.append(f"  {url} — {terminal_text(error)}")
                if auth_url is None and isinstance(error, AuthenticationError):
                    auth_url = url
    raise DiscoveryError(failures, auth_url)


def discover_server(opener, urls, timeout, api_key, *, prompt_for_key=True):
    try:
        url, models = find_server(opener, urls, timeout)
    except DiscoveryError as error:
        if not (error.auth_url and prompt_for_key and sys.stdin.isatty()):
            raise
        print(f"HTTP 401 from {error.auth_url}. Enter the llama.cpp server's API key to retry.", file=sys.stderr)
        try:
            with catch_warnings():
                simplefilter("error", GetPassWarning)
                entered_key = getpass("llama.cpp API key (Enter to skip): ")
        except (EOFError, GetPassWarning):
            entered_key = ""
        if not entered_key:
            raise
        opener = llama_opener(entered_key)
        url, models = find_server(opener, (error.auth_url,), timeout)
        api_key = entered_key
    return url, models, opener, api_key


def is_wsl():
    return "microsoft" in os.uname().release.lower() or bool(os.environ.get("WSL_DISTRO_NAME"))


def windows_test_command(base_url):
    url = (base_url + "/models").replace("'", "''")
    return f"curl.exe -i '{url}'"


def connection_help(urls):
    if not is_wsl():
        return "Check that llama.cpp is running and listening at the configured address and port."
    mode = ""
    wslinfo = shutil.which("wslinfo")
    if wslinfo:
        try:
            result = subprocess.run(
                [wslinfo, "--networking-mode"], capture_output=True, text=True,
                errors="replace", timeout=1, check=True,
            )
            mode = result.stdout.strip().lower()
        except (OSError, subprocess.SubprocessError):
            pass
    windows_test = (
        "Run the command for your server port in Windows PowerShell.\n\n"
        + "\n".join(windows_test_command(url) for url in urls)
    )
    if mode == "mirrored":
        return f"WSL mirrored networking is active. Use the same IPv4 loopback URL in WSL.\n{windows_test}"
    if mode in {"nat", "virtioproxy"}:
        return (
            f"WSL networking mode is {mode}. "
            "For Windows localhost access from WSL2, set networkingMode=mirrored under [wsl2] "
            f"in %USERPROFILE%\\.wslconfig and restart WSL.\n{windows_test}"
        )
    return f"WSL detected. In mirrored mode, use the same IPv4 loopback URL.\n{windows_test}"


def copy_command(command):
    backends = []
    if is_wsl():
        backends.append(("clip.exe",))
    if os.environ.get("WAYLAND_DISPLAY"):
        backends.append(("wl-copy",))
    if os.environ.get("DISPLAY"):
        backends.extend([("xclip", "-selection", "clipboard"), ("xsel", "--clipboard", "--input")])
    for program, *arguments in backends:
        executable = shutil.which(program)
        if executable:
            try:
                subprocess.run(
                    [executable, *arguments], input=command, text=True, check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2,
                )
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def connect_or_configure(opener, urls, timeout, path, name, api_key):
    replacement_url = None
    while True:
        try:
            url, models, opener, api_key = discover_server(opener, urls, timeout, api_key)
            break
        except DiscoveryError as error:
            print(error, file=sys.stderr)
            if error.setup_command:
                if sys.stdin.isatty():
                    choices = {"c": error.setup_command}
                    prompt = "Copy setup command? [c/Enter]: "
                    if error.windows_command:
                        choices["w"] = error.windows_command
                        prompt = "Copy a command? [c setup/w PowerShell/Enter skip]: "
                    command = choices.get(input(prompt).strip().lower())
                    if command:
                        message = "Copied command." if copy_command(command) else (
                            "Could not access the clipboard. Select and copy the command above."
                        )
                        print(message, file=sys.stderr)
                return None, {}, opener, api_key
            print(connection_help(urls), file=sys.stderr)
            if api_key:
                return None, {}, opener, api_key
            if not sys.stdin.isatty() or input("Set a llama.cpp URL? [y/N]: ").strip().lower() not in ("y", "yes"):
                print("Use codex-local --setup URL to save its address.", file=sys.stderr)
                return None, {}, opener, api_key
        while True:
            choice = input("llama.cpp URL (Enter to skip): ").strip()
            if not choice:
                return None, {}, opener, api_key
            try:
                replacement_url = normalize_url(choice)
                urls = (replacement_url,)
                break
            except ValueError as error:
                print(error, file=sys.stderr)
    if replacement_url is not None:
        try:
            save_server(path, name, url)
        except (OSError, ValueError, RuntimeError) as error:
            print(f"Could not save the address. Using {url} for this launch. {error}", file=sys.stderr)
        else:
            print(f"Saved {url} to launcher profile {name!r}.")
            if os.environ.get("LLAMA_BASE_URL"):
                print("Unset LLAMA_BASE_URL to use the saved address on your next launch.", file=sys.stderr)
    return url, models, opener, api_key


def save_server(path, profile, url):
    with update_config(path) as data:
        profile_settings(data, profile)["llama_base_url"] = url


def save_last_model(path, profile, model):
    with update_config(path) as data:
        profile_settings(data, profile)["last_model"] = model


def last_saved_model(data, profile):
    try:
        model = profile_settings(data, profile).get("last_model")
    except ValueError:
        return None
    return model if isinstance(model, str) and valid_model_id(model) else None


class RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Redirect refused. Use the final API URL.", headers, fp)


def llama_opener(api_key):
    opener = build_opener(ProxyHandler({}), RejectRedirects())
    if api_key:
        if any(not 33 <= ord(character) <= 126 for character in api_key):
            raise ValueError(f"{LLAMA_KEY_ENV} must contain printable ASCII characters without spaces.")
        opener.addheaders.append(("Authorization", f"Bearer {api_key}"))
    return opener


def request_json(opener, url, *, payload=None, timeout=15):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    request = Request(url, data=body, headers=headers)
    deadline = monotonic() + timeout
    try:
        with opener.open(request, timeout=timeout) as response:
            if response.length is not None and response.length > MAX_RESPONSE_BYTES:
                raise RuntimeError("HTTP response exceeds 8 MiB.")
            data = bytearray()
            while len(data) <= MAX_RESPONSE_BYTES:
                if monotonic() >= deadline:
                    raise TimeoutError(f"HTTP response timed out after {timeout:g}s.")
                chunk = response.read1(min(65536, MAX_RESPONSE_BYTES + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            if len(data) > MAX_RESPONSE_BYTES:
                raise RuntimeError("HTTP response exceeds 8 MiB.")
            if response.length not in (None, 0):
                raise RuntimeError("llama.cpp ended the HTTP response early.")
    except HTTPError as error:
        with error:
            if 300 <= error.code < 400:
                raise RuntimeError(f"HTTP {error.code}: Use the final API URL.") from error
            if error.code == 401:
                raise AuthenticationError("HTTP 401: The server rejected authentication.") from error
            try:
                details = object_fields(json.loads(error.read1(4096)))
            except (OSError, HTTPException, ValueError, RecursionError):
                details = {}
        message = str(object_fields(details.get("error")).get("message") or error.reason)
        for header, value in getattr(opener, "addheaders", ()):
            if header == "Authorization" and value.startswith("Bearer "):
                message = message.replace(value[7:], "[redacted]")
        raise RuntimeError(f"HTTP {error.code}: {terminal_text(message)}") from error
    except HTTPException as error:
        raise RuntimeError(f"Invalid HTTP response: {terminal_text(error)}") from error
    try:
        result = json.loads(data)
    except (ValueError, RecursionError) as error:
        raise RuntimeError(f"Invalid JSON from llama.cpp: {error}") from error
    if not isinstance(result, dict):
        raise RuntimeError("llama.cpp returned an unexpected JSON response.")
    return result


def server_models(opener, base_url, *, timeout):
    entries = request_json(opener, base_url + "/models", timeout=timeout).get("data")
    if not isinstance(entries, list):
        raise RuntimeError("llama.cpp did not return a model list.")
    models = {
        entry["id"]: entry for entry in entries
        if isinstance(entry, dict) and valid_model_id(entry.get("id"))
    }
    if not models:
        raise RuntimeError("llama.cpp returned no models.")
    return models


def ollama_models(opener, base_url, *, timeout):
    entries = request_json(opener, base_url + "/api/tags", timeout=timeout).get("models")
    if not isinstance(entries, list):
        raise RuntimeError("Ollama did not return a model list.")
    models = {
        entry["name"]: entry for entry in entries
        if isinstance(entry, dict) and valid_model_id(entry.get("name"))
    }
    if not models:
        raise RuntimeError("Ollama returned no models.")
    return models


def check_ollama(timeout, base_url="http://127.0.0.1:11434"):
    opener = build_opener(ProxyHandler({}))
    try:
        with opener.open(Request(f"{base_url}/api/version"), timeout=timeout) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("HTTP response exceeds 8 MiB.")
        version = object_fields(json.loads(data)).get("version")
    except (OSError, ValueError, HTTPException) as error:
        raise RuntimeError(
            f"Could not reach Ollama at {base_url}. Start it with 'ollama serve'. "
            "Codex requires Ollama 0.13.4 or newer and pulls missing models automatically."
        ) from error
    parts = tuple(int(number) for number in re.findall(r"\d+", str(version))[:3])
    if parts and parts < (0, 13, 4):
        found = ".".join(str(number) for number in parts)
        raise RuntimeError(
            f"Ollama {found} is too old. Codex requires Ollama 0.13.4 or newer. "
            "Upgrade Ollama and try again."
        )


def model_status(entry):
    status = object_fields(entry.get("status"))
    if status.get("failed") is True:
        return "load failed"
    value = status.get("value")
    if not isinstance(value, str):
        return ""
    return {
        "loaded": "in memory",
        "loading": "loading",
        "sleeping": "sleeping",
        "downloading": "downloading",
        "incomplete": "download incomplete",
    }.get(value, "")


def cuda_placement(entry):
    memory = object_fields(entry.get("memory"))
    devices = object_fields(memory.get("effective")).get("devices")
    if not isinstance(devices, list) or not devices:
        return None
    return [
        device["name"] for device in devices
        if isinstance(device, dict)
        and device.get("kind") == "device"
        and re.fullmatch(r"CUDA\d+", str(device.get("name", "")), re.IGNORECASE)
        and type(device.get("model")) is int
        and device["model"] > 0
    ]


def check_local_model(opener, base_url, model, config, *, require_cuda):
    try:
        with loading(f"Testing {model}. The server may need to load it into memory…"):
            response = start_request(
                request_json,
                opener, base_url + "/responses", timeout=config["inference_timeout_seconds"],
                payload={"model": model, "input": "Reply with OK.", "max_output_tokens": 16},
            )()
        if response.get("error") or response.get("status") not in ("completed", "incomplete"):
            raise RuntimeError("The server did not return a successful Responses API result.")
        if not isinstance(response.get("output"), list):
            raise RuntimeError("The server did not return Responses API output.")
    except (OSError, ValueError, RuntimeError) as error:
        build = ""
        try:
            props = start_request(
                request_json, opener, base_url.removesuffix("/v1") + "/props",
                timeout=min(3, config["discovery_timeout_seconds"]),
            )()
            build = terminal_text(props.get("build_info") or "")
        except (OSError, ValueError, RuntimeError):
            pass
        build_label = f" ({build})" if build else ""
        hint = " Check the llama.cpp server log for the load error."
        model_key = re.sub(r"[^a-z0-9]", "", model.lower())
        if "qwen4" in model_key:
            hint += " If it reports an unsupported architecture, update to a CUDA build with Qwen4 support (llama.cpp PR #33626)."
        raise RuntimeError(
            f"{terminal_text(model)} failed the llama.cpp{build_label} inference check. "
            f"{terminal_text(error)}.{hint}"
        ) from error

    if not require_cuda:
        print("Model responded.", flush=True)
        return

    try:
        refreshed = start_request(
            server_models, opener, base_url, timeout=config["discovery_timeout_seconds"],
        )()
        devices = cuda_placement(refreshed.get(model, {}))
    except (OSError, ValueError, RuntimeError):
        devices = None
    if devices:
        print(f"Model responded. CUDA weight placement verified on {', '.join(devices)}.", flush=True)
        return
    if devices is None:
        message = ("Model responded, but llama.cpp did not report effective device memory. "
                   "A supported router can expose it with --models-memory-margin set to a positive value.")
    else:
        message = ("Model responded, but llama.cpp reported no model weights on CUDA. "
                   "Check the CUDA build, device selection, and GPU layer settings.")
    raise RuntimeError(message + " Use --allow-without-cuda to continue without CUDA verification.")


def cached_models(path):
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return {}
    if not isinstance(document, dict) or not isinstance(document.get("models"), list):
        return {}
    return {
        entry["slug"]: (entry["display_name"] if isinstance(entry.get("display_name"), str)
                        and entry["display_name"] else entry["slug"])
        for entry in document["models"]
        if isinstance(entry, dict)
        and valid_model_id(entry.get("slug"))
        and entry.get("visibility") == "list"
    }


def write_json(path, data, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(data, temporary, indent=2)
            temporary.write("\n")
            temporary.close()
            if replace:
                temporary_path.replace(path)
            else:
                try:
                    os.link(temporary_path, path)
                except FileExistsError:
                    pass
        finally:
            temporary_path.unlink(missing_ok=True)


MODEL_FACTS_URL = "https://openrouter.ai/api/v1/models"


def model_facts(codex_home, *, timeout=15):
    """Return {slug: {"in": usd_per_token, "out": usd_per_token, "iq": int|None}} for OpenAI models.

    Pricing and the Artificial Analysis intelligence index come from OpenRouter's public
    model list. The result is cached for one day; a failed refresh falls back to the
    stale cache so the listings keep working offline.
    """
    path = codex_home / "codex-local" / "model-facts.json"
    today = date.today().isoformat()
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        cached = None
    if not isinstance(cached, dict) or not isinstance(cached.get("facts"), dict):
        cached = None
    if cached and cached.get("fetched_at") == today:
        return cached["facts"]
    try:
        entries = request_json(build_opener(), MODEL_FACTS_URL, timeout=timeout).get("data")
        if not isinstance(entries, list):
            raise RuntimeError("OpenRouter returned no model list.")
        facts = {}
        for entry in entries:
            if not isinstance(entry, dict) or not entry.get("id", "").startswith("openai/"):
                continue
            slug = entry["id"][len("openai/"):]
            if ":batch" in slug or ":free" in slug or ":extended" in slug:
                continue
            pricing = entry.get("pricing") or {}
            benchmarks = (entry.get("benchmarks") or {}).get("artificial_analysis") or {}

            def price(field):
                value = pricing.get(field)
                return float(value) if isinstance(value, str) or isinstance(value, (int, float)) else None

            facts[slug] = {"in": price("prompt"), "out": price("completion"), "iq": benchmarks.get("intelligence_index")}
        write_json(path, {"fetched_at": today, "facts": facts})
        return facts
    except (OSError, HTTPException, ValueError, RuntimeError, RecursionError) as error:
        if cached:
            return cached["facts"]
        print(f"codex-local: Could not load model pricing and IQ data. {error}", file=sys.stderr)
        return {}


def facts_label(facts):
    if not isinstance(facts, dict):
        return ""
    label = ""
    if facts.get("in") is not None and facts.get("out") is not None:
        label = f" ${facts['in'] * 1_000_000:.4g}/${facts['out'] * 1_000_000:.4g} per 1M"
    if isinstance(facts.get("iq"), (int, float)):
        label += f" \u00b7 IQ {facts['iq']:g}"
    return label



def catalog_file(codex_home, models):
    catalog = local_catalog(models)
    digest = sha256(json.dumps(catalog, separators=(",", ":")).encode("ascii")).hexdigest()
    path = codex_home / "codex-local" / f"models-{digest}.json"
    if not path.is_file():
        write_json(path, catalog, replace=False)
    return path


def list_models(base_url, local_models, model_entries, openai_models, ollama_instances=(), facts=None, *, machine_readable):
    models = [
        {"provider": "local", "id": model, "name": name, "status": model_status(model_entries[model])}
        for model, name in local_models.items()
    ]
    models.extend(
        {"provider": "ollama", "id": model, "name": model, "base_url": host}
        for host, entries in ollama_instances
        for model in entries
    )
    models.append({"provider": "openai", "id": None, "name": "Account default"})
    models.extend(
        {"provider": "openai", "id": model, "name": name,
         **({"facts": (facts or {}).get(model)} if facts else {})}
        for model, name in openai_models.items()
    )
    if machine_readable:
        print(json.dumps({"llama_base_url": base_url, "models": models}, indent=2))
        return
    for entry in models:
        model = "Account default" if entry["id"] is None else entry["id"]
        status = entry.get("status")
        host = entry.get("base_url")
        detail = ""
        if status:
            detail += f" [{status}]"
        if host:
            detail += f" ({host})"
        detail += facts_label(entry.get("facts"))
        print(f"{entry['provider']}\t{model}" + detail)


def choose_model(base_url, local_models, model_entries, openai_models, configure=None, default_model=None,
                 ollama_instances=(), facts=None):
    choices = []

    def show_menu():
        print("Choose a Codex model:")
        if local_models:
            print(f"Local llama.cpp ({base_url})")
            for model, name in local_models.items():
                choices.append(("local", model, base_url))
                status = model_status(model_entries[model])
                marker = f" [{status}]" if status else ""
                if model == default_model:
                    marker += " (last used)"
                print(f"  {len(choices)}. {name}{marker}")

        for host, entries in ollama_instances:
            print(f"Ollama ({host})")
            for model in entries:
                choices.append(("ollama", model, host))
                marker = " (last used)" if model == default_model else ""
                print(f"  {len(choices)}. {model}{marker}")

        print("OpenAI")
        choices.append(("openai", None, None))
        print(f"  {len(choices)}. Account default")
        for model, name in openai_models.items():
            choices.append(("openai", model, None))
            print(f"  {len(choices)}. {terminal_text(name)}{facts_label((facts or {}).get(model))}")

    show_menu()
    while True:
        answer = input("Model [1, c settings, q to quit]: ").strip()
        if answer.lower() == "q":
            return None
        if answer.lower() in ("c", "configure"):
            if configure is None:
                print("Configuration is not available here.", file=sys.stderr)
                continue
            configure()
            choices.clear()
            show_menu()
            continue
        try:
            if answer:
                selection = int(answer)
            else:
                selection = 1
                for position, choice in enumerate(choices, start=1):
                    if choice[1] == default_model and choice[0] in ("local", "ollama"):
                        selection = position
                        break
            if 1 <= selection <= len(choices):
                return choices[selection - 1]
        except ValueError:
            pass
        message = f"Enter a model number between 1 and {len(choices)}."
        if not sys.stdin.isatty():
            raise ValueError(message)
        print(message, file=sys.stderr)


def prepare_local_launch(opener, base_url, model, config, codex_home, models, *, require_cuda, authenticated):
    if codex_home.is_relative_to("/mnt"):
        raise RuntimeError("Unset CODEX_HOME in WSL to keep the Windows app settings separate.")
    check_local_model(opener, base_url, model, config, require_cuda=require_cuda)
    return local_arguments(catalog_file(codex_home, models), base_url, model, authenticated=authenticated)


COMPLETION_FLAGS = (
    "--allow-without-cuda", "--openai", "--oss", "--local", "--list-models", "--setup",
    "--check", "--check-model", "--profiles", "--profile-config", "--use-profile",
    "--configure", "--reset", "--doctor", "--completions", "--launcher-profile",
    "--version", "--help",
)


def profile_names(data):
    profiles = data.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("The launcher config's profiles value must be a JSON object.")
    return ["default", *sorted(profiles.keys() - {"default"})]


def run_doctor(path, data, profile):
    problems = []

    def line(status, label, detail=""):
        print(f"  {status:<4} {label}: {detail}" if detail else f"  {status:<4} {label}")

    print(f"codex-local {LAUNCHER_VERSION} diagnostics")
    line("ok", "python", f"{sys.version.split()[0]} (3.9 or later required)")

    try:
        command = codex_command()
    except RuntimeError as error:
        line("FAIL", "codex", str(error))
        problems.append("codex")
    else:
        detail = "version unknown"
        try:
            result = subprocess.run([command, "--version"], capture_output=True, timeout=10, text=True)
            first = ((result.stdout or "") + (result.stderr or "")).strip().splitlines()
            if first:
                detail = first[0].strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
        line("ok", "codex", f"{command} ({detail})")

    if path.exists():
        line("ok", "config", str(path))
    else:
        line("ok", "config", f"{path} not created yet; using defaults")

    try:
        config = effective_config(data, profile)
    except ValueError as error:
        line("FAIL", "profile", f"{profile!r}: {error}")
        problems.append(f"profile {profile!r}")
        config = dict(DEFAULT_CONFIG)
    else:
        line("ok", "profile", profile)

    timeout = config["discovery_timeout_seconds"]
    configured = os.environ.get("LLAMA_BASE_URL") or config["llama_base_url"]
    if configured:
        urls = (configured,)
    elif config.get("llama_hosts"):
        urls = tuple(config["llama_hosts"])
    else:
        urls = LOOPBACK_URLS
    opener = llama_opener(os.environ.get(LLAMA_KEY_ENV))
    found = False
    for url in urls:
        try:
            base = normalize_url(url)
            models = server_models(opener, base, timeout=timeout)
        except (ValueError, OSError, HTTPException, RuntimeError):
            continue
        found = True
        line("ok", "llama.cpp", f"{base} serves {len(models)} models")
    if not found:
        line("warn", "llama.cpp", f"no server found at {', '.join(map(str, urls))}; run --setup or start llama.cpp")

    for host in config.get("ollama_hosts") or ["http://127.0.0.1:11434"]:
        try:
            check_ollama(timeout, host)
        except RuntimeError as error:
            line("warn", "ollama", str(error).splitlines()[0])
        else:
            line("ok", "ollama", host)

    if os.environ.get(LLAMA_KEY_ENV):
        line("ok", "env", f"{LLAMA_KEY_ENV} is set")
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home and codex_home.startswith("/mnt/") and is_wsl():
        line("warn", "env", "CODEX_HOME points at a Windows mount; prefer a Linux path")

    if problems:
        print(f"\n{len(problems)} problem(s) found: {', '.join(problems)}.")
        return 1
    print("\nAll required components are healthy.")
    return 0


def reset_profile(path, name, *, assume_yes):
    if name != "default" and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Use a profile name containing letters, digits, dots, hyphens, or underscores.")
    with update_config(path) as current:
        known = known_settings()
        if name == "default":
            settings = current
        else:
            profiles = current.get("profiles")
            if not isinstance(profiles, dict):
                raise ValueError("The launcher config's profiles value must be a JSON object.")
            if name not in profiles:
                raise ValueError(f"Launcher profile {name!r} does not exist. Use --profiles to list them.")
            settings = profiles[name]
            if not isinstance(settings, dict):
                raise ValueError(f"Settings for {name!r} must be a JSON object.")
        overrides = sorted(key for key in settings if key in known)
        if not overrides:
            print(f"Launcher profile {name!r} has no overrides; nothing to reset.")
            return
        if not assume_yes:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                raise ValueError("Resetting needs confirmation. Rerun with --yes in scripts.")
            answer = input(f"Reset {len(overrides)} settings in profile {name!r}? [y/N] ").strip().lower()
            if answer not in ("y", "yes"):
                print("Cancelled.")
                return
        for key in overrides:
            settings.pop(key, None)
        if name != "default" and not settings:
            current["profiles"].pop(name, None)
    print(f"Reset launcher profile {name!r} ({', '.join(overrides)}). Settings return to their defaults.")


def print_completions(shell, data):
    names = profile_names(data)
    quoted = " ".join(shlex.quote(name) for name in names)
    flags = " ".join(COMPLETION_FLAGS)
    if shell == "bash":
        print(f"""# codex-local bash completions. Add to ~/.bashrc:
#   eval "$(codex-local --completions bash)"
_codex_local_complete() {{
    local cur word
    COMPREPLY=()
    cur="${{COMP_WORDS[COMP_CWORD]}}"
    for ((word=1; word<COMP_CWORD; word++)); do
        case "${{COMP_WORDS[word]}}" in
            --use-profile|--launcher-profile|--reset|--profile-config)
                COMPREPLY=( $(compgen -W '{quoted}' -- "$cur") )
                return 0
                ;;
        esac
    done
    if [[ $COMP_CWORD -eq 1 ]]; then
        COMPREPLY=( $(compgen -W '{flags}' -- "$cur") )
    fi
    return 0
}}
complete -F _codex_local_complete codex-local""")
    elif shell == "zsh":
        print(f"""#compdef codex-local
# codex-local zsh completions. Add to ~/.zshrc:
#   eval "$(codex-local --completions zsh)"
_codex_local() {{
    local flags=({flags})
    local profiles=({quoted})
    if (( CURRENT == 2 )); then
        compadd -- $flags
    elif [[ ${{words[CURRENT-1]}} == (--use-profile|--launcher-profile|--reset|--profile-config) ]]; then
        compadd -- $profiles
    fi
}}
_codex_local "$@"
""")
    else:
        raise ValueError("Usage: codex-local --completions bash|zsh")


def show_help():
    print(
        "Usage: codex-local [--allow-without-cuda] [CODEX_ARGS…]\n"
        "       codex-local --version\n"
        "       codex-local --openai [CODEX_ARGS…]\n"
        "       codex-local --oss [MODEL] [CODEX_ARGS…]\n"
        "       codex-local [--allow-without-cuda] --local MODEL [CODEX_ARGS…]\n"
        "       codex-local --list-models [--json]\n"
        "       codex-local --setup [URL|auto]\n"
        "       codex-local --check\n"
        "       codex-local [--allow-without-cuda] --check-model MODEL\n"
        "       codex-local --profiles\n"
        "       codex-local --profile-config NAME [setting=value …]\n"
        "       codex-local --use-profile NAME\n"
        "       codex-local --configure\n"
        "       codex-local --doctor\n"
        "       codex-local --reset [NAME] [--yes]\n"
        "       codex-local --completions bash|zsh\n"
        "       codex-local --launcher-profile NAME [LAUNCHER_ARGS…]\n\n"
        "Start CODEX_ARGS with -- to bypass launcher option handling in menu and --local mode.\n"
        "Use --configure to set common, model, server, and advanced settings interactively for the\n"
        "active profile.\n"
        "--oss runs Codex against a local Ollama or LM Studio server. Set the oss_provider setting\n"
        "or pass --local-provider ollama|lmstudio in CODEX_ARGS to pick the backend; Codex pulls\n"
        "missing models automatically. Set ollama_hosts to a comma-separated list of Ollama URLs\n"
        "to run --oss against a remote or secondary instance; you choose which one at launch.\n"
        "Set llama_hosts to a comma-separated list of llama.cpp URLs to run against several\n"
        "llama.cpp servers when llama_base_url is not set; you choose which one at launch.\n"
        "When ollama_hosts is set, the model menu also lists the models from each reachable\n"
        "Ollama server; choosing one runs Codex with --oss against that server.\n"
        "In the model menu, press c to configure settings. codex-local remembers the last local\n"
        "or Ollama model you selected and marks it as the default in the menu.\n"
        "--doctor checks Python, the Codex CLI, the config, the active profile, every configured\n"
        "llama.cpp server, and every configured Ollama host. --reset clears a profile's overrides\n"
        "back to defaults.\n"
        "--completions prints a shell completion script; load it with eval.\n"
        f"Launcher settings: {config_path()}"
    )


def main(extra):
    profile = None
    if extra[:1] == ["--launcher-profile"]:
        if len(extra) < 2:
            raise ValueError("Usage: codex-local --launcher-profile NAME [LAUNCHER_ARGS…]")
        profile, extra = extra[1], extra[2:]
    if extra[:1] in (["--help"], ["-h"]):
        show_help()
        return
    if extra[:1] == ["--version"]:
        if len(extra) != 1:
            raise ValueError("Usage: codex-local --version")
        print(f"codex-local {LAUNCHER_VERSION}")
        return
    path = config_path()
    data = read_config(path)
    if profile is None:
        profile = data.get("active_profile", "default")
    if extra == ["--profiles"]:
        profiles = data.get("profiles", {})
        if not isinstance(profiles, dict):
            raise ValueError("The launcher config's profiles value must be a JSON object.")
        for name in ["default", *sorted(profiles.keys() - {"default"})]:
            print(f"{terminal_text(name)}{' (active)' if name == profile else ''}")
        return
    if extra[:1] == ["--profile-config"] and len(extra) >= 2:
        name, assignments = extra[1], extra[2:]
        if assignments:
            with update_config(path) as current:
                effective = edit_profile(current, name, assignments)
        else:
            effective = edit_profile(data, name, assignments)
        print(json.dumps(effective, indent=2))
        if assignments:
            print(f"Saved launcher profile {name!r} to {path}.")
        return
    if extra[:1] == ["--use-profile"] and len(extra) == 2:
        with update_config(path) as current:
            effective_config(current, extra[1])
            current["active_profile"] = extra[1]
        print(f"Active launcher profile is now {extra[1]!r}.")
        return
    if extra[:1] == ["--configure"]:
        if len(extra) != 1:
            raise ValueError("Usage: codex-local --configure")
        configure_settings(path, profile)
        return
    if extra[:1] == ["--doctor"]:
        if len(extra) != 1:
            raise ValueError("Usage: codex-local --doctor")
        return run_doctor(path, data, profile)
    if extra[:1] == ["--reset"]:
        args = [arg for arg in extra[1:] if arg != "--yes"]
        assume_yes = len(args) != len(extra) - 1
        if len(args) > 1:
            raise ValueError("Usage: codex-local --reset [NAME] [--yes]")
        reset_profile(path, args[0] if args else profile, assume_yes=assume_yes)
        return
    if extra[:1] == ["--completions"]:
        if len(extra) != 2:
            raise ValueError("Usage: codex-local --completions bash|zsh")
        print_completions(extra[1], data)
        return
    if extra[:1] in (
        ["--profiles"], ["--profile-config"], ["--use-profile"], ["--configure"],
        ["--doctor"], ["--reset"], ["--completions"],
    ):
        raise ValueError("Invalid profile arguments. Use codex-local --help.")

    allow_without_cuda = extra[:1] == ["--allow-without-cuda"]
    if allow_without_cuda:
        extra = extra[1:]
    openai_only = extra[:1] == ["--openai"]
    config = effective_config(data, profile, local=not openai_only)
    sandbox_args = sandbox_arguments(config)
    setting_args = setting_arguments(config)
    if extra[:1] == ["--oss"]:
        extra = extra[1:]
        oss_model = None
        if extra and not extra[0].startswith("-") and valid_model_id(extra[0]):
            oss_model, extra = extra[0], extra[1:]
        if extra[:1] == ["--"]:
            extra = extra[1:]
        command = codex_command()
        provider = config.get("oss_provider")
        hosts = config.get("ollama_hosts") or ["http://127.0.0.1:11434"]
        if provider is None and config.get("ollama_hosts"):
            provider = "ollama"
        base_url = hosts[0]
        if provider == "ollama" and len(hosts) > 1:
            if sys.stdin.isatty() and sys.stdout.isatty():
                print("Ollama instances:")
                for index, host in enumerate(hosts, start=1):
                    print(f"  {index}. {host}")
                while True:
                    answer = input(f"Choose instance [1-{len(hosts)}]: ").strip()
                    if answer.isdigit() and 1 <= int(answer) <= len(hosts):
                        base_url = hosts[int(answer) - 1]
                        break
                    print(f"Enter a number from 1 to {len(hosts)}.")
            else:
                print(f"Multiple Ollama instances configured; using {base_url}.", file=sys.stderr)
        if provider == "ollama":
            timeout = config["discovery_timeout_seconds"]
            others = [host for host in hosts if host != base_url]
            while True:
                try:
                    check_ollama(timeout, base_url)
                    break
                except RuntimeError as error:
                    if not others:
                        raise
                    if sys.stdin.isatty() and sys.stdout.isatty():
                        print(error, file=sys.stderr)
                        answer = input(f"Try {others[0]} instead? [Y/n] ").strip().lower()
                        if answer not in ("", "y", "yes"):
                            raise
                    else:
                        print(f"{base_url} is unavailable; trying {others[0]}.", file=sys.stderr)
                    base_url = others.pop(0)
            os.environ["CODEX_OSS_BASE_URL"] = base_url + "/v1"
        arguments = [*sandbox_args, *setting_args, "--oss"]
        if provider:
            arguments.extend(["--local-provider", provider])
        if oss_model:
            arguments.extend(["--model", oss_model])
        sys.stdout.flush()
        sys.stderr.flush()
        return os.execv(command, [command, *arguments, *extra])
    openai_args = [*sandbox_args, *setting_args, "-c", 'model_provider="openai"']
    if openai_only:
        command = codex_command()
        return os.execv(command, [command, *openai_args, *extra[1:]])
    api_key = os.environ.get(LLAMA_KEY_ENV)
    explicit_url_hint = f"Set LLAMA_BASE_URL or run --setup URL to select the endpoint for {LLAMA_KEY_ENV}."
    if extra[:1] == ["--setup"]:
        if len(extra) > 2:
            raise ValueError("Usage: codex-local --setup [URL|auto]")
        current = config["llama_base_url"] or "auto"
        choice = extra[1] if len(extra) == 2 else input(f"llama.cpp URL or auto [{current}]: ").strip() or current
        configured = None if choice == "auto" else normalize_url(choice)
        if api_key and configured is None:
            raise ValueError(explicit_url_hint)
        urls = (configured,) if configured else LOOPBACK_URLS
        try:
            url, models, _, api_key = discover_server(
                llama_opener(api_key), urls, config["discovery_timeout_seconds"], api_key,
            )
        except DiscoveryError as error:
            if error.setup_command:
                raise
            raise RuntimeError(f"{error}\n{connection_help(urls)}") from error
        save_server(path, profile, url if api_key else configured)
        print(f"Connected to {url}. Found {len(models)} models. Saved launcher settings to {path}.")
        if api_key and api_key != os.environ.get(LLAMA_KEY_ENV):
            print("Enter the key again when you launch Codex, or set LLAMA_API_KEY in your shell.")
        return

    mode = extra[0] if extra else None
    selected_local = None
    if mode in ("--local", "--check-model"):
        if len(extra) < 2 or not valid_model_id(extra[1]) or extra[1].startswith("-"):
            raise ValueError(f"Missing model ID for {mode}. Use --list-models.")
        selected_local, extra = extra[1], extra[2:]
        if mode == "--check-model" and extra:
            raise ValueError("Usage: codex-local --check-model MODEL")
    elif mode == "--list-models" and extra[1:] not in ([], ["--json"]):
        raise ValueError("Usage: codex-local --list-models [--json]")
    elif mode == "--check" and len(extra) != 1:
        raise ValueError("Usage: codex-local --check")

    inspect_only = mode in ("--check", "--check-model", "--list-models")
    if not inspect_only:
        command = codex_command()
    if extra[:1] == ["--"]:
        extra = extra[1:]

    timeout = config["discovery_timeout_seconds"]
    ollama_poll = None
    if config.get("ollama_hosts") and mode not in ("--local", "--check", "--check-model"):
        ollama_opener = build_opener(ProxyHandler({}))
        ollama_poll = [
            (host, start_request(ollama_models, ollama_opener, host, timeout=timeout))
            for host in config["ollama_hosts"]
        ]
    configured_url = os.environ.get("LLAMA_BASE_URL") or config["llama_base_url"]
    default_model = last_saved_model(data, profile)
    base_url, model_entries = None, {}
    opener = None
    llama_hosts = config.get("llama_hosts") or []
    try:
        if configured_url is not None:
            urls = (normalize_url(configured_url),)
        elif llama_hosts:
            urls = tuple(llama_hosts)
        else:
            urls = LOOPBACK_URLS
    except ValueError as error:
        if mode in ("--local", "--check", "--check-model"):
            raise ValueError(f"Invalid LLAMA_BASE_URL. {error}") from error
        print(f"Invalid LLAMA_BASE_URL. {error}", file=sys.stderr)
    else:
        if api_key and configured_url is None and not llama_hosts:
            if mode in ("--local", "--check-model", "--check"):
                raise ValueError(explicit_url_hint)
            print(explicit_url_hint, file=sys.stderr)
            urls = ()
        if (
            llama_hosts and configured_url is None and len(urls) > 1
            and sys.stdin.isatty() and sys.stdout.isatty()
        ):
            print("llama.cpp instances:")
            for index, host in enumerate(urls, start=1):
                print(f"  {index}. {host}")
            while True:
                answer = input(f"Choose instance [1-{len(urls)}] (default 1): ").strip()
                if not answer:
                    break
                if answer.isdigit() and 1 <= int(answer) <= len(urls):
                    chosen = urls[int(answer) - 1]
                    urls = (chosen, *(host for host in urls if host != chosen))
                    break
                print(f"Enter a number from 1 to {len(urls)}.")
        opener = llama_opener(api_key) if urls else None

    if opener is not None:
        if mode in ("--local", "--check-model", "--list-models"):
            try:
                base_url, model_entries, opener, api_key = discover_server(
                    opener, urls, timeout, api_key, prompt_for_key=mode != "--list-models",
                )
            except DiscoveryError as error:
                if mode != "--list-models":
                    if error.setup_command:
                        raise
                    raise RuntimeError(f"{error}\n{connection_help(urls)}") from error
                print(error, file=sys.stderr)
        else:
            base_url, model_entries, opener, api_key = connect_or_configure(
                opener, urls, timeout, path, profile, api_key,
            )
    ollama_instances = []
    if ollama_poll is not None:
        for host, finish in ollama_poll:
            try:
                ollama_instances.append((host, finish()))
            except (OSError, ValueError, RuntimeError):
                pass

    if mode == "--check":
        if base_url is None:
            return 1
        print(f"Connected to {base_url}. Found {len(model_entries)} models.")
        return
    if selected_local is not None and selected_local not in model_entries:
        raise ValueError(f"Model {selected_local!r} is unavailable at {base_url}. Use --list-models.")

    require_cuda = config["require_cuda"] and not allow_without_cuda
    if mode == "--check-model":
        check_local_model(opener, base_url, selected_local, config, require_cuda=require_cuda)
        return

    configured_home = os.environ.get("CODEX_HOME")
    codex_home = (Path(configured_home).expanduser() if configured_home else Path.home() / ".codex").resolve()
    preferred = {model: position for position, model in enumerate(LOCAL_NAMES)}
    ordered = sorted(model_entries, key=lambda model: (preferred.get(model, len(preferred)), model))
    local_models = {model: LOCAL_NAMES.get(model, model) for model in ordered}
    if selected_local is not None:
        provider = "local"
        arguments = sandbox_args + setting_args + prepare_local_launch(
            opener, base_url, selected_local, config, codex_home, local_models,
            require_cuda=require_cuda, authenticated=bool(api_key),
        )
    else:
        openai_models = cached_models(codex_home / "models_cache.json")
        facts = model_facts(codex_home)
        if mode == "--list-models":
            list_models(
                base_url, local_models, model_entries, openai_models, ollama_instances, facts,
                machine_readable=extra == ["--list-models", "--json"],
            )
            return
        while True:
            selection = choose_model(
                base_url, local_models, model_entries, openai_models,
                configure=lambda: configure_settings(path, profile),
                default_model=default_model,
                ollama_instances=ollama_instances,
                facts=facts,
            )
            if selection is None:
                return
            provider, model, host = selection
            if provider == "openai":
                arguments = openai_args if model is None else [*openai_args, "--model", model]
                break
            if provider == "ollama":
                os.environ["CODEX_OSS_BASE_URL"] = host + "/v1"
                arguments = [
                    *sandbox_args, *setting_args, "--oss",
                    "--local-provider", "ollama", "--model", model,
                ]
                break
            try:
                arguments = sandbox_args + setting_args + prepare_local_launch(
                    opener, base_url, model, config, codex_home, local_models,
                    require_cuda=require_cuda, authenticated=bool(api_key),
                )
                break
            except (OSError, ValueError, RuntimeError) as error:
                if not sys.stdin.isatty():
                    raise
                print(f"codex-local: {error}", file=sys.stderr)
    if provider in ("local", "ollama"):
        chosen_model = selected_local if selected_local is not None else model
        try:
            save_last_model(path, profile, chosen_model)
        except (OSError, ValueError):
            pass
    if provider == "local" and api_key:
        os.environ[LLAMA_KEY_ENV] = api_key
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(command, [command, *arguments, *extra])


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        sys.exit("codex-local requires Python 3.9 or later.")
    try:
        status = main(sys.argv[1:])
        sys.stdout.flush()
        sys.exit(status)
    except EOFError:
        sys.exit("codex-local: Input ended. Use --local MODEL or --openai for unattended launches.")
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        sys.exit(1)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"codex-local: {error}", file=sys.stderr)
        sys.exit(1)
