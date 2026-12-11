# codex-local

`codex-local` is a terminal launcher for the Codex CLI. The same startup menu offers models from a llama.cpp router, the Ollama servers listed in `ollama_hosts`, and OpenAI, and `--oss` runs Codex against a local Ollama or LM Studio server. It works from Linux or WSL with Python 3.9 or later and the Linux `codex` executable on `PATH`.

## Install

```sh
./install.sh
```

The installer checks for Python 3.9 or later and installs one executable, `~/.local/bin/codex-local`. It verifies the staged executable before replacing an existing installation. Add the directory to `PATH` if needed. Run `./install.sh /path/to/bin` to install elsewhere, and rerun it after updating the checkout. Older installs may leave an unused `codex-local.py` beside the new executable.

Run `./codex-local --version` to see the version in this checkout and `~/.local/bin/codex-local --version` to verify the default installation. The installer reports the old and new version on upgrade or downgrade and identifies same-version reinstalls. The Codex CLI has a separate version, available through `codex-local --openai --version`.

## Run

```sh
codex-local
codex-local --openai --model gpt-6.2-sol
codex-local --list-models --json
codex-local --local llama-3.1-8b
codex-local --setup http://127.0.0.1:8080
codex-local --check
codex-local --check-model llama-3.1-8b
codex-local --oss
codex-local --oss gpt-oss:20b
```

- The launcher shows progress while querying `GET /v1/models`. It remembers the last local or Ollama model you selected and marks it in the menu; pressing Enter picks that default. The menu shows the server's model status, including models in memory, and adds an Ollama section listing the models of every reachable `ollama_hosts` server, polled in parallel at startup; choosing an Ollama model runs Codex with `--oss` against that server. If discovery fails, the menu still offers the remaining sources. In an interactive terminal, the menu reopens after a failed local model check. Enter a model number, or type `q` to exit.
- OpenAI entries come from the Codex model cache when available. The **Account default** menu entry uses your normal Codex login. `--openai` opens the OpenAI provider directly. Use `codex login` if you need to sign in.
- `--list-models` prints model IDs, including the Ollama models with their host. Add `--json` for structured stdout with the selected endpoint and model entries. If the local endpoint is unavailable, diagnostics go to stderr and the result still includes the available Ollama and OpenAI entries. Use `--check` when endpoint availability should determine the exit status.
- `--local MODEL` selects a local model by ID without opening the menu. Additional arguments are forwarded to Codex. The launcher reads the OpenAI cache and stores generated catalogs under `${CODEX_HOME:-~/.codex}/codex-local`. Launches share a catalog when the model list matches and use separate files when the catalog differs. The default sandbox is workspace-write with command networking enabled where the effective permission policy permits it.
- `--oss [MODEL]` runs Codex against a local Ollama or LM Studio server using Codex's `--oss` flag. Choose the backend with the `oss_provider` setting (`ollama` or `lmstudio`, via `codex-local --configure` or `--profile-config`) or pass `--local-provider ollama|lmstudio` in CODEX_ARGS; leave it unset to let Codex pick. Ollama 0.13.4 or newer is required, and Codex pulls missing models automatically. The default model is `gpt-oss:20b`. Point the `ollama_hosts` setting at one or more Ollama servers; with several instances codex-local asks which one to use.

## Configure the connection

Launcher settings live in `~/.local/share/codex-local/config.json`. The launcher uses built-in defaults until you save settings. Set `CODEX_LOCAL_CONFIG` to choose another file.

```json
{
  "llama_base_url": null,
  "discovery_timeout_seconds": 3,
  "inference_timeout_seconds": 300
}
```

With `llama_base_url` set to `null`, discovery checks ports 8080 and 9931 on `127.0.0.1` concurrently and prefers port 8080 if it responds within the timeout. Run `codex-local --setup` to enter a server URL, or `codex-local --setup auto` to return to port discovery. Setup checks the endpoint before saving. `LLAMA_BASE_URL` overrides the saved setting for one invocation. Use the API URL that serves requests directly if your proxy issues redirects.

The `oss_provider` setting (`ollama` or `lmstudio`) selects the backend for `--oss`. Ollama serves on port 11434 and must be version 0.13.4 or newer; LM Studio serves on port 1234. Leave it unset to let Codex pick or ask, and Codex pulls missing models automatically.

The `ollama_hosts` setting lists Ollama servers for `--oss` as comma-separated URLs, for example `http://192.168.1.10:11434,http://127.0.0.1:11434`. Trailing `/v1` suffixes are removed automatically, and duplicates are rejected. In an interactive terminal codex-local shows the list and asks which instance to use; in scripts the first entry is used and a note goes to stderr. The launcher checks the chosen server before launching and passes its address to Codex through `CODEX_OSS_BASE_URL`. If the chosen server is unreachable, codex-local tries the remaining hosts in order; in an interactive terminal it asks before switching, and in scripts it prints a note to stderr and continues. The original error is reported only when no host responds. Setting `ollama_hosts` implies the `ollama` provider when `oss_provider` is unset. The model menu and `--list-models` also query every listed host in parallel for its models, so you can pick an Ollama model from the menu; unreachable hosts are skipped silently. Each profile can keep its own list, and the default is `http://127.0.0.1:11434`.

The `llama_hosts` setting lists llama.cpp servers as comma-separated URLs, for example `http://192.168.1.10:8080,http://127.0.0.1:8080`. Trailing `/v1` suffixes are kept or appended automatically, and duplicates are rejected. It applies when `llama_base_url` is not set and `LLAMA_BASE_URL` is unset. In an interactive terminal with several instances codex-local asks which one to use (the first entry is the default); the remaining hosts stay available as fallbacks. Each profile can keep its own list.

`codex-local --check` tests the model-list endpoint without loading a model or starting Codex. If discovery fails in an interactive terminal, the launcher offers to test a different URL. It saves the replacement to the selected launcher profile after a successful connection. Decline to continue to the OpenAI menu during normal launch.

### Server API keys

If llama.cpp returns HTTP 401 during model discovery in an interactive terminal, the launcher prompts for the API key with hidden input and retries the same endpoint. Press Enter to skip. The interactive launcher offers `c` to copy the setup command or `w` in WSL to copy the PowerShell command if discovery still fails. Windows clipboard support uses `clip.exe`.

For repeated launches from the same Bash shell, you can read the server's key into the environment and run setup with the port shown in the error.

```sh
read -rsp 'llama.cpp API key: ' LLAMA_API_KEY; printf '\n'; export LLAMA_API_KEY
```

```sh
codex-local --setup http://127.0.0.1:9931
```

The launcher saves only the URL. Set `LLAMA_API_KEY` for scripts or to reuse the key across launches. You can also set `LLAMA_BASE_URL` to select the endpoint for one invocation. `--list-models` runs without prompting.

## Launcher profiles

```sh
codex-local --profiles
codex-local --profile-config windows llama_base_url=http://127.0.0.1:8080 require_cuda=true
codex-local --profile-config windows
codex-local --profile-config windows require_cuda=inherit
codex-local --launcher-profile windows --check
codex-local --use-profile windows
```

Profiles inherit settings from `default` and can override any launcher setting, including `llama_base_url`, `discovery_timeout_seconds`, `inference_timeout_seconds`, `require_cuda`, `sandbox_mode`, `network_access`, `oss_provider`, `ollama_hosts`, and `llama_hosts`. Set a key to `inherit` to remove its override. The defaults require verified CUDA placement and enable command networking in workspace-write sessions where permitted. `--launcher-profile NAME` selects a profile for one invocation. `--use-profile NAME` sets the default for future invocations. Codex's own `--profile` argument is forwarded separately.

## Diagnostics and maintenance

```sh
codex-local --doctor
codex-local --reset
codex-local --reset windows --yes
codex-local --completions bash
```

`--doctor` checks Python, the Codex CLI, the config file, the active profile, every configured llama.cpp server, and every configured Ollama host, then prints an `ok`, `warn`, or `FAIL` line for each. Unreachable servers are warnings; a missing Codex CLI or invalid profile is a failure.

`--reset [NAME]` clears a launcher profile's overrides back to defaults and removes the profile when it becomes empty. Without a name it resets the active profile. Interactive runs confirm first; pass `--yes` for scripts.

`--completions bash|zsh` prints a shell completion script that completes launcher flags and profile names. Load it by adding `eval "$(codex-local --completions bash)"` to `~/.bashrc` (or the zsh equivalent to `~/.zshrc`).

## Connect from WSL to Windows llama.cpp

First, test the running server in Windows PowerShell. Use the port configured in your llama.cpp app or server command.

```powershell
curl.exe --max-time 5 http://127.0.0.1:8080/v1/models
```

For WSL2 mirrored networking, add the setting below to `%USERPROFILE%\.wslconfig` if it is missing. After changing the file, save your WSL work, run `wsl --shutdown` in PowerShell, and reopen WSL. [Microsoft WSL networking guide](https://learn.microsoft.com/en-us/windows/wsl/networking#mirrored-mode-networking)

```ini
[wsl2]
networkingMode=mirrored
```

In WSL, verify the mode and set the same Windows loopback address.

```sh
wslinfo --networking-mode
codex-local --setup http://127.0.0.1:8080
```

## Local compatibility and CUDA

Selecting a local model sends a short test request to `/v1/responses`. Use `--check-model MODEL` to run the same check without launching Codex. The request can trigger the router to load the model. A failed request surfaces the server error and reports the llama.cpp build if available. Qwen4 requires a [build with Qwen4 support](https://github.com/ggml-org/llama.cpp/pull/33626).

The launcher checks for model weights on a CUDA device in the router's effective memory report. Use a CUDA-enabled llama.cpp build with GPU offload configured for the model. On supported routers, a positive `--models-memory-margin` enables [memory reporting and memory-based eviction](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#memory-based-unloading).

If your router cannot report CUDA placement or you intend to use CPU inference, put `--allow-without-cuda` before `--local` or `--check-model`, or use it by itself for the menu. The inference check still runs and skips the CUDA follow-up request.

## License

MIT — see [LICENSE](LICENSE).
