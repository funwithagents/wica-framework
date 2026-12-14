---
code:
  - src/wica/config.py
tests:
  - tests/test_config.py
---

# Config

**Status:** Implemented

## Purpose

A **framework config** is the plain data used to start WICA — or at least an Agent — regardless of whether a caller constructs it directly in Python, parses it from a dictionary embedded in larger application settings, or loads it from a dedicated JSON file. It holds the data needed to stand up an Agent against a provider: **provider**, **model**, **api key**, **system prompt**, and any extra **model params**. The object is the stable boundary; dictionary and JSON loaders are input adapters that add strict runtime validation and, when a source directory exists, locate a relative prompt path. This is the config-driven Agent construction described in [agent.md](agent.md), "Provider-agnostic model, from config".

## Settled

### Framework-level, not just agent-level

The config is a **top-level framework object** with an `agent` field, not a bare `AgentConfig`. Its dictionary/JSON representation therefore has an `agent` block at the root. The optional `thinker` block (below) is its first sibling; nesting from the start means later concerns (World seeding, Command wiring) can be added the same way without reshaping every existing representation. The top-level object is `WicaConfig`.

```json
{
  "agent": {
    "provider": "anthropic",
    "model": "claude-sonnet-5",
    "model_kwargs": { "temperature": 0.7 }
  }
}
```

| Field | Location | Required | Notes |
|---|---|---|---|
| `provider` | `agent` | **yes** | Selects the model backend. Most values pass straight through as LangChain's `model_provider` to `init_chat_model` (`anthropic`, `openai`, …; `gemini` and `mistral` under LangChain's own ids); `huggingface-hub` and `openai-chat-completions-compatible` take WICA's own construction path (see "Providers" below). An old provider name is renamed on read, with a deprecation warning (see "Provider names") |
| `model` | `agent` | **yes** | Model name passed to the provider (e.g. `gemini-3.8-flash` for `gemini`, `ministral-3b-latest` for `mistral`; for `huggingface-hub`, the Hub `repo_id`, e.g. `meta-llama/Llama-3.3-70B-Instruct`; for `openai-chat-completions-compatible`, whatever the server expects in the request's `model` field) |
| `base_url` | `agent` | **only for `openai-chat-completions-compatible`** | The server's base URL, `/v1` path included (e.g. `http://127.0.0.1:8080/v1`). **Required** with `openai-chat-completions-compatible`, and **rejected** with any other provider: a `base_url` silently ignored would send the requests to the vendor instead of the intended server (see "Providers") |
| `api_key_env` | `agent` | no (default: the provider's usual variable) | Name of the environment variable the key is read from at **Agent build** (see "API key"). A config never holds the key itself: `api_key` is refused |
| `model_kwargs` | `agent` | no (default `{}`) | Extra params forwarded to the provider's model constructor (e.g. `temperature`). With `openai-chat-completions-compatible`, a `base_url` key here is rejected: the address goes in the `base_url` field |
| `history_reactions` | `agent` | no (default `null` = unbounded) | Positive integer: how many past **reactions** the Agent always keeps in the prompt. History grows to twice this and is then cut back to it in one go (hysteresis keeps the cached prefix stable) — see [agent.md](agent.md), "History window". `null`/absent keeps history unbounded |
| `history_budget` | `agent` | no (default `null` = off) | Number in `(0, 1]`: the fraction of the model's context window the prompt should stay under. When a model call reports more input tokens than that, the Agent cuts the oldest reactions down to about half the budget — see [agent.md](agent.md), "History budget". Needs a known context window (below) |
| `context_window` | `agent` | no (default `null`) | Positive integer: the model's context window in tokens, for `history_budget`. When absent, the model's LangChain profile (`max_input_tokens`) supplies it; with `history_budget` set and neither known, Agent build fails with a `ConfigError`. Unused without `history_budget` |
| `model_timeout` | `agent` | no (default `10`) | Positive number of seconds: the deadline on **one whole model call**, the provider's own retries included. A call that exceeds it is abandoned and the reaction ends with the `model_timeout` outcome — see [agent.md](agent.md), "Model-call deadline". `null` removes the deadline (the call waits as long as the provider's client does). Independent of any transport timeout a provider takes through `model_kwargs` |
| `max_retries` | `agent` | no (default `1`) | Non-negative integer: how many times one reaction may call the model again after its **response guards** reject a response. The reaction makes at most `1 + max_retries` model calls, each under its own `model_timeout`; out of retries it ends with the `rejected` outcome — see [agent.md](agent.md), "Response guards". `0` keeps the guards but never retries: a rejected response ends the reaction at once |
| `stream_output` | `agent` | no (default `null`) | Boolean or `null`: whether an output is delivered while the response streams (`true`) or only once the whole response has passed the response guards (`false`, every response guarded, the first words waiting for the whole response); `null` for the output mode's default, streamed with the tag and held with the output Command as a tool call, where `true` is not supported yet (`set_output_command` raises) — see [agent.md](agent.md), "Output: tags in the model's text" |
| `max_next_steps` | `agent` | no (default `1`) | Non-negative integer or `null`: how many steps in a row the model's `<next>` note may wake, when its output ends, before something other than the Agent's own output triggers a step — see [agent.md](agent.md), "Continuing after an output". Past it the note is still shown at the next step, but the end of the output wakes nothing. `0` turns the mechanism off (the primer does not teach `<next>` and no output wakes a step); `null` removes the cap. Read only with an output Command: without one there is no output to wake a step |
| `hf_provider` | `agent` | no (default `"auto"`) | **Only** for `provider: "huggingface-hub"`: the Hub Inference **backend** provider (`auto`/`fireworks-ai`/`together`/…), forwarded to `HuggingFaceEndpoint(provider=…)`. Ignored by other providers (see "Providers") |

### The `thinker` block

An optional sibling of `agent` ([talker-thinker.md](talker-thinker.md), "Config"): a **`ThinkerConfig`**, which is every `AgentConfig` field plus two of its own, held as `WicaConfig.thinker` (`None` when the block is absent, and then nothing changes). It is read, validated and resolved like `agent` — its own provider, model, key variable (`MissingSecretError` labelled `"Thinker"`), errors at `/thinker/...`.

| Field | Default | Notes |
|---|---|---|
| `wake_on` | `"every_reaction"` | Which talker reactions wake the thinker: `"every_reaction"`, `"output"`, `"request"` ([talker-thinker.md](talker-thinker.md), "Waking it less often") |
| `request_timeout` | `30` | Positive number of seconds: how long an `ask_thinker` request may wait for the thinker's **first** answer, partial or final, before it fails. Once answered, a request stays open until its final answer or a cancellation, however long its task runs |
| `model_timeout` | `20` | As in `agent`, with a longer default: a big model reading a long context can exceed 10 s. Must stay under `request_timeout`: a block whose `request_timeout` is not greater than its `model_timeout` is refused with a `ConfigError` (a `null` `model_timeout` is exempt), so a request outlives at least one thinker step |
| `history_budget` | `0.6` | As in `agent`, on by default: the thinker runs after every talker reaction. Needs a known context window; `null` turns it off |

`stream_output` and `max_next_steps` are accepted and unused: the thinker has no output Command.

### Providers

WICA recognizes a small set of `provider` values, each backed by an optional integration package installed as an **extra** (packaging lives in [project.md](project.md)):

| `provider` | Extra → package |
|---|---|
| `anthropic` | `wica[anthropic]` → `langchain-anthropic` |
| `openai` | `wica[openai]` → `langchain-openai` |
| `huggingface-hub` | `wica[huggingface-hub]` → `langchain-huggingface` |
| `gemini` | `wica[gemini]` → `langchain-google-genai` |
| `mistral` | `wica[mistral]` → `langchain-mistralai` |
| `openai-chat-completions-compatible` | `wica[openai-compatible]` → `langchain-openai` |
| `fake` | none — built in (test-only) |

Core `wica` bundles **no** provider; selecting one whose extra isn't installed fails at Agent build with an `ImportError` naming the extra to install, never silently. Each provider is declared once as data in `config.py` — its title, kind, extra, the packages that extra provides, its default key variable and its own fields — and the loader, `build_chat_model` and the setup contract ([setup.md](setup.md)) all read that declaration; `import_provider(name)` tries the packages and raises the install hint. A provider WICA does not know (any other LangChain id) is accepted and passed through, with no extra and no default key variable.

**Provider names.** Provider values and extras follow one naming rule:

- **Hyphens:** a provider name is written with `-`, never `_`.
- **A hosted provider is named after what users call it** — `gemini`, `mistral` — not after a package id. `gemini` rather than `google`, which would be ambiguous with Vertex AI, a different LangChain provider.
- **A protocol provider is named `<origin>-<api>-compatible`,** after the API it implements: `openai-chat-completions-compatible`. "OpenAI-compatible" alone does not say which of OpenAI's APIs a server implements (Chat Completions, Responses, Realtime, Speech, Transcriptions); a later `openai-responses-compatible` would sit beside it.
- **One extra per protocol family, `openai-compatible`,** holding the dependencies of every OpenAI-protocol provider (today `langchain-openai`); the vendor extra `openai` stays separate. A module name names a behaviour and appears only in a config file; an extra names a set of dependencies and is typed on a command line, so it stays short.
- **Old names keep working.** A table of old → new names is applied when an `AgentConfig` is created, whichever way (directly or through a loader), and reading an old name logs a **deprecation warning** at WARNING on the `wica.config` logger naming the new one. The stored `provider` is the new name, so traces (`gen_ai.provider.name`) and benchmark rows read it whatever spelling the config used:

  | Old name | New name |
  |---|---|
  | `google_genai` | `gemini` |
  | `mistralai` | `mistral` |

  Extras get no alias: `wica[google-genai]` and `wica[mistralai]` are gone, replaced by `wica[gemini]` and `wica[mistral]` (extras are not config values, and a stale extra fails loudly at install). Kept benchmark results under `benchmarks/results/` keep the old names they were recorded with.

**`fake` is a testing provider**, not a real backend: it builds a deterministic, network-free, key-less scripted model (`FakeChatModel`) whose responses come from `model_kwargs` (`script`/`default`/`loop`/`delay_s`) rather than any API. it reads no key (`api_key_env` is accepted and ignored), and `model` is a free-text label. It exists to drive the Agent's whole loop deterministically in tests — see [fake-provider.md](fake-provider.md).

Four of these are ordinary LangChain providers — `anthropic`, `openai`, `gemini`, `mistral` — and they, like any other LangChain-supported value, are passed through as `model_provider` to `init_chat_model`, so switching between them is a pure config edit. `gemini` and `mistral` are passed under LangChain's own ids (`google_genai`, `mistralai`) — a fixed mapping in `build_chat_model`, not a construction branch (see [agent.md](agent.md), "Provider-agnostic model, from config"). `gemini` is Gemini through the **Gemini Developer API** (an AI Studio API key — not Vertex AI, whose Google Cloud credentials no config field expresses). The resolved `api_key` lands on the model's Google key field through `init_chat_model`'s generic kwarg; the key comes from `GEMINI_API_KEY` unless `api_key_env` names another variable. **Gemini models think by default** (a dynamic reasoning budget that adds latency to every reaction), so a reactive deployment should cap it through `model_kwargs` rather than through any dedicated field: `{"thinking_level": "low"}` for Gemini 3+ (thinking cannot be fully disabled there, and `gemini-3.8-flash` rejects the nominal `minimal` level, so `low` is its floor) — what the committed e2e and demo configs use — or `{"thinking_budget": 0}` on the older Gemini 2.5 models. The committed model is 3.8 Flash because the Gemini Developer API no longer serves 2.5 Flash to new accounts. **`mistral` is Mistral through La Plateforme** (a Mistral API key). The resolved `api_key` lands on the model's `mistral_api_key` field through `init_chat_model`'s generic kwarg; the key comes from `MISTRAL_API_KEY` unless `api_key_env` names another variable. Mistral's API only accepts nine-character alphanumeric tool-call ids: the integration keeps the ids Mistral itself issued and hashes any other (such as the Agent's uuid fallback) into a conforming one, so the Agent's native tool-call/tool-result history replays unchanged; it also translates the Agent's standard base64 `image` blocks into the `image_url` shape Mistral accepts. The committed configs name `ministral-3b-latest`: on a workspace without a paid tier the Small/Medium/Magistral families carry a **zero request quota** (every call is a 429 `Rate limit exceeded` with `x-ratelimit-limit-req-minute: 0`, while the key itself is valid and lists them), whereas the Ministral family is served with full quota, tool calling, vision and a 128k context (256k for 8B/14B); Ministral 3B's LangChain model profile reports a 128k `max_input_tokens` (so `history_budget` needs no `context_window`) and no reasoning output. A workspace with a paid tier can switch to `mistral-small-latest` (profile: 256k window, image inputs, reasoning output) by editing the config alone. The integration exposes no dedicated reasoning knob; a reasoning model would be capped through `model_kwargs` exactly as Gemini's `thinking_level` is — never a new config field. **`huggingface-hub` is WICA-specific:** it targets the Hugging Face Hub's serverless Inference Providers and the Agent constructs it on its own path rather than via `init_chat_model`. Config-wise that adds exactly one field — **`hf_provider`**, naming the Hub **backend** (`auto`/`fireworks-ai`/…). **No output cap unless configured:** `HuggingFaceEndpoint` defaults `max_new_tokens` to 512 and `ChatHuggingFace` copies it into every request, which cuts a reasoning model off before its tool call (the step ends empty — seen on `openai/gpt-oss-120b` asked for a story); so unless `model_kwargs` sets `max_new_tokens`, the request carries no cap and the backend's own limit applies, as with the other providers. A configured `max_new_tokens` is kept. *How* that model is built and *why* it bypasses `init_chat_model` (including how the resolved API key is forwarded) is an Agent concern — see [agent.md](agent.md), "Provider-agnostic model, from config".

**`openai-chat-completions-compatible` is any server that implements OpenAI's Chat Completions API** (`POST <base_url>/chat/completions`) — the route to a **local or self-hosted model**: `llama-server` (llama.cpp), `mlx_lm.server`, Ollama's `/v1`, LM Studio, vLLM, or a hosted gateway speaking the same API. WICA integrates no inference engine: the model runs in its own server process and WICA is its HTTP client, so cancellation is the one WICA already has (the task is cancelled, the async client closes the connection) and templating, tool-call parsing, token usage and prompt caching are the server's job. WICA sends no `tool_choice`, which several of these servers ignore: the model speaks through a tag in its text, not through a forced tool call ([agent.md](agent.md), "Output: tags in the model's text"). An in-process engine stays ruled out for the reason in [agent.md](agent.md) (a blocking generation cancellation cannot stop). It is WICA-specific like `huggingface-hub`, built on its own branch rather than through `init_chat_model`, and differs from the vendor `openai` in four ways:

- **`base_url` is a first-class field, required.** Missing, it is a `ConfigError`; with any other provider it is rejected (see the field table), as is `model_kwargs.base_url` with this one, so the address has exactly one home.
- **The key is optional.** Most local servers need none, yet the OpenAI client refuses to start without one; `api_key_env` has no default here, and with no variable named WICA sends a fixed placeholder. It **never** falls back to `OPENAI_API_KEY`: that variable holds a key for OpenAI, and sending it to an arbitrary server would leak it. A server that does check a key gets it through `api_key_env` as usual.
- **Usage is requested on streamed calls** (`stream_usage=True`), which the OpenAI client turns off whenever a `base_url` is set; the Agent streams every call ([agent.md](agent.md), "Streaming the model call"), so without it the token accounting (`history_budget`, the reaction record) would get nothing.
- **A missing context window names the server.** A local model has no LangChain profile, so `history_budget` needs `context_window`, and it must match the server's own context size (`-c` on `llama-server`); the build-time `ConfigError` says so.

`provider: "openai"` stays the vendor: a plain `init_chat_model` pass-through, free to move to OpenAI's Responses API later. A `base_url` in its `model_kwargs` keeps working (a proxy in front of OpenAI), but it is no longer the documented route to a local server. There is **no separate Ollama provider**: Ollama is one of the servers `openai-chat-completions-compatible` reaches, without the `langchain-ollama` dependency. Which servers the documentation names as tried, and what to tune for a local model (`model_timeout`, an output cap through `model_kwargs.max_tokens`, or through `model_kwargs.extra_body` on Ollama, which ignores the `max_completion_tokens` the OpenAI client sends), is user documentation ([docs/guides/local-models.md](../docs/guides/local-models.md)); the measurements behind it were taken against `llama-server`, `mlx_lm.server` and Ollama with Qwen2.5 7B.

### Logging is not framework config

WICA is a **library**, and by the Python stdlib convention a library only *emits* log records — every module holds `logging.getLogger(__name__)` under the `wica.*` tree — and never *configures* logging: no `setLevel`, no handlers, no `basicConfig`. Deciding what is shown, at what level, and where, is the **embedding application's** policy. So there is deliberately **no `logging` field on `WicaConfig`** and no `apply_logging` helper: the framework config carries only what stands up the Agent, not what the host app chooses to surface. The one library-appropriate action lives in [__init__.py](../src/wica/__init__.py) — a `logging.NullHandler()` on the top-level `wica` logger, so records don't hit the stdlib last-resort handler when the app hasn't configured logging. The emitted-level convention (DEBUG/INFO/WARNING) is documented in [agent.md](agent.md) as *what the library emits*, distinct from what the application shows. A demo or app configures its own logging in application code (the conversation demo calls `basicConfig` and sets the `wica` level itself — see [app.py](../examples/conversation_demo/app.py)).

### Config objects mirror the JSON; resolution is deferred to use

The config dataclasses are a **1:1 mirror of the dictionary/JSON representation** — plain data, holding the same fields without resolving their references: `api_key_env` (the env var *name*, `None` when the config leaves it to the provider's default) survives onto `AgentConfig` as written.

The **resolution** — reading the env var — happens **when the config is used**, at Agent build (`build_chat_model`), not at load. A loaded `AgentConfig` is therefore inert, side-effect-free, and reusable: constructing one never touches the environment or the filesystem, and the same object can be built inline in code (keys passed in `Wica.init(..., secrets=...)`). An env var name means the same thing anywhere, so resolving it needs no base directory.

### No persona in the config

The config says **how the model runs** (provider, model, key variable, limits, history); **who the agent is**, its persona, is application content, like its prompt sections and its output Command, and the application sets it on the Agent: `wica.set_persona_prompt(text)` ([agent.md](agent.md), "The persona"). The application reads it where it keeps it — its own config, a file next to it, a database — so a config file that runs as it is stays possible: the application's own config names its persona.

- **`system_prompt` and `system_prompt_file` are refused**, by the loaders, by `wica.setup.check_config` and by `AgentConfig` (which has no such fields any more), with the message `"agent: does not take '<key>': the persona is the application's — read it where the application keeps it and set it with wica.set_persona_prompt(text)"`. This is a breaking change for configs that held one: there is no alias, since the setting moved out of the config rather than being renamed.
- **No prompt file is checked by WICA.** `wica.setup.check_setup` reports the provider's extra and the key variable only; an application whose own config names a persona file checks it itself.
- **`base_dir` stays** on the loaders and the setup contract: no field holds a relative path today, and the parameter is kept for their callers.

### Plain dataclasses with dictionary and JSON loaders

The config objects stay **plain dataclasses** — `AgentConfig` plus `WicaConfig`, both in [config.py](../src/wica/config.py) — with hand-written loader classmethods. Callers may construct the dataclasses directly. The fields are **declared once** as data (`Field`s, [setup.md](setup.md) "Fields are declared once"), and one validation over them serves the loaders, `AgentConfig.__post_init__` and `wica.setup.check_config`: the loaders and the constructor raise its first problem, `check_config` returns them all, in the same words. So direct construction fails with the same `ConfigError` the loaders raise — types and bounds included — and `__post_init__` also applies the provider rename table (see "Providers"); what the loaders add on top is rejecting unknown keys. Both dataclasses are `frozen=True`: derive a variant with `dataclasses.replace(...)` rather than assigning. No pydantic dependency is added — the config objects are a small settings layer, not a pydantic model.

`WicaConfig` exposes the conventional triad of input adapters, each a thin layer over the next, following the Python convention that `from_json` names a **string** parser (like `json.loads`), not a file loader:

- **`from_dict(data, *, base_dir=None)`** — an already-parsed mapping.
- **`from_json(text, *, base_dir=None)`** — a JSON **string**. It `json.loads` the text and delegates to the same `from_dict` validation. A string has no location of its own, so it takes the identical optional `base_dir` as `from_dict` for locating a relative path.
- **`from_json_file(path)`** — a dedicated JSON **file**. It reads the file and calls `from_json` with `base_dir` derived from the file's own directory, so a relative path would be located relative to the config file. This is the only adapter that supplies its own base directory rather than accepting one.

So "locate relative to the config directory" is not welded to file loading — it is uniformly just `base_dir`, and `from_json_file` is the one adapter that fills it in from the file's location. Parsing through any of the three performs strict **structural validation** but no environment lookup (deferred to build, above), so broken external configuration fails loudly rather than silently doing nothing:

- **Missing required keys** (`provider`, `model`) raise a clear error naming the missing key and its block.
- **Unknown keys are rejected** — a typo like `"modl"` or `"systemprompt"` raises rather than being ignored, which would otherwise leave the real field on its silent default.
- **Wrong types** (e.g. `model_kwargs` not an object) raise with the offending key named.
- **A persona is refused**, `system_prompt` or `system_prompt_file`, with where it went (see "No persona in the config").
- **`api_key` is refused**, whatever its value: `"agent: does not take 'api_key': keep the key in an environment variable and name it in 'api_key_env'"` (see "API key").
- **A removed field is an unknown key.** `force_tool_call` existed while the output Command was a forced tool call; it is gone with that mode, and a config that still carries it is rejected like any other unknown key, naming it — there is no alias, since no setting replaces it.

The errors are WICA's own (not raw `KeyError`/`json.JSONDecodeError` leaking through), so misconfigured external data gives an actionable message. Errors that depend on the *outside world* — an unset env var — are not structural and surface later, at build (see "API key").

### API key: never in the config

A config **never holds a key**: it names the environment variable that does, so any config can be shared or committed as it is.

- **`api_key_env`** names the variable, and **defaults to the provider's usual one** — `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`, `MISTRAL_API_KEY`, `HF_TOKEN` for `huggingface-hub` — declared once on the provider's field, so a fresh config works with the shell's key and a setup page lists the variable. `openai-chat-completions-compatible` has no default (with no variable named it sends a placeholder, so a real key never reaches a server the config did not name it for), `fake` reads no key, and a provider WICA does not know has no default (with no variable named, no key is passed and its package does what it does).
- **`api_key` is refused**, by the loaders, by `AgentConfig` (which has no such field any more) and by `wica.setup.check_config`, whatever its value: `"agent: does not take 'api_key': keep the key in an environment variable and name it in 'api_key_env'"`. This is a breaking change for configs that wrote the key.
- **Keys the code holds are passed next to the config**, never in it: `Wica.init(config, secrets={"ANTHROPIC_API_KEY": key})`. `secrets` maps variable names to keys; it reaches `Agent(..., secrets=...)` and `build_chat_model(config, secrets=...)`.
- **`resolve_api_key(config, secrets=None)`** resolves at **Agent build**, inside `build_chat_model`: the variable is `api_key_env`, else the provider's default; the key is looked up in `secrets` first, then the environment. No variable (the cases above) yields `None`. A variable with no key under it (unset or empty) raises **`MissingSecretError`**.
- **The provider's package always gets the key explicitly**: `init_chat_model(..., api_key=key)`, the Hub's `huggingfacehub_api_token`, the compatible server's `api_key`. WICA never relies on a package reading its own variable, which a setup page could not see.

**`MissingSecretError(ConfigError)`** carries `.variable` (the variable's name) and `.label` (`"Agent"`): `"Agent: no key under 'ANTHROPIC_API_KEY': set the environment variable, or pass it in `secrets`"`. It surfaces at **build**, so a caller that degrades catches it around `Wica.init` (the e2e helper skips; an app shows what to set), while a *structural* problem (a typo'd field, `api_key`, a missing required key) is a plain `ConfigError` at load, so the two remain distinguishable.

**`MissingEnvError` is a deprecated alias** of `MissingSecretError`, kept for one release: the same class, so `except MissingEnvError` still catches it, with `.env_var` reading `.variable`. Importing the name from `wica` or `wica.config` emits a `DeprecationWarning`.

### Flow into the Agent

The config is consumed through the `Wica` facade (see [wica.md](wica.md)), which owns the World+Agent it builds:

- `WicaConfig(agent=AgentConfig(...))` constructs the plain objects directly when Python owns the settings. It runs the invariant check but not the loaders' shape validation.
- `WicaConfig.from_dict(data, base_dir=...)` parses and validates a WICA-shaped mapping, optionally locating relative paths against the caller-supplied directory. A larger application passes its WICA subsection rather than unrelated sibling settings.
- `WicaConfig.from_json(text, base_dir=...)` parses and validates that same shape from a JSON **string**, taking the same optional `base_dir` as `from_dict` (a string carries no location of its own).
- `WicaConfig.from_json_file(path)` reads a dedicated JSON **file**, then parses it via `from_json` with the base directory derived from the JSON file's location.
- Every path yields a `WicaConfig` holding an **unresolved** `AgentConfig`: no API-key environment lookup has happened yet.
- `Wica.init(wica_config, *, secrets=None, **kwargs)` is where the config is put to work. It builds a `World`, constructs `Agent(wica_config.agent, world=…, secrets=secrets, **code_only_kwargs)`. **`Agent.__init__` is where resolution happens**: it calls `build_chat_model`, which resolves the api key (see "API key"), before constructing the model. This is the point where `MissingSecretError` surfaces — so a caller that degrades wraps `Wica.init`, not the loaders.
- **Config-driven construction *is* the constructor: exactly one build path.** `Agent.__init__` takes the `AgentConfig` directly. `Wica.init` likewise takes the already-created `WicaConfig`; the `**kwargs` carry runtime values a config object should not express (event loop, `coalesce_window`); the persona and the output Command — application content — are set after construction through `wica.set_persona_prompt` and `wica.set_output_command` (see [wica.md](wica.md), "Output wiring is delegated"). There is deliberately no path-taking convenience such as `Wica.from_json_file`: it would privilege one input adapter and hide the config object the caller often wants.

### Module placement

A new `src/wica/config.py` module owns **both config dataclasses** — `AgentConfig` (moved out of [agent.py](../src/wica/agent.py)) and the new `WicaConfig` — plus the file-loading layer. Config is one concept and lives in one place.

The **resolution helper** `resolve_api_key(config, secrets=None)` lives in `config.py` too — the env-read semantics are config's concern — as a **pure function over an `AgentConfig`**, *called* by the agent-side consumer (`build_chat_model`) at build. So config owns *how* a field resolves, while the consumer owns *when* — keeping the reads out of load without scattering the resolution logic into `agent.py`.

Direction of dependency: `config.py` holds only **pure data + parsing + resolution helpers** and imports nothing from `agent.py`; `agent.py` imports `AgentConfig` and the resolvers from `config.py`. This keeps the dependency one-way (no import cycle): model construction (`init_chat_model`/`build_chat_model`) stays in `agent.py`, so `config.py` never needs to know about `Agent`. `WicaConfig` therefore carries no `build_agent()` method — every source first produces a config object and then passes it to `Wica.init`, as described above ("Flow into the Agent").

The public API (`__init__.py`) re-exports the complete config surface a caller uses to compose a `Wica` — `AgentConfig`, `WicaConfig`, and the `ConfigError`/`MissingSecretError` types a caller catches around parsing or `Wica.init` (the e2e helper skips on `MissingSecretError`) — all from `config.py`. Adding a top-level `src/wica/` module means the **Project map in AGENTS.md** and its drift-guard test (`tests/test_project_map.py`) are updated in the same change.

## Open questions

1. **Env references beyond the api key.** Env resolution exists for the key (`api_key_env`) but is a dedicated field, not general `"${VAR}"` string interpolation any field (`model`, …) could use. Generalizing to a single interpolation syntax is deferred until something needs it; `api_key_env` covers the one case that matters now.
2. **Format beyond JSON.** JSON only for now. TOML/YAML (comments, less escaping) may be nicer for a human-edited config; deferred until there's a reason to add a parser dependency.
3. **How far "framework config" reaches.** The `agent` block is the only real content today. Whether World seeding, Command registration, or multiple-agent wiring ever move into config — versus staying code, since they're callables/objects a JSON file can't express — is unresolved. The nesting exists so that's an additive decision, not a reshape.
4. **Schema/validation depth.** The fields are declared as data and published as a JSON Schema for forms ([setup.md](setup.md)); the schema draws the form and the validation decides. Richer validation (pydantic) stays deferred.
