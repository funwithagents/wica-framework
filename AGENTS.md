# Agent instructions

Start at [specs/_index.md](specs/_index.md) for an overview of the specs and their status before making design decisions or writing code — it lists each spec and whether it's still open ("Draft"/"Not started"), design-validated ("Stable"), or built ("Implemented"). For what's been (or is being) built, see [plans/_index.md](plans/_index.md), which lists each implementation plan and its status ("Todo"/"In progress"/"Done").

## Project map

Where things live. This is a coarse, module-level map — for the full file inventory use `git ls-files`; for design detail follow the spec links.

### Top-level layout

| Path | What's there |
|---|---|
| `README.md` | The landing page: what WICA is, its status, install, the quick start (executed by `tests/test_docs.py` with a scripted model standing in for the provider it names), the demo, the links into `docs/`, how it is developed |
| `CONTRIBUTING.md` | How the project is run: one maintainer, no external pull requests for now, feedback through issues |
| `docs/` | The consumer documentation, entered through [docs/index.md](docs/index.md) (by task): [getting-started.md](docs/getting-started.md); `reference/` — the API ([api.md](docs/reference/api.md): imports, the `Wica` surface, the World API, `Command`, the output Command and `OutputStream`, the response guards, the ten Events, errors, contracts) and the configuration ([configuration.md](docs/reference/configuration.md): every field, the loaders, the providers); `guides/` — one page per task (the World and its Inputs, Commands, the agent's text, thinking or talking (a tag or a tool call), a thinker beside the agent, the Gradio panels, testing, latency and traces, benchmarking, local and self-hosted models, limits, troubleshooting). One home per fact: a reference page owns it, every other page links there; the specs stay the normative design, and this file the operating manual ([specs/project.md](specs/project.md) "Repo shape") |
| `src/wica/` | The library itself — one module per core concept (see below) |
| `specs/` | Pre-implementation design docs, one per concept, each with a `**Status:**` — indexed by [specs/_index.md](specs/_index.md) |
| `plans/` | Implementation plans turning settled specs into buildable steps — indexed by [plans/_index.md](plans/_index.md) |
| `tests/` | Fast, deterministic, no-network tests; mirrors the `src/wica/` module structure (`tests/contrib/` for the contrib, `tests/testing/` for the test tooling; shared fixtures in `conftest.py`, plain helpers in `support.py`); `test_project_map.py` keeps this map and the spec frontmatter honest, `test_docs.py` the documentation (links, executed examples, the tables that mirror code — [specs/project.md](specs/project.md) "Documentation checks") |
| `tests-e2e/` | Opt-in full-loop tests: deterministic scripted-fake flows (the framework loop, the demo, the fake tester) plus the live set: the regression gate (a test robot, `robot_app.py`, and its behaviours as `scenarios/*.json`, in `test_robot.py`) and a few provider cases (not collected by default `pytest`) |
| `examples/` | Runnable example apps demonstrating the framework — e.g. the Gradio conversation demo, an app on app-setup's Setup and Secrets panels, run from its folder or a config file (`--config`), and `config_app/`, which edits a config file with the same tabs and no session ([specs/conversation-demo.md](specs/conversation-demo.md)); deps live in the `demo` uv group, not core. `examples/configs/` holds one example config per provider (`<provider>.json`, a WICA document, no key, the provider's default variable), checked by `tests/test_setup.py` and run as `--config` files by `tests/test_conversation_demo.py`; `examples/configs/with-thinker/` holds one per provider with a `thinker` block (a talker and thinker pair), checked by `tests/test_setup.py` |
| `benchmarks/` | The framework's own benchmark ([specs/benchmark.md](specs/benchmark.md)), outside the package: [bench.py](benchmarks/bench.py) (the demo's `DemoTarget` + `wica-demo-bench` entry point), `matrix.json` (every model under test, one entry each, with the opt-in `fake` fixture as the key-less path), `scenarios/` (the workload: two session scenarios, `conversation` and `commands`), `runs/` (batches, git-ignored) and `results/` (kept results, committed); its [README](benchmarks/README.md) lists the results |
| `.github/workflows/` | CI — one `ci.yml` running the gate below on GitHub's runners ([specs/ci.md](specs/ci.md)) |

### `src/wica/` modules

| Module | Role | Spec |
|---|---|---|
| [content.py](src/wica/content.py) | Provider-agnostic multimodal content model (`TextPart`/`ImagePart`/`Content`), shared everywhere | [content.md](specs/content.md) |
| [events.py](src/wica/events.py) | Generic, project-agnostic `Event[T]` pub/sub primitive (subscribe/unsubscribe/emit); a standalone leaf with zero project imports, re-exported as public API | [events.md](specs/events.md) |
| [world.py](src/wica/world.py) | The World state registry: typed entries, register/update/get API, `start`/`stop`/`is_running` lifecycle, sync/async listener + `on_trigger` Event dispatch on the shared loop, rendering to `Content` (constructed per `Wica`, no singleton) | [world.md](specs/world.md), [inputs.md](specs/inputs.md) |
| [config.py](src/wica/config.py) | Framework config: `AgentConfig`/`WicaConfig` dataclasses, strict JSON loading (`from_dict`/`from_json`) over the fields declared once as data (common fields, one `Provider` each: title, extra, packages, default key variable, own fields), no persona (refused, it is the application's), keys never in a config (`api_key_env` with the provider's default, `resolve_api_key(config, secrets)`, `MissingSecretError`, the deprecated `MissingEnvError`), `import_provider`'s install hint, the provider rename table and the `base_url` rule | [config.md](specs/config.md), [setup.md](specs/setup.md) |
| [fields.py](src/wica/fields.py) | Config fields declared as data (`Field`, `read_fields`, `field_problems`, `fields_schema`): one declaration validates, reports every problem, and emits the JSON Schema; standard library only, a copy of the family's shared helper until a core library holds it | [setup.md](specs/setup.md) |
| [setup.py](src/wica/setup.py) | The setup contract (app-setup's, version 1) over the WICA block: `config_schema`, `required_extras`, `check_config`, `check_setup` (extra, key, prompt file: every item required, none preparable), `prepare` (refuses every item), `options` (nothing), `probe` (one free authenticated listing call per provider); reached as `wica.setup`, not re-exported, never imported by the framework | [setup.md](specs/setup.md) |
| [command.py](src/wica/command.py) | The `Command` definition object — wraps a `Callable` or an off-the-shelf `BaseTool` and holds the backing tool internally, keeping LangChain off the command-definition surface | [commands.md](specs/commands.md) |
| [agent.py](src/wica/agent.py) | The Agent reasoning loop and Commands: built from `AgentConfig` on the injected loop, LangChain-backed inference over the World, snapshot history with optional hysteretic cuts (`history_reactions` by count, `history_budget` by reported token usage against the model's context window), async cancellable Commands, the optional output Command issued as a tag in the model's streamed text (each tag a tracked, cancellable execution delivered as it is written; one voice; the `<next>` note under `max_next_steps`; `<noop/>` to do nothing) or, with `as_tool=True`, as a tool call, forced unless `force=False` (a `noop` tool beside it; each output's end wakes a step under `max_next_steps`), auto-registered `cancel_command`, system-prompt runtime primer, the response-guard retry loop (a rejected response retried within the reaction up to `max_retries`, only the accepted one kept; a response that has started an output is not guarded), `on_trigger`/`on_prompt`/`on_command`/`on_private_text`/`on_response_rejected` Events | [agent.md](specs/agent.md), [commands.md](specs/commands.md) |
| [text_output.py](src/wica/text_output.py) | The model's text output, LangChain-free: the `OutputStream` an output Command receives, the incremental parser the Agent feeds as the response streams (the output tag, `<noop/>`, `<next>`), the reading of an output Command's signature; reached as `wica.text_output`, `OutputStream` re-exported from `wica` | [agent.md](specs/agent.md), [commands.md](specs/commands.md) |
| [guards.py](src/wica/guards.py) | Response guards, LangChain-free: the `ModelResponse` a guard sees, `Retry`, `ResponseRejection`, the four default guards (`incomplete_response`, `unknown_command`, `invalid_args`, `output_command_required` — the last active only with the output Command as a tool), `combine` and the correction frames; reached as `wica.guards`, not re-exported (application guards are experimental) | [agent.md](specs/agent.md) |
| [thinker.py](src/wica/thinker.py) | The thinker side of a talker and thinker pair, and the contract any talker meets (`Talker`, `TalkerDescription`): the activity record (`ActivityRecord`, `ActivityWriter`: heard, called, saying, ended, planned, declined, missed, refused; the `notify` flag, the 200-line bound), requests (`ThinkerSide.ask`, the deadline until the first answer, `answer_request` writing progress or the final answer), the thinker's operations (`guide_talker`, `correct_talker`, `stop_talker_output`, `stop_talker_command`), the guidance entries, a failed step retried once while a request is open, the thinker's prompt sections; reached as `wica.thinker` the module, not re-exported | [talker-thinker.md](specs/talker-thinker.md) |
| [talker.py](src/wica/talker.py) | The framework Agent as the talker (`AgentTalker`), and `connect`, which wires a talker and a thinker on one World as `Wica.init` does: `ask_thinker`, the activity feed from the talker's Events, the correction cleared once seen, the talker's "The thinker" section; reached as `wica.talker`, not re-exported | [talker-thinker.md](specs/talker-thinker.md) |
| [wica.py](src/wica/wica.py) | The `Wica` facade — single entry point owning the shared loop + a `World`+`Agent` pair, restartable `init`/`start`/`stop` lifecycle plus terminal `close`, `register_command`, `set_output_command` (output wiring after `init`), and the surfaced instrumentation `Event`s | [wica.md](specs/wica.md) |
| [fake_model.py](src/wica/fake_model.py) | Deterministic, network-free `FakeChatModel` for tests: a scripted `provider: "fake"` model driving the loop over canned responses (a step's text speaks with the output Command's tag and declines with `<noop/>`), with estimated or scripted token usage; test tooling, not re-exported into the runtime `wica` namespace | [fake-provider.md](specs/fake-provider.md) |
| [instrumentation.py](src/wica/instrumentation.py) | Latency/reactivity instrumentation leaf (zero project imports): the `ReactionTrace`/`TriggerTrace`/`CommandTrace`/`TokenUsage` records (the first-content and first-output stamps included), the shared wall-clock `now()`, the OpenTelemetry tracer accessor, the parent-trigger rule and the per-reaction measures | [instrumentation.md](specs/instrumentation.md) |
| `contrib/` ([__init__.py](src/wica/contrib/__init__.py)) → `contrib/gradio/` ([__init__.py](src/wica/contrib/gradio/__init__.py)) — [display.py](src/wica/contrib/gradio/display.py), [world_state.py](src/wica/contrib/gradio/world_state.py), [reactions.py](src/wica/contrib/gradio/reactions.py), [transcript.py](src/wica/contrib/gradio/transcript.py) | Opt-in Gradio observability components behind the `wica[gradio]` extra (never re-exported from `wica`; reached as `wica.contrib.gradio`): the shared `display_entry` hook + generic default, the live World-state table (`world_state_panel`), the reaction history (`ReactionLog` + `reaction_panel`, prompt + instrumentation tabs), the conversation transcript (`TranscriptLog` + `conversation_panel`: inputs, Commands and outputs with their live state, private text, declined reactions); each surface = a presenter built over a `Wica` + a self-refreshing panel | [gradio-contrib.md](specs/gradio-contrib.md) |
| `testing/` ([__init__.py](src/wica/testing/__init__.py)) — [probe.py](src/wica/testing/probe.py), [harness.py](src/wica/testing/harness.py), [report.py](src/wica/testing/report.py), [tester.py](src/wica/testing/tester.py), [scenario.py](src/wica/testing/scenario.py), [checks.py](src/wica/testing/checks.py) | Test tooling for a running `Wica` (never re-exported from `wica`; reached as `wica.testing`): the `Probe` (mirror connection + normalized `SutEvent` stream over nine of the Events, outputs followed from their start and marked `is_output`), the `TestRun` Harness (timeline, metrics from the instrumentation records, blocking expectations with a watermark — `expect_output` on an output's text, `expect_private_text` on the text outside the tags — findings), the `Report` (JSON/Markdown), the scripted-fake tester `Wica` driver (`build_tester`/`run_script`), scenarios as `input` / `wait` / `expect` / `check` steps (`Scenario`, `load_scenarios`, `run_scenario`, `to_script`; a failed expect or a timed-out `wait_for` stops the run as failed) and the checks judged after a completed run over the window of the input they follow (`CHECKS`, `CheckSpec`, `evaluate_checks`, `measures`) | [wica-tester.md](specs/wica-tester.md) |
| `benchmark/` ([__init__.py](src/wica/benchmark/__init__.py)) — [matrix.py](src/wica/benchmark/matrix.py), [runner.py](src/wica/benchmark/runner.py), [summary.py](src/wica/benchmark/summary.py), [cli.py](src/wica/benchmark/cli.py) | The benchmark runner (never re-exported from `wica`; reached as `wica.benchmark`), what an application's benchmark imports: the matrix file (`load_matrix`, `select_entries`), the `Target` protocol + `Skip`, `run_once`/`run_matrix` (matrix × scenarios × *k*, one report per run), the `Summary` (pass rate, pass^k, pooled distributions, no thresholds), batches vs kept results (`write_summary`/`write_result`) and the shared `cli` | [benchmark.md](specs/benchmark.md) |
| [__init__.py](src/wica/__init__.py) | Public API surface — re-exports the names above | — |

**Keep this map current:** when you add, rename, or remove a `src/wica/` module (top-level or in a subpackage such as `contrib/`) or a root directory, update the map in the same change — same discipline as keeping spec/plan statuses honest (below). A test (`tests/test_project_map.py`) enforces that every `src/wica/**/*.py` module appears here and vice-versa — and that the spec frontmatter (see below) stays honest too.

## Keeping statuses current

Specs and plans both carry a status, and you are responsible for keeping it honest as work progresses — update it in the same change that does the work, not as an afterthought:

- **Spec status** (`**Status:**` line near the top of each spec, and the Status column in [specs/_index.md](specs/_index.md)) tracks *design maturity* and *whether the code reflects the spec*, as a lifecycle: `Not started` → `Draft` (open questions remain) → `Stable` (design settled, reviewed and validated — open questions are deferrals only — but **not necessarily implemented yet**) → `Implemented` (a `Done` plan has built it and the code matches the spec). Keep the `**Status:**` line and the index row in sync.
  - **`Stable` is the design-review gate, not an implementation claim.** Promote `Draft` → `Stable` once the core design is settled and its remaining open questions are genuine deferrals (not load-bearing unknowns) — this is where the design is validated *before* code is written. No implementation is required to be `Stable`.
  - **`Implemented` means code matches.** Promote `Stable` → `Implemented` only once a plan implementing it is `Done` (lint, type check, tests all pass — see Verification). This is the one transition that asserts design and code are in sync.
  - **When you edit an `Implemented` spec in a way that requires new code, set its status to `Updated` in the same change.** `Updated` means the design is settled but the existing implementation now lags it — a stronger warning than `Stable`, because there is stale code to fix, not just code to write. Then write a new implementation plan for the gap (see below) and, once that plan is `Done`, flip the spec back to `Implemented`. This `Implemented → Updated → Implemented` loop keeps a spec's status an honest signal of whether the code actually matches it — never leave a re-designed spec sitting at `Implemented`.
  - A purely editorial edit to a `Stable` or `Implemented` spec (typos, clarifications, reordering — nothing that changes what the code should do) keeps its status; it does **not** need `Updated`.
- **Plan status** (`**Status:**` line near the top of each plan, and the Status column in [plans/_index.md](plans/_index.md)) tracks *implementation progress*: `Todo` → `In progress` → `Done`. Mark a plan `Done` only once it's implemented and verified (lint, type check, tests all pass — see Verification). Keep the `**Status:**` line and the index row in sync.
- Whenever you add a spec or plan, add its row to the relevant `_index.md`; whenever you change a status, change it in both the file and the index.

## Spec frontmatter

Every spec opens with a YAML frontmatter block naming the code and tests it governs:

```
---
code:
  - src/wica/world.py
tests:
  - tests/test_world.py
---
```

This is the **spec → code/tests** mapping — the inverse of the module → spec column in the Project map above. Its job is to give the **spec-drift checks** an explicit, version-controlled scope: the exact files to diff a spec against, so a checker never has to guess which code implements a given spec. `code:` names the implementation the spec specifies; `tests:` names the tests that pin its behavior (may be empty/absent, e.g. the demo spec).

The mapping is **many-to-many**: a file can be governed by several specs — `agent.py` by both [agent.md](specs/agent.md) and [commands.md](specs/commands.md), `world.py` by both [world.md](specs/world.md) and [inputs.md](specs/inputs.md) — so the same path legitimately appears in more than one spec's frontmatter.

**Keep it current** (same discipline as statuses): when you move, rename, or delete a file a spec governs — or add a new `src/wica/` module — update the affected spec's `code:`/`tests:` in the same change. `tests/test_project_map.py` enforces three invariants: every listed path exists, every spec declares a non-empty `code:` list, and every concept module in `src/wica/` is named by at least one spec (`__init__.py` is exempt as package glue).

## Testing

- The fast tier imports Gradio (the `dev` group provides it) because `tests/contrib/` and the demo tests exercise `wica.contrib.gradio`'s presenters — but no test builds a `gr.Blocks`, a timer or a browser.
- Write functional tests: exercise what a feature/function actually does (inputs → outputs, state changes, side effects), not just that it runs or matches its signature.
- Avoid trivial/tautological tests — e.g. asserting a constant, asserting an object is not `None`, asserting a mock was called. If a test would pass for a broken implementation, it's not worth writing.
- Prefer driving the public API the way a real caller would over asserting on internals.

### Live/e2e tests

Some tests call a real LLM provider over the network. They live in `tests-e2e/`, a directory separate from `tests/`, so the default `uv run pytest` never runs them — no network access or API key is needed for the normal dev loop. Run them explicitly, and only when you actually want to verify against a live provider.

**The live e2e set is parametrized over one config per provider** (plus the Hub's model a second time in tool mode). Each committed config names its `provider`/`model` (and `hf_provider` for the Hub) and points at its own `api_key_env`; they're wired together as `PROVIDER_CONFIGS` in `tests-e2e/support.py`, so **every live e2e test runs once per config**. A config whose key env var is unset **skips** (it does not fail — see `tests-e2e/support.py`), so you only exercise the providers you have keys for. A provider whose key is rate-limited or out of quota (HTTP 429) skips too: all of its tests after one direct call made before the first one, or a single test when the 429 surfaces during it ([specs/testing.md](specs/testing.md) "Live tier"). The provider/config surface is specced in [specs/config.md](specs/config.md) ("Providers").

| Config | Key env var |
|---|---|
| `tests-e2e/e2e.anthropic.config.json` | `WICA_ANTHROPIC_API_KEY` |
| `tests-e2e/e2e.openai.config.json` | `WICA_OPENAI_API_KEY` |
| `tests-e2e/e2e.huggingface-hub.config.json` | `WICA_HF_TOKEN` |
| `tests-e2e/e2e.huggingface-hub-tool.config.json` | `WICA_HF_TOKEN` |
| `tests-e2e/e2e.gemini.config.json` | `WICA_GEMINI_API_KEY` |
| `tests-e2e/e2e.mistral.config.json` | `WICA_MISTRAL_API_KEY` |

**An e2e config is a test config**: its `agent` block (a `WicaConfig`'s) and `output` (`"tag"` or `"tool"`), how the tests wire the output Command — the tag, or a forced tool call (`as_tool=True`) ([specs/testing.md](specs/testing.md) "E2e configs"). Mistral runs in tool mode only; the Hub's model runs in both. `-k huggingface` runs both Hub configs (`-k huggingface-hub-tool.config` one of them). `WICA_ROBOT_OUTPUT=tag|tool` overrides every config's mode, to compare a model in both modes by hand.

**The keys live in `~/.zshrc`**, but the shell tool runs non-interactive `bash`/`zsh`, which doesn't source it — a plain `uv run pytest tests-e2e` in that shell sees no keys and every case skips. Source it explicitly in an interactive `zsh` invocation. Run **all providers** (each whose key is set runs; the rest skip):

```
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e'
```

Run **one provider** by filtering on its config-filename stem with `-k` (the configs are named symmetrically, so the provider name works directly):

```
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e -k openai'
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e -k huggingface'
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e -k anthropic'
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e -k gemini'
zsh -ic 'source ~/.zshrc >/dev/null 2>&1; uv run pytest tests-e2e -k mistral'
```

**On CI** the live set runs only on pushes to `main` (and manual runs — `gh workflow run CI --ref <branch>`), with each key above stored as a repository secret of the same name. The job sets `WICA_E2E_FAIL_ON_MISSING=1`, so a secret the repository doesn't hold **fails** that provider instead of skipping it, and uploads the reports as the `live-reports` artifact ([specs/ci.md](specs/ci.md) "Secrets"). Locally, without the variable, a missing key still skips.

Never `echo`/print a key itself; when checking whether one is set, redact the value (e.g. `env | grep WICA | sed -E 's/=.*/=<set>/'`).

**The `tests-e2e/` tier also holds an always-run, deterministic set: the scripted-fake flows** (`test_fake_flows.py`, over `provider: "fake"` — see [specs/fake-provider.md](specs/fake-provider.md)). These are network-free and key-less, so they sit **outside** `PROVIDER_CONFIGS` and never skip. Run just them — no keys, no `~/.zshrc` sourcing needed — with `-k fake`:

```
uv run pytest tests-e2e -k fake
```

**The live set is a regression gate** ([specs/testing.md](specs/testing.md) "The live set as a regression gate"). `tests-e2e/test_robot.py` plays the behaviours in `tests-e2e/scenarios/*.json` (greeting, act on request, background, long answer, interrupt, memory, goodbye) against the test robot `tests-e2e/robot_app.py`, twice per config: as focused tests on a fresh robot (`-k "test_step and memory"`) and as one conversation (`-k TestConversation`). One run per model; a missed expect or a failed check fails the step — so before adding or changing a step, run it at least three times by hand on every provider. The robot runs in its config's output mode (above). `test_talker_thinker.py` runs a talker and thinker pair: each config is the talker and Claude Sonnet 5.5 the thinker (`WICA_THINKER_MODEL=claude-opus-5-5` to compare), on four behaviours (a request through a thinker Command and back, a stale fact corrected, a greeting left alone, a dropped request's Command cancelled); it needs `WICA_ANTHROPIC_API_KEY` beside the talker's key ([specs/talker-thinker.md](specs/talker-thinker.md)). `test_wica.py` keeps the cases the robot doesn't cover (a reply through a bare output Command taking the whole text, `<noop/>` with no output Command). Everything runs on `wica.testing.TestRun` ([specs/wica-tester.md](specs/wica-tester.md)); pass `--wica-report-dir tests-e2e/reports` to keep one JSON report per test (per step) per provider — the timeline, which step stopped and why, latencies, token usage.

**The demo benchmark** ([specs/benchmark.md](specs/benchmark.md)) lives in `benchmarks/`, outside the package. Run it from the repo root with the `demo` group: `uv run --group demo python -m benchmarks.bench --k 5` runs every enabled entry of `benchmarks/matrix.json` whose key is set (the rest skip) over the session workload `benchmarks/scenarios/*.json`, writes a batch under `benchmarks/runs/<stamp>/` (git-ignored) and prints the summary; `--only` / `--exclude` (id globs), `--tags` / `--exclude-tags`, `--scenario` and `--k` select and repeat; `--result <name>` keeps the batch under `benchmarks/results/` with a `description.md` and `findings.md` to finish by hand before committing. The key-less path is `--only fake --include-disabled --scenario conversation`. Its smoke test is `tests-e2e/test_demo_bench_fake.py` (always-run, key-less, e2e-fake job); no live test runs over the matrix — the live e2e set is the fixed `PROVIDER_CONFIGS` list, and the benchmark exercises its models only when it is run. See [benchmarks/README.md](benchmarks/README.md).

Alongside them, `tests-e2e/test_example_flow.py` is another always-run, key-less scripted-fake test — it stands up the **conversation demo** itself (via `examples.conversation_demo.app.build_system` + `wire`, the same Gradio-free steps a session runs) over a `provider: "fake"` model and asserts the example's end-to-end wiring (see [specs/conversation-demo.md](specs/conversation-demo.md)). Select it with `-k example`; the demo's fast unit tests (its presenters, its session over app-setup's app model) live in `tests/test_conversation_demo.py` and run in the default tier. Both need the repo root on `sys.path` to import the `examples` package — provided by `pythonpath = ["."]` in `[tool.pytest.ini_options]`. The third always-run set is `tests-e2e/test_tester_flows.py` (`-k tester`): a scripted-fake **tester** `Wica` driving a scripted-fake SUT through `wica.testing`. `tests-e2e/test_talker_thinker_fake.py` (`-k fake`) runs the talker and thinker loop on scripted fakes. `tests-e2e/test_preflight_fake.py` (`-k preflight`) pins the live tier's rate-limit preflight over a stubbed provider, and `tests-e2e/test_e2e_configs_fake.py` the e2e configs' loader and every committed config.

## Implementation plans

- Write implementation plans as files in the [plans](plans/) folder.
- Name each file `YYYYMMDDHHmm_plan-title.md`: a compact date-time prefix, then an underscore, then a kebab-case title (words separated by `-`).
  - Example: `202607201830_world-registry-refactor.md`
- Give each plan a `**Status:**` line just under its title (`Todo`/`In progress`/`Done`) and add a row for it to [plans/_index.md](plans/_index.md). Keep both current as work progresses (see "Keeping statuses current" above).

## Verification

After any code change, run linting, type checking, and tests, and fix any failures before considering the work done. CI ([specs/ci.md](specs/ci.md)) runs the same gate on every pull request — the fast tier on Linux (x86_64 and arm64), macOS and Windows — so a change that passes locally on one platform can still fail on another; treat that as a bug, not noise.

## Commands

```
uv sync --dev
uv run ruff check .
uv run ruff format .
uv run pyright
uv run pytest            # the fast tier, in parallel (pytest-xdist); `-n 0` runs it serially
```

On a fresh venv, run `uv run python -c "import gradio"` once before `pyright`: Gradio writes its components' `.pyi` stubs on first import, and without them pyright reports missing event methods (`Timer.tick`, …) in `wica.contrib.gradio`.
