# A `Wica` without an Agent

**Status:** Done

Builds [specs/wica.md](../specs/wica.md) "A `Wica` without an Agent", [specs/config.md](../specs/config.md) "A config without an `agent` block" and their consequences in [specs/setup.md](../specs/setup.md) (the schema, `check_setup`, `probe`), [specs/gradio-contrib.md](../specs/gradio-contrib.md) ("Public-API dependencies on core"), [specs/wica-tester.md](../specs/wica-tester.md) ("Probe") and [specs/conversation-demo.md](../specs/conversation-demo.md) (the blocker).

**Why.** A `Wica` is the World, the loop and the Agent built together, and nothing lets an application keep the first two while something else reacts to the World: a reasoning engine of another kind, such as a session held on a realtime speech server. Making the `agent` block optional keeps `Wica` the entry point and the owner of the World in that case too, needs no provider key, and lets whatever drives the World emit on the same Events, so the panels and any latency collector read both kinds of `Wica` the same way.

**Left out.** `Wica` taking the other engine behind an interface, forwarding the setup methods to it and driving its lifecycle (specs/wica.md, open question 6). The tester over a `Wica` without an Agent.

## Steps

1. **`WicaConfig`** (`src/wica/config.py`): `agent: AgentConfig | None = None`. `wica_problems` no longer reports a missing `agent` key; `"agent": null` and a non-object are still "'agent' must be an object"; unknown keys are still refused. `_parse_wica_block` returns `agent=None` without the key.
2. **`Wica`** (`src/wica/wica.py`): `init` builds no `Agent` when `config.agent` is `None` (no model built, no key resolved); `agent: Agent | None`. Without one:
   - the nine agent Events are fresh `Event`s owned by the `Wica`, typed as today;
   - `start` and `stop` drive the loop thread and the World only, the failure path of `start` included;
   - the nine setup methods raise `RuntimeError("this Wica has no Agent: <method> …")` through one private helper that returns the Agent or raises;
   - `persona_prompt` is `""`, `prompt_sections` and `response_guards` are empty mappings.
3. **Setup contract** (`src/wica/setup.py`): the schema's root no longer requires `agent`; `check_setup` returns no item for a config without the block; `probe` answers at once, `ok` true, "No agent is configured: there is no model to reach."
4. **Gradio contrib** (`src/wica/contrib/gradio/reactions.py`, `transcript.py`): `ReactionLog` and `TranscriptLog` take `output_command_name: str | Callable[[], str | None] | None = None`, used in place of the Agent's; with neither an Agent nor one given, `None`. The panel builders take the log, so they need no change.
5. **Tester** (`src/wica/testing/probe.py`, `harness.py`): `Probe` and `TestRun` take `commands` and `output_command_name` for a SUT without an Agent, and follow it through the agent Events. (First built as a refusal; changed on 16 December, once the first such SUT needed testing.)
6. **Demo** (`examples/conversation_demo/`): a saved config without an `agent` block is a blocker of the demo's own, "this demo needs an `agent` block: choose a provider in Setup"; `status_text` and the session never read `config.agent` of such a config.
7. **Every other reader of `wica.agent` and `config.agent`** in `src/`, `examples/`, `tests/` and `tests-e2e/` checked under pyright now that both are optional: narrowed where an Agent is known to be there, never silenced. In the tests, through two helpers in each `support` module, `agent_of(wica)` and `agent_config_of(config)`.
8. **Docs**: `docs/reference/configuration.md` (the block is optional, what a config without it is), `docs/reference/api.md` (`wica.agent` may be `None`, the Events emitted by the application's own engine, the methods that raise), a new guide, `docs/guides/driving-the-world-yourself.md`, showing a World driven without the framework's Agent and emitting on the Events, listed in `docs/index.md`.
9. **`AGENTS.md`**: the `wica.py` and `config.py` rows of the project map, if their wording says the `Wica` always owns an Agent.
10. **Statuses**: `wica.md`, `config.md`, `setup.md`, `gradio-contrib.md` and `conversation-demo.md` back to `Implemented`, this plan `Done`, in both the files and the indexes.

## Tests

`tests/test_config.py`: `{}` parses to a config whose `agent` is `None`, and so does `WicaConfig()`; `"agent": null` and `"agent": {}` are refused with their messages; a misspelt `agent` key is reported as unknown, not read as "no Agent".

`tests/test_wica.py`, on a `Wica` built from a config without the block, with no provider key in the environment:
- `init` succeeds and `agent` is `None`;
- `start` makes `world.update` deliver to a listener, `stop` makes it raise, and `start` again works on the same instance; `close` is terminal;
- a subscriber of `on_agent_reaction_ended` (and of one other agent Event) receives what the test emits on it; `on_world_trigger` still fires on a triggering update;
- each of the nine setup methods raises `RuntimeError` naming itself, and leaves the World untouched;
- the three read-only mirrors are empty;
- `stop` and `close` called from the owned loop's thread are still rejected.

`tests/test_setup.py`: the schema accepts `{}`; `check_config({})` has no problem; `check_setup({})` has no item; `probe({})` is `ok` with its message and makes no request.

`tests/contrib/`: a `TranscriptLog` and a `ReactionLog` over a `Wica` without an Agent render what is emitted on its Events, label the output Command given by `output_command_name=` (a string and a callable), and render with none given.

`tests/testing/`: a `TestRun` over a `Wica` without an Agent, given its Commands and its output name, follows an output from the Events emitted by hand; with nothing given, no Commands and no output name.

`tests/test_conversation_demo.py`: a saved config without an `agent` block shows the demo's blocker and Start does not build a session.

`tests/test_docs.py` keeps passing over the edited pages (links, anchors, executed examples).

## Verification

`uv run ruff check .`, `uv run ruff format .`, `uv run pyright`, `uv run pytest`. The live tier is not concerned: nothing changes for a config with an `agent` block.
