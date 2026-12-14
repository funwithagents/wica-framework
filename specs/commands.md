---
code:
  - src/wica/agent.py
  - src/wica/command.py
tests:
  - tests/test_agent.py
  - tests/test_command.py
---

# Commands

**Status:** Implemented

## Purpose

A **Command** is WICA's unit of agent action on the World — the **C** in WICA (World / Inputs / Commands / Agents). When an Agent decides to *do* something (add two numbers, walk to the kitchen, cancel an in-flight call, speak), it issues a Command; the Command runs, and its execution is tracked as World state.

A Command is realized **under the hood as a LangChain tool** — the provider-agnostic schema/binding primitive the model actually emits a call against. But "tool" is an implementation detail at the Agent's I/O boundary, exactly like the model SDK and provider message blocks:

- **LangChain is "a primitive, not a framework"** ([agent.md](agent.md)) — confined to the model-facing edge: the Agent, the `Command` wrapper, and the prompt Event.
- **`Content` decouples WICA from provider blocks** ([content.md](content.md)) — the SDK shape lives only in the Agent's adapter.
- A **tool is the primitive a Command is exposed and invoked through** — WICA code and specs speak *Commands*; the word *tool* survives only where LangChain's `@tool`/`bind_tools` machinery is literally in play.

This keeps the framework's vocabulary aligned with its name: agents act on the World via Commands, and swapping or adding a model SDK never changes what a Command *is*.

## Commands and tools

- **Off-the-shelf LangChain tools work unmodified.** Registering an existing tool *is* how you commonly define a Command — the Agent must not require a tool to carry any WICA-specific hook (a describe/serialize function, a mode annotation, …). Anything WICA needs beyond `name`/`args`/`result` is optional and lives at the *registration/wrapper* layer, never inside the tool ([agent.md](agent.md), "Commands"). That wrapper layer is now a concrete object — the **`Command`** below.
- **Registering a Command builds its backing tool.** The Agent exposes `register_command(fn)` (over LangChain's `@tool`/`bind_tools`); the resulting tool is what gets bound to the model.
- **Not every Command is backed by an off-the-shelf tool.** Command is the umbrella for *all* agent actions on the World. Some are plain registered tools (`add`, `walk_to`); others are WICA-native control actions the Agent implements directly — e.g. `cancel_command(call_id)` (below), the deferred `cancel_reaction(reaction_id)` (which would cancel an in-flight reasoning reaction — see [agent.md](agent.md), "Future improvements"), and the optional **output Command** (below), the generalized realization of the once-deferred `speak(text)`, which the model issues by writing a tag in its text and not by a tool call. All are Commands; the tool is just the most common backing.

## The `Command` object

WICA is *named* for Commands (the **C** in WICA), yet until now it had no `Command` *type* — only the runtime companions `CommandExecution`, `CommandRecord`, and `CommandIssued` (all in [agent.py](../src/wica/agent.py)). `Command` is the missing member: the **definition-time** object, the concrete home for the "registration/wrapper layer" the tenet above names, and the seam that keeps LangChain out of the framework's command-definition surface.

- **`Command` wraps a callable or an off-the-shelf tool and holds the backing `BaseTool` internally.** Its constructor accepts **either** a plain `Callable[..., Any]` **or** a LangChain `BaseTool`:
  - `Command(fn, *, name=None, description=None, triggers_on_completion=True)` — builds the backing tool from the function (name from `__name__`, description from the docstring; explicit `name`/`description` override). An undocumented function with no `description` fails loudly, the same `tool()` requirement WICA already inherits.
  - `Command(existing_tool, *, triggers_on_completion=True)` — wraps an off-the-shelf `BaseTool` unmodified. "Works unmodified" still holds: you *wrap*, you don't *modify* — it's just explicit now. `name`/`description` may not be overridden here (they are the tool's own), but `triggers_on_completion` may: it is a WICA registration option, not tool metadata.
- **`triggers_on_completion` (default `True`) — whether this Command's terminal completion wakes a reasoning step.** Exposed as a read-only property. It exists because any Command whose outcome the model does not need to react to pays a wasted inference under the uniform re-trigger model: a fire-and-forget actuator (`set_led`), a bookkeeping write, or — the case that motivated it — a test harness's own `set_<input>` Commands on a tester agent, each of which would otherwise cost a full extra step (`analysis/_wica-tester-study.md` §3.3, local notes). `False` only removes the *trigger*: the `agent:command:<call_id>` entry is still registered, still `include_in_prompt`, still goes `running` → terminal, and is still observed and retired by the next step that runs for any other reason — exactly the "completion whose trigger was dropped" path below. It is the World's `triggers_llm_call` for that entry, nothing more.
- **`Command` is the one place `BaseTool` appears at the definition layer.** LangChain construction (`@tool`/binding of a `BaseTool`) lives inside `Command`; the Agent unwraps a `Command` to its tool only where it already speaks LangChain — `bind_tools` and the model-call adapter. This keeps the command-*definition* surface LangChain-free even though `Command` itself imports LangChain to build the tool (see [agent.md](agent.md), "LangChain as a primitive, not a framework"): before, `register_command` accepted a raw `BaseTool`, leaking LangChain into how you *define* commands; now the command-definition surface speaks `Command | Callable` only.
- **`register_command` takes exactly one argument: `fn: Callable[..., Any] | Command`.** A bare callable is auto-wrapped into a `Command` internally (the everyday convenience — name and description come from `__name__`/docstring); a `Command` is used directly. There are **no** `name`/`description` keyword arguments on `register_command` any longer — overriding either is expressed by constructing a `Command(fn, name=…, description=…)` and passing that. In practice every application/test call site is already the bare `register_command(fn)` form; the only site that overrode name/description was WICA's own control Command, which now builds a `Command` (see `cancel_command`).
- **`keep_if_busy` (default `False`) — whether this Command's wake is kept when its agent is busy.** Copied to the execution entry's `keep_if_busy` ([world.md](world.md)): a completion that arrives during a step runs one follow-up step instead of waiting for another trigger. Off for every application Command by default, so nothing changes for them; the talker's `ask_thinker` sets it ([talker-thinker.md](talker-thinker.md), "Requests").
- **A Command can read its own call id.** `wica.command.current_call_id()` returns the `call_id` of the execution the calling code runs in (a context variable the Agent sets for the Command's task; `None` outside one). For a Command that must name its own entry, as `ask_thinker` does: its call id is the request's id.
- **`Command` is where per-command options live.** `triggers_on_completion` (above) is the first; the deferred sync/async `mode` (see "Sync vs. async") and a custom result-rendering hook ([Open questions](#open-questions) #5) are natural `Command` fields when built — additive.
- **Names are unique and three are reserved.** `noop`, `next` and `cancel_command` belong to WICA (`noop` and `next` are tags of the model's text — see [agent.md](agent.md), "Output: tags in the model's text"). `Agent.register_command()` raises `ValueError` for any of the three and for any name already registered. The optional output Command's name is checked when it is set (`Agent.set_output_command`: a reserved name, or a name already registered as an application Command, raises `ValueError` and leaves the Agent unchanged — see [agent.md](agent.md), "Output wiring") and is then reserved too. In a pair the built-in operations are reserved too, on the agent that has them: `ask_thinker` on the talker, `answer_request`, `guide_talker`, `correct_talker`, `stop_talker_output` and `stop_talker_command` on the thinker ([talker-thinker.md](talker-thinker.md), "Built-in operations"); a single Agent reserves only the three. WICA's own `cancel_command` is attached by a private idempotent path used by `Agent.start()`, so a restart re-attaches it without ever replacing an application Command.

### `cancel_command` — the model aborting its own in-flight Command

A running Command is genuinely current state (its `agent:command:<call_id>` entry renders `running`), so the model can decide to abort one it previously issued. `cancel_command(call_id)` is a WICA-native control Command the Agent **auto-registers** (no app wiring, like the deferred `cancel_reaction`) — as a `Command(self._cancel_command_action, name=…, description=…)`, now that `register_command` carries no `name`/`description` kwargs — and implements directly over the same loop-thread cancellation path the framework already uses (`Agent.cancel_command` — `stop()` cancels every Agent-owned task through the same loop-thread mechanism; see [agent.md](agent.md), "Concurrency and long-running Commands in v1"). It targets a running **output** (below) exactly like any other Command execution, which is one of the two ways in-flight speech is cut off (the other: speaking again — see [agent.md](agent.md), "One voice").

- **No new identifier.** The target is named by its `call_id`, which is **already visible** to the model: the World renders every command entry inside an `<entry key="agent:command:<call_id>" …>` envelope ([world.md](world.md)), so the `call_id` is on screen with no extra rendering. The Command reads it straight from there — the entry body is left unchanged. The handler is lenient: it accepts either the bare `call_id` or the full `agent:command:<call_id>` key (it strips the prefix), so a verbatim copy of the envelope key also works.
- **id-guarded no-op.** Cancelling a Command that has already finished, is not running, or never existed is a harmless no-op (the running-task lookup misses) — same guard as `Agent.cancel_command` and the World's TTL `expected_id` pattern. The Command's `result` reports which happened (`cancelling <call_id>` vs. a "not a running command" message), so the model gets feedback through the normal completion-observation path.
- **Uniform lifecycle — no special-casing.** `cancel_command` is dispatched, tracked, and observed exactly like any other Command: it gets its own `agent:command:<call_id>` entry that goes terminal and re-triggers. So a single cancel produces **two** triggers — the cancel Command's own completion and the target going `cancelled` — which the single-in-flight loop handles by its normal drop-and-leave-in-place rule (one is processed, the other's terminal entry waits to be observed; see [agent.md](agent.md), "Future improvements"). No new machinery.

`cancel_command` cancels a *Command*; the deferred `cancel_reaction` cancels an in-flight *reaction* — siblings, not the same Command. Only `cancel_command` is buildable in v1, where concurrent LLM calls don't exist yet but concurrent Commands do (a step dispatches async Commands and goes idle; a later step observes them still `running`).

### The output Command — what the model says to its user

The output Command is the generalized realization of the once-deferred `speak(text)` ([agent.md](agent.md), "Future improvements"): instead of a fixed `speak`, the **application sets whatever Command is its user-facing output channel** — TTS, a chat bubble, a robot's mouth — with `set_output_command`. It is **optional**: with none set, the model has no way to address a user and all its text is private.

**The model issues it by writing a tag, not by calling a tool.** The tag is named after the Command; its body is the text; its attributes are the Command's other parameters:

```python
async def say(text: OutputStream, emotion: Literal["happy", "sad", "neutral"] = "neutral") -> None:
    """Speak out loud to the people around you."""
    await tts.speak(text, style=emotion)

wica.set_output_command(say)   # the model writes: <say emotion="happy">Hello there!</say>
```

How the Agent parses the tag, delivers it, sequences several of them and records it is specced in [agent.md](agent.md) ("Output: tags in the model's text"). This section is what a Command must look like to be an output Command:

- **The first parameter receives the text**, and its annotation chooses how:
  - **`OutputStream`** — the output as it is written. `OutputStream` (exported from `wica`) is an async iterator of text pieces that ends when the tag's body ends; `await stream.read()` returns the whole body once it has ended, and `stream.text` is what has arrived so far. The Command is called at the output's first words and returns when the output is over. Cancelled part-way, it may set `stream.heard` to the text that was actually delivered: history then keeps that and not the whole body.
  - **`str`** (or no annotation) — the whole body, once the tag closes. The simple form, for an application that does not need the first words early.
- **Every other parameter is a tag attribute.** It must be annotated `str` or a `Literal` of strings, and **must have a default**: an attribute the model omits, misspells or gives a value outside the `Literal` falls back to the default and the text is still delivered ([agent.md](agent.md), "The parser is lenient"). The primer lists each attribute with its allowed values, so keep them few — every attribute is one more thing for the model to get right, and inline tags are where small models fail first.
- **The name is the tag name.** It must start with a letter and hold only letters, digits, `_` and `-`.
- **The description is taught.** The Command's description (the docstring) is included in the primer's output clause.
- **A callable, not an off-the-shelf tool.** The output Command is defined by a signature WICA reads; a `Command` wrapping a `BaseTool` is refused.
- **Its return value is the execution's `result`** (stringified; `None` reads as a plain "done").

`set_output_command` raises `ValueError` for anything above that does not hold, and for a reserved or already-registered name.

**The same Command can be a tool.** `set_output_command(say, as_tool=True)` binds it to the model as a tool, with `text` and the attributes as its arguments, and forces a tool call each step (`force=False` to leave it unforced). The signature rules above are unchanged, with one difference in effect: the attributes are tool arguments, so a value outside a `Literal` is rejected by `invalid_args` and the model asked again, where a tag falls back to the default. The first parameter still receives the text, whole. Which mode suits a model, and what changes with it, is in [agent.md](agent.md), "The output Command as a tool call".

**Why a Command at all**, when the body could simply be handed to a callback: the Command lifecycle is what makes output **observable** and **cancellable**. Each output runs as a tracked task with an `agent:command:<call_id>` entry that is `include_in_prompt=True`, so a later step *sees* "saying … (running)" and can cut it off with `cancel_command` — barge-in.

**`triggers_on_completion` is not read for the output Command.** Whether the end of an output wakes a step is the Agent's decision. In tag mode it is decided per response, by the model's `<next>` note, under `AgentConfig.max_next_steps` ([agent.md](agent.md), "Continuing after an output"). In tool mode the end of every spoken output wakes a step, ended by a `noop` call, under the same cap: an unconditional wake costs a second model call per utterance and is where runaway chains started, which the cap bounds.

### Doing nothing is not a Command

Declining to react is written in the model's text, as `<noop/>` — see [agent.md](agent.md), "The agent may choose not to act". With speech as a tag and silence as a tool call, models stopped reaching for the tool, so silence follows speech: in tool mode, where the output Command is a tool, a zero-argument `noop` tool is bound with it, and calling it is the decline. Either way it issues no Command and only the reaction record's `noop` flag reports it. The name `noop` is reserved.

## Removing a Command

An application whose agent gains and loses abilities while it runs needs to take a Command away, not only to add one. **`Agent.unregister_command(name)`** (mirrored on `Wica`) removes a registered application Command and rebinds the model to the remaining set.

- **What it refuses.** A reserved name (`noop`, `next`, `cancel_command`) or a name not registered raises `ValueError`, changing nothing. The output Command is not a registered Command: it is cleared with `set_output_command(None)`.
- **A call already issued runs to its end.** A step reads its binding once (see [agent.md](agent.md), "Response guards"), and a call the model issued against that binding runs the Command the binding held — even when it was removed while the model was still writing its response, and even when it was dispatched before the removal and is still running. Its entry goes terminal and its outcome reaches the model as for any other call. An application that wants such a call stopped cancels it (`Agent.cancel_command(call_id)`); removal does not, because a Command half done may leave the world in a state only its end repairs.
- **From the next step on it is unknown.** The next step's model is bound without it, and a call to it is an unknown Command: the `unknown_command` guard rejects the response and the model is told so (see [agent.md](agent.md), "Response guards").
- **History keeps the calls made to it.** Earlier calls stay in the history as they were made and are rendered as native tool calls, as before. Every provider accepts a tool call naming a tool it is no longer given: checked on 2026-12-12 against all five (`anthropic`, `openai`, `gemini`, `mistral`, `huggingface-hub`, the last also with the output as a tool) by a live case, `tests-e2e/test_wica.py`, which keeps checking it.
- **The name is free again.** It may be registered again, with the same or another function.

## Command execution as a World entry (event-driven)

Command execution is **stored in the World** — an in-flight Command is genuinely *current state* and fits the World's snapshot model ([world.md](world.md)). The lifecycle maps directly onto existing World primitives, with **no new machinery**:

- Register the command-execution entry (`agent:command:<call_id>`) with `triggers_llm_call=<the Command's triggers_on_completion>` (`True` for every Command by default — see "The `Command` object"; a name the model issued that matches no registered Command registers with `True` and then fails) **and** `trigger_condition_fn=lambda old, new: new.is_terminal() or new.wake` (`wake` is `False` on every version but a request's partial answer that asks to be told — see "CommandExecution value model"). Start/progress updates land in the entry (visible to any reader) but **fail the condition → no trigger**; only **complete/failed/cancelled** triggers a new Agent step.
- The `<call_id>` in the entry key is **minted by WICA**: the Agent numbers the tool calls it receives `c1`, `c2`, … in the order it receives them, over the Agent's whole lifetime (a restart does not reset the count), skipping a number whose `agent:command:c<n>` key is already registered. An output takes a number the same way, when it opens. The provider's tool-call id is **never** used as the `call_id`: it is a long opaque string (`toolu_01DcvdNLDUoW5…`, `call_9xK…`) that a model must copy back verbatim into `cancel_command`, and models get that wrong — Claude Haiku was seen dropping the `toolu_` prefix, so the cancel missed and the speech played on — while a short sequential id is hard to garble. The provider's id is kept separately on the history record (`CommandRecord.tool_call_id`) for reconstructing the native `tool_call`/`tool_result` pair (an output has neither: it is not a tool call). The model is pointed only at `call_id` (the entry's key and the `tool_result`'s fixed acknowledgement).
- **In a pair** ([talker-thinker.md](talker-thinker.md), "Command ownership and keys"): the counter is shared by both Agents (one per `Wica`), so a call id is unique across them; a thinker Command's entry has audience `"thinker"`; each Agent retires only its own terminal entries; and `cancel_command` cancels only its own agent's Commands (for the other agent's id it answers so and does nothing: "c7 is the talker's, not yours: cancel_command only cancels your own Commands"). An entry whose `CommandExecution.agent` is not the rendering Agent's own name is rendered with a leading `The talker's:`, so the thinker can tell the talker's Commands from its own; no other rendering changes.
- Mark it `include_in_prompt=True` so a *concurrent* step renders "navigate → running (task 7)" and can decide to cancel it before it finishes.
- On completion, the model continues via the **reconstruct path** (for a Command issued as a tool call; an output is in history as the tag the model wrote): at the next step the Agent re-renders the earlier Command from its durable, provider-neutral `CommandRecord` (name/args/`call_id`) as the model's **native `tool_call`**, paired with a **`tool_result`** — but that `tool_result` carries only a **fixed acknowledgement pointing at the command-execution entry** (`agent:command:<call_id>`), **never the outcome**. The provider pins a `tool_result` immediately after its `tool_use` (a `tool_use` can't be left dangling across turns), so it can only ever sit at the Command's *dispatch* site, not where the Command actually finished — and while the Command is still in flight, a `tool_result` present at all would read as "the call returned." So the **status and outcome are delivered by the command-execution entry itself, rendered as an observation** — `running` while in flight, terminal (`result`/`error`) at the step where the completion is observed — landing the outcome at the causally-correct point in history. Consequently the `agent:command:<call_id>` entry **is** rendered into the observation like any other entry (this drops the earlier skip-by-prefix rule). The native pair is reconstructed *only at render time*, inside the Agent's message adapter — the same place LangChain/provider blocks already live — never stored in history; the Agent renders the entry body with its own command serializer, passed via `render_entry`'s `serialize_fn` override, so the World stays command-agnostic and a **retired** entry still re-renders from its history snapshot (see [agent.md](agent.md), "Rendering to messages"). *(Rendering the Command as a `"Calling walk_to…"` assistant **text** line is deliberately avoided: a model shown that prose imitates it, emitting command descriptions as free text instead of real tool calls. The native `tool_call` keeps that fixed, and the running/terminal status rides an observation `<entry>` — a user-role block — so there is nothing for the model to imitate as its own output.)*

A response carrying several tool calls dispatches **all of them at once** — one running entry and one task each, created in the response's order, then run concurrently with no ordering or exclusivity guarantee between them (see [agent.md](agent.md), "Concurrency and long-running Commands in v1"); the runtime primer tells the model so, and that sequencing dependent actions means issuing the later one in a later step.

This is the **default execution model for all Commands**: uniform, event-driven, needs no per-command sync/async declaration, and keeps the "full World resend" cheap because fresh/archival rendering + prompt caching means only the completion entry (and any inputs that arrived meanwhile) miss cache.

### CommandExecution value model

The value stored in the entry is an immutable `CommandExecution` snapshot:

| Field | Description |
|---|---|
| `name` | The Command's name (the backing tool's name) |
| `args` | The arguments the model issued the Command with |
| `state` | `running` → `complete` \| `failed` \| `cancelled`. `is_terminal()` is true for anything but `running` — this is the predicate `trigger_condition_fn` checks so only a finished Command starts a new step |
| `result` | Stringified result on `complete`, else `None` |
| `error` | Error message on `failed`, else `None` |
| `agent` | The name of the agent that issued it: `"agent"`, or `"thinker"` in a pair ([talker-thinker.md](talker-thinker.md), "Command ownership and keys"). Default `"agent"` |
| `progress` | A partial result written while `running` (an `ask_thinker` request's partial answer), else `None`. Rendered after the running state |
| `wake` | Whether **this** update wakes the agent although the execution is still `running`. Set only on a partial answer the thinker asks to be told (`answer_request(…, wake=True)`); every other version has `False`, so every other Command still wakes only when terminal |
| `stopped_by`, `stop_reason` | Who cancelled it and why, when it was not its own agent (`"thinker"` and the reason given to `stop_talker_output` / `stop_talker_command`), else `None`. Rendered with the state: `— cut off by the thinker: <reason>`, `— cancelled by the thinker: <reason>` |

The fields after `error` keep their defaults for a single Agent, and their rendering adds nothing then: a single Agent's entries read exactly as before.

`CommandExecution` is **public API**, re-exported from `wica` alongside `CommandIssued`: a World-rendering consumer — a UI panel, a transcript, an application's per-entry display hook — recognizes a Command's execution entry by `isinstance(value, CommandExecution)` and reads its state, so the value model is part of the documented shape of a Command entry (first consumer: [gradio-contrib.md](gradio-contrib.md)).

## Generic call description (no command cooperation)

The Agent always has a Command's **name**, its **args** (from the call), and its **result** (stringified). So it can always describe an execution — `add(a=1, b=2) → 3` — with zero cooperation from the backing tool. A future per-registration rendering override could provide a nicer result summary, but no such hook exists in v1 and no Command cooperation is required.

Consequence for history ([agent.md](agent.md), "History record shape"): the durable record of a Command's *action* is the **neutral `CommandRecord`** (name/args/`call_id`); its *outcome* is the command-execution World-entry snapshot (`CommandExecution`) captured in a later Observation record — **not** raw provider `tool_use`/`tool_result` messages. At render time the Agent reconstructs the native `tool_call` from the `CommandRecord` (paired with the fixed-ack `tool_result`), and the outcome renders from the World-entry snapshot via the generic description above; both live only in the Agent's message adapter and are then discarded, never stored. History stays snapshots + neutral records.

## Sync vs. async (deferred optimization)

Both sync and async Commands are two inferences (a second pass is always needed to use a result), so async carries **no extra-inference penalty**. The only real difference: a fast Command *could* be handled inline (append `tool_result` to the frozen step array, native thread preserved) instead of ending the step and re-observing the whole World. This is a **latency optimization, not a behavioral change**, and is **deferred** — the uniform event-driven model above ships first.

When added, the sync/async decision is made **without annotating the Command**, via either (or both):

- **(a) Auto by latency (preferred):** `await` the Command inline with a short timeout (~1–2s). Returns in time → handle inline (native pair, sync). Exceeds it → detach: convert to the history-text line, register the running command-execution entry, end the step, resume on completion (async). The Command's *actual speed* decides, per invocation — no declaration.
- **(b) Optional registration flag:** `register_command(fn, mode="auto" | "sync" | "async")`, default `auto`. A one-word wrapper flag (not a tool change) to pin known cases (`walk_to` always async, `add` always sync).

## Cancellation reaches the task, not always the work

`cancel_command` (and the framework's own `Agent.cancel_command`, or the blanket cancellation `stop()` performs) cancels the **asyncio task** running the Command — it lands a `CancelledError` at the awaiting coroutine's next suspension point, flips the command-execution entry to `cancelled`, and re-triggers. That is prompt and reliable for the *bookkeeping*. Whether it stops the actual *work* depends on how the backing function is written:

- **Native `async` Command (has real `await` points).** Genuinely cancellable: `CancelledError` lands at an `await`, the coroutine unwinds, `finally` blocks run. This is the case the whole cancellation guarantee is built on.
- **Sync function.** WICA runs it — LangChain's `ainvoke` offloads a sync tool to a thread-pool executor, so it works and doesn't block the loop. But **Python cannot forcibly kill a thread** (no safe `Thread.kill`; the `PyThreadState_SetAsyncExc` hack can't interrupt a blocking C call — precisely the slow case you'd want to cancel). So on cancel the *awaiting task* unwinds and the entry reads `cancelled` immediately, while the **worker thread keeps running the sync function to completion in the background, its result discarded**. The cancellation is honest for the World, not for the CPU.
- **Cooperative sync function** (periodically checks a `threading.Event`/flag and returns early) is the way to make a sync Command actually stoppable without going async.

**Guidance:** prefer `async` for any Command that can run long enough to be worth cancelling; if it must be sync and long-running, make it cooperative. The only way to *forcibly* kill uncooperative blocking work is to run it in a **subprocess** (`terminate()`/`SIGKILL`), which trades away cheap in-process World access for serialized args/results — a deliberate escape hatch, not the default. This mirrors the same thread-can't-be-cancelled reasoning that bans `init_chat_model`'s local `huggingface` pipeline in [agent.md](agent.md) ("Provider-agnostic model, from config").

## Open questions

1. **Failure rendering.** How a *failed* Command renders in its command-execution entry (currently `Called explode() → failed: boom`) — whether that's rich enough, and how it reads alongside the fixed-ack `tool_result` that the reconstruct path pairs with the reconstructed `tool_call`.
2. **Mixed-speed parallel Commands (deferred sync path).** When one turn emits **multiple** (parallel) Commands of mixed speed, whether to detach all vs. return results for the fast ones inline plus acks for the slow — and the auto-latency timeout value.
3. **Stale-`id` handling.** What happens when a Command references a World entry `id` that no longer matches the entry's current `id` ([world.md](world.md) open question #1 flags this as "likely primarily a Commands-spec concern"). Since `id` advances on *every* `update()`, a stale reference is detectable after any change; the response policy (reject, re-observe, proceed) is unspecified.
4. **Generic command-activity listening.** A listener can't subscribe to "any Command" without knowing every `call_id` in advance, since `add_listener` needs a concrete key. One possible fix ([agent.md](agent.md) open question #5) is a persistent broadcast entry (`agent:command_activity`, `include_in_prompt=False`, `triggers_llm_call=False`) that the Agent overwrites on every status change. Not yet built.
5. **Custom result rendering.** Whether registration should accept an optional nicer-summary hook, and what its shape should be, is unspecified.
