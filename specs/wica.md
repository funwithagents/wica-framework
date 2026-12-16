---
code:
  - src/wica/wica.py
tests:
  - tests/test_wica.py
  - tests-e2e/test_wica.py
  - tests-e2e/test_fake_flows.py
---

# Wica (the facade)

**Status:** Implemented

## Purpose

`Wica` is the framework's **single entry point** — one object that stands up the whole system from a `WicaConfig` and exposes everything a consumer needs behind one surface. Without it, a consumer wires the internals by hand: hold the event loop, own a `World` on it, construct and configure an `Agent` against that World and loop, register commands, and juggle three separate instrumentation callbacks. `Wica` folds all of that into one class whose job is to own the loop and the `World` + `Agent` pair, wire them together, run their shared lifecycle, and surface the World's and Agent's `Event`s as one public, multi-subscriber instrumentation surface.

This is the "wrap all the APIs in WICA so it is the only interface" item — the consumer talks to `Wica` (and, for World-schema work, to `wica.world`), not to the framework's internals.

## Settled

### What `Wica` owns and exposes

A `Wica` instance owns exactly one `World` and, unless its config has no `agent` block, one `Agent`, constructed together and wired to each other (see "A `Wica` without an Agent" for the other case). Its surface:

| Member | Kind | Role |
|---|---|---|
| `Wica.init(config, *, coalesce_window=…, loop=…)` | classmethod | Build a `World` + `Agent` from a `WicaConfig`, wire them, return the `Wica`. The one construction path. It takes **no application content**: the persona and the output Command are set afterwards through the setters below, so the objects it references can themselves be built against the `Wica` (see "Output wiring is delegated"). |
| `wica.world` | attribute (`World`) | The owned World — the home for **all** World-schema work (`register`/`update`/`get`/listeners). Not duplicated onto `Wica`. |
| `wica.agent` | attribute (`Agent \| None`) | The owned Agent; `None` for a `Wica` without one. Directly reachable, but the common paths (command registration, lifecycle, instrumentation) are surfaced on `Wica` so a consumer rarely needs it. |
| `wica.start()` / `wica.stop()` | methods | The restartable shared lifecycle — start or pause the World and Agent together (see "Lifecycle"). |
| `wica.is_running` | attribute (`bool`) | Read-only flag; `True` between a successful `start()` and `stop()` (mirrors `world.is_running` — see [world.md](world.md), "Lifecycle"). |
| `wica.close()` | method | Permanently stop the instance and close its owned event loop. Idempotent; a closed instance cannot be restarted. |
| `wica.register_command(fn)` | method | Delegates to `agent.register_command` — mirrored onto `Wica` since it's part of the everyday setup flow. Takes one argument, `fn: Callable \| Command`; override name/description by passing a `Command(fn, name=…, description=…)` (see [commands.md](commands.md), "The `Command` object"). |
| `wica.set_persona_prompt(text)` / `wica.persona_prompt` | method / attribute | Delegate to the Agent's persona: the application's text that opens the system prompt, not configuration (see [agent.md](agent.md), "The persona"). |
| `wica.unregister_command(name)` | method | Delegates to `agent.unregister_command` — removes a registered Command; a call already issued runs to its end (see [commands.md](commands.md), "Removing a Command"). |
| `wica.add_prompt_section(name, text)` / `wica.update_prompt_section(name, text)` / `wica.remove_prompt_section(name)` / `wica.prompt_sections` | methods / mapping | Delegate to the Agent's prompt sections: named text placed after the persona, kept across every recomposition of the system prompt (see [agent.md](agent.md), "Prompt sections"). |
| `wica.set_output_command(fn, *, as_tool=False, force=True)` | method | Delegates to `agent.set_output_command` — sets (or, with `None`, clears) the output Command (`Callable \| Command`), the one channel through which the model addresses its user: the model writes a tag of that name in its text (or, with `as_tool`, calls it as a forced tool) and its text is delivered to the Command, as an `OutputStream` or a whole `str` by its signature (see [agent.md](agent.md), "Output: tags in the model's text"; [commands.md](commands.md), "The output Command"). With none set, all of the model's text is private. A single replaceable slot, hence `set_`, not `register_`. |
| `wica.add_response_guard(guard, *, name=None)` / `wica.remove_response_guard(name)` / `wica.response_guards` | methods / mapping | Delegate to the Agent's response guards (see [agent.md](agent.md), "Response guards"): remove a default guard by name, or — **experimental** — add an application guard. Mirrored for the same reason `register_command` is: it is setup. |
| `wica.on_world_trigger` | `Event[WorldEntry]` | The World's **raw** trigger — fires on every qualifying update, pre-coalescing (= `world.on_trigger`). |
| `wica.on_agent_trigger` | `Event[WorldEntry]` | The Agent's **filtered** trigger — fires once per trigger a run-to-completion step actually observes (= `agent.on_trigger`). |
| `wica.on_agent_prompt` | `Event[list[BaseMessage]]` | Fires with the exact rendered messages before each reaction's first model call (= `agent.on_prompt`). |
| `wica.on_agent_response_rejected` | `Event[ResponseRejection]` | Fires once per response attempt the response guards reject (= `agent.on_response_rejected`; see [agent.md](agent.md), "Response guards"). |
| `wica.on_agent_command` | `Event[CommandIssued]` | Fires with each Command the model issues, at dispatch time, and with each output once its body is complete (= `agent.on_command`). |
| `wica.on_agent_command_started` | `Event[CommandIssued]` | Fires once per Command when its execution starts — a tool call at dispatch, just before `on_agent_command`; an output at its first words, with an empty `text` (= `agent.on_command_started`). |
| `wica.on_agent_private_text` | `Event[str]` | Fires with the text the model wrote outside its output tags in a step, when non-empty: its private notes, which nobody hears (= `agent.on_private_text`). |
| `wica.on_agent_reaction_ended` | `Event[ReactionTrace]` | Fires once at the end of every reaction that started, whatever its outcome (= `agent.on_reaction_ended`; see [instrumentation.md](instrumentation.md)). |
| `wica.on_agent_trigger_dropped` | `Event[WorldEntry]` | Fires once per trigger that arrived while a reaction was in flight and lapsed before the follow-up step (= `agent.on_trigger_dropped`). |
| `wica.on_agent_command_ended` | `Event[CommandTrace]` | Fires once per dispatched Command when its terminal state is written (= `agent.on_command_ended`). |

The **asymmetry is deliberate**: command registration and output wiring are mirrored onto `Wica` because they're part of everyday setup, but the World's own API (registering and updating entries) stays on `wica.world`. Duplicating the entire World surface onto `Wica` would be churn with no payoff — `wica.world.register(...)` / `wica.world.update(...)` reads clearly and keeps `World` the single home for its own concept.

### Construction: `Wica.init`

`Wica.init(config: WicaConfig, …)` is the sole constructor. It:

1. Creates the single asyncio event **loop** the whole system runs on (or adopts one passed in — see "The event loop, restartable `start()`/`stop()`, and terminal `close()`").
2. Builds a fresh `World(loop)` (no global — see [world.md](world.md)).
3. Unless `config.agent` is `None` (see "A `Wica` without an Agent"), builds the `Agent` from `config.agent`, injecting the same `loop` and the owned World: `Agent(config.agent, world=self.world, loop=self._loop, coalesce_window=…)`. It then **surfaces the Events** rather than adapting hooks (below): `self.on_world_trigger = self.world.on_trigger`, `self.on_agent_trigger = self.agent.on_trigger`, `self.on_agent_prompt = self.agent.on_prompt`, `self.on_agent_command = self.agent.on_command`, `self.on_agent_private_text = self.agent.on_private_text`, `self.on_agent_reaction_ended = self.agent.on_reaction_ended`, `self.on_agent_trigger_dropped = self.agent.on_trigger_dropped`, `self.on_agent_command_ended = self.agent.on_command_ended`.

`init` **does not configure logging** — WICA is a library, so it only emits under the `wica.*` loggers and leaves handlers/levels to the embedding application (see [config.md](config.md), "Logging is not framework config").

The runtime values a config object should not express — `coalesce_window` and optionally a `loop` — are keyword arguments to `init`. The config carries provider/model/key/prompt; `init`'s kwargs carry runtime objects that must exist at construction (the loop cannot be injected later). **`init` takes no application callables.** The output Command is wired *after* construction through `set_output_command` (see "Output wiring is delegated"), for the same reason Commands are registered after construction: it is code, never configuration data, and the objects it references — a UI, a TTS engine — typically need the `Wica` (its World, its `Event`s) to be built. Taking it at `init` would force consumers into a construction cycle (build the output before the `Wica`, then attach the `Wica` to it later); the setter lets the consumer **build, then wire, then start**.

`init` takes an **already-created `WicaConfig`**, not a path. The caller may construct it directly or obtain it through `WicaConfig.from_dict` / `WicaConfig.from_json` / `WicaConfig.from_json_file` (see [config.md](config.md)). There is deliberately **no `Wica.from_json_file`**: a path-taking convenience would privilege one config source, save only one line, and hide the config object the caller often wants. For a dedicated file, startup remains two honest calls:

```python
config = WicaConfig.from_json_file(path)
wica = Wica.init(config, coalesce_window=0.2)
wica.world.register("speech_input", str, serialize_fn=…, triggers_llm_call=True)
voice = Voice(wica)                      # application object that needs the Wica to exist
wica.set_output_command(voice.say)       # the model writes: <say>Hello there!</say>
wica.register_command(dance)
wica.start()
```

### The event loop, restartable `start()`/`stop()`, and terminal `close()`

**`Wica` owns the one event loop and, while running, the daemon thread that runs it**, and injects that loop into both the `World` and the `Agent` (see [world.md](world.md), "The shared event loop"; [agent.md](agent.md), "The shared event loop"). This is the symmetry that makes the system easy to reason about: a **single background execution context with a single owner** — not a World-owned thread pool plus a separate Agent-owned loop bridged together. `World` and `Agent` are pure consumers of the injected loop; neither creates or tears down a thread of its own.

`World` and `Agent` share a symmetric `start()`/`stop()` lifecycle, and `Wica` drives both plus the loop thread:

- **`wica.start()`** → create and start a fresh loop thread for this running cycle (if `Wica` owns the loop), then `world.start()`, then `agent.start()`. Calling it while already running is an idempotent no-op.
- **`wica.stop()`** → `agent.stop()`, then `world.stop()`, then stop + join the current loop thread (if `Wica` owns it). The loop itself stays open so the same World and Agent can reuse it. Calling it while stopped is an idempotent no-op.
- **`wica.close()`** → `stop()`, then close the owned loop. It is the terminal resource-release operation; it is idempotent, and a later `start()` raises `RuntimeError("Wica is closed")`. An injected loop remains caller-owned and is never closed.

**Order matters and teardown is the reverse of startup.** The loop must be running before the World dispatches or the Agent attaches its trigger handler; and the Agent receives its cancellation request while the World is still running. When `stop()` is controlled from outside the shared loop (including the owned-loop default), Agent cancellation is drained before the World stops, so Command cancellation can write `CommandExecution(state="cancelled")` back through `world.update`. When `stop()` is invoked on the injected loop itself, it cannot synchronously drain that same loop: cancellation is requested before the World stops and unwinds on subsequent loop turns (see [agent.md](agent.md)). So the ordering remains loop→World→Agent to start, Agent→World→loop to stop, without promising that application work finishes normally.

**Injected loop.** `Wica.init(config, …, loop=…)` accepts an existing loop for an app that already runs one; then `Wica` does not own the thread, and `start()`/`stop()`/`close()` leave the loop itself alone (only attaching/detaching World and Agent). The batteries-included default — no `loop` passed — has `Wica` create the loop and run it in a fresh daemon thread for each running cycle.

**Shutdown from the loop thread.** For an **owned** loop, `stop()` and `close()` called from that loop's own thread — from a Command (the output Command included) or an Event subscriber — raise `RuntimeError` **before changing any state**; the system keeps running. A synchronous facade must join its thread, and there is no correct synchronous answer on that thread. To stop from inside the loop, hand the call to another thread (e.g. `threading.Thread(target=wica.stop).start()`). The injected-loop behavior described above (a same-thread `stop()` requests cancellation and returns) is unchanged.

**A non-running injected loop is rejected at `start()`.** `start()` with an injected loop that is **not running** raises `RuntimeError` (in addition to the existing closed-loop check): World dispatch and the Agent's trigger shim need a running loop, so accepting a stopped one would queue callbacks forever.

**Lifecycle is restartable.** `start()` → `stop()` → `start()` is supported on the same instance. A Python `threading.Thread` is one-shot, so an owned Wica creates a new thread object on every `start()`; the shared asyncio loop stays open and keeps the stable World/Agent references valid. Registrations, current World values, instrumentation subscriptions, Commands, and Agent history persist across the pause. `Agent.stop()` requests cancellation of all Agent-owned work; for an owned loop it also drains cancellation before stopping the current loop thread so pending tasks cannot be frozen into the next cycle. `World.stop()` cancels TTL timers; `World.start()` restores them against the retained values and their original update timestamps (an already-expired value resets on restart). Use `close()` only when no later restart is intended.

### `wica.world` / `wica.agent` are borrowed references

`Wica` **owns** its World and Agent; the public `wica.world`/`wica.agent` attributes are **borrowed references, valid only for the life of the `Wica`**. A consumer uses them while the `Wica` is alive and discards them with it — the same contract as a file object obtained from a context manager. While stopped, reactive mutation through `world.update()` raises `RuntimeError("World is not running")` (see [world.md](world.md), "Lifecycle"). Schema operations and reads remain deliberately unguarded for inspection; `start()` makes the same borrowed World and Agent live again. After `wica.close()`, the references are inspection-only and the Wica cannot be restarted.

Because the objects never change identity within one `Wica`'s life (there is no in-place reset that swaps them — see below), plain attributes are correct: a cached `wica.world` reference never goes stale *while the Wica is running*. Accessor methods would only earn their keep if the objects were swapped under the caller, which the recreation model avoids.

### Command registration is delegated

`wica.register_command(fn)` forwards verbatim to `agent.register_command` ([agent.md](agent.md)) — one argument, `fn: Callable | Command`, no `name`/`description` kwargs (override via `Command(fn, name=…, description=…)`; wrap an off-the-shelf tool as `Command(tool)` — see [commands.md](commands.md), "The `Command` object"). It's mirrored onto `Wica` because registering the agent's capabilities is part of every setup. `wica.unregister_command(name)` forwards the same way, and so do the persona (`set_persona_prompt`, `persona_prompt`) and the prompt sections (`add_prompt_section`, `update_prompt_section`, `remove_prompt_section`, `prompt_sections`): an application that adds an ability with its Commands adds its text with it, and takes both away together. Everything else command-related (the auto-registered `cancel_command`, execution-as-World-entry) stays entirely inside the Agent.

### Output wiring is delegated

`wica.set_output_command(fn, *, as_tool=False, force=True)` forwards verbatim to `agent.set_output_command`; the rules (validation of the name and the signature, prompt recomposition, `None` to clear) are specified in [agent.md](agent.md), "Output wiring", and `Wica` adds nothing to them. It is mirrored onto `Wica` for the same reason `register_command` is: wiring the output channel is part of every setup, and it is done at the same point of the flow. It is the only output wiring there is: the model speaks by writing the output Command's tag in its text, and there is no separate sink for the rest of its text, which is private and observable on `on_agent_private_text`.

- **It is a setter of a single slot, not a registration.** An Agent has at most one output Command; calling the setter again replaces the previous value, and `None` clears it. Hence `set_`, not `register_`.
- **Wire before `start()`.** The setter accepts a call at any time, but the intended flow is build → wire → start, which is also the only flow the demo uses. Set while running, the new output Command and the recomposed prompt apply from the next step; a step already in flight keeps the ones it started with. The model binding is untouched: the output Command is not a tool.
- **Ordering is the point.** Because it is not a constructor argument, a consumer can build the `Wica` first, build the objects that need it (a UI that reads its World, a voice that writes to it), and only then hand those objects' callables to the `Wica`. The conversation demo is the reference for this order (see [conversation-demo.md](conversation-demo.md), "Composition: build, then wire, then start").

### `Event`s are surfaced, not adapted

The World and the Agent each own their instrumentation as `Event`s (see [world.md](world.md), "The trigger — the `on_trigger` Event"; [agent.md](agent.md), "Instrumentation"). `Wica` doesn't wrap or adapt them — it **surfaces the same objects**, so subscribing on `Wica` is subscribing on the underlying World/Agent:

| `Wica` attribute | is | Signal |
|---|---|---|
| `wica.on_world_trigger` | `world.on_trigger` | `Event[WorldEntry]` — **raw** trigger, every qualifying update (pre-coalescing) |
| `wica.on_agent_trigger` | `agent.on_trigger` | `Event[WorldEntry]` — **filtered** trigger, per trigger a step observed |
| `wica.on_agent_prompt` | `agent.on_prompt` | `Event[list[BaseMessage]]` — the rendered messages before each reaction's first model call |
| `wica.on_agent_response_rejected` | `agent.on_response_rejected` | `Event[ResponseRejection]` — once per response attempt the response guards reject |
| `wica.on_agent_command` | `agent.on_command` | `Event[CommandIssued]` — each Command issued, at dispatch; each output, once its body is complete |
| `wica.on_agent_command_started` | `agent.on_command_started` | `Event[CommandIssued]` — once per Command when its execution starts |
| `wica.on_agent_private_text` | `agent.on_private_text` | `Event[str]` — the text the model wrote outside its output tags in a step, when non-empty |
| `wica.on_agent_reaction_ended` | `agent.on_reaction_ended` | `Event[ReactionTrace]` — once at the end of every reaction that started, whatever its outcome |
| `wica.on_agent_trigger_dropped` | `agent.on_trigger_dropped` | `Event[WorldEntry]` — once per trigger kept during a reaction that lapsed before the follow-up step |
| `wica.on_agent_command_ended` | `agent.on_command_ended` | `Event[CommandTrace]` — once per dispatched Command when its terminal state lands |

**Two triggers, on purpose.** `on_world_trigger` and `on_agent_trigger` are kept distinct because they answer different questions: the World's is "an input qualified to wake the agent" (fires even for triggers that later lapse while kept during a step); the Agent's is "a step actually processed this trigger." A consumer showing every incoming input uses the former; one showing only what the robot reacted to uses the latter. The demo uses `on_agent_trigger` for its input panel (matching today's behavior).

**`CommandIssued`** is a small frozen dataclass (`name: str`, `args: dict[str, Any]`, `call_id: str`) — a named, evolvable payload preferred over a bare `(name, args)` tuple. `call_id` names the Command's `agent:command:<call_id>` World entry, and the Event fires once that entry is registered, so a subscriber can attach a per-key listener to follow the execution; for an output the entry is already `running` by then (see [agent.md](agent.md), "Instrumentation"). It is defined in `agent.py` (the Agent emits it) and re-exported from the package. A response that does nothing (`<noop/>`) issues no Command and fires nothing on `on_agent_command`: the reaction record's `noop` flag reports it.

**No `Wica`-level adapters or guards.** Because each signal is already an `Event`, `Wica` holds a reference and nothing more — no `emit` shims, no payload adapters. Subscriber isolation is provided by `Event.emit` itself (catch-log-continue — see [events.md](events.md)), uniformly for every `Event` in the system, so neither `Wica` nor the Agent needs a guard of its own. The prompt Event carrying `list[BaseMessage]` (a LangChain type) lives naturally on the Agent, the framework's LangChain I/O boundary, and does not leak into the `Event` primitive, which stays a pure project-agnostic leaf.

### A `Wica` without an Agent

The `agent` block of the config is optional ([config.md](config.md), "A config without an `agent` block"). Without it, `Wica.init` builds **no Agent**: the `Wica` is the World, the loop and their lifecycle, and something else drives it — a reasoning engine of another kind, built by the application over `wica.world` on the same loop (a session held on a realtime speech server, for instance, where the model is not called from this process). `Wica` stays the single entry point and the owner of the World in both cases; what varies is what reacts to it.

- **`wica.agent` is `None`.** No model is built, no provider package is imported and no key is resolved: `init` cannot raise `MissingSecretError`.
- **The lifecycle covers the loop and the World alone.** `start()` starts the owned loop thread, then the World; `stop()` stops the World, then the thread; `close()`, `is_running`, the restart, the injected loop and the rejection of a shutdown from the loop thread are as specified above. Starting and stopping what drives the World is the application's: after `wica.start()`, before `wica.stop()`, so that it can still write to the World while it stops.
- **The agent Events exist, and are the `Wica`'s own.** `on_agent_trigger`, `on_agent_prompt`, `on_agent_response_rejected`, `on_agent_command`, `on_agent_command_started`, `on_agent_private_text`, `on_agent_reaction_ended`, `on_agent_trigger_dropped` and `on_agent_command_ended` are fresh `Event`s of the same payload types, created by the `Wica` instead of surfaced from an Agent. **Whatever drives the World emits on them**, with the meaning the table of "`Event`s are surfaced, not adapted" gives each, so what subscribes to a `Wica` (a panel, a latency collector, a tester's timeline) reads either kind of `Wica` the same way. The payloads are the public records ([instrumentation.md](instrumentation.md): `TriggerTrace`, `ReactionTrace`, `CommandTrace`; `CommandIssued`), built by the emitter. An Event nobody emits on stays silent: a driver emits those that mean something for it. `on_world_trigger` is the World's, unchanged.
- **The Agent's setup methods raise.** `register_command`, `unregister_command`, `set_persona_prompt`, `add_prompt_section`, `update_prompt_section`, `remove_prompt_section`, `add_response_guard`, `remove_response_guard` and `set_output_command` raise `RuntimeError("this Wica has no Agent: …")`, the message naming the method. They are not turned into no-ops: a Command registered nowhere would be a silent loss. The application registers them on what it built instead.
- **The read-only mirrors are empty.** `persona_prompt` is `""`; `prompt_sections` and `response_guards` are empty mappings. Reading is harmless and lets a consumer that only displays them work unchanged.
- **Nothing is reserved in the World.** The `agent:command:<call_id>` entries and `cancel_command` are the Agent's ([commands.md](commands.md)); without one, the World holds only what the application registers. A driver that shows its Commands' executions the same way registers such entries itself.

What `Wica` does **not** do here: it does not take the other engine as an argument, does not start or stop it, and does not forward the setup methods to it. That is a possible later step (open question 6); this section only makes the `Wica` usable without its own Agent.

### Reset is recreation, not restart

There is **no `wica.reset()` and no `reset_world()`**. Restarting preserves state; "reset everything" is expressed by closing the `Wica` and building a new one:

```python
wica.close()
wica = Wica.init(config, …)   # re-run the setup: register entries, wire output, register commands, start
```

This was a deliberate simplification. An in-place `reset()` had to answer "what state survives?" (registered entries? commands? history?) and either swap the owned objects (forcing accessor methods so held references don't go stale) or clear them in place (adding a `World.reset()` with subtle timer and loop re-wiring). Recreation sidesteps all of it: the consumer's own setup code is the single source of truth for reconstruction, nothing needs to be "remembered" inside `Wica`, and the objects never change identity mid-life so `wica.world`/`wica.agent` can stay plain attributes. The cost — re-running setup after a reset — is exactly the code the consumer already wrote to stand the system up the first time.

## Open questions

These are deferrals, not blockers to what's specified above.

1. **Multiple `Wica` instances.** Because World is not a singleton (see [world.md](world.md)), several `Wica` instances are *structurally* possible — each owns its own World/Agent, with no shared global. Whether multi-instance is a *supported, tested* configuration (e.g. two independent agents in one process) is not yet exercised; today's one-Agent-per-World design still frames the implementation. The facade doesn't prevent multiple instances; it just isn't validated for them yet. *Validated since by `wica.testing`'s tester `Wica` driving a SUT `Wica` on two loops ([wica-tester.md](wica-tester.md); `tests/testing/test_scripted_tester.py`).*
2. **Raw-model injection — available at the `Agent` layer.** `Agent.__init__` takes an optional `model=` override: config builds the model unless a bespoke `BaseChatModel` is passed (see [agent.md](agent.md), "Provider-agnostic model, from config"). `Wica.init` deliberately does **not** surface it — the facade stays config-only (provider/model/key/prompt from the file); a caller needing a raw model constructs the `Agent` directly. Whether the facade should ever expose it is left open, but no facade-level case has appeared.
3. **Context-manager sugar.** `Wica` could implement `__enter__`/`__exit__` (calling `start()`/`close()`) so `with Wica.init(config) as wica:` reads naturally. Deferred as pure ergonomics on top of the explicit lifecycle methods.
4. **Config-driven World/Command wiring.** World-entry schema and Command registration remain **code**, run against `wica.world`/`wica.register_command` after `init` — a JSON file can't express the callables involved (see [config.md](config.md), open question #3). If a future config ever seeds part of the World, `Wica.init` is where that would be applied.
5. **Async shutdown.** `astop()`/`aclose()` coroutines that a Command or subscriber could `await` to stop the system from the loop thread are a possible addition; deferred until a consumer needs it — today the rule is "reject on the owned loop thread" (see "Shutdown from the loop thread").
6. **A `Wica` that builds another kind of agent.** Today a `Wica` either builds the framework's `Agent` or none, and an application that drives the World with another engine builds it beside the `Wica` and calls it directly for what the setup methods do ("A `Wica` without an Agent"). Whether `Wica` should take such an engine behind one interface — the setup methods forwarded to it, its lifecycle driven with the World's, the Events surfaced from it as the Agent's are — is deferred until one has been built and used this way: the interface is then read off two real implementations.
