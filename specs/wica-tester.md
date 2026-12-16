---
code:
  - src/wica/testing/__init__.py
  - src/wica/testing/probe.py
  - src/wica/testing/harness.py
  - src/wica/testing/report.py
  - src/wica/testing/tester.py
  - src/wica/testing/scenario.py
  - src/wica/testing/checks.py
  - src/wica/wica.py
  - src/wica/world.py
  - src/wica/agent.py
  - src/wica/command.py
  - src/wica/instrumentation.py
  - tests-e2e/support.py
  - tests-e2e/conftest.py
tests:
  - tests/testing/test_probe.py
  - tests/testing/test_harness.py
  - tests/testing/test_report.py
  - tests/testing/test_scripted_tester.py
  - tests/testing/test_scenario.py
  - tests/testing/test_checks.py
  - tests-e2e/test_tester_flows.py
  - tests-e2e/test_wica.py
  - tests-e2e/test_fake_flows.py
---

# WicaTester

**Status:** Stable

## Purpose

A toolkit for testing a `Wica` instance **through its own World**: a **Probe** that connects to the system under test, a **Harness** that records a timestamped timeline and derives measurements from it, and **drivers** that decide what happens next — a Python test, a scripted fake model, or a live model playing a user. The name comes from the fullest form: the **WicaTester**, a *second* `Wica` whose shape is the mirror image of the one under test, acting on it through Commands and perceiving it through Inputs.

Today the full-loop tier ([testing.md](testing.md)) hand-rolls its observation each time — `wait_until`, `find_command_entry`, per-key listeners, a `RecordingSink` copied across three files — and records nothing about *when* things happened. The toolkit replaces that boilerplate with one observation layer and adds what a hand-written test never has: reaction latencies, dropped-input detection, cost per turn and a report, with no change to what the test asserts.

The background survey, the comparison with the field and the brainstorm minutes live in `analysis/_wica-tester-study.md` (local working notes, not committed); this spec records the settled design. The framework changes the toolkit needed shipped first (plans `202609131341` and `202609141552`), so everything below builds on the public surface as it is.

## Settled

### Vocabulary: SUT, mirror, drivers

The `Wica` under test is the **SUT**. Its World has *Inputs* (entries the application updates) and its Agent issues *Commands*. The tester's shape is the SUT's mirror image, expressed with nothing but WICA's own Inputs and Commands vocabulary:

| SUT side | Tester side |
|---|---|
| Input entry `speech_input` (application writes it) | Command `set_speech_input(value)` → `sut.world.update("speech_input", value)` |
| A Command the model issues, or an output (one tag of its output Command) | Input entry `sut:action` / `sut:output`, fed from the SUT's Events |
| A Command outcome (`agent:command:<call_id>` going terminal) | Input entry update the tester observes |
| The model's private text (what it writes outside its output tags) | Input entry `sut:reasoning`, visible, non-triggering |

Nothing is needed on the SUT side beyond what every application already registers. Names are **read from the SUT** (`world.keys()`, `agent.commands`, `agent.output_command_name`), never assumed: the toolkit knows no application Command by name.

Three **drivers** sit on top of one wiring (see "Drivers"): a Python test calling the toolkit directly, a scripted-fake tester `Wica`, and a live-LLM tester `Wica`. The first two are deterministic regression tools; the third is exploratory.

### What the framework provides (and what it deliberately does not)

The Probe connects through public surface only:

- `sut.world.update(key, value)` is thread-safe from any thread; listeners and `on_trigger` dispatch on the SUT's loop. Two `Wica` instances therefore talk in both directions with no bridge: a tester listener runs on the SUT loop and calls `tester.world.update(...)`, which hops to the tester loop itself. WicaTester is the validating case for multi-instance ([wica.md](wica.md) open question #1); the first `Done` plan closes that question.
- **Schema enumeration**: `world.keys()` and `world.get_config(key)` (`WorldEntryConfig`: declared `type`, `triggers_llm_call`, serializers) give one `set_<key>` Command per SUT Input with the right argument type; `agent.commands` (read-only mapping) plus `Command.tool` give each Command's description and args schema; `agent.output_command_name` names the conversational channel, which is not among `agent.commands` (the output Command is not a tool — [agent.md](agent.md), "Commands").
- **Instrumentation Events** on the facade — `on_world_trigger` (raw), `on_agent_trigger` (observed), `on_agent_prompt` (rendered messages), `on_agent_command` (`CommandIssued(name, args, call_id, is_output)`: for a Command issued as a tool call, fired once the `agent:command:<call_id>` entry is registered so a per-key listener can be attached immediately; for an output, fired once its body is complete, with its whole `text`), `on_agent_command_started` (the same payload when a Command's execution starts — a tool call at dispatch, just before `on_agent_command`; an output at its first words — with its entry registered and its `running` value not yet written: the seam a per-key listener follows any Command's whole life from), `on_agent_private_text` (what the model wrote outside its output tags), `on_agent_command_ended` (the `CommandTrace` of every call's end, an output's included), and `on_agent_reaction_ended`, whose record's `noop` flag is the only report of a declined reaction ([agent.md](agent.md), "The agent may choose not to act").
- **Per-Command re-trigger control**: `Command(fn, triggers_on_completion=False)`.
- **What the toolkit would otherwise infer, as fields** ([instrumentation.md](instrumentation.md)): `is_output` on `CommandIssued` and `CommandTrace` says a call is an output; `CommandTrace.triggers_step` says whether a call's end triggers a step (a tool call's `triggers_on_completion`, an output's granted `<next>` wake, never a cancelled output); `ReactionTrace.noop` says the model declined — it delivered no output and issued no tool call. The toolkit reads these and reproduces none of the Agent's decisions: it never compares a name with `output_command_name` to find an output, never reads a position in `command_call_ids`, never asks the Agent whether an end wakes a step, and never reconstructs a state from an entry's previous version.
- `provider: "fake"` ([fake-provider.md](fake-provider.md)) scripts either side.

Three things stay on the tester's side, by design:

| Need | Why no framework change |
|---|---|
| The SUT's transcript (`Agent._history` is private) | `on_agent_prompt` yields the exact rendered messages of every step; the Harness records them. |
| Timestamps on Events | The **framework** stamps them ([instrumentation.md](instrumentation.md)): every reaction ends with an `on_agent_reaction_ended` record carrying the phase stamps, every Command with an `on_agent_command_ended` record, and a trigger that lapsed while waiting fires `on_agent_trigger_dropped`. The Harness reads those stamps for every latency measure and stamps only its *own* actions on arrival. (Reversed on 2026-09-16 — before that the Harness stamped `time.monotonic()` itself and inferred step boundaries from event order.) |
| Detecting an input that never reached a step | The Agent keeps a trigger that arrives during a step for the follow-up step, and reports one that lapsed meanwhile on `on_agent_trigger_dropped` ([agent.md](agent.md), "Triggers that arrive during a step"); the Harness reports the count as **dropped inputs**. |

The toolkit never replaces the application's output Command, the single slot the application owns. An output is observed like any Command — `on_agent_command_started`, `on_agent_command` and its `agent:command:<call_id>` entry — and private text through `on_agent_private_text`.

### Architecture: three layers, one wiring

```
                     ┌──────────────────────── WicaTester ────────────────────────┐
                     │                                                             │
   scenario ──────►  │  Driver          Harness                     Probe          │
   (script / text)   │  ─ Python test   ─ timeline recorder         ─ mirror       │        ┌───── SUT ─────┐
                     │  ─ fake Wica     ─ latency metrics           ─ Commands ────┼──update─►  world        │
                     │  ─ live-LLM Wica ─ expectations / issues     ─ Inputs   ◄───┼──events──  agent       │
                     │                  ─ report                                   │        └───────────────┘
                     └─────────────────────────────────────────────────────────────┘
```

The three are separable and stay separate: the Probe is policy-free wiring, the Harness is measurement and expectations, and a driver only decides what to do next.

### Probe — the connection

`Probe(sut: Wica, *, commands=None, output_command_name=None)` inspects the SUT once. A SUT without an Agent of its own ([wica.md](wica.md), "A `Wica` without an Agent") is followed the same way, through the agent Events whatever drives its World emits; since no Agent holds them, its Commands and the name of its output Command (a name, or a callable read each time) are given here, and are empty and `None` when not. Given with an Agent, they replace what the Agent says. `TestRun` takes the same two and hands them to its Probe. It exposes:

- `inputs`: the SUT entries the tester may write, each as `set(key, value)`; validation against the declared `type` is `sut.world.update`'s own.
- `commands`: the SUT's registered Commands (name, description, args schema), minus the WICA-native `cancel_command`; and `output_command`, the name of the SUT's output Command (`None` when it has none), which is not one of them.
- One normalized stream of **`SutEvent`** records from subscriptions on ten facade Events (all but `on_agent_response_rejected`) and on each `agent:command:*` key as it appears: `input_written`, `trigger_raw`, `trigger_observed`, `trigger_dropped`, `prompt` (message count and rendered size, optionally the text), `command_issued`, `command_state` (running / complete / failed / cancelled, with result or error — one record per state *change*: an output's entry, written `running` again when its text is complete, gives one `running` record), `command_ended` (carrying the framework's `CommandTrace`, `is_output` and `triggers_step` included), `private_text`, `reaction_ended` (carrying the framework's `ReactionTrace`, `noop` flag included). `command_issued` and `command_state` records carry **`is_output`**, as the framework reported it for that call. Every record is stamped on arrival with the framework's wall clock (`wica.instrumentation.now()`, as POSIX seconds), so a Harness action and a framework record subtract.

**The stream is causally ordered.** Every Probe handler runs on the SUT's loop thread, the per-key `agent:command:*` listener included — it is registered as an *async* listener, which the World runs as a loop task queued before the trigger the same write emits, whereas a sync listener is offloaded to the World's thread-pool executor and can be delivered after the events its state change caused. So a Command's `complete` record always precedes the step its completion triggers, which the Harness watermark relies on: an expectation on that state followed by one on the step's text never skips the text.

**Every Command is followed from its start.** `on_agent_command_started` fires when a Command's execution starts — a tool call at dispatch, an output at its first words — with its entry registered and its `running` value not yet written, so the Probe attaches its per-key listener there and records `command_state(running)` as it happens, then the terminal state; `on_agent_command` adds the `command_issued` record once the body is complete, with the whole `text`. Where that report falls among the state records is the loop's order: only each state's own order is guaranteed. A Probe attached while an output is already open (it missed the opening) follows it from its `command_issued` report, recording the state the entry is in then. A record whose `is_output` is set is an **output**; that is how expectations, waits and checks below tell speech from action — never by comparing a name with `output_command`.

The Probe does not know whether a script or a model is driving.

### Harness — timeline, metrics, expectations, report

`TestRun` owns a **timeline**: every `SutEvent` and every tester action, stamped on arrival. The measurements come from the framework's reaction and Command records ([instrumentation.md](instrumentation.md), "Metrics"), which the Probe forwards as `reaction_ended` / `trigger_dropped` / `command_ended` events; the Harness pairs them with its own actions and adds the distributions. The "derived from" column below names the pairing, no model involved:

| Metric | Derived from |
|---|---|
| **Reaction latency** — input written → the first words of an output, or the first Command | `input_written` → the `first_output_at` of the reaction it triggered, else that reaction's end when it dispatched a Command (core's `reaction_latency`) |
| **Think time** — trigger observed → prompt → first Command | `trigger_observed` → `prompt` → `command_issued`; the `prompt` → `command_issued` slice is pure model latency |
| **Coalescing delay** | `trigger_raw` → `trigger_observed` for the same `(key, id)` |
| **Dropped inputs** | `trigger_raw` with no matching `trigger_observed`: an input kept during a step that lapsed before the follow-up step |
| **Command duration** | `command_state(running)` → terminal |
| **Barge-in responsiveness** | new `input_written` while an output runs → that output's `cancelled` state, whether `cancel_command` or a new utterance cut it off |
| **Steps per user turn** (cost) | `prompt` count between two `input_written` |
| **Token usage** (cost) | `ReactionTrace.usage`, input and output tokens per reaction |

The metric keys of the report are core's measure names (`reaction_latency`, `model_latency`, `time_to_first_content`, `time_to_first_output`, `generation_time`, `coalescing_wait`, `busy_time`, `command_duration`, `reactions_per_input`, `input_tokens`, `output_tokens`), plus the two the Harness alone can pair with its own actions (`steps_per_turn`, `barge_in`), and the dropped count.

**Latency is a measure, not a threshold.** The Harness records distributions (min, median, p95 per metric) for analytics and model-to-model comparison; a scenario *may* add a threshold as an expectation (`expect_latency`), and no threshold is ever a built-in default.

**Expectations wait, with a timeout**, over the timeline and the mirror World. They scan forward from a **watermark**: `set()` moves it to the end of the timeline as it stands *before* the write (the SUT may react before `set()` returns), and a matched expectation moves it past the match, so a sequence of expectations never re-matches an earlier event and repeating one means "the next one". On `TestRun` they are plain blocking calls (a pytest calls them from its own thread, never from the SUT's loop thread); as tester Commands they are async wrappers that run the same blocking call off the tester's loop (`asyncio.to_thread`), so a waiting expectation never blocks the tester's own World. The family: `expect_action(name, where=…, state=…, within=…)`, `expect_output(contains=…, within=…)`, `expect_private_text(contains=…, within=…)`, `expect_no_action(name, for_=…)`, `expect_world(key, equals=…)`, `expect_latency(metric, p95_below=…)`. Each completes with a pass/fail **finding**. Beside them, **`wait_for(condition, within=…)`** is the pacing call — `"idle"`, `"ready"`, `"speaking"`, `{"running": name}`, `{"seconds": n}`, as "Scenarios" defines them — whose timeout fails like an expectation (a `wait` finding, so a reader knows it was pacing); it does not move the watermark. `expect_output` matches an output whatever the output Command's name; `contains` is matched against the output's `text`, which every output carries, unless the scenario names one of its attributes instead. It holds once the output is reported, that is once its body is complete. The same functions serve every driver: a pytest calls them directly on `TestRun`, a fake script or a live model calls them as tester Commands.

The **report** is a dataclass serializable to JSON and Markdown: scenario, both sides' configs, the timeline, the metrics summary, the outcome (`completed` or `failed`, with the step that stopped it), findings (from expectations, then from checks), issues (soft, model-reported), and a verdict. `report.ok` — completed and every check held — is what a pytest asserts.

### Scenarios — input, wait, expect, check

A **scenario** is a fixed user written as data: one JSON file, named by its stem, holding a flat list of **steps**. Each step is exactly one of four kinds, so what the user does, when they do it, what must happen and what is judged afterwards never mix:

| Kind | Example | Runs | When it does not hold |
|---|---|---|---|
| `input` | `{"input": {"speech_input": "Stop!"}}` | at once: the user writes one Input | — the user acting |
| `wait` | `{"wait": "idle"}`, `{"wait": "ready"}`, `{"wait": "speaking"}`, `{"wait": {"running": "dance"}}`, `{"wait": {"seconds": 2}}` | blocks until the condition holds (`"within"`, default 60 s) | the run **stops as failed**: the SUT never reached the state the script needs |
| `expect` | `{"expect": {"action": "dance"}, "within": 20}` | blocks until it holds (`"within"`, default 30 s) | the run **stops as failed** |
| `check` | `{"check": "cancels_when_asked"}`, `{"check": {"acts_when_asked": "dance"}}` | after the run, over the finished timeline | nothing during the run: a **result** — held or broken |

```json
{
  "name": "commands",
  "description": "The demo's own actions: a mood change while speaking, a dance stopped, a user walking up and away.",
  "checks": ["no_noop_on_input", "no_failed_reactions", "no_colliding_cancel"],
  "steps": [
    {"input": {"speech_input": "Hi!"}},
    {"wait": "speaking"},
    {"wait": "ready"},
    {"input": {"emotion": "happy"}},
    {"check": "quiet_on_background_change"},
    {"wait": "idle"},
    {"input": {"speech_input": "Please dance for me!"}},
    {"check": {"acts_when_asked": "dance"}},
    {"wait": {"running": "dance"}},
    {"wait": {"seconds": 2}},
    {"wait": "ready"},
    {"input": {"speech_input": "Stop!"}},
    {"check": "cancels_when_asked"},
    {"check": "answers_each_input"},
    {"wait": "idle"},
    {"input": {"closest_user": "u2"}},
    {"check": {"acts_when_asked": {"switch_user_tracking": {"user_id": "u2"}}}},
    {"wait": "idle"},
    {"input": {"closest_user": ""}},
    {"check": {"acts_when_asked": "switch_user_tracking"}},
    {"wait": "idle"}
  ]
}
```

**Input.** `{"input": {<key>: <value>}}`, exactly one key: the tester writes the SUT's Input through `TestRun.set`. It does not wait for anything; what follows it says what to wait for.

**Wait — pacing, always explicit.** Nothing is implicit: a scenario that wants the SUT to have finished before the next input writes `{"wait": "idle"}`. The conditions:

- `"idle"` — the SUT has finished reacting, read from the timeline with no timer: every write to a triggering Input seen (or dropped) by the Agent, every observed trigger consumed by a reaction that ended, every issued Command and output in a terminal state, and every end that triggers a step has had that trigger arrive (observed or dropped), so the step an end wakes is not missed in the gap between the two events. Which ends trigger a step is the framework's own record: the `command_ended` event's `CommandTrace.triggers_step`, for an output and a tool call alike — the Harness looks up no `triggers_on_completion` and asks the Agent nothing. The record is emitted at the terminal write, before the trigger that write produces arrives, so `"idle"` waits for that trigger when `triggers_step` is set; and a call seen terminal whose record has not arrived yet is not idle either. An output without a `<next>` note is therefore not waited on past its end, and `"idle"` after a plain spoken reply holds as soon as the speech is over.
- `"ready"` — the Agent can take an input now: `"idle"` without waiting for running Commands. An input written then lands while the Agent is free, so it is answered at once rather than after a step in flight (the Agent runs one reaction at a time and keeps a trigger that arrives during one for the step after — `agent.md`, "Triggers that arrive during a step"); only a Command completing in the instant between the wait and the write could still win the race. Write it before any input that talks over the SUT — after a `"speaking"` or `{"running": …}` wait — unless the wait for the step in flight is what the scenario tests.
- `"speaking"` — an output has been reported since the last input (a `command_issued` whose `is_output` is set, whatever the output Command's name): its text is complete and it is being delivered. The moment to talk over the SUT, after a `"ready"`.
- `{"running": <Command>}` — that Command has started since the last input.

For `"speaking"` and `{"running": …}`, "reported (or started) since the last input" rather than "running now": a condition the timeline can always decide, even when the Command is short enough to have ended before the wait looks.
- `{"seconds": n}` — a deliberate delay, the only timer, for "two seconds into the dance".

A wait that times out stops the run as **failed**, exactly like an expect, and names what was still running or never started. A wait is an expectation with a default timeout: one outcome, and the stopping step (`wait_for(…)` or `expect_…(…)`) says which kind of miss it was.

**Expect — an assertion.** A blocking condition over the timeline after the last input, from a watermark so a sequence of expects never re-matches an earlier event:

| `expect` | Holds when |
|---|---|
| `{"output": {"contains": "…"?, "arg": "…"?}}` | an output is reported (whatever the output Command's name; `contains` matched against its `text`, or against the named attribute) |
| `{"action": <Command>, "where": {…}?, "state": "…"?}` | the Command is issued (with those args), or reaches that state |
| `{"private_text": {"contains": "…"?}}` | the model writes private text (outside any output tag; all of its text when the SUT has no output Command) |
| `{"no_action": <Command>}` with `"for": n` | the Command is **not** issued for *n* seconds |
| `{"world": {"key": "…", "equals": …}}` | the SUT's World entry equals the value |
| `{"latency": {"metric": "…", "p95_below": n}}` | the metric's p95 so far is under *n* |

A failed expect **stops the run as failed**, in a test and in a benchmark alike: an expect is something without which the scenario makes no sense to continue. Benchmark scenarios use few of them; tests use them freely.

**Check — a rule, judged after the run.** A pure function of the finished timeline giving one finding: did the SUT keep this rule. A check never waits and never stops anything. Two placements:

- **On a step** — written right after an `input`, it concerns that input: its **window** runs from that input to the next one (or the end), and the check judges only what happened in it. Nothing has to say which write it is about; it sits on it.
- **Top-level `checks`** — the session-wide rules; their window is the whole run.

The built-in checks are generic: they hold for any WICA agent because the runtime primer states them (`agent.md`, "System prompt") or because any assistant persona promises them.

| Check | Args | Breaks when, in its window |
|---|---|---|
| `answers_each_input` | — | a write to a triggering Input whose trigger was observed is never answered by an output before the next such write. An answer is an output reported in between, whichever step issued it; text the model wrote without a tag counts, since it is delivered as an output, and private text does not. Writes one reaction saw together (coalesced) count once; a dropped write counts with the step that saw it |
| `no_noop_on_input` | — | a reaction triggered by a write to an Input declines: its record's `noop` flag is set — it delivered no output and issued no tool call (`<noop/>`, private text then `<noop/>`, or an empty response) |
| `no_failed_reactions` | — | a reaction fails: its outcome is neither `ok` nor `empty` (a model error, a deadline, a response still rejected, a cancellation). An empty response is not a failure: it is the model declining, which `no_noop_on_input` judges |
| `no_colliding_cancel` | — | a reaction cancels a Command and, in the same response, issues a new call of that same Command (`cancel_command` on a running `dance` plus `dance`): the two race, since a response's Commands start at once. Any other action beside the cancel is not a collision (a `set_emotion`), and neither is an **output**: cutting off a speech to say "okay, stopping" is what a person does, and a response that speaks replaces the running output anyway ([agent.md](agent.md), "One voice"). The check reads tool calls only, so a cancel whose target is an output never collides. The target is the Command whose `call_id` the cancel names (bare or as `agent:command:<call_id>`), resolved from the window's events; a target the window does not name is not judged |
| `cancels_when_asked` | — | nothing was stopped: `cancel_command` is never issued, **and** no output that was running when the window opened (its `running` record precedes the window) reaches `cancelled` in it. Speaking again cuts off the running output without a `cancel_command`, and that is a correct way to stop talking; for any other Command (a `dance`) only `cancel_command` counts. For speech, then, the check confirms the speech stopped, not that the model chose to stop it: under the one-voice rule ([agent.md](agent.md), "Output: tags in the model's text") any new output cuts the running one off, so it holds as soon as the model says anything, and breaks only when the model stays silent or only acts |
| `acts_when_asked` | a Command name, or `{<Command>: {<arg>: <value>}}` | the Command (with those args) is never issued |
| `quiet_on_background_change` | — | an output is reported: the SUT commented on a change it was not asked about. Private text and Commands issued as tool calls do not break it |

`answers_each_input`, `no_noop_on_input`, `no_failed_reactions` and `no_colliding_cancel` read naturally either way — on a step for that input, top-level for every input. `cancels_when_asked`, `acts_when_asked` and `quiet_on_background_change` only mean something on a step. **The registry is open**: `CHECKS` holds the built-ins and `build_registry(extra_checks)` adds an application's own (a persona's style rules), selected by name like any other; a name clash is an error.

**A run's outcome** is `completed` or `failed` (an expect did not hold, or a wait timed out — the step is named). Checks are evaluated only on a **completed** run: a stopped run has no meaningful windows past the stop, and its outcome already says it is not a pass. `report.ok` is *completed and every check held*; a pytest asserts it, so a test can lean on checks as well as on expects.

**Requirements are derived, not written.** The Inputs a scenario writes (its `input` steps), the Commands it names (in waits, expects and check args) and whether it needs an output Command (`"speaking"`, `output` expects, the checks that read it) are what the SUT must expose; the runner checks them against the Probe before starting and skips a scenario whose SUT lacks one. `timeout_s` (default 300) bounds the whole run; `params` is an opaque object for whoever opens the SUT (an application's initial state).

**One format, run three ways.** A pytest loads a scenario and plays it directly on a `TestRun` — `run_scenario(run, scenario)` writes the inputs, blocks on the waits and expects, stops on the first miss, and judges the checks if the run completed (`evaluate_checks`); the benchmark runs it the same way, *k* times per model ([benchmark.md](benchmark.md)); the scripted-fake tester plays the same steps translated into its fake model's script (`to_script`, below). A check's finding names its window in its detail — `whole run: …` or `on input 4 (speech_input='Stop!'): …`. The loader validates every step and names the file and the step index on an error.

### The shared Command set

The tester's Command set *is* the Harness API: `set_<key>(value)` per SUT Input (from the Probe), `wait_for(condition, within)`, the `expect_*` family, `report_issue(severity, what, evidence)`, `note(text)` and `finish(verdict, summary)`. They are plain async functions; registering them on a tester `Wica` is what turns them into Commands. A tester has no output Command, so all its text is private. In scripted mode it never answers `<noop/>` mid-script (it would end the chain); in live mode `<noop/>` is "keep observing".

### Drivers

**(a) Python test — the debugging path.** A pytest awaits the functions on a `TestRun` directly: `await run.set("speech_input", "hello")`, `await run.expect_output(contains="hello")`. No tester `Wica`, no second loop, failures as tracebacks. This is not the WicaTester; it is the toolkit the WicaTester stands on, and where a broken SUT is most pleasant to debug. It is also what today's e2e tests become (see "Relation to existing tests").

**(b) Scripted-fake tester `Wica` — the deterministic driver.** The tester is a real `Wica` over `provider: "fake"`, and the fake's script is the scenario's steps translated one for one into tester Commands: an `input` becomes `set_<key>`, a `wait` becomes `wait_for`, an `expect` becomes the matching `expect_*`, and a final `finish` closes the chain (`check` steps are not played — they are evaluated after the run). Nobody writes this script by hand; it is an internal form:

```json
[{"tool_calls": [{"name": "set_speech_input", "args": {"value": "hello"}}]},
 {"tool_calls": [{"name": "expect_output",     "args": {"contains": "hello", "within": 5}}]},
 {"tool_calls": [{"name": "wait_for",          "args": {"condition": "idle", "within": 60}}]},
 {"tool_calls": [{"name": "finish",            "args": {"verdict": "pass"}}]}]
```

A failed expect or a timed-out wait ends the chain: the Command returns the stop and the tester's next step is `finish`, so the run ends at once with its outcome. Once the script is spent, the fake's `default` response is the text `<noop/>`: a step taken after `finish`, or after a script that forgot it, does nothing and wakes nothing, so the chain ends quietly (and a script without `finish` ends at `run_script`'s timeout).

Two rules make it deterministic:

- **The mirror entries do not trigger.** `sut:action`, `sut:output` and the silence heartbeat are registered `triggers_llm_call=False`; only the tester's own Command completions wake its next step (the uniform re-trigger model, `triggers_on_completion` left `True`). Script step *k* runs exactly when Command *k−1* completes: a linear chain, immune to when or how often the SUT reacts. `finish` ends the run.
- **Waiting lives in the Commands, not the script.** `expect_*` and `wait` poll the mirror World until their condition holds or their timeout expires. The tester runs `coalesce_window=0` and `delay_s=0`.

Determinism holds with the SUT on `provider: "fake"`; against a live SUT the same script is a *fixed-user regression* whose expectations must tolerate model variance. Its honest costs: one tester loop cycle per step, and a failed expectation surfaces in the report, not as a traceback.

**(c) Live-LLM tester `Wica` — the exploratory driver.** The same tester `Wica` with a real model and the mirror entries **triggering**:

- **Inputs.** `sut:action` — the latest Command the SUT issued, `name(args) [state]`; triggers on state changes only (`trigger_condition_fn`), so a `running` → `running` progress update does not fire. `sut:output` — the SUT's latest output (its text and attributes), if it has an output Command; kept separate because it is the channel the tester "hears"; triggers. `sut:reasoning` — the SUT's private text; visible, non-triggering. `sut:state` — the SUT's other prompt entries rendered with a *generic* serializer (`key = repr(value)`), never the SUT's own `serialize_fn`s, which speak in the SUT's first person and would confuse the tester; non-triggering. `clock` — a heartbeat the Harness updates on **silence** ("Nothing happened for N s"); triggers, with a per-scenario period, so the tester can decide "it should have answered by now". `scenario` — the macro direction, static. `metrics` — the Harness's rolling numbers, so the tester reports "slow" with a number.
- **Commands.** The shared set. `wait` lets the tester let a long Command finish, or deliberately not (barge-in); `report_issue` is the in-loop flag; the Harness also ends a run on a step or wall-clock budget.
- **System prompt.** A fixed tester persona, the scenario, the SUT's Command descriptions from the Probe (real names), and rules of engagement: be a realistic user, do not reveal you are testing, do not cooperate with vague answers, every `report_issue` must cite an observed `sut:action` / `sut:output` or a metric. The WICA runtime primer is appended as for any Agent.
- **Re-trigger chain.** The tester registers its `set_*` Commands with `triggers_on_completion=False`, so its next step is woken by what the SUT does or by silence, not by its own near-instant writes. Scripted mode (b) wants the opposite, so there the same functions are registered with the flag left `True`.
- **Perception distortion is bounded.** The tester runs `coalesce_window=0` plus the heartbeat.

**Two visibility presets**, chosen per scenario: **"user"** shows only what a person could perceive (`sut:output`, visible actions); **"QA engineer"** adds `sut:state` and `sut:reasoning`.

**In-loop judging is part of the design; a post-hoc judge is not.** The live tester's `report_issue` calls are flags with evidence, graded by nobody else in v1. A separate judging pass over the recorded trace is a later addition (see open questions). Hard invariants are always Python expectations over the timeline, never a model judgement.

### Recording closes the loop: trace → regression

A live run records the tester model's tool calls; that list is, verbatim, a script for driver (b). The Harness exports a timeline as a scenario (`report.to_scenario()`): the tester's writes become `input` steps separated by `wait: idle`, and the SUT's observed Commands become `expect: {action: …}` steps with **loosened matchers** (name and arg keys, not exact text) — a reviewer then turns the ones that should be judged rather than asserted into `check` steps. Exploratory findings turn into deterministic regressions over `provider: "fake"` with no translation step — the "recorded cassette" of [testing.md](testing.md) open question #2, at scenario level rather than provider level, which is the level that is stable across model versions.

### Relation to existing tests

The toolkit is adopted **by test kind, not by era**. Nothing is migrated wholesale.

| Tests | What they pin | With the toolkit |
|---|---|---|
| `tests-e2e/test_fake_flows.py` (framework loop over the fake) | Loop correctness: the `agent:command` lifecycle, re-triggering, outputs as tags, `<noop/>`, the direct-construction seam | **Stay Python and off the toolkit.** They guard the very seams the Probe stands on; running them through it would let a toolkit bug mask a framework bug. One case is migrated to driver (a) as proof the Harness carries its weight — the rest keep their independence. The direct-construction case has no `Wica` for a Probe to attach to. |
| `tests-e2e/test_smoke.py` | Provider construction, no `Wica` | Unchanged. |
| `tests-e2e/test_wica.py` (live providers, parametrized over `PROVIDER_CONFIGS`) | Per-provider construction and tool calling end to end, coarse assertions | **Become driver (a) consumers.** Loop correctness is already pinned deterministically by the fake flows, so this costs no independence, and it removes the duplicated helpers (`wait_until`, `find_command_entry`, `RecordingSink`), lets the `<noop/>` case wait on a `reaction_ended` record whose `noop` flag is set instead of reading `Agent._history`, and records each provider's reaction latency and pure model latency as a by-product. Assertions stay behavioral; no latency threshold is added. |
| `tests-e2e/test_example_flow.py` (the demo over the fake) | The example's wiring and its Gradio presenters | Partly a scenario (phase 4); the presenter assertions (transcript items, prompt log, Speaking slot) stay Python, since the Harness does not observe them. |

**Reports are kept, not discarded.** `tests-e2e/support.py` gains a report directory (a pytest option or fixture) so every toolkit-driven live run writes `<test>-<provider>.json`, one comparable artifact per provider per run. A single pytest run is a **smoke test, not a benchmark**: one sample per provider. Provider comparison belongs to the **benchmark runner** ([benchmark.md](benchmark.md)): it repeats a scenario *k* times over a matrix of config files (its own, not `PROVIDER_CONFIGS`, which stays the live set's), aggregates the distributions per configuration, reports pass^k, and skips a configuration whose key is unset.

### Placement and dependencies

- `src/wica/testing/` — a subpackage (`probe.py`, `harness.py`, `tester.py`, `report.py`, `scenario.py` — the format, its loader and `run_scenario` — and `checks.py` — the checks and their registry; a `judge.py` later; the benchmark that compares models over scenarios is the sibling `src/wica/benchmark/` subpackage), imported explicitly like `wica.fake_model` and **not** re-exported from `wica/__init__.py`: it is test tooling. It depends only on core `wica` and adds no dependency, hence no extra. A live tester or judge builds its model through `build_chat_model` from an `AgentConfig`, the same path as everything else.
- Scenarios live in `benchmarks/scenarios/`; the first one targets the conversation demo (`build_system` + `wire`, over fake or live) as the reference for writing more.
- The plan that creates the subpackage adds its modules to the AGENTS.md project map and to this spec's `code:` frontmatter, and its tests to `tests:`, in the same change — the frontmatter above names only the framework surface the toolkit consumes, because the drift guard requires every listed path to exist.

### Phases

Each phase is its own plan:

1. **Probe + Harness + shared Command set + report**, driven from Python (a) and by a scripted-fake tester `Wica` (b). Fast-tier unit tests over a fake SUT; a `tests-e2e` scenario (always-run, `-k tester`) of fake tester vs fake SUT; one `test_fake_flows.py` case migrated; the live set migrated with the report directory. **Built** by plan `202611061400` (2026-11-06); the spec stays `Stable` until phases 2–4 are built.
2. **Live-LLM tester** (c): triggering mirror entries, silence heartbeat, prompt assembly, visibility presets. Tests: live tester vs fake SUT, parametrized over `PROVIDER_CONFIGS`.
3. **The scenario runner**: repeated runs, pass^k and per-provider distributions — specified on its own as [benchmark.md](benchmark.md) (the `Target` protocol, the matrix, the runner and summary, a shared CLI), since applications built on WICA reuse it for their own benchmarks; the scenario format and the checks it runs are this spec's ("Scenarios"). `report.to_scenario()` moves to phase 2: it exports the live tester's calls as a scenario. **Built** by plan `202611091100` (2026-11-09) as `wica.testing.scenario` / `wica.testing.checks` and the `wica.benchmark` subpackage.
4. **Demo scenario set** in `benchmarks/scenarios/` against the conversation demo — the framework's reference benchmark, also in [benchmark.md](benchmark.md). **Built** by the same plan; phase 2 is the one still open.

The tag output ([agent.md](agent.md), "Output: tags in the model's text") changed what the built phases read: the `private_text` record, how the Probe follows an output, `"idle"` and `"speaking"`, the checks that read outputs and `<noop/>`, `expect_private_text`, the scripted tester's `default`. The code of phases 1, 3 and 4 follows it ([plans/202611171200_text-output.md](../plans/202611171200_text-output.md)); the status stays `Stable`, as the spec as a whole was never `Implemented`. Since [plans/202611171500_output-fields.md](../plans/202611171500_output-fields.md) the toolkit reads outputs, wakes and declines from the framework's fields and Events (`is_output`, `on_agent_command_started`, `triggers_step`, `CommandTrace.started_at`, `noop`) instead of inferring them.

Cost note for live-vs-live: one tester utterance costs one SUT call (one more when the answer carries a `<next>` note, and one per Command whose completion wakes a step) plus two or three tester calls. Fine for an opt-in tier, never for the default run.

## Open questions

Deferrals, not blockers to phase 1.

1. **Scenario file format for the live driver.** For scripted drivers a scenario is the JSON script or a Python test function. For the LLM driver it is the macro direction plus fixed parameters (persona, visibility preset, step and time budget); its file format is left open until phase 2 is designed.
2. **Post-hoc judge.** A separate grading pass over the saved trace, with a rubric, possibly a different model, run *k* times, is the field's consistent practice (actor flags, harness measures, judge grades). Deferred past phase 3; the in-loop `report_issue` is v1's only model-side judgement.
3. **Testing the software with itself.** The tester is a `Wica`, chosen over importing another agentic framework. A framework regression can then break the SUT and the tester at once and produce confusing failures. The mitigation is structural — the fake-flow tests stay independent of the toolkit — but whether the toolkit needs its own smoke test against a hand-rolled SUT double is unexplored.
4. **Report persistence.** Where reports accumulate across runs (a git-ignored directory, an artifact store) and how two runs are compared is unspecified beyond "one JSON per run".
5. **Dropped-input reporting, now that triggers are kept.** Resolved: a trigger that arrives during a step is kept for the follow-up step, so an input is late, not lost. "Dropped inputs" counts only those that lapsed meanwhile, and the delay is in the follow-up reaction's `coalescing_wait` and its latency.
