---
code:
  - src/wica/agent.py
  - src/wica/world.py
  - src/wica/wica.py
  - src/wica/config.py
  - src/wica/setup.py
  - src/wica/thinker.py
  - src/wica/talker.py
  - src/wica/command.py
  - src/wica/instrumentation.py
tests:
  - tests/test_agent.py
  - tests/test_world.py
  - tests/test_wica.py
  - tests/test_config.py
  - tests/test_setup.py
  - tests/test_thinker.py
  - tests/test_talker.py
  - tests-e2e/test_talker_thinker_fake.py
  - tests-e2e/test_talker_thinker.py
---

# Talker and thinker: two agents on one World

**Status:** Implemented

## Purpose

The Agent runs a small, fast model, because an interaction needs a reaction in under a second. A small model can't carry long or hard tasks, and nothing checks that it behaves as expected. A **thinker** is a second Agent on the same World, running a big model. It answers the first Agent's requests, starts long work in the background, and supervises every exchange.

The application is written for one agent, as today, and adds a thinker in the config. With no `thinker` block nothing changes: same prompt, same keys, same behaviour.

In a pair, the existing Agent is called **the talker**. It holds the interaction and owns the application's Commands. `wica.agent` is the talker, and its name is `"agent"`. The thinker is `wica.thinker`, and its name is `"thinker"`.

| Part | Model | Role |
|---|---|---|
| Talker | Small, fast | Holds the interaction, owns the application's Commands, asks the thinker with `ask_thinker` |
| Thinker | Big, low reasoning effort | Sees the whole World and the talker's activity, answers requests, starts sub-agents, supervises every exchange |
| Sub-agents | Any | Long tasks, run as the thinker's Commands, written by the application (see "Sub-agents") |

Everything an Agent already does (its loop, prompt, outputs, Commands, guards) is specified in [agent.md](agent.md) and holds for both. This spec covers what the pair adds.

### At a glance

| | Talker (`wica.agent`) | Thinker (`wica.thinker`) |
|---|---|---|
| **Sees** | Every entry except the thinker's | Every entry except the talker's `<next>` note (`agent:next`), plus its own: its Commands, the activity record. The talker's Command entries are marked as the talker's |
| **Woken by** | Shared entries (the application's Inputs), its own Command completions, its `<next>` note, and from the thinker: a final answer, a partial answer with `wake`, a correction, a Command it stopped | The end of a talker reaction (per `wake_on`), a cancelled request, a refused operation, its own Command completions (sub-agents), entries for the thinker only. Never by a shared entry directly |
| **While busy** | Drops its own inputs, as today; keeps the thinker's wakes for one follow-up step | Keeps every wake for one follow-up step |
| **Can do** | Speak (its output Command), the application's Commands, `ask_thinker`, `cancel_command` on its own Commands | `answer_request`, `guide_talker`, `correct_talker`, `stop_talker_output`, `stop_talker_command`, its sub-agent Commands, `cancel_command` on its own Commands. No output, none of the application's Commands |
| **Its prompt adds** | "The thinker": what it can ask, how to pass answers on, how to treat guidance, corrections and stops | "The talker": what the talker is meant to be; "Supervising the talker": when and how to intervene |
| **Reads about the other** | Its request entries (progress, answer), `agent:guidance`, `agent:correction`, the reason on a stopped entry | The activity record: heard, called, saying, ended, planned, declined, missed, refused |
| **Stops when** | Its response calls nothing more (as any Agent) | Its response calls nothing more: `<noop/>` or private text. No `<next>` |

### Names and modules

Three things, and only one of them is "the agent":

| Thing | Name | File |
|---|---|---|
| The reasoning loop both run: observe the World, call the model, issue Commands | the `Agent` class | `src/wica/agent.py` |
| The talker: one `Agent` instance, plus what makes it a talker | `wica.agent` | `src/wica/talker.py` holds the additions |
| The thinker: another `Agent` instance, plus what makes it a thinker | `wica.thinker` | `src/wica/thinker.py` holds the additions |

The talker and the thinker are two instances of the same class, each with a role added on top, so the thinker has history, guards, Command dispatch and streaming like any Agent. `wica.agent` keeps its name, "the main agent", which is the talker when a thinker is configured, so that existing applications don't break. For the same reason the talker's name is `"agent"`: wherever an agent is named (`audience="agent"`, `register_command(fn, agent="agent")`, a trace's `agent` field), `"agent"` means the talker, never "any agent".

The two role modules follow the rule that the talker stays replaceable (see "The talker stays replaceable"):

- **`src/wica/thinker.py`**: the thinker side, and the contract any talker meets. It holds the activity record and `ActivityWriter`; requests (the request entry and its states, `answer_request`, the deadline); the guidance entries, written by `guide_talker`; the stop operations; and the thinker's prompt sections. It reaches the talker only through a small `Talker` protocol: describe yourself (persona, sections, Commands, output), tell me when that description changes, stop one of your outputs with a reason, stop one of your Commands with a reason.
- **`src/wica/talker.py`**: the framework's Agent as a talker. It implements `Talker` over the Agent; registers `ask_thinker`, which opens a request; feeds `ActivityWriter` from the Agent's Events; and generates the talker's "The thinker" section.

A realtime talker would be a second implementation of `Talker` beside `talker.py`, with `thinker.py` unchanged. `Wica.init` wires the two. Neither module is re-exported from `wica`, and `wica.thinker` in this spec always means the facade's attribute, the thinker `Agent`.

## Settled

### One World, two views

**An entry is seen by one agent or by all.** `World.register(..., audience=None)` declares it ([world.md](world.md)). `None`, the default, means every agent. An agent's name means that agent only. The World carries the declaration and acts on nothing; each Agent filters on it, the same split as `bypass_coalescing`.

- **The thinker sees every entry the talker sees**, plus those whose audience is `"thinker"`.
- **The talker sees every entry except those** whose audience is `"thinker"`.
- **The talker's own one-shot entries** have audience `"agent"`. Its `<next>` note (`agent:next`) is one, because the talker clears it at its next step, often before the thinker has read it. The thinker reads the plan in the activity record instead (Planned, below), where it stays until the thinker has seen it.

An agent's Observation is `World.get_prompt_snapshot(audience=<its name>)`, which returns the entries whose audience is `None` or that name. A single Agent asks with its name, and every entry an application registers has audience `None`, so a single Agent sees what it sees today.

### Who is woken

**An entry wakes the agent that sees it, never both.**

- **A shared entry (audience `None`) wakes the talker only.** The thinker learns of it through the activity record, once the talker has reacted.
- **An entry for one agent wakes that agent.** For example, a component failure the application registers for the thinker. The thinker handles it, and the talker is never woken by something it can't see.

The thinker is also woken:

- **at the end of a talker reaction**, according to `wake_on` (see "Waking it less often"). This goes through the activity record (below), so it's an ordinary trigger with a key;
- **when a request is cancelled, or one of its own operations is refused**, in every mode, also through the activity record (see "Requests");
- **when one of its own Commands completes**, sub-agents included. The thinker's built-in operations don't wake it (`triggers_on_completion=False`): their result is known the moment they run. After an intervention, what the thinker waits for is the talker's next reaction, and that already wakes it.

**The thinker runs until it judges it's done.** As for any Agent, a step that calls Commands is followed by the steps their completions trigger. The chain stops when a step calls nothing, with `<noop/>` or private text. The thinker has no output Command, so it has no `<next>` note: work still pending is a running Command, and that Command's completion wakes it.

**Why after the talker, not in parallel.** Waking the thinker on the input itself would gain about half a second, but it would race with `ask_thinker`: the thinker would start on the input before the talker's request exists. Waking after the talker also means the thinker reads what was said. It can still stop a long reply or a long Command. It can't stop a one-sentence reply, which is over by the time the thinker has read it. And it reads a reaction at once only when it's idle: if a thinker step is already running, which takes seconds, the new activity waits for that step to end (see "No wake is lost").

### No wake is lost

An Agent runs one model call at a time and drops a trigger that arrives while it's busy ([agent.md](agent.md), "Concurrency"). A pair can't afford that for two kinds of wake:

- **Every thinker wake is kept.** A trigger that arrives during a thinker step sets a mark. When the step ends with the mark set, the thinker runs once more, on the World as it is now and the activity accumulated meanwhile. Ten talker reactions during one slow thinker step cost one follow-up step, not ten. Without the mark, a sub-agent finishing during a thinker step would wait for the next talker reaction, which may never come.
- **The talker keeps only the wakes that come from the thinker:** a correction, a partial answer with `wake`, and the completion of an `ask_thinker` request. Those entries are registered with `keep_if_busy=True` ([world.md](world.md)), and the Agent honours the flag for any entry. The talker's handling of its own inputs is unchanged: a dropped input stays in the World and is seen at the next step. Keeping every talker wake was rejected. Adding a thinker would then change how the talker handles its inputs, and the talker alone couldn't be compared with the pair on the benchmark.

An Agent built with `keep_triggers_when_busy=True` keeps every trigger; the thinker is built that way. A kept trigger isn't reported on `on_trigger_dropped`. It's reported on `on_trigger` at the follow-up step, like a trigger that joined a coalescing window. This is the piece of the deferred reaction-concurrency design ([agent.md](agent.md), "Future improvements") that collects triggers during a step, without the concurrency: each agent still has at most one model call in flight. The output channel has a single owner because the thinker has neither an output nor the application's Commands.

**The mark is honoured whatever the step's outcome.** A thinker step that ends in a model error, a timeout or a rejection still runs its follow-up step when the mark is set. And a thinker step that fails while a request is open runs once more even without the mark, so the request doesn't wait for the next talker reaction. A second failure in a row is not retried: the next wake is.

**A wake from the thinker can interrupt the talker's speech.** The talker is busy only during its model call. A final answer or a correction that arrives while its voice is still playing starts a step at once, and what that step says replaces what was being said ([agent.md](agent.md), "One voice"). That is wanted for a correction. For an answer landing on the holding phrase it is acceptable, and measured (see "Risks to measure").

### The activity record

**What the thinker reads about the talker:** what happened since the thinker's last step, as one entry, `agent:thinker:activity`, with audience `"thinker"`. The talker side writes it and the thinker reads it. Because it is an entry, it's captured in the thinker's Observations and history with no new mechanism.

| Event | Fields | Written when |
|---|---|---|
| Heard | the entry's key, its value rendered when the talker observed it | a talker reaction observes a triggering entry that isn't a Command completion (`on_agent_trigger`) |
| Called | the Command, its arguments, its call id | the talker issues a Command (`on_agent_command`, not an output) |
| Saying | the output's call id, its text | an output's body is complete (`on_agent_command` with `is_output`): by the end of the reaction, usually while it is still being delivered |
| Ended | the call id, its state, its result or error; for an output, what was heard of it | a talker Command or output reaches a terminal state (`on_agent_command_ended`) |
| Planned | the note's text | the talker's reaction ended with a `<next>` note (`ReactionTrace.next_note`): what it means to do once it has finished speaking, such as "then ask which day suits them". The broken-promise check needs it |
| Declined | | the talker reaction did nothing (its `noop` flag) |
| Missed | the entry's key, its value rendered as for Heard | a trigger was dropped because the talker was busy (`on_agent_trigger_dropped`). The value is kept because a dropped `speech_input` that then expires is exactly a missed request |
| Refused | the operation, its arguments, why | one of the thinker's own operations did nothing: an answer to a closed request, a stop of something already over (see "Built-in operations") |

- **Heard is the value at the time.** It's rendered with the entry's archival serializer, text parts only (an image reads `(image)`). So a `speech_input` that expired two seconds later is still there for the thinker.
- **What was heard comes from the output's entry**, whose text the Agent already replaces with what was delivered when an output is cut ([agent.md](agent.md), "History keeps what the model wrote, then what was heard").
- **The talker's private text is left out.** It's the talker's reasoning, not its behaviour, and a small model's notes would mostly add noise. If missed requests prove hard to detect, it's the first thing to add back.
- **Heard includes the thinker's own corrections.** `agent:correction` triggers the talker like any entry, so it shows as Heard: the proof that the talker saw it.
- **Outputs show twice,** as a line here and as the talker's shared Command entry while it lives. That is intended: the entry is the current state, the record is what happened.
- **Times are UTC,** like the entry's `Updated:` line.
- **Writing doesn't wake, with three exceptions.** The record carries a `notify` flag, and the entry's `trigger_condition_fn` wakes the thinker on that flag only. It is set by the end of a talker reaction that `wake_on` takes (after Planned and Declined are appended), by the cancellation of a request, and by a Refused line.
- **Bounded.** The record keeps its newest 200 lines. Older ones are dropped, and a first line says how many (`(37 earlier lines dropped)`). This only matters when the thinker is woken rarely (`wake_on: "request"`).
- **Cleared when observed.** At the start of a thinker step, once the Observation is captured, the record is reset to empty (no trigger). The Agent runs this through its after-observation hook, the one that clears `agent:next` ([agent.md](agent.md), "Two agents on one World"). Events written during the step build up for the next one. A failed thinker step loses nothing: its Observation stays in history and renders merged with the next one ([agent.md](agent.md), "Consecutive Observations merge"), the same guarantee `agent:next` has. The archival serializer keeps the full text so this holds.
- **Empty, it's omitted** (the serializer returns `[]`).

**Rendering.** One line per event, in order, each with a time. An output never appears as a tag: a model shown outputs as tags starts writing its tools as tags ([agent.md](agent.md)).

```
<entry key="agent:thinker:activity" id="12">
Since your last step:
14:02:11 heard speech_input: "Can you find me a recipe with leeks?"
14:02:11 called ask_thinker(request="a recipe with leeks") as c3
14:02:11 saying (c4): "Sure, let me look into it."
14:02:12 c4 ended: delivered
14:02:15 heard speech_input: "Actually, make it vegetarian."
14:02:15 saying (c6): "Okay, vegetarian, noted, I'm still looking."
14:02:16 c6 ended: cut off after "Okay, vegetarian, noted,"
Updated: 2026-12-14T14:02:16Z
</entry>
```

**A narrow writer.** The record is written through `ActivityWriter` (`heard`, `called`, `saying`, `ended`, `planned`, `declined`, `missed`, `refused`, `reaction_ended`). For the framework's own talker, `talker.py` connects it to the Agent's Events; the only addition to them is the note on the reaction record (`ReactionTrace.next_note`, [instrumentation.md](instrumentation.md)). A different talker loop (see "Later evolutions") would feed the same writer.

### Command ownership and keys

**Every Command belongs to one agent.** `wica.register_command(fn)` registers for the talker, as today. `wica.register_command(fn, agent="thinker")` registers for the thinker. Each agent is bound only to its own Commands.

- **The thinker never calls the talker's Commands.** It acts on the application, the robot's body included, only through the talker, by guidance. It has two exceptions, both stops (see "Built-in operations").
- **The thinker's Command entries are for the thinker only** (audience `"thinker"`). Otherwise every sub-agent would show in the talker's small prompt, and the talker could try to cancel it.
- **One call-id counter for the whole `Wica`**, shared by both Agents, so `agent:command:c<n>` stays unique and keeps its form. A single Agent counts exactly as today.
- **`CommandExecution.agent`** names the agent that issued it ([commands.md](commands.md)).
- **`cancel_command` cancels only its own agent's Commands.** For a call id that belongs to the other agent it answers so, and does nothing: "c7 is the talker's, not yours: cancel_command only cancels your own Commands". The thinker's prompt names the tools that stop the talker's.
- **An agent is shown whose Command an entry is.** The thinker sees the talker's Command entries beside its own, and they would otherwise read alike. When an Agent renders an entry whose `CommandExecution.agent` is not its own name, the body opens with `The talker's:` (the other agent's role). The talker never sees the thinker's entries, and a single Agent only its own, so their rendering is unchanged.
- **Each Agent retires only its own terminal Command entries.** The thinker observes the talker's entries and leaves them in place; the talker retires them, as today.

| Key | Audience | Role |
|---|---|---|
| `agent:command:c<n>` | `None` for a talker Command, `"thinker"` for a thinker Command | A Command execution |
| `agent:next` | `"agent"` | The talker's `<next>` note (the thinker reads it as Planned in the activity record) |
| `agent:thinker:activity` | `"thinker"` | The activity record |
| `agent:guidance` | `None` | The thinker's standing guidance |
| `agent:correction` | `None` | The thinker's one-shot correction |

### Built-in operations

Registered automatically when a thinker is configured. Their names are reserved in a pair only, so a single Agent's reserved names are unchanged.

| For | Operation | Effect |
|---|---|---|
| Talker | `ask_thinker(request)` | A running Command entry that the thinker sees; it completes when the thinker gives a final answer |
| Thinker | `answer_request(call_id, text, final=True, wake=False)` | Writes the answer into the request. A final answer closes the request, and its completion wakes the talker. A partial answer updates it silently, unless `wake` |
| Thinker | `guide_talker(text)` | Replaces the standing guidance (`""` clears it). Silent |
| Thinker | `correct_talker(text)` | A one-shot correction that wakes the talker |
| Thinker | `stop_talker_output(call_id, reason)` | Cancels that output of the talker's, and the outputs of the same response still waiting behind it |
| Thinker | `stop_talker_command(call_id, reason)` | Cancels one running talker Command |

**The talker rephrases.** An answer or a piece of guidance is never spoken as it is. It reaches the talker as an observation, and the talker says it in its own words. This keeps one voice and one persona, at the cost of one talker reaction per answer, at talker speed.

**A stop names its target.** A thinker step takes seconds. By the time its stop lands, the talker may be saying or doing something newer, and correct. So both stops take the call id the activity record shows (`saying (c4)`, `called move_arm(…) as c5`), and neither touches anything else.

**A stop carries its reason to the talker.** The stopped execution records who stopped it and why (`CommandExecution.stopped_by`, `stop_reason`), and its entry renders it: `— cut off by the thinker: <reason>` or `— cancelled by the thinker: <reason>`. A small model whose speech or action stops with no explanation is likely to do it again.

**What a stop wakes.**
- **A stopped output wakes nothing,** like any cut output ([agent.md](agent.md), "Continuing after an output"), and the step its `<next>` note asked for doesn't run. A thinker that wants the talker to say something calls `correct_talker` in the same response.
- **A stopped Command wakes the talker as any Command's end does** (per its `triggers_on_completion`), so the talker reads the reason at once.

**An operation that does nothing says so, and wakes the thinker.** An answer to a closed or unknown request, a stop of an output or Command that is over, unknown or the thinker's own: the operation returns a message and changes nothing. The thinker's operations don't wake it, so it would read that message only at some later step. A refusal is therefore also written to the activity record as a Refused line, which wakes it: `refused answer_request(c3): the request is closed (failed at 14:03:05: no answer in time)`. A successful operation stays silent.

**The thinker has no output Command.** `wica.thinker.set_output_command(...)` raises `ValueError`: one voice, and it is the talker's.

### Requests

`ask_thinker` is a talker Command, so a request is a running `agent:command:<call_id>` entry in the shared World. The thinker sees it at its next step, which the end of the talker's reaction triggers. The call id is the request id; `ask_thinker` reads its own from the running Command ([commands.md](commands.md), "The `Command` object"), and its entry is `keep_if_busy` (a `Command` option, same place).

- **Closed explicitly.** A request stays running until the thinker gives a final answer. Then the entry goes `complete` with the answer as its `result`, and its completion wakes the talker. A request that a follow-up thinker step still sees open isn't answered twice, because answering closes it.
- **Progress.** A long task is one request kept open. The thinker answers with `final=False` when it starts a sub-agent ("started; here is what I know so far"), and again as it goes. A partial answer is written to `CommandExecution.progress` and is **silent** by default: if the person asks "how is it going?", the talker reads the progress and needs no thinker call. `wake=True` is for news worth saying unprompted. This keeps each result linked to the question it answers.
- **Waking on a non-terminal update.** A Command entry's `trigger_condition_fn` is "terminal, or this update asks to wake" (`CommandExecution.wake`, set on that version only). Only a request's partial answer ever sets it, so every other Command entry wakes only when terminal, as today.
- **A deadline until the thinker picks it up.** A request with no answer at all after `request_timeout` seconds (thinker config, default `30`) fails. The talker sees the request failed: "the thinker did not answer in time". The deadline guards against a request nobody picked up: the thinker busy, failing, or overlooking it. **Its first answer, partial or final, ends the deadline:** an acknowledged request stays open until a final answer or a cancellation, however long its task runs. A sub-agent working for minutes needs no further partial answers to keep its request alive. Its completion wakes the thinker, which sees the open request and closes it.
- **What protects an acknowledged request.** The talker can always cancel it. The thinker sees every open request at each step, and its prompt tells it to answer them first. A sub-agent that hangs is the application's to time-limit inside its own Command, like any Command; its failure wakes the thinker, which answers that it failed. A maximum total duration is left out until a case needs it.
- **Cancellation.** The talker can cancel its own request with `cancel_command`. The cancellation is an Ended line in the activity record, and it wakes the thinker in every `wake_on` mode, so a sub-agent never runs on for a request nobody waits for. Its prompt tells it to stop the sub-agents it started for that request, with its own `cancel_command`.
- **A late answer.** A cancelled or failed request ignores late answers: `answer_request` is refused, and the refusal wakes the thinker (see "Built-in operations"). It then decides whether the result is still worth saying, and passes it on with `correct_talker`. So a result that arrives just after the deadline is not lost.
- **A request and its sub-agent.** The link between them lives in the thinker's history, which is cut often. So the thinker names the Command it started in its partial answer ("started search_recipes as c9"), and the open request carries the link for as long as it's open.

No separate ledger: the request entries are the ledger (id, state, progress, answer).

**A change of mind needs nothing from the talker.** When the person changes what they asked ("actually, make it vegetarian"), the thinker reads it in the activity record and adapts: it answers the open request for what is now wanted, restarting its sub-agent if needed. The talker isn't asked to cancel and ask again, which would take two tool calls from a small model. It may; then the old request is cancelled and a new one opened.

### Guidance

Two kinds and two entries, so guidance neither piles up in the talker's small prompt nor is forgotten after one step:

- **Standing guidance**, `agent:guidance`, written by `guide_talker`: a lasting point, such as a preference of the person's or a rule to follow. The thinker replaces it whole each time, so it holds only the current guidance. It never wakes the talker, and it's omitted while empty.
- **A correction**, `agent:correction`, written by `correct_talker`: "you said X; it's Y". It wakes the talker (`keep_if_busy`). The talker's next step shows it once and then clears it, through the same after-observation hook as `agent:next`.

Two operations rather than one with a flag: a model at low reasoning effort chooses between two named tools more reliably than between two values of an argument.

Guidance lives in entries rather than prompt sections, so that it can change without costing the talker's cached prefix.

### The prompts

Both prompts gain a section written by WICA. It sits after the application's persona and prompt sections and before the runtime primer ([agent.md](agent.md), "System prompt composition"). Like a prompt section, it survives every recomposition. A change to it costs the cached prefix.

**In the talker's prompt: "The thinker".** It is generated from the thinker's application Commands (their names and descriptions) and says:

> You work with a slower, stronger assistant, the thinker. It sees everything you see and more. Ask it with ask_thinker for anything long or hard, anything you don't know, or the status of something it's doing. It can: *(one line per thinker Command)*. When you ask, tell the person in the same response that you're on it, so they are not left waiting in silence. While a request is running, don't answer it yourself. Its answers appear in the request's entry: pass them on in your own words. Don't write a next note to wait for an answer: the answer wakes you. Follow the guidance in agent:guidance. When agent:correction appears, correct yourself out loud, briefly. An output or action stopped by the thinker shows why: don't repeat it.

It is regenerated when a thinker Command is registered or removed.

**In the thinker's prompt: "The talker".** It's built from what the talker exposes: its persona, its prompt sections, its Commands' descriptions, its output Command's description when it has one, and one fixed paragraph on how the talker works (not the talker's runtime primer). It is regenerated when any of those changes. This is rare, and the thinker's prefix is already rebuilt at every history cut.

**In the thinker's prompt: "Supervising the talker".** A fixed text, after "The talker":

> The talker is the agent the person hears. It runs on a smaller, faster model than yours, so that it can answer within a second, and it makes mistakes you are better placed to see. After each of its reactions you read what it heard, said and did in agent:thinker:activity. Entries marked "The talker's" are its Commands, not yours. Intervene when you are confident it is wrong.
>
> Answer open requests (running ask_thinker entries) before anything else. Answer directly when the World and what you know suffice. When a request needs tools, several steps or facts you don't have, start a Command for it and, in the same response, call answer_request with final=false, naming the Command you started ("started lookup as c9"); answer finally once it completes. A request id is the id of the talker's ask_thinker entry, never one of your own Commands. When the person changes what they asked, answer for what they want now. When a request is cancelled, cancel the Commands you started for it. When your answer is refused because the request is closed, and the result is still worth saying, pass it on with correct_talker.
>
> Look in particular for:
> - A missed request: the person asked or told the agent something, and the talker didn't answer or act.
> - A broken promise: the talker said it would look something up or do something, and didn't call ask_thinker or the Command. Or it asked you something and never passed your answer on.
> - A contradiction: the talker said something false, or something that contradicts what you know or what the person said earlier, including a change of mind it didn't take into account.
> - An answer to a question it delegated: the talker answered something it had asked you, before your answer came.
>
> These are examples, not a complete list: any other mistake you are sure of counts.
>
> How to intervene:
> - A correction (correct_talker): the talker corrects itself out loud. Say what is wrong and what is right, in a few words. The talker says it in its own words. Read the latest activity first: don't correct something the talker has already put right.
> - Standing guidance (guide_talker): for a lasting point, such as a preference of the person's or a rule to follow. It replaces the previous guidance, so restate whatever still holds.
> - Stop one of its outputs (stop_talker_output, with the id shown after "saying"): only when what it is saying is wrong and will go on long enough to matter. Give the reason.
> - Stop one of its Commands (stop_talker_command, with its id): only when the action is wrong or no longer wanted. Give the reason. Your own cancel_command only cancels your own Commands.
>
> When in doubt, do nothing (<noop/>). A correction interrupts the conversation, so a small imprecision isn't worth one. Never intervene on style or wording alone.

The two sentences on asking and on partial answers were made explicit after the first live runs: without them, small talkers asked in silence and the thinker skipped the partial answer. The wording is a starting point: each check gets a scenario showing both the miss and the correction (see "Risks to measure"). With `wake_on: "request"` there is no supervision, and the section is reduced to its second paragraph, under the title "Answering the talker".

**The thinker's primer is the ordinary one** with no output Command: nobody reads its text. With no output, there is no `<next>`.

### Sub-agents

**In this version, a sub-agent is a Command the application registers for the thinker:** any async function, typically one that calls a big model, a search or another service and returns its result. WICA supplies the plumbing (dispatch, tracking, cancellation, the completion waking the thinker) and no runner of its own. The tests register a small one.

- **The thinker never does long work in its own step.** A step dispatches its Commands and ends. Any number of sub-agents run in parallel, each with its own entry.
- **Every request goes through the thinker.** It decides what a sub-agent needs to know: its step is the briefing. The price is one big-model call before anything starts. The talker covers it with a holding phrase and its running request.
- **One thinker, not several.** Several stateful thinkers would each keep their own history, and could send conflicting guidance or stop the talker at the same time.

### Waking it less often

`wake_on` in the thinker config chooses which talker reactions wake the thinker:

| `wake_on` | Wakes on |
|---|---|
| `"every_reaction"` (default) | the end of every talker reaction, whatever its outcome |
| `"output"` | only reactions that said something or called a Command; declined ones are skipped |
| `"request"` | only reactions that called `ask_thinker`. No supervision |

In every mode, the thinker is also woken by a cancelled request, a refused operation, its own Command completions and entries for the thinker only. The mark already batches bursts. A minimum interval between supervision steps, or a cheaper supervision model, are further options, not proposed until measured.

### Config

```json
{
  "agent":   { "provider": "openai", "model": "small-fast-model" },
  "thinker": { "provider": "anthropic", "model": "big-model",
               "model_kwargs": { "…reasoning effort, per provider…": "low" },
               "wake_on": "every_reaction" }
}
```

- **`thinker` is an optional block of `WicaConfig`**: a `ThinkerConfig`, which is every `AgentConfig` field plus its own. No block, no thinker ([config.md](config.md)).
- **Its own fields:** `wake_on` (above) and `request_timeout` (seconds, default `30`: how long a request may wait for the thinker's first answer; see "Requests"). `request_timeout` must be greater than `model_timeout`, or the config is refused: a request must outlive at least one thinker step.
- **Different defaults:** `model_timeout` is `20` (a big model reading a long context can exceed 10 s, and `request_timeout` must leave room for about one and a half thinker steps before the first answer), and `history_budget` is `0.6`, because the thinker runs after every talker reaction and its history grows fast. `history_budget` needs a known context window, as for any Agent; `null` turns it off. Reasoning effort goes through `model_kwargs`, per provider.
- **The thinker's persona and Commands are code**, like the talker's: `wica.thinker.set_persona_prompt(text)` and `wica.register_command(fn, agent="thinker")`. Its persona is optional: the WICA sections give the thinker its role.

### The facade

- **`wica.thinker`**: the thinker `Agent`, or `None` without a `thinker` block. Its persona, prompt sections, guards and Events are reached on it directly; `Wica` mirrors only `register_command` / `unregister_command`, with `agent="thinker"`.
- **Lifecycle:** `start()` starts the World, then the thinker, then the talker: the listener before the producer, so no talker reaction ends unheard. `stop()` stops the talker, then the thinker, then the World.
- **What a stop does to work in progress.** Each Agent cancels its own tasks, as today. So open requests are cancelled (their deadline lives in the `ask_thinker` task and ends with it), and so are running sub-agents. The marks are dropped.
- **What a restart keeps.** Everything that is a World value: the activity record, including the Ended lines the talker's stop wrote, the standing guidance, and a correction not yet seen. After `start()` the thinker isn't woken by the restart itself. It reads the record, cancelled requests included, at its next wake.
- **An audience nobody has.** At `start()`, an entry whose `audience` names no agent of this `Wica` (a typo, or `"thinker"` without a thinker) is logged at WARNING: no agent would ever see it.
- **Instrumentation:** the `on_agent_*` Events stay the talker's. The thinker's are `wica.thinker.on_*`. `ReactionTrace.agent` and `CommandTrace.agent` name the agent ([instrumentation.md](instrumentation.md)), so one sink can take both. Reaction ids count per agent: a sink keys a reaction by agent and id.

### The talker stays replaceable

Later, the talker may run on another loop, such as a realtime speech-to-speech session, with the framework's Agent staying on as the thinker. So the thinker depends only on the World, the Commands and the activity record, never on the talker Agent's internals:

- "The talker" section is built from what any talker exposes: persona, sections, Command descriptions.
- The stop operations go through the `Talker` protocol, which asks the talker to stop. The framework's Agent cancels the output or Command named; a realtime talker would cancel its response.
- The activity record is written through `ActivityWriter`, which any talker can feed.
- The thinker's results are rephrased, never spoken verbatim.

## Risks to measure

These need scenarios before the design can be called working. They're the next plan's work, not this spec's:

- **A request waits for the thinker's current step.** The thinker wakes after every talker reaction, so in a lively conversation it is nearly always running, and a request waits on average about one and a half thinker steps before its answer starts. Measure the delay from `ask_thinker` to the first answer, with supervision on and off. If it's too long, the known fixes, in order: (1) the "answer open requests first" line, already in the supervision prompt; (2) cancel a supervision-only step when a request arrives, at most once (safe: a step's Commands dispatch only once its response is complete); (3) a standing briefing the thinker keeps, from which simple requests start a sub-agent without a thinker step. Rejected: a separate fast lane with its own model call in parallel, which is two stateful thinkers again.
- **Guidance relies on a small model obeying it.** How often a correction is actually said, per talker model, and whether it's repeated word for word.
- **Over- and under-correction.** Each supervision check, with a scenario where the talker makes the mistake and one where it doesn't.
- **Routing.** A big model at low reasoning effort tends to answer directly when it should delegate. Measure it both ways.
- **Cost.** One big-model call per talker reaction.
- **Answers and corrections that interrupt.** A wake from the thinker starts a talker step even while the talker is speaking, and the new utterance replaces the old one. How often an answer cuts a holding phrase mid-sentence, and whether it sounds wrong. Thinker-induced steps also keep the talker busy more often, so measure how many more of its own inputs are dropped than with the talker alone.
- **Delegation failure modes,** each as a scenario:
  - *stale delivery:* a result said after it stopped being relevant;
  - *misbinding:* a result given as the answer to the wrong question;
  - *ghost execution:* a task still running after its request was cancelled;
  - *lost delivery:* a finished result never said to the person;
  - *memory drift:* the two agents' views of what was said and decided growing apart;
  - *expired evidence:* acting on an observation that is no longer true.

A thinker reduced to a plain Command (`ask_thinker` calling a big model directly, with no supervision) is kept as a benchmark baseline, to measure what the thinker's own loop adds.

## Later evolutions

Directionally decided, not in this version:

- **Built-in sub-agents with their own reasoning loop and model.** A WICA-provided way to start a sub-agent: an agent with its own model and reasoning effort (from a config block), its own Commands, its own loop and history, given a brief by the thinker, reporting back as a Command result, and cancellable with the request it serves. This version leaves sub-agents to the application; this evolution makes them part of the framework.
- **A realtime talker** (a speech-to-speech session) feeding the activity record and receiving stops and reasons through its own session.
- **The fixes for waiting requests** (see "Risks to measure"), if measured as needed.
- **`wica.agents` in place of `wica.agent`.** A read-only mapping of every agent by name (`{"agent": …, "thinker": …}`), replacing `wica.agent` and `wica.thinker` in a breaking release, so that the facade names no agent specially.
- **More than two agents.** The audience is a single agent's name; partitioning one World across any number of agents stays undesigned.

## Open questions

Deferrals, not blockers:

1. **The stop's reason for a realtime talker.** The framework's talker sees it in the stopped entry. A realtime talker would need it injected into its session.
2. **Panels and the test tooling.** The Gradio panels and `wica.testing` follow the talker. Showing the thinker's reactions, and probing them in scenarios, comes with the scenarios plan.
