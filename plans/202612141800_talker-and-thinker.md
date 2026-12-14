# The talker and the thinker

**Status:** Done

Builds [specs/talker-thinker.md](../specs/talker-thinker.md) and its consequences in [specs/world.md](../specs/world.md), [specs/commands.md](../specs/commands.md), [specs/agent.md](../specs/agent.md), [specs/config.md](../specs/config.md), [specs/wica.md](../specs/wica.md), [specs/instrumentation.md](../specs/instrumentation.md) and [specs/setup.md](../specs/setup.md). It is the first version and proof of concept from the analysis's suggested order: the framework's Agent as the talker, with a thinker on top, supervision included. Start it once `talker-thinker.md` is `Stable`.

**Why.** The talker's small model answers within a second but can't carry long or hard tasks, and nothing checks what it says. A thinker on the same World answers its requests, starts long work in the background and corrects it, while the application stays written for one agent.

**Invariant for every step:** without a `thinker` block, nothing changes. Same prompt, same keys, same call ids, same rendering, same Events. The existing test suite passing unchanged is the check.

## Steps

1. **World: `audience` and `keep_if_busy`.** Two new `WorldEntryConfig` fields, both copied onto `WorldEntry` like `bypass_coalescing`. `get_prompt_snapshot(audience=None)` filters to the entries whose audience is `None` or the given name. The World acts on neither field.
2. **`CommandExecution`: `agent`, `progress`, `wake`, `stopped_by`, `stop_reason`.** All have defaults.
   - Every write of an execution carries them forward: the terminal write builds a fresh value today, and must keep `agent` and `progress`.
   - Every Command entry's trigger condition becomes "terminal, or `wake`".
   - The Agent's command serializer renders progress after the running state, the stop with its reason (`— cut off by the thinker: …`, `— cancelled by the thinker: …`), and a leading `The talker's:` on an entry whose `agent` isn't the rendering Agent's own.
   - The single-Agent rendering stays byte-identical.
3. **`Command`: `keep_if_busy` and the current call id.** A `keep_if_busy` option copied to the execution entry. `wica.command.current_call_id()`, a context variable the Agent sets in the Command's task.
4. **A shared call-id counter.** `_mint_call_id` moves to a small counter object that `Agent.__init__` accepts (`call_ids=None`, so the Agent builds its own) and `Wica` passes to both Agents. Skipping already registered keys stays.
5. **The Agent in a pair.** New constructor parameters, all defaulted: `name="agent"`, `wakes_on_shared=True`, `keep_triggers_when_busy=False`.
   - Observe `get_prompt_snapshot(audience=name)`.
   - In `_handle_trigger`, ignore an entry whose audience is another agent's, and a shared one when `wakes_on_shared` is false.
   - **The mark:** a trigger arriving while busy is kept when its entry is `keep_if_busy` or the Agent keeps every trigger. At the end of the step, whatever its outcome, one follow-up step runs, and the kept triggers are reported on `on_trigger` at that step, never on `on_trigger_dropped`. `stop()` drops the mark.
   - Register Command entries with the Agent's audience (the thinker's own name; the talker keeps `None`), and `agent:next` with audience `"agent"`. A single Agent is unaffected, since it observes with its own name.
   - Retire only the Agent's own terminal Command entries.
   - `cancel_command` on the other agent's call id answers that it's the other's and does nothing.
   - **An after-observation hook:** callbacks run right after the Observation is captured. Move the clearing of `agent:next` onto it.
   - **A change hook:** a private callback fired on `register_command` / `unregister_command`, `set_persona_prompt`, the prompt-section calls and `set_output_command`.
   - Give the prompt composition a WICA-section slot: after the application's sections, before the primer, outside `prompt_sections`.
6. **Instrumentation.** `ReactionTrace.agent` and `CommandTrace.agent` (default `"agent"`), the `wica.agent` attribute on the reaction and command spans, and `ReactionTrace.next_note`.
7. **Config: `ThinkerConfig` and the `thinker` block.** Declare the fields once, as data: `AgentConfig`'s fields with the thinker's defaults (`model_timeout` 20, `history_budget` 0.6), plus `wake_on` and `request_timeout`. Refuse a block whose `request_timeout` isn't greater than its `model_timeout`. Then `WicaConfig.thinker`, the loaders (errors at `/thinker/...`), and `resolve_api_key` labelled `"Thinker"`.
8. **The setup contract.** The schema's optional `thinker` property; `check_config` paths under `/thinker`; `check_setup` lists the thinker's extra and key after the agent's, each item once; `required_extras` returns both; `probe` calls both.
9. **`src/wica/thinker.py`: the thinker side and the contract** ([specs/talker-thinker.md](../specs/talker-thinker.md) "Names and modules"). LangChain-free where it can be:
   - **The `Talker` protocol:** describe yourself (persona, sections, Command descriptions, output description), tell me when that changes, stop one output with a reason, stop one Command with a reason.
   - **The activity record:** `ActivityRecord` (events plus `notify`), its entry `agent:thinker:activity` (audience `"thinker"`, triggering on `notify`, archival serializer keeping the full text, `[]` when empty), its rendering with UTC times, the 200-line bound with its "earlier lines dropped" line, and `ActivityWriter` (`heard`, `called`, `saying`, `ended`, `planned`, `declined`, `missed`, `refused`, `reaction_ended`). The `wake_on` modes are applied in `reaction_ended`; a cancelled request and a refusal notify in every mode. The record is cleared on the thinker's after-observation hook.
   - **Requests:** opening one (used by `ask_thinker`), its states, a deadline that lives in the request's own task and runs only until the thinker's first answer, `answer_request` writing progress or the final result.
   - **The thinker's operations:** `answer_request`, `guide_talker`, `correct_talker`, `stop_talker_output(call_id, reason)` and `stop_talker_command(call_id, reason)`, all `triggers_on_completion=False`. An operation that does nothing returns its message and writes a Refused line. The stops call the `Talker` protocol.
   - **The guidance entries:** `agent:guidance` (shared, silent, omitted while empty) and `agent:correction` (shared, triggering, `keep_if_busy`, cleared on the talker's after-observation hook).
   - **A failed step with an open request:** on the thinker's `on_reaction_ended`, a failed outcome with a request open notifies once; a second failure in a row doesn't.
   - **The thinker's sections,** "The talker" and "Supervising the talker" (reduced to "Answering the talker" with `wake_on: "request"`), regenerated when the talker's description changes. The texts are module constants.
   - **The thinker's `set_output_command` raises.**
10. **`src/wica/talker.py`: the framework's Agent as a talker.**
    - **`Talker` implemented over the Agent:** its description, read from the Agent and refreshed on the change hook; the stops through its own cancellation path, writing `stopped_by` / `stop_reason`. A stopped output's pending `<next>` step doesn't run.
    - **`ask_thinker`,** registered on the talker with `keep_if_busy`, which opens a request under its own call id.
    - **The activity feed:** `ActivityWriter` connected to the Agent's Events (`on_trigger`, `on_command`, `on_command_ended`, `on_reaction_ended` with its `next_note`, `on_trigger_dropped`).
    - **The talker's section,** "The thinker", generated from the thinker's application Commands and regenerated when they change.
    - **Reserved names in a pair,** on both agents.
    - **Bookkeeping for steps 9 and 10:** add both modules to the AGENTS.md project map, and `src/wica/thinker.py`, `src/wica/talker.py`, `tests/test_thinker.py`, `tests/test_talker.py` to `talker-thinker.md`'s frontmatter, once the files exist (`tests/test_project_map.py` requires every listed path to exist).
11. **`Wica`.** `wica.thinker`; building the thinker (`name="thinker"`, `wakes_on_shared=False`, `keep_triggers_when_busy=True`, the shared counter) and wiring `thinker.py` and `talker.py` together in `init`; `register_command` / `unregister_command` taking `agent=`; `start` starts World, thinker, talker, and `stop` stops talker, thinker, World; the WARNING at `start` for an audience no agent has.
12. **Docs.** A guide, `docs/guides/talker-thinker.md`: when to add a thinker, the config block, registering a sub-agent Command, what the talker and the thinker each see, the risks still being measured. Update the API reference (`wica.thinker`, `register_command(…, agent=)`, the new `CommandExecution` and `Command` fields, `current_call_id`, `audience` / `keep_if_busy`, the trace fields) and the configuration reference (the `thinker` block). Link the guide from `docs/index.md`.
13. **A live smoke, by hand.** Before the statuses change, run a small script (not a committed test) on one provider pair, once with the talker's output as a tag and once as a tool: the person asks for something long, the talker holds and asks, the thinker starts a sub-agent Command and answers, the talker passes it on; then a wrong reply that the thinker corrects. Most of this feature is prompts, which fake models can't check. Note what was run and seen in the pull request.
14. **Statuses.** `talker-thinker.md` → `Implemented` and the seven `Updated` specs → `Implemented` once lint, pyright and the tests pass. Then this plan → `Done`.

## Tests

- **`tests/test_world.py`:** the audience filter in `get_prompt_snapshot`; both flags on the snapshot.
- **`tests/test_command.py`:** `keep_if_busy` on the `Command`; `current_call_id()` inside a Command and outside one.
- **`tests/test_agent.py`:**
  - an entry for another agent neither renders nor wakes;
  - a shared entry doesn't wake an Agent built with `wakes_on_shared=False`;
  - a `keep_if_busy` trigger during a step runs exactly one follow-up step, and so do three of them;
  - with `keep_triggers_when_busy`, every trigger is kept, and none is reported dropped;
  - the follow-up step runs after a step whose model call failed;
  - a non-terminal update with `wake` triggers and one without doesn't;
  - an Agent doesn't retire another's terminal entry; `cancel_command` on another Agent's id answers that it's the other's and cancels nothing;
  - another agent's entry renders marked, and its own doesn't;
  - the after-observation hook runs before the model call, and `agent:next` is still cleared;
  - the WICA section sits between the sections and the primer and survives a persona change;
  - a progress or stop rendering, and `agent` and `progress` kept on the terminal write;
  - a single-Agent prompt byte-identical to before.
- **`tests/test_instrumentation.py`:** the `agent` field on both records; `next_note` set by a response with a note and `None` otherwise.
- **`tests/test_config.py`, `tests/test_setup.py`:** the block's defaults, its errors at their path, an unknown key in it, `request_timeout` not above `model_timeout` refused, `MissingSecretError` labelled `"Thinker"`; the schema, `check_setup` items listed once, `required_extras` with both, `probe` calling both.
- **`tests/test_thinker.py`**, the thinker side over a stub `Talker`:
  - the activity record renders its events in order and is omitted when empty; past 200 lines the oldest are dropped and counted;
  - it notifies only when a reaction end is taken by `wake_on`, for each mode; a cancelled request and a refusal notify in every mode;
  - Heard and Missed keep the value after the entry has expired;
  - a partial answer is silent, and one with `wake` triggers; a final answer completes the request;
  - a request with no answer fails after the deadline; after a partial answer it stays open past the deadline, and a final answer minutes later still closes it;
  - an answer to a closed or unknown request changes nothing and writes a Refused line; so does a stop of something already over, or of a thinker-owned id;
  - a failed thinker step with a request open runs once more, and a second failure doesn't;
  - guidance replaces the previous one; a correction is a triggering, `keep_if_busy` entry;
  - the stops reach the stub with the call id and the reason;
  - "The talker" follows the stub's description; with `wake_on: "request"` the supervision section is the reduced one;
  - the reserved names are refused on the thinker, and `set_output_command` raises.
- **`tests/test_talker.py`**, the framework talker and the whole pair, over two scripted fake models on one `Wica`:
  - the talker asks, and the end of its reaction wakes the thinker, whose activity record shows heard, called, saying and planned;
  - a declined reaction shows as Declined, and an input dropped while the talker was busy as Missed;
  - a final answer wakes the talker, even while it's busy;
  - a cancelled request appears as ended in the thinker's record and wakes it;
  - a correction wakes the talker once and is cleared;
  - `stop_talker_output` cuts the named output and leaves a newer one alone; the entry shows the reason; the talker isn't woken and its `<next>` step doesn't run;
  - `stop_talker_command` cancels the named Command, and the talker is woken and reads the reason;
  - a sub-agent's completion during a thinker step runs one follow-up step;
  - the catalog follows the thinker's Commands; the description follows the talker's persona;
  - the reserved names are refused on the talker;
  - call ids are unique across both agents.
- **`tests/test_wica.py`:** `wica.thinker` is `None` without the block; `register_command(…, agent="thinker")` raises without a thinker; the start and stop order; the WARNING for an audience no agent has; after a stop with an open request and a restart, the request is cancelled, the record still holds its Ended line, and the guidance is still there.
- **`tests-e2e/test_talker_thinker_fake.py`** (always run, key-less, `-k fake`), the whole loop on scripted fakes:
  - the person asks for a recipe, the talker says a holding phrase and asks, the thinker starts a sub-agent Command and answers partially, the sub-agent completes, the thinker answers finally, and the talker passes the answer on;
  - a wrong reply is corrected out loud after a `correct_talker`.

## Not in this plan

- **Scenarios and measurement** (next plan): the risks in `talker-thinker.md` ("Risks to measure") as benchmark scenarios. That covers the delay from `ask_thinker` to the first answer with supervision on and off, how often corrections are said per talker model, over- and under-correction per check, routing, and answers that interrupt. It also adds the plain-Command baseline, a live e2e case per provider, and `wica.testing` following the thinker.
- **The demo and the Gradio panels** showing the thinker's reactions and the activity record.
- **The later evolutions** in `talker-thinker.md`: built-in sub-agents with their own loop and model, a realtime talker, the fixes for waiting requests.

## Outcome

Built as planned, with these additions and choices:

- **Pair examples.** The setup contract's conformance check needs an example selecting every provider for the new `thinker` block, so `examples/configs/with-thinker/` holds one pair per provider (checked by `tests/test_setup.py`, not run by the demo).
- **`ThinkerConfig.from_dict`**, so the setup contract reads a thinker block without a private parser.
- **A live e2e file,** `tests-e2e/test_talker_thinker.py`, ahead of the scenarios plan: each provider config as the talker, Claude Sonnet 5.5 as the thinker (`WICA_THINKER_MODEL` to swap), four behaviours judged on what reaches the person or what runs: a request through a thinker Command and back, a stale fact corrected, a greeting not interrupted, a dropped request whose Command is cancelled (no ghost execution).
- **Two prompt sentences made explicit** after the first live runs (spec updated): the talker says it is on it in the same response as `ask_thinker` (Haiku 4.5, Gemini and Mistral asked in silence before), and the thinker gives its partial answer with `answer_request(final=false)` when it starts a Command, and never uses one of its own Command ids as a request id (seen once with a failing talker).

**Live smoke (step 13),** by hand on the shop application of the live file, both output modes: a request delegated through the thinker's order lookup came back to the person in 7 to 9 s with every talker that ran (Claude Haiku 4.5, Gemini, Mistral in tool mode, gpt-oss on the Hub); a stale closing time was corrected out loud within 3 to 4 s in tag and tool mode; a dropped request's lookup was cancelled within a second. OpenAI's key had no credits left, so its talker was not run. The results of the committed live file are in the pull request.
