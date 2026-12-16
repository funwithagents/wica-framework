# Keeping the triggers that arrive during a step

**Status:** Todo

Builds [specs/agent.md](../specs/agent.md) "Triggers that arrive during a step" and its consequences in [specs/instrumentation.md](../specs/instrumentation.md) (`on_trigger_dropped`, `coalescing_wait`, `busy_time`), [specs/wica.md](../specs/wica.md) (the facade Events), [specs/wica-tester.md](../specs/wica-tester.md) ("dropped inputs", `"ready"`, open question 5), [specs/benchmark.md](../specs/benchmark.md), [specs/conversation-demo.md](../specs/conversation-demo.md), [specs/gradio-contrib.md](../specs/gradio-contrib.md) and [specs/fake-provider.md](../specs/fake-provider.md).

**Why.** The Agent drops a trigger that arrives while a step is in flight: a person speaking while the model thinks, a sensor, the completion of one of its own Commands is never answered unless something else wakes the Agent later. Keeping them for one follow-up step answers every one of them, late rather than never, and a trigger whose value is no longer true by then (its time-to-live reset it, or it was written again) wakes nothing, by a rule the entry's own `ttl` already declares.

**Left out.** Interrupting a step in flight, concurrent reactions, `cancel_reaction` (specs/agent.md, "Future improvements"). An agent that drops its own inputs on purpose: none on `main` does; a pair of agents that needs one decides it when built.

## Steps

1. **The Agent** (`src/wica/agent.py`):
   - `_handle_trigger`: while `_busy`, the trigger is appended to a kept list, as a `_PendingTrigger` (the entry as it triggered, its arrival, the writer's context); logged at DEBUG; nothing emitted.
   - At the end of `_run_batch`, after `on_reaction_ended` and while the Agent is running: each kept trigger is checked against the World (`get_entry(key).current.id` equal to the kept version; an unregistered key is not). The lapsed ones are emitted on `on_trigger_dropped`, logged at INFO as lapsed; the others go into the window batch, `window_opened_at` set to the earliest arrival among them, and the window is flushed at once: one follow-up step.
   - `stop()` clears the kept list with the window.
   - Comments that describe the drop rewritten (`_handle_trigger`, `_flush_window`, the Events' list in `__init__`).
2. **Instrumentation**: nothing new in the records. `TriggerTrace.arrived_at` is each trigger's own arrival; the follow-up reaction's `coalescing_wait` is the wait for the step in flight.
3. **Demo** (`examples/conversation_demo/app_ui.py`): the docstring of `_session_panels` that says a busy trigger never appears.
4. **Docs**: `docs/guides/limits.md`, `world-and-inputs.md`, `troubleshooting.md`, `latency-and-traces.md`, `benchmarking.md`, `docs/reference/api.md`, `docs/index.md`: kept, then lapsed, never dropped for being late.
5. **Every test that pins the drop** (`tests/`, `tests-e2e/`) rewritten to the new behaviour, or removed where it pinned only the drop.
6. **Statuses**: the specs changed above stay or go back to `Implemented`; this plan `Done`, in both the files and the indexes.

## Tests

`tests/test_agent.py`, on the fake model:

- a trigger written while a step is in flight is answered by one follow-up step once that step ends, and `on_trigger` fires for it then, not before;
- three triggers during one step run one follow-up step, with three `on_trigger`s, and a follow-up reaction whose `coalescing_wait` covers the wait;
- a kept trigger whose entry's `ttl` resets it before the step ends lapses: `on_trigger_dropped` fires once with it, and no step runs;
- a kept trigger whose entry is written again by a write that does not trigger lapses; one written again by a write that triggers is answered once, by the newer version;
- a kept trigger whose entry is unregistered lapses;
- a step that ends in a model error or a timeout still runs the follow-up step;
- the completion of a Command arriving during a step wakes the follow-up step;
- `stop()` while a trigger is kept runs no step after.

`tests/testing/`: the Harness counts a lapsed trigger as a dropped input, and a kept one as none; `"idle"` waits for the follow-up step a kept trigger wakes.

## Risks

- **Back-to-back steps.** An Agent that is woken continuously never rests between steps; the bound is the triggers' own rate, as before, plus one step. A `<next>` chain is still bounded by `max_next_steps`.
- **Tests and scenarios that relied on the drop**, by timing or by a step count: an extra step can now follow. The live tier's scenarios already wait for `"ready"` before talking over the agent.
