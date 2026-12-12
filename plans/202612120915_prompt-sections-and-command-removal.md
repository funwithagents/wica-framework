# Prompt sections and removing a Command

**Status:** Done

Builds [specs/agent.md](../specs/agent.md) "Prompt sections", [specs/commands.md](../specs/commands.md) "Removing a Command" and their mirrors on `Wica` ([specs/wica.md](../specs/wica.md)).

**Why.** An application that assembles its agent from parts (a voice, hand signs, a game) adds text and Commands per part, and later takes a part away. Today it can only concatenate its text into the persona before `Wica.init`, and a registered Command cannot be removed. These are the two primitives such an application needs from the framework; activating a part while running is the application's, built on them.

## Steps

1. **`Agent.add_prompt_section(name, text)` / `update_prompt_section(name, text)` / `remove_prompt_section(name)` / `prompt_sections`**: an ordered `name → text` dict kept beside the resolved persona; `_compose_system_prompt` composes from the persona and the sections (persona verbatim when there is none), so `set_output_command` keeps them. An update keeps the section's place. Empty, duplicate and unknown names raise `ValueError`.
2. **`Agent.unregister_command(name)`**: refuses a reserved name or one not registered (`ValueError`), deletes it, rebinds the model.
3. **A call runs the Command its step was bound to**: `_dispatch_command` takes the Command read from the step's binding and hands it to `_run_command`, instead of a lookup in the live registry when the task starts, so a removal during the model call or while the call runs does not fail it.
4. **`Wica`**: `unregister_command`, `add_prompt_section`, `remove_prompt_section`, `prompt_sections`, delegating.
5. **Docs**: `docs/reference/api.md` (the `Wica` surface, the two bullets, the `ValueError` row), `docs/guides/commands.md` ("Taking a Command away").

## Tests

`tests/test_agent.py`: reserved and unregistered names refused; the binding of three successive model calls (with, without, with again); a running call of a removed Command completes with its result; a call from a step bound to the Command completes though the Command was removed during the model call; sections placed between persona and primer in order, an update in place, removal back to the bare prompt; empty, duplicate and unknown names refused with the prompt unchanged; sections kept across setting and clearing the output Command; a section added while running reaches the next model call's system message. `tests/test_wica.py`: the delegations.

Live: `tests-e2e/test_wica.py`, one case per provider config — the model calls `wave`, `wave` is removed, the next request (its history holding the call, its tools without `wave`) is answered. Passed on 2026-12-12 for all six configs (one run skipped once: the Gemini model did not call `wave`).
