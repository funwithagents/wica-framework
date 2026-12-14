# A thinker beside your agent

Your agent runs a small, fast model so that it answers within a second. A small model can't carry long or hard tasks, and nothing checks what it says. A **thinker** is a second agent on the same World, running a big model: it answers the agent's requests, starts long work in the background, and corrects the agent when it is wrong. In the pair, your agent is called **the talker**.

Your application stays written for one agent. You add a `thinker` block to the config, and optionally register the long-running work the thinker may start. Without the block nothing changes. The design is [specs/talker-thinker.md](../../specs/talker-thinker.md).

## When to add one

Add a thinker when your agent must:

- answer questions that need a lookup, several steps or knowledge a small model lacks;
- start work that takes seconds or minutes (a search, a booking, another model) and keep talking meanwhile;
- stay consistent with facts it is not told directly, or with what the person said earlier.

It costs one big-model call after each of your agent's reactions (fewer with [`wake_on`](#waking-it-less-often)). The thinker never speaks: everything the person hears still comes from your agent, in its own words.

## The config

```json
{
  "agent":   { "provider": "anthropic", "model": "claude-haiku-4-5" },
  "thinker": { "provider": "anthropic", "model": "claude-sonnet-5-5",
               "context_window": 1000000,
               "model_kwargs": { "output_config": { "effort": "low" } } }
}
```

The `thinker` block takes every field of the `agent` block, with its own defaults (`model_timeout` 20 s, `history_budget` 0.6), plus `wake_on` and `request_timeout` ([../reference/configuration.md](../reference/configuration.md#the-thinker-block)). Its key is read like the agent's. A big model at low reasoning effort answers within one or two seconds and is enough for most requests; reasoning effort goes through `model_kwargs`, per provider. `examples/configs/with-thinker/` has one pair per provider.

## A thinker on the fake provider

The whole loop, key-less: the person asks for a recipe, the talker says it is on it and asks the thinker, the thinker starts a search and answers once it completes, and the talker passes the answer on.

```python
import asyncio
import time

from wica import Wica
from wica.config import WicaConfig
from wica.content import TextPart

config = WicaConfig.from_dict({
    "agent": {"provider": "fake", "model": "talker", "model_kwargs": {"delay_s": 0, "script": [
        {"text": "<say>Sure, let me look into it.</say>",
         "tool_calls": [{"name": "ask_thinker", "args": {"request": "a recipe with leeks"}}]},
        {"text": "<say>I found one: a leek and potato soup.</say>"},
    ], "default": {"text": "<noop/>"}}},
    "thinker": {"provider": "fake", "model": "thinker", "history_budget": None,
                "model_kwargs": {"delay_s": 0, "script": [
        {"tool_calls": [
            {"name": "search_recipes", "args": {"ingredient": "leeks"}},
            {"name": "answer_request",
             "args": {"call_id": "c2", "text": "started search_recipes as c3", "final": False}},
        ]},
        {"tool_calls": [{"name": "answer_request",
                         "args": {"call_id": "c2", "text": "leek and potato soup"}}]},
    ], "default": {"text": "<noop/>"}}},
})
wica = Wica.init(config)


def say(text: str) -> str:
    """Speak to the person."""
    print("robot says:", text)
    return "ok"


async def search_recipes(ingredient: str) -> str:
    """Search the recipe database for an ingredient."""
    await asyncio.sleep(0.2)
    return "leek and potato soup"


wica.set_output_command(say)
wica.register_command(search_recipes, agent="thinker")  # the thinker's, not the talker's
wica.world.register(
    "speech_input", str,
    serialize_fn=lambda value, previous: [TextPart(f'The person said: "{value}"')],
    triggers_llm_call=True,
)
wica.start()
wica.world.update("speech_input", "Can you find me a recipe with leeks?")
time.sleep(2)
wica.close()
```

The ids are those the pair hands out: the talker's output is `c1`, its request `c2`, the thinker's search `c3`. A real thinker reads them in its prompt.

## What each one does

| | The talker (`wica.agent`) | The thinker (`wica.thinker`) |
|---|---|---|
| Sees | Your entries, its Commands, the thinker's guidance and corrections | Everything the talker sees, plus its own Commands, entries registered for it, and a record of what the talker heard, said and did |
| Is woken by | Your inputs, its Command completions, the thinker's answers and corrections | The end of each talker reaction, its own Command completions, entries registered for it |
| Can do | Speak, your Commands, `ask_thinker` | Answer a request (`answer_request`), give standing guidance (`guide_talker`), correct the talker out loud (`correct_talker`), stop one of its outputs or Commands, and the Commands you register for it |

- **A request** is the talker's `ask_thinker` Command, running until the thinker answers. The thinker may answer partially first ("started a search"): the talker reads it if the person asks how it's going. A request nobody picks up fails after `request_timeout` seconds; once the thinker has answered at all, it stays open until its final answer, however long the work takes.
- **Long work** is a Command you register on the thinker: `wica.register_command(fn, agent="thinker")`. Any async function: a search, a call to another model, a booking. The thinker starts it, and its completion wakes the thinker, which passes the result on. The talker never sees these Commands.
- **Facts for the thinker only** go in an entry registered with `audience="thinker"`: `wica.world.register("shop_notice", str, serialize_fn=..., audience="thinker")`. The thinker reads it and corrects the talker when it contradicts it. An entry with `audience="agent"` is the talker's only.
- **Personas.** Your persona and sections stay the talker's. The thinker is told what the talker is (its persona, sections, Commands and output) and how to supervise it; `wica.thinker.set_persona_prompt(text)` adds your own instructions for it.

## Waking it less often

`wake_on` in the `thinker` block chooses which talker reactions wake the thinker: `"every_reaction"` (the default), `"output"` (only those that said something or called a Command) or `"request"` (only those that called `ask_thinker`: the thinker answers requests and no longer supervises). In every mode it is also woken by a cancelled request, by its own Commands and by entries registered for it.

## What we measured, and what is still being measured

Against live providers (`tests-e2e/test_talker_thinker.py`: Claude Haiku 4.5, Gemini, Mistral and gpt-oss on the Hub as talkers, Claude Sonnet 5.5 as thinker), the pair delegated an order lookup through a thinker Command and passed the result on within 7 to 9 seconds, corrected a stale closing time out loud within 3 to 4 seconds, and cancelled its lookup within a second when the person dropped the request. A greeting was not interrupted; the thinker sometimes left silent standing guidance.

Still being measured ([specs/talker-thinker.md](../../specs/talker-thinker.md), "Risks to measure"):

- **The wait for an answer.** The thinker wakes after every talker reaction, so a request may wait for a supervision step to end.
- **How often a small talker follows guidance**, and whether it says a holding phrase before asking (some models ask in silence).
- **Over- and under-correction**, per supervision check.
- **Cost**: one big-model call per talker reaction.
- **Interruptions**: an answer or a correction starts a talker step at once, and what it says replaces what was being said.

The Gradio panels and `wica.testing` follow the talker only, for now.
