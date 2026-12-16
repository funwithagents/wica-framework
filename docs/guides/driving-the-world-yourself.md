# Driving the World yourself

A `Wica` usually holds the framework's Agent: a model called from this process, which reads the World and issues Commands. Some engines reason elsewhere: a session held on a realtime speech server, for instance, where the model hears, thinks and speaks on the server. An application can keep WICA's World, its loop and its Events, and drive the World with such an engine itself.

## A `Wica` without an Agent

Leave the `agent` block out of the config ([reference/configuration.md](../reference/configuration.md#no-agent-block)):

```python
from wica import Wica, WicaConfig

wica = Wica.init(WicaConfig())   # or WicaConfig.from_dict({})
assert wica.agent is None
```

No provider is imported and no key is read. The World is used as with an Agent ([world-and-inputs.md](world-and-inputs.md)): register entries, update them, listen to them.

## Who does what

| | The `Wica` | Your engine |
|---|---|---|
| The World, the loop | Owns them; `start()`, `stop()`, `close()` | Reads and writes the World on that loop (`wica.world`) |
| Commands, persona, prompt sections, guards, the output Command | Its methods raise: it has no Agent to give them to | Holds its own |
| The agent Events (`on_agent_trigger`, `on_agent_command`, `on_agent_reaction_ended`, …) | Owns them | Emits on them, with the framework's records (`ReactionTrace`, `CommandTrace`, `CommandIssued`) |

Start your engine after `wica.start()` and stop it before `wica.stop()`, so that it can still write to the World while it stops.

## Emitting the Events

What subscribes to a `Wica` (the [Gradio panels](gradio-panels.md), a latency collector, your own log) reads the `on_agent_*` Events. Emit on those that mean something for your engine, with the payloads [the reference](../reference/api.md#events) gives each:

```python
from wica import CommandIssued

wica.on_agent_trigger.emit(entry)   # a World entry your engine reacted to
wica.on_agent_command.emit(CommandIssued(name="wave", args={}, call_id="c1"))
```

An Event nobody emits on stays silent. The panels cannot read the name of the output Command from an Agent: give it to them (`TranscriptLog(wica, output_command_name="say")`, the same for `ReactionLog`).

## What is not covered

The tester works on such a `Wica` too: give `TestRun` your engine's Commands and the name of its output Command (`TestRun(wica, commands=…, output_command_name="say")`), and it follows your engine through the Events it emits. The scripted tester, which mirrors the Commands to call them, sees only those you give. And `Wica` does not take your engine as an argument or start it for you; [specs/wica.md](../../specs/wica.md) keeps that as an open question.
