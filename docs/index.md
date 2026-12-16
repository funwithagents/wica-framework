# Documentation

Three ways in, then every page by what you want to do.

| | |
|---|---|
| **See it run** | The [conversation demo](guides/conversation-demo.md): a simulated robot in your browser, one command, no key |
| **Understand it** | [How WICA works](how-it-works.md): the loop, one reaction, what the model reads, in diagrams |
| **Build with it** | [Getting started](getting-started.md): your first agent on the scripted provider, then on a real model |

## By task

| I want to… | Read |
|---|---|
| feed the agent a perception: speech, a sensor, a camera frame | [guides/world-and-inputs.md](guides/world-and-inputs.md) |
| give the agent an action it can take, and cancel | [guides/commands.md](guides/commands.md) |
| make the agent speak to its user | [guides/commands.md](guides/commands.md#make-your-agent-speak) |
| separate what the agent thinks from what it says, by a tag or a tool call | [guides/text-output.md](guides/text-output.md) |
| add or remove an ability while the agent runs | [guides/changing-abilities.md](guides/changing-abilities.md) |
| drive the World with an engine of my own, such as a realtime speech session | [guides/driving-the-world-yourself.md](guides/driving-the-world-yourself.md) |
| run on a model I host, locally or on my own server | [guides/local-models.md](guides/local-models.md) |
| configure the model, the key, the history | [reference/configuration.md](reference/configuration.md) |
| watch the World, the prompts and the transcript in a browser | [guides/gradio-panels.md](guides/gradio-panels.md) |
| test my agent without a key or a network | [guides/testing.md](guides/testing.md) |
| measure how fast it reacts, or see one trace end to end | [guides/latency-and-traces.md](guides/latency-and-traces.md) |
| compare models on my application | [guides/benchmarking.md](guides/benchmarking.md) |
| know what v1 does not do yet | [guides/limits.md](guides/limits.md) |
| find out why nothing happens, or why a call raises | [guides/troubleshooting.md](guides/troubleshooting.md) |
| look up a name, a signature, an Event or an error | [reference/api.md](reference/api.md) |

## Beyond the user documentation

- [specs/](../specs/_index.md) is the normative design: every guarantee with its rationale, one spec per concept, each with a status.
- [examples/](../examples/) holds the conversation demo, the complete application the docs' snippets are cut from.
- [benchmarks/](../benchmarks/README.md) is the framework's own benchmark, with its kept results.
- [AGENTS.md](../AGENTS.md) is the operating manual for working in the repository.
