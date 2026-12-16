# WICA

**WICA is an agentic framework for agents that perceive and act, not only chat**: a social robot that hears, sees and speaks, an assistant that watches sensors and acts on them. It runs on a hosted model or, fully local, on one you run on your own machine.

https://github.com/user-attachments/assets/de78dc32-92d1-4b9a-8ae2-7659202909a2

## How it works

You keep a **World** of state up to date. When it changes, the **Agent** wakes, reads it and decides. What it decides runs as **Commands**, and each Command reports back into the World.

```mermaid
flowchart LR
    inputs["Inputs:<br/>speech, a camera frame, a sensor"]
    world[("World:<br/>the agent's state")]
    agent["Agent:<br/>a language model"]
    commands["Commands:<br/>move, call an API"]
    output["The output Command:<br/>speak"]

    inputs -- "update an entry" --> world
    world -- "a change wakes it" --> agent
    agent -- "calls" --> commands
    agent -- "writes what it says" --> output
    commands -- "running, complete, failed, cancelled" --> world
```

The name is the model:

| | Pillar | What it is |
|---|---|---|
| **W** | World | The agent's current state: named, typed entries, rendered into the prompt at every step |
| **I** | Inputs | Perceptions entering the World. An entry marked as an Input wakes the Agent when it changes |
| **C** | Commands | The agent's actions: plain functions that run asynchronously and can be cancelled |
| **A** | Agent | The loop that reads the World, calls the model and issues Commands |

Three ideas make it different from a chat loop:

- **State, not a transcript.** You do not append messages. You update entries, and every step renders the current World.
- **Actions take time.** A Command runs in the background and is visible in the World while it runs, so the agent can see it, wait for it, or cancel it.
- **Thinking and talking are separate.** The model speaks through one function of yours. Everything else it writes stays private.

[docs/how-it-works.md](docs/how-it-works.md) shows each of these in a diagram.

## Try it in a minute

No key, no account: the demo on a scripted model, from a checkout.

```
git clone https://github.com/funwithagents/wica-framework.git && cd wica-framework
uv run --group demo python -m examples.conversation_demo.app --config examples/configs/fake.json
```

Open the address it prints. You get a simulated social robot with buttons for what it would perceive, its actions as they run, the live World, and the exact prompt of every step.

With a real model, set its key and drop the `--config`:

```
export ANTHROPIC_API_KEY=sk-ant-...
uv run --group demo python -m examples.conversation_demo.app
```

The demo's tabs, options and config folder are in [docs/guides/conversation-demo.md](docs/guides/conversation-demo.md).

> [!NOTE]
> **Building an interaction with a voice, a camera or a robot?** Look at [wica-interaction](https://github.com/funwithagents/wica-interaction) first: the application built on WICA, with speech recognition, voices, vision and robot bodies already assembled.

## Quick start

Everything goes through one object, `Wica`. You build it from a config, give it its persona, set the output Command, register the World entries and Commands, start it, and feed it perceptions; it runs on its own thread and what the model says reaches your output Command:

```python
import threading

from wica import AgentConfig, TextPart, Wica, WicaConfig

config = WicaConfig(
    agent=AgentConfig(
        provider="anthropic",
        model="claude-haiku-4-5",
    )
)
replied = threading.Event()


async def say(text: str) -> None:
    """Speak out loud to the person in front of you."""  # the model reads this docstring
    print("robot says:", text)  # your voice goes here
    replied.set()


wica = Wica.init(config)  # owns the event loop, the World and the Agent
wica.set_persona_prompt("You are a friendly social robot.")  # who the agent is: yours, not config
wica.set_output_command(say)  # the model speaks by writing <say>…</say> in its text
wica.world.register(
    "speech_input",
    str,
    serialize_fn=lambda value, previous: [TextPart(f'The person said: "{value}"')],
    triggers_llm_call=True,  # a new value wakes the Agent: this entry is an Input
)
wica.start()

wica.world.update("speech_input", "Hello robot!")  # a perception arrives, from any thread
replied.wait(timeout=30)  # the Agent wakes, reasons and speaks on its own loop
wica.close()
```

`say` receives the whole text of each `<say>` tag once the tag closes; annotate its first parameter `OutputStream` instead of `str` and it receives the words as the model writes them ([docs/guides/commands.md](docs/guides/commands.md#make-your-agent-speak)). Swap the `AgentConfig` for `provider="fake"` and a `script` in `model_kwargs` and the same program runs with no key and no network, the model answering as scripted. The complete first agent, with a Command the robot performs, the lifecycle in a host of your own and the config in a JSON file, continues in [docs/getting-started.md](docs/getting-started.md).

## What WICA gives you

| | |
|---|---|
| **A World, not a chat log** | Named, typed entries, versioned and timestamped, each rendered into the prompt the way you choose ([the World and its Inputs](docs/guides/world-and-inputs.md)) |
| **Reactive** | One flag makes an entry wake the Agent. `update()` is callable from any thread, and bursts are merged into one step |
| **Multimodal in** | An entry renders as text or as an image: a camera frame while it is fresh, a line of text once it is history |
| **Actions that run, and can be stopped** | A Command is a plain sync or async function. Each call is tracked in the World and can be cancelled, by you or by the model ([Commands](docs/guides/commands.md)) |
| **Streamed, cancellable speech** | The model's words reach your voice as it writes them, and speaking again cuts off what was playing ([make your agent speak](docs/guides/commands.md#make-your-agent-speak)) |
| **Abilities that come and go** | Entries, Commands and prompt sections can be added and removed while the agent runs ([changing what the agent can do](docs/guides/changing-abilities.md)) |
| **Or your own engine** | A `Wica` can run without its Agent: the World, the Events and the panels around an engine of yours, such as a realtime speech session ([driving the World yourself](docs/guides/driving-the-world-yourself.md)) |
| **Hosted or local** | Anthropic, OpenAI, Gemini, Mistral, the Hugging Face Hub, or a model on your own machine behind `llama-server`, `mlx_lm.server` or Ollama ([local models](docs/guides/local-models.md)) |
| **Observable** | Ten Events, OpenTelemetry spans, and three Gradio panels showing the World, the prompts and the transcript live ([panels](docs/guides/gradio-panels.md), [latency and traces](docs/guides/latency-and-traces.md)) |
| **Testable and comparable** | A scripted `fake` provider for tests with no key, a harness that measures a running agent, and a benchmark across models ([testing](docs/guides/testing.md), [benchmarking](docs/guides/benchmarking.md)) |

## Install

Python 3.12+. The package is not on PyPI; add it from its git URL with the extra of the provider you use. Core `wica` bundles no model provider:

```
uv add "wica[anthropic] @ git+https://github.com/funwithagents/wica-framework"
```

| Extra | Adds | You need it for |
|---|---|---|
| *(none)* | `langchain`, `langchain-core`, `opentelemetry-api` | The framework and the scripted `fake` provider |
| `anthropic` | `langchain-anthropic` | `provider: "anthropic"` |
| `openai` | `langchain-openai` | `provider: "openai"` |
| `gemini` | `langchain-google-genai` | `provider: "gemini"`, Gemini through the Gemini Developer API |
| `mistral` | `langchain-mistralai` | `provider: "mistral"`, Mistral through La Plateforme |
| `huggingface-hub` | `langchain-huggingface` | `provider: "huggingface-hub"`, the Hub's serverless Inference Providers |
| `openai-compatible` | `langchain-openai` | `provider: "openai-chat-completions-compatible"`, a model you host behind any server speaking OpenAI's Chat Completions API: llama.cpp, Ollama, LM Studio, vLLM ([docs/guides/local-models.md](docs/guides/local-models.md)) |
| `gradio` | `gradio` | The three observability panels of `wica.contrib.gradio` |

Selecting a provider whose extra is not installed fails at `Wica.init` with an `ImportError` naming it. **Platforms:** macOS on Apple silicon, Linux (x86_64, arm64) and Windows; WICA is pure Python and CI runs the fast tier on all four.

## Documentation

| | |
|---|---|
| [docs/how-it-works.md](docs/how-it-works.md) | The model in diagrams: the loop, one reaction, what the model reads, a Command's life |
| [docs/getting-started.md](docs/getting-started.md) | Your first agent on the scripted provider, then on a real model |
| [docs/index.md](docs/index.md) | Every page, by what you want to do |
| [docs/reference/api.md](docs/reference/api.md) | Every name, signature, Event and error |
| [docs/reference/configuration.md](docs/reference/configuration.md) | Every config field and provider |

## Project status

> [!WARNING]
> **Under development: the API may change.** WICA is at version 0.1 and is being shaped as it is used. Classes, config fields and module layout can change between commits, without a deprecation period. If you depend on it, pin a commit (`wica[anthropic] @ git+https://github.com/funwithagents/wica-framework@<sha>`). The v1 Agent runs one reasoning step at a time ([docs/guides/limits.md](docs/guides/limits.md)).

> [!TIP]
> **Feedback is welcome: open an issue.** Bug reports, questions and reports from models the author does not test on go to [the issue tracker](https://github.com/funwithagents/wica-framework/issues). The project is developed by one person and is not taking pull requests yet; [CONTRIBUTING.md](CONTRIBUTING.md) says why and how to help anyway.

## How it is developed

WICA is spec-driven: each concept has one spec under [specs/](specs/_index.md), written before the code, and tests at two levels pin it. `tests/` is fast and needs no network; `tests-e2e/` runs the full loop, scripted and on live providers. CI runs the gate on Linux, macOS and Windows ([specs/ci.md](specs/ci.md)). [AGENTS.md](AGENTS.md) is the operating manual for working in the repository, with the project map and the commands of the gate.

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
