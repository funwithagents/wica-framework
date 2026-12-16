# How WICA works

WICA in diagrams: the loop, one reaction step by step, what the model reads, a Command's life, how the agent speaks, and what you can change while it runs. Each section links to the page that has the detail. To write code right away, go to [getting-started.md](getting-started.md).

## The loop

Four parts. You write the Inputs and the Commands; WICA runs the World and the Agent.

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

| Part | What it is | You write |
|---|---|---|
| **World** | Named, typed entries holding the agent's current state | one `register` per entry, and how it reads in the prompt |
| **Input** | An entry whose change wakes the Agent | an `update` whenever a perception arrives, from any thread |
| **Agent** | The loop that renders the World, calls the model and issues Commands | a persona, and the config that names the model |
| **Command** | An action the model can call | a plain sync or async function |
| **Output Command** | The one function that receives what the model says to its user | your voice, a chat bubble, a robot's mouth |

The loop closes on itself: a Command that finishes updates its own World entry, which wakes the Agent again. That is how the agent learns the result of what it did, and how it chains actions.

## One reaction, step by step

A person says "Dance for me!" to a robot with one Command, `dance`, and a voice.

```mermaid
sequenceDiagram
    participant App as your code
    participant World
    participant Agent
    participant Model as the model
    participant Cmd as dance()
    participant Say as say()

    App->>World: update speech_input
    World->>Agent: the entry is an Input: wake
    Agent->>Model: the World, rendered as a prompt
    Model-->>Agent: call dance
    Agent->>Cmd: start it as a task
    Agent->>World: the call's entry reads running
    Cmd-->>World: the entry reads complete, with the result
    World->>Agent: a Command ended: wake
    Agent->>Model: the World again, with the result
    Model-->>Agent: text holding a say tag
    Agent->>Say: the words, as they are written
```

- **Updates arriving together make one step.** Triggers within a 200 ms window are merged ([guides/world-and-inputs.md](guides/world-and-inputs.md#bursts-are-coalesced)).
- **One step at a time.** A trigger that arrives while a step is in flight waits for it: once the step ends, the triggers that arrived meanwhile run one follow-up step together ([guides/limits.md](guides/limits.md)).
- **The end of speech wakes nothing**, unless the model asked for another turn.

## What the model reads

Every step sends the same three layers. The first two change rarely, so a provider can cache them; the last is the World as it is now.

```mermaid
flowchart TB
    subgraph system["The system prompt"]
        direction TB
        persona["your persona"]
        sections["your prompt sections, in the order added"]
        primer["WICA's runtime primer:<br/>how to read observations, call Commands and speak"]
        persona --> sections --> primer
    end

    history["History:<br/>what each earlier step observed and did"]
    now["Now:<br/>the World entries, each rendered by its own function,<br/>and the Commands still running"]

    system --> history --> now
```

- **You never build a message list.** You update entries; WICA renders them, and keeps each step's observation as history.
- **An entry controls its own rendering**: as text or an image, differently once it is history, left out of the prompt, or expiring after a delay ([guides/world-and-inputs.md](guides/world-and-inputs.md#what-the-model-sees)).
- **History can be bounded**, by a number of reactions or by a share of the model's context window ([reference/configuration.md](reference/configuration.md#history-bounds)).

## A Command's life

A Command does not block the model. The model gets an acknowledgement at once, and the outcome arrives later as an observation.

```mermaid
stateDiagram-v2
    [*] --> running: the model calls it
    running --> complete: the function returns
    running --> failed: the function raises
    running --> cancelled: cancel_command, stop() or close()
    complete --> [*]
    failed --> [*]
    cancelled --> [*]
```

- **Each call has its own World entry**, `agent:command:<call_id>`, which the model sees at every step while it runs.
- **Every end wakes the Agent**, so it can say what happened or do the next thing.
- **The model can cancel its own action** with the built-in `cancel_command`: the person says "Stop!" while the dance runs.
- **All the Commands of one response start together** and run concurrently ([guides/commands.md](guides/commands.md)).

## Thinking and talking

What a model writes serves two purposes: its own reasoning, and what it means to tell the person. WICA separates them.

```mermaid
flowchart LR
    response["The model's response"]
    tag["text inside the output tag"]
    outside["text outside the tag"]
    calls["tool calls"]
    noop["a noop tag"]

    voice["your output Command:<br/>heard by the person"]
    private["private:<br/>shown in traces, never said"]
    commands["your Commands"]
    nothing["no reaction"]

    response --> tag --> voice
    response --> outside --> private
    response --> calls --> commands
    response --> noop --> nothing
```

- **The words stream.** Your function receives them as the model writes them, so a voice starts on the first words.
- **An utterance is tracked like a Command**: speaking again cuts off the speech still playing, and it can be cancelled.
- **Staying silent is a choice** the model makes per step.
- **Some models do better calling the output as a tool** instead of writing a tag. That is one argument ([guides/text-output.md](guides/text-output.md)).

## What you can change while it runs

The agent's abilities are not fixed at start. Each building block can be added and removed while the agent runs, and takes effect at the next step.

| Building block | Add | Remove |
|---|---|---|
| A World entry | `wica.world.register` | `wica.world.unregister` |
| A Command | `wica.register_command` | `wica.unregister_command` |
| A prompt section | `wica.add_prompt_section` | `wica.remove_prompt_section` |
| A response guard | `wica.add_response_guard` | `wica.remove_response_guard` |
| The persona, the output Command | `wica.set_persona_prompt`, `wica.set_output_command` | set again |

Put together, these let an application package an ability (a game, a sense, a tool) and switch it on and off as a whole ([guides/changing-abilities.md](guides/changing-abilities.md)).

## One object, one loop

Everything goes through one object, `Wica`. It owns one event loop, in a thread of its own unless you give it yours. Your Commands and Event handlers run on that loop; `update()` can be called from any thread ([reference/api.md](reference/api.md#contracts)).

## With an engine of your own

The Agent is optional. A `Wica` built from a config with no `agent` block is the World, the loop and the Events, and an engine of yours (a realtime speech session, a planner) reads the World and runs the Commands in its place ([guides/driving-the-world-yourself.md](guides/driving-the-world-yourself.md)).

## Seeing it work

- **Ten Events** report every trigger, prompt, Command and reaction, and OpenTelemetry spans join your own traces ([guides/latency-and-traces.md](guides/latency-and-traces.md)).
- **Three Gradio panels** show the World, the prompts and the transcript live ([guides/gradio-panels.md](guides/gradio-panels.md)).
- **The conversation demo** puts them around a simulated robot ([guides/conversation-demo.md](guides/conversation-demo.md)).
