# Changing what the agent can do while it runs

An agent's abilities do not have to be fixed at start. A game begins and ends, a sensor is plugged in, a tool is only offered in one mode. This page shows how to add and remove an ability as a whole. The rules of each call are in [../reference/api.md](../reference/api.md#the-wica-surface).

## An ability is several pieces

To the model, one ability is usually three things at once:

| Piece | What it gives the model | Add | Remove |
|---|---|---|---|
| World entries | what it perceives, and the ability's own state | `wica.world.register` | `wica.world.unregister` |
| Commands | what it can do | `wica.register_command` | `wica.unregister_command` |
| A prompt section | the text that teaches when and how to use them | `wica.add_prompt_section` | `wica.remove_prompt_section` |

Two more pieces are sometimes part of it: a response guard that checks the model's answers (`wica.add_response_guard`, experimental), and the output Command, when the ability is a voice (`wica.set_output_command`).

Adding only some of them is the usual mistake. A Command without its section is a tool the model does not know when to call. A section without its Command describes something the model cannot do, and it will pretend.

## Add and remove them together

Keep the pieces of one ability in one place, with one function that adds them and one that removes them. A number-guessing game:

```python
def add_game(wica):
    wica.world.register(
        "game_state",
        str,
        serialize_fn=lambda value, previous: [TextPart(f"The game: {value}")],
    )
    wica.register_command(start_round)
    wica.register_command(check_guess)
    wica.add_prompt_section(
        "game",
        "## The guessing game\n\n"
        "Call `start_round` when the person wants to play, "
        "then `check_guess` with each number they say.",
    )


def remove_game(wica):
    wica.remove_prompt_section("game")
    wica.unregister_command("check_guess")
    wica.unregister_command("start_round")
    wica.world.unregister("game_state")
```

Both can be called before `start()` or while the agent runs.

- **Add the section last, remove it first.** The model is then never told about a Command it does not have.
- **Each name is unique.** A key, a Command name or a section name already taken raises `ValueError`. Catch it in `add_game` and remove what was already added, so a refused ability leaves nothing behind.
- **Prefix the names with the ability's** (`game_state`, the `game` section) so two abilities never collide.

## What happens at the next step

| You | The model, from its next step |
|---|---|
| register an entry | reads it in the World, once it holds a value |
| unregister an entry | no longer reads it. Nothing is triggered, and its listeners are gone |
| register a Command | has it as a tool |
| unregister a Command | no longer has it. A call already running finishes; cancel it by its `call_id` if it must stop |
| add or remove a section | reads the new system prompt |

- **The past is kept.** What earlier steps observed and called stays in the history, rendered as it was, removed entries and Commands included. Every supported provider accepts a history holding calls to a Command that is gone.
- **A late call is corrected.** If the model still calls a removed Command, the response is sent back to it with a correction.
- **A step in flight is not changed.** It ends with what it started with.

## What it costs

The system prompt is the part of the prompt a provider caches. Adding, updating or removing a section changes it, so the next call pays for the whole prefix once. Registering or removing a Command changes the tools the model is bound with, which can cost the cached prefix too.

- **Switch abilities at natural moments**: a game starting, a mode changing. Not on every turn.
- **State that changes often belongs in a World entry**, not in a section. An entry is rendered in the last part of the prompt and costs nothing in the cache.

## Tell the agent what changed

The model learns a new ability from its section at the next step, but nothing wakes it. When the change should be acted on at once ("the game is ready, say so"), write to an Input after adding the ability, so a step starts with the new prompt:

```python
add_game(wica)
wica.world.update("speech_input", "Let's play the guessing game!")
```

## Going further

- [commands.md](commands.md#taking-a-command-away): removing a Command, in detail.
- [world-and-inputs.md](world-and-inputs.md#removing-an-entry): removing an entry.
- [../how-it-works.md](../how-it-works.md#what-the-model-reads): where the sections sit in the prompt.
