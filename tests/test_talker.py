"""The framework Agent as the talker, and the whole pair on one World (specs/talker-thinker.md).

Two Agents over programmable models, wired by `wica.talker.connect` as `Wica.init` wires them.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from wica.agent import Agent, CallIds
from wica.command import Command
from wica.config import AgentConfig
from wica.content import TextPart
from wica.talker import connect
from wica.thinker import ACTIVITY_KEY, CORRECTION_KEY, ThinkerSide, WakeOn
from wica.world import World

from tests.test_agent import ProgrammableChatModel, wait_until

WAIT = 3.0

Respond = Callable[[list[BaseMessage]], Awaitable[AIMessage]]


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    new_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=new_loop.run_forever, daemon=True)
    thread.start()
    yield new_loop

    async def cancel_leftovers() -> None:
        tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run_coroutine_threadsafe(cancel_leftovers(), new_loop).result(WAIT)
    new_loop.call_soon_threadsafe(new_loop.stop)
    thread.join(timeout=WAIT)
    new_loop.close()


@pytest.fixture
def world(loop: asyncio.AbstractEventLoop) -> Iterator[World]:
    w = World(loop)
    w.start()
    yield w
    w.stop()


def text(content: str) -> AIMessage:
    return AIMessage(content=content)


def calls(*items: tuple[str, dict[str, Any]], content: str = "") -> AIMessage:
    return AIMessage(
        content=content,
        tool_calls=[
            {"name": name, "args": args, "id": f"t{i}"}
            for i, (name, args) in enumerate(items)
        ],
    )


def scripted(*steps: AIMessage | Respond) -> Respond:
    """Each call takes the next step (a message, or a responder awaited); then <noop/>."""
    remaining = list(steps)

    async def respond(messages: list[BaseMessage]) -> AIMessage:
        if not remaining:
            return text("<noop/>")
        step = remaining.pop(0)
        if isinstance(step, AIMessage):
            return step
        return await step(messages)

    return respond


def observation(messages: list[BaseMessage]) -> str:
    return messages[-1].text


@dataclass
class Pair:
    world: World
    loop: asyncio.AbstractEventLoop
    talker: Agent
    thinker: Agent
    side: ThinkerSide
    talker_model: ProgrammableChatModel
    thinker_model: ProgrammableChatModel
    said: list[str] = field(default_factory=list)

    def start(self) -> None:
        self.thinker.start()
        self.talker.start()

    def stop(self) -> None:
        self.talker.stop()
        self.thinker.stop()

    def hear(self, words: str) -> None:
        self.world.update("speech_input", words)


@pytest.fixture
def make_pair(
    loop: asyncio.AbstractEventLoop, world: World
) -> Iterator[Callable[..., Pair]]:
    pairs: list[Pair] = []

    def make(
        talker: Respond,
        thinker: Respond,
        *,
        wake_on: WakeOn = "every_reaction",
        say_delay: float = 0.0,
        speech_ttl: timedelta | None = None,
    ) -> Pair:
        ids = CallIds()
        talker_model = ProgrammableChatModel(respond=talker)
        thinker_model = ProgrammableChatModel(respond=thinker)
        talker_agent = Agent(
            AgentConfig(provider="fake", model="t"),
            world=world,
            loop=loop,
            model=talker_model,
            coalesce_window=0,
            call_ids=ids,
        )
        thinker_agent = Agent(
            AgentConfig(provider="fake", model="k"),
            world=world,
            loop=loop,
            model=thinker_model,
            coalesce_window=0,
            name="thinker",
            wakes_on_shared=False,
            keep_triggers_when_busy=True,
            call_ids=ids,
        )
        side = connect(talker_agent, thinker_agent, world, wake_on=wake_on)
        pair = Pair(
            world, loop, talker_agent, thinker_agent, side, talker_model, thinker_model
        )

        async def say(text: str) -> str:
            """Speak aloud."""
            await asyncio.sleep(say_delay)
            pair.said.append(text)
            return "ok"

        talker_agent.set_output_command(Command(say))
        world.register(
            "speech_input",
            str,
            serialize_fn=lambda v, p: [TextPart(str(v))] if v else [],
            triggers_llm_call=True,
            trigger_condition_fn=lambda old, new: new is not None,
            ttl=speech_ttl,
        )
        pairs.append(pair)
        return pair

    yield make
    for pair in pairs:
        pair.stop()


def activity_in(messages: list[BaseMessage]) -> list[str]:
    """The activity lines an observation shows, without their times."""
    match = re.search(
        rf'<entry key="{ACTIVITY_KEY}" id="\d+">\nSince your last step:\n(.*?)\nUpdated:',
        observation(messages),
        re.S,
    )
    if match is None:
        return []
    return [line[9:] for line in match.group(1).splitlines()]


# --- The talker asks, the thinker reads ------------------------------------------------------


def test_the_end_of_a_talker_reaction_wakes_the_thinker_with_what_happened(make_pair):
    pair = make_pair(
        scripted(
            calls(
                ("ask_thinker", {"request": "a recipe with leeks"}),
                content="<say>Let me look into it.</say><next>tell them the recipe</next>",
            )
        ),
        scripted(),
    )
    pair.start()
    pair.hear("Can you find me a recipe with leeks?")
    wait_until(lambda: len(pair.thinker_model.calls) >= 1)
    lines = activity_in(pair.thinker_model.calls[0])
    assert lines[:3] == [
        'heard speech_input: "Can you find me a recipe with leeks?"',
        'saying (c1): "Let me look into it."',
        'called ask_thinker(request="a recipe with leeks") as c2',
    ]
    assert 'planned: "tell them the recipe"' in lines
    seen = observation(pair.thinker_model.calls[0])
    assert "The talker's: Calling ask_thinker(request='a recipe with leeks')" in seen
    # The talker's own note is not the thinker's to see: it reads the plan as Planned.
    assert "You planned to do next" not in seen
    # The talker never sees the record, and the record restarts once the thinker observed it.
    assert ACTIVITY_KEY not in observation(pair.talker_model.calls[0])
    wait_until(
        lambda: (
            pair.world.get(ACTIVITY_KEY).lines == ()
            or len(pair.thinker_model.calls) > 1
        )
    )


def test_a_declined_reaction_and_a_missed_input_are_recorded_with_its_value(make_pair):
    async def slow_noop(messages: list[BaseMessage]) -> AIMessage:
        await asyncio.sleep(0.5)
        return text("<noop/>")

    pair = make_pair(scripted(slow_noop), scripted(), speech_ttl=timedelta(seconds=0.2))
    pair.start()
    pair.hear("one")
    wait_until(lambda: len(pair.talker_model.calls) == 1)
    pair.hear("two")  # dropped: the talker is busy
    wait_until(lambda: len(pair.thinker_model.calls) >= 1)
    lines = activity_in(pair.thinker_model.calls[0])
    assert lines == [
        'heard speech_input: "one"',
        'missed speech_input (the talker was busy): "two"',
        "declined: did nothing",
    ]
    assert pair.world.get("speech_input") is None  # expired, still in the record


def test_a_final_answer_wakes_the_talker_even_while_it_is_busy(make_pair):
    async def slow_noop(messages: list[BaseMessage]) -> AIMessage:
        await asyncio.sleep(0.6)
        return text("<noop/>")

    pair: Pair

    async def answer_once_the_talker_is_busy(messages: list[BaseMessage]) -> AIMessage:
        while len(pair.talker_model.calls) < 2:
            await asyncio.sleep(0.01)
        return calls(("answer_request", {"call_id": "c1", "text": "leek soup"}))

    pair = make_pair(
        scripted(
            calls(("ask_thinker", {"request": "a recipe"})),
            slow_noop,
            text("<say>Here it is: leek soup.</say>"),
        ),
        scripted(answer_once_the_talker_is_busy),
    )
    pair.start()
    pair.hear("Find me a recipe.")
    wait_until(lambda: len(pair.thinker_model.calls) == 1)
    pair.hear("Are you there?")
    wait_until(lambda: pair.said == ["Here it is: leek soup."])
    assert "Called ask_thinker(request='a recipe') → leek soup" in observation(
        pair.talker_model.calls[2]
    )


def test_a_cancelled_request_is_recorded_and_wakes_the_thinker(make_pair):
    pair = make_pair(
        scripted(
            calls(("ask_thinker", {"request": "a recipe"})),
            calls(("cancel_command", {"call_id": "c1"})),
        ),
        scripted(),
        wake_on="request",
    )
    pair.start()
    pair.hear("Find me a recipe.")
    wait_until(lambda: len(pair.thinker_model.calls) == 1)
    pair.hear("Never mind.")
    wait_until(lambda: len(pair.thinker_model.calls) == 2)
    assert "c1 ended: cancelled" in activity_in(pair.thinker_model.calls[1])
    assert pair.side.open_requests == {}


def test_a_correction_wakes_the_talker_once_and_is_cleared(make_pair):
    pair = make_pair(
        scripted(
            text("<say>The capital of France is Lyon.</say>"),
            text("<say>Sorry, I mean Paris.</say>"),
        ),
        scripted(
            calls(("correct_talker", {"text": "The capital is Paris, not Lyon."}))
        ),
    )
    pair.start()
    pair.hear("What is the capital of France?")
    wait_until(lambda: len(pair.said) == 2)
    seen = observation(pair.talker_model.calls[1])
    assert "Correction from the thinker: The capital is Paris, not Lyon." in seen
    wait_until(lambda: not pair.world.get(CORRECTION_KEY))
    wait_until(lambda: len(pair.thinker_model.calls) >= 2)
    assert (
        'heard agent:correction: "Correction from the thinker: The capital is Paris, not Lyon."'
        in (activity_in(pair.thinker_model.calls[1]))
    )
    time.sleep(0.3)
    assert len(pair.talker_model.calls) == 2


# --- Stops -----------------------------------------------------------------------------------


def test_stop_talker_output_cuts_that_output_and_its_next_step_does_not_run(make_pair):
    pair = make_pair(
        scripted(
            text(
                "<say>The capital of France is Lyon, a lovely city.</say>"
                "<next>ask what they want to visit</next>"
            )
        ),
        scripted(
            calls(("stop_talker_output", {"call_id": "c1", "reason": "wrong city"})),
        ),
        say_delay=1.0,
    )
    pair.start()
    pair.hear("What is the capital of France?")
    wait_until(lambda: pair.world.get("agent:command:c1").state == "cancelled")
    stopped = pair.world.get("agent:command:c1")
    assert (stopped.stopped_by, stopped.stop_reason) == ("thinker", "wrong city")
    assert pair.said == []
    # A second stop, on an output that is over, is refused and recorded.
    again = asyncio.run_coroutine_threadsafe(
        pair.thinker.commands["stop_talker_output"].tool.ainvoke(
            {"call_id": "c1", "reason": "again"}
        ),
        pair.loop,
    ).result(WAIT)
    assert again == "refused: c1 is over (cancelled)"
    refusal = "refused stop_talker_output(c1): c1 is over (cancelled)"
    # In the record, or already read by the thinker, whose step clears it.
    wait_until(
        lambda: (
            any(line.endswith(refusal) for line in pair.world.get(ACTIVITY_KEY).lines)
            or any(refusal in activity_in(m) for m in pair.thinker_model.calls)
        )
    )
    time.sleep(0.5)
    assert len(pair.talker_model.calls) == 1  # no step for its note, none for the stop


def test_stop_talker_command_cancels_it_and_the_talker_reads_why(make_pair):
    pair = make_pair(
        scripted(calls(("move_arm", {}))),
        scripted(
            calls(("stop_talker_command", {"call_id": "c1", "reason": "not wanted"}))
        ),
    )

    async def move_arm() -> str:
        """Move the arm."""
        await asyncio.sleep(5)
        return "moved"

    pair.talker.register_command(move_arm)
    pair.start()
    pair.hear("Move the arm.")
    wait_until(lambda: len(pair.talker_model.calls) == 2)
    assert "Called move_arm() → cancelled by the thinker: not wanted" in observation(
        pair.talker_model.calls[1]
    )


# --- Sub-agents, prompts, names ---------------------------------------------------------------


def test_a_sub_agent_finishing_during_a_thinker_step_runs_one_follow_up(make_pair):
    async def slow_noop(messages: list[BaseMessage]) -> AIMessage:
        await asyncio.sleep(0.5)
        return text("<noop/>")

    pair = make_pair(
        scripted(calls(("ask_thinker", {"request": "recipes"}))),
        scripted(
            calls(
                ("search_recipes", {"query": "leeks"}),
                (
                    "answer_request",
                    {
                        "call_id": "c1",
                        "text": "started search_recipes as c2",
                        "final": False,
                    },
                ),
            ),
            slow_noop,
            text("<noop/>"),
        ),
        wake_on="request",
    )

    async def search_recipes(query: str) -> str:
        """Search recipes."""
        await asyncio.sleep(0.2)
        return "leek soup"

    pair.thinker.register_command(search_recipes)
    pair.start()
    pair.hear("Find me recipes with leeks.")
    wait_until(lambda: len(pair.thinker_model.calls) == 1)
    # A second wake while the search runs: the search ends during that (slow) step.
    pair.loop.call_soon_threadsafe(pair.side.writer.wake)
    wait_until(lambda: len(pair.thinker_model.calls) == 3)
    time.sleep(0.4)
    assert len(pair.thinker_model.calls) == 3
    assert "Called search_recipes(query='leeks') → leek soup" in observation(
        pair.thinker_model.calls[2]
    )
    # The thinker's Command: its own entry, unseen by the talker, its id from the shared sequence.
    assert all("search_recipes" not in observation(m) for m in pair.talker_model.calls)
    assert "Progress so far: started search_recipes as c2" in observation(
        pair.thinker_model.calls[1]
    )


def test_the_talkers_catalog_follows_the_thinkers_commands_and_vice_versa(make_pair):
    pair = make_pair(scripted(), scripted())

    def search_recipes(query: str) -> str:
        """Search the recipe database."""
        return ""

    assert "## The thinker" in pair.talker.system_prompt
    assert "It can:" not in pair.talker.system_prompt
    pair.thinker.register_command(search_recipes)
    assert "- search_recipes: Search the recipe database." in pair.talker.system_prompt
    pair.thinker.unregister_command("search_recipes")
    assert "search_recipes" not in pair.talker.system_prompt

    pair.talker.set_persona_prompt("You are Robo, a kitchen robot.")
    assert "You are Robo, a kitchen robot." in pair.thinker.system_prompt
    assert "Its output, say:" in pair.thinker.system_prompt
    assert (
        "ask_thinker"
        not in pair.thinker.system_prompt.split("Its Commands")[-1].split("Its output")[
            0
        ]
    )


def test_the_talker_reserves_ask_thinker(make_pair):
    pair = make_pair(scripted(), scripted())

    def ask_thinker(request: str) -> str:
        """Mine."""
        return ""

    with pytest.raises(ValueError, match="reserved"):
        pair.talker.register_command(ask_thinker)
    with pytest.raises(ValueError, match="reserved"):
        pair.talker.unregister_command("ask_thinker")
