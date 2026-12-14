"""The thinker side of a pair, over a stub talker (specs/talker-thinker.md)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Coroutine, Iterator
from concurrent.futures import Future
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from wica.agent import Agent, CommandExecution, _serialize_command_execution
from wica.command import _CURRENT_CALL_ID, Command
from wica.config import AgentConfig
from wica.thinker import (
    ACTIVITY_KEY,
    CORRECTION_KEY,
    GUIDANCE_KEY,
    MAX_ACTIVITY_LINES,
    ActivityWriter,
    RequestTimeout,
    TalkerDescription,
    ThinkerSide,
    WakeOn,
)
from wica.world import World, WorldEntry

from tests.test_agent import ProgrammableChatModel, wait_until

WAIT = 3.0


@pytest.fixture
def loop() -> Iterator[asyncio.AbstractEventLoop]:
    new_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=new_loop.run_forever, daemon=True)
    thread.start()
    yield new_loop

    async def cancel_leftovers() -> None:
        # A request a test leaves open: settled here, not at garbage collection.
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


def on_loop[T](loop: asyncio.AbstractEventLoop, coroutine: Coroutine[Any, Any, T]) -> T:
    return asyncio.run_coroutine_threadsafe(coroutine, loop).result(WAIT)


def call_on_loop(loop: asyncio.AbstractEventLoop, fn: Callable[[], Any]) -> Any:
    async def run() -> Any:
        return fn()

    return on_loop(loop, run())


def lines(world: World) -> tuple[str, ...]:
    value = world.get(ACTIVITY_KEY)
    return () if value is None else tuple(line[9:] for line in value.lines)


class StubTalker:
    """A talker that records the stops asked of it and refuses those it is told to."""

    def __init__(self) -> None:
        self.description = TalkerDescription(
            persona="You are Robo, a kitchen robot.",
            sections=(("house", "Speak French when asked."),),
            commands=(("move_arm", "Move the arm."),),
            output=("say", "Speak aloud."),
        )
        self.callbacks: list[Callable[[], None]] = []
        self.stops: list[tuple[str, str, str]] = []
        self.refusal: str | None = None

    def describe(self) -> TalkerDescription:
        return self.description

    def on_change(self, callback: Callable[[], None]) -> None:
        self.callbacks.append(callback)

    def change(self, **fields: Any) -> None:
        self.description = TalkerDescription(**{**self.description.__dict__, **fields})
        for callback in self.callbacks:
            callback()

    def stop_output(self, call_id: str, reason: str) -> str | None:
        self.stops.append(("output", call_id, reason))
        return self.refusal

    def stop_command(self, call_id: str, reason: str) -> str | None:
        self.stops.append(("command", call_id, reason))
        return self.refusal


def noop_model() -> ProgrammableChatModel:
    async def respond(messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content="<noop/>")

    return ProgrammableChatModel(respond=respond)


def build_side(
    world: World,
    loop: asyncio.AbstractEventLoop,
    *,
    model: ProgrammableChatModel | None = None,
    wake_on: WakeOn = "every_reaction",
    request_timeout: float = 30.0,
) -> tuple[Agent, StubTalker, ThinkerSide]:
    thinker = Agent(
        AgentConfig(provider="fake", model="m"),
        world=world,
        loop=loop,
        model=model or noop_model(),
        name="thinker",
        wakes_on_shared=False,
        keep_triggers_when_busy=True,
        coalesce_window=0,
    )
    talker = StubTalker()
    side = ThinkerSide(
        thinker, world, talker, wake_on=wake_on, request_timeout=request_timeout
    )
    return thinker, talker, side


def operate(
    loop: asyncio.AbstractEventLoop, thinker: Agent, name: str, **args: Any
) -> str:
    return on_loop(loop, thinker.commands[name].tool.ainvoke(args))


def open_request(
    loop: asyncio.AbstractEventLoop, world: World, side: ThinkerSide, call_id: str
) -> Future[str]:
    """What the talker's ask_thinker does: a running Command entry, and side.ask in its task."""
    key = f"agent:command:{call_id}"
    world.register(
        key,
        CommandExecution,
        serialize_fn=_serialize_command_execution,
        triggers_llm_call=True,
        trigger_condition_fn=lambda old, new: (
            new is not None and (new.is_terminal() or new.wake)
        ),
        keep_if_busy=True,
    )
    world.update(
        key,
        CommandExecution(
            name="ask_thinker", args={"request": "leeks"}, state="running"
        ),
    )

    async def ask() -> str:
        _CURRENT_CALL_ID.set(call_id)
        return await side.ask("leeks")

    return asyncio.run_coroutine_threadsafe(ask(), loop)


def triggers_of(world: World, key: str) -> list[WorldEntry]:
    seen: list[WorldEntry] = []
    world.on_trigger.subscribe(
        lambda entry: seen.append(entry) if entry.key == key else None
    )
    return seen


# --- The activity record ---------------------------------------------------------------------


def test_the_record_renders_its_events_in_order_and_is_omitted_when_empty(world, loop):
    writer = ActivityWriter(world)
    entry = world.get_entry(ACTIVITY_KEY)
    assert world.render_entry(entry) == []

    def write() -> None:
        writer.heard("speech_input", "Can you find me a recipe with leeks?")
        writer.called("ask_thinker", {"request": "a recipe with leeks"}, "c3")
        writer.saying("c4", "Sure, let me look into it.")
        writer.ended("c4", "delivered")
        writer.planned("then ask which day suits them")
        writer.declined()
        writer.missed("speech_input", "hello?")

    call_on_loop(loop, write)
    assert lines(world) == (
        'heard speech_input: "Can you find me a recipe with leeks?"',
        'called ask_thinker(request="a recipe with leeks") as c3',
        'saying (c4): "Sure, let me look into it."',
        "c4 ended: delivered",
        'planned: "then ask which day suits them"',
        "declined: did nothing",
        'missed speech_input (the talker was busy): "hello?"',
    )
    rendered = world.render_entry(world.get_entry(ACTIVITY_KEY))
    assert rendered[1].text.startswith("Since your last step:\n")
    assert world.get_entry(ACTIVITY_KEY).audience == "thinker"

    call_on_loop(loop, writer.clear)
    assert world.render_entry(world.get_entry(ACTIVITY_KEY)) == []


def test_past_its_bound_the_oldest_lines_are_dropped_and_counted(world, loop):
    writer = ActivityWriter(world)

    def write() -> None:
        for i in range(MAX_ACTIVITY_LINES + 37):
            writer.heard("input", str(i))

    call_on_loop(loop, write)
    record = world.get(ACTIVITY_KEY)
    assert (len(record.lines), record.dropped) == (MAX_ACTIVITY_LINES, 37)
    assert record.lines[0].endswith('heard input: "37"')
    text = world.render_entry(world.get_entry(ACTIVITY_KEY))[1].text
    assert text.splitlines()[1] == "(37 earlier lines dropped)"


@pytest.mark.parametrize(
    ("wake_on", "woken"),
    [
        # (acted, asked) for: a declined reaction, one that spoke, one that asked.
        ("every_reaction", [True, True, True]),
        ("output", [False, True, True]),
        ("request", [False, False, True]),
    ],
)
def test_the_end_of_a_reaction_wakes_the_thinker_as_wake_on_says(
    world, loop, wake_on: WakeOn, woken: list[bool]
):
    writer = ActivityWriter(world, wake_on)
    seen = triggers_of(world, ACTIVITY_KEY)
    results = []
    for acted, asked in ((False, False), (True, False), (True, True)):
        before = len(seen)
        call_on_loop(loop, lambda: writer.reaction_ended(acted=acted, asked=asked))
        time.sleep(0.05)
        results.append(len(seen) > before)
    assert results == woken
    # Writing a line wakes nothing; a cancelled request and a refusal wake in every mode.
    before = len(seen)
    call_on_loop(loop, lambda: writer.heard("input", "x"))
    time.sleep(0.05)
    assert len(seen) == before
    call_on_loop(loop, lambda: writer.ended("c3", "cancelled", notify=True))
    call_on_loop(loop, lambda: writer.refused("answer_request(c3)", "closed"))
    wait_until(lambda: len(seen) == before + 2)


# --- Requests --------------------------------------------------------------------------------


def test_a_final_answer_completes_the_request(world, loop):
    thinker, _, side = build_side(world, loop)
    request = open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)
    assert operate(loop, thinker, "answer_request", call_id="c3", text="leek soup") == (
        "answered c3: the talker will pass it on"
    )
    assert request.result(WAIT) == "leek soup"
    assert side.open_requests == {}


def test_a_partial_answer_is_silent_unless_it_asks_to_wake(world, loop):
    thinker, _, side = build_side(world, loop)
    seen = triggers_of(world, "agent:command:c3")
    open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)

    operate(loop, thinker, "answer_request", call_id="c3", text="started", final=False)
    time.sleep(0.1)
    assert seen == []
    assert world.get("agent:command:c3").progress == "started"
    operate(
        loop,
        thinker,
        "answer_request",
        call_id="c3",
        text="found three recipes",
        final=False,
        wake=True,
    )
    wait_until(lambda: len(seen) == 1)
    assert seen[0].current.value.progress == "found three recipes"
    assert world.get("agent:command:c3").state == "running"


def test_a_request_nobody_answers_fails_at_its_deadline(world, loop):
    _, _, side = build_side(world, loop, request_timeout=0.2)
    request = open_request(loop, world, side, "c3")
    with pytest.raises(RequestTimeout, match="the thinker did not answer in time"):
        request.result(WAIT)
    assert side.open_requests == {}


def test_a_first_answer_ends_the_deadline_and_a_late_final_answer_still_closes(
    world, loop
):
    thinker, _, side = build_side(world, loop, request_timeout=0.2)
    request = open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)
    operate(loop, thinker, "answer_request", call_id="c3", text="on it", final=False)
    time.sleep(0.5)  # well past the deadline
    assert not request.done()
    operate(loop, thinker, "answer_request", call_id="c3", text="leek soup")
    assert request.result(WAIT) == "leek soup"


def test_an_answer_to_a_closed_or_unknown_request_is_refused_and_recorded(world, loop):
    thinker, _, side = build_side(world, loop, request_timeout=0.2)
    request = open_request(loop, world, side, "c3")
    with pytest.raises(RequestTimeout):
        request.result(WAIT)
    seen = triggers_of(world, ACTIVITY_KEY)

    late = operate(loop, thinker, "answer_request", call_id="c3", text="soup")
    assert late.startswith("refused: the request is closed (failed at ")
    assert late.endswith(": no answer in time)")
    unknown = operate(loop, thinker, "answer_request", call_id="c9", text="soup")
    assert unknown == "refused: no open request has this id"
    assert lines(world)[-2].startswith(
        "refused answer_request(c3): the request is closed"
    )
    assert lines(world)[-1] == "refused answer_request(c9): no open request has this id"
    wait_until(lambda: len(seen) == 2)  # each refusal wakes the thinker


def test_a_failed_step_with_a_request_open_runs_once_more_and_not_twice(world, loop):
    async def respond(messages: list[BaseMessage]) -> AIMessage:
        raise RuntimeError("provider down")

    model = ProgrammableChatModel(respond=respond)
    thinker, _, side = build_side(world, loop, model=model)
    thinker.start()
    open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)
    writer = side.writer
    call_on_loop(loop, writer.wake)
    wait_until(lambda: len(model.calls) == 2)
    time.sleep(0.4)
    assert len(model.calls) == 2  # the retry failed too: the next wake will run it
    thinker.stop()


def test_a_failed_step_with_no_request_open_waits_for_the_next_wake(world, loop):
    async def respond(messages: list[BaseMessage]) -> AIMessage:
        raise RuntimeError("provider down")

    model = ProgrammableChatModel(respond=respond)
    thinker, _, side = build_side(world, loop, model=model)
    thinker.start()
    call_on_loop(loop, side.writer.wake)
    wait_until(lambda: len(model.calls) == 1)
    time.sleep(0.4)
    assert len(model.calls) == 1
    thinker.stop()


# --- Guidance and stops ----------------------------------------------------------------------


def test_guidance_replaces_the_previous_one_and_a_correction_wakes(world, loop):
    thinker, _, _ = build_side(world, loop)
    seen = triggers_of(world, CORRECTION_KEY)
    operate(loop, thinker, "guide_talker", text="They are vegetarian.")
    operate(loop, thinker, "guide_talker", text="They are vegan.")
    assert world.get(GUIDANCE_KEY) == "They are vegan."
    guidance = world.render_entry(world.get_entry(GUIDANCE_KEY))
    assert guidance[1].text == "Standing guidance from the thinker: They are vegan."
    assert operate(loop, thinker, "guide_talker", text="") == "guidance cleared"
    assert world.render_entry(world.get_entry(GUIDANCE_KEY)) == []

    operate(loop, thinker, "correct_talker", text="Paris, not Lyon.")
    wait_until(lambda: len(seen) == 1)
    entry = world.get_entry(CORRECTION_KEY)
    assert (entry.audience, entry.keep_if_busy) == (None, True)
    assert (
        world.render_entry(entry)[1].text
        == "Correction from the thinker: Paris, not Lyon."
    )
    assert operate(loop, thinker, "correct_talker", text=" ").startswith("refused")


def test_the_stops_reach_the_talker_and_a_refused_one_is_recorded(world, loop):
    thinker, talker, _ = build_side(world, loop)
    assert (
        operate(loop, thinker, "stop_talker_output", call_id="c4", reason="wrong city")
        == "stopping c4"
    )
    assert (
        operate(loop, thinker, "stop_talker_command", call_id="c5", reason="not wanted")
        == "stopping c5"
    )
    assert talker.stops == [
        ("output", "c4", "wrong city"),
        ("command", "c5", "not wanted"),
    ]

    talker.refusal = "c4 is over (complete)"
    result = operate(loop, thinker, "stop_talker_output", call_id="c4", reason="late")
    assert result == "refused: c4 is over (complete)"
    assert lines(world)[-1] == "refused stop_talker_output(c4): c4 is over (complete)"


# --- Prompts and names -----------------------------------------------------------------------


def test_the_talker_section_follows_the_talkers_description(world, loop):
    thinker, talker, _ = build_side(world, loop)
    prompt = thinker.system_prompt
    assert "## The talker" in prompt and "You are Robo, a kitchen robot." in prompt
    assert (
        "Speak French when asked." in prompt and "- move_arm: Move the arm." in prompt
    )
    assert "Its output, say:" in prompt
    assert "## Supervising the talker" in prompt and "A missed request" in prompt
    assert prompt.index("## The talker") < prompt.index(
        "How you operate (WICA runtime)"
    )

    talker.change(persona="You are Chef, a cooking assistant.")
    assert "You are Chef" in thinker.system_prompt
    assert "You are Robo" not in thinker.system_prompt


def test_with_wake_on_request_there_is_no_supervision(world, loop):
    thinker, _, _ = build_side(world, loop, wake_on="request")
    prompt = thinker.system_prompt
    assert "## Answering the talker" in prompt
    assert (
        "## Supervising the talker" not in prompt and "A missed request" not in prompt
    )
    assert "Answer open requests" in prompt


def test_the_thinker_reserves_its_operations_and_has_no_output(world, loop):
    thinker, _, _ = build_side(world, loop)

    def answer_request(call_id: str) -> str:
        """Mine."""
        return "x"

    with pytest.raises(ValueError, match="reserved"):
        thinker.register_command(answer_request)
    with pytest.raises(ValueError, match="reserved"):
        thinker.unregister_command("correct_talker")

    def say(text: str) -> str:
        """Speak."""
        return text

    with pytest.raises(ValueError, match="the thinker has no output Command"):
        thinker.set_output_command(Command(say))
    thinker.set_output_command(None)  # clearing stays harmless


def test_a_second_final_answer_to_the_same_request_is_refused(world, loop):
    thinker, _, side = build_side(world, loop)
    request = open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)

    async def answer_twice() -> list[str]:
        tool = thinker.commands["answer_request"].tool
        first = await tool.ainvoke({"call_id": "c3", "text": "soup"})
        second = await tool.ainvoke({"call_id": "c3", "text": "salad"})
        return [first, second]

    first, second = on_loop(loop, answer_twice())
    assert first == "answered c3: the talker will pass it on"
    # Refused either way: already answered, or closed once `ask` has resumed.
    assert second in (
        "refused: the request is already answered",
        f"refused: the request is closed ({side._closed['c3']})",
    )
    assert request.result(WAIT) == "soup"


def test_a_failed_step_with_a_wake_kept_runs_one_follow_up_not_two(world, loop):
    async def respond(messages: list[BaseMessage]) -> AIMessage:
        await asyncio.sleep(0.3)
        raise RuntimeError("provider down")

    model = ProgrammableChatModel(respond=respond)
    thinker, _, side = build_side(world, loop, model=model)
    thinker.start()
    open_request(loop, world, side, "c3")
    wait_until(lambda: "c3" in side.open_requests)
    call_on_loop(loop, side.writer.wake)
    wait_until(lambda: len(model.calls) == 1)
    call_on_loop(loop, side.writer.wake)  # kept: the mark is set
    wait_until(lambda: len(model.calls) == 2)
    time.sleep(0.8)
    assert len(model.calls) == 2
    thinker.stop()
