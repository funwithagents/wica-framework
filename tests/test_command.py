from __future__ import annotations

from typing import Literal

import pytest
from langchain_core.tools import BaseTool, tool

from wica import OutputStream
from wica.command import Command


def test_from_callable_derives_name_and_description_from_signature_and_docstring():
    def walk_to(place: str) -> str:
        """Walk to a named place."""
        return f"walking to {place}"

    command = Command(walk_to)

    assert command.name == "walk_to"
    assert isinstance(command.tool, BaseTool)
    assert command.tool.description == "Walk to a named place."
    # The backing tool exposes the callable's schema, so the model can be bound to it.
    assert "place" in command.tool.args


def test_name_and_description_override_the_callable_defaults():
    def raw(x: int) -> int:
        """Original doc."""
        return x

    command = Command(raw, name="doubler", description="Double the input.")

    assert command.name == "doubler"
    assert command.tool.description == "Double the input."


def test_wraps_an_off_the_shelf_tool_unmodified():
    @tool
    def existing(a: int) -> int:
        """An existing tool."""
        return a

    command = Command(existing)

    # Wrapped, not rebuilt: it is the very same tool object.
    assert command.tool is existing
    assert command.name == "existing"


def test_overriding_name_or_description_on_a_wrapped_tool_raises():
    @tool
    def existing(a: int) -> int:
        """An existing tool."""
        return a

    with pytest.raises(ValueError, match="cannot be overridden"):
        Command(existing, name="other")

    with pytest.raises(ValueError, match="cannot be overridden"):
        Command(existing, description="other")


def test_undocumented_callable_without_description_raises():
    def bare(a: int) -> int:
        return a

    # LangChain requires a docstring when no description is provided; Command preserves that.
    with pytest.raises(ValueError, match="docstring"):
        Command(bare)

    # ...but an explicit description lets an undocumented callable through.
    command = Command(bare, description="Bare tool.")
    assert command.tool.description == "Bare tool."


def test_triggers_on_completion_defaults_true_and_is_settable_for_callables_and_tools():
    def ping() -> str:
        """Ping."""
        return "pong"

    @tool
    def existing(a: int) -> int:
        """An existing tool."""
        return a

    assert Command(ping).triggers_on_completion is True
    assert Command(ping, triggers_on_completion=False).triggers_on_completion is False
    # A WICA registration option, not tool metadata: accepted on a wrapped tool, unlike
    # name/description overrides.
    assert (
        Command(existing, triggers_on_completion=False).triggers_on_completion is False
    )
    with pytest.raises(ValueError):
        Command(existing, name="renamed")


def test_callable_and_description_expose_what_the_command_was_built_from():
    def speak(text: str) -> str:
        """Speak out loud."""
        return text

    @tool
    def existing(a: int) -> int:
        """An existing tool."""
        return a

    # The output Command is called through `callable`, not through the tool, and the runtime
    # primer quotes `description` (see specs/commands.md, "The output Command").
    assert Command(speak).callable is speak
    assert Command(speak).description == "Speak out loud."
    renamed = Command(speak, name="say", description="Say it.")
    assert renamed.callable is speak
    assert renamed.description == "Say it."
    # A wrapped tool has no callable to hand an output to.
    assert Command(existing).callable is None
    assert Command(existing).description == "An existing tool."


def test_a_command_can_be_built_from_a_function_taking_an_output_stream():
    async def say(
        text: OutputStream, emotion: Literal["happy", "sad"] = "happy"
    ) -> None:
        """Speak out loud."""

    command = Command(say)

    assert command.name == "say"
    assert command.callable is say
    assert command.description == "Speak out loud."


# --- keep_if_busy and the current call id (specs/commands.md) ---------------------------------


def test_keep_if_busy_is_off_by_default_and_set_when_asked() -> None:
    def ping() -> str:
        """Ping."""
        return "pong"

    assert Command(ping).keep_if_busy is False
    assert Command(ping, keep_if_busy=True).keep_if_busy is True


def test_current_call_id_is_none_outside_a_command_and_set_inside_one() -> None:
    import asyncio
    import threading
    import time

    from wica.agent import Agent
    from wica.command import current_call_id
    from wica.config import AgentConfig
    from wica.fake_model import FakeChatModel
    from wica.world import World

    assert current_call_id() is None
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        world = World(loop)
        world.start()
        model = FakeChatModel(
            script=[
                {"tool_calls": [{"name": "who_am_i", "args": {}}]},
                {"tool_calls": [{"name": "who_am_i_sync", "args": {}}]},
            ],
            default={"text": "<noop/>"},
            delay_s=0,
        )
        agent = Agent(
            AgentConfig(provider="fake", model="m"), world=world, loop=loop, model=model
        )
        seen: list[str | None] = []

        async def who_am_i() -> str:
            """Return my call id."""
            seen.append(current_call_id())
            return "ok"

        def who_am_i_sync() -> str:
            """Return my call id, from a thread."""
            seen.append(current_call_id())
            return "ok"

        agent.register_command(who_am_i)
        agent.register_command(who_am_i_sync)
        world.register(
            "input",
            str,
            serialize_fn=lambda v, p: [],
            triggers_llm_call=True,
        )
        agent.start()
        world.update("input", "go")
        deadline = time.monotonic() + 3
        while len(seen) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert seen == ["c1", "c2"]
        agent.stop()
        world.stop()
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=2)
        loop.close()
