"""The talker and thinker loop end to end on scripted fakes, through `Wica.init`: key-less and
network-free, always run (`-k fake`). See specs/talker-thinker.md and specs/fake-provider.md."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from wica import Command, Wica
from wica.config import WicaConfig
from wica.content import TextPart

WAIT = 5.0


def wait_until(predicate: Callable[[], bool], timeout: float = WAIT) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"condition not met within {timeout}s")


def build(
    talker: list[dict[str, Any]], thinker: list[dict[str, Any]]
) -> tuple[Wica, list[str]]:
    config = WicaConfig.from_dict(
        {
            "agent": {
                "provider": "fake",
                "model": "talker",
                "model_kwargs": {
                    "script": talker,
                    "default": {"text": "<noop/>"},
                    "delay_s": 0.05,
                },
            },
            "thinker": {
                "provider": "fake",
                "model": "thinker",
                "history_budget": None,
                "model_kwargs": {
                    "script": thinker,
                    "default": {"text": "<noop/>"},
                    "delay_s": 0.1,
                },
            },
        }
    )
    wica = Wica.init(config)
    said: list[str] = []

    def say(text: str) -> str:
        """Speak to the person."""
        said.append(text)
        return "ok"

    wica.set_output_command(Command(say))
    wica.world.register(
        "speech_input",
        str,
        serialize_fn=lambda v, p: [TextPart(str(v))] if v else [],
        triggers_llm_call=True,
    )
    return wica, said


def test_fake_a_long_request_goes_through_a_sub_agent_and_back_to_the_person():
    wica, said = build(
        talker=[
            {
                "text": "<say>Sure, let me look into it.</say>",
                "tool_calls": [
                    {"name": "ask_thinker", "args": {"request": "a recipe with leeks"}}
                ],
            },
            {"text": "<say>I found one: a leek and potato soup.</say>"},
        ],
        thinker=[
            {
                "tool_calls": [
                    {"name": "search_recipes", "args": {"ingredient": "leeks"}},
                    {
                        "name": "answer_request",
                        "args": {
                            "call_id": "c2",
                            "text": "started search_recipes as c3",
                            "final": False,
                        },
                    },
                ]
            },
            {
                "tool_calls": [
                    {
                        "name": "answer_request",
                        "args": {"call_id": "c2", "text": "leek and potato soup"},
                    }
                ]
            },
        ],
    )
    searched: list[str] = []

    async def search_recipes(ingredient: str) -> str:
        """Search the recipe database for an ingredient (a sub-agent)."""
        await asyncio.sleep(0.3)
        searched.append(ingredient)
        return "leek and potato soup"

    wica.register_command(search_recipes, agent="thinker")
    ended: list[tuple[str, str, str]] = []
    wica.on_agent_command_ended.subscribe(
        lambda t: ended.append((t.agent, t.name, t.state))
    )
    try:
        wica.start()
        wica.world.update("speech_input", "Can you find me a recipe with leeks?")
        wait_until(lambda: len(said) == 2)
        assert said == [
            "Sure, let me look into it.",
            "I found one: a leek and potato soup.",
        ]
        assert searched == ["leeks"]
        assert ("agent", "ask_thinker", "complete") in ended
        assert wica.thinker is not None
        # The thinker's sub-agent never showed in the talker's prompt.
        assert "search_recipes(" not in wica.agent.system_prompt
    finally:
        wica.close()


def test_fake_a_wrong_reply_is_corrected_out_loud():
    wica, said = build(
        talker=[
            {"text": "<say>The capital of Australia is Sydney.</say>"},
            {"text": "<say>Sorry, I was wrong: it is Canberra.</say>"},
        ],
        thinker=[
            {
                "tool_calls": [
                    {
                        "name": "correct_talker",
                        "args": {
                            "text": "The capital of Australia is Canberra, not Sydney."
                        },
                    }
                ]
            }
        ],
    )
    try:
        wica.start()
        wica.world.update("speech_input", "What is the capital of Australia?")
        wait_until(lambda: len(said) == 2)
        assert said[1] == "Sorry, I was wrong: it is Canberra."
        wait_until(lambda: not wica.world.get("agent:correction"))
    finally:
        wica.close()
