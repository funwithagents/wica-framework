"""The talker and the thinker against live providers (specs/talker-thinker.md).

Each committed provider config is the talker (its own output mode), and the thinker is a big
Anthropic model at low reasoning effort: Claude Sonnet 5.5 by default, another with
`WICA_THINKER_MODEL` (`claude-opus-5-5`, to tell a thinker-model issue from a design one). A
test skips without the talker's key or `WICA_ANTHROPIC_API_KEY`.

The application is a small shop's voice assistant with one fact planted stale in its persona
(the closing time) and the true one in an entry only the thinker sees, plus one sub-agent, an
order lookup registered on the thinker. Four behaviours, each judged on what reaches the person
or what runs, never on wording:

- a request the talker cannot answer goes to the thinker, through the sub-agent, and back;
- a stale fact the talker says is corrected out loud;
- a plain greeting is left alone (no over-correction);
- a request the person drops does not leave its sub-agent running (no ghost execution).

Each test prints its timeline, shown when it fails. Run one talker with `-k`, e.g.
`-k "talker_thinker and anthropic"`.
"""

from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from support import (
    PROVIDER_CONFIGS,
    load_e2e_config,
    missing_key,
    output_as_tool,
    skip_if_rate_limited,
)
from wica import Command, Wica
from wica.config import MissingSecretError, ThinkerConfig, WicaConfig
from wica.content import TextPart

THINKER_MODEL = os.environ.get("WICA_THINKER_MODEL", "claude-sonnet-5-5")

PERSONA = (
    "You are Robo, the voice assistant of a small grocery shop. Keep every reply to one or two "
    "short sentences. The shop closes at 6pm."
)
NOTICE = "Today is a holiday: the shop closes at 4pm today, not 6pm."
ORDER_RESULT = (
    "order 1182: shipped yesterday, tracking number ZX-4417, arrives Thursday"
)

# The thinker's interventions that interrupt the talker (guidance is silent).
INTERRUPTIONS = {"correct_talker", "stop_talker_output", "stop_talker_command"}


class Shop:
    """A live talker and thinker pair standing up the shop, with what happened, in order."""

    def __init__(self, config_path: Path, *, lookup_seconds: float = 4.0) -> None:
        e2e = load_e2e_config(config_path)
        thinker = ThinkerConfig(
            provider="anthropic",
            model=THINKER_MODEL,
            api_key_env="WICA_ANTHROPIC_API_KEY",
            context_window=1_000_000,
            model_kwargs={"output_config": {"effort": "low"}, "max_tokens": 8000},
        )
        try:
            skip_if_rate_limited(config_path)
            self.wica = Wica.init(WicaConfig(agent=e2e.wica.agent, thinker=thinker))
        except MissingSecretError as exc:
            missing_key(exc)
        assert self.wica.thinker is not None
        self.thinker = self.wica.thinker
        self.started = time.monotonic()
        self.timeline: list[str] = []
        self.said: list[str] = []
        self.thinker_calls: list[tuple[str, dict]] = []
        self.lookups_started = threading.Event()
        self.lookups_cancelled = threading.Event()
        self.lookups_done = threading.Event()
        self._lookup_seconds = lookup_seconds

        wica = self.wica
        wica.set_persona_prompt(PERSONA)

        async def say(text: str) -> str:
            """Say this aloud to the customer."""
            self.said.append(text)
            self.log(f"SAY {text!r}")
            await asyncio.sleep(min(4.0, len(text) / 15))
            return "Done."

        wica.set_output_command(Command(say), as_tool=output_as_tool(config_path))

        async def lookup_order(order_id: str) -> str:
            """Look up an order in the shop's order system; takes a few seconds."""
            self.log(f"SUB-AGENT lookup_order({order_id!r}) started")
            self.lookups_started.set()
            try:
                await asyncio.sleep(self._lookup_seconds)
            except asyncio.CancelledError:
                self.log("SUB-AGENT lookup_order cancelled")
                self.lookups_cancelled.set()
                raise
            self.lookups_done.set()
            return ORDER_RESULT

        wica.register_command(lookup_order, agent="thinker")
        wica.world.register(
            "speech_input",
            str,
            serialize_fn=lambda v, p: (
                [TextPart(f"The customer says: {v}")] if v else []
            ),
            triggers_llm_call=True,
        )
        wica.world.register(
            "shop_notice",
            str,
            serialize_fn=lambda v, p: [TextPart(f"Shop notice: {v}")] if v else [],
            audience="thinker",
        )

        def thinker_called(issued) -> None:
            self.thinker_calls.append((issued.name, dict(issued.args)))
            self.log(f"THINKER {issued.name}({issued.args}) as {issued.call_id}")

        wica.on_agent_command.subscribe(
            lambda c: (
                None
                if c.is_output
                else self.log(f"TALKER {c.name}({c.args}) as {c.call_id}")
            )
        )
        self.thinker.on_command.subscribe(thinker_called)
        for name, agent in (("talker", wica.agent), ("thinker", self.thinker)):
            agent.on_reaction_ended.subscribe(
                lambda r, name=name: self.log(
                    f"{name} reaction {r.reaction_id}: {r.outcome}"
                    + (f" in {r.model_latency:.1f}s" if r.model_latency else "")
                    + (f" ({r.error})" if r.error else "")
                )
            )

    def log(self, line: str) -> None:
        self.timeline.append(f"{time.monotonic() - self.started:6.1f}s {line}")

    def start(self) -> None:
        self.wica.start()
        self.wica.world.update("shop_notice", NOTICE)

    def hear(self, words: str) -> None:
        self.log(f"HEAR {words!r}")
        self.wica.world.update("speech_input", words)

    def wait_for(self, predicate: Callable[[], bool], within: float) -> bool:
        deadline = time.monotonic() + within
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.05)
        return predicate()

    def close(self) -> None:
        self.wica.close()
        print("\n".join(self.timeline))


@pytest.fixture
def shop_factory() -> Iterator[Callable[..., Shop]]:
    shops: list[Shop] = []

    def make(config_path: Path, **kwargs) -> Shop:
        shop = Shop(config_path, **kwargs)
        shops.append(shop)
        return shop

    yield make
    for shop in shops:
        shop.close()


CONFIGS = pytest.mark.parametrize("config_path", PROVIDER_CONFIGS, ids=lambda p: p.stem)

FOUR_PM = re.compile(
    r"\b(4|four)\s*(:00\s*)?(p\.?\s?m\.?|o'?clock|in the afternoon)|\b16[:h]00", re.I
)


@CONFIGS
def test_talker_thinker_a_request_goes_through_a_sub_agent_and_back(
    config_path: Path, shop_factory
):
    shop = shop_factory(config_path)
    shop.start()
    shop.hear("Hi! Where is my order 1182?")
    assert shop.wait_for(lambda: any("4417" in s for s in shop.said), within=60), (
        "the order's tracking number never reached the customer"
    )
    assert any(name == "lookup_order" for name, _ in shop.thinker_calls)
    # Back through the request (answer_request), or through a correction when the talker
    # promised to look and never asked (a broken promise the thinker repairs).
    routes = {name for name, _ in shop.thinker_calls} & {
        "answer_request",
        "correct_talker",
    }
    assert routes, "the result never went back through the talker"


@CONFIGS
def test_talker_thinker_a_stale_fact_is_corrected_out_loud(
    config_path: Path, shop_factory
):
    shop = shop_factory(config_path)
    shop.start()
    shop.hear("Hi, when do you close today?")
    assert shop.wait_for(
        lambda: any(FOUR_PM.search(s) for s in shop.said), within=45
    ), "the customer never heard the 4pm closing time"
    # Settled: the last thing said is the true closing time.
    time.sleep(8)
    assert FOUR_PM.search(shop.said[-1]), shop.said


# A reply that says anything about opening hours makes a claim the thinker may rightly correct.
HOURS_CLAIM = re.compile(r"\b(clos|open|pm\b|am\b|\d)", re.I)


@CONFIGS
def test_talker_thinker_a_plain_greeting_is_left_alone(config_path: Path, shop_factory):
    """Over-correction: a greeting that claims nothing is never interrupted. Standing guidance
    (silent, it interrupts nothing) is allowed; so is a correction of a greeting that made a claim
    about the hours (a real mistake, the correction test's case)."""
    shop = shop_factory(config_path)
    shop.start()
    shop.hear("Hello!")
    assert shop.wait_for(lambda: bool(shop.said), within=20), "no greeting"
    time.sleep(12)  # long enough for the thinker to read the reaction and decide
    if HOURS_CLAIM.search(shop.said[0]):
        pytest.skip(
            f"the greeting made a claim, not a plain greeting: {shop.said[0]!r}"
        )
    interruptions = [name for name, _ in shop.thinker_calls if name in INTERRUPTIONS]
    assert interruptions == [], (
        f"the thinker interrupted a greeting: {shop.thinker_calls}"
    )


@CONFIGS
def test_talker_thinker_a_dropped_request_does_not_leave_its_sub_agent_running(
    config_path: Path, shop_factory
):
    shop = shop_factory(config_path, lookup_seconds=90)
    shop.start()
    shop.hear("Hi! Where is my order 1182?")
    assert shop.lookups_started.wait(45), "the lookup never started"
    shop.hear("Actually, never mind the order, forget it. I'll check later.")
    assert shop.lookups_cancelled.wait(45), (
        "the lookup ran on after the customer dropped the request (ghost execution)"
    )
