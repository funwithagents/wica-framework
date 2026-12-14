"""The framework's Agent as the talker of a talker and thinker pair.

`AgentTalker` meets the `wica.thinker.Talker` contract over an `Agent`: it describes the Agent,
reports its changes and stops one of its outputs or Commands with a reason. `connect` wires a
talker Agent and a thinker Agent on one World, as `Wica.init` does: the thinker side
(`wica.thinker.ThinkerSide`), the talker's `ask_thinker`, the activity feed from the talker's
Events into the thinker's activity record, the correction cleared once seen, and the talker's
"The thinker" prompt section.

Reached as `wica.talker` (not re-exported). See specs/talker-thinker.md.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from wica.command import Command
from wica.content import ImagePart, TextPart
from wica.instrumentation import CommandTrace, ReactionTrace
from wica.thinker import (
    ASK_THINKER,
    ASK_THINKER_DESCRIPTION,
    ActivityWriter,
    TalkerDescription,
    ThinkerSide,
    WakeOn,
)
from wica.world import World, WorldEntry

if TYPE_CHECKING:
    from wica.agent import Agent, CommandIssued

__all__ = ["AgentTalker", "connect", "thinker_section"]

_logger = logging.getLogger(__name__)

_COMMAND_KEY_PREFIX = "agent:command:"
_STOPPED_BY = "thinker"

# The talker's "The thinker" section (specs/talker-thinker.md, "The prompts"); {can} is one line
# per thinker Command, or nothing.
_THINKER_SECTION = (
    "## The thinker\n\n"
    "You work with a slower, stronger assistant, the thinker. It sees everything you see and "
    "more. Ask it with ask_thinker for anything long or hard, anything you don't know, or the "
    "status of something it's doing.{can} When you ask, tell the person in the same response "
    "that you're on it, so they are not left waiting in silence. While a request is running, "
    "don't answer it yourself. Its answers appear in the request's entry: pass them "
    "on in your own words. Don't write a next note to wait for an answer: the answer wakes "
    "you. Follow the guidance in agent:guidance. When agent:correction appears, correct "
    "yourself out loud, briefly. An output or action stopped by the thinker shows why: don't "
    "repeat it."
)


def thinker_section(thinker_commands: list[tuple[str, str]]) -> str:
    """The talker's "The thinker" section, with the thinker's application Commands."""
    can = ""
    if thinker_commands:
        can = " It can:\n" + "\n".join(
            f"- {name}: {description.strip() or '(no description)'}"
            for name, description in thinker_commands
        )
        can += "\n"
    return _THINKER_SECTION.format(can=can)


class AgentTalker:
    """The framework's Agent as a `wica.thinker.Talker`."""

    def __init__(self, agent: Agent) -> None:
        self._agent = agent

    def describe(self) -> TalkerDescription:
        agent = self._agent
        output = None
        name = agent.output_command_name
        if name is not None and agent._output_command is not None:
            output = (name, agent._output_command.description)
        return TalkerDescription(
            persona=agent.persona_prompt,
            sections=tuple(agent.prompt_sections.items()),
            commands=tuple(
                (command.name, command.description)
                for command in agent._application_commands()
            ),
            output=output,
        )

    def on_change(self, callback: Any) -> None:
        self._agent._add_change_hook(callback)

    def stop_output(self, call_id: str, reason: str) -> str | None:
        return self._agent._stop_execution(
            call_id, output=True, by=_STOPPED_BY, reason=reason
        )

    def stop_command(self, call_id: str, reason: str) -> str | None:
        return self._agent._stop_execution(
            call_id, output=False, by=_STOPPED_BY, reason=reason
        )


def _entry_text(world: World, entry: WorldEntry) -> str:
    """An entry's value as the talker observed it: its archival serializer, text parts only."""
    try:
        config = world.get_config(entry.key)
    except KeyError:
        return str(entry.current.value)
    serialize = config.archival_serialize_fn or config.serialize_fn
    previous = entry.previous.value if entry.previous is not None else None
    try:
        content = serialize(entry.current.value, previous)
    except Exception:
        _logger.exception("could not render %s for the activity record", entry.key)
        return str(entry.current.value)
    parts = []
    for part in content:
        if isinstance(part, TextPart):
            parts.append(part.text)
        elif isinstance(part, ImagePart):
            parts.append("(image)")
    return "".join(parts).strip()


def _truncate(text: str, limit: int = 500) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


class _ActivityFeed:
    """The talker's Events, written into the thinker's activity record."""

    def __init__(self, agent: Agent, world: World, writer: ActivityWriter) -> None:
        self._agent = agent
        self._world = world
        self._writer = writer
        self._asks: set[str] = set()
        agent.on_trigger.subscribe(self._on_trigger)
        agent.on_command.subscribe(self._on_command)
        agent.on_command_ended.subscribe(self._on_command_ended)
        agent.on_reaction_ended.subscribe(self._on_reaction_ended)
        agent.on_trigger_dropped.subscribe(self._on_trigger_dropped)

    def _running(self) -> bool:
        # While the talker stops, its cancellations are recorded but wake nothing.
        return self._agent._started

    def _on_trigger(self, entry: WorldEntry) -> None:
        if entry.key.startswith(_COMMAND_KEY_PREFIX):
            return  # a completion: its Ended line says it
        self._writer.heard(entry.key, _entry_text(self._world, entry))

    def _on_trigger_dropped(self, entry: WorldEntry) -> None:
        if entry.key.startswith(_COMMAND_KEY_PREFIX):
            return  # a completion is never lost: the next step observes it
        self._writer.missed(entry.key, _entry_text(self._world, entry))

    def _on_command(self, issued: CommandIssued) -> None:
        if issued.is_output:
            self._writer.saying(issued.call_id, str(issued.args.get("text", "")))
            return
        if issued.name == ASK_THINKER:
            self._asks.add(issued.call_id)
        self._writer.called(issued.name, issued.args, issued.call_id)

    def _on_command_ended(self, trace: CommandTrace) -> None:
        try:
            value = self._world.get(f"{_COMMAND_KEY_PREFIX}{trace.call_id}")
        except KeyError:
            value = None
        summary = _ended_summary(trace, value)
        # A cancelled request wakes the thinker in every wake_on mode, so nothing runs on for a
        # request nobody waits for.
        notify = (
            trace.name == ASK_THINKER and trace.state == "cancelled" and self._running()
        )
        self._writer.ended(trace.call_id, summary, notify=notify)

    def _on_reaction_ended(self, trace: ReactionTrace) -> None:
        if trace.next_note:
            self._writer.planned(trace.next_note)
        if trace.noop:
            self._writer.declined()
        asked = any(call_id in self._asks for call_id in trace.command_call_ids)
        self._asks.difference_update(trace.command_call_ids)
        if not self._running():
            return
        self._writer.reaction_ended(
            acted=bool(trace.command_call_ids) and not trace.noop, asked=asked
        )


def _ended_summary(trace: CommandTrace, value: Any) -> str:
    """How an execution ended, in the words of the activity record."""
    stopped = ""
    if getattr(value, "stopped_by", None) is not None:
        stopped = f" (stopped by you: {value.stop_reason})"
    if trace.is_output:
        text = str(getattr(value, "args", {}).get("text", "")) if value else ""
        if trace.state == "complete":
            return "delivered"
        if trace.state == "failed":
            return f"failed: {getattr(value, 'error', None)}"
        if text:
            return f"cut off after {_quote(text)}{stopped}"
        return f"cut off before anything was delivered{stopped}"
    if trace.state == "complete":
        return f"complete → {_truncate(str(getattr(value, 'result', '')))}"
    if trace.state == "failed":
        return f"failed: {getattr(value, 'error', None)}"
    return f"cancelled{stopped}"


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def connect(
    agent: Agent,
    thinker: Agent,
    world: World,
    *,
    wake_on: WakeOn = "every_reaction",
    request_timeout: float = 30.0,
) -> ThinkerSide:
    """Wire a talker Agent and a thinker Agent on one World: the thinker side, the talker's
    `ask_thinker`, the activity feed, the correction cleared once the talker has seen it, and both
    agents' WICA sections, kept current. Both Agents must share one call-id sequence. Returns the
    thinker side. See specs/talker-thinker.md."""
    talker = AgentTalker(agent)
    side = ThinkerSide(
        thinker, world, talker, wake_on=wake_on, request_timeout=request_timeout
    )
    agent._add_builtin(
        Command(
            side.ask,
            name=ASK_THINKER,
            description=ASK_THINKER_DESCRIPTION,
            keep_if_busy=True,
        )
    )
    agent._add_after_observation_hook(side.clear_correction_if_shown)
    _ActivityFeed(agent, world, side.writer)

    def refresh() -> None:
        agent._set_wica_section(
            thinker_section(
                [(c.name, c.description) for c in thinker._application_commands()]
            )
        )

    thinker._add_change_hook(refresh)
    refresh()
    return side
