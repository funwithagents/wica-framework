"""The thinker side of a talker and thinker pair, and the contract any talker meets.

A thinker is a second `Agent` on the talker's World, running a big model: it answers the talker's
requests, starts long work as its own Commands and supervises every exchange. This module holds
what makes an Agent a thinker, and reaches the talker only through the small `Talker` protocol, so
another talker loop (a realtime session) could take the framework Agent's place
(`wica.talker` is the framework Agent as a talker):

- the activity record (`agent:thinker:activity`), written through `ActivityWriter`;
- requests: the request a talker's `ask_thinker` opens, its deadline until the thinker's first
  answer, `answer_request`;
- the thinker's other operations (`guide_talker`, `correct_talker`, `stop_talker_output`,
  `stop_talker_command`) and the guidance entries they write;
- the thinker's prompt sections ("The talker", "Supervising the talker").

Reached as `wica.thinker` the module (not re-exported); `Wica.thinker` is the thinker Agent. See
specs/talker-thinker.md.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from wica.command import Command, current_call_id
from wica.config import WakeOn
from wica.content import Content, TextPart
from wica.instrumentation import ReactionTrace, now
from wica.world import World

if TYPE_CHECKING:
    from wica.agent import Agent, ObservationRecord

__all__ = [
    "ACTIVITY_KEY",
    "ASK_THINKER",
    "CORRECTION_KEY",
    "GUIDANCE_KEY",
    "THINKER_NAME",
    "ActivityRecord",
    "ActivityWriter",
    "RequestTimeout",
    "Talker",
    "TalkerDescription",
    "ThinkerSide",
    "WakeOn",
]

_logger = logging.getLogger(__name__)

THINKER_NAME = "thinker"
ACTIVITY_KEY = "agent:thinker:activity"
GUIDANCE_KEY = "agent:guidance"
CORRECTION_KEY = "agent:correction"
ASK_THINKER = "ask_thinker"
_COMMAND_KEY_PREFIX = "agent:command:"

# The activity record keeps its newest lines only; older ones are counted.
MAX_ACTIVITY_LINES = 200


# --- The contract a talker meets ----------------------------------------------------


@dataclass(frozen=True)
class TalkerDescription:
    """What a talker exposes about itself, for the thinker's "The talker" section: its persona,
    its prompt sections (name -> text), its application Commands (name, description) and its
    output Command (name, description), when it has one."""

    persona: str
    sections: tuple[tuple[str, str], ...]
    commands: tuple[tuple[str, str], ...]
    output: tuple[str, str] | None


class Talker(Protocol):
    """The talker as the thinker reaches it. The framework's Agent meets it through
    `wica.talker.AgentTalker`; a realtime talker would be another implementation."""

    def describe(self) -> TalkerDescription:
        """What the talker is meant to be (see TalkerDescription)."""
        ...

    def on_change(self, callback: Callable[[], None]) -> None:
        """Call `callback` whenever what `describe` returns may have changed."""
        ...

    def stop_output(self, call_id: str, reason: str) -> str | None:
        """Cut off one of its outputs (and the outputs of the same response waiting behind it),
        telling the talker why. None once stopped, else why nothing was done."""
        ...

    def stop_command(self, call_id: str, reason: str) -> str | None:
        """Cancel one of its running Commands, telling the talker why. None once stopped, else
        why nothing was done."""
        ...


# --- The activity record ------------------------------------------------------------


@dataclass(frozen=True)
class ActivityRecord:
    """The value of `agent:thinker:activity`: what happened on the talker's side since the
    thinker's last step, one line per event (newest last), how many older lines were dropped, and
    whether this version wakes the thinker."""

    lines: tuple[str, ...] = ()
    dropped: int = 0
    notify: bool = False


def _serialize_activity(
    value: ActivityRecord | None, previous: ActivityRecord | None
) -> Content:
    if value is None or (not value.lines and not value.dropped):
        return []
    head = ["Since your last step:"]
    if value.dropped:
        head.append(f"({value.dropped} earlier lines dropped)")
    return [TextPart("\n".join([*head, *value.lines]))]


def _quote(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _format_call(name: str, args: Mapping[str, Any]) -> str:
    rendered = ", ".join(
        f"{key}={_quote(value) if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)}"
        for key, value in args.items()
    )
    return f"{name}({rendered})"


def _clock() -> str:
    return now().strftime("%H:%M:%S")


class ActivityWriter:
    """Writes the activity record. A talker feeds it (the framework's through its Events); the
    thinker reads it as one entry, `agent:thinker:activity`, for the thinker only. Writing does
    not wake the thinker, except at the end of a talker reaction that `wake_on` takes, a cancelled
    request, a refused operation and `wake()`. Loop thread only. See specs/talker-thinker.md ("The
    activity record")."""

    def __init__(self, world: World, wake_on: WakeOn = "every_reaction") -> None:
        self._world = world
        self._wake_on: WakeOn = wake_on
        if not world.is_registered(ACTIVITY_KEY):
            world.register(
                ACTIVITY_KEY,
                ActivityRecord,
                serialize_fn=_serialize_activity,
                archival_serialize_fn=_serialize_activity,
                include_in_prompt=True,
                triggers_llm_call=True,
                trigger_condition_fn=lambda old, new: new is not None and new.notify,
                audience=THINKER_NAME,
            )

    @property
    def wake_on(self) -> WakeOn:
        return self._wake_on

    def _current(self) -> ActivityRecord:
        value = self._world.get(ACTIVITY_KEY)
        return value if isinstance(value, ActivityRecord) else ActivityRecord()

    def _write(self, line: str | None, *, notify: bool = False) -> None:
        current = self._current()
        lines, dropped = current.lines, current.dropped
        if line is not None:
            lines = (*lines, f"{_clock()} {line}")
            if len(lines) > MAX_ACTIVITY_LINES:
                dropped += len(lines) - MAX_ACTIVITY_LINES
                lines = lines[-MAX_ACTIVITY_LINES:]
        try:
            self._world.update(
                ACTIVITY_KEY,
                ActivityRecord(lines=lines, dropped=dropped, notify=notify),
            )
        except RuntimeError:
            _logger.debug("activity not recorded, the World is stopped: %s", line)

    def heard(self, key: str, text: str) -> None:
        """The talker observed a triggering entry (its value as rendered then)."""
        self._write(f"heard {key}: {_quote(text)}")

    def called(self, name: str, args: Mapping[str, Any], call_id: str) -> None:
        """The talker issued a Command."""
        self._write(f"called {_format_call(name, args)} as {call_id}")

    def saying(self, call_id: str, text: str) -> None:
        """An output's body is complete."""
        self._write(f"saying ({call_id}): {_quote(text)}")

    def ended(self, call_id: str, summary: str, *, notify: bool = False) -> None:
        """A talker Command or output reached its end (`notify`: a cancelled request)."""
        self._write(f"{call_id} ended: {summary}", notify=notify)

    def planned(self, note: str) -> None:
        """The talker's reaction ended with a <next> note."""
        self._write(f"planned: {_quote(note)}")

    def declined(self) -> None:
        """The talker's reaction did nothing."""
        self._write("declined: did nothing")

    def missed(self, key: str, text: str) -> None:
        """A trigger was dropped because the talker was busy."""
        self._write(f"missed {key} (the talker was busy): {_quote(text)}")

    def refused(self, operation: str, why: str) -> None:
        """One of the thinker's operations did nothing. Wakes the thinker."""
        self._write(f"refused {operation}: {why}", notify=True)

    def reaction_ended(self, *, acted: bool, asked: bool) -> None:
        """A talker reaction ended: wake the thinker when `wake_on` takes it (`acted`: it said
        something or called a Command; `asked`: it called ask_thinker)."""
        if (
            self._wake_on == "every_reaction"
            or (self._wake_on == "output" and acted)
            or (self._wake_on == "request" and asked)
        ):
            self.wake()

    def wake(self) -> None:
        """Wake the thinker, adding no line."""
        self._write(None, notify=True)

    def clear(self) -> None:
        """The thinker has observed the record: start a new one (no wake)."""
        current = self._current()
        if current.lines or current.dropped or current.notify:
            self._write_empty()

    def _write_empty(self) -> None:
        try:
            self._world.update(ACTIVITY_KEY, ActivityRecord())
        except RuntimeError:
            pass


# --- Guidance -------------------------------------------------------------------------


def _serialize_guidance(value: str | None, previous: str | None) -> Content:
    if not value:
        return []
    return [TextPart(f"Standing guidance from the thinker: {value}")]


def _serialize_correction(value: str | None, previous: str | None) -> Content:
    if not value:
        return []
    return [TextPart(f"Correction from the thinker: {value}")]


# --- Prompts --------------------------------------------------------------------------

TALKER_WORKINGS = (
    "How the talker works: it is called at each event in the World it shares with you (what "
    "the person says or does, the end of one of its actions, an answer or a correction from "
    "you) and answers within about a second. It sees the same World as you, except your own "
    "Commands and the activity record. It speaks only through its output, acts only through "
    "its Commands, and asks you with ask_thinker; it cannot call your tools, nor you its "
    "Commands."
)

SUPERVISION_INTRO = (
    "The talker is the agent the person hears. It runs on a smaller, faster model than yours, "
    "so that it can answer within a second, and it makes mistakes you are better placed to see. "
    f"After each of its reactions you read what it heard, said and did in {ACTIVITY_KEY}. "
    'Entries marked "The talker\'s" are its Commands, not yours. Intervene when you are '
    "confident it is wrong."
)

ANSWERING = (
    "Answer open requests (running ask_thinker entries) before anything else. Answer directly "
    "when the World and what you know suffice. When a request needs tools, several steps or "
    "facts you don't have, start a Command for it and, in the same response, call "
    'answer_request with final=false, naming the Command you started ("started lookup as '
    "c9\"); answer finally once it completes. A request id is the id of the talker's "
    "ask_thinker entry, never one of your own Commands. When the person changes what they asked, answer "
    "for what they want now. When a request is cancelled, cancel the Commands you started for "
    "it. When your answer is refused because the request is closed, and the result is still "
    "worth saying, pass it on with correct_talker."
)

SUPERVISION_CHECKS = """Look in particular for:
- A missed request: the person asked or told the agent something, and the talker didn't answer or act.
- A broken promise: the talker said it would look something up or do something, and didn't call ask_thinker or the Command. Or it asked you something and never passed your answer on.
- A contradiction: the talker said something false, or something that contradicts what you know or what the person said earlier, including a change of mind it didn't take into account.
- An answer to a question it delegated: the talker answered something it had asked you, before your answer came.

These are examples, not a complete list: any other mistake you are sure of counts.

How to intervene:
- A correction (correct_talker): the talker corrects itself out loud. Say what is wrong and what is right, in a few words. The talker says it in its own words. Read the latest activity first: don't correct something the talker has already put right.
- Standing guidance (guide_talker): for a lasting point, such as a preference of the person's or a rule to follow. It replaces the previous guidance, so restate whatever still holds.
- Stop one of its outputs (stop_talker_output, with the id shown after "saying"): only when what it is saying is wrong and will go on long enough to matter. Give the reason.
- Stop one of its Commands (stop_talker_command, with its id): only when the action is wrong or no longer wanted. Give the reason. Your own cancel_command only cancels your own Commands.

When in doubt, do nothing (<noop/>). A correction interrupts the conversation, so a small imprecision isn't worth one. Never intervene on style or wording alone."""


def talker_section(description: TalkerDescription) -> str:
    """The thinker's "The talker" section, built from what the talker exposes."""
    parts = ["## The talker"]
    instructions = [description.persona.strip()] + [
        text.strip() for _, text in description.sections if text.strip()
    ]
    instructions = [text for text in instructions if text]
    if instructions:
        parts.append(
            "What the talker is told to be and do:\n<talker_instructions>\n"
            + "\n\n".join(instructions)
            + "\n</talker_instructions>"
        )
    if description.commands:
        parts.append(
            "Its Commands (only it can call them):\n"
            + "\n".join(
                f"- {name}: {text.strip() or '(no description)'}"
                for name, text in description.commands
            )
        )
    if description.output is not None:
        name, text = description.output
        line = f"Its output, {name}: what it says appears as saying lines in the activity record."
        if text.strip():
            line += f" What {name} does: {text.strip()}"
        parts.append(line)
    else:
        parts.append("It has no output: nobody hears it.")
    parts.append(TALKER_WORKINGS)
    return "\n\n".join(parts)


def supervision_section(wake_on: WakeOn) -> str:
    """The thinker's "Supervising the talker" section, or "Answering the talker" alone with
    `wake_on: "request"` (no supervision)."""
    if wake_on == "request":
        return "## Answering the talker\n\n" + ANSWERING
    return "\n\n".join(
        ["## Supervising the talker", SUPERVISION_INTRO, ANSWERING, SUPERVISION_CHECKS]
    )


# --- Requests and the thinker's operations ----------------------------------------------

ASK_THINKER_DESCRIPTION = (
    "Ask the thinker, a slower and stronger assistant, for anything long or hard, anything you "
    "don't know, or the status of something it is doing. It returns at once: the request stays "
    "running in your World, its entry shows the thinker's progress, and the thinker's answer "
    "completes it."
)

_ANSWER_DESCRIPTION = (
    "Answer one of the talker's requests, by its call_id (the id of its running ask_thinker "
    "entry). final=true (the default) closes the request and wakes the talker, which passes "
    "your answer on in its own words. final=false gives a partial answer: it is shown in the "
    "request, which stays open; set wake=true only for news the talker should say unprompted."
)
_GUIDE_DESCRIPTION = (
    "Replace your standing guidance to the talker (agent:guidance), shown to it at every step "
    "until you replace it; an empty text clears it. Restate whatever still holds. It does not "
    "wake the talker."
)
_CORRECT_DESCRIPTION = (
    "Send the talker a one-shot correction (agent:correction): it is woken at once and "
    "corrects itself out loud, in its own words. Say what is wrong and what is right, in a few "
    "words."
)
_STOP_OUTPUT_DESCRIPTION = (
    "Cut off one of the talker's outputs while it is being delivered, by its id (shown after "
    "'saying'), with the reason the talker will read. The outputs of the same response waiting "
    "behind it are cut too."
)
_STOP_COMMAND_DESCRIPTION = (
    "Cancel one of the talker's running Commands, by its id, with the reason the talker will "
    "read."
)

THINKER_OPERATIONS = (
    "answer_request",
    "guide_talker",
    "correct_talker",
    "stop_talker_output",
    "stop_talker_command",
)

NO_OUTPUT_REASON = (
    "the thinker has no output Command: one voice, and it is the talker's "
    "(see specs/talker-thinker.md)"
)


# How many closed requests are remembered, to say why a late answer is refused.
_MAX_CLOSED = 200


class RequestTimeout(Exception):
    """A request the thinker did not pick up in time (no answer at all within
    `request_timeout`)."""


@dataclass
class _Request:
    call_id: str
    text: str
    answered: asyncio.Event
    final: asyncio.Future[str]


class ThinkerSide:
    """What makes an Agent a thinker: its operations, the requests it answers, the activity
    record it reads, the guidance entries it writes and its prompt sections. Built by `Wica.init`
    (through `wica.talker.connect`) over the thinker Agent, the shared World and a `Talker`."""

    def __init__(
        self,
        thinker: Agent,
        world: World,
        talker: Talker,
        *,
        wake_on: WakeOn = "every_reaction",
        request_timeout: float = 30.0,
    ) -> None:
        self._thinker = thinker
        self._world = world
        self._talker = talker
        self._wake_on: WakeOn = wake_on
        self._request_timeout = request_timeout
        self._open: dict[str, _Request] = {}
        # call id -> why it is closed, for an answer that arrives too late.
        self._closed: dict[str, str] = {}
        self._retried_failure = False
        self.writer = ActivityWriter(world, wake_on)
        for key, serialize, triggers in (
            (GUIDANCE_KEY, _serialize_guidance, False),
            (CORRECTION_KEY, _serialize_correction, True),
        ):
            if not world.is_registered(key):
                world.register(
                    key,
                    str,
                    serialize_fn=serialize,
                    include_in_prompt=True,
                    triggers_llm_call=triggers,
                    trigger_condition_fn=(lambda old, new: bool(new))
                    if triggers
                    else None,
                    keep_if_busy=triggers,
                )
        thinker._refuse_output(NO_OUTPUT_REASON)
        for command in self._operations():
            thinker._add_builtin(command)
        thinker._add_after_observation_hook(lambda observation: self.writer.clear())
        thinker.on_reaction_ended.subscribe(self._on_thinker_reaction)
        talker.on_change(self.refresh_sections)
        self.refresh_sections()

    @property
    def open_requests(self) -> Mapping[str, str]:
        """The open requests: call id -> what was asked."""
        return {call_id: request.text for call_id, request in self._open.items()}

    def refresh_sections(self) -> None:
        """Regenerate the thinker's WICA sections from the talker's description."""
        self._thinker._set_wica_section(
            talker_section(self._talker.describe())
            + "\n\n"
            + supervision_section(self._wake_on)
        )

    # -- Requests ---------------------------------------------------------------------

    async def ask(self, request: str) -> str:
        """The body of the talker's ask_thinker: open a request under the running Command's call
        id, wait up to `request_timeout` for the thinker's first answer, then for its final one,
        however long. Its result is the final answer."""
        call_id = current_call_id()
        if call_id is None:
            raise RuntimeError("ask_thinker must run as a Command")
        loop = asyncio.get_running_loop()
        entry = _Request(call_id, request, asyncio.Event(), loop.create_future())
        self._open[call_id] = entry
        try:
            try:
                await asyncio.wait_for(entry.answered.wait(), self._request_timeout)
            except TimeoutError:
                self._close(call_id, "failed", "no answer in time")
                raise RequestTimeout("the thinker did not answer in time") from None
            return await entry.final
        except asyncio.CancelledError:
            self._close(call_id, "cancelled")
            raise
        finally:
            self._close(call_id, "answered")

    def _close(self, call_id: str, how: str, why: str | None = None) -> None:
        request = self._open.pop(call_id, None)
        if request is None:
            return
        if not request.final.done():
            request.final.cancel()
        self._closed[call_id] = f"{how} at {_clock()}" + (f": {why}" if why else "")
        # Kept only to explain a late answer: the newest ones are enough.
        while len(self._closed) > _MAX_CLOSED:
            del self._closed[next(iter(self._closed))]

    def _refuse(self, operation: str, why: str) -> str:
        self.writer.refused(operation, why)
        return f"refused: {why}"

    def _operations(self) -> list[Command]:
        async def answer_request(
            call_id: str, text: str, final: bool = True, wake: bool = False
        ) -> str:
            call_id = call_id.removeprefix(_COMMAND_KEY_PREFIX)
            request = self._open.get(call_id)
            if request is None:
                closed = self._closed.get(call_id)
                why = (
                    f"the request is closed ({closed})"
                    if closed is not None
                    else "no open request has this id"
                )
                return self._refuse(f"answer_request({call_id})", why)
            if request.final.done():
                return self._refuse(
                    f"answer_request({call_id})", "the request is already answered"
                )
            request.answered.set()
            if final:
                if not request.final.done():
                    request.final.set_result(text)
                return f"answered {call_id}: the talker will pass it on"
            key = f"{_COMMAND_KEY_PREFIX}{call_id}"
            value = self._world.get(key)
            self._world.update(
                key, dataclasses.replace(value, progress=text, wake=wake)
            )
            return f"{call_id} updated" + (": the talker is told" if wake else "")

        async def guide_talker(text: str) -> str:
            self._world.update(GUIDANCE_KEY, text or None)
            return "guidance set" if text else "guidance cleared"

        async def correct_talker(text: str) -> str:
            if not text.strip():
                return self._refuse("correct_talker", "a correction needs a text")
            self._world.update(CORRECTION_KEY, text)
            return "correction sent: the talker is woken"

        async def stop_talker_output(call_id: str, reason: str) -> str:
            why = self._talker.stop_output(call_id, reason)
            if why is not None:
                return self._refuse(f"stop_talker_output({call_id})", why)
            return f"stopping {call_id}"

        async def stop_talker_command(call_id: str, reason: str) -> str:
            why = self._talker.stop_command(call_id, reason)
            if why is not None:
                return self._refuse(f"stop_talker_command({call_id})", why)
            return f"stopping {call_id}"

        def built_in(fn: Callable[..., Any], description: str) -> Command:
            # Their result is known the moment they run: they wake nothing.
            return Command(fn, description=description, triggers_on_completion=False)

        return [
            built_in(answer_request, _ANSWER_DESCRIPTION),
            built_in(guide_talker, _GUIDE_DESCRIPTION),
            built_in(correct_talker, _CORRECT_DESCRIPTION),
            built_in(stop_talker_output, _STOP_OUTPUT_DESCRIPTION),
            built_in(stop_talker_command, _STOP_COMMAND_DESCRIPTION),
        ]

    # -- Corrections and failed steps -------------------------------------------------

    def clear_correction_if_shown(self, observation: ObservationRecord) -> None:
        """The talker's after-observation hook: a correction its Observation showed is cleared
        (a newer one stays)."""
        for item in observation.entries:
            if item.entry.key != CORRECTION_KEY or not item.entry.current.value:
                continue
            try:
                current = self._world.get_entry(CORRECTION_KEY)
            except KeyError:
                return
            if current.current.id == item.entry.current.id:
                try:
                    self._world.update(CORRECTION_KEY, None)
                except RuntimeError:
                    pass
            return

    def _on_thinker_reaction(self, trace: ReactionTrace) -> None:
        """A failed thinker step with a request open runs once more; a second failure in a row
        waits for the next wake. See specs/talker-thinker.md ("No wake is lost")."""
        if trace.outcome not in ("model_error", "model_timeout", "rejected"):
            self._retried_failure = False
            return
        if self._retried_failure or not self._open:
            return
        if self._thinker._kept:
            # A wake is already kept: its follow-up step is the retry.
            self._retried_failure = True
            return
        self._retried_failure = True
        _logger.warning(
            "thinker step failed (%s) with %d request(s) open: running once more",
            trace.outcome,
            len(self._open),
        )
        self.writer.wake()
