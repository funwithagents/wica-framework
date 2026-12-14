from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Mapping
from typing import Any

from langchain_core.messages import BaseMessage

from wica.agent import Agent, CallIds, CommandIssued
from wica.command import Command
from wica.config import WicaConfig
from wica.events import Event
from wica.guards import ResponseGuard, ResponseRejection
from wica.instrumentation import CommandTrace, ReactionTrace
from wica.world import World, WorldEntry

__all__ = ["Wica"]

_logger = logging.getLogger(__name__)

# The talker's name ("agent", for compatibility) and the thinker's. See specs/talker-thinker.md.
_TALKER = "agent"
_THINKER = "thinker"


class Wica:
    """The framework's single entry point.

    A ``Wica`` owns exactly one ``World`` and one ``Agent`` — constructed together from a
    ``WicaConfig`` and wired to each other — plus the single asyncio event loop they both run on.
    It drives their restartable ``start()``/``stop()`` lifecycle, owns terminal ``close()``, and
    surfaces the World's and Agent's instrumentation ``Event``s as one multi-subscriber surface.
    See specs/wica.md.

    Build one with :meth:`init` (the sole constructor); ``__init__`` is internal wiring.
    """

    def __init__(
        self,
        *,
        loop: asyncio.AbstractEventLoop,
        owns_loop: bool,
        world: World,
        agent: Agent,
        thinker: Agent | None = None,
    ) -> None:
        self._loop = loop
        self._owns_loop = owns_loop
        # A Thread is one-shot, so an owned Wica creates a fresh one for every running cycle while
        # retaining this one shared loop. Injected-loop Wicas never create a thread.
        self._loop_thread: threading.Thread | None = None
        self._running = False
        self._closed = False
        self._lifecycle_lock = threading.RLock()
        # Borrowed references, valid only for the life of this Wica (see specs/wica.md).
        self.world = world
        self.agent = agent
        # The thinker, with a `thinker` block; else None. Its own Events are reached on it
        # (`wica.thinker.on_*`); the on_agent_* Events below stay the talker's. See
        # specs/talker-thinker.md ("The facade").
        self.thinker = thinker
        # Surface the World's and Agent's Events directly — the *same* objects, no adapters or emit
        # shims. Subscribing on Wica is subscribing on the underlying World/Agent; Event.emit's
        # per-subscriber isolation guards each. See specs/wica.md ("Events are surfaced, not
        # adapted").
        self.on_world_trigger: Event[WorldEntry] = world.on_trigger
        self.on_agent_trigger: Event[WorldEntry] = agent.on_trigger
        self.on_agent_prompt: Event[list[BaseMessage]] = agent.on_prompt
        self.on_agent_response_rejected: Event[ResponseRejection] = (
            agent.on_response_rejected
        )
        self.on_agent_command: Event[CommandIssued] = agent.on_command
        self.on_agent_command_started: Event[CommandIssued] = agent.on_command_started
        self.on_agent_private_text: Event[str] = agent.on_private_text
        self.on_agent_reaction_ended: Event[ReactionTrace] = agent.on_reaction_ended
        self.on_agent_trigger_dropped: Event[WorldEntry] = agent.on_trigger_dropped
        self.on_agent_command_ended: Event[CommandTrace] = agent.on_command_ended

    @classmethod
    def init(
        cls,
        config: WicaConfig,
        *,
        coalesce_window: float = 0.2,
        loop: asyncio.AbstractEventLoop | None = None,
        secrets: Mapping[str, str] | None = None,
    ) -> Wica:
        """Build a ``World`` + ``Agent`` from a ``WicaConfig``, wire them, return the ``Wica``. The
        one construction path.

        Owns the single event loop the whole system runs on: if ``loop`` is None (the batteries-
        included default), Wica creates one and will run it in its own daemon thread on ``start()``;
        otherwise it adopts the injected loop and leaves the thread to the caller.

        Runtime values the config object should not express — ``coalesce_window``, optionally
        ``loop``, and ``secrets`` (keys held in code, by variable name: the variable the config
        names is looked up there first, then in the environment) — are keyword arguments here;
        the config carries provider/model/key variable/prompt. ``init``
        takes no application callables: the output Command is wired after
        construction through :meth:`set_output_command`, so the objects
        they belong to can be built against this Wica first (build, then wire, then start — see
        specs/wica.md, "Output wiring is delegated"). Resolution (env key, prompt file) happens
        inside ``Agent.__init__``, so a ``MissingSecretError`` or unreadable prompt surfaces here, at
        ``init``. Logging is not configured here: WICA is a library, so it only emits under the
        ``wica.*`` loggers and leaves handlers/levels to the embedding application. See
        specs/config.md, specs/wica.md.
        """
        owns_loop = loop is None
        if loop is None:
            loop = asyncio.new_event_loop()
        try:
            world = World(loop)
            # One call-id sequence for the whole Wica: shared by the thinker when there is one.
            call_ids = CallIds()
            agent = Agent(
                config.agent,
                world=world,
                loop=loop,
                coalesce_window=coalesce_window,
                secrets=secrets,
                call_ids=call_ids,
            )
            thinker: Agent | None = None
            if config.thinker is not None:
                from wica.talker import connect

                thinker = Agent(
                    config.thinker,
                    world=world,
                    loop=loop,
                    coalesce_window=coalesce_window,
                    secrets=secrets,
                    name=_THINKER,
                    wakes_on_shared=False,
                    keep_triggers_when_busy=True,
                    call_ids=call_ids,
                )
                connect(
                    agent,
                    thinker,
                    world,
                    wake_on=config.thinker.wake_on,
                    request_timeout=config.thinker.request_timeout,
                )
        except BaseException:
            # Construction failed before a Wica could be returned to own this resource.
            if owns_loop:
                loop.close()
            raise
        return cls(
            loop=loop, owns_loop=owns_loop, world=world, agent=agent, thinker=thinker
        )

    @property
    def is_running(self) -> bool:
        """Whether this Wica is between a successful ``start()`` and ``stop()``.

        Deliberately lock-free. A bool read is atomic, and taking the lifecycle lock here would
        let loop-thread code (a Command polling whether to keep going, an Event subscriber) block
        against a ``stop()`` that holds that lock while it drains the Agent on the loop and then
        joins the loop thread — a deadlock. The lock only serializes transitions.
        """
        return self._running

    def start(self) -> None:
        """Start or restart the system: owned loop thread, then World, then Agent.

        Order matters — the loop must be running before the World dispatches or the Agent attaches
        its trigger handler. Idempotent while already running; raises after terminal ``close()``.
        See specs/wica.md."""
        with self._lifecycle_lock:
            if self._closed:
                raise RuntimeError("Wica is closed")
            if self._running:
                return
            if self._loop.is_closed():
                raise RuntimeError("Wica event loop is closed")
            if not self._owns_loop and not self._loop.is_running():
                # An injected loop must already be running: World dispatch and the Agent's trigger
                # shim need a live loop, so accepting a stopped one would queue callbacks forever.
                raise RuntimeError("injected event loop is not running")

            if self._owns_loop:
                self._loop_thread = threading.Thread(
                    target=self._loop.run_forever,
                    name="wica-event-loop",
                    daemon=True,
                )
                self._loop_thread.start()
            try:
                self.world.start()
                # The listener before the producer: no talker reaction ends unheard.
                if self.thinker is not None:
                    self.thinker.start()
                self.agent.start()
            except BaseException:
                self.agent.stop()
                if self.thinker is not None:
                    self.thinker.stop()
                self.world.stop()
                self._stop_owned_loop_thread()
                raise
            self._running = True
            self._warn_unseen_audiences()

    def stop(self) -> None:
        """Pause the system: the Agent, then World, then the current owned loop thread.

        Teardown is the reverse of startup: the Agent must stop *while the World is still running*,
        because cancelling in-flight Commands writes their terminal state back into the World.
        Stopping the World first would make those final updates raise. The loop stays open for a
        later ``start()``. Idempotent while already stopped. See specs/wica.md."""
        self._reject_if_on_owned_loop_thread("stop")
        with self._lifecycle_lock:
            if not self._running:
                return
            self.agent.stop()
            if self.thinker is not None:
                self.thinker.stop()
            self.world.stop()
            self._stop_owned_loop_thread()
            self._running = False

    def close(self) -> None:
        """Permanently stop this Wica and close its owned loop.

        An injected loop remains caller-owned and is never closed. Idempotent; ``start()`` after
        this terminal operation raises ``RuntimeError``.
        """
        self._reject_if_on_owned_loop_thread("close")
        with self._lifecycle_lock:
            if self._closed:
                return
            self.stop()
            if self._owns_loop and not self._loop.is_closed():
                self._loop.close()
            self._closed = True

    def _reject_if_on_owned_loop_thread(self, operation: str) -> None:
        """Reject a shutdown call made from an owned loop's own thread (a Command or Event
        subscriber) *before* any state changes — a synchronous facade must join that thread, and
        there is no correct synchronous answer on it. `_loop_thread` is None when stopped, so this
        is a no-op then. See specs/wica.md ("Shutdown from the loop thread")."""
        if self._owns_loop and threading.current_thread() is self._loop_thread:
            raise RuntimeError(
                f"cannot {operation} Wica from its own event-loop thread (a Command, "
                "or Event subscriber); call it from another thread"
            )

    def _stop_owned_loop_thread(self) -> None:
        if not self._owns_loop or self._loop_thread is None:
            return
        if self._loop_thread.is_alive():
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._loop_thread.join()
        self._loop_thread = None

    def _warn_unseen_audiences(self) -> None:
        """Log at WARNING each entry whose audience names no agent of this Wica: no agent would
        ever see it. See specs/talker-thinker.md ("The facade")."""
        names = {self.agent.name} | (
            {self.thinker.name} if self.thinker is not None else set()
        )
        for key in self.world.keys():
            try:
                audience = self.world.get_entry(key).audience
            except KeyError:
                continue
            if audience is not None and audience not in names:
                _logger.warning(
                    "World entry %r is for %r, which is not an agent of this Wica (%s): "
                    "no agent will see it",
                    key,
                    audience,
                    ", ".join(sorted(names)),
                )

    def _agent_named(self, agent: str) -> Agent:
        if agent == _TALKER:
            return self.agent
        if agent == _THINKER:
            if self.thinker is None:
                raise ValueError(
                    "this Wica has no thinker: add a 'thinker' block to its config"
                )
            return self.thinker
        raise ValueError(f"no agent named {agent!r}: 'agent' or 'thinker'")

    def register_command(
        self, fn: Callable[..., Any] | Command, *, agent: str = _TALKER
    ) -> None:
        """Register a Command — delegates verbatim to ``agent.register_command``, or with
        ``agent="thinker"`` to the thinker's (a ``ValueError`` without a thinker). One argument, a
        callable or a ``Command`` (override name/description via ``Command(fn, name=…, …)``). The
        one command-side convenience mirrored onto ``Wica`` (see specs/wica.md, "Command
        registration is delegated"). Command names are unique and ``noop``/``cancel_command`` are
        reserved (in a pair, the built-in operations too): a duplicate or reserved name raises
        ``ValueError`` (see specs/commands.md, specs/talker-thinker.md)."""
        self._agent_named(agent).register_command(fn)

    def unregister_command(self, name: str, *, agent: str = _TALKER) -> None:
        """Remove a registered Command by name — delegates to ``agent.unregister_command`` (or the
        thinker's, with ``agent="thinker"``). A call already issued runs to its end; a reserved or
        unregistered name raises ``ValueError`` (see specs/commands.md, "Removing a Command")."""
        self._agent_named(agent).unregister_command(name)

    def set_persona_prompt(self, text: str) -> None:
        """Set the persona, the text that opens the system prompt — delegates to
        ``agent.set_persona_prompt`` (see specs/agent.md, "The persona")."""
        self.agent.set_persona_prompt(text)

    @property
    def persona_prompt(self) -> str:
        """The persona as last set (= ``agent.persona_prompt``)."""
        return self.agent.persona_prompt

    def add_prompt_section(self, name: str, text: str) -> None:
        """Add a named section to the system prompt, after the persona — delegates to
        ``agent.add_prompt_section`` (see specs/agent.md, "Prompt sections")."""
        self.agent.add_prompt_section(name, text)

    def update_prompt_section(self, name: str, text: str) -> None:
        """Replace a prompt section's text, keeping its place — delegates to
        ``agent.update_prompt_section``."""
        self.agent.update_prompt_section(name, text)

    def remove_prompt_section(self, name: str) -> None:
        """Remove a prompt section by name — delegates to ``agent.remove_prompt_section``."""
        self.agent.remove_prompt_section(name)

    @property
    def prompt_sections(self) -> Mapping[str, str]:
        """The prompt sections by name, in prompt order (= ``agent.prompt_sections``)."""
        return self.agent.prompt_sections

    @property
    def response_guards(self) -> Mapping[str, ResponseGuard]:
        """The Agent's response guards by name, in run order (= ``agent.response_guards``). See
        specs/agent.md ("Response guards")."""
        return self.agent.response_guards

    def add_response_guard(
        self, guard: ResponseGuard, *, name: str | None = None
    ) -> None:
        """**Experimental** — delegates to ``agent.add_response_guard``: add a guard that checks every
        model response before it is used (``None`` accepts, a ``wica.guards.Retry`` rejects and the
        model is called again, up to ``max_retries``). See specs/agent.md ("Response guards")."""
        self.agent.add_response_guard(guard, name=name)

    def remove_response_guard(self, name: str) -> None:
        """Remove a response guard by name, a default one included — delegates to
        ``agent.remove_response_guard``."""
        self.agent.remove_response_guard(name)

    def set_output_command(
        self,
        fn: Callable[..., Any] | Command | None,
        *,
        as_tool: bool = False,
        force: bool = True,
    ) -> None:
        """Set (or, with None, clear) the user-facing output Command — delegates verbatim to
        ``agent.set_output_command`` (a callable or a ``Command``): the model then speaks by
        writing that Command's tag in its text, or, with ``as_tool=True``, by calling it as a
        tool the model is forced to call (``force=False`` leaves it unforced). A reserved or
        already-registered name, or a signature that cannot be an output's, raises
        ``ValueError``. See specs/wica.md ("Output wiring is delegated"), specs/agent.md
        ("Output wiring", "The output Command as a tool call")."""
        self.agent.set_output_command(fn, as_tool=as_tool, force=force)
