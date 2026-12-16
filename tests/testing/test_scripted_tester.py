"""The scripted-fake tester `Wica` (specs/wica-tester.md, "Drivers (b)")."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from sut_support import (
    ADD_THEN_TEXT,
    Voice,
    describe_timeline,
    identity_serialize,
    wait_until,
)

from wica import ReactionTrace, Wica
from wica.fake_model import FakeChatModel
from wica.testing import TESTER_COMMANDS, TestRun, build_tester, run_script
from tests.support import agent_of


def _calls(command: str, /, **args: Any) -> dict[str, Any]:
    return {"tool_calls": [{"name": command, "args": args}]}


def test_script_drives_the_sut_and_yields_a_passing_report(
    sut_factory: Callable[..., Wica],
):
    sut = sut_factory(ADD_THEN_TEXT)
    sut.start()
    run = TestRun(sut, scenario="scripted add", sut_label="fake")
    script = [
        _calls("set_prompt", value="Add 2 and 2."),
        _calls("expect_action", name="add", state="complete", result_contains="4"),
        _calls("expect_private_text", contains="sum"),
        _calls("finish", verdict="pass", summary="all good"),
    ]
    tester = build_tester(run, script)
    tester.start()
    try:
        tester.world.update("scenario", run.scenario)
        assert run.finished.wait(10)
        model = agent_of(tester).model
        assert isinstance(model, FakeChatModel)
        wait_until(lambda: len(model.calls) == 4)
    finally:
        tester.close()
        run.close()
    report = run.report(tester_label="fake")
    assert report.ok, describe_timeline(report.timeline) + "\n" + repr(report.findings)
    assert report.verdict == "pass" and report.summary == "all good"
    assert [f.ok for f in report.findings] == [True, True]
    assert report.metrics["command_duration"].count == 1


def test_only_settable_types_get_set_commands(sut_factory: Callable[..., Wica]):
    sut = sut_factory(ADD_THEN_TEXT, inputs=("prompt", "speech:input"))
    sut.world.register("blob", dict, serialize_fn=identity_serialize)
    sut.world.register("count", int, serialize_fn=identity_serialize)
    run = TestRun(sut)
    tester = build_tester(run, [])
    tester.start()
    try:
        names = set(agent_of(tester).commands)
        assert {"set_prompt", "set_speech_input", "set_count"} <= names
        assert "set_blob" not in names
        assert {"wait", "expect_action", "expect_output", "finish"} <= names
        count = agent_of(tester).commands["set_count"].tool
        assert count.args_schema is not None
        assert count.args["value"]["type"] == "integer"
    finally:
        tester.close()
        run.close()


def test_a_failed_expectation_stops_the_scripted_run(
    sut_factory: Callable[..., Wica],
):
    """A failed expect ends the chain: the run is `failed`, the step after it never writes."""
    sut = sut_factory(ADD_THEN_TEXT)
    sut.start()
    run = TestRun(sut)
    try:
        report = run_script(
            run,
            [
                _calls("expect_action", name="ghost", within=0.2),
                _calls("set_prompt", value="never written"),
                _calls("finish", verdict="pass"),
            ],
            timeout=10,
        )
    finally:
        run.close()
    assert report.outcome == "failed" and report.verdict == "fail" and not report.ok
    assert report.stopped_at is not None and report.stopped_at.startswith(
        "expect_action(name='ghost'"
    )
    assert not any(e.kind == "input_written" for e in report.timeline)


def test_a_wait_that_times_out_fails_the_scripted_run(
    sut_factory: Callable[..., Wica],
):
    sut = sut_factory([{"text": ""}])
    sut.start()
    run = TestRun(sut)
    try:
        report = run_script(
            run,
            [
                _calls("set_prompt", value="hi"),
                _calls("wait_for", condition={"running": "add"}, within=0.3),
                _calls("finish", verdict="pass"),
            ],
            timeout=10,
        )
    finally:
        run.close()
    assert report.outcome == "failed" and not report.ok


def test_tester_commands_match_what_the_scripted_tester_registers(
    sut_factory: Callable[..., Wica],
):
    sut = sut_factory([{"text": ""}])
    run = TestRun(sut)
    tester = build_tester(run, [])
    try:
        registered = {
            name
            for name in agent_of(tester).commands
            if name != "cancel_command" and not name.startswith("set_")
        }
        assert registered == TESTER_COMMANDS
        assert "expect_private_text" in registered and "expect_text" not in registered
        assert (
            agent_of(tester).output_command_name is None
        )  # all the tester's text is private
        assert "set_prompt" in agent_of(tester).commands  # the one open-ended family
    finally:
        tester.close()
        run.close()


def test_missing_finish_times_out_with_a_failed_finding(
    sut_factory: Callable[..., Wica],
):
    sut = sut_factory(ADD_THEN_TEXT)
    sut.start()
    run = TestRun(sut)
    try:
        report = run_script(
            run, [_calls("set_prompt", value="Add 2 and 2.")], timeout=1.0
        )
    finally:
        run.close()
    assert report.verdict is None
    assert not report.findings[-1].ok and "finish" in report.findings[-1].detail
    assert not report.ok


def test_a_spent_script_ends_on_noop_and_wakes_nothing(
    sut_factory: Callable[..., Wica],
):
    """Past its last step the fake answers `<noop/>`: the step `set_prompt`'s completion wakes
    declines, issues nothing and wakes nothing, so the chain ends there."""
    sut = sut_factory(ADD_THEN_TEXT)
    sut.start()
    run = TestRun(sut)
    tester = build_tester(run, [_calls("set_prompt", value="Add 2 and 2.")])
    reactions: list[ReactionTrace] = []
    issued: list[str] = []
    tester.on_agent_reaction_ended.subscribe(reactions.append)
    tester.on_agent_command.subscribe(lambda c: issued.append(c.name))
    tester.start()
    try:
        tester.world.update("scenario", "no finish")
        wait_until(lambda: len(reactions) == 2)
        time.sleep(0.3)
        assert len(reactions) == 2  # the chain ended: nothing woke a third step
        assert [r.noop for r in reactions] == [False, True]
        assert reactions[1].outcome == "ok" and reactions[1].command_call_ids == ()
        assert issued == ["set_prompt"]  # no `noop` Command exists to issue
        assert not run.finished.is_set()
        model = agent_of(tester).model
        assert isinstance(model, FakeChatModel) and len(model.calls) == 2
    finally:
        tester.close()
        run.close()


def test_mirror_entries_follow_the_sut(sut_factory: Callable[..., Wica]):
    sut = sut_factory(ADD_THEN_TEXT)
    sut.start()
    run = TestRun(sut)
    tester = build_tester(
        run,
        [
            _calls("set_prompt", value="Add 2 and 2."),
            _calls("expect_private_text", contains="sum"),
            _calls("finish", verdict="pass"),
        ],
    )
    tester.start()
    try:
        tester.world.update("scenario", "mirror")
        assert run.finished.wait(10)
        wait_until(lambda: "complete" in str(tester.world.get("sut:action")))
        action = tester.world.get("sut:action")
        assert "add" in action and "complete" in action
        assert tester.world.get("sut:reasoning") == "The sum is 4."
        assert tester.world.get("sut:output") is None  # the SUT has no output Command
    finally:
        tester.close()
        run.close()


def test_the_output_mirror_holds_what_the_sut_said_not_what_it_thought(
    sut_factory: Callable[..., Wica],
):
    sut = sut_factory(
        [{"text": 'They greeted me. <say emotion="happy">Hello there.</say>'}],
        commands=(),
    )
    sut.set_output_command(Voice().say)
    sut.start()
    run = TestRun(sut)
    tester = build_tester(
        run,
        [
            _calls("set_prompt", value="Hi!"),
            _calls("expect_output", contains="Hello"),
            _calls("wait_for", condition="idle", within=5),
            _calls("finish", verdict="pass"),
        ],
    )
    tester.start()
    try:
        tester.world.update("scenario", "mirror")
        assert run.finished.wait(10)
        wait_until(lambda: tester.world.get("sut:output") is not None)
        heard = tester.world.get("sut:output")
        assert "Hello there." in heard and "happy" in heard and "greeted" not in heard
        assert tester.world.get("sut:reasoning") == "They greeted me."
        wait_until(lambda: "complete" in str(tester.world.get("sut:action")))
    finally:
        tester.close()
        run.close()
    assert run.report().ok, run.report().findings
