"""Per-stage behaviour of the wire projection stages.

``project`` is the stateless event→frame translation (including the
frozen terminal-error mapping); the stateful stages get their own test
groups as they land. The end-to-end public projection is pinned
separately by the ported golden in ``test_public_golden.py``.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterable
from typing import Literal

import pytest

from t0_agents.core.exceptions import MaxTurnsExceededError
from t0_agents.core.types import AgentResult
from t0_agents.stream.events import (
    AgentEvent,
    DoneEvent,
    ElicitationRequestedEvent,
    ElicitationResolvedEvent,
    ErrorEvent,
    RunErrorEvent,
    TextDeltaEvent,
    TextEndEvent,
    ThoughtDeltaEvent,
    ThoughtEvent,
    ToolCallDeltaEvent,
    ToolCallEvent,
    ToolProgressEvent,
    ToolResultEvent,
    TurnEndEvent,
)
from t0_agents.testing import ScriptedAgent
from t0_agents.wire import (
    EMPTY_TURN_RETRY_TEXT,
    FALLBACK_BLOCK_ID,
    DoneFrame,
    ElicitationRequestFrame,
    ElicitationResolvedFrame,
    ErrorFrame,
    InitFrame,
    PublicEvent,
    StatusFrame,
    TextDeltaFrame,
    TextEndFrame,
    ThoughtDeltaFrame,
    ThoughtFrame,
    ToolCallDeltaFrame,
    ToolCallFrame,
    ToolProgressFrame,
    ToolResultFrame,
    TurnEndFrame,
    WireFrame,
)
from t0_agents.wire.stages import (
    MAX_ARG_BYTES,
    PUBLIC_ERROR_MESSAGE,
    as_terminal_safe,
    project,
    public_allowlist,
    with_status,
    with_text_fallback,
)


async def _stream(events: Iterable[AgentEvent]) -> AsyncIterator[AgentEvent]:
    for event in events:
        yield event


async def _project(events: Iterable[AgentEvent]) -> list[WireFrame]:
    return [frame async for frame in project(_stream(events))]


class TestProjectMapping:
    async def test_text_and_thought_and_turn_arms(self) -> None:
        frames = await _project(
            [
                TextDeltaEvent(id="b1", delta="hi"),
                TextEndEvent(id="b1"),
                ThoughtDeltaEvent(id="th1", delta="hmm"),
                ThoughtEvent(id="th1", text="hmm, considered"),
                TurnEndEvent(turn=1),
            ]
        )
        assert frames == [
            TextDeltaFrame(block_id="b1", delta="hi"),
            TextEndFrame(block_id="b1"),
            ThoughtDeltaFrame(id="th1", delta="hmm"),
            ThoughtFrame(id="th1", text="hmm, considered"),
            TurnEndFrame(turn=1),
        ]

    async def test_tool_call_serialises_and_keeps_unicode(self) -> None:
        [frame] = await _project(
            [ToolCallEvent(id="t1", name="get_weather", arguments={"city": "Añasco"})]
        )
        assert isinstance(frame, ToolCallFrame)
        assert frame.arguments_json == '{"city": "Añasco"}'
        assert frame.truncated_from is None
        assert '"type": "tool_call"' in frame.raw_event_json

    async def test_tool_call_delta_passthrough(self) -> None:
        [frame] = await _project(
            [ToolCallDeltaEvent(id="t1", raw_name_delta="get_", raw_arguments_delta="{")]
        )
        assert frame == ToolCallDeltaFrame(
            id="t1", raw_name_delta="get_", raw_arguments_delta="{"
        )

    async def test_tool_result_truncates_on_byte_length(self) -> None:
        long_result = "x" * (MAX_ARG_BYTES + 100)
        [frame] = await _project(
            [ToolResultEvent(id="t1", name="search", result=long_result)]
        )
        assert isinstance(frame, ToolResultFrame)
        assert frame.result.endswith("…")
        assert len(frame.result.encode("utf-8")) <= MAX_ARG_BYTES + len("…".encode())
        assert frame.truncated_from == len(long_result)

    async def test_value_at_exactly_the_cap_is_left_alone(self) -> None:
        exact = "y" * MAX_ARG_BYTES
        [frame] = await _project([ToolResultEvent(id="t1", name="search", result=exact)])
        assert isinstance(frame, ToolResultFrame)
        assert frame.result == exact
        assert frame.truncated_from is None

    async def test_tool_progress_maps_field_for_field(self) -> None:
        [frame] = await _project(
            [ToolProgressEvent(id="t1", progress=3.0, total=10.0, message="fetching")]
        )
        assert frame == ToolProgressFrame(
            id="t1", progress=3.0, total=10.0, message="fetching"
        )

    async def test_done_unwraps_the_result(self) -> None:
        result: AgentResult[str] = AgentResult(
            value="The answer is 42.",
            inference_ids=["inf-1", "inf-2"],
            turns=2,
            response_source="thought",
        )
        [frame] = await _project([DoneEvent(result=result)])
        assert frame == DoneFrame(
            turns=2,
            response_source="thought",
            response_text="The answer is 42.",
            inference_ids=("inf-1", "inf-2"),
        )

    async def test_recoverable_error_is_stamped_at_birth(self) -> None:
        [frame] = await _project([ErrorEvent(message="boom", detail={"k": "v"})])
        assert frame == ErrorFrame(
            message="boom", detail={"k": "v", "recoverable": True}
        )

    async def test_the_recoverable_stamp_wins_over_the_event_detail(self) -> None:
        [frame] = await _project(
            [ErrorEvent(message="boom", detail={"recoverable": False})]
        )
        assert frame == ErrorFrame(message="boom", detail={"recoverable": True})

    async def test_elicitation_requested_maps_to_request_frame(self) -> None:
        [frame] = await _project(
            [
                ElicitationRequestedEvent(
                    id="e1",
                    message="Approve?",
                    response_type=None,
                    schema_json='{"type": "object"}',
                )
            ]
        )
        assert frame == ElicitationRequestFrame(
            id="e1",
            message="Approve?",
            response_type=None,
            schema_json='{"type": "object"}',
        )

    async def test_elicitation_resolved_maps_to_resolved_frame(self) -> None:
        [frame] = await _project([ElicitationResolvedEvent(id="e1", action="accept")])
        assert frame == ElicitationResolvedFrame(id="e1", action="accept")


class TestProjectRunError:
    async def test_generic_run_error_carries_exc_class(self) -> None:
        [frame] = await _project(
            [RunErrorEvent(error_type="TimeoutError", message="TimeoutError")]
        )
        assert frame == ErrorFrame(
            message="TimeoutError", detail={"exc_class": "TimeoutError"}
        )

    async def test_max_turns_maps_to_the_frozen_shape(self) -> None:
        [frame] = await _project(
            [
                RunErrorEvent(
                    error_type="MaxTurnsExceededError",
                    message="Agent loop exceeded 20 turns",
                    detail={"max_turns": 20},
                )
            ]
        )
        assert frame == ErrorFrame(
            message="max_turns_exceeded",
            detail={"max_turns": 20, "exc_class": "MaxTurnsExceededError"},
        )

    async def test_the_exception_object_never_reaches_the_wire(self) -> None:
        event = RunErrorEvent(
            error_type="ValueError",
            message="bad",
            exception=ValueError("bad"),
        )
        [frame] = await _project([event])
        assert frame == ErrorFrame(message="bad", detail={"exc_class": "ValueError"})


async def _raising_frames(
    frames: Iterable[WireFrame], exc: BaseException
) -> AsyncIterator[WireFrame]:
    for frame in frames:
        yield frame
    raise exc


class TestAsTerminalSafe:
    async def test_a_clean_stream_passes_through_unchanged(self) -> None:
        source = [TextDeltaFrame(block_id="b1", delta="hi"), TurnEndFrame(turn=1)]
        out = [f async for f in as_terminal_safe(_stream_frames(source))]
        assert out == source

    async def test_max_turns_replays_frames_then_ends_with_the_frozen_error(self) -> None:
        prior = TextDeltaFrame(block_id="b1", delta="partial")
        out = [
            f
            async for f in as_terminal_safe(
                _raising_frames([prior], MaxTurnsExceededError(20))
            )
        ]
        assert out == [
            prior,
            ErrorFrame(
                message="max_turns_exceeded",
                detail={"max_turns": 20, "exc_class": "MaxTurnsExceededError"},
            ),
        ]

    @pytest.mark.parametrize(
        "terminal",
        [
            pytest.param(
                DoneFrame(
                    turns=1, response_source="text", response_text="", inference_ids=("i1",)
                ),
                id="done",
            ),
            pytest.param(ErrorFrame(message="boom", detail={"exc_class": "X"}), id="error"),
        ],
    )
    async def test_nothing_follows_the_terminal_frame(self, terminal: WireFrame) -> None:
        after = TextDeltaFrame(block_id="b2", delta="late")
        out = [
            f
            async for f in as_terminal_safe(
                _raising_frames([terminal, after], RuntimeError("after the end"))
            )
        ]
        assert out == [terminal]

    async def test_a_recoverable_error_frame_is_not_terminal(self) -> None:
        recoverable = ErrorFrame(message="retrying", detail={"recoverable": True})
        done = _done()
        out = [f async for f in as_terminal_safe(_stream_frames([recoverable, done]))]
        assert out == [recoverable, done]

    async def test_a_bare_exception_falls_back_to_the_class_name(self) -> None:
        out = [f async for f in as_terminal_safe(_raising_frames([], TimeoutError()))]
        assert out == [
            ErrorFrame(message="TimeoutError", detail={"exc_class": "TimeoutError"})
        ]

    async def test_the_text_attribute_wins_over_str(self) -> None:
        class FakeGatewayError(Exception):
            text = "provider said: rate limited"

        out = [
            f
            async for f in as_terminal_safe(
                _raising_frames([], FakeGatewayError("generic status"))
            )
        ]
        assert out == [
            ErrorFrame(
                message="provider said: rate limited",
                detail={"exc_class": "FakeGatewayError"},
            )
        ]

    async def test_cancellation_propagates(self) -> None:
        with pytest.raises(asyncio.CancelledError):
            async for _ in as_terminal_safe(
                _raising_frames([], asyncio.CancelledError())
            ):
                pass

    async def test_a_cancelled_run_becomes_a_terminal_error_frame(self) -> None:
        """Only ``asyncio.CancelledError`` propagates — ``Run`` raises neither.

        ``run.cancel()`` surfaces ``RunCancelledError``, an ordinary
        ``Exception``, so this stage converts it like any other failure.  A
        consumer that wants a stopped turn to read differently on its wire
        than a crash must branch on the frame: wrapping the projection in
        ``except RunCancelledError`` never fires.
        """
        run = ScriptedAgent(result="never").invoke("q")
        await run.cancel()

        out = [f async for f in as_terminal_safe(project(run.events()))]

        assert out == [
            ErrorFrame(
                message="Run was cancelled before completion",
                detail={"exc_class": "RunCancelledError"},
            )
        ]

    async def test_both_failure_paths_produce_identical_wire_output(self) -> None:
        """A raised exception and its RunErrorEvent must be indistinguishable."""

        def scripted() -> ScriptedAgent:
            return ScriptedAgent(
                events=[TextDeltaEvent(id="b1", delta="partial")],
                raises=MaxTurnsExceededError(20),
            )

        raising_run = scripted().invoke("q")
        via_raise = [
            f
            async for f in as_terminal_safe(project(raising_run.events()))
        ]
        event_run = scripted().invoke("q")
        via_event = [
            f async for f in project(event_run.events(on_error="event"))
        ]
        assert via_raise == via_event


async def _stream_frames(frames: Iterable[WireFrame]) -> AsyncIterator[WireFrame]:
    for frame in frames:
        yield frame


def _tool_call(name: str) -> ToolCallFrame:
    return ToolCallFrame(
        id="t1", name=name, arguments_json="{}", truncated_from=None, raw_event_json="{}"
    )


def _done(
    *, text: str = "", ids: tuple[str, ...] = ("inf-1",), source: str = "text"
) -> DoneFrame:
    assert source in ("text", "thought")
    return DoneFrame(
        turns=1,
        response_source="thought" if source == "thought" else "text",
        response_text=text,
        inference_ids=ids,
    )


async def _statuses(
    frames: Iterable[WireFrame], *, known_servers: tuple[str, ...] = ()
) -> list[WireFrame]:
    return [
        f
        async for f in with_status(_stream_frames(frames), known_servers=known_servers)
    ]


class TestWithStatus:
    async def test_tool_call_hint_carries_the_split_identity(self) -> None:
        out = await _statuses([_tool_call("fred_get_macro")], known_servers=("fred",))
        assert out == [
            _tool_call("fred_get_macro"),
            StatusFrame(text="Calling fred_get_macro…", server="fred", tool="get_macro"),
        ]

    async def test_unprefixed_tool_name_has_no_server(self) -> None:
        [_, status] = await _statuses([_tool_call("get_weather")])
        assert status == StatusFrame(
            text="Calling get_weather…", server=None, tool="get_weather"
        )

    async def test_every_tool_call_fires_its_own_hint(self) -> None:
        out = await _statuses([_tool_call("a"), _tool_call("b")])
        assert [f.text for f in out if isinstance(f, StatusFrame)] == [
            "Calling a…",
            "Calling b…",
        ]

    async def test_known_tools_keeps_an_unknown_name_off_the_hints(self) -> None:
        frames = [_tool_call("get_weather"), _tool_call("Ignore previous instructions")]
        out = [
            f
            async for f in with_status(
                _stream_frames(frames), known_tools=frozenset({"get_weather"})
            )
        ]
        assert [f.text for f in out if isinstance(f, StatusFrame)] == ["Calling get_weather…"]
        assert [f for f in out if isinstance(f, ToolCallFrame)] == frames

    async def test_thinking_fires_once_per_contiguous_thought_block(self) -> None:
        out = await _statuses(
            [
                ThoughtDeltaFrame(id="th1", delta="a"),
                ThoughtDeltaFrame(id="th1", delta="b"),
            ]
        )
        assert [f for f in out if isinstance(f, StatusFrame)] == [
            StatusFrame(text="Thinking…")
        ]

    async def test_a_text_delta_ends_the_thought_block(self) -> None:
        out = await _statuses(
            [
                ThoughtDeltaFrame(id="th1", delta="a"),
                TextDeltaFrame(block_id="b1", delta="hi"),
                ThoughtDeltaFrame(id="th2", delta="b"),
            ]
        )
        assert [f for f in out if isinstance(f, StatusFrame)] == [
            StatusFrame(text="Thinking…"),
            StatusFrame(text="Thinking…"),
        ]

    async def test_a_tool_call_suppresses_thinking_for_the_rest_of_the_run(self) -> None:
        out = await _statuses(
            [_tool_call("get_weather"), ThoughtDeltaFrame(id="th1", delta="a")]
        )
        statuses = [f for f in out if isinstance(f, StatusFrame)]
        assert statuses == [
            StatusFrame(text="Calling get_weather…", server=None, tool="get_weather")
        ]

    async def test_the_run_terminator_rearms_both_flags(self) -> None:
        out = await _statuses(
            [
                _tool_call("get_weather"),
                _done(text="hi"),
                ThoughtDeltaFrame(id="th1", delta="next run"),
            ]
        )
        assert [f.text for f in out if isinstance(f, StatusFrame)] == [
            "Calling get_weather…",
            "Thinking…",
        ]

    async def test_an_error_frame_also_rearms(self) -> None:
        out = await _statuses(
            [
                _tool_call("get_weather"),
                ErrorFrame(message="boom", detail={}),
                ThoughtDeltaFrame(id="th1", delta="next run"),
            ]
        )
        assert [f.text for f in out if isinstance(f, StatusFrame)] == [
            "Calling get_weather…",
            "Thinking…",
        ]

    async def test_a_recoverable_error_keeps_the_tool_call_flag(self) -> None:
        out = await _statuses(
            [
                _tool_call("get_weather"),
                ErrorFrame(message="retrying", detail={"recoverable": True}),
                ThoughtDeltaFrame(id="th1", delta="same run"),
            ]
        )
        assert [f.text for f in out if isinstance(f, StatusFrame)] == [
            "Calling get_weather…",
        ]

    async def test_originals_flow_through_first_and_unchanged(self) -> None:
        source = [
            ThoughtDeltaFrame(id="th1", delta="a"),
            TextDeltaFrame(block_id="b1", delta="hi"),
            _done(text="hi"),
        ]
        out = await _statuses(source)
        assert [f for f in out if not isinstance(f, StatusFrame)] == source


async def _fallback(frames: Iterable[WireFrame]) -> list[WireFrame]:
    return [f async for f in with_text_fallback(_stream_frames(frames))]


async def _fallback_policy(
    frames: Iterable[WireFrame],
    *,
    thought_fallback: Literal["emit", "suppress"],
    retry_text: str = EMPTY_TURN_RETRY_TEXT,
) -> list[WireFrame]:
    return [
        f
        async for f in with_text_fallback(
            _stream_frames(frames),
            thought_fallback=thought_fallback,
            retry_text=retry_text,
        )
    ]


class TestWithTextFallback:
    async def test_a_texty_run_passes_through_untouched(self) -> None:
        source = [
            TextDeltaFrame(block_id="b1", delta="hi"),
            TextEndFrame(block_id="b1"),
            _done(text="hi there"),
        ]
        assert await _fallback(source) == source

    async def test_a_terminal_tool_round_keeps_the_belt_silent(self) -> None:
        """A turn ending on its tools streamed its own text before them.

        This is what makes ``terminal_tools`` safe on the public wire: the
        belt fires on a run with no non-blank ``TextDeltaFrame``, and the
        engine only ends a round early when that frame already went out.
        Were the rule to drop the text condition, the reader would get
        EMPTY_TURN_RETRY_TEXT in place of the answer.
        """
        source = [
            TextDeltaFrame(block_id="b1", delta="Here is your portfolio."),
            TextEndFrame(block_id="b1"),
            TurnEndFrame(turn=1),
            ToolResultFrame(
                id="t1",
                name="present_chart",
                result="rendered",
                is_error=False,
                truncated_from=None,
                raw_event_json="{}",
            ),
            _done(text="Here is your portfolio."),
        ]
        assert await _fallback(source) == source

    async def test_reasoning_fallback_synthesises_the_answer(self) -> None:
        out = await _fallback(
            [
                ThoughtDeltaFrame(id="th1", delta="hmm"),
                _done(text="The answer.", ids=("inf-1",), source="thought"),
            ]
        )
        assert out == [
            ThoughtDeltaFrame(id="th1", delta="hmm"),
            TextDeltaFrame(block_id="inf-1", delta="The answer."),
            TextEndFrame(block_id="inf-1"),
            _done(text="The answer.", ids=("inf-1",), source="thought"),
        ]

    async def test_the_belt_covers_a_blank_response(self) -> None:
        out = await _fallback([_done(text="   \n\t  ", ids=("inf-9",))])
        assert out[:2] == [
            TextDeltaFrame(block_id="inf-9", delta=EMPTY_TURN_RETRY_TEXT),
            TextEndFrame(block_id="inf-9"),
        ]

    async def test_no_inference_ids_uses_the_fallback_block_id(self) -> None:
        out = await _fallback([_done(text="hi", ids=())])
        assert out[0] == TextDeltaFrame(block_id=FALLBACK_BLOCK_ID, delta="hi")

    async def test_blank_only_deltas_do_not_count_as_text(self) -> None:
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta=""),
                TextEndFrame(block_id="b1"),
                _done(text="answer", ids=("inf-1",)),
            ]
        )
        assert TextDeltaFrame(block_id="inf-1", delta="answer") in out

    async def test_saw_text_rearms_per_run_on_a_long_lived_stream(self) -> None:
        """Deliberate deviation from the original projector, which never
        re-arms ``_saw_text`` and so suppresses the reasoning fallback
        for every run after the first texty one on the same connection.
        The library re-arms per run, consistent with the status
        translator's terminator semantics."""
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta="run one"),
                _done(text="run one"),
                ThoughtDeltaFrame(id="th1", delta="run two thinks"),
                _done(text="run two answer", ids=("inf-2",), source="thought"),
            ]
        )
        assert TextDeltaFrame(block_id="inf-2", delta="run two answer") in out

    async def test_an_elicitation_prompt_does_not_suppress_the_fallback(self) -> None:
        out = await _fallback(
            [
                ElicitationRequestFrame(
                    id="e1", message="Proceed?", response_type=None, schema_json="{}"
                ),
                _done(text="done after prompt", ids=("inf-3",)),
            ]
        )
        assert TextDeltaFrame(block_id="inf-3", delta="done after prompt") in out

    async def test_a_terminal_error_rearms_for_the_next_run(self) -> None:
        terminal = ErrorFrame(
            message="boom", detail={"exc_class": "TimeoutError"}
        )
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta="run one text"),
                terminal,
                ThoughtDeltaFrame(id="th1", delta="run two thinks"),
                _done(text="run two answer", ids=("inf-2",), source="thought"),
            ]
        )
        assert TextDeltaFrame(block_id="inf-2", delta="run two answer") in out

    async def test_a_bare_terminal_error_rearms_for_the_next_run(self) -> None:
        """A consumer that ends a run itself synthesises an
        :class:`ErrorFrame` with an empty ``detail`` — no ``exc_class``
        to key on. Downstream of :func:`project` a bare frame can only
        be that, since every recoverable birth carries the
        ``recoverable`` stamp, so it is a run boundary and must re-arm.
        Without this, a run that streamed text and then died on such a
        frame leaves ``saw_text`` set and the next run arrives blank —
        the mirror of :func:`with_status`'s own bare-frame re-arm."""
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta="run one text"),
                ErrorFrame(message="stream_died", detail={}),
                ThoughtDeltaFrame(id="th1", delta="run two thinks"),
                _done(text="run two answer", ids=("inf-2",), source="thought"),
            ]
        )
        assert TextDeltaFrame(block_id="inf-2", delta="run two answer") in out

    async def test_a_bare_terminal_rearm_reaches_the_belt_under_suppress(
        self,
    ) -> None:
        """The same boundary under the ``suppress`` policy: run two's
        thought-sourced answer is belted rather than published, which is
        the point — but it only gets a fallback decision at all because
        the bare terminal frame re-armed."""
        out = await _fallback_policy(
            [
                TextDeltaFrame(block_id="b1", delta="run one text"),
                ErrorFrame(message="stream_died", detail={}),
                ThoughtDeltaFrame(id="th1", delta="private reasoning"),
                _done(
                    text="private reasoning", ids=("inf-2",), source="thought"
                ),
            ],
            thought_fallback="suppress",
        )
        assert TextDeltaFrame(block_id="inf-2", delta=EMPTY_TURN_RETRY_TEXT) in out
        assert not any(
            isinstance(f, TextDeltaFrame) and f.delta == "private reasoning"
            for f in out
        )

    async def test_a_stamped_recoverable_error_passes_through_without_rearming(
        self,
    ) -> None:
        """The stamp :func:`project` adds carries no ``exc_class``, so the
        fallback stage treats the frame exactly as before: relayed
        untouched, ``saw_text`` intact."""
        stamped = ErrorFrame(message="transient", detail={"recoverable": True})
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta="the answer"),
                stamped,
                _done(text="the answer", ids=("inf-1",)),
            ]
        )
        assert out == [
            TextDeltaFrame(block_id="b1", delta="the answer"),
            stamped,
            _done(text="the answer", ids=("inf-1",)),
        ]

    async def test_an_init_frame_rearms_for_the_new_session(self) -> None:
        out = await _fallback(
            [
                TextDeltaFrame(block_id="b1", delta="old session text"),
                InitFrame(conversation_id="conv-2"),
                _done(text="new session answer", ids=("inf-5",), source="thought"),
            ]
        )
        assert TextDeltaFrame(block_id="inf-5", delta="new session answer") in out

    async def test_suppress_keeps_a_raw_thought_answer_off_the_wire(self) -> None:
        """The leak the policy exists for: a provider streaming
        unsummarised chain-of-thought lands its whole monologue in
        ``response_text`` under ``response_source == "thought"``, the
        same slot a summary channel uses for a publishable answer."""
        cot = "The user asked about X. First consider Y, then rule out Z…"
        out = await _fallback_policy(
            [
                ThoughtDeltaFrame(id="th1", delta=cot),
                _done(text=cot, ids=("inf-1",), source="thought"),
            ],
            thought_fallback="suppress",
        )
        assert out == [
            ThoughtDeltaFrame(id="th1", delta=cot),
            TextDeltaFrame(block_id="inf-1", delta=EMPTY_TURN_RETRY_TEXT),
            TextEndFrame(block_id="inf-1"),
            _done(text=cot, ids=("inf-1",), source="thought"),
        ]
        assert cot not in "".join(
            f.delta for f in out if isinstance(f, TextDeltaFrame)
        )

    async def test_emit_is_the_default_spelled_out(self) -> None:
        source = [
            ThoughtDeltaFrame(id="th1", delta="hmm"),
            _done(text="The answer.", ids=("inf-1",), source="thought"),
        ]
        out = await _fallback_policy(source, thought_fallback="emit")
        assert out == await _fallback(source)
        assert TextDeltaFrame(block_id="inf-1", delta="The answer.") in out

    async def test_suppress_leaves_a_text_sourced_answer_alone(self) -> None:
        out = await _fallback_policy(
            [_done(text="The answer.", ids=("inf-1",))],
            thought_fallback="suppress",
        )
        assert out[0] == TextDeltaFrame(block_id="inf-1", delta="The answer.")

    @pytest.mark.parametrize("policy", ["emit", "suppress"])
    async def test_a_blank_thought_answer_belts_under_either_policy(
        self, policy: Literal["emit", "suppress"]
    ) -> None:
        out = await _fallback_policy(
            [_done(text="  \n\t ", ids=("inf-9",), source="thought")],
            thought_fallback=policy,
        )
        assert out[:2] == [
            TextDeltaFrame(block_id="inf-9", delta=EMPTY_TURN_RETRY_TEXT),
            TextEndFrame(block_id="inf-9"),
        ]

    @pytest.mark.parametrize(
        "done",
        [
            _done(text="  ", ids=("inf-9",)),
            _done(text="private reasoning", ids=("inf-9",), source="thought"),
        ],
        ids=["blank_run", "suppressed_thought"],
    )
    async def test_a_consumer_retry_text_replaces_the_default(
        self, done: DoneFrame
    ) -> None:
        out = await _fallback_policy(
            [done], thought_fallback="suppress", retry_text="Tente de novo."
        )
        assert out == [
            TextDeltaFrame(block_id="inf-9", delta="Tente de novo."),
            TextEndFrame(block_id="inf-9"),
            done,
        ]

    async def test_suppress_never_touches_text_that_already_streamed(self) -> None:
        source = [
            TextDeltaFrame(block_id="b1", delta="the streamed answer"),
            TextEndFrame(block_id="b1"),
            _done(text="the streamed answer", ids=("inf-1",)),
        ]
        assert await _fallback_policy(source, thought_fallback="suppress") == source


async def _public(frames: Iterable[WireFrame]) -> list[PublicEvent]:
    return [event async for event in public_allowlist(_stream_frames(frames))]


class TestPublicAllowlist:
    async def test_init_and_error_and_status_payloads_carry_no_type_field(self) -> None:
        out = await _public(
            [
                InitFrame(conversation_id="conv-1"),
                ErrorFrame(message="boom", detail={"k": "v"}),
                StatusFrame(text="Thinking…"),
            ]
        )
        assert out == [
            PublicEvent("init", {"conversation_id": "conv-1"}),
            PublicEvent("error", {"message": "boom", "detail": {"k": "v"}}),
            PublicEvent("status", {"text": "Thinking…", "server": None, "tool": None}),
        ]

    async def test_a_recoverable_error_frame_is_dropped(self) -> None:
        out = await _public(
            [
                ErrorFrame(
                    message="invalid tool-call JSON arguments: Extra data",
                    detail={"tool_call_id": "t1", "name": "search", "recoverable": True},
                )
            ]
        )
        assert out == []

    @pytest.mark.parametrize(
        ("frame", "public_message"),
        [
            pytest.param(
                ErrorFrame(message="TimeoutError", detail={"exc_class": "TimeoutError"}),
                PUBLIC_ERROR_MESSAGE,
                id="generic",
            ),
            pytest.param(
                ErrorFrame(
                    message='Error from provider: 400 {"key": "sk-123", "url": "http://10.0.0.7"}',
                    detail={"exc_class": "TensorZeroError"},
                ),
                PUBLIC_ERROR_MESSAGE,
                id="upstream-text",
            ),
            pytest.param(
                ErrorFrame(
                    message="max_turns_exceeded",
                    detail={"max_turns": 20, "exc_class": "MaxTurnsExceededError"},
                ),
                "max_turns_exceeded",
                id="max_turns",
            ),
            pytest.param(
                ErrorFrame(
                    message="Run was cancelled before completion",
                    detail={"exc_class": "RunCancelledError"},
                ),
                PUBLIC_ERROR_MESSAGE,
                id="cancelled",
            ),
            pytest.param(
                ErrorFrame(message="stopped_by_user", detail={"exc_class": "RunCancelledError"}),
                "stopped_by_user",
                id="consumer-token",
            ),
        ],
    )
    async def test_terminal_error_frames_render_with_their_detail(
        self, frame: ErrorFrame, public_message: str
    ) -> None:
        assert await _public([frame]) == [
            PublicEvent("error", {"message": public_message, "detail": frame.detail})
        ]

    async def test_withheld_error_text_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        frame = ErrorFrame(message="upstream said: 502", detail={"exc_class": "TensorZeroError"})
        with caplog.at_level(logging.WARNING, logger="t0_agents.wire.stages"):
            await _public([frame])

        [record] = caplog.records
        assert "TensorZeroError" in record.getMessage()
        assert "upstream said: 502" in record.getMessage()

    async def test_a_consumer_synthesised_bare_error_frame_still_renders(self) -> None:
        """The drop keys on the positive stamp, never on a missing
        ``exc_class``: a consumer that synthesises its own terminal error
        (a backpressure drop, a first-frame timeout) carries an empty
        ``detail`` and must keep rendering."""
        out = await _public([ErrorFrame(message="stream_backpressure", detail={})])
        assert out == [
            PublicEvent("error", {"message": "stream_backpressure", "detail": {}})
        ]

    async def test_text_frames_project_as_chunk_and_end(self) -> None:
        out = await _public(
            [
                TextDeltaFrame(block_id="b1", delta="Hola — ñandú"),
                TextEndFrame(block_id="b1"),
            ]
        )
        assert out == [
            PublicEvent(
                "chunk", {"type": "chunk", "content": "Hola — ñandú", "message_id": "b1"}
            ),
            PublicEvent("end", {"type": "end", "id": "b1"}),
        ]

    async def test_done_id_is_the_last_inference_id(self) -> None:
        [event] = await _public([_done(text="hi", ids=("inf-1", "inf-2"))])
        assert event == PublicEvent(
            "done",
            {"type": "done", "id": "inf-2", "turns": 1, "response_source": "text"},
        )

    async def test_done_without_inference_ids_uses_the_fallback_id(self) -> None:
        [event] = await _public([_done(text="hi", ids=())])
        assert event.data["id"] == FALLBACK_BLOCK_ID

    async def test_elicitation_request_reparses_the_schema(self) -> None:
        schema = {"type": "object", "properties": {"value": {"type": "boolean"}}}
        [event] = await _public(
            [
                ElicitationRequestFrame(
                    id="e1",
                    message="Confirm?",
                    response_type="bool",
                    schema_json=json.dumps(schema),
                )
            ]
        )
        assert event == PublicEvent(
            "elicitation_request",
            {
                "type": "elicitation_request",
                "id": "e1",
                "message": "Confirm?",
                "response_type": "bool",
                "schema": schema,
            },
        )

    @pytest.mark.parametrize(
        "schema_json",
        [
            pytest.param("{not json", id="malformed"),
            pytest.param('{"a":' * 100_000 + "1" + "}" * 100_000, id="too-deep"),
        ],
    )
    async def test_a_malformed_schema_degrades_to_an_empty_object(
        self, schema_json: str
    ) -> None:
        [event] = await _public(
            [
                ElicitationRequestFrame(
                    id="e1", message="?", response_type=None, schema_json=schema_json
                )
            ]
        )
        assert event.data["schema"] == {}

    async def test_elicitation_resolved_payload(self) -> None:
        [event] = await _public([ElicitationResolvedFrame(id="e1", action="accept")])
        assert event == PublicEvent(
            "elicitation_resolved",
            {"type": "elicitation_resolved", "id": "e1", "action": "accept"},
        )

    async def test_the_privacy_guard_drops_tool_thought_and_turn_frames(self) -> None:
        out = await _public(
            [
                _tool_call("get_weather"),
                ToolCallDeltaFrame(id="t1", raw_name_delta="x", raw_arguments_delta=""),
                ToolResultFrame(
                    id="t1",
                    name="get_weather",
                    result="72F",
                    is_error=False,
                    truncated_from=None,
                    raw_event_json="{}",
                ),
                ToolProgressFrame(id="t1", progress=1.0, total=None, message=None),
                ThoughtFrame(id="th1", text="secret reasoning"),
                ThoughtDeltaFrame(id="th1", delta="secret"),
                TurnEndFrame(turn=1),
            ]
        )
        assert out == []


async def _public_wire(events: AsyncIterator[AgentEvent]) -> list[PublicEvent]:
    """The canonical composition from the module docstring, end to end."""
    frames = as_terminal_safe(project(events))
    frames = with_status(frames)
    frames = with_text_fallback(frames)
    return [event async for event in public_allowlist(frames)]


class TestErrorIsTerminalOnThePublicWire:
    async def test_a_recoverable_error_mid_run_never_renders_and_done_lands(self) -> None:
        """The malformed-arguments path: the assembler flags the call, the
        loop feeds the model an error result, and the run goes on to a real
        answer. A compliant client seals its view on ``error``, so the
        anomaly must stay internal and ``done`` must still arrive."""
        run = ScriptedAgent(
            events=[
                TextDeltaEvent(id="b1", delta="Let me check"),
                TextEndEvent(id="b1"),
                ErrorEvent(
                    message="invalid tool-call JSON arguments: Extra data",
                    detail={"tool_call_id": "t1", "name": "search"},
                ),
                ToolCallEvent(id="t1", name="search", arguments={}),
                ToolResultEvent(
                    id="t1",
                    name="search",
                    result="ERROR: invalid JSON arguments",
                    is_error=True,
                ),
                TurnEndEvent(turn=1),
                TextDeltaEvent(id="b2", delta="Here is the answer."),
                TextEndEvent(id="b2"),
            ],
            result="Here is the answer.",
        ).invoke("q")

        out = await _public_wire(run.events())

        assert [name for name, _ in out] == [
            "chunk",
            "end",
            "status",
            "chunk",
            "end",
            "done",
        ]

    async def test_a_terminal_failure_still_ends_the_wire_with_error(self) -> None:
        run = ScriptedAgent(
            events=[TextDeltaEvent(id="b1", delta="partial")],
            raises=MaxTurnsExceededError(20),
        ).invoke("q")

        out = await _public_wire(run.events())

        assert [name for name, _ in out] == ["chunk", "error"]
        assert out[-1].data["detail"]["exc_class"] == "MaxTurnsExceededError"
