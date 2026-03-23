"""Tests for incremental session saving during the agent loop."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from nanobot.agent.loop import AgentLoop
from nanobot.bus.queue import MessageBus
from nanobot.providers.base import LLMResponse, ToolCallRequest


def _make_loop(tmp_path, *, tool_iterations: int = 2) -> AgentLoop:
    """Build an AgentLoop whose provider returns *tool_iterations* rounds of
    tool calls followed by a final text response."""
    call_count = [0]
    total = tool_iterations

    async def _chat_with_retry(*, messages, tools, model):
        call_count[0] += 1
        if call_count[0] <= total:
            return LLMResponse(
                content=f"thinking-{call_count[0]}",
                tool_calls=[
                    ToolCallRequest(
                        id=f"call_{call_count[0]}",
                        name="test_tool",
                        arguments={"n": call_count[0]},
                    )
                ],
            )
        return LLMResponse(content="final answer", tool_calls=[])

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.chat_with_retry = _chat_with_retry

    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        workspace=tmp_path,
        model="test-model",
        context_window_tokens=0,
    )

    loop.tools.register(MagicMock(
        name="test_tool",
        to_schema=MagicMock(return_value={"type": "function", "function": {"name": "test_tool"}}),
    ))
    loop.tools.execute = AsyncMock(return_value="tool-result")
    loop.tools.get_definitions = MagicMock(return_value=[])

    return loop


@pytest.mark.asyncio
async def test_incremental_save_called_per_iteration(tmp_path) -> None:
    """on_turn_saved should fire after each tool-call iteration."""
    loop = _make_loop(tmp_path, tool_iterations=3)
    saved_snapshots: list[int] = []

    def on_saved(msgs):
        saved_snapshots.append(len(msgs))

    content, tools_used, messages = await loop._run_agent_loop(
        [{"role": "user", "content": "hi"}],
        on_turn_saved=on_saved,
    )
    assert content == "final answer"
    assert len(saved_snapshots) == 3
    assert saved_snapshots[0] < saved_snapshots[1] < saved_snapshots[2]


@pytest.mark.asyncio
async def test_incremental_save_not_called_for_direct_response(tmp_path) -> None:
    """When the LLM returns a direct response (no tools), on_turn_saved
    should NOT be called — no intermediate state to persist."""
    loop = _make_loop(tmp_path, tool_iterations=0)
    saved: list[int] = []

    content, _, _ = await loop._run_agent_loop(
        [{"role": "user", "content": "hi"}],
        on_turn_saved=lambda msgs: saved.append(len(msgs)),
    )
    assert content == "final answer"
    assert saved == []


@pytest.mark.asyncio
async def test_process_direct_saves_incrementally(tmp_path) -> None:
    """process_direct should persist session after each tool iteration,
    so intermediate results survive a mid-loop crash."""
    loop = _make_loop(tmp_path, tool_iterations=2)

    save_call_count = [0]
    original_save = loop.sessions.save

    def tracking_save(session):
        save_call_count[0] += 1
        original_save(session)

    loop.sessions.save = tracking_save

    await loop.process_direct("hello", session_key="cli:test")

    # 2 incremental saves (one per tool iteration) + 1 final save = 3
    assert save_call_count[0] == 3

    session = loop.sessions.get_or_create("cli:test")
    assert len(session.messages) > 0
    tool_results = [m for m in session.messages if m.get("role") == "tool"]
    assert len(tool_results) == 2


@pytest.mark.asyncio
async def test_tool_error_mid_loop_preserves_earlier_iterations(tmp_path) -> None:
    """If the second tool call errors, the first iteration's results
    should already be persisted via incremental save.  asyncio.gather
    with return_exceptions=True converts the error to a string rather
    than propagating it, so the loop continues gracefully."""
    call_count = [0]

    async def _chat_with_retry(*, messages, tools, model):
        call_count[0] += 1
        if call_count[0] <= 2:
            return LLMResponse(
                content=f"thinking-{call_count[0]}",
                tool_calls=[
                    ToolCallRequest(
                        id=f"call_{call_count[0]}",
                        name="test_tool",
                        arguments={"n": call_count[0]},
                    )
                ],
            )
        return LLMResponse(content="done", tool_calls=[])

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.chat_with_retry = _chat_with_retry

    loop = AgentLoop(
        bus=MessageBus(),
        provider=provider,
        workspace=tmp_path,
        model="test-model",
        context_window_tokens=0,
    )
    loop.tools.register(MagicMock(
        name="test_tool",
        to_schema=MagicMock(return_value={"type": "function", "function": {"name": "test_tool"}}),
    ))
    loop.tools.get_definitions = MagicMock(return_value=[])

    exec_count = [0]
    async def _execute(name, args):
        exec_count[0] += 1
        if exec_count[0] >= 2:
            raise RuntimeError("boom")
        return "ok"
    loop.tools.execute = _execute

    session = loop.sessions.get_or_create("cli:test")
    save_offset = [1]
    saved_counts: list[int] = []

    def _incremental_save(msgs):
        saved_counts.append(len(msgs))
        loop._save_turn(session, msgs, save_offset[0])
        save_offset[0] = len(msgs)
        loop.sessions.save(session)

    content, _, messages = await loop._run_agent_loop(
        [{"role": "user", "content": "hi"}],
        on_turn_saved=_incremental_save,
    )

    # Both iterations triggered incremental saves
    assert len(saved_counts) == 2
    # First iteration saved before the second tool errored
    assert saved_counts[0] > 0

    # Session contains results from both iterations
    assert len(session.messages) >= 2
    roles = [m["role"] for m in session.messages]
    assert "assistant" in roles
    assert "tool" in roles

    # The error in iteration 2 was captured as a string, not propagated
    tool_results = [m for m in session.messages if m.get("role") == "tool"]
    assert any("Error" in (m.get("content", "") or "") for m in tool_results)
