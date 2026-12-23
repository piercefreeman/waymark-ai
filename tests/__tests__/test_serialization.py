import asyncio

import pytest
from pydantic_ai import Agent, _agent_graph
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolCallPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition

from pydantic_ai_waymark import waymark_agent
from pydantic_ai_waymark.serialization import (
    dump_deps_state,
    dump_graph_state,
    dump_tool_call,
    load_graph_state,
    load_tool_call,
    restore_deps_state,
    restore_graph_state,
)

plain_agent = waymark_agent(Agent(TestModel(), name="plain_checkpoint"))
codec_agent = waymark_agent(
    Agent(TestModel(), name="codec_checkpoint"),
    serializer=lambda payload: payload.serialized(payload.to_python()),
    deserializer=lambda payload: payload.deserialized(payload.value),
)


@pytest.mark.skipif(not hasattr(ToolCallPart, "ui_visibility"), reason="older Pydantic AI")
def test_tool_call_checkpoint_preserves_kind_and_visibility() -> None:
    """Regression: strict checkpoint validation rejected UI visibility and custom tool kinds."""
    call = ToolCallPart("lookup", tool_kind="inventory.lookup", ui_visibility="private")

    assert load_tool_call(dump_tool_call(call)) == call


@pytest.mark.parametrize("agent", [plain_agent, codec_agent], ids=["plain", "codec"])
@pytest.mark.parametrize("record", ["same", "filtered", "empty"])
def test_appended_messages_round_trip(agent: Agent, record: str) -> None:
    """Regression: Pydantic AI 2.76+ copied shared messages into every graph checkpoint."""
    if not hasattr(_agent_graph.GraphAgentState(), "appended_messages"):
        pytest.skip("older Pydantic AI")

    async def round_trip() -> None:
        name = agent.name
        assert name is not None
        earlier = ModelRequest.user_text_prompt("earlier")
        shared = ModelRequest.user_text_prompt("shared")
        async with agent.iter("next") as run:
            state = run.ctx.state
            state.message_history = [shared]
            recorded: list[ModelMessage] = [earlier, shared] if record == "filtered" else [shared]
            if record == "empty":
                recorded = []
            state.appended_messages.start(recorded)
            dumped = await dump_graph_state(name, state)
            deps = await dump_deps_state(name, run)
            assert "shared" not in dumped
        restored = await load_graph_state(name, dumped)
        restored.message_history = [shared]
        async with agent.iter("next") as run:
            restore_graph_state(run, restored)
            await restore_deps_state(name, run, deps)
            appended = run.ctx.state.appended_messages
            assert appended.messages is not restored.message_history
            assert appended.new_message_index == len(recorded)
            assert appended.messages == recorded
            if appended.messages:
                assert appended.messages[-1] is shared

    asyncio.run(round_trip())


def test_graph_state_checkpoint_omits_tool_definitions() -> None:
    state = _agent_graph.GraphAgentState(
        run_step=3,
        last_max_tokens=128,
        last_model_request_parameters=ModelRequestParameters(
            function_tools=[ToolDefinition(name="lookup_orders", description="Find orders.")]
        ),
    )

    async def round_trip() -> tuple[str, _agent_graph.GraphAgentState]:
        dumped = await dump_graph_state("plain_checkpoint", state)
        return dumped, await load_graph_state("plain_checkpoint", dumped)

    dumped, restored = asyncio.run(round_trip())

    assert "lookup_orders" not in dumped
    assert restored.last_model_request_parameters is None
    assert restored.run_id == state.run_id
    assert restored.run_step == 3
    assert restored.last_max_tokens == 128
