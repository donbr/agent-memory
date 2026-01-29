#!/usr/bin/env python3
"""
Graph 5: Procedural Memory (Self-Improving Agent)

Demonstrates procedural memory where the agent can update its own
instructions based on user feedback. This enables self-improvement
over time.

Memory Types: SHORT-TERM + PROCEDURAL
- Short-term: Conversation history within thread (MemorySaver)
- Procedural: Self-modifying agent instructions (InMemoryStore)
"""

from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agent_memory.config import llm
from agent_memory.stores import create_store, initialize_sample_data


# =============================================================================
# State Definition
# =============================================================================

class ProceduralState(TypedDict):
    """State for the procedural memory wellness chatbot."""
    messages: Annotated[list, add_messages]
    feedback: str  # Optional feedback from user


# =============================================================================
# Helper Functions
# =============================================================================

def get_instructions(store: BaseStore) -> tuple[str, int]:
    """Retrieve current instructions from procedural memory."""
    item = store.get(("agent", "instructions"), "wellness_assistant")
    if item is None:
        return "You are a helpful wellness assistant.", 0
    return item.value["instructions"], item.value["version"]


# =============================================================================
# Node Functions
# =============================================================================

def procedural_assistant_node(
    state: ProceduralState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """Respond using current procedural instructions."""
    instructions, version = get_instructions(store)

    messages = [SystemMessage(content=instructions)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def reflection_node(
    state: ProceduralState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """Reflect on feedback and update instructions if needed."""
    feedback = state.get("feedback", "")

    if not feedback:
        return {}  # No feedback, no update needed

    # Get current instructions
    current_instructions, version = get_instructions(store)

    # Ask the LLM to reflect and improve instructions
    reflection_prompt = f"""You are improving a wellness assistant's instructions based on user feedback.

Current Instructions:
{current_instructions}

User Feedback:
{feedback}

Based on this feedback, provide improved instructions. Keep the same general format but incorporate the feedback.
Only output the new instructions, nothing else."""

    response = llm.invoke([HumanMessage(content=reflection_prompt)])
    new_instructions = response.content

    # Update procedural memory with new instructions
    store.put(
        ("agent", "instructions"),
        "wellness_assistant",
        {"instructions": new_instructions, "version": version + 1}
    )

    print(f"\n[Procedural memory updated to version {version + 1}]")
    return {}


def should_reflect(state: ProceduralState) -> str:
    """Decide whether to reflect on feedback."""
    if state.get("feedback"):
        return "reflect"
    return "end"


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the procedural memory wellness graph."""
    builder = StateGraph(ProceduralState)
    builder.add_node("assistant", procedural_assistant_node)
    builder.add_node("reflect", reflection_node)

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges(
        "assistant",
        should_reflect,
        {"reflect": "reflect", "end": END}
    )
    builder.add_edge("reflect", END)

    return builder


# Create store and initialize with sample data (includes base instructions)
store = create_store()
initialize_sample_data(store)

# Compile with checkpointer and store
procedural_graph = build_graph().compile(
    checkpointer=MemorySaver(),
    store=store
)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate procedural memory (self-improvement) in action."""
    print("=" * 60)
    print("Graph 5: Procedural Memory Demo")
    print("=" * 60)
    print()

    # Check initial instructions
    initial_instructions, v1 = get_instructions(store)
    print(f"Initial Instructions (v{v1}):")
    print(initial_instructions)
    print()
    print("-" * 40)
    print()

    # Test with initial instructions
    config1 = {"configurable": {"thread_id": "procedural_thread_1"}}

    print("User: How can I reduce stress?")
    response = procedural_graph.invoke(
        {
            "messages": [HumanMessage(content="How can I reduce stress?")],
            "feedback": ""  # No feedback yet
        },
        config1
    )
    print(f"\nAssistant (v{v1} instructions):")
    print(response['messages'][-1].content)
    print()
    print("-" * 40)
    print()

    # Now provide feedback - the agent will update its own instructions!
    print("Providing feedback: 'Your responses are too long. Please be more concise'")
    print("and give me 3 actionable tips maximum.'")

    config2 = {"configurable": {"thread_id": "procedural_thread_2"}}
    procedural_graph.invoke(
        {
            "messages": [HumanMessage(content="How can I reduce stress?")],
            "feedback": "Your responses are too long. Please be more concise and give me 3 actionable tips maximum."
        },
        config2
    )
    print()

    # Check updated instructions
    new_instructions, v2 = get_instructions(store)
    print(f"Updated Instructions (v{v2}):")
    print(new_instructions)
    print()
    print("-" * 40)
    print()

    # Test with updated instructions
    config3 = {"configurable": {"thread_id": "procedural_thread_3"}}

    print("User: How can I sleep better?")
    response = procedural_graph.invoke(
        {
            "messages": [HumanMessage(content="How can I sleep better?")],
            "feedback": ""  # No feedback
        },
        config3
    )
    print(f"\nAssistant (v{v2} instructions - after feedback):")
    print(response['messages'][-1].content)
    print()

    print("-" * 60)
    print("Notice: The response should now be more concise based on the feedback!")
    print("The agent updated its own instructions (procedural memory) to improve.")
    print("-" * 60)


if __name__ == "__main__":
    demo()
