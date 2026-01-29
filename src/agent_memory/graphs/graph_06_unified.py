#!/usr/bin/env python3
"""
Graph 6: Unified Wellness Agent (All 5 Memory Types)

Combines all five memory types from the CoALA framework into a single
comprehensive wellness assistant:

1. SHORT-TERM: Conversation history within thread (MemorySaver)
2. LONG-TERM: User profile across all threads (InMemoryStore + namespaces)
3. SEMANTIC: Wellness knowledge retrieval (InMemoryStore + embeddings)
4. EPISODIC: Past successful interactions (InMemoryStore + few-shot)
5. PROCEDURAL: Self-improving instructions (InMemoryStore + reflection)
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
from agent_memory.utils import summarize_conversation
from agent_memory.data_loader import load_wellness_chunks_into_store


# =============================================================================
# State Definition
# =============================================================================

class UnifiedState(TypedDict):
    """State for the unified wellness agent with all memory types."""
    messages: Annotated[list, add_messages]
    user_id: str
    feedback: str  # Optional feedback for procedural memory updates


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

def unified_wellness_assistant(
    state: UnifiedState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """An assistant that uses all five memory types.

    Memory retrieval flow:
    1. PROCEDURAL: Get current instructions
    2. LONG-TERM: Load user profile (conditions, preferences)
    3. SEMANTIC: Search wellness knowledge
    4. EPISODIC: Find similar past interactions
    5. SHORT-TERM: Include conversation history (auto via checkpointer)
    """
    user_id = state["user_id"]
    user_message = state["messages"][-1].content

    # 1. PROCEDURAL: Get current instructions
    instructions_item = store.get(("agent", "instructions"), "wellness_assistant")
    base_instructions = (
        instructions_item.value["instructions"]
        if instructions_item
        else "You are a helpful wellness assistant."
    )

    # 2. LONG-TERM: Get user profile
    profile_items = list(store.search((user_id, "profile")))
    pref_items = list(store.search((user_id, "preferences")))
    profile_text = (
        "\n".join([f"- {p.key}: {p.value}" for p in profile_items])
        if profile_items
        else "No profile stored."
    )

    # 3. SEMANTIC: Search for relevant knowledge
    relevant_knowledge = store.search(
        ("wellness", "knowledge"),
        query=user_message,
        limit=2
    )
    knowledge_text = (
        "\n".join([f"- {r.value['text'][:200]}..." for r in relevant_knowledge])
        if relevant_knowledge
        else "No specific knowledge found."
    )

    # 4. EPISODIC: Find similar past interactions
    similar_episodes = store.search(
        ("agent", "episodes"),
        query=user_message,
        limit=1
    )
    if similar_episodes:
        ep = similar_episodes[0].value
        episode_text = (
            f"Similar past interaction:\n"
            f"User: {ep.get('input', 'N/A')}\n"
            f"Response style: {ep.get('feedback', 'N/A')}"
        )
    else:
        episode_text = "No similar past interactions found."

    # Build comprehensive system message
    system_message = f"""{base_instructions}

=== USER PROFILE ===
{profile_text}

=== RELEVANT WELLNESS KNOWLEDGE ===
{knowledge_text}

=== LEARNING FROM EXPERIENCE ===
{episode_text}

Use all of this context to provide the best possible personalized response."""

    # 5. SHORT-TERM: Full conversation history (managed by checkpointer)
    # Use summarization for long conversations
    trimmed_messages = summarize_conversation(state["messages"], max_messages=6)

    messages = [SystemMessage(content=system_message)] + trimmed_messages
    response = llm.invoke(messages)
    return {"messages": [response]}


def unified_feedback_node(
    state: UnifiedState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """Update procedural memory based on feedback."""
    feedback = state.get("feedback", "")
    if not feedback:
        return {}

    item = store.get(("agent", "instructions"), "wellness_assistant")
    if item is None:
        return {}

    current = item.value
    reflection_prompt = f"""Update these instructions based on feedback:

Current: {current['instructions']}
Feedback: {feedback}

Output only the updated instructions."""

    response = llm.invoke([HumanMessage(content=reflection_prompt)])
    store.put(
        ("agent", "instructions"),
        "wellness_assistant",
        {"instructions": response.content, "version": current["version"] + 1}
    )
    print(f"\n[Procedural memory updated to v{current['version'] + 1}]")
    return {}


def unified_route(state: UnifiedState) -> str:
    """Route to feedback node if feedback is provided."""
    return "feedback" if state.get("feedback") else "end"


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the unified wellness graph with all memory types."""
    builder = StateGraph(UnifiedState)
    builder.add_node("assistant", unified_wellness_assistant)
    builder.add_node("feedback", unified_feedback_node)

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges(
        "assistant",
        unified_route,
        {"feedback": "feedback", "end": END}
    )
    builder.add_edge("feedback", END)

    return builder


# Create store, initialize with all sample data, and load knowledge base
store = create_store()
initialize_sample_data(store)
chunks_loaded = load_wellness_chunks_into_store(store)
print(f"Unified agent ready: Loaded {chunks_loaded} knowledge chunks + sample data")

# Compile with both checkpointer (short-term) and store (all other memory types)
unified_graph = build_graph().compile(
    checkpointer=MemorySaver(),
    store=store
)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate all 5 memory types working together."""
    print("=" * 60)
    print("Graph 6: Unified Wellness Agent Demo (All 5 Memory Types)")
    print("=" * 60)
    print()

    config = {"configurable": {"thread_id": "unified_thread_1"}}

    # First interaction - uses semantic + long-term + episodic memory
    print("User: What exercises would you recommend for my back?")
    print()

    response = unified_graph.invoke(
        {
            "messages": [HumanMessage(content="What exercises would you recommend for my back?")],
            "user_id": "user_sarah",  # Sarah has a bad knee in her profile!
            "feedback": ""
        },
        config
    )

    print(f"Assistant: {response['messages'][-1].content}")
    print()

    print("-" * 40)
    print("Memory types demonstrated:")
    print("  1. SHORT-TERM: Will remember this in follow-up questions")
    print("  2. LONG-TERM: Knows Sarah has a bad knee from her profile")
    print("  3. SEMANTIC: Retrieved back exercise info from knowledge base")
    print("  4. EPISODIC: May use similar joint pain episode as reference")
    print("  5. PROCEDURAL: Following current instructions")
    print("-" * 40)
    print()

    # Follow-up question (tests short-term memory)
    print("User: Can you show me how to do the first one?")
    print()

    response = unified_graph.invoke(
        {
            "messages": [HumanMessage(content="Can you show me how to do the first one?")],
            "user_id": "user_sarah",
            "feedback": ""
        },
        config  # Same thread
    )

    print(f"Assistant: {response['messages'][-1].content}")
    print()

    print("-" * 60)
    print("Notice: The agent remembers the context from the previous message!")
    print("This shows short-term memory working within the thread.")
    print("-" * 60)


if __name__ == "__main__":
    demo()
