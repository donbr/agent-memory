#!/usr/bin/env python3
"""
Graph 4: Episodic Memory (Learning from Past Interactions)

Demonstrates episodic memory using past successful interactions as
few-shot examples. The agent learns from what worked before to provide
better responses to similar situations.

Memory Types: SHORT-TERM + EPISODIC
- Short-term: Conversation history within thread (MemorySaver)
- Episodic: Past successful interactions for few-shot learning (InMemoryStore)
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

class EpisodicState(TypedDict):
    """State for the episodic memory wellness chatbot."""
    messages: Annotated[list, add_messages]


# =============================================================================
# Node Functions
# =============================================================================

def episodic_wellness_chatbot(
    state: EpisodicState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """A chatbot that learns from past successful interactions.

    This node retrieves similar past experiences and uses them as
    few-shot examples to guide the response style and structure.
    """
    user_question = state["messages"][-1].content

    # Search for similar past experiences
    similar_episodes = store.search(
        ("agent", "episodes"),
        query=user_question,
        limit=1
    )

    # Build few-shot examples from past episodes
    if similar_episodes:
        episode = similar_episodes[0].value
        few_shot_example = f"""Here's an example of a similar wellness question I handled well:

User asked: {episode['input']}

My response was:
{episode['output']}

The user feedback was: {episode['feedback']}

Use this as inspiration for the style, structure, and tone of your response, but tailor it to the current question."""

        system_msg = f"""You are a Personal Wellness Assistant. Learn from your past successes:

{few_shot_example}"""
    else:
        system_msg = "You are a Personal Wellness Assistant. Be helpful, specific, and supportive."

    messages = [SystemMessage(content=system_msg)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the episodic memory wellness graph."""
    builder = StateGraph(EpisodicState)
    builder.add_node("chatbot", episodic_wellness_chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder


# Create store and initialize with sample data (includes episodes)
store = create_store()
initialize_sample_data(store)

# Compile with checkpointer and store
episodic_graph = build_graph().compile(
    checkpointer=MemorySaver(),
    store=store
)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate episodic memory in action."""
    print("=" * 60)
    print("Graph 4: Episodic Memory Demo")
    print("=" * 60)
    print()

    config = {"configurable": {"thread_id": "episodic_thread_1"}}

    # This question is similar to the stored episode about joint pain
    question = "I want to exercise more but I have a bad hip. What can I do?"

    print(f"User: {question}")
    print()

    response = episodic_graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config
    )

    print(f"Assistant: {response['messages'][-1].content}")
    print()

    print("-" * 60)
    print("Notice: The response structure mirrors the successful knee pain episode!")
    print("The agent learned from past successful interactions to provide:")
    print("  - Specific numbered alternatives")
    print("  - Safety advice")
    print("  - A follow-up question to engage the user")
    print("-" * 60)


if __name__ == "__main__":
    demo()
