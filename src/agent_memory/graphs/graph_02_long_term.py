#!/usr/bin/env python3
"""
Graph 2: Long-Term Memory (Personalized Wellness Chatbot)

Demonstrates long-term memory using LangGraph's InMemoryStore with namespaces.
The agent remembers user profiles and preferences across all conversation threads.

Memory Types: SHORT-TERM + LONG-TERM
- Short-term: Conversation history within thread (MemorySaver)
- Long-term: User profile shared across all threads (InMemoryStore)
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

class PersonalizedState(TypedDict):
    """State for the personalized wellness chatbot."""
    messages: Annotated[list, add_messages]
    user_id: str


# =============================================================================
# Node Functions
# =============================================================================

def personalized_wellness_chatbot(
    state: PersonalizedState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """A wellness chatbot that uses long-term memory for personalization.

    This node retrieves the user's profile and preferences from the store
    to provide personalized responses.
    """
    user_id = state["user_id"]
    profile_namespace = (user_id, "profile")
    preferences_namespace = (user_id, "preferences")

    # Retrieve user profile from long-term memory
    profile_items = list(store.search(profile_namespace))
    pref_items = list(store.search(preferences_namespace))

    # Build context from profile
    profile_text = "\n".join([f"- {p.key}: {p.value}" for p in profile_items])
    pref_text = "\n".join([f"- {p.key}: {p.value}" for p in pref_items])

    system_msg = f"""You are a Personal Wellness Assistant. You know the following about this user:

PROFILE:
{profile_text if profile_text else 'No profile stored.'}

PREFERENCES:
{pref_text if pref_text else 'No preferences stored.'}

Use this information to personalize your responses. Be supportive and helpful."""

    messages = [SystemMessage(content=system_msg)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the personalized wellness graph."""
    builder = StateGraph(PersonalizedState)
    builder.add_node("chatbot", personalized_wellness_chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder


# Create store and initialize with sample data
store = create_store()
initialize_sample_data(store)

# Compile with BOTH checkpointer (short-term) AND store (long-term)
personalized_graph = build_graph().compile(
    checkpointer=MemorySaver(),
    store=store
)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate long-term memory in action."""
    print("=" * 60)
    print("Graph 2: Long-Term Memory Demo")
    print("=" * 60)
    print()

    # Thread 1: Ask for exercise advice
    config1 = {"configurable": {"thread_id": "personalized_thread_1"}}

    print("--- Thread 1 ---")
    print()

    response = personalized_graph.invoke(
        {
            "messages": [HumanMessage(content="What exercises would you recommend for me?")],
            "user_id": "user_sarah"
        },
        config1
    )
    print("User: What exercises would you recommend for me?")
    print(f"Assistant: {response['messages'][-1].content}")
    print()
    print("(Notice: The agent knows about Sarah's bad knee from her profile!)")
    print()

    # Thread 2: New thread, but still knows Sarah's profile
    config2 = {"configurable": {"thread_id": "personalized_thread_2"}}

    print("--- Thread 2 (New Thread) ---")
    print()

    response = personalized_graph.invoke(
        {
            "messages": [HumanMessage(content="Can you suggest a snack for me?")],
            "user_id": "user_sarah"
        },
        config2
    )
    print("User: Can you suggest a snack for me?")
    print(f"Assistant: {response['messages'][-1].content}")
    print()

    print("-" * 60)
    print("Notice: Even in a new thread, the agent knows Sarah has a peanut allergy!")
    print("This demonstrates long-term memory persisting across threads.")
    print("-" * 60)


if __name__ == "__main__":
    demo()
