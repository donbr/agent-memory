#!/usr/bin/env python3
"""
Graph 1: Short-Term Memory (Basic Wellness Chatbot)

Demonstrates short-term memory using LangGraph's MemorySaver checkpointer.
The agent remembers conversation context within a single thread but forgets
when switching to a different thread.

Memory Type: SHORT-TERM
- Maintains context within a conversation (thread)
- Uses MemorySaver checkpointer
- Isolated per thread_id
"""

from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

from agent_memory.config import llm


# =============================================================================
# State Definition
# =============================================================================

class State(TypedDict):
    """State for the short-term memory wellness chatbot."""
    messages: Annotated[list, add_messages]


# =============================================================================
# Node Functions
# =============================================================================

def wellness_chatbot(state: State) -> dict:
    """Process the conversation and generate a wellness-focused response.

    This node uses the conversation history (short-term memory) to maintain
    context within the current thread.
    """
    system_prompt = SystemMessage(content="""You are a friendly Personal Wellness Assistant.
Help users with exercise, nutrition, sleep, and stress management questions.
Be supportive and remember details the user shares about themselves.""")

    messages = [system_prompt] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the short-term memory wellness graph."""
    builder = StateGraph(State)
    builder.add_node("chatbot", wellness_chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder


# Compile with checkpointer for short-term memory
checkpointer = MemorySaver()
wellness_graph = build_graph().compile(checkpointer=checkpointer)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate short-term memory in action."""
    print("=" * 60)
    print("Graph 1: Short-Term Memory Demo")
    print("=" * 60)
    print()

    # Thread 1: Establish context
    config1 = {"configurable": {"thread_id": "demo_thread_1"}}

    print("--- Thread 1 ---")
    print()

    # First message
    response = wellness_graph.invoke(
        {"messages": [HumanMessage(content="Hi! My name is Sarah and I want to improve my sleep.")]},
        config1
    )
    print("User: Hi! My name is Sarah and I want to improve my sleep.")
    print(f"Assistant: {response['messages'][-1].content}")
    print()

    # Second message - tests memory within thread
    response = wellness_graph.invoke(
        {"messages": [HumanMessage(content="What's my name and what am I trying to improve?")]},
        config1
    )
    print("User: What's my name and what am I trying to improve?")
    print(f"Assistant: {response['messages'][-1].content}")
    print()

    # Thread 2: New thread loses context
    print("--- Thread 2 (New Thread) ---")
    print()

    config2 = {"configurable": {"thread_id": "demo_thread_2"}}

    response = wellness_graph.invoke(
        {"messages": [HumanMessage(content="What's my name?")]},
        config2
    )
    print("User: What's my name?")
    print(f"Assistant: {response['messages'][-1].content}")
    print()

    print("-" * 60)
    print("Notice: The agent remembers within Thread 1 but not in Thread 2!")
    print("This demonstrates short-term memory scoped to thread_id.")
    print("-" * 60)


if __name__ == "__main__":
    demo()
