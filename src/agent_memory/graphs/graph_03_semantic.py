#!/usr/bin/env python3
"""
Graph 3: Semantic Memory (Knowledge-Aware Wellness Chatbot)

Demonstrates semantic memory using embeddings and similarity search.
The agent retrieves relevant wellness knowledge based on the meaning
of the user's question, not just exact keyword matches.

Memory Types: SHORT-TERM + SEMANTIC
- Short-term: Conversation history within thread (MemorySaver)
- Semantic: Wellness knowledge retrieved by similarity (InMemoryStore + embeddings)
"""

from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from agent_memory.config import llm
from agent_memory.stores import create_store
from agent_memory.data_loader import load_wellness_chunks_into_store


# =============================================================================
# State Definition
# =============================================================================

class SemanticState(TypedDict):
    """State for the semantic memory wellness chatbot."""
    messages: Annotated[list, add_messages]
    user_id: str


# =============================================================================
# Node Functions
# =============================================================================

def semantic_wellness_chatbot(
    state: SemanticState,
    config: RunnableConfig,
    *,
    store: BaseStore
) -> dict:
    """A wellness chatbot that retrieves relevant facts using semantic search.

    This node uses embeddings to find the most relevant wellness knowledge
    for the user's question.
    """
    user_message = state["messages"][-1].content

    # Search for relevant knowledge using semantic similarity
    knowledge_results = store.search(
        ("wellness", "knowledge"),
        query=user_message,
        limit=3
    )

    # Build context from retrieved knowledge
    if knowledge_results:
        knowledge_text = "\n\n".join([f"- {r.value['text']}" for r in knowledge_results])
        system_msg = f"""You are a Personal Wellness Assistant with access to a wellness knowledge base.

Relevant information from your knowledge base:
{knowledge_text}

Use this information to answer the user's question. If the information doesn't directly answer their question, use your general knowledge but mention what you found."""
    else:
        system_msg = "You are a Personal Wellness Assistant. Answer wellness questions helpfully."

    messages = [SystemMessage(content=system_msg)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# =============================================================================
# Graph Construction
# =============================================================================

def build_graph() -> StateGraph:
    """Build the semantic memory wellness graph."""
    builder = StateGraph(SemanticState)
    builder.add_node("chatbot", semantic_wellness_chatbot)
    builder.add_edge(START, "chatbot")
    builder.add_edge("chatbot", END)
    return builder


# Create store with embeddings and load wellness knowledge
store = create_store()
chunks_loaded = load_wellness_chunks_into_store(store)
print(f"Loaded {chunks_loaded} wellness knowledge chunks into semantic memory")

# Compile with checkpointer and store
semantic_graph = build_graph().compile(
    checkpointer=MemorySaver(),
    store=store
)


# =============================================================================
# Demo
# =============================================================================

def demo():
    """Demonstrate semantic memory in action."""
    print("=" * 60)
    print("Graph 3: Semantic Memory Demo")
    print("=" * 60)
    print()

    config = {"configurable": {"thread_id": "semantic_thread_1"}}

    questions = [
        "What exercises can help with lower back pain?",
        "How can I improve my sleep quality?",
        "What should I eat for better gut health?",
    ]

    for question in questions:
        print(f"User: {question}")
        response = semantic_graph.invoke(
            {"messages": [HumanMessage(content=question)], "user_id": "test_user"},
            config
        )
        # Truncate long responses for demo
        answer = response['messages'][-1].content
        if len(answer) > 500:
            answer = answer[:500] + "..."
        print(f"Assistant: {answer}")
        print()
        print("-" * 40)
        print()

    print("-" * 60)
    print("Notice: The agent retrieves relevant knowledge from HealthWellnessGuide.txt")
    print("based on semantic similarity, not just keyword matching!")
    print("-" * 60)


if __name__ == "__main__":
    demo()
