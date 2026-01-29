# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a demonstration of the 5 memory types from the CoALA (Cognitive Architectures for Language Agents) framework implemented using LangGraph. It uses a wellness assistant chatbot as the demonstration context.

## Commands

```bash
# Install dependencies
uv sync

# Run all demos interactively (pauses between each)
uv run python -m agent_memory

# Run individual graph demos
uv run python -m agent_memory.graphs.graph_01_short_term
uv run python -m agent_memory.graphs.graph_02_long_term
uv run python -m agent_memory.graphs.graph_03_semantic
uv run python -m agent_memory.graphs.graph_04_episodic
uv run python -m agent_memory.graphs.graph_05_procedural
uv run python -m agent_memory.graphs.graph_06_unified
```

## Architecture

### Memory Types → LangGraph Components

| Memory Type | Purpose | Implementation |
|-------------|---------|----------------|
| Short-term | Conversation context within a thread | `MemorySaver` checkpointer + `thread_id` |
| Long-term | User profiles persisted across threads | `InMemoryStore` + user namespace tuples |
| Semantic | Knowledge retrieval via similarity | `InMemoryStore` + embeddings + `store.search()` |
| Episodic | Few-shot learning from past interactions | `InMemoryStore` + episode namespace |
| Procedural | Self-modifying instructions | `InMemoryStore` + reflection-based updates |

### Key Patterns

**State definitions** use `TypedDict` with `Annotated[list, add_messages]` for message history:
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
    user_id: str
```

**Store injection** via `store: BaseStore` keyword argument in node functions:
```python
def my_node(state: State, config: RunnableConfig, *, store: BaseStore) -> dict:
```

**Graph compilation** with both checkpointer and store:
```python
graph = builder.compile(checkpointer=MemorySaver(), store=store)
```

**Store namespaces** are tuples like `("user_id", "profile")` or `("wellness", "knowledge")`.

### Module Responsibilities

- `config.py` - LLM (`gpt-4o-mini`) and embeddings (`text-embedding-3-small`) initialization
- `stores.py` - `create_store()`, `create_checkpointer()`, and `initialize_sample_data()` for populating test data
- `data_loader.py` - Loads and chunks `HealthWellnessGuide.txt` into store
- `utils.py` - `summarize_conversation()` for managing long context
- `graphs/` - Each `graph_XX_*.py` exports a compiled graph and `demo()` function

### Graph Progression

Graphs 1-5 demonstrate individual memory types. Graph 6 (`unified`) combines all five, showing the full pattern of retrieving from procedural → long-term → semantic → episodic memory, with short-term managed automatically by the checkpointer.
