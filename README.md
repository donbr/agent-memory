# Agent Memory

CoALA framework memory types implemented with LangGraph. This package demonstrates the 5 memory types from the Cognitive Architectures for Language Agents (CoALA) framework through a wellness assistant chatbot.

## Memory Types

| Memory Type | Human Analogy | LangGraph Component | Scope |
|-------------|---------------|---------------------|-------|
| Short-term | What someone just said | `MemorySaver` + `thread_id` | Within thread |
| Long-term | Friend's birthday | `InMemoryStore` + namespace | Across threads |
| Semantic | Paris is in France | Store + embeddings + `search()` | Across threads |
| Episodic | First day at work | Store + few-shot examples | Across threads |
| Procedural | How to ride a bike | Store + self-reflection | Across threads |

## Prerequisites

- **Python 3.11+** (required)
- **uv package manager** ([installation guide](https://docs.astral.sh/uv/))
- **OpenAI API key** (for GPT-4o-mini and embeddings)

## Setup

### 1. Install Dependencies

```bash
cd agent-memory
uv sync
```

### 2. Configure Environment Variables

```bash
cp .env.example .env
```

Edit `.env` with your API keys:

```bash
# Required - OpenAI API Key for GPT-4o-mini and embeddings
OPENAI_API_KEY=sk-your-actual-key-here

# Optional - LangSmith for tracing and debugging
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=Agent-Memory
LANGSMITH_API_KEY=lsv2_your-langsmith-key-here
```

## Running the Demos

### Run All Demos (Interactive)

The easiest way to see all memory types in action:

```bash
uv run python -m agent_memory
```

This runs each graph demonstration with a pause between them.

### Run Individual Graphs

Each graph can be run independently:

```bash
uv run python -m agent_memory.graphs.graph_01_short_term
uv run python -m agent_memory.graphs.graph_02_long_term
uv run python -m agent_memory.graphs.graph_03_semantic
uv run python -m agent_memory.graphs.graph_04_episodic
uv run python -m agent_memory.graphs.graph_05_procedural
uv run python -m agent_memory.graphs.graph_06_unified
```

## Graph Descriptions

| Graph | Memory Type | Description |
|-------|-------------|-------------|
| `graph_01_short_term.py` | Short-term | Basic chatbot with conversation memory scoped to thread_id |
| `graph_02_long_term.py` | Long-term | Personalized chatbot using stored user profiles |
| `graph_03_semantic.py` | Semantic | Knowledge retrieval using embeddings and similarity search |
| `graph_04_episodic.py` | Episodic | Few-shot learning from past successful interactions |
| `graph_05_procedural.py` | Procedural | Self-improving agent that updates its own instructions |
| `graph_06_unified.py` | All 5 Types | Complete wellness agent using all memory types |

## Expected Output

### Graph 1: Short-Term Memory

```
============================================================
Graph 1: Short-Term Memory Demo
============================================================

--- Thread 1 ---

User: Hi! My name is Sarah and I want to improve my sleep.
Assistant: Hi Sarah! It's great to meet you...

User: What's my name and what am I trying to improve?
Assistant: Your name is Sarah, and you're trying to improve your sleep...

--- Thread 2 (New Thread) ---

User: What's my name?
Assistant: I don't have your name yet...

Notice: The agent remembers within Thread 1 but not in Thread 2!
```

### Graph 2: Long-Term Memory

```
User: What exercises would you recommend for me?
Assistant: Hi Sarah! Given your bad knee, I recommend low-impact activities...

(Notice: The agent knows about Sarah's bad knee from her profile!)
```

### Graph 6: Unified Agent

```
Memory types demonstrated:
  1. SHORT-TERM: Will remember this in follow-up questions
  2. LONG-TERM: Knows Sarah has a bad knee from her profile
  3. SEMANTIC: Retrieved back exercise info from knowledge base
  4. EPISODIC: May use similar joint pain episode as reference
  5. PROCEDURAL: Following current instructions
```

## Project Structure

```
agent-memory/
├── pyproject.toml
├── README.md
├── .env.example
└── src/
    └── agent_memory/
        ├── __init__.py
        ├── __main__.py          # Entry point: python -m agent_memory
        ├── config.py            # LLM and embeddings initialization
        ├── stores.py            # Memory store creation and sample data
        ├── utils.py             # Conversation utilities
        ├── data_loader.py       # Load HealthWellnessGuide.txt
        ├── data/
        │   └── HealthWellnessGuide.txt
        └── graphs/
            ├── __init__.py
            ├── graph_01_short_term.py
            ├── graph_02_long_term.py
            ├── graph_03_semantic.py
            ├── graph_04_episodic.py
            ├── graph_05_procedural.py
            └── graph_06_unified.py
```

## Troubleshooting

### "OPENAI_API_KEY not found"

Make sure you've:
1. Copied `.env.example` to `.env`
2. Added your actual OpenAI API key to `.env`
3. Are running from the project root directory

### "HealthWellnessGuide.txt not found"

The data file is bundled with the package at `src/agent_memory/data/HealthWellnessGuide.txt`. If you're getting this error, make sure you installed the package correctly with `uv sync`.

## Further Reading

- [LangGraph Memory Concepts](https://langchain-ai.github.io/langgraph/concepts/memory/)
- [CoALA Paper](https://arxiv.org/abs/2309.02427) - Cognitive Architectures for Language Agents
- [LangGraph Platform](https://docs.langchain.com/langgraph-platform/) - Production deployment

## Next Steps

1. Try modifying the user profile in `stores.py` and see how responses change
2. Add new wellness facts to the semantic memory
3. Create new episodic memories based on your own successful interactions
4. Experiment with different feedback to see procedural memory updates
