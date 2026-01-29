#!/usr/bin/env python3
"""
Run All Demos: Demonstrate all 6 LangGraph memory implementations.

This script runs demonstrations of each memory type from the CoALA framework:
1. Short-Term Memory - Conversation context within a thread
2. Long-Term Memory - User profiles across threads
3. Semantic Memory - Knowledge retrieval by similarity
4. Episodic Memory - Learning from past interactions
5. Procedural Memory - Self-improving instructions
6. Unified Agent - All 5 memory types combined

Usage:
    python -m agent_memory
"""


def run_separator(title: str):
    """Print a section separator."""
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)
    print()


def main():
    """Run all graph demonstrations."""
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║           Agent Memory - All Demos                               ║")
    print("║           CoALA Framework Implementation                         ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()

    # Run each graph demo
    demos = [
        ("1. Short-Term Memory", "agent_memory.graphs.graph_01_short_term"),
        ("2. Long-Term Memory", "agent_memory.graphs.graph_02_long_term"),
        ("3. Semantic Memory", "agent_memory.graphs.graph_03_semantic"),
        ("4. Episodic Memory", "agent_memory.graphs.graph_04_episodic"),
        ("5. Procedural Memory", "agent_memory.graphs.graph_05_procedural"),
        ("6. Unified Agent (All Memory Types)", "agent_memory.graphs.graph_06_unified"),
    ]

    for title, module_name in demos:
        run_separator(title)
        try:
            # Import and run the demo function
            module = __import__(module_name, fromlist=["demo"])
            module.demo()
        except Exception as e:
            print(f"Error running {module_name}: {e}")
            import traceback
            traceback.print_exc()

        print()
        input("Press Enter to continue to the next demo...")

    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║                    All Demos Complete!                           ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    print("Summary of Memory Types Demonstrated:")
    print()
    print("  1. SHORT-TERM  - MemorySaver checkpointer scoped to thread_id")
    print("  2. LONG-TERM   - InMemoryStore with user namespaces")
    print("  3. SEMANTIC    - Store + embeddings + similarity search")
    print("  4. EPISODIC    - Few-shot learning from past successes")
    print("  5. PROCEDURAL  - Self-modifying agent instructions")
    print("  6. UNIFIED     - All 5 types working together")
    print()
    print("For more information, see:")
    print("  - README.md")
    print("  - https://langchain-ai.github.io/langgraph/concepts/memory/")
    print()


if __name__ == "__main__":
    main()
