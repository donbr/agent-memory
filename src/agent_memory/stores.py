"""Memory store creation and initialization."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore

from agent_memory.config import embeddings


def create_store() -> InMemoryStore:
    """Create an InMemoryStore with embedding support for semantic search."""
    return InMemoryStore(
        index={
            "embed": embeddings,
            "dims": 1536,  # Dimension of text-embedding-3-small
        }
    )


def create_checkpointer() -> MemorySaver:
    """Create a MemorySaver checkpointer for short-term memory."""
    return MemorySaver()


def initialize_sample_data(store: InMemoryStore) -> None:
    """Initialize the store with sample user data, wellness facts, episodes, and instructions.

    This populates the store with:
    - Sarah's user profile and preferences (long-term memory)
    - Wellness facts for semantic search (semantic memory)
    - Past successful interactions (episodic memory)
    - Base agent instructions (procedural memory)
    """
    # =========================================================================
    # LONG-TERM MEMORY: User profiles and preferences
    # =========================================================================
    user_id = "user_sarah"

    # Sarah's profile
    store.put((user_id, "profile"), "name", {"value": "Sarah"})
    store.put((user_id, "profile"), "goals", {"primary": "improve sleep", "secondary": "reduce stress"})
    store.put((user_id, "profile"), "conditions", {"allergies": ["peanuts"], "injuries": ["bad knee"]})

    # Sarah's preferences
    store.put((user_id, "preferences"), "communication", {"style": "friendly", "detail_level": "moderate"})
    store.put((user_id, "preferences"), "schedule", {"preferred_workout_time": "morning", "available_days": ["Mon", "Wed", "Fri"]})

    # =========================================================================
    # SEMANTIC MEMORY: Wellness facts for similarity search
    # =========================================================================
    namespace = ("wellness", "facts")

    wellness_facts = [
        ("fact_1", {"text": "Drinking water can help relieve headaches caused by dehydration"}),
        ("fact_2", {"text": "Regular exercise improves sleep quality and helps you fall asleep faster"}),
        ("fact_3", {"text": "Deep breathing exercises can reduce stress and anxiety within minutes"}),
        ("fact_4", {"text": "Eating protein at breakfast helps maintain steady energy levels throughout the day"}),
        ("fact_5", {"text": "Blue light from screens can disrupt your circadian rhythm and sleep"}),
        ("fact_6", {"text": "Walking for 30 minutes daily can improve cardiovascular health"}),
        ("fact_7", {"text": "Magnesium-rich foods like nuts and leafy greens can help with muscle cramps"}),
        ("fact_8", {"text": "A consistent sleep schedule, even on weekends, improves overall sleep quality"}),
    ]

    for key, value in wellness_facts:
        store.put(namespace, key, value)

    # =========================================================================
    # EPISODIC MEMORY: Past successful interactions for few-shot learning
    # =========================================================================
    episodic_namespace = ("agent", "episodes")

    successful_episodes = [
        {
            "situation": "User asked about starting exercise with joint pain",
            "input": "I want to start exercising but my knees hurt. What should I do?",
            "output": """For knee-friendly exercise, I'd recommend starting with low-impact activities:

1. **Swimming or water aerobics** - Water supports your joints while providing great cardio
2. **Cycling** - Either stationary or regular bikes are gentle on knees
3. **Elliptical machine** - Provides cardio without impact

Start slowly with 15-20 minutes and gradually increase. If you experience pain, stop and consult a healthcare provider. Would you like specific exercises for any of these?""",
            "feedback": "User appreciated the specific alternatives and safety advice"
        },
        {
            "situation": "User struggling with sleep and stress",
            "input": "I can't fall asleep because I'm always thinking about work. Help!",
            "output": """Racing thoughts at bedtime is common, especially with work stress. Here's a proven approach:

**Before bed:**
- Write down tomorrow's to-do list (gets thoughts out of your head)
- Set a "worry time" earlier in the evening - not at bedtime

**At bedtime:**
- Try the 4-7-8 breathing technique: Inhale 4 counts, hold 7, exhale 8
- Use the "cognitive shuffle" - think of random, unrelated objects (apple, guitar, mountain...)

Which of these would you like to try first?""",
            "feedback": "User found the structured approach and specific techniques helpful"
        },
        {
            "situation": "User asking about healthy eating on a budget",
            "input": "How can I eat healthy when I don't have much money?",
            "output": """Eating healthy on a budget is absolutely possible! Here are practical strategies:

**Budget-friendly nutritious foods:**
- Eggs, beans, lentils (cheap protein)
- Frozen vegetables (same nutrition as fresh, longer lasting)
- Oats, rice, whole grain bread
- Canned fish (tuna, salmon)

**Money-saving tips:**
- Buy in bulk when possible
- Plan meals around sales
- Cook in batches and freeze portions

What's your typical weekly food budget? I can help you create a specific meal plan.""",
            "feedback": "User valued the practical, actionable advice without judgment"
        },
    ]

    for i, episode in enumerate(successful_episodes):
        store.put(
            episodic_namespace,
            f"episode_{i}",
            {
                "text": episode["situation"],  # Used for semantic search
                **episode
            }
        )

    # =========================================================================
    # PROCEDURAL MEMORY: Agent instructions that can be updated based on feedback
    # =========================================================================
    procedural_namespace = ("agent", "instructions")

    initial_instructions = """You are a Personal Wellness Assistant.

Guidelines:
- Be supportive and non-judgmental
- Provide evidence-based wellness information
- Ask clarifying questions when needed
- Encourage healthy habits without being preachy"""

    store.put(
        procedural_namespace,
        "wellness_assistant",
        {"instructions": initial_instructions, "version": 1}
    )
