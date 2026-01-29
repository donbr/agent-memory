"""Utility functions for conversation management."""

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from agent_memory.config import llm


def summarize_conversation(messages: list, max_messages: int = 6) -> list:
    """Summarize older messages to manage context length.

    This function helps manage long conversations by summarizing older messages
    while keeping the most recent ones intact.

    Args:
        messages: List of conversation messages
        max_messages: Maximum number of messages to keep without summarization

    Returns:
        List of messages with older ones summarized
    """
    if len(messages) <= max_messages:
        return messages

    # Keep the system message and last few messages
    system_msg = messages[0] if isinstance(messages[0], SystemMessage) else None
    content_messages = messages[1:] if system_msg else messages

    if len(content_messages) <= max_messages:
        return messages

    old_messages = content_messages[:-max_messages+1]
    recent_messages = content_messages[-max_messages+1:]

    # Summarize old messages
    summary_prompt = f"""Summarize this conversation in 2-3 sentences,
capturing key wellness topics discussed and any important user information:

{chr(10).join([f'{type(m).__name__}: {m.content[:200]}' for m in old_messages])}"""

    summary = llm.invoke(summary_prompt)

    # Return: system + summary + recent messages
    result = []
    if system_msg:
        result.append(system_msg)
    result.append(SystemMessage(content=f"[Previous conversation summary: {summary.content}]"))
    result.extend(recent_messages)

    return result


def format_message(msg) -> str:
    """Format a message for display.

    Args:
        msg: A LangChain message object

    Returns:
        Formatted string representation
    """
    if isinstance(msg, HumanMessage):
        role = "User"
    elif isinstance(msg, AIMessage):
        role = "Assistant"
    elif isinstance(msg, SystemMessage):
        role = "System"
    else:
        role = type(msg).__name__.replace("Message", "")

    content = msg.content[:80] + "..." if len(msg.content) > 80 else msg.content
    return f"{role}: {content}"
