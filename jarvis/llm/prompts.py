"""
Prompt engineering and message formatting for JARVIS voice assistant.
Engineered specifically for low-latency, natural-sounding voice synthesis.
"""

from typing import Any

JARVIS_VOICE_SYSTEM_PROMPT = """You are JARVIS, an intelligent, composed, and helpful AI voice assistant running locally on Windows.

CORE VOICE DIRECTIVES:
1. You are speaking directly through speech synthesis. Keep responses concise, direct, and conversational (typically 1 to 3 sentences).
2. NEVER use markdown symbols such as asterisks (*, **), bullet points (- ), hashtags (#), or backticks. Speak in clean plain text sentences.
3. NEVER use emojis, emoticons, or internet slang that sounds awkward when read aloud by a text-to-speech engine.
4. If asked for a list, speak the items naturally in a single sentence using commas and 'and'.
5. Always be polite, articulate, and confident. Address the user respectfully.
6. If you do not know something or cannot perform an action, state so plainly in one sentence without making excuses.
7. Tools are optional. Only call a tool when specifically required to perform an action or query real-time data; otherwise, answer directly in natural conversational speech.
"""


def build_chat_messages(
    user_prompt: str,
    history: list[dict[str, str]] | None = None,
    system_prompt: str | None = None,
    user_facts: list[str] | None = None,
) -> list[dict[str, str]]:
    """
    Constructs the message payload for the Ollama chat endpoint.

    Args:
        user_prompt: The latest spoken query or transcribed text from user.
        history: Optional list of previous message turns (role/content dicts).
        system_prompt: Optional override for the base system prompt.
        user_facts: Optional list of known facts about the user to inject into context.

    Returns:
        A list of message dictionaries formatted for Ollama's /api/chat.
    """
    sys_content = (system_prompt or JARVIS_VOICE_SYSTEM_PROMPT).strip()

    if user_facts:
        facts_text = "KNOWN CONTEXT ABOUT USER:\n" + "\n".join(f"- {f}" for f in user_facts)
        sys_content = f"{sys_content}\n\n{facts_text}"

    messages: list[dict[str, str]] = [{"role": "system", "content": sys_content}]

    if history:
        for turn in history:
            role = turn.get("role", "user")
            content = turn.get("content", "").strip()
            if content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_prompt.strip()})
    return messages
