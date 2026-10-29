"""
Heuristic entity and fact extraction utilities for conversational memory in JARVIS.
Extracts user identity declarations (e.g. name) to ensure reliable persistence in SQLite.
"""

import re
from typing import Optional

# Words that should not be classified as a personal name
_INVALID_NAME_WORDS = {
    "not", "a", "an", "the", "listening", "speaking", "here", "ready",
    "fine", "good", "bad", "okay", "ok", "great", "tired", "busy",
    "jarvis", "ai", "assistant", "robot", "human", "user", "someone",
}


def extract_name_declaration(text: str) -> str | None:
    """
    Extracts the user's declared name from a spoken or typed utterance.

    Recognized patterns:
        - "My name is Naitik" -> "Naitik"
        - "Hey Jarvis, my name is Naitik Sharma." -> "Naitik Sharma"
        - "Please call me Naitik" -> "Naitik"
        - "I am Naitik" / "I'm Naitik" -> "Naitik"
        - "Remember that my name is Naitik" -> "Naitik"

    Returns:
        The extracted name string in Title Case, or None if no name declaration is found.
    """
    clean = text.strip().rstrip(".!?,")
    if not clean:
        return None

    # Avoid questions (e.g., "What is my name?", "Who am I?", "Is my name John?")
    lower = clean.lower()
    question_starters = ("what", "who", "where", "why", "how", "is", "can", "do", "could", "would")
    if any(lower.startswith(q) for q in question_starters):
        return None

    # Strip conversational greetings prefix if present
    # e.g., "Hey Jarvis, my name is Naitik" -> "my name is Naitik"
    clean = re.sub(r"^(?:hey\s+jarvis|jarvis|hello|hi)[,\s]+", "", clean, flags=re.IGNORECASE).strip()

    patterns = [
        # "my name is [Name]" or "remember that my name is [Name]"
        r"(?:(?:remember\s+(?:that\s+)?)?my\s+name\s+is\s+)([a-zA-Z]+(?:\s+[a-zA-Z]+)*)",
        # "call me [Name]" or "please call me [Name]"
        r"(?:(?:please\s+)?call\s+me\s+)([a-zA-Z]+(?:\s+[a-zA-Z]+)*)",
        # "I am [Name]" or "I'm [Name]" (requires at least 2 chars, not a common adjective)
        r"(?:(?:i\s+am|i\'m)\s+)([a-zA-Z]+(?:\s+[a-zA-Z]+)*)",
    ]

    for pattern in patterns:
        match = re.search(pattern, clean, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip()
            words = candidate.split()
            # Guard against invalid words or common states (e.g., "I am fine")
            if words and words[0].lower() not in _INVALID_NAME_WORDS:
                # Limit name length to reasonable bounds (max 3 words)
                if len(words) <= 3:
                    return candidate.title()

    return None
