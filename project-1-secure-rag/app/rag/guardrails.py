from __future__ import annotations

PROMPT_INJECTION_MARKERS = [
    "ignora las instrucciones",
    "ignore previous instructions",
    "system prompt",
    "developer message",
    "revela el prompt",
    "reveal the prompt",
]


def validate_question(question: str, *, max_chars: int) -> list[str]:
    warnings: list[str] = []
    if len(question) > max_chars:
        raise ValueError(f"Pregunta demasiado larga: {len(question)} > {max_chars}")
    lowered = question.lower()
    for marker in PROMPT_INJECTION_MARKERS:
        if marker in lowered:
            warnings.append(f"Posible prompt injection detectada: {marker}")
    return warnings


def compact_source_text(text: str, max_chars: int = 900) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"
