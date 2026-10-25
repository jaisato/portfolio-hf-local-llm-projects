from __future__ import annotations

from collections.abc import Container


def warmup_argument(ratio: float, accepted: Container[str]) -> dict[str, float]:
    """El argumento de warmup que entiende esta versión de `TrainingArguments`.

    transformers 5 eliminó `warmup_ratio`: pasarlo lanza TypeError antes de
    entrenar. Su sustituto es `warmup_steps`, que con un float en [0, 1) se
    interpreta como proporción de los pasos totales. Las versiones 4.x siguen
    recibiendo `warmup_ratio` tal cual.
    """
    if not 0.0 <= ratio < 1.0:
        raise ValueError(f"warmup_ratio debe estar en [0, 1): {ratio}")
    if "warmup_ratio" in accepted:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}
