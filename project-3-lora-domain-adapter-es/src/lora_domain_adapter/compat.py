from __future__ import annotations

from collections.abc import Container, Mapping
from typing import Any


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


def quantize_4bit(cfg: Mapping[str, Any], *, cuda_available: bool) -> bool:
    """Si el modelo base se carga en 4 bits: lo pide la config y hay CUDA.

    `load_in_4bit` vale true si la config no lo trae, como siempre en `load_base_model`.
    Es una sola decisión con tres consecuencias -cuantizar al cargar,
    `prepare_model_for_kbit_training` y el optimizador paginado de 8 bits de
    bitsandbytes- y cada sitio la tomaba por su cuenta: la carga y el optimizador con
    true por defecto, `attach_lora` con false. Una config sin la clave cargaba el modelo
    en 4 bits y lo entrenaba sin prepararlo; y sin CUDA, donde no se cuantiza, se
    preparaba igualmente un modelo sin cuantizar y se pedía `paged_adamw_8bit`.
    """
    return bool(cfg.get("load_in_4bit", True)) and cuda_available
