---
language:
- es
license: apache-2.0
base_model: Qwen/Qwen3-0.6B
tags:
- peft
- lora
- qlora
- spanish
- ecommerce
- customer-support
library_name: peft
---

# Qwen3 0.6B E-commerce ES LoRA Adapter

Adapter LoRA de demostración para atención al cliente de e-commerce en español.

## Modelo base

`Qwen/Qwen3-0.6B`

## Uso previsto

Responder preguntas frecuentes de clientes sobre envíos, devoluciones, reembolsos y tracking, usando políticas de ejemplo.

## Fuera de alcance

No debe usarse como fuente normativa real ni como sustituto de políticas legales/comerciales de una empresa. No debe inventar condiciones de devolución, garantía, privacidad ni pagos.

## Datos de entrenamiento

Dataset sintético en español generado con plantillas deterministas y ejemplos semilla. No contiene datos personales reales.

## Entrenamiento

- Método: LoRA/QLoRA con PEFT.
- `r`: 8
- `alpha`: 16
- `dropout`: 0.05
- Secuencia máxima: 1024 tokens

## Riesgos y limitaciones

- Dataset pequeño: puede memorizar plantillas y no generalizar a casos reales.
- Puede mezclar políticas si el prompt contiene información contradictoria.
- Requiere validación humana antes de usar con clientes reales.

## Evaluación sugerida

Ejecutar `python -m src.lora_domain_adapter.evaluate --config configs/qwen3_06b_lora.yaml` y añadir resultados antes/después en esta tarjeta.
