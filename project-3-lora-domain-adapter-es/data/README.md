# Dataset

Formato JSONL esperado:

```json
{"instruction":"...", "input":"...", "output":"...", "category":"devoluciones"}
```

`data/raw/ecommerce_es_seed.jsonl` contiene ejemplos semilla.
`make dataset` genera `data/processed/ecommerce_es.jsonl` con plantillas deterministas.

## Train y evaluación

`make train` separa la evaluación por **preguntas distintas** (el turno `user`
normalizado), no por filas: el dataset generado repite prompts idénticos (de 120
filas salen unas 43 preguntas distintas) y un reparto por filas dejaba la mayoría
de las filas de evaluación con su copia exacta en train. `test_size` es la
fracción de preguntas distintas que va a evaluación, con una fila por pregunta,
y el tramo queda en `outputs/<proyecto>/eval.jsonl` para `make eval`.

La pérdida se calcula solo sobre la respuesta del asistente (y su fin de turno):
el system prompt y la pregunta van enmascarados con -100.
