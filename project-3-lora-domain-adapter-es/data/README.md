# Dataset

Formato JSONL esperado:

```json
{"instruction":"...", "input":"...", "output":"...", "category":"devoluciones"}
```

`data/raw/ecommerce_es_seed.jsonl` contiene ejemplos semilla.
`make dataset` genera `data/processed/ecommerce_es.jsonl` con plantillas deterministas.
