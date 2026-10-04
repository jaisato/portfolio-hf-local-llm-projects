# Proyecto 3 — LoRA Domain Adapter en español

Entrena un adapter LoRA/QLoRA para adaptar un LLM pequeño de Hugging Face a un dominio de atención al cliente e-commerce en español.

## Modelo base por defecto

`Qwen/Qwen3-0.6B`, porque es pequeño, multilingüe, tiene chat template y funciona bien en hardware local con 8 GB de VRAM. Puedes cambiar a `Qwen/Qwen2.5-1.5B-Instruct` si quieres más calidad y aceptas más tiempo/VRAM.

## Arranque local

```bash
cd project-3-lora-domain-adapter-es
cp .env.example .env
make setup
make dataset
make train
make eval
make infer PROMPT="Un cliente quiere devolver un producto comprado hace 20 días. ¿Qué respondo?"
```

El adapter queda en `outputs/qwen3-0.6b-ecommerce-es/adapter`.

## Tests

```bash
make test
make lint
```

El CI está en la raíz del monorepo (`.github/workflows/ci.yml`): en cada push y PR ejecuta `ruff check .`, `pytest` (formato del dataset y métricas, sin cargar el modelo) y `python -m compileall` con Python 3.11. `make train`, `make eval` y `make infer` descargan `Qwen/Qwen3-0.6B` y están pensados para la GPU local, así que se ejecutan a mano con los comandos de «Arranque local».

## Configuración principal

Edita `configs/qwen3_06b_lora.yaml`:

```yaml
model_name: Qwen/Qwen3-0.6B
load_in_4bit: true
lora_r: 8
lora_alpha: 16
per_device_train_batch_size: 1
gradient_accumulation_steps: 8
num_train_epochs: 3
```

## Publicar adapter en Hugging Face

```bash
export HF_TOKEN="hf_xxx"
python scripts/upload_adapter.py \
  --repo-id TU_USUARIO/qwen3-06b-ecommerce-es-lora \
  --adapter-path outputs/qwen3-0.6b-ecommerce-es/adapter \
  --private false
```

El script copia la model card desde `model_card/README.md` si no existe una en el adapter.

## Publicar en GitHub

No subas checkpoints grandes a GitHub. Sube código, configs y dataset semilla. Sube los pesos del adapter a Hugging Face.

```bash
git init
git add .
git commit -m "Spanish ecommerce LoRA adapter training pipeline"
gh repo create TU_USUARIO/lora-ecommerce-es --source=. --private --push
```

El CI no viaja con la carpeta; para añadirlo al repo nuevo, sigue «Publicación» en el README de la raíz.

## Entregables de portfolio

- Config YAML reproducible.
- Dataset card / model card con riesgos y limitaciones.
- Evaluación antes/después con prompts de negocio.
- Adapter publicado en Hugging Face.
