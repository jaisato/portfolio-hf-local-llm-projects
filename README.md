# Portfolio HF Local LLM Projects

Monorepo con tres proyectos técnicos listos para ejecutar en Windows 11 Pro + WSL2 + Docker Desktop + NVIDIA GPU:

1. `project-1-secure-rag` — API RAG segura con FastAPI, Qdrant, métricas y modelos de Hugging Face.
2. `project-2-agent-sandbox-observability` — agente con ejecución de skills en contenedores aislados y trazas OpenTelemetry.
3. `project-3-lora-domain-adapter-es` — adaptación LoRA/QLoRA de un LLM pequeño para dominio e-commerce en español.

## Supuestos de hardware

Pensado para portátil tipo ASUS ROG Strix 16 con 64 GB RAM DDR5, Windows 11 Pro, Docker Desktop sobre WSL2 y GPU NVIDIA RTX 4070 Laptop o similar. Los modelos por defecto están elegidos para funcionar con 8 GB de VRAM, usando cuantización de 4 bits cuando procede.

## Flujo recomendado

```bash
# En WSL2, desde la carpeta donde descomprimas este monorepo
cd portfolio-hf-local-llm-projects

# Revisa la guía global
cat SETUP_WSL2_DOCKER_HF.md

# Entra en un proyecto
cd project-1-secure-rag
cp .env.example .env
make setup
make pull-models
make up
```

Cada proyecto tiene su propio `README.md`, `Makefile` y tests.

## CI

Hay un único workflow, `.github/workflows/ci.yml`, en la raíz del monorepo: GitHub solo lee los workflows de ahí. En cada push y PR ejecuta, para cada proyecto por separado (una matriz con `working-directory`), `ruff check .`, `pytest` y `python -m compileall` con Python 3.11, usando el workflow reutilizable `python-ci` de `jaisato/.github`. No usa GPU, no descarga modelos y no necesita secretos. Lo que sí los necesita (entrenar y evaluar el LoRA, el test de integración con Docker, el test de egress dentro del contenedor) se ejecuta a mano, como explica el README de cada proyecto.

## Modelos por defecto

- RAG y agente: `Qwen/Qwen2.5-1.5B-Instruct` para generación local y `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` para embeddings.
- LoRA: `Qwen/Qwen3-0.6B` para entrenamiento rápido de adapter en español.

Puedes cambiarlos en `.env` o en `configs/*.yaml`.

## Publicación

- GitHub: sube cada carpeta como repo independiente para que el portfolio sea claro. El CI no viaja con la carpeta: copia `.github/workflows/ci.yml` en el repo nuevo y quita la matriz de proyectos (`strategy`, `working-directory`, `cache-dependency-path` y `defaults`); los valores por defecto del reutilizable ya sirven para un repo con un solo proyecto.
- Hugging Face:
  - Proyecto 1: Space Docker demo con Qdrant local mode.
  - Proyecto 2: Space Docker en modo demo/mock; el sandbox real requiere Docker daemon local.
  - Proyecto 3: repositorio de modelo con los pesos LoRA y model card.
