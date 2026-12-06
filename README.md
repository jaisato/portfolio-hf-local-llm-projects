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

## Pendiente: torch de las imágenes Docker

`project-1-secure-rag/Dockerfile` y `project-2-agent-sandbox-observability/runtime/Dockerfile.hf` parten de
`pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime`, y `torch>=2.3` en los `pyproject.toml` no obliga a actualizarlo.
`pip-audit` da nueve avisos para torch 2.8.0, entre ellos el salto del unpickler `weights_only` de `torch.load`
(PYSEC-2026-2286 y PYSEC-2026-1856, corregidos en 2.10.0) y PYSEC-2025-194 (`torch.jit.script`, corregido en
2.13.0); 2.13.0 es la primera versión sin avisos. No se ha cambiado todavía porque las imágenes nuevas no son
un cambio de etiqueta (comprobado el 2026-11-15 en los metadatos de Docker Hub, sin construirlas):

- Para torch 2.13.0, 2.14.0 y 2.14.1 solo hay etiquetas `-cuda12.6-cudnn9-runtime`, `-cuda13.0-cudnn9-runtime` y
  `-cuda13.2-cudnn9-runtime` (ninguna 12.8 o 12.9). Con las de CUDA 13 hace falta un driver que la soporte.
- Son Ubuntu 24.04 con el Python 3.12 del sistema (`python-is-python3`) y los paquetes en
  `/usr/local/lib/python3.12`: `/usr/lib/python3.12/EXTERNALLY-MANAGED` existe, así que `pip install` falla
  sin `ENV PIP_BREAK_SYSTEM_PACKAGES=1` o un entorno virtual con `--system-site-packages`.
- Traen el usuario `ubuntu` con UID 1000: el `useradd -u 1000 sandbox` de `Dockerfile.hf` falla si antes no se
  hace `userdel --remove ubuntu` (el runner ejecuta las herramientas como `1000:1000`).

La migración es cambiar la base en los dos Dockerfiles con esos dos ajustes, subir el suelo a `torch>=2.13.0`
en los tres `pyproject.toml` y en `runtime/requirements-runtime.txt`, y construir y probar las dos imágenes
en la GPU local. Hay una tercera base, más antigua: el Dockerfile que `project-1-secure-rag/scripts/hf_upload_space.py`
escribe para el Space parte de `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` y hay que migrarlo con las otras dos.

## Publicación

- GitHub: sube cada carpeta como repo independiente para que el portfolio sea claro. El CI no viaja con la carpeta: copia `.github/workflows/ci.yml` en el repo nuevo y quita la matriz de proyectos (`strategy`, `working-directory`, `cache-dependency-path` y `defaults`); los valores por defecto del reutilizable ya sirven para un repo con un solo proyecto.
- Hugging Face:
  - Proyecto 1: Space Docker demo con Qdrant local mode.
  - Proyecto 2: Space Docker en modo demo/mock; el sandbox real requiere Docker daemon local.
  - Proyecto 3: repositorio de modelo con los pesos LoRA y model card.

## Licencia

[MIT](LICENSE).
