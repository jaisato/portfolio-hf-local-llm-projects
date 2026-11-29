# Proyecto 1 — Secure RAG con FastAPI + Qdrant + Hugging Face

API de Retrieval-Augmented Generation para preguntar sobre documentos internos. Está diseñada para mostrar buenas prácticas de MLOps y seguridad: despliegue reproducible, egress offline, citas de fuentes, métricas Prometheus, dashboard Grafana y tests.

## Arquitectura

```text
Cliente -> FastAPI /ask
              |-> Guardrails básicos
              |-> SentenceTransformer embeddings
              |-> Qdrant vector search
              |-> Prompt con contexto citado
              |-> Qwen/Qwen2.5-1.5B-Instruct local
              |-> Respuesta + fuentes + métricas
```

## Modelos por defecto

- LLM: `Qwen/Qwen2.5-1.5B-Instruct`
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`

El contenedor de producción se ejecuta con `HF_HUB_OFFLINE=1` y `TRANSFORMERS_OFFLINE=1`. Primero descarga los modelos con `make pull-models`.

## Arranque rápido en WSL2

```bash
cd project-1-secure-rag
cp .env.example .env
make setup
make pull-models
make up
```

En otra terminal:

```bash
make ingest
make ask QUESTION="¿Cuál es la política de devoluciones?"
```

Reingestar es idempotente: los ids de los puntos dependen de la ruta relativa a
`DOCS_ROOT`, así que la CLI del host y la API del contenedor escriben los mismos
puntos. Al ingerir `DOCS_ROOT` o una subcarpeta se eliminan los puntos de ficheros
borrados o vaciados en ese subárbol, incluidos los restos de versiones anteriores
(rutas relativas al cwd o absolutas de otro montaje que contengan `/data/docs/`;
ajustable con `LEGACY_DOCS_SUFFIX`). Para cualquier otro resto antiguo, recrea el
índice desde cero:

```bash
make reset-index   # = python scripts/ingest.py --docs-path data/docs --reset
```

Servicios:

- API: `http://localhost:8000`
- Métricas: `http://localhost:8000/metrics`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000` (`admin/admin`)
- Qdrant: `http://qdrant:6333` dentro de Docker y `http://localhost:6333` desde el host (lo usan `make ingest` y `make ask`)

Todos los puertos se publican solo en `127.0.0.1`: Qdrant no tiene autenticación, `/ingest` tampoco y Grafana usa `admin/admin`, así que no deben quedar accesibles desde la red local.

Los cuatro servicios están en `rag_internal`, una red `internal: true` sin salida a Internet, y Docker no publica los puertos de un contenedor que solo está en redes internas. Por eso los publica el servicio `gateway` (nginx en modo `stream`, `configs/gateway/nginx.conf`), el único que está además en la red `edge`: recibe en `127.0.0.1` y reenvía cada conexión al servicio por la red interna. La API sigue sin salida a Internet, que es lo que comprueba `make security-egress`.

## Tests

```bash
make test
make lint
```

Test de egress real dentro del contenedor:

```bash
make security-egress
```

El CI está en la raíz del monorepo (`.github/workflows/ci.yml`): en cada push y PR ejecuta `ruff check .`, `pytest` y `python -m compileall` con Python 3.11. Los tests usan dobles y Qdrant en memoria, así que no descargan modelos ni levantan servicios. `make security-egress` necesita el contenedor levantado y se ejecuta a mano.

## Publicar como repo GitHub

```bash
cd project-1-secure-rag
git init
git add .
git commit -m "Secure RAG with Hugging Face and Qdrant"
gh repo create TU_USUARIO/secure-rag-hf-qdrant --source=. --private --push
```

El CI no viaja con la carpeta; para añadirlo al repo nuevo, sigue «Publicación» en el README de la raíz.

## Publicar demo en Hugging Face Spaces

Spaces Docker ejecuta un único contenedor, por eso el demo usa Qdrant local mode en `/data/qdrant` en vez de `docker-compose`.

```bash
export HF_TOKEN="hf_xxx"
python scripts/hf_upload_space.py --repo-id TU_USUARIO/secure-rag-hf-qdrant-space --private false
```

Tras subirlo, en Settings del Space define secrets/variables si quieres cambiar modelos:

```text
LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
QDRANT_MODE=local
```

## Notas de portfolio

Incluye en el README final capturas de:

1. `/ask` devolviendo fuentes.
2. Prometheus/Grafana con latencia y número de preguntas.
3. Test de egress fallando correctamente cuando intenta salir a Internet.


### Validaciones locales

La fragmentación rechaza tamaños no positivos y solapamientos negativos o mayores o iguales al tamaño. Las importaciones de los modelos se realizan al utilizarlos, por lo que las pruebas con dobles no cargan PyTorch ni Transformers.
