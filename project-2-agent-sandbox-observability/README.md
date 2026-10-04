# Proyecto 2 — Agente sandbox con observabilidad

Agente que selecciona una skill y la ejecuta dentro de un contenedor Docker efímero con políticas restrictivas: usuario no-root, root filesystem read-only, red desactivada por defecto, límites de CPU/RAM, `cap_drop=ALL`, `no-new-privileges` y timeout.

Incluye trazas OpenTelemetry y backend Jaeger para visualizar cada paso: plan -> ejecución -> resultado.

## Arquitectura

```text
Cliente/CLI -> Planner HF o RulePlanner
             -> Skill Registry YAML
             -> Policy Validator
             -> Docker Runner sandbox
             -> OpenTelemetry spans -> OTel Collector -> Jaeger
```

## Modelos Hugging Face

- Planner opcional: `Qwen/Qwen3-0.6B` o `Qwen/Qwen2.5-1.5B-Instruct`.
- Skill de sentimiento: pipeline Transformers dentro de `agent-hf-runtime:local`.

Por defecto el planner usa reglas para que los tests no descarguen modelos. Para activar HF:

```bash
export PLANNER_BACKEND=hf
export PLANNER_MODEL=Qwen/Qwen3-0.6B
```

## Arranque local

```bash
cd project-2-agent-sandbox-observability
cp .env.example .env
make setup
make up-observability
make build-runtime
make run TASK="Analiza el sentimiento de: Me encanta el envío rápido"
```

Jaeger UI: `http://localhost:16686`.

API local:

```bash
make api
curl -X POST http://localhost:8010/run \
  -H 'Content-Type: application/json' \
  -d '{"task":"Cuenta palabras de /work/input.txt"}'
```

## Tests

```bash
make test
make lint
```

Test de integración real con Docker:

```bash
DOCKER_INTEGRATION=1 make test
```

El CI está en la raíz del monorepo (`.github/workflows/ci.yml`): en cada push y PR ejecuta `ruff check .`, `pytest` y `python -m compileall` con Python 3.11. Sin `DOCKER_INTEGRATION=1` el test de integración se salta, también en CI: necesita la imagen `agent-hf-runtime:local` (`make build-runtime`), así que se ejecuta a mano con el comando de arriba.

## Publicar en GitHub

```bash
git init
git add .
git commit -m "Sandboxed HF agent with observability"
gh repo create TU_USUARIO/agent-sandbox-observability --source=. --private --push
```

El CI no viaja con la carpeta; para añadirlo al repo nuevo, sigue «Publicación» en el README de la raíz.

## Publicar demo en Hugging Face Spaces

Hugging Face Spaces no está pensado para ejecutar Docker-in-Docker privilegiado. El Space demo se sube en `SANDBOX_BACKEND=mock`: muestra planificación, validación de políticas y trazas, pero no ejecuta contenedores reales. El sandbox real se demuestra en local con Docker Desktop/WSL2.

```bash
export HF_TOKEN="hf_xxx"
python scripts/hf_upload_space.py --repo-id TU_USUARIO/agent-sandbox-demo --private false
```

## Mensaje honesto para portfolio

Docker mejora el aislamiento, pero no es una frontera de seguridad absoluta frente a código hostil avanzado. Para producción, migraría el runner a gVisor/Kata Containers, workers rootless o Kubernetes con políticas Pod Security y seccomp/AppArmor.


### Validaciones locales

La política rechaza shells también por ruta absoluta. El timeout debe estar entre 1 y 120 segundos; CPU debe ser finita, positiva y como máximo 4 por defecto (configurable en ContainerPolicy). El planificador por reglas no importa PyTorch ni Transformers.
