#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Uso: $0 <project-dir> <github-user-or-org> <repo-name> [private|public]"
  exit 1
fi

PROJECT_DIR="$1"
OWNER="$2"
REPO="$3"
VISIBILITY="${4:-public}"

cd "$PROJECT_DIR"

# El repositorio nuevo no hereda el .gitignore del monorepo: un `git init` dentro
# de una subcarpeta solo lee los .gitignore de su propio árbol, y los proyectos no
# tienen uno. Con `git add .` se subían el .env (HF_TOKEN incluido), la caché de
# modelos de .cache/huggingface y los datos de qdrant_storage/ o grafana_storage/,
# a un repo público por defecto. Lo que se sube es lo que el monorepo versionaría
# desde esta carpeta: lo ya versionado y lo nuevo que su .gitignore no excluye.
if [ -e .git ]; then
  echo "Error: $PROJECT_DIR ya es un repositorio git (.git); este script lo crea desde cero." >&2
  exit 1
fi
if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  echo "Error: $PROJECT_DIR no está dentro del monorepo; su .gitignore es el que decide qué se sube." >&2
  exit 1
fi

FILES="$(mktemp)"
trap 'rm -f "$FILES"' EXIT
git ls-files -z --cached --others --exclude-standard -- . |
  while IFS= read -r -d '' path; do
    # Un fichero versionado que se ha borrado sigue en el índice del monorepo.
    if [ -e "$path" ]; then
      printf '%s\0' "$path"
    fi
  done >"$FILES"
if [ ! -s "$FILES" ]; then
  echo "Error: no hay ficheros que subir en $PROJECT_DIR." >&2
  exit 1
fi

git init
git add --pathspec-from-file="$FILES" --pathspec-file-nul
git commit -m "Initial portfolio project skeleton"

if command -v gh >/dev/null 2>&1; then
  gh repo create "$OWNER/$REPO" --source=. --remote=origin --"$VISIBILITY" --push
else
  echo "Crea el repo en GitHub y luego ejecuta:"
  echo "git remote add origin git@github.com:$OWNER/$REPO.git"
  echo "git push -u origin main"
fi
