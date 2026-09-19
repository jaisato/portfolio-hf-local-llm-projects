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

git init
git add .
git commit -m "Initial portfolio project skeleton"

if command -v gh >/dev/null 2>&1; then
  gh repo create "$OWNER/$REPO" --source=. --remote=origin --"$VISIBILITY" --push
else
  echo "Crea el repo en GitHub y luego ejecuta:"
  echo "git remote add origin git@github.com:$OWNER/$REPO.git"
  echo "git push -u origin main"
fi
