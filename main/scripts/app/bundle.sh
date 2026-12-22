#!/usr/bin/env bash
# Packs the committed code that the application study needs into one archive that runs without the repository:
#     bash scripts/app/bundle.sh /abs/app_study.tar.gz
# On the cluster: tar xzf app_study.tar.gz && cd app_study && bash scripts/app/preflight.sh
# The scripts do not work as single files; they need the folders next to them. COMMIT records the code version.
set -euo pipefail
OUT="${1:?give the archive to write, e.g. /abs/app_study.tar.gz}"
cd "$(dirname "$0")/../.."
if [ -n "$(git status --porcelain -- .)" ]; then
  echo "[bundle] FAIL: commit the changes in $PWD first" >&2; exit 1
fi
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
git archive --prefix=app_study/ HEAD run.py analysis application configs experiments scale_rl scripts/app utils \
  requirements-app.txt requirements-app-radio.txt docs/application_study.md | tar x -C "$TMP"
git rev-parse HEAD > "$TMP/app_study/COMMIT"
tar czf "$OUT" -C "$TMP" app_study
echo "[bundle] $OUT: $(du -h "$OUT" | cut -f1), commit $(git rev-parse --short HEAD)"
