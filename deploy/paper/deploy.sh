#!/usr/bin/env bash
# Back up the database, then run the paper instance on an image that is already built:
#   deploy.sh <image tag>
set -euo pipefail
export PRINTER_TAG=${1:?image tag}
cd "$(dirname "${BASH_SOURCE[0]}")"

docker exec -u printer printer-paper /app/.venv/bin/python -I -c '
import sqlite3, time
path = f"/home/printer/.printer/backups/pre-deploy-{int(time.time())}.db"
with sqlite3.connect(path) as out:
    sqlite3.connect("file:/home/printer/.printer/printer.db?mode=ro", uri=True).backup(out)
print("database backed up to", path)'

docker compose --project-directory . -p printer-paper \
  -f ../../docker-compose.yml -f compose.paper.yml up -d --no-build
