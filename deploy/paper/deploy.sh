#!/usr/bin/env bash
# Deploy the image CI built for one commit to the paper instance. Run as root:
#   deploy.sh <full commit SHA> <CI docker socket>
# Backs up the database, loads the image from CI's daemon (no build here), installs
# the compose files of that commit and recreates the container. The data volume and
# the env file are left as they are.
set -euo pipefail

sha=${1:?full commit SHA}
ci_socket=${2:?CI docker socket path}
[[ $sha =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit SHA: $sha" >&2; exit 1; }
[[ -S $ci_socket ]] || { echo "no docker socket at $ci_socket" >&2; exit 1; }

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dest=${PRINTER_DEPLOY_DIR:-/opt/printer-paper}
tag=${sha:0:7}
image=printer-paper:$tag
git=(git -c safe.directory="$repo" -C "$repo")

"${git[@]}" cat-file -e "$sha^{commit}"

docker -H "unix://$ci_socket" save "$image" | docker load
built=$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image" |
  sed -n 's/^BUILD_SHA=//p')
[[ $built == "$sha" ]] || { echo "$image was built from $built, not $sha" >&2; exit 1; }

previous=$(docker inspect --format '{{.Config.Image}}' printer-paper 2>/dev/null || true)
if [[ -n $previous ]]; then
  docker exec -u printer printer-paper /app/.venv/bin/python -I -c '
import sqlite3, time
src = sqlite3.connect("file:/home/printer/.printer/printer.db?mode=ro", uri=True)
path = f"/home/printer/.printer/backups/pre-deploy-{int(time.time())}.db"
with sqlite3.connect(path) as out:
    src.backup(out)
print("database backed up to", path)'
fi

install -d "$dest"
for file in docker-compose.yml deploy/paper/compose.paper.yml deploy/paper/paper-only-entrypoint.py; do
  "${git[@]}" show "$sha:$file" >"$dest/$(basename "$file").new"
  mv "$dest/$(basename "$file").new" "$dest/$(basename "$file")"
  chmod 0644 "$dest/$(basename "$file")"
done
printf 'PRINTER_TAG=%s\n' "$tag" >"$dest/deploy.env"

docker compose --project-directory "$dest" -p printer-paper --env-file "$dest/deploy.env" \
  -f "$dest/docker-compose.yml" -f "$dest/compose.paper.yml" up -d --no-build
docker -H "unix://$ci_socket" image rm "$image" >/dev/null
echo "deployed $image (was ${previous:-nothing}); roll back with PRINTER_TAG=${previous#*:}"
