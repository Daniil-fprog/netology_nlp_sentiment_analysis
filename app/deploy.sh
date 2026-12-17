#!/usr/bin/env bash
# Called from the app directory by GitHub Actions.
set -euo pipefail

: "${DEPLOY_HOST:?Missing DEPLOY_HOST}" "${DEPLOY_USER:?Missing DEPLOY_USER}"
: "${DEPLOY_PATH:?Missing DEPLOY_PATH}" "${DEPLOY_PORT:=22}"
: "${DEPLOY_SSH_KEY:?Missing DEPLOY_SSH_KEY}" "${DEPLOY_KNOWN_HOSTS:?Missing DEPLOY_KNOWN_HOSTS}"
: "${RUNNER_TEMP:?}" "${GITHUB_SHA:?}"
[[ $DEPLOY_HOST =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ &&
   $DEPLOY_USER =~ ^[a-zA-Z_][a-zA-Z0-9_-]*$ &&
   $DEPLOY_PORT =~ ^[1-9][0-9]{0,4}$ && $DEPLOY_PORT -le 65535 &&
   $DEPLOY_PATH =~ ^/[a-zA-Z0-9_./-]+$ && $GITHUB_SHA =~ ^[0-9a-f]{40}$ ]] ||
  { echo 'Invalid SSH settings, absolute deployment path or revision' >&2; exit 1; }

umask 077
keys=$(mktemp -d "$RUNNER_TEMP/ssh.XXXXXXXX")
trap 'rm -f "$keys/id" "$keys/known_hosts"; rmdir "$keys"' EXIT
printf '%s\n' "$DEPLOY_SSH_KEY" | tr -d '\r' > "$keys/id"
printf '%s\n' "$DEPLOY_KNOWN_HOSTS" > "$keys/known_hosts"
unset DEPLOY_SSH_KEY DEPLOY_KNOWN_HOSTS
remote() {
  ssh -T -p "$DEPLOY_PORT" -i "$keys/id" -o IdentitiesOnly=yes -o BatchMode=yes \
    -o ConnectTimeout=20 -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$keys/known_hosts" \
    "$DEPLOY_USER@$DEPLOY_HOST" "$@"
}

release="$DEPLOY_PATH/releases/$GITHUB_SHA"
remote "cd '$DEPLOY_PATH' && test -s .env && test -s model_artifacts/manifest.json && docker compose version && mkdir -p '$release'"
remote 'docker load' < "$RUNNER_TEMP/backend.tar.gz"
tar -cf - docker-compose.yml compose.deploy.yml | remote "tar -xf - -C '$release'"
remote "bash -se -- '$DEPLOY_PATH' '$GITHUB_SHA'" <<'REMOTE'
set -euo pipefail
export DEPLOY_PATH="$1"
cd "$DEPLOY_PATH"
compose() {
  local revision=$1
  shift
  RELEASE_SHA="$revision" docker compose -p sentiment-classification --env-file "$DEPLOY_PATH/.env" \
    -f "releases/$revision/docker-compose.yml" -f "releases/$revision/compose.deploy.yml" "$@"
}
start_release() {
  compose "$1" up -d --no-build --pull never --wait --wait-timeout 600 backend
}

# Check the selected weights before replacing the running container.
compose "$2" config --quiet
docker run --rm --network none \
  --mount "type=bind,src=$DEPLOY_PATH/model_artifacts,dst=/app/model_artifacts,readonly" \
  "sentiment-classification-backend:$2" python -c \
  'from app.services.sentiment_service import get_sentiment_predictor; print(get_sentiment_predictor().name)'

if start_release "$2"; then
  printf '%s\n' "$2" > .current-revision.tmp
  mv .current-revision.tmp .current-revision
else
  echo 'Deployment failed readiness check.' >&2
  if [[ -s .current-revision ]]; then
    previous=$(cat .current-revision)
    [[ $previous =~ ^[0-9a-f]{40}$ ]] || exit 1
    echo "Restoring $previous"
    start_release "$previous"
  fi
  exit 1
fi
REMOTE
