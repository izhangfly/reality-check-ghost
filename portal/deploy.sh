#!/usr/bin/env bash
# Deploy the GHOST portal to the team server (reached only through the ssh alias "hetzner").
#   portal/deploy.sh               code + venv + systemd unit + (first time) secrets, then restart
#   portal/deploy.sh --page-only   re-sync docs/site/architecture-plan/index.html only (no restart needed)
# Never prints secrets: they are generated on the server into /etc/robo-portal/secrets.env (0600) and copied
# to .secrets/portal.env (0600) on this machine.
set -euo pipefail
HOST="${ROBO_SSH_HOST:-hetzner}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
APP=/opt/robo-portal
PAGE_SRC="$REPO/docs/site/architecture-plan/index.html"
SECRETS="$REPO/.secrets/portal.env"

push_page() {
  if [ ! -f "$PAGE_SRC" ]; then echo "skip: $PAGE_SRC not found"; return 0; fi
  ssh "$HOST" "install -d -m 755 $APP/pages/architecture-plan"
  rsync -q --chmod=F644 "$PAGE_SRC" "$HOST:$APP/pages/architecture-plan/index.html"
  ssh "$HOST" "chown root:root $APP/pages/architecture-plan/index.html"
  echo "architecture plan synced -> https://robo.ianzhyy.com/architecture-plan/"
}

if [ "${1:-}" = "--page-only" ]; then push_page; exit 0; fi

echo "== code -> $HOST:$APP"
ssh "$HOST" "install -d -m 755 $APP"
rsync -rlptz --delete --chmod=D755,F644 \
  --exclude __pycache__ --exclude .pytest_cache --exclude tests --exclude venv --exclude pages --exclude '*.pyc' \
  "$HERE/" "$HOST:$APP/"
push_page

echo "== server setup"
ssh "$HOST" 'bash -s' <<'REMOTE'
set -euo pipefail
APP=/opt/robo-portal
id roboportal >/dev/null 2>&1 || useradd --system --home-dir /var/lib/robo-portal --no-create-home --shell /usr/sbin/nologin roboportal
install -d -o roboportal -g roboportal -m 750 /var/lib/robo-portal /var/lib/robo-portal/files
install -d -o root -g root -m 755 /etc/robo-portal
[ -f /etc/robo-portal/portal.env ] || printf '# Non-secret settings for robo-portal.service (restart after editing)\nARCH_PLAN_PUBLIC=0\n' > /etc/robo-portal/portal.env
[ -x "$APP/venv/bin/python" ] || python3 -m venv "$APP/venv"
"$APP/venv/bin/pip" install -q --disable-pip-version-check -r "$APP/requirements.txt"
chown -R root:root "$APP"
chmod 755 "$APP/deploy.sh" 2>/dev/null || true
if [ ! -f /etc/robo-portal/secrets.env ]; then
  umask 077
  runuser -u roboportal -- env ROBO_STATE_DIR=/var/lib/robo-portal "$APP/venv/bin/python" "$APP/manage.py" init \
    > /etc/robo-portal/secrets.env.tmp
  mv /etc/robo-portal/secrets.env.tmp /etc/robo-portal/secrets.env
  chmod 600 /etc/robo-portal/secrets.env
  echo "secrets generated in /etc/robo-portal/secrets.env (0600)"
fi
install -m 644 "$APP/robo-portal.service" /etc/systemd/system/robo-portal.service
systemctl daemon-reload
systemctl enable -q robo-portal
systemctl restart robo-portal
for i in $(seq 1 20); do curl -fsS -o /dev/null http://127.0.0.1:8970/api/health 2>/dev/null && break; sleep 0.5; done
printf 'robo-portal: %s, health: ' "$(systemctl is-active robo-portal)"
curl -fsS http://127.0.0.1:8970/api/health; echo
REMOTE

echo "== secrets copy on this machine"
remote_sum=$(ssh "$HOST" "sha256sum /etc/robo-portal/secrets.env | cut -d' ' -f1")
local_sum=$( [ -f "$SECRETS" ] && shasum -a 256 "$SECRETS" | cut -d' ' -f1 || echo none)
if [ "$remote_sum" != "$local_sum" ]; then
  mkdir -p "$(dirname "$SECRETS")"; chmod 700 "$(dirname "$SECRETS")"
  ( umask 077; ssh "$HOST" "cat /etc/robo-portal/secrets.env" > "$SECRETS.tmp" && mv "$SECRETS.tmp" "$SECRETS" )
  chmod 600 "$SECRETS"
  echo "updated $SECRETS (0600)"
else
  echo "$SECRETS is current"
fi
echo "done: https://robo.ianzhyy.com/"
