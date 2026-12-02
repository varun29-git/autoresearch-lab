#!/usr/bin/env bash
# Install the reviewed source bundle on a dedicated, approved Ubuntu CPU host.
# Credentials, task registries and deployment configuration are supplied outside Git.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq docker.io python3-venv curl ca-certificates gnupg jq
install -d -m 0755 /usr/share/keyrings /opt/ci1-sandbox /var/lib/ci1-sandbox
curl -fsSL https://gvisor.dev/archive.key | gpg --dearmor --yes -o /usr/share/keyrings/gvisor-archive-keyring.gpg
echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/gvisor-archive-keyring.gpg] https://storage.googleapis.com/gvisor/releases release main' > /etc/apt/sources.list.d/gvisor.list
apt-get update -qq
apt-get install -y -qq runsc
runsc install
systemctl restart docker
python3 -m venv /opt/ci1-sandbox/venv
/opt/ci1-sandbox/venv/bin/pip install --disable-pip-version-check fastapi==0.165.0 uvicorn==0.55.0 jsonschema==4.26.0
# Optional repository-shell adapter lives in its own environment. The active
# grading path uses networkless Docker workers; SWE-ReX is not exposed yet.
python3 -m venv /opt/ci1-sandbox/swerex
/opt/ci1-sandbox/swerex/bin/pip install --disable-pip-version-check swe-rex==1.4.0
docker pull python:3.12-slim
docker image inspect python:3.12-slim --format '{{index .RepoDigests 0}}' > /var/lib/ci1-sandbox/code-image.txt
code_image=$(cat /var/lib/ci1-sandbox/code-image.txt)
# A hard requirement: there is no plain-runc fallback if isolation fails.
docker run --rm --runtime=runsc --network=none --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --user=65532:65532 --cpus=1 --memory=4g \
  --pids-limit=64 "$code_image" python3 -I -c 'print("isolated-runtime-ready")'
tar -xf /home/ubuntu/ci1-sandbox-bundle.tar -C /opt/ci1-sandbox
install -m 0600 /home/ubuntu/ci1-sandbox-tokens.json /var/lib/ci1-sandbox/tokens.json
install -m 0600 /home/ubuntu/ci1-sandbox-tls.key /var/lib/ci1-sandbox/tls.key
install -m 0644 /home/ubuntu/ci1-sandbox-tls.crt /var/lib/ci1-sandbox/tls.crt
cat > /var/lib/ci1-sandbox/service.env <<EOF
CI1_TASK_REGISTRY=/opt/ci1-sandbox/tasks.jsonl
CI1_SANDBOX_TOKEN_FILE=/var/lib/ci1-sandbox/tokens.json
CI1_CODE_IMAGE=$code_image
CI1_CODE_WORKERS=16
EOF
chmod 0600 /var/lib/ci1-sandbox/service.env
cat > /etc/systemd/system/ci1-sandbox.service <<'EOF'
[Unit]
Description=CI1 authenticated CPU environment gateway
After=network-online.target docker.service
Requires=docker.service
[Service]
Type=simple
WorkingDirectory=/opt/ci1-sandbox
EnvironmentFile=/var/lib/ci1-sandbox/service.env
ExecStart=/opt/ci1-sandbox/venv/bin/python -m uvicorn agent_rl.sandbox_gateway:from_environment --factory --host 0.0.0.0 --port 443 --workers 1 --limit-concurrency 128 --timeout-keep-alive 10 --ssl-certfile /var/lib/ci1-sandbox/tls.crt --ssl-keyfile /var/lib/ci1-sandbox/tls.key --no-access-log
Restart=on-failure
RestartSec=5
LimitNOFILE=8192
UMask=0077
NoNewPrivileges=true
[Install]
WantedBy=multi-user.target
EOF
/opt/ci1-sandbox/venv/bin/pip freeze > /var/lib/ci1-sandbox/python-lock.txt
/opt/ci1-sandbox/swerex/bin/pip freeze > /var/lib/ci1-sandbox/swerex-lock.txt
dpkg-query -W docker.io runsc > /var/lib/ci1-sandbox/system-lock.txt
systemctl daemon-reload
systemctl enable --now ci1-sandbox
rm -f /home/ubuntu/ci1-sandbox-tokens.json /home/ubuntu/ci1-sandbox-tls.key
echo 'CPU sandbox service installed; training has not been started.'
