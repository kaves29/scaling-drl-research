#!/usr/bin/env bash
# Inside a fresh ubuntu24.04 pod, from main/: system packages and the Python environment(s) on local disk.
#     source scripts/app/nrp/bootstrap.sh app|radio
set -euo pipefail
python3.12 -m venv /opt/uv && /opt/uv/bin/pip install -q uv
/opt/uv/bin/uv venv -q --python /usr/bin/python3.12 /opt/env
/opt/uv/bin/uv pip install -q --python /opt/env/bin/python --index-strategy unsafe-best-match -r requirements-app.txt
export PYTHON=/opt/env/bin/python
if [ "${1:-app}" = radio ]; then
  /opt/uv/bin/uv venv -q --python /usr/bin/python3.12 /opt/radio
  /opt/uv/bin/uv pip install -q --python /opt/radio/bin/python -r requirements-app-radio.txt
  export RADIO_PYTHON=/opt/radio/bin/python
fi
