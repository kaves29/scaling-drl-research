#!/usr/bin/env bash
# A 20 s video of one finished run's final policy on held-out layouts, with the actor/critic panel. STUDIES = run folder name.
set -euo pipefail
source scripts/app/nrp/bootstrap.sh app
export XLA_PYTHON_CLIENT_PREALLOCATE=false
run=/data/app-study/results/echocritic_app_official_exp1/$STUDIES
# The success rate shown under the video is the run's own last held-out evaluation, read from its W&B summary.
caption=$("$PYTHON" - "$STUDIES" <<'PY'
import sys, wandb
runs = wandb.Api().runs(f"{__import__('os').environ['WANDB_ENTITY']}/echocritic_app_official_exp1", {"display_name": sys.argv[1]})
rate = [r.summary["eval/avg_success"] for r in runs if r.state == "finished"][0]
print(f"Final policy after 500,000 steps of training. Success on its 50 held-out test episodes: {rate:.0%}.")
PY
)
"$PYTHON" scripts/app/record.py --out /data/app-study/videos --run "$run" --assets /data/app-study/assets \
  --episodes 20 --seconds 20 --caption "$caption"
