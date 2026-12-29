"""Print one Kubernetes indexed Job of the Exp3 online pilot for NRP. Applies nothing.

    python infra/nrp/exp3_online.py train|exam-exp1|exam-new --sha COMMIT --namespace NS > job.yaml

exam-exp1 reads Experiment 1 runs from the app volume: give their folders with --runs.
"""

import argparse
import re
import string

from exp3_pilot3 import APP_PVC, BAD_NODES, GPUS, IMAGE, US

ROOT = "/data/exp3-online"
TASKS = 24  # environments x critic sizes x seeds of exp3_online_jobs
JOB = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: exp3-online-$MODE
  namespace: $NAMESPACE
spec:
  completionMode: Indexed
  completions: $PODS
  parallelism: $PARALLEL
  backoffLimitPerIndex: 6
  # Two writers on one state folder destroyed a checkpoint on CephFS before.
  podReplacementPolicy: Failed
  template:
    spec:
      restartPolicy: Never
      terminationGracePeriodSeconds: 600
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
              - {key: kubernetes.io/arch, operator: In, values: ['amd64']}
              - {key: topology.kubernetes.io/region, operator: In, values: [$REGIONS]}
              - {key: kubernetes.io/hostname, operator: NotIn, values: [$BAD]}
              - {key: nvidia.com/gpu.product, operator: In, values: [$GPUS]}
      containers:
      - name: exp3
        image: $IMAGE
        command: ["/bin/bash", "-c"]
        args:
        - |
          set -euo pipefail
          export DEBIAN_FRONTEND=noninteractive
          apt-get update -qq
          apt-get install -y -qq --no-install-recommends ca-certificates git python3.12 python3.12-venv libegl1 libgl1 libglfw3 libx11-6 libxext6 >/dev/null
          git clone -q https://github.com/kaves29/scaling-drl-research /opt/repo
          git -C /opt/repo checkout -q --detach $SHA
          python3.12 -m venv /opt/env
          /opt/env/bin/pip install -q --no-cache-dir -r /opt/repo/main/requirements.txt "jax[cuda12-pip]==0.4.34"
          # A node with a broken GPU must fail here, not train on the CPU.
          /opt/env/bin/python -c 'import jax; assert jax.default_backend() == "gpu"'
          exec bash /opt/repo/main/infra/delta/exp3_online.sbatch /opt/repo /opt/env/bin/python $RESULTS $SHA $MODE --index "$$JOB_COMPLETION_INDEX" --pack $PACK --cores $CPUS$RUNS
        env:
        - {name: PYTHONUNBUFFERED, value: "1"}
        - {name: WANDB_MODE, value: offline}
        - {name: EXP12_JAX_CACHE_DIR, value: /tmp/jax_cache}
        resources:
          requests: {cpu: "$CPUS", memory: 40Gi, ephemeral-storage: 30Gi, nvidia.com/gpu: 1}
          limits: {cpu: "$CPUS", memory: 48Gi, ephemeral-storage: 30Gi, nvidia.com/gpu: 1}
        volumeMounts:
        - {name: app, mountPath: /data}
      volumes:
      - {name: app, persistentVolumeClaim: {claimName: $APP_PVC}}
"""


def render(mode, sha, namespace, runs=(), pack=1, parallel=4, cpus=8):
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("--sha needs the full commit")
    if mode == "exam-exp1" and not runs:
        raise SystemExit("exam-exp1 needs --runs")

    def quoted(values):
        return ", ".join(map(repr, values))

    return string.Template(JOB).substitute(
        MODE=mode,
        SHA=sha,
        NAMESPACE=namespace,
        PODS=-(-TASKS // pack),
        PARALLEL=parallel,
        PACK=pack,
        CPUS=cpus,
        REGIONS=quoted(US),
        BAD=quoted(BAD_NODES),
        GPUS=quoted(GPUS),
        IMAGE=IMAGE,
        APP_PVC=APP_PVC,
        RESULTS=f"{ROOT}/results-{sha[:8]}",
        RUNS=" --runs " + " ".join(runs) if runs else "",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("train", "exam-exp1", "exam-new"))
    parser.add_argument("--sha", required=True, help="approved commit of this branch")
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--runs", nargs="+", default=(), help="Exp1 folders on the PVC")
    parser.add_argument("--pack", type=int, default=1, help="tasks sharing one GPU")
    parser.add_argument("--parallel", type=int, default=4, help="pods at once")
    parser.add_argument("--cpus", type=int, default=8)
    print(render(**vars(parser.parse_args())), end="")
