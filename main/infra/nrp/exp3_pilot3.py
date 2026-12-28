"""Print one Kubernetes Job of Exp3 Pilot 3 for NRP. Applies nothing.

    python infra/nrp/exp3_pilot3.py copy|screen|a|b --sha FULL_COMMIT --namespace NS > job.yaml

The waves run one after the other (docs/exp3_pilot3_submission.md, NRP section): Kubernetes has no
job dependencies, and a pod that waits for the wave before it would hold an idle GPU.
"""

import argparse
import re
import string

APP_PVC = "echocritic-app"
STAGING_PVC = "echocritic-exp2-continuation-20261129-west"  # the Globus pod can write it
ROOT = "/data/exp3-pilot3"
EXP2_SHA = "954b51e4cd58634e3f1b68535f73760e0818501c"
IMAGE = (
    "docker.io/nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04"
    "@sha256:8aef630a54bc5c5146ae5ce68e6af5caa3df0fb690bb91544175c91f307e4356"
)
BAD_NODES = [
    "hcc-chase-shor-c4715.unl.edu",  # broken GPU plugin
    "nautilus-it-gpu04.fullerton.edu",  # these three do not honour CephFS file locks
    "gpu-04.nrp.mghpcc.org",
    "cph-dgx-node8.humboldt.edu",
    "k8s-haosu-09.sdsc.optiputer.net",  # these four left Ready 26 to 108 times in 48 h (2026-12-26)
    "k8s-haosu-11.sdsc.optiputer.net",
    "k8s-haosu-12.sdsc.optiputer.net",
    "k8s-haosu-23.sdsc.optiputer.net",
]
GPUS = [
    "NVIDIA-A10",
    "NVIDIA-L4",
    "NVIDIA-L40",
    "NVIDIA-L40S",
    "NVIDIA-GeForce-RTX-3090",
    "NVIDIA-GeForce-RTX-4090",
    "NVIDIA-RTX-A5000",
    "NVIDIA-RTX-4000-Ada-Generation",
    "NVIDIA-RTX-5000-Ada-Generation",
    "NVIDIA-TITAN-RTX",
    "Quadro-RTX-6000",
    "NVIDIA-GeForce-RTX-2080-Ti",
]  # no V100: on chi-dgx-node01 to 03 they stay below 130 W; 2 tasks did not finish in 2 h
US = ["us-west", "us-central", "us-east", "us-mountain"]
STARTS = {1: 6, 2: 4}  # containers per GPU wave; stage 1 plus stage 2 stay under 40 GPU-h
MAX_STARTS = STARTS[1]
# Screen and Test B replay the same episodes and must round alike: AMD EPYC Rome only.
CPU_LABEL = "feature.node.kubernetes.io/cpu-model."
SAME_CPU = [
    (CPU_LABEL + "vendor_id", "In", ["AMD"]),
    (CPU_LABEL + "family", "In", ["23"]),
    (CPU_LABEL + "id", "In", ["49"]),
]
NO_GPU = [("nvidia.com/gpu.product", "DoesNotExist", None)]
ANY_GPU = [("nvidia.com/gpu.product", "In", GPUS)]
# pods, GPUs, CPUs, memory request and limit, time limit of one pod in seconds, node rules
WAVES = {
    "copy": (1, 0, 1, "2Gi", "2Gi", 7200, NO_GPU),
    "screen": (1, 0, 6, "36Gi", "40Gi", 7200, NO_GPU + SAME_CPU),
    "a": (3, 1, 8, "40Gi", "48Gi", 10800, ANY_GPU),
    "b": (3, 1, 8, "40Gi", "48Gi", 10800, ANY_GPU + SAME_CPU),
}

COPY = """\
set -euo pipefail
if [ -e $ROOT/exp2/parents.sha256 ]; then echo "already copied"; exit 0; fi
mkdir -p $ROOT/exp2.partial
cp -r /staging/exp3-pilot3-exp2/. $ROOT/exp2.partial/
cd $ROOT/exp2.partial
sha256sum --quiet --strict -c parents.sha256
mv -T $ROOT/exp2.partial $ROOT/exp2
echo "COPY_VERIFIED $$(wc -l < $ROOT/exp2/parents.sha256) files"
"""

RUN = """\
set -euo pipefail
results=$ROOT/results-$SHORT
mkdir -p "$$results/logs"
$START_CAP
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates git python3.12 python3.12-venv libegl1 libgl1 libglfw3 libx11-6 libxext6 >/dev/null
git clone -q https://github.com/kaves29/scaling-drl-research /opt/repo
git -C /opt/repo checkout -q --detach $SHA
env=$ROOT/env-$SHORT.tar
# The screen builds the environment once: GPU pods start sooner and all use the same packages.
if [ -f "$$env" ]; then
  tar -b 8192 -xf "$$env" -C /opt
elif [ $TEST = screen ]; then
  python3.12 -m venv /opt/env
  /opt/env/bin/pip install -q --no-cache-dir -r /opt/repo/main/requirements.txt "jax[cuda12-pip]==0.4.34"
  # 4 MiB records: with the 10 KiB default, writing to CephFS was about 15 MB/min.
  tar -b 8192 -cf "$$env.$$POD_NAME" -C /opt env
  mv "$$env.$$POD_NAME" "$$env"
else
  echo "no environment: run the screen first" >&2; exit 2
fi
{ date -u; echo "node $$NODE_NAME, test $TEST, commit $SHA, image $IMAGE"
  nvidia-smi --query-gpu=name,driver_version,memory.total,uuid --format=csv || true
  lscpu; free -g; /opt/env/bin/pip freeze; } > "$$results/logs/node_$$POD_NAME.txt"
slots=$SLOTS
if [ $TEST != screen ]; then
  # A node with a broken GPU must not use up the tasks' three attempts.
  /opt/env/bin/python -c 'import jax; assert jax.default_backend() == "gpu"'
  memory=$$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1)
  [ "$$memory" -ge 20000 ] || slots=2:4
fi
exec bash /opt/repo/main/infra/delta/exp3_pilot3.sbatch /opt/repo /opt/env/bin/python \\
  /exp2 "$$results" $SHA $EXP2_SHA --stage $STAGE --tests $TEST --slots $TEST=$$slots$PARENTS
"""

# Evicted pods count too, so retries cannot pass the GPU-hour cap.
START_CAP = """\
touch "$$results/logs/start_$$POD_NAME"
starts=("$$results"/logs/start_exp3-pilot3-$TEST$STAGE_TAG-*)
if [ "$${#starts[@]}" -gt $MAX_STARTS ]; then echo "GPU budget of wave $TEST is used up" >&2; exit 2; fi"""

JOB = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: exp3-pilot3-$TEST$SUFFIX
  namespace: $NAMESPACE
spec:
  completionMode: Indexed
  completions: $PODS
  parallelism: $PODS
  backoffLimitPerIndex: 2
  template:
    spec:
      restartPolicy: Never
      activeDeadlineSeconds: $SECONDS
      terminationGracePeriodSeconds: 120
      affinity:
        nodeAffinity:
          requiredDuringSchedulingIgnoredDuringExecution:
            nodeSelectorTerms:
            - matchExpressions:
$RULES
      containers:
      - name: pilot3
        image: $IMAGE
        command: ["/bin/bash", "-c"]
        args:
        - |
$SCRIPT
        env:
        - {name: PYTHONUNBUFFERED, value: "1"}
        - {name: EXP12_JAX_CACHE_DIR, value: /tmp/jax_cache}
        - {name: MUJOCO_GL, value: "$RENDERER"}
        - {name: POD_NAME, valueFrom: {fieldRef: {fieldPath: metadata.name}}}
        - {name: NODE_NAME, valueFrom: {fieldRef: {fieldPath: spec.nodeName}}}
        resources:
          requests: {cpu: "$CPUS", memory: $REQUEST, ephemeral-storage: 30Gi$GPU}
          limits: {cpu: "$CPUS", memory: $LIMIT, ephemeral-storage: 30Gi$GPU}
        volumeMounts:
        - {name: app, mountPath: /data}
        - $INPUT
      volumes:
      - {name: app, persistentVolumeClaim: {claimName: $APP_PVC}}
$STAGING"""


def render(test, sha, namespace, parents=(), pods=None, suffix="", stage=1):
    tag = "-s2" if stage == 2 else ""
    suffix = "s2" if stage == 2 and not suffix else suffix
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("--sha needs the full commit")
    all_pods, gpus, cpus, request, limit, seconds, rules = WAVES[test]
    rules = [
        ("kubernetes.io/arch", "In", ["amd64"]),
        # The PVC is CephFS in us-west. GPU waves mostly read it (13-20 MB/s from other regions).
        ("topology.kubernetes.io/region", "In", US if gpus else ["us-west"]),
        ("kubernetes.io/hostname", "NotIn", BAD_NODES),
        *rules,
    ]
    lines = [
        f"{{key: {key}, operator: {operator}"
        + (f", values: [{', '.join(map(repr, values))}]}}" if values else "}")
        for key, operator, values in rules
    ]
    names = dict(TEST=test, SHA=sha, SHORT=sha[:8], EXP2_SHA=EXP2_SHA, ROOT=ROOT)
    names |= dict(IMAGE=IMAGE, SLOTS="3:2" if test == "screen" else "3:3")
    names |= dict(PARENTS=" --parents " + " ".join(parents) if parents else "")
    names |= dict(MAX_STARTS=STARTS[stage], STAGE=stage, STAGE_TAG=tag)
    names["START_CAP"] = string.Template(START_CAP if gpus else "").substitute(names)
    copying = test == "copy"
    script = string.Template(COPY if copying else RUN).substitute(names)
    return string.Template(JOB).substitute(
        names,
        NAMESPACE=namespace,
        SUFFIX=suffix and f"-{suffix}",
        PODS=pods or all_pods,
        SECONDS=seconds,
        CPUS=cpus,
        REQUEST=request,
        LIMIT=limit,
        GPU=f", nvidia.com/gpu: {gpus}" if gpus else "",
        # Without a GPU there may be no EGL device; nothing is drawn anyway.
        RENDERER="egl" if gpus else "disabled",
        RULES="\n".join(" " * 14 + "- " + line for line in lines),
        SCRIPT="\n".join(" " * 10 + line for line in script.splitlines()),
        INPUT="{name: staging, mountPath: /staging, readOnly: true}"
        if copying
        else "{name: app, mountPath: /exp2, subPath: exp3-pilot3/exp2, readOnly: true}",
        APP_PVC=APP_PVC,
        STAGING="      - {name: staging, persistentVolumeClaim: "
        f"{{claimName: {STAGING_PVC}, readOnly: true}}}}\n"
        if copying
        else "",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", metavar="wave", choices=WAVES)
    parser.add_argument("--sha", required=True, help="approved commit of this branch")
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--parents", nargs="+", default=(), help="instead of all 12")
    parser.add_argument("--pods", type=int, help="fewer pods, for the timing trial")
    parser.add_argument("--suffix", default="", help="end of the Job name: trial")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    print(render(**vars(parser.parse_args())), end="")
