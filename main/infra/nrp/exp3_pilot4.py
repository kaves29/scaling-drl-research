"""Print one Kubernetes Job of Exp3 Pilot 4 for NRP. Applies nothing.

    python infra/nrp/exp3_pilot4.py --tests screen a b --parents PARENT... \
        --sha FULL_COMMIT --namespace NS > job.yaml
    python infra/nrp/exp3_pilot4.py --gate a|b|c --sha FULL_COMMIT --namespace NS > gate.yaml

Every Job shares one results folder per commit and one task pool (scripts/exp3_pilot4_pool.py):
GPU Jobs must keep the --sha of the results they continue. A gate Job only reads, so it may run newer
code on them: --sha NEW --results-sha OLD. --explore prints the exploratory readout instead of the gate.
"""

import argparse
import re
import string

from exp3_pilot3 import APP_PVC, BAD_NODES, EXP2_SHA, GPUS, IMAGE, SAME_CPU, US

ROOT = "/data/exp3-pilot4"
EXP2 = "exp3-pilot3/exp2"  # folder of the app volume that holds the parents
CPUS = 8
ENVIRONMENTS = ("dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl")
ALL_PARENTS = tuple(
    f"{environment}_seed{seed}_reference_{size}"
    for seed in (3, 4, 5)
    for size in ("small", "large")
    for environment in ENVIRONMENTS
)
# Too little memory for six critics and the replay on one card.
SMALL_GPUS = ("NVIDIA-GeForce-RTX-2080-Ti",)

CHECK = """\
missing=0
for p in $PARENT_LIST; do
  state=$$(tr -d '[:space:]' < "/exp2/$$p/state/LATEST" 2>/dev/null || echo none)
  for f in analysis.json official_protocol.json state/LATEST official/raw_01000000/metrics.json \\
      state/$$state/online_exp2_manifest.json state/$$state/online_exp2.msgpack \\
      state/$$state/official_exp2.pkl state/$$state/buffer.npz state/$$state/obs_rms.pkl \\
      state/$$state/meta.pkl state/$$state/agent_ckpt$HELDOUT; do
    [ -e "/exp2/$$p/$$f" ] || { echo "MISSING $$p/$$f"; missing=1; }
  done
done
[ $$missing = 0 ] || { echo "parent files are missing, nothing was run" >&2; exit 2; }"""

SETUP = """\
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates git python3.12 python3.12-venv libegl1 libgl1 libglfw3 libx11-6 libxext6 >/dev/null
git clone -q https://github.com/kaves29/scaling-drl-research /opt/repo
git -C /opt/repo checkout -q --detach $SHA
env=$ROOT/env-$SHORT.tar
if [ -f "$$env" ]; then
  tar -b 8192 -xf "$$env" -C /opt
else
  python3.12 -m venv /opt/env
  /opt/env/bin/pip install -q --no-cache-dir -r /opt/repo/main/requirements.txt "jax[cuda12-pip]==0.4.34"
  tar -b 8192 -cf "$$env.$$POD_NAME" -C /opt env
  mv "$$env.$$POD_NAME" "$$env"
fi"""

# Older commits' pools release stage c on UNUSABLE, so the Job itself checks first.
STAGE_C = """
decision=$$(/opt/env/bin/python -c 'import json, sys; print(json.load(open(sys.argv[1]))["decision"])' "$$results/parents/decision_stage_a.json" || echo none)
case " $ALLOWED " in
  *" $$decision "*) ;;
  *) echo "stage c needs a stage A decision of: $ALLOWED; found: $$decision" >&2; exit 2;;
esac"""

RUN = """\
set -euo pipefail
$CHECK
results=$ROOT/results-$SHORT
mkdir -p "$$results/logs"
# Evicted pods count too: one spare start per Job, so retries cannot run on.
touch "$$results/logs/start_$$POD_NAME"
starts=("$$results"/logs/start_$JOB_NAME-[0-9]*)
if [ "$${#starts[@]}" -gt $MAX_STARTS ]; then echo "start budget of $JOB_NAME is used up" >&2; exit 2; fi
$SETUP
{ date -u; echo "node $$NODE_NAME, tests $TESTS, commit $SHA, image $IMAGE"
  nvidia-smi --query-gpu=name,driver_version,memory.total,uuid --format=csv
  lscpu; free -g; /opt/env/bin/pip freeze; } > "$$results/logs/node_$$POD_NAME.txt"
/opt/env/bin/python -c 'import jax; assert jax.default_backend() == "gpu"'$STAGE_C
export EXP3_POOL=scripts/exp3_pilot4_pool.py
# --cores: the pool would otherwise count every core of the node.
exec bash /opt/repo/main/infra/delta/exp3_pilot3.sbatch /opt/repo /opt/env/bin/python \\
  /exp2 "$$results" $SHA $EXP2_SHA --cores $CPUS --tests $TESTS$SLOTS --parents $PARENT_LIST"""

GATE = """\
set -euo pipefail
$SETUP
cd /opt/repo/main
exec /opt/env/bin/python -B -m experiments.exp12.exp3_pilot4_$READER \\
  --results $ROOT/results-$RESULTS/parents --stage $STAGE$PILOT3"""

JOB = """\
apiVersion: batch/v1
kind: Job
metadata:
  name: $JOB_NAME
  namespace: $NAMESPACE
spec:
  completionMode: Indexed
  completions: $PODS
  parallelism: $PODS
  backoffLimitPerIndex: 1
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
      - name: pilot4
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
          requests: {cpu: "$CPUS", memory: ${REQUEST}Gi, ephemeral-storage: 30Gi$GPU}
          limits: {cpu: "$CPUS", memory: ${LIMIT}Gi, ephemeral-storage: 30Gi$GPU}
        volumeMounts:
        - {name: app, mountPath: /data}
        - {name: app, mountPath: /exp2, subPath: $EXP2, readOnly: true}
      volumes:
      - {name: app, persistentVolumeClaim: {claimName: $APP_PVC}}
"""


def render(
    sha,
    namespace,
    tests=(),
    parents=(),
    gate=None,
    pods=1,
    memory=None,
    hours=None,
    slots=(),
    suffix="",
    exp2=EXP2,
    pilot3_results=None,
    results_sha=None,
    explore=False,
    c_on_unusable_a=False,
):
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("--sha needs the full commit")
    if bool(gate) == bool(tests):
        raise SystemExit("give --tests or --gate")
    if results_sha and not re.fullmatch("[0-9a-f]{40}", results_sha):
        raise SystemExit("--results-sha needs the full commit")
    if (results_sha or explore) and not gate:
        raise SystemExit("--results-sha and --explore only go with --gate")
    if gate == "a" and not pilot3_results:
        # Without it the frozen check of arms 1-4 would pass unread.
        raise SystemExit("--gate a needs --pilot3-results")
    parents = tuple(parents) or ALL_PARENTS
    if unknown := set(parents) - set(ALL_PARENTS):
        raise SystemExit(f"unknown parents: {sorted(unknown)}")
    # Hand-task simulators need more memory than the locomotion ones.
    hand = any(parent.startswith("myo-") for parent in parents)
    memory = memory or (16 if gate else 32 if hand else 24)
    hours = hours or (1 if gate else 3)
    name = "-".join(
        ["exp3-pilot4", ("explore-" if explore else "gate-") + gate if gate else "-".join(tests), suffix]
    ).rstrip("-")
    rules = [
        ("kubernetes.io/arch", "In", ["amd64"]),
        ("topology.kubernetes.io/region", "In", ["us-west"] if gate else US),
        ("kubernetes.io/hostname", "NotIn", BAD_NODES),
    ]
    # Every stage of a parent must run on the CPU model that screened it.
    rules += (
        [("nvidia.com/gpu.product", "DoesNotExist", None)]
        if gate
        else [("nvidia.com/gpu.product", "In", [g for g in GPUS if g not in SMALL_GPUS])]
        + SAME_CPU
    )
    lines = [
        f"{{key: {key}, operator: {operator}"
        + (f", values: [{', '.join(map(repr, values))}]}}" if values else "}")
        for key, operator, values in rules
    ]
    names = dict(SHA=sha, SHORT=sha[:8], EXP2_SHA=EXP2_SHA, ROOT=ROOT, IMAGE=IMAGE)
    names |= dict(CPUS=CPUS, JOB_NAME=name, MAX_STARTS=pods + 1, STAGE=gate)
    names |= dict(TESTS=" ".join(tests), PARENT_LIST=" ".join(parents))
    names["SLOTS"] = " --slots " + " ".join(slots) if slots else ""
    names["PILOT3"] = f" --pilot3-results {pilot3_results}" if pilot3_results else ""
    names["RESULTS"] = (results_sha or sha)[:8]
    names["READER"] = "explore" if explore else "gates"
    names["ALLOWED"] = "PASS MIXED" + " UNUSABLE" * c_on_unusable_a
    names["STAGE_C"] = ""
    if "c" in tests:
        names["STAGE_C"] = string.Template(STAGE_C).substitute(names)
        if c_on_unusable_a:
            names["STAGE_C"] += "\nexport EXP3_C_ON_UNUSABLE_A=1"
    heldout = " official/raw_01000000/heldout.npz" if {"b", "c"} & set(tests) else ""
    names["HELDOUT"] = f" \\\n     {heldout}" if heldout else ""
    names["CHECK"] = string.Template(CHECK).substitute(names)
    names["SETUP"] = string.Template(SETUP).substitute(names)
    script = string.Template(GATE if gate else RUN).substitute(names)
    return string.Template(JOB).substitute(
        names,
        NAMESPACE=namespace,
        PODS=pods,
        SECONDS=int(hours * 3600),
        REQUEST=memory,
        LIMIT=memory * 6 // 5,  # NRP: limits at most 20% above requests
        GPU="" if gate else ", nvidia.com/gpu: 1",
        RENDERER="disabled" if gate else "egl",
        RULES="\n".join(" " * 14 + "- " + line for line in lines),
        SCRIPT="\n".join(" " * 10 + line for line in script.splitlines()),
        EXP2=exp2,
        APP_PVC=APP_PVC,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sha", required=True, help="approved commit of this branch")
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--tests", nargs="+", choices=("screen", "a", "b", "c"), default=())
    parser.add_argument("--parents", nargs="+", default=(), help="instead of all 24")
    parser.add_argument("--gate", choices=("a", "b", "c"), help="read one decision, CPU only")
    parser.add_argument("--pods", type=int, default=1, help="GPU pods sharing the pool")
    parser.add_argument("--memory", type=int, help="requested GiB per pod")
    parser.add_argument("--hours", type=float, help="time limit of one pod")
    parser.add_argument("--slots", nargs="+", default=(), metavar="TEST=SLOTS[:WORKERS]")
    parser.add_argument("--suffix", default="", help="end of the Job name: trial")
    parser.add_argument("--exp2", default=EXP2, help="parents folder, inside the volume")
    parser.add_argument("--pilot3-results", help="Pilot 3 parents folder, for --gate a")
    parser.add_argument("--results-sha", help="--gate: commit of the results, if not --sha")
    parser.add_argument("--explore", action="store_true", help="--gate: exploratory readout, decides nothing")
    parser.add_argument(
        "--c-on-unusable-a", action="store_true", help="owner's choice: run stage c although stage A is UNUSABLE"
    )
    print(render(**vars(parser.parse_args())), end="")
