"""job.yaml with its variables filled and, for GPU pods, the allowed GPU models.

    python render.py assets|bench|input_check|exp1|pilot2|pilots13 --sha SHA --pvc NAME [--products NVIDIA-L40,...]
"""

import argparse
import string
from pathlib import Path

KINDS = {  # name: (script, pods, gpus, cpu, memory, studies)
    "assets": ("assets.sh", 1, 0, 8, "32Gi", ""),
    "bench": ("bench.sh", 1, 1, 16, "64Gi", ""),
    "input_check": ("run.sh", 2, 1, 16, "64Gi", "input_check"),
    "exp1": ("run.sh", 10, 1, 16, "64Gi", "exp1_obs oracle_obs"),
    "pilot2": ("run.sh", 10, 1, 16, "64Gi", "pilot2_obs"),
    "pilots13": ("run.sh", 10, 1, 16, "64Gi", "pilot1 pilot3"),  # only after Experiment 1 seeds 1-3 are DONE
}


def render(kind, sha, pvc, products, namespace, entity):
    script, pods, gpus, cpu, mem, studies = KINDS[kind]
    if gpus and not products:
        raise SystemExit("GPU pods need --products")
    text = string.Template((Path(__file__).parent / "job.yaml").read_text()).substitute(
        NAME=f"app-{kind.replace('_', '-')}", NAMESPACE=namespace, SHA=sha, PVC=pvc, SCRIPT=script, PODS=pods, GPUS=gpus,
        CPU=cpu, MEM=mem, STUDIES=studies, WANDB_ENTITY=entity, JOB_COMPLETION_INDEX="$JOB_COMPLETION_INDEX",
    )
    if gpus:
        last = "- {key: kubernetes.io/arch, operator: In, values: [amd64]}\n"
        rule = f"              - {{key: nvidia.com/gpu.product, operator: In, values: [{', '.join(products)}]}}\n"
        text = text.replace(last, last + rule)
    return text[text.index("apiVersion:"):]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=KINDS)
    p.add_argument("--sha", required=True)
    p.add_argument("--pvc", required=True)
    p.add_argument("--products", default="", help="comma-separated nvidia.com/gpu.product values")
    p.add_argument("--namespace", default="nrp-cis261818")
    p.add_argument("--entity", required=True, help="W&B entity")
    a = p.parse_args()
    print(render(a.kind, a.sha, a.pvc, [x for x in a.products.split(",") if x], a.namespace, a.entity), end="")
