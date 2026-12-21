"""Generate Pilot 2 GPU Jobs after the admission gates are satisfied."""
import argparse
import json
from pathlib import Path
import re
import shlex


def build_jobs(*, image, source_commit, admissions_sha256, runtime_pvc, parent_pvc,
               output_pvc, parent_manifest, wandb_secret, wandb_entity,
               bundle_path, bundle_sha256, work_seconds, grace_seconds, deadline_seconds, batch, unified=False):
    if not re.fullmatch(r".+@sha256:[0-9a-f]{64}", image):
        raise ValueError("image must be pinned by SHA256 digest")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("source commit must be a full Git SHA")
    if not re.fullmatch(r"[0-9a-f]{64}", admissions_sha256):
        raise ValueError("admissions must be bound to a SHA256 digest")
    if not re.fullmatch(r"[0-9a-f]{64}", bundle_sha256):
        raise ValueError("source bundle must be bound to a SHA256 digest")
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,25}[a-z0-9])?", batch):
        raise ValueError("invalid batch name")
    if any(not value for value in (runtime_pvc, parent_pvc, output_pvc,
                                   parent_manifest, wandb_secret, wandb_entity, bundle_path)):
        raise ValueError("all storage and W&B bindings are required")
    if not parent_manifest.startswith("/data/parents/"):
        raise ValueError("parent manifest must be on the parents mount")
    if not bundle_path.startswith("/data/parents/"):
        raise ValueError("source bundle must be on the parents mount")
    if min(work_seconds, grace_seconds) < 1 or (not unified and deadline_seconds <= work_seconds + grace_seconds):
        raise ValueError("deadline must exceed work plus checkpoint grace")
    resources = {"cpu": "12", "memory": "64Gi", "ephemeral-storage": "20Gi", "nvidia.com/gpu": 1}
    jobs = []
    base = "/data/output/exp3-pilot2-unified" if unified else "/data/output/exp3-pilot2"
    for index in range(10 if unified else 8):
        args = ["-m", "infra.nrp.exp3_pilot2_pool", "--admissions", "/data/output/exp3-pilot2/admissions.json",
                "--admissions-sha256", admissions_sha256, "--source-commit", source_commit,
                "--restore-hook", "experiments.exp12.exp3_pilot2_restore:restore_parent",
                "--data-root", "/data/runtime", "--pool", "/data/output/exp3-pilot2/pool",
                "--wandb-entity", wandb_entity, "--work-seconds", str(work_seconds),
                "--checkpoint-grace-seconds", str(grace_seconds)]
        if unified:
            args = ["-m", "infra.nrp.exp3_pilot2_unified_pool", "--parent-manifest", parent_manifest,
                    "--manifest-sha256", admissions_sha256, "--source-commit", source_commit,
                    "--pool", base + "/pool", "--wandb-entity", wandb_entity,
                    "--work-seconds", str(work_seconds), "--checkpoint-grace-seconds", str(grace_seconds)]
        args.extend(["--cpu-count", resources["cpu"]])
        home = f"/tmp/exp3-pilot2-home-{index}"
        wandb_dir = f"{base}/wandb-{index}"
        cache_dir = f"{base}/jax-cache"
        guard = ("import jax,jax.numpy as jnp,subprocess,wandb; "
                 "assert jax.default_backend()=='gpu' ; "
                 "x=jax.jit(lambda y:y.sum())(jnp.array([1.,2.])); x.block_until_ready(); assert float(x)==3.; "
                 "name=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip(); "
                 "assert wandb.Api(timeout=30).viewer is not None; print('GPU_WANDB_GUARD_OK',name,flush=True)")
        worker = (shlex.join(["/opt/pilot2-venv/bin/python", "-c", guard]) + "\nexec " +
                  shlex.join(["/opt/pilot2-venv/bin/python", *args]))
        command = "\n".join([
            "set -euo pipefail",
            "export DEBIAN_FRONTEND=noninteractive",
            "find /etc/apt -type f \\( -name '*.list' -o -name '*.sources' \\) -exec sed -i -e 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g' -e 's|http://security.ubuntu.com|https://security.ubuntu.com|g' {} +",
            "apt-get -o Acquire::Retries=3 -o Acquire::https::Timeout=30 update -qq",
            "apt-get install -y --no-install-recommends ca-certificates git python3.12 python3.12-venv python3-pip util-linux libegl1 libgl1 libglfw3 libx11-6 libxext6",
            f"printf '%s  %s\\n' {shlex.quote(bundle_sha256)} {shlex.quote(bundle_path)} | sha256sum -c -",
            "git init -q /tmp/pilot2-source",
            f"git -C /tmp/pilot2-source fetch {shlex.quote(bundle_path)} HEAD",
            f"git -C /tmp/pilot2-source checkout --detach {shlex.quote(source_commit)}",
            "chown -R 1000:1000 /tmp/pilot2-source",
            "python3.12 -m venv /opt/pilot2-venv",
            "/opt/pilot2-venv/bin/pip install -q --no-cache-dir -r /tmp/pilot2-source/main/requirements.txt",
            "/opt/pilot2-venv/bin/pip install -q --no-cache-dir 'jax[cuda12-pip]==0.4.34'",
            "/opt/pilot2-venv/bin/pip check",
            f"mkdir -p {base}/pool {shlex.quote(home)} {shlex.quote(wandb_dir)} {shlex.quote(cache_dir)}",
            f"chown 1000:1000 {base} {base}/pool {shlex.quote(home)} {shlex.quote(wandb_dir)} {shlex.quote(cache_dir)}",
            "cd /tmp/pilot2-source/main",
            "exec setpriv --reuid=1000 --regid=1000 --clear-groups env " +
            shlex.join([f"HOME={home}", "JAX_PLATFORMS=cuda,cpu", "MUJOCO_GL=egl",
                        "PYOPENGL_PLATFORM=egl", "MUJOCO_EGL_DEVICE_ID=0", "OMP_NUM_THREADS=1",
                        "OPENBLAS_NUM_THREADS=1", f"WANDB_DIR={wandb_dir}",
                        f"EXP12_JAX_CACHE_ROOT={cache_dir}", "PYTHONUNBUFFERED=1",
                        "bash", "-c", worker]),
        ])
        jobs.append({
            "apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": f"exp3-pilot2-{batch}-w{index}", "namespace": "nrp-cis261818"},
            "spec": {"backoffLimit": 3, "activeDeadlineSeconds": deadline_seconds,
                     "ttlSecondsAfterFinished": 604800,
                     "template": {"spec": {"restartPolicy": "Never",
                         "terminationGracePeriodSeconds": grace_seconds,
                         "affinity": {"nodeAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": {
                             "nodeSelectorTerms": [{"matchExpressions": [
                                 {"key": "nvidia.com/gpu.memory", "operator": "Gt", "values": ["19073"]}
                             ]}]}}},
                         "containers": [{"name": "pilot", "image": image,
                             "command": ["bash", "-lc", command],
                             "env": [
                                 {"name": "EXP3_PARENT_MANIFEST", "value": parent_manifest},
                                 {"name": "PYTHONUNBUFFERED", "value": "1"},
                                 {"name": "XLA_PYTHON_CLIENT_PREALLOCATE", "value": "false"},
                                 {"name": "WANDB_API_KEY", "valueFrom": {"secretKeyRef": {
                                     "name": wandb_secret, "key": "WANDB_API_KEY"}}}],
                             "resources": {"requests": resources.copy(), "limits": resources.copy()},
                             "volumeMounts": [
                                 {"name": "runtime", "mountPath": "/data/runtime", "readOnly": True},
                                 {"name": "parents", "mountPath": "/data/parents", "readOnly": True},
                                 {"name": "output", "mountPath": "/data/output"}]}],
                         "volumes": [
                             {"name": "runtime", "persistentVolumeClaim": {"claimName": runtime_pvc, "readOnly": True}},
                             {"name": "parents", "persistentVolumeClaim": {"claimName": parent_pvc, "readOnly": True}},
                             {"name": "output", "persistentVolumeClaim": {"claimName": output_pvc}}]}}}})
    if unified:
        for job in jobs:
            # Queuing must not consume the worker runtime allowance.
            del job["spec"]["activeDeadlineSeconds"]
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "source-commit", "admissions-sha256", "runtime-pvc", "parent-pvc",
                 "output-pvc", "parent-manifest", "wandb-secret", "wandb-entity", "batch", "out-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--bundle-path", required=True)
    parser.add_argument("--bundle-sha256", required=True)
    for name in ("work-seconds", "grace-seconds", "deadline-seconds"):
        parser.add_argument("--" + name, required=True, type=int)
    parser.add_argument("--unified", action="store_true", help="16-parent campaign; admissions digest is the Exp1 manifest SHA")
    args = vars(parser.parse_args())
    out = Path(args.pop("out_dir"))
    jobs = build_jobs(**args)
    out.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        path = out / (job["metadata"]["name"] + ".json")
        path.write_text(json.dumps(job, indent=2) + "\n")
        print(path)


if __name__ == "__main__":
    main()
