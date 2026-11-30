import unittest
import subprocess

from infra.nrp.exp3_pilot2_jobs import build_jobs


class Pilot2JobTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(image="registry/image@sha256:" + "a" * 64,
                         source_commit="b" * 40, admissions_sha256="c" * 64,
                         runtime_pvc="runtime", parent_pvc="parents", output_pvc="output",
                         parent_manifest="/data/parents/manifest.json", wandb_secret="wandb",
                         wandb_entity="entity", bundle_path="/data/parents/source.bundle",
                         bundle_sha256="d" * 64, work_seconds=1000, grace_seconds=120,
                         deadline_seconds=2000, batch="fixture")

    def test_eight_separate_one_l40_jobs_share_the_pool(self):
        jobs = build_jobs(**self.args)
        self.assertEqual(len(jobs), 8)
        self.assertEqual(len({job["metadata"]["name"] for job in jobs}), 8)
        for job in jobs:
            self.assertEqual(job["spec"]["backoffLimit"], 3)
            pod = job["spec"]["template"]["spec"]
            container = pod["containers"][0]
            self.assertEqual(pod["nodeSelector"]["nvidia.com/gpu.product"], "NVIDIA-L40")
            self.assertEqual(container["resources"]["requests"], container["resources"]["limits"])
            self.assertEqual(container["resources"]["requests"]["nvidia.com/gpu"], 1)
            self.assertEqual(container["resources"]["requests"]["memory"], "64Gi")
            self.assertIn("/data/output/exp3-pilot2/pool", container["command"][2])
            self.assertIn(self.args["admissions_sha256"], container["command"][2])
            self.assertIn("GPU_WANDB_GUARD_OK", container["command"][2])
            subprocess.run(["bash", "-n"], input=container["command"][2], text=True, check=True)

    def test_rejects_unpinned_or_unbound_inputs(self):
        for key, value in (("image", "image:latest"), ("source_commit", "short"),
                           ("admissions_sha256", "bad"), ("deadline_seconds", 1000)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_jobs(**dict(self.args, **{key: value}))


if __name__ == "__main__":
    unittest.main()
