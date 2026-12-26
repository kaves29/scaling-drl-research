"""Pieces used by both core experiments."""

from utils.hardware import configure_hardware_env

# Before `import jax`: importers that do not go through run.py, such as the tests, need it too.
configure_hardware_env()

import jax

from scale_rl.common import WandbTrainerLogger


ACTOR_GRAD_COSINE_KEY = "train/actor_grad_cosine"


class PendingUpdateMetrics:
    """Holds update metrics on device until the logger actually needs them.

    flush() replays them into the logger in the original per-update order, so
    window averages are bit-identical to materializing after every update.
    actor_grad_cosine is replayed only for update steps where it was computed.
    """

    def __init__(self, logger: WandbTrainerLogger, actor_grad_cosine_every: int):
        self._logger = logger
        self._actor_grad_cosine_every = actor_grad_cosine_every
        self._pending = []

    def add(self, first_update_step: int, update_info: dict) -> None:
        self._pending.append((first_update_step, update_info))

    def flush(self) -> None:
        self._replay(self._materialize())

    def _materialize(self):
        # Drain each group's copies before submitting another group.
        return [jax.device_get(info) for _, info in self._pending]

    def _replay(self, host_infos) -> None:
        for (first_update_step, _), info in zip(self._pending, host_infos):
            for i in range(len(info[ACTOR_GRAD_COSINE_KEY])):
                row = {key: float(values[i]) for key, values in info.items()}
                if (first_update_step + i) % self._actor_grad_cosine_every != 0:
                    del row[ACTOR_GRAD_COSINE_KEY]
                self._logger.update_metric(**row)
        self._pending = []


# Written to checkpoint_dir once every end-of-run training artifact is on
# disk; generate_manifest.py skips runs that have it.
DONE_MARKER = "DONE"
