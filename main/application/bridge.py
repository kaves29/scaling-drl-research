"""Zero-copy arrays between the simulator (torch / Warp) and the learner (JAX), by DLPack."""

import jax
import torch


def to_jax(x):
    """Every simulator array is complete before JAX reads it: the two libraries use separate GPU streams."""
    if x.is_cuda:
        torch.cuda.synchronize(x.device)
    return jax.dlpack.from_dlpack(x.contiguous())  # jax 0.4.34 rejects strided views


def to_torch(x):
    return torch.from_dlpack(x.block_until_ready())
