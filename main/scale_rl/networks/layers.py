from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from scale_rl.networks.utils import he_normal_init, orthogonal_init


class MLPBlock(nn.Module):
    hidden_dim: int
    dtype: Any

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # sqrt(2) is recommended when using with ReLU activation.
        x = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal_init(jnp.sqrt(2)),
            dtype=self.dtype,
        )(x)
        x = nn.relu(x)
        x = nn.Dense(
            self.hidden_dim,
            kernel_init=orthogonal_init(jnp.sqrt(2)),
            dtype=self.dtype,
        )(x)
        x = nn.relu(x)
        return x


@jax.custom_vjp
def _matmul(x, kernel):
    return jnp.dot(x, kernel)


# JAX's own rule returns the kernel gradient as a transpose of (out, in). XLA then transposes the weights, both Adam
# moments and the target network in every update, a third of the GPU time of a wide critic. This one is (in, out).
_matmul.defvjp(
    lambda x, kernel: (jnp.dot(x, kernel), (x, kernel)),
    lambda saved, ct: (jnp.dot(ct, saved[1].T), jnp.dot(saved[0].T, ct)),
)


def dense_dot(x, kernel, dimension_numbers, precision=None):
    """dot_general of nn.Dense with the same values and gradients as the default; reverse mode only for matrices."""
    if x.ndim == 2 and precision is None:
        return _matmul(x, kernel)
    return jax.lax.dot_general(x, kernel, dimension_numbers, precision=precision)


class ResidualBlock(nn.Module):
    hidden_dim: int
    dtype: Any

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        res = x
        x = nn.LayerNorm(dtype=self.dtype)(x)
        x = nn.Dense(
            self.hidden_dim * 4, kernel_init=he_normal_init(), dtype=self.dtype, dot_general=dense_dot
        )(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim, kernel_init=he_normal_init(), dtype=self.dtype, dot_general=dense_dot)(x)
        return res + x
