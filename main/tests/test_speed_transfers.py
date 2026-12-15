import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.online_exp2 import _prefetch_actor


class Transfers(unittest.TestCase):
    def test_prefetch_preserves_raw_bits(self):
        bits = np.array([0, 0x80000000, 0x3f800001], np.uint32)
        value = jnp.asarray(bits.view(np.float32))
        _prefetch_actor({"params": (value, bits)})
        self.assertEqual(bits.tobytes(), np.asarray(value).tobytes())
