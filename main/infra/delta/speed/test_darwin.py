"""Run the Linux-specific durability assertion using macOS F_GETPATH for fd names."""
import fcntl
import os
from unittest.mock import patch
from tests import test_exp2_integrated_durability as original


class Darwin(original.DurableStateAndAtomicNpzTest):
    def test_state_is_flushed_before_latest_names_it(self):
        readlink = os.readlink

        def resolve(path, *args, **kwargs):
            if str(path).startswith("/proc/self/fd/"):
                raw = fcntl.fcntl(int(path.split("/")[-1]), fcntl.F_GETPATH, bytes(1024))
                return os.fsdecode(raw.split(b"\0")[0])
            return readlink(path, *args, **kwargs)

        with patch.object(os, "readlink", resolve):
            super().test_state_is_flushed_before_latest_names_it()
