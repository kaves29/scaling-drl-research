Pod-side hardening used with the pinned Pilot 2 source `054b10b38ebe8e8d392f9cf05efc5520e8520223`.
Files are loaded from /tmp/robust by the NRP launcher; no pinned file is changed, so the pool
binding and the source hash stay valid. See `pilot2_hardening.py` for the three fixes
(claim lease when CephFS flock is not honored, safe state commit, parent exclusion list).
