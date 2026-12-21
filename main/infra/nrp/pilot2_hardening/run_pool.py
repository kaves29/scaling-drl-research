import pilot2_hardening
pilot2_hardening.install()  # also runs in each spawned worker, which re-imports this file
from infra.nrp.exp3_pilot2_unified_pool import main

if __name__ == "__main__":
    raise SystemExit(main())
