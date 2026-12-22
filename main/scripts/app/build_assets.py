"""Builds the layouts (any environment) and radio maps (radio environment) of the environment types.

python scripts/app/build_assets.py --part layouts --env all
python scripts/app/build_assets.py --part radio --env e1_open [--overrides assets_root=/abs/path]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from application import config, layouts  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("layouts", "radio"), required=True)
    parser.add_argument("--env", choices=("all", *layouts.ENVIRONMENTS), required=True)
    parser.add_argument("--overrides", action="append", default=[])
    parser.add_argument("--force", action="store_true", help="rebuild assets that exist")
    args = parser.parse_args()
    for env in layouts.ENVIRONMENTS if args.env == "all" else (args.env,):
        cfg = config.compose(overrides=[f"app/env@env={env}", *args.overrides])
        out = config.assets_dir(cfg)
        target = out / ("grids.npz" if args.part == "layouts" else "radio.npz")
        if target.exists() and not args.force:
            print(f"[assets] {target} exists; skipped (use --force to rebuild)")
            continue
        if args.part == "layouts":
            built = layouts.build(config.as_dict(cfg.env), config.as_dict(cfg.layouts), out)
            print(f"[assets] {env}: {len(built)} layouts in {out}")
        else:
            from application import radio

            radio.build(out, config.as_dict(cfg.radio), float(cfg.task.outage_dbm))
