"""One shared pool of Exp3 Pilot 4 tasks, on the Pilot 3 claim scheme.

A task is one stage (screen, a, b, c) of one parent. Stage c of a parent is released only
after its stage b and after a stage A decision (exp3_pilot4_gates --stage a) of PASS or MIXED.
EXP3_C_ON_UNUSABLE_A=1 (the owner's choice) also lets it follow UNUSABLE; nothing overrides KILL.
The other decisions are read by hand: give --tests and --parents to follow the run order.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import sys

from exp3_pilot3_pool import Pool, stage_parents

TESTS = ("screen", "a", "b", "c")


class Pool4(Pool):
    MODULE = "experiments.exp12.exp3_pilot4_run"

    def released(self, parent, test):
        if test == "screen":
            return self.exp2_finished(parent)
        if not (self.result(parent, "screen") or {}).get("usable"):
            return False
        if test != "c":
            return True
        decision = self.output / "decision_stage_a.json"
        allowed = {"PASS", "MIXED"}
        if os.environ.get("EXP3_C_ON_UNUSABLE_A") == "1":
            allowed.add("UNUSABLE")
        return bool(
            self.result(parent, "b")
            and decision.is_file()
            and json.loads(decision.read_text())["decision"] in allowed
        )

    def report(self):
        trouble = False
        for parent in self.parents:
            if (self.result(parent, "screen") or {}).get("usable") is False:
                trouble = True
                print(f"[pool] {parent}: no better than random, tell the owner")
        for test in self.args.tests:
            for parent in self.parents:
                state = self.state(parent, test)
                trouble |= state == "given up" or (parent, test) in self.failed_here
                if state != "finished" or self.args.status:
                    print(f"[pool] {parent} {test}: {state}")
        return int(trouble)


def slot(text):
    test, _, numbers = text.partition("=")
    slots, _, workers = numbers.partition(":")
    if test not in TESTS or int(slots) < 1:
        raise argparse.ArgumentTypeError(
            f"use TEST=SLOTS or TEST=SLOTS:WORKERS: {text}"
        )
    return test, (int(slots), int(workers or 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--exp2-results", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--exp2-commit", required=True)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=TESTS)
    parser.add_argument("--parents", nargs="+", help="instead of all 24")
    parser.add_argument("--cores", type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument(
        "--slots",
        type=slot,
        nargs="+",
        default=[],
        metavar="TEST=SLOTS[:WORKERS]",
        help="tasks of a kind that fill one job; workers default to cores / slots",
    )
    parser.add_argument("--status", action="store_true", help="list tasks and exit")
    args = parser.parse_args()
    args.stage = None  # Pilot 3's stage rule does not apply
    args.parents = args.parents or stage_parents(1) + stage_parents(2)
    slots = dict.fromkeys(TESTS, (1, 0)) | dict(args.slots)
    args.slots = {t: (n, w or max(1, args.cores // n)) for t, (n, w) in slots.items()}
    pool = Pool4(args)
    pool.logs.mkdir(parents=True, exist_ok=True)
    pool.output.mkdir(exist_ok=True)
    if args.status:
        return pool.report()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    return pool.run()


if __name__ == "__main__":
    sys.exit(main())
