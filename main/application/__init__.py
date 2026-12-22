"""Application study: Leo Rover navigation under radio dead zones (docs/application_study.md).

Importing the package only registers its entry points; the simulator and learner load when one runs.
"""

from experiments.registry import register_experiment


@register_experiment("app_train")
def app_train(args):
    from application.train import run

    run(args)


@register_experiment("app_swap")
def app_swap(args):
    from application.pilots.swap import run

    run(args)


@register_experiment("app_ledger")
def app_ledger(args):
    from application.pilots.ledger import run

    run(args)
