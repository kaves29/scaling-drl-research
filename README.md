# Critic Plasticity and Actor-Update Dynamics for Scalable Policy Optimization in SimBa-SAC

This project studies how critic network capacity relates to critic adaptation, actor updates, and policy performance in deep reinforcement learning. It uses SimBa-based Soft Actor-Critic with a fixed actor architecture and compares critics at different capacities.

The research includes a fresh-relative critic fitting probe, shared-data critic comparisons, and controlled investigations of actor-update dynamics. These experiments examine whether changes in measured critic adaptation are associated with changes in policy behavior and environment return. A fresh-relative fitting deficit is a finite-budget measurement and does not by itself establish a causal mechanism.

## Research code

- [Experiment 3 Pilot 2 unified implementation](https://github.com/kaves29/scaling-drl-research/tree/codex/exp3-pilot2-unified-16)
- [Experiment 1 large no-fork source](https://github.com/kaves29/scaling-drl-research/tree/codex/exp1-official-no-fork-20261105)
- [Experiment 1 and 2 metric integration](https://github.com/kaves29/scaling-drl-research/tree/codex/exp12-metric-integration)

## Built on

The codebase builds on [SparseNetwork4DRL](https://github.com/lilucse/SparseNetwork4DRL), which provided the base JAX/Flax SAC training loop, environment wrappers, and SimBa architecture implementation.

## Software

JAX and Flax support the training implementation. The experiments use DeepMind Control Suite and MyoSuite environments, with Weights & Biases for logging.

---

**All research design, methodology, and experimental analysis in this project was conducted by Shourya Kaveti.**
