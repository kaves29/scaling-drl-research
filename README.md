# EchoCritic: Critic-to-Actor Leakage in Scaled Actor-Critic Deep RL

## The question

In deep reinforcement learning, an **actor** picks actions and a **critic** scores them
during training. This project studies what happens when the critic gets bigger while the
actor stays small. Does a bigger critic make the actor learn worse, and why?

**Current test (Experiment 3 Pilot 3):** does the larger critic have weaker "brakes" (a
weaker penalty for noisy or overshooting actions) than the smaller one, and is that what
makes its actor worse?

## Abstract

Architectural advancements in deep reinforcement learning (DRL) have dramatically extended scaling capabilities by injecting simplicity bias into networks to arrive at simpler solutions and delay optimization pathologies. However, recent work within the field suggests such advancements fail to mitigate completely, and pathologies re-emerge at larger scales to reduce the learning capabilities of the agent. Although existing work extensively studies optimization pathologies in DRL, it fails to address the causal interaction between critic-side degradation and actor-side optimization under scaling. To address this, we empirically study the mechanistic relationship between a degrading critic and actor optimization under critic-side scaling, including whether the critic degradation goes undetected by actor-side diagnostics. We fix the actor-side architecture in SimBa-based Soft Actor-Critic (SAC), and systematically scale both the width and depth of the critic-side architecture to investigate the downstream influence of a degraded, scaled critic on actor optimization. We measure critic-side pathology metrics alongside actor-side response metrics across various DMC and MyoSuite tasks to assess whether actor-side degradation results from naively scaling critics. This unique characterization between the actor and critic side pathologies is directly relevant to deployment settings requiring a small-scale actor network, where the actor is optimized by a scaled training-time critic, whose optimization pathologies may silently corrupt the actor network. Developing a deep understanding of this mechanism is crucial, as it opens opportunities for future advancements that expand the scaling capabilities of DRL agents. Our code will be open-sourced on GitHub.

## Studies and status (25 December 2026)

| Study | What it asks | Status |
|---|---|---|
| Experiment 1 | How do critic size, fitting ability and returns vary across tasks and seeds? | Runs recorded; analysis preliminary |
| Experiment 2 | With the **same data**, do small and large critics lead a matched actor to different policies? | Official runs: dog-run and humanoid-run complete, the rest in progress |
| Experiment 3 | Which pathway carries the harm from critic to actor? | Pilots 1 and 2 are exploratory; Pilot 3 is built and tested on CPU, **not yet run** |
| Application study | The same question on a search-and-rescue robot | Built for simulation; runs not complete, no real-robot tests |

Nothing above is a final result.

## Scientific workflow

1. Read published work and find the gap.
2. State a question and a hypothesis.
3. Run small pilots before a full experiment.
4. Fix pass/fail rules **before** seeing results.
5. Change one thing at a time: same actor, same saved data, same random seeds.
6. Repeat across seeds and tasks.
7. Test code against cases with known answers before using real compute.
8. Record every decision, including negative and inconclusive results.

## Pilot 3: splitting a critic into "line" and "brakes"

```
line    = Q_A(s, mu) + slope_A . (a - mu)
brakes  = Q_B(s, a) - Q_B(s, mu) - slope_B . (a - mu)
mixed Q = line + brakes
```

The direction comes from one critic and the brakes from another. The same actor is then
trained on each mix to see which part causes the harm. The critic has sharp corners, so
each slope is averaged over many sampled actions. Code:
[`exp3_pilot3_critic.py`](https://github.com/kaves29/scaling-drl-research/blob/exp3-mechanism-pilots/main/experiments/exp12/exp3_pilot3_critic.py).

## Real-world extension

A ground robot (Leo Rover) navigating in search and rescue, where walls and rubble can cut
its radio link. It must reach a goal while keeping signal. During training the critic sees
extra information (such as the radio map) that the robot itself will not have, and the
small actor is what runs on the robot. See
[`application_study.md`](https://github.com/kaves29/scaling-drl-research/blob/application-study/main/docs/application_study.md).

## Where the code is

| Branch | Contents |
|---|---|
| [`application-study`](https://github.com/kaves29/scaling-drl-research/tree/application-study) | Application study |
| [`exp2-official`](https://github.com/kaves29/scaling-drl-research/tree/exp2-official) | Official Experiment 2 |
| [`exp3-mechanism-pilots`](https://github.com/kaves29/scaling-drl-research/tree/exp3-mechanism-pilots) | Experiment 3 pilots, including Pilot 3 |

Agents and contributors start at [`AGENTS.md`](AGENTS.md).

## Tools

| Use | Tools |
|---|---|
| Language | Python |
| Learning | JAX, Flax, Optax, TensorFlow Probability; Soft Actor-Critic with the SimBa architecture |
| Simulators | MuJoCo, DeepMind Control Suite, MyoSuite |
| Analysis | NumPy, SciPy, pandas, Matplotlib, rliable |
| Engineering | Hydra, Orbax, Weights & Biases, pytest, Git |
| Compute | NCSA Delta, National Research Platform |
| Robotics extension | Isaac Lab, Sionna RT |

## Built on

This codebase builds on [SparseNetwork4DRL](https://github.com/lilucse/SparseNetwork4DRL),
which provided the base JAX/Flax SAC training loop, environment wrappers and SimBa
architecture implementation.

---

**Shourya Kaveti directs the research question and makes the research decisions. Claude Code
and Codex were used as AI assistants and wrote much of the code.**
