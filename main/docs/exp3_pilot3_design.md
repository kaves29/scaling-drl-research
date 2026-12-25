# Experiment 3 Pilot 3: does the bigger critic lack brakes?

Go/no-go pilot. Draft, 25 December 2026. Nothing here has been launched. The numbers below must be frozen before anyone looks at results.

## The question

An actor follows the slope of its critic. A good critic also says "stop, that is too far" and "that much noise will cost you". Call these the **brakes**.

**Hypothesis.** On the same data, the larger critic has weaker brakes than the smaller one. This is what makes its actor worse.

**Two tests, both must pass:**

- **Test A, are the brakes weak?** Compare what each critic says noise costs with what it costs in the simulator.
- **Test B, do the brakes cause the harm?** Swap the brakes between the critics and see which part the damage follows.

## Why this is worth one more pilot

From Pilot 2, locomotion tasks, two seeds:

- With a frozen critic, the large critic gave the lower return in 79 of 80 comparisons.
- The gap appears fast. In the second episode after updates start, the large critic's actor is already about 30% (humanoid) to 40% (dog) lower.
- Both frozen critics damage the actor. The large one does it faster. So "weaker brakes" is the right wording, not "no brakes against good brakes".

**Main reason for doubt.** Extra noise explained only about 21% of the return gap. If the idea is right, most harm must come from overshoot. Test B covers both.

## What saved critics exist

| Source | What the code and notes say | Use |
|---|---|---|
| **Official Experiment 2, Delta** | Saves both shadow critics in the latest `state/` folder. On 20 December all 20 dog-run runs (seeds 1–10) were complete, plus 6 humanoid-run runs. More jobs were queued since | **First choice. No critic training** |
| Pilot 2, NRP | Keeps only the last position (about 990,000 updates). Earlier positions were deleted. Seeds 1–2 only | Backup and cross-check |
| W&B | No model checkpoints in any project | None |

I could not open either cluster. **First job: list the files and check their hashes.**

Limits to know:

- Experiment 2 critics were trained while the reference actor kept changing. Pilot 2 critics were trained against a fixed actor. Experiment 2 is the more realistic case, but it is not an exact repeat.
- `dog-run_seed1_reference_small` was restarted in Pilot 2. Never pool its old and new rows.

**If the files are missing:** retrain only the two shadow critics from the Experiment 1 parents to 264,001 updates, with no branches, and keep every saved position. Pilot 2 showed the gap at that point in both tasks.

## Parents

12 parents: dog-run and humanoid-run × seeds 3, 4, 5 × small-reference and large-reference.

- Seeds 3–5 were not in Pilot 2, where the idea came from. They are a fairer test than seeds 1–2. They are not untouched: Experiments 1 and 2 used them, and Pilot 1 used at least humanoid seed 3.
- If a humanoid run is unfinished, take the next complete seed in number order, for both references. Decide this before any measurement.
- The hand tasks are left out. They showed no effect, so they cannot decide this. If time is left, run Test A on two key-turn parents. The prediction there is no size difference.

## Test A: the price of noise

**Do not use the automatic second derivative.** These critics use ReLU units. Their bends sit at kinks that the derivative misses. Measure over a real distance instead, by averaging many sampled actions.

For each parent, keep its actor and temperature fixed.

1. Save 800 start states from the parent's own episodes, spread over the episode.
2. From each, run the actor at 0.5×, 1× and 1.25× its normal noise. Use paired random numbers and 460 decisions. The episode time limit must be lifted in this probe. The discount is the critic's training discount: 0.99 for dog-run and humanoid-run, 0.95 for the two hand tasks (owner, 2026-12-25). Less than 1% of the value is cut off.
3. **Real gain from halving noise** = discounted return at 0.5× minus return at 1×, including the entropy reward.
4. **Critic's claimed gain** = the critic's average advantage of 0.5× noise over 1× noise, on the states visited by the 0.5× runs. Use 64 sampled actions per state.

Steps 3 and 4 measure the same quantity (the performance-difference identity). It adds up over the whole run, so we avoid measuring the tiny effect of one noisy action. This removes the main fault of the Pilot 1 probe.

Entropy must be counted the same way on both sides. Zero noise has no finite entropy, so report 0× as return only.

**Also record:** the same check at 1.25×, and the critic's slope and action-value spread. Dividing by the spread tests whether the critic is just on a different scale.

**Monte Carlo noise.** In Pilot 2, fixed-actor episode returns varied by about 3–16% (mostly 3–8%). Discounted returns from one start will vary more; I assume 15%. With 800 starts and no help from pairing, the standard error is about 0.75% of value. A real cost above about 2.3% should then be visible. This is an assumption: check it on the first parent. If the real gain is less than 3 standard errors from zero, double the starts once. If it is still unclear, that parent counts as a fail.

The small-against-large comparison is less noisy, because both critics are compared with the same rollouts.

## Test B: swap the brakes

Start every arm from the same parent actor. Freeze the critic. Take states from the parent's saved replay. Make 2,000 actor updates and save the actor at 200, 500, 1,000 and 2,000. **1,000 is the main point.**

No new data is collected, so an empty replay cannot explain the result.

Split each critic at the parent's average action:

- **Line** = the critic's smoothed slope there, extended as a straight line.
- **Brakes** = everything else in the critic.

| Arm | Line from | Brakes from | Purpose |
|---|---|---|---|
| 1 | Small | Small | Normal small critic |
| 2 | Large | Large | Normal large critic |
| 3 | Large | Small | Do good brakes repair it? |
| 4 | Small | Large | Do weak brakes break it? |
| 5 | Large | Large | Temperature rescaled to the critic's spread. Tests Q scale and inherited temperature |
| 6 | Small | Small | Noise locked to parent |
| 7 | Large | Large | Noise locked to parent |
| 0 | none | none | Untouched parent. No updates |

**Main number: brake share.** The part of the small-large gap that moves with the brakes:

`share = [(arm1 − arm4) + (arm3 − arm2)] ÷ [2 × (arm1 − arm2)]`

The line's share is exactly one minus this.

**Evaluation.** 40 episodes per actor, with the same start seeds, done two ways: with noise, and with the average action only. Also cross the average action and noise of arms 1 and 2. This separates "bad average action" from "too much noise".

**Overshoot check.** Move the average action 25%, 50%, 75% and 100% of the way from the parent to arms 1 and 2. If brakes are weak, real return peaks earlier than the critic claims, and the mismatch is larger for the large critic.

## Rivals and what would show them

| Rival | What we would see |
|---|---|
| Critic is only on a different scale from temperature | Arm 5 closes at least half the gap |
| Temperature was inherited from another critic | Same arm |
| The gap is only noise during evaluation | Gap vanishes with average actions |
| Empty replay causes the damage | Gap is gone in Test B |
| Noise is a symptom, not a cause | Arms 6 and 7 keep at least 75% of the gap |
| The large critic points the wrong way | Damage follows the line, not the brakes |
| The evaluation drifted | Arm 0 does not match the saved parent |

## Pass and fail numbers

**Check first. If any fails, the result is "inconclusive", not "no".**

- Arm 0 return is within 5% of the parent's separate check evaluation.
- Arm 2 is below arm 1 in at least 10 of 12 parents, with a median gap of at least 10%.

**Gate A, weak brakes. All needed:**

- The large critic's claimed gain from less noise is below the small critic's in at least 10 of 12 parents.
- The median large ÷ small ratio is 0.8 or less.
- The large critic's claim is below the real gain in at least 10 of 12.
- After dividing by action-value spread, the direction holds in at least 9 of 12.
- Each task passes the first line in at least 4 of its 6 parents.

**Gate B, brakes cause harm. All needed:**

- Median brake share is at least 0.50.
- The lower end of a 90% bootstrap interval, resampling task-seed pairs, is above 0.25.
- Brake share is above zero in at least 10 of 12 parents.
- Arm 5 closes less than half of the gap.

| Result | Decision |
|---|---|
| A and B pass | **Go.** This becomes Experiment 3 |
| A passes, B fails | **No-go.** Weak brakes exist but do not explain the damage |
| A fails, B passes | **No-go for this claim.** Shape matters, but not as a noise price. Rethink before spending more |
| Both fail | **Stop** |

If A and B pass but arms 6 and 7 keep at least 75% of the gap, it is still a go. The claim must then be about **overshoot**, with noise as a side effect. I think this is the likeliest form of a pass.

**Statistics.**

- Every line must pass, so several gates do not raise the false-pass rate. Do not add new ways to pass later.
- 10 of 12 by pure luck has a chance of about 1.9%, if parents were independent. They are not fully: two parents share each task and seed. There are only 6 task-seed pairs. Even 6 of 6 gives 1.6%.
- If the true effect shows in 95% of parents, a 10-of-12 line passes 98% of the time. At 90% it passes 89%. At 80% it passes only 56%. The joint pass rate is lower.
- Pilot 2's two seeds can suggest an idea but not prove it. Do not add them to the gate counts.
- A pass covers two tasks in one training setup. The full experiment needs more seeds and a repair test.

## Order and early stopping

1. List files, check hashes. No GPU.
2. Test A on one parent. Check time, noise and the identity with a known synthetic critic.
3. Test A on all 12. **If Gate A fails, stop.** B cannot then give a go.
4. Test B on all 12.

## Code

Paths are under `main/experiments/exp12/`.

| Need | Reuse | Branch |
|---|---|---|
| Load the parent actor | `load_exp1_agent` in `exp3_pilot.py` | `origin/exp3-mechanism-pilots` |
| Load shadow critics | `load_shadows` in `exp3_pilot.py`. It accepts only the older protocol name, so it needs a small change | same |
| Rollouts and seeded evaluation | `rollout`, `evaluate`, `EvaluationEnv` in `exp3_pilot.py` | same |
| Line up normalisers | `alignment`, `bridge` in `exp3_pilot.py` | same |
| Restore a simulator state | `env_restore_state`, `restore_env` in `envs.py` | `origin/codex/exp3-pilot2-nrp-20261129` |
| Copy agents and updates | `_clone_agent`, `frozen_normalizer` in `online_exp2_pilot.py`; Pilot 2 update files | same |
| Official save format | `_save_shadow`, `restore` in `experiments/online_exp2.py` | commit `954b51e` |

**To write:** noise scaling in the actor, the claimed-gain calculation, the line/brakes loss, average-action and swap evaluation, actor saving, and a gate script. Also a test with a hand-made quadratic critic where the right answer is known.

## Cost

These are estimates. Nothing here has been timed.

| Part | Estimate | Basis |
|---|---:|---|
| Test A, 12 parents | 5–8 worker-hours | 2.2 million raw steps per parent. Measured CPU cost: 149 µs per step humanoid, 411 µs dog. Plus actor calls |
| Test B updates, 84 short runs | 5–10 worker-hours | Pilot 2 took about 8–12 minutes per 10,000-update branch, including data collection. Swap arms assumed 3× dearer |
| Test B evaluation | 3–5 worker-hours | About 1.3 million raw steps per parent |
| **Total with saved critics** | **13–23 worker-hours** | One worker is one process on a shared GPU |
| Extra if critics must be retrained | 17 (L40) to 38 (A10) worker-hours | 12 parents × 4 positions. L40: 18–23.5 minutes per position. A10: 46–48 (dog) |

With two workers per GPU: about **7–12 GPU-hours** with saved critics, or **15–31** with retraining. Set a hard cap of **40 GPU-hours**. The one-parent trial replaces these estimates.

Delta was already short of hours for Experiment 2 on 21 December, so NRP may be the better place. That needs the saved files copied there.

## The two-action robot

Test A gets easier with two actions, such as left and right track speed:

1. Take about 50 saved simulator states: open ground, near an obstacle, turning, slipping.
2. Try a 9 × 9 grid of first actions in each, with 16 paired rollouts per point. That is 64,800 rollouts.
3. Compare the simulator's map with the small and large critic's maps. Weak brakes show up as a map that keeps rising where the real one turns down.
4. Repeat the noise test at 0.5×, 1× and 1.25×.
5. Run the same line/brakes swap.

Points to watch:

- **Do not assume the effect will appear.** It was absent in the hand tasks. Those have 39 actions, about as many as dog-run's 38, so the number of actions alone does not explain it.
- A robot often drives with the average action. Then extra noise matters mostly in training. Overshoot still matters when driving.
- Give both critics the same inputs. Extra simulator information can change critic shape by itself (2608.07228).
- "Same critic shape on the robot" would be a result. "Same cause on the robot" needs the swap test too.

## My honest expectation

I would put a full pass at about one in three. This is judgement, not a calculation. The frozen-critic gap is strong, but noise explained little of it, and two offline papers found bigger critics become sharper or rougher, not straighter.
