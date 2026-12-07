# HW7 submission — Blackjack

## AI-use declaration

I used Claude Code (Anthropic) as an assistant for this homework:

- it prepared worked notes for Part A and Part B (formulas and numbers), which I rewrote by hand
  in my notebook (`paper/`); it also checked the photos of my pages against the program;
- it wrote most of the Python code (`blackjack_rl/`, `part_c_replay.py`, `part_d_simulate.py`)
  and the first draft of this file.

The pages in `paper/` are handwritten by me and committed before the learning code, as photographed
(including my mistakes, which are listed in Part B and Part C below).

## Setup and reproduction

Python 3.12.6, Gymnasium 1.4.0 (`Blackjack-v1`, `natural=False`, `sab=False`), NumPy 2.5.5,
Matplotlib 3.11.2. Direct dependencies are in `requirements.txt`, the full environment in
`requirements-lock.txt`, and the versions used for the run in `outputs/versions.txt`.
No GPU or API key is needed.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python part_c_replay.py           # Part C: fixed-history replay -> outputs/paper-replay/
python part_d_simulate.py fixed   # Part D: fixed-policy evaluation -> outputs/fixed-policy/
python part_d_simulate.py qlearn  # Part D: Q-learning training + frozen evaluation -> outputs/q-learning/
python part_d_simulate.py         # both Part D steps (about 30 s)
```

Code layout:

| File | Content |
| --- | --- |
| `blackjack_rl/common.py` | state tuple, `END` marker, actions, fixed policy (hit below 20) |
| `blackjack_rl/learners.py` | `LearnedModel` (counts, T̂, R̂, synchronous policy evaluation), `EveryVisitMC`, `TD0`, `QLearner` |
| `part_c_replay.py` | loads `data/paper-games.csv` + `data/states.csv`, prints every step, compares with `paper/paper_results.csv` |
| `part_d_simulate.py` | Gymnasium games, logs, checkpoints, Q-learning, evaluation, plots |

The learners only receive `Transition(state, action, reward, next_state)`, where the state is the
observation (player sum, dealer card, usable ace) and a terminal step has `next_state = END`.
They never read hidden cards or the environment's internals.

## Part A — Count states and actions

Handwritten answers: [`paper/part_a_1.jpg`](paper/part_a_1.jpg) (Blackjack MDP and counts),
[`paper/part_a_2.jpg`](paper/part_a_2.jpg) (Durak, tic-tac-toe, Nim) and the first line of
[`paper/part_b_1.jpg`](paper/part_b_1.jpg) (largest Q-table). The handwritten pages do not contain the
Durak legal-action counts, the tic-tac-toe legal moves, the Nim action counts or the comparison table;
these are given only in the typed table below.

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (player sum 12–21, dealer card 1–10, usable ace) | 10·10·2 = 200 observations; 200·2 = 400 Q-entries | exact for this restricted observation; only part of the state (no sums 4–11, no END, no hidden card) | 2 labels: stick, hit | 2 | dealer's hidden card, future cards |
| Durak (2p, 36 cards, no transfer) | own hand; opponent hand given own hand + trump | C(36,6) = 1,947,792; C(29,6) = 475,020 | components only; full hidden state also needs the order of the 23 unknown stock cards | play one card / pick up / end attack | 6 openings; defence vs 10♣: A♣, 7♥, Q♥, pick up = 4 | opponent hand, stock order |
| Tic-tac-toe | 9 squares ∈ {empty, X, O} | 3⁹ = 19,683 | upper bound (illegal counts, double wins, moves after a win) | 9 square labels | 5 (X to move) | none |
| Nim (2,3,4), labelled piles | (a,b,c) + player to move | 3·4·5 = 60; ·2 = 120 | encoding count, not all reachable | (pile, number removed) | (2,3,4): 9; (0,1,2): 3; (0,0,0): 0 | none |

Durak needs by far the largest Q-table (huge hidden state and many card combinations).
The number of action labels is fixed by the representation, but how many are legal depends on the
position (occupied squares, empty piles, cards that cannot beat the attack).

## Part B — Paper calculations

Handwritten pages: [`paper/part_b_1.jpg`](paper/part_b_1.jpg) (model-based),
[`paper/part_b_2.jpg`](paper/part_b_2.jpg) (Monte Carlo, TD(0)),
[`paper/part_b_3.jpg`](paper/part_b_3.jpg) (Q-learning example). They are committed as photographed;
no correction was added on paper.

What the paper contains:

| Method | Written on paper |
| --- | --- |
| Model-based | T̂ = N(s,a,s')/N(s,a), the backup formula, (A,hit): 3 tries, 2/3 = 0.6667 to B, 1/3 = 0.333 to END; B: 2 tries, mean reward; V1(A) = 2/3·0 + 1/3·(−1) = −0.333, V1(B..E) = 0; V2(A) = −0.333 |
| Monte Carlo | returns per game (A: +1, −1, −1; B: +1, −1; C = D = E = 0); V(C) = V(D) = V(E) = 0 |
| TD(0) | the idea (update after every step) and final values A = −0.1400, B = −0.181, C = D = E = 0 |
| Q-learning | one worked update: Q(A,hit) = −0.1 + 0.1·(0 + 0.1 + 0.1) = −0.08 with max(0.1, 0) at B, and the difference from TD |

Known mistakes and gaps on the paper (the program results in Part C are the correct values):

- `part_b_1.jpg`, policy line: "D, E → stick" should be **B, E → stick**.
- `part_b_2.jpg`, TD(0) final: B = −0.181 should be **−0.0181** (a zero was dropped).
- Not on paper: the per-update TD(0) and Q-learning tables, the final Q-table with greedy actions,
  the MC averages for A (−1/3) and B (0), and V2 for B–E (all 0). These are printed in full by
  the replay program (`outputs/paper-replay/replay_log.txt`).

Correct final results (from the replay program, matching the method rules):

| Method | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model-based V1 = V2 | −0.3333 | 0 | 0 | 0 | 0 |
| Every-visit MC (counts 3, 2, 1, 1, 1) | −0.3333 | 0 | 0 | 0 | 0 |
| TD(0) after 2 passes | −0.1400 | −0.0181 | 0 | 0 | 0 |
| Q(stick) / Q(hit) after 2 passes | 0 / −0.1392 | −0.0181 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Greedy action | stick (untried) | hit (untried) | tie | tie | tie |

An untried action keeps its initial 0, which is not evidence that it is good: at B, hit looks best
only because stick received a −1. The four tables differ because model-based and MC average all the
data at once, while TD and Q-learning take small steps (α = 0.1) over only two passes, and
Q-learning backs up the maximum instead of the policy's action.

## Part C — Reproduce the calculations

Command: `python part_c_replay.py`. Output: [`outputs/paper-replay/replay_log.txt`](outputs/paper-replay/replay_log.txt)
(counts, T̂/R̂, both sweeps, MC returns, all 16 TD and 16 Q updates, final tables) and the full
comparison [`outputs/paper-replay/comparison.md`](outputs/paper-replay/comparison.md).

The paper values are transcribed in `paper/paper_results.csv` exactly as written on the photos.
Of the 19 values on paper, 18 agree with the program (exactly or up to rounding to 3–4 decimals)
and 1 is a paper error. The comparison also lists the program results that are not on paper.

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| model | P(B\|A,hit) | model | 0.6667 | 0.666667 | −0.000033 | 2/3 rounded |
| model | P(END\|A,hit) | model | 0.333 | 0.333333 | +0.000333 | 1/3 rounded |
| model | V(A) | sweep 1 | −0.333 | −0.333333 | −0.000333 | rounded |
| model | V(B), V(C), V(D), V(E) | sweep 1 | 0 | 0 | 0 | exact |
| model | V(A) | sweep 2 | −0.333 | −0.333333 | −0.000333 | rounded |
| mc | V(C), V(D), V(E) | pass 1 | 0 | 0 | 0 | exact |
| td | V(A) | final (pass 2) | −0.1400 | −0.140030 | −0.000030 | rounded |
| td | V(B) | final (pass 2) | −0.181 | −0.018100 | +0.162900 | **paper error**: a zero was dropped; −0.0181 is correct |
| td | V(C), V(D), V(E) | final (pass 2) | 0 | 0 | 0 | exact |
| q | Q(A,hit) | pass 1, game 4, step 1 | −0.08 | −0.080000 | 0 | exact |
| mc | V(A) | pass 1 | not on paper | −0.333333 | – | returns +1, −1, −1 are on paper but the average is not |
| q | Q(A,hit) | final | not on paper | −0.139220 | – | only one Q update was worked on paper |

The one numeric mismatch is a copying error on paper, not a difference in the method: the program's
TD update for B in pass 2, game 4 is 0.091 + 0.1·(−1 − 0.091) = −0.0181.

## Part D — Simulated games

### Fixed-policy value estimates

For each seed 11, 22, 33 the script plays 10,000 games with hit-below-20 (environment seeded at the
first reset only) and logs every step to `outputs/fixed-policy/games_seed{seed}.csv`
(seed, game, step, observation, action, reward, Gymnasium's next observation, the learner's next
state `END`/`obs`, terminal and truncated flags). The same saved games, in the same order, are fed
to the learned model, every-visit MC and TD(0).

- Checkpoint tables after 100 / 1,000 / 10,000 games, separated into **no usable ace** and
  **usable ace**, with visit counts: `outputs/fixed-policy/{model,mc,td}_seed{seed}_games{N}.txt`.
- All values in one file: `outputs/fixed-policy/values_long.csv`.
- Convergence and coverage: `outputs/fixed-policy/checkpoint_summary.json`.
- Frequent vs rare state comparison: [`outputs/fixed-policy/method_comparison.md`](outputs/fixed-policy/method_comparison.md).

Model-based evaluation (tolerance 1e‑6, max 10,000 sweeps) **converged at every checkpoint** in 5–12
sweeps: under this policy the observed chain only moves to a larger sum or from a soft to a hard
hand, so it has no cycles. Coverage: after 100 games only 96–118 of the 280 decision observations
were visited (sums 4–21 without usable ace, 12–21 with), after 1,000 games 243–247, after 10,000
all 280. Unvisited states are printed as `.` and left empty in the CSV — they are **not**
reported as 0. Whenever a state is visited, the policy action is taken there, so "policy action
unobserved" and "missing successor" never occurred (counts are 0 in the summary); the code would
mark such values as missing (`NaN`, `*` in the tables) instead of filling them from game rules.
There were **no cut-offs**.

Comparison (seed 11, 100 → 1,000 → 10,000 games):

| State | Visits | Model-based | Monte Carlo | TD(0) |
| --- | --- | --- | --- | --- |
| (20, 10, no ace) — frequent | 6 → 60 → 606 | 0.333 → 0.467 → 0.416 | 0.333 → 0.467 → 0.416 | 0.173 → 0.511 → 0.439 |
| (19, 10, no ace) — frequent | 7 → 61 → 447 | −0.295 → −0.665 → −0.729 | −0.286 → −0.689 → −0.736 | −0.279 → −0.775 → −0.723 |
| (12, 4, usable ace) — rare | 0 → 0 → 1 | — → — → −0.666 | — → — → −1.000 | — → — → −0.074 |

- Where sticking ends the game immediately (sum 20/21), model-based and MC are identical: both are
  the average observed reward. Elsewhere they are close but not equal: MC averages the actual
  returns from that state, the model combines estimated transitions with estimated successor values.
- With more games, the frequently visited estimates settle and the three seeds agree within a few
  hundredths for model/MC (e.g. (20,10) ≈ 0.42–0.45 at 10,000 games).
- TD(0) with constant α = 0.1 behaves like an average over the last ~10 visits, so even at 10,000
  games it stays noisy (seed 22, (20,10): TD 0.094 vs MC 0.417) and at rare states it is still close
  to its initial 0 (−0.074 after one visit, while MC shows the single return −1).
- At rare states the model-based value is the most stable, because it borrows the well-estimated
  values of the successor states; MC with 1–4 returns is just the average of those few games.

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α = 0.1, γ = 1, ε = 0.2 and ε = 0, exploration uniform over
stick/hit, greedy ties broken by `numpy.random.default_rng(training seed)`. Evaluation: frozen
greedy table, no exploration and no updates, 10,000 games, environment restarted with the
evaluation seed for every policy; ties broken by `default_rng(evaluation seed)`.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 11 | baseline hit<20 | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 11 | Q-learning ε=0.2 | 1011 | 4204 | 4894 | 902 | 0 | −0.0690 |
| 11 | Q-learning ε=0 | 1011 | 4102 | 4900 | 998 | 0 | −0.0798 |
| 22 | baseline hit<20 | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 22 | Q-learning ε=0.2 | 1022 | 4209 | 4847 | 944 | 0 | −0.0638 |
| 22 | Q-learning ε=0 | 1022 | 4161 | 4909 | 930 | 0 | −0.0748 |
| 33 | baseline hit<20 | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |
| 33 | Q-learning ε=0.2 | 1033 | 4178 | 4941 | 881 | 0 | −0.0763 |
| 33 | Q-learning ε=0 | 1033 | 4227 | 4877 | 896 | 0 | −0.0650 |

No training or evaluation game reached the 100-action safety limit, so no game was excluded.

### Plots and learned policies

- Training curves (mean reward per 1,000-game block, solid) with frozen evaluation (dashed) and the
  baseline (dotted): [`outputs/q-learning/training_curves.png`](outputs/q-learning/training_curves.png),
  data in `outputs/q-learning/training_curves.csv`.
- Greedy hit/stick maps for every seed and ε, usable ace and no usable ace:
  [`outputs/q-learning/greedy_policies.png`](outputs/q-learning/greedy_policies.png).
- Per seed/ε: `outputs/q-learning/policy_seed{seed}_eps{eps}.txt` (greedy policy, Q(stick), Q(hit),
  visit counts stick/hit, each split by usable ace) and `q_seed{seed}_eps{eps}.csv`.
- All numbers: `outputs/q-learning/results.json`, `outputs/q-learning/evaluation.md`.

### Explain your results

- **Model / values / action values.** Model-based learning estimates a model (T̂, R̂) and then
  computes state values from it; Monte Carlo and TD(0) learn state values directly; Q-learning
  learns action values Q(s,a).
- **Prediction vs control.** The first three evaluate the supplied hit-below-20 policy — they
  say how good it is but do not change it. Q-learning chooses actions (control): the max in its
  target learns about the greedy policy while it behaves ε-greedily.
- **Terminal transitions.** For a transition to END the continuation is 0, so the target is just
  the final reward (+1/0/−1). That is the only place a non-zero reward enters; TD and Q then pass
  it backwards one step per update, which is why they need many passes, while MC uses the whole
  return at once.
- **Usable aces.** With a usable ace a hit cannot bust, so the learned tables hit more often on
  soft hands (e.g. hit soft 17–18 against many dealer cards), while on hard hands they mostly stick
  on 13–16 against dealer 2–6. Usable-ace states are visited about 10× less, so these tables are noisier and differ more
  between seeds.
- **Exploration and coverage.** With ε = 0.2, almost every pair is tried (0–1 pairs with an untried
  action). With ε = 0, 16–21 pairs per seed were never tried (e.g. hit at hard 20 vs dealer 2);
  there the decision rests on the initial 0, not on evidence. ε = 0 still learned because a −1
  pushes the tried action below 0, and random tie-breaking gave some early variety. Its *training*
  curve is higher because it does not pay for random actions; the *evaluation* (greedy, no
  exploration) is what matters, and there the two settings were similar (−0.064 to −0.080).
- **Variation across seeds.** The baseline is ≈ −0.35 for all three evaluation seeds. The learned
  policies vary by about ±0.008 and their greedy maps differ in rarely visited cells.
- **Did Q-learning improve?** Yes, for **all six** trained tables (3 seeds × 2 ε): mean reward
  rose from about −0.35 to between −0.064 and −0.080, mainly by sticking at 17–19 instead of
  hitting. The baseline hits on 17–19 and busts often. This is finite training with a constant α:
  the tables are still noisy and are not guaranteed to be optimal.
