"""Part D: learn from simulated Blackjack games (Gymnasium Blackjack-v1).

    python part_d_simulate.py            # everything
    python part_d_simulate.py fixed      # fixed-policy evaluation only
    python part_d_simulate.py qlearn     # Q-learning training + evaluation only

Gymnasium only deals and resolves the games. The learners receive the
observation (player sum, dealer card, usable ace), the action, the observed
reward and the observed successor; terminal transitions are converted to END.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np

from blackjack_rl.common import ACTIONS, END, HIT, STICK, Transition, fixed_policy
from blackjack_rl.learners import EveryVisitMC, LearnedModel, QLearner, TD0

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
FIXED_DIR = OUT / "fixed-policy"
Q_DIR = OUT / "q-learning"

FIXED_SEEDS = (11, 22, 33)
FIXED_GAMES = 10_000
CHECKPOINTS = (100, 1_000, 10_000)
TOL, MAX_SWEEPS = 1e-6, 10_000

TRAIN_SEEDS = (11, 22, 33)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
TRAIN_GAMES = 50_000
EVAL_GAMES = 10_000
EPSILONS = (0.2, 0.0)
BLOCK = 1_000
ACTION_LIMIT = 100  # player actions per game

DEALER = range(1, 11)
SUMS = {0: range(4, 22), 1: range(12, 22)}  # possible decision sums by usable-ace flag


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_to_state(obs):
    return (int(obs[0]), int(obs[1]), int(obs[2]))


def play_game(env, choose, first_reset_seed=None, learner_update=None):
    """Play one game. `choose(state) -> action`. The environment is seeded only
    when first_reset_seed is given (the first reset of a run).

    Returns (transitions, raw_rows, cut_off, final_reward)."""
    obs, _ = env.reset(seed=first_reset_seed) if first_reset_seed is not None else env.reset()
    state = obs_to_state(obs)
    transitions, raw = [], []
    for _step in range(ACTION_LIMIT):
        action = choose(state)
        obs2, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        next_state = END if terminated else obs_to_state(obs2)
        t = Transition(state, action, float(reward), next_state)
        transitions.append(t)
        raw.append((obs_to_state(obs2), terminated, truncated))
        if learner_update is not None and not truncated:
            learner_update(t)
        if done:
            return transitions, raw, bool(truncated and not terminated), float(reward)
        state = next_state
    return transitions, raw, True, 0.0  # safety limit reached: a cut-off


# ---------------------------------------------------------------------------
# Table helpers
# ---------------------------------------------------------------------------
def fmt_val(v):
    return "   .   " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.3f}"


def grid_text(title, cell, ace):
    lines = [title, "sum\\dlr " + " ".join(f"{d:>7}" for d in ("A",) + tuple(range(2, 11)))]
    for s in SUMS[ace]:
        lines.append(f"{s:>7} " + " ".join(f"{cell((s, d, ace)):>7}" for d in DEALER))
    return "\n".join(lines)


def write_value_tables(path, method, values, visits, status=None):
    """Two grids per usable-ace flag: value and visit count. '.' = no estimate."""
    parts = []
    for ace in (0, 1):
        tag = "USABLE ACE" if ace else "NO USABLE ACE"
        def vcell(s):
            if s not in values or math.isnan(values[s]):
                return "   .   "
            mark = "*" if status and status.get(s) == "missing-successor" else ""
            return fmt_val(values[s]) + mark
        parts.append(grid_text(f"{method} - values, {tag}", vcell, ace))
        parts.append(grid_text(f"{method} - visits, {tag}", lambda s: str(visits.get(s, 0)), ace))
    legend = ("Legend: '.' = no estimate (state never visited / policy action never observed); "
              "'*' = affected by a successor with no estimate. Rows: player sum; columns: dealer card (A=1).")
    path.write_text(legend + "\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Fixed-policy evaluation
# ---------------------------------------------------------------------------
def run_fixed():
    FIXED_DIR.mkdir(parents=True, exist_ok=True)
    long_rows = []
    summary = []
    for seed in FIXED_SEEDS:
        env = make_env()
        games, cutoffs = [], []
        log_path = FIXED_DIR / f"games_seed{seed}.csv"
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action",
                        "reward", "next_player_sum", "next_dealer_showing", "next_usable_ace",
                        "learner_next_state", "terminal", "truncated"])
            for g in range(1, FIXED_GAMES + 1):
                trans, raw, cut, _ = play_game(env, fixed_policy, seed if g == 1 else None)
                for k, (t, (o2, term, trunc)) in enumerate(zip(trans, raw), 1):
                    w.writerow([seed, g, k, *t.state, t.action, t.reward, *o2,
                                "END" if t.next_state == END else "obs", term, trunc])
                games.append((g, trans, cut))
                if cut:
                    cutoffs.append(g)
        env.close()

        model, mc, td = LearnedModel(), EveryVisitMC(), TD0()
        td_visits = td.visits
        for g, trans, cut in games:
            for t in trans:  # every logged transition is a real observed step
                model.observe(t)
                td.update(t)
            if not cut:  # a cut-off has no complete return, so MC skips it
                mc.process_episode(trans)
            if g in CHECKPOINTS:
                hist, conv, n = model.evaluate(fixed_policy, tol=TOL, max_sweeps=MAX_SWEEPS)
                vm = hist[-1]
                st = model.value_status(fixed_policy, vm)
                visits = defaultdict(int)
                for (s, a), c in model.sa_count.items():
                    visits[s] += c
                tag = f"seed{seed}_games{g}"
                write_value_tables(FIXED_DIR / f"model_{tag}.txt", f"Model-based (seed {seed}, {g} games, "
                                   f"{n} sweeps, {'converged' if conv else 'NOT converged'})", vm, visits, st)
                write_value_tables(FIXED_DIR / f"mc_{tag}.txt", f"Every-visit MC (seed {seed}, {g} games)",
                                   mc.values(), mc.count)
                write_value_tables(FIXED_DIR / f"td_{tag}.txt", f"TD(0) (seed {seed}, {g} games)",
                                   td.values(), td_visits)
                missing_succ = sum(1 for v in st.values() if v == "missing-successor")
                unobs = sum(1 for v in st.values() if v == "policy-action-unobserved")
                summary.append(dict(seed=seed, games=g, model_sweeps=n, model_converged=conv,
                                    states_seen=len(model.states), states_policy_action_unobserved=unobs,
                                    states_missing_successor=missing_succ, cutoffs=len(cutoffs)))
                for ace in (0, 1):
                    for s_ in SUMS[ace]:
                        for d in DEALER:
                            s = (s_, d, ace)
                            long_rows.append([seed, g, s_, d, ace, visits.get(s, 0),
                                              _num(vm.get(s)), st.get(s, "unvisited"),
                                              _num(mc.value(s)) if mc.count.get(s) else "", mc.count.get(s, 0),
                                              _num(td.v[s]) if td_visits.get(s) else "", td_visits.get(s, 0)])
        print(f"fixed policy seed {seed}: {FIXED_GAMES} games, cut-offs {len(cutoffs)}")

    with open(FIXED_DIR / "values_long.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "games", "player_sum", "dealer_showing", "usable_ace", "visits",
                    "model_value", "model_status", "mc_value", "mc_count", "td_value", "td_count"])
        w.writerows(long_rows)
    with open(FIXED_DIR / "checkpoint_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    compare_states(long_rows)


def _num(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.6f}"


def compare_states(long_rows):
    """Compare the three methods at frequent and rare states."""
    final = [r for r in long_rows if r[1] == FIXED_GAMES]
    total = defaultdict(int)
    for r in final:
        total[(r[2], r[3], r[4])] += r[5]
    seen = [s for s in total if total[s] > 0]
    frequent = sorted(seen, key=lambda s: -total[s])[:4]
    rare = sorted(seen, key=lambda s: total[s])[:4]
    idx = {(r[0], r[1], r[2], r[3], r[4]): r for r in long_rows}
    lines = ["# Fixed policy - method comparison at frequent and rare states", "",
             "Visits = times the state was acted in. Empty cell = no estimate. "
             "Frequent/rare chosen by total visits over the three seeds after 10,000 games.", "",
             "| Group | State (sum, dealer, ace) | Seed | Games | Visits | Model-based | Monte Carlo | TD(0) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for group, states in (("frequent", frequent), ("rare", rare)):
        for s in states:
            for seed in FIXED_SEEDS:
                for g in CHECKPOINTS:
                    r = idx[(seed, g, *s)]
                    lines.append(f"| {group} | {s} | {seed} | {g} | {r[5]} | {r[6]} | {r[8]} | {r[10]} |")
    (FIXED_DIR / "method_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Q-learning
# ---------------------------------------------------------------------------
def train(seed, epsilon):
    env = make_env()
    rng = np.random.default_rng(seed)  # seeded action generator (exploration + ties)
    ql = QLearner()
    rewards, cutoffs = [], []
    for g in range(1, TRAIN_GAMES + 1):
        _, _, cut, r = play_game(env, lambda s: ql.act(s, epsilon, rng), seed if g == 1 else None, ql.update)
        if cut:
            cutoffs.append(g)
        else:
            rewards.append(r)
    env.close()
    return ql, rewards, cutoffs


def evaluate(policy_fn, eval_seed):
    env = make_env()
    w = l = d = cut = 0
    total = 0.0
    for g in range(1, EVAL_GAMES + 1):
        _, _, c, r = play_game(env, policy_fn, eval_seed if g == 1 else None)
        if c:
            cut += 1
            continue
        total += r
        w += r > 0
        l += r < 0
        d += r == 0
    env.close()
    n = w + l + d
    return dict(wins=w, losses=l, draws=d, cutoffs=cut, mean_reward=total / n if n else float("nan"))


def write_q(ql, path_csv, path_txt, title):
    with open(path_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer_showing", "usable_ace", "q_stick", "q_hit", "n_stick", "n_hit", "greedy"])
        for ace in (0, 1):
            for s_ in SUMS[ace]:
                for d in DEALER:
                    s = (s_, d, ace)
                    w.writerow([s_, d, ace, f"{ql.q[(s, STICK)]:.6f}", f"{ql.q[(s, HIT)]:.6f}",
                                ql.visits.get((s, STICK), 0), ql.visits.get((s, HIT), 0), greedy_label(ql, s)])
    parts = []
    for ace in (0, 1):
        tag = "USABLE ACE" if ace else "NO USABLE ACE"
        parts.append(grid_text(f"{title} - greedy policy, {tag} (H=hit, S=stick, ?=tie, .=unvisited)",
                               lambda s: greedy_label(ql, s), ace))
        parts.append(grid_text(f"{title} - Q(stick), {tag}", lambda s: fmt_val(ql.q[(s, STICK)]) if seen(ql, s) else "   .   ", ace))
        parts.append(grid_text(f"{title} - Q(hit), {tag}", lambda s: fmt_val(ql.q[(s, HIT)]) if seen(ql, s) else "   .   ", ace))
        parts.append(grid_text(f"{title} - visits stick/hit, {tag}",
                               lambda s: f"{ql.visits.get((s, STICK), 0)}/{ql.visits.get((s, HIT), 0)}", ace))
    path_txt.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def seen(ql, s):
    return any(ql.visits.get((s, a), 0) for a in ACTIONS)


def greedy_label(ql, s):
    if not seen(ql, s):
        return "."
    best = ql.greedy_actions(s)
    return "?" if len(best) > 1 else ("H" if best[0] == HIT else "S")


def run_qlearning():
    Q_DIR.mkdir(parents=True, exist_ok=True)
    curves, results = {}, []
    trained = {}
    for seed in TRAIN_SEEDS:
        for eps in EPSILONS:
            ql, rewards, cutoffs = train(seed, eps)
            trained[(seed, eps)] = ql
            tag = f"seed{seed}_eps{eps}"
            write_q(ql, Q_DIR / f"q_{tag}.csv", Q_DIR / f"policy_{tag}.txt", f"Q-learning seed {seed}, eps {eps}")
            blocks = [float(np.mean(rewards[i:i + BLOCK])) for i in range(0, len(rewards), BLOCK)]
            curves[tag] = blocks
            print(f"trained seed {seed} eps {eps}: {len(rewards)} complete games, cut-offs {len(cutoffs)}, "
                  f"last block mean {blocks[-1]:+.3f}")
            results.append(dict(phase="training", train_seed=seed, policy=f"Q-learning eps={eps}",
                                eval_seed="", games=TRAIN_GAMES, cutoffs=len(cutoffs),
                                mean_reward=float(np.mean(rewards))))

    for seed in TRAIN_SEEDS:
        es = EVAL_SEEDS[seed]
        base = evaluate(fixed_policy, es)
        results.append(dict(phase="evaluation", train_seed=seed, policy="baseline hit<20", eval_seed=es, **base))
        for eps in EPSILONS:
            ql = trained[(seed, eps)]
            tie_rng = np.random.default_rng(es)
            r = evaluate(lambda s, ql=ql, rng=tie_rng: ql.greedy(s, rng), es)
            results.append(dict(phase="evaluation", train_seed=seed, policy=f"Q-learning eps={eps} (frozen, greedy)",
                                eval_seed=es, **r))
        print(f"evaluated seed {seed} on {es}")

    with open(Q_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(Q_DIR / "training_curves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["block_end_game"] + list(curves))
        for i in range(max(len(c) for c in curves.values())):
            w.writerow([(i + 1) * BLOCK] + [f"{c[i]:.4f}" if i < len(c) else "" for c in curves.values()])

    lines = ["| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in results:
        if r["phase"] == "evaluation":
            lines.append(f"| {r['train_seed']} | {r['policy']} | {r['eval_seed']} | {r['wins']} | {r['losses']} | "
                         f"{r['draws']} | {r['cutoffs']} | {r['mean_reward']:+.4f} |")
    (Q_DIR / "evaluation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(curves, results, trained)


def plot(curves, results, trained):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    colors = {11: "tab:blue", 22: "tab:orange", 33: "tab:green"}
    for ax, eps in zip(axes, EPSILONS):
        for seed in TRAIN_SEEDS:
            c = curves[f"seed{seed}_eps{eps}"]
            x = np.arange(1, len(c) + 1) * BLOCK
            ax.plot(x, c, color=colors[seed], lw=1.4, label=f"training, seed {seed}")
            ev = next(r for r in results if r["phase"] == "evaluation" and r["train_seed"] == seed
                      and r["policy"].startswith(f"Q-learning eps={eps}"))
            ax.axhline(ev["mean_reward"], color=colors[seed], ls="--", lw=1,
                       label=f"frozen greedy eval, seed {EVAL_SEEDS[seed]}")
        base = np.mean([r["mean_reward"] for r in results if r["policy"] == "baseline hit<20"])
        ax.axhline(base, color="black", ls=":", lw=1.2, label="baseline hit<20 (eval mean of 3 seeds)")
        ax.set_title(f"Q-learning, epsilon = {eps}")
        ax.set_xlabel("training game")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"mean reward per {BLOCK}-game block")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Training (solid, with exploration) vs frozen greedy evaluation (dashed)")
    fig.tight_layout()
    fig.savefig(Q_DIR / "training_curves.png", dpi=130)
    plt.close(fig)

    cmap = ListedColormap(["#d9d9d9", "#4c78a8", "#e45756", "#f2cf5b"])  # unvisited, stick, hit, tie
    code = {".": 0, "S": 1, "H": 2, "?": 3}
    fig, axes = plt.subplots(len(TRAIN_SEEDS) * len(EPSILONS), 2, figsize=(9, 3.2 * 6))
    row = 0
    for seed in TRAIN_SEEDS:
        for eps in EPSILONS:
            ql = trained[(seed, eps)]
            for col, ace in enumerate((0, 1)):
                sums = list(SUMS[ace])
                grid = np.array([[code[greedy_label(ql, (s, d, ace))] for d in DEALER] for s in sums])
                ax = axes[row, col]
                ax.imshow(grid, cmap=cmap, vmin=0, vmax=3, aspect="auto", origin="lower")
                ax.set_yticks(range(len(sums)), sums, fontsize=6)
                ax.set_xticks(range(10), ["A"] + [str(d) for d in range(2, 11)], fontsize=6)
                ax.set_title(f"seed {seed}, eps {eps}, {'usable ace' if ace else 'no usable ace'}", fontsize=8)
            row += 1
    fig.text(0.5, 0.005, "blue = stick, red = hit, yellow = tie, grey = unvisited; x = dealer card, y = player sum",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(Q_DIR / "greedy_policies.png", dpi=120)
    plt.close(fig)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    (OUT).mkdir(exist_ok=True)
    (OUT / "versions.txt").write_text(
        f"python {sys.version.split()[0]}\ngymnasium {gym.__version__}\nnumpy {np.__version__}\n"
        "env: Blackjack-v1, natural=False, sab=False\n", encoding="utf-8")
    if what in ("all", "fixed"):
        run_fixed()
    if what in ("all", "qlearn"):
        run_qlearning()


if __name__ == "__main__":
    main()
