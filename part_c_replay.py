"""Part C: reproduce the paper calculations on exactly the supplied histories.

    python part_c_replay.py

Reads data/paper-games.csv and data/states.csv (no Gymnasium dealing),
prints every step and writes outputs/paper-replay/.
"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path

from blackjack_rl.common import ACTION_NAME, ACTIONS, END, GAMMA, ALPHA, Transition, fixed_policy
from blackjack_rl.learners import EveryVisitMC, LearnedModel, QLearner, TD0

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "paper-replay"

out = io.StringIO()


def say(line: str = "") -> None:
    print(line)
    out.write(line + "\n")


def fmt(x) -> str:
    if isinstance(x, float) and math.isnan(x):
        return "missing"
    return f"{x:+.6f}" if isinstance(x, float) else str(x)


def load():
    labels, by_tuple = {}, {}
    with open(ROOT / "data" / "states.csv", newline="") as f:
        for row in csv.DictReader(f):
            st = (int(row["player_sum"]), int(row["dealer_showing"]), int(row["usable_ace"]))
            labels[row["label"]] = st
            by_tuple[st] = row["label"]
    labels[END] = END
    by_tuple[END] = END

    games = {}
    with open(ROOT / "data" / "paper-games.csv", newline="") as f:
        for row in csv.DictReader(f):
            t = Transition(labels[row["state"]], int(row["action"]), float(row["reward"]), labels[row["next_state"]])
            terminated = row["terminated"].strip().lower() == "true"
            assert terminated == (t.next_state == END), row
            games.setdefault(int(row["game"]), []).append((int(row["step"]), t))
    ordered = [[t for _, t in sorted(games[g])] for g in sorted(games)]
    return ordered, by_tuple


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    games, name = load()
    L = lambda s: name[s]  # noqa: E731  label for printing
    prog = {}  # (method, item, stage) -> program value

    say("HW7 Part C - fixed-history replay")
    say(f"gamma = {GAMMA}, alpha = {ALPHA}, all tables start at 0")
    say("fixed policy: hit below 20, stick at 20 or 21")
    for label in "ABCDE":
        st = [s for s, n in name.items() if n == label][0]
        say(f"  {label} = {st}  policy: {ACTION_NAME[fixed_policy(st)]}")
    say()

    # ---------------------------------------------------------------- model
    say("=" * 72)
    say("1. MODEL-BASED LEARNING")
    say("=" * 72)
    model = LearnedModel()
    for game in games:
        for t in game:
            model.observe(t)
    states = sorted(model.states, key=L)
    for s in states:
        for a in ACTIONS:
            n = model.sa_count.get((s, a), 0)
            if n == 0:
                say(f"  ({L(s)}, {ACTION_NAME[a]}): unobserved")
                continue
            prog[("model", f"N({L(s)},{ACTION_NAME[a]})", "counts")] = n
            say(f"  ({L(s)}, {ACTION_NAME[a]}): N = {n}")
            for s2, c, p, r in model.outcomes(s, a):
                rewards = [t.reward for g in games for t in g if (t.state, t.action, t.next_state) == (s, a, s2)]
                say(f"      -> {L(s2)}: count {c}, T = {c}/{n} = {p:.6f}, "
                    f"R = mean{rewards} = {r:+.6f}")
                prog[("model", f"P({L(s2)}|{L(s)},{ACTION_NAME[a]})", "model")] = p
                prog[("model", f"R({L(s)},{ACTION_NAME[a]},{L(s2)})", "model")] = r
    history, _, _ = model.evaluate(fixed_policy, sweeps=2)
    say()
    say("Synchronous policy evaluation in the learned model (V0 = 0):")
    for k in (1, 2):
        say(f"  sweep {k}:")
        for s in states:
            a = fixed_policy(s)
            terms = []
            for s2, _, p, r in model.outcomes(s, a):
                cont = 0.0 if s2 == END else history[k - 1][s2]
                terms.append(f"{p:.4f}*({r:+g} + {cont:+.4f})")
            v = history[k][s]
            prog[("model", f"V({L(s)})", f"sweep {k}")] = v
            say(f"    V{k}({L(s)}) = {' + '.join(terms)} = {fmt(v)}")
    say()
    say("  final model-based table:  " + "  ".join(f"{L(s)}={history[2][s]:+.6f}" for s in states))
    say()

    # ---------------------------------------------------------------- MC
    say("=" * 72)
    say("2. DIRECT EVALUATION (every-visit Monte Carlo, one pass)")
    say("=" * 72)
    mc = EveryVisitMC()
    returns = {s: [] for s in states}
    for i, game in enumerate(games, 1):
        visits = mc.process_episode(game)
        for (s, g), t in zip(visits, game):
            returns[s].append(g)
        say(f"  game {i}: " + ", ".join(f"G({L(s)}) = {g:+g}" for s, g in visits))
    say()
    for s in states:
        v = mc.value(s)
        prog[("mc", f"N({L(s)})", "pass 1")] = mc.count[s]
        prog[("mc", f"V({L(s)})", "pass 1")] = v
        say(f"  {L(s)}: returns {returns[s]}, count {mc.count[s]}, average {fmt(v)}")
    say()

    # ---------------------------------------------------------------- TD
    say("=" * 72)
    say("3. TD(0), two passes over games 1-4 (values kept between games)")
    say("=" * 72)
    td = TD0()
    say(f"  {'pass':>4} {'game':>4} {'step':>4}  state  {'old':>10} {'reward':>7} {'V(next)':>10} {'target':>10} {'new':>10}")
    for p in (1, 2):
        for gi, game in enumerate(games, 1):
            for si, t in enumerate(game, 1):
                u = td.update(t)
                prog[("td", f"V({L(t.state)})", f"pass {p} game {gi} step {si}")] = u["new"]
                say(f"  {p:>4} {gi:>4} {si:>4}  {L(t.state):>3}->{L(t.next_state):<3} "
                    f"{u['old']:+10.6f} {u['reward']:+7g} {u['successor']:+10.6f} "
                    f"{u['target']:+10.6f} {u['new']:+10.6f}")
        say(f"  after pass {p}: " + "  ".join(f"{L(s)}={td.v[s]:+.6f}" for s in states))
    for s in states:
        prog[("td", f"V({L(s)})", "final")] = td.v[s]
    say()

    # ---------------------------------------------------------------- Q
    say("=" * 72)
    say("4. Q-LEARNING, fresh zero table, two passes over games 1-4")
    say("=" * 72)
    ql = QLearner()
    say(f"  {'pass':>4} {'game':>4} {'step':>4}  Q(s,a)        {'old':>10} {'reward':>7} {'maxQ(next)':>10} {'target':>10} {'new':>10}")
    for p in (1, 2):
        for gi, game in enumerate(games, 1):
            for si, t in enumerate(game, 1):
                u = ql.update(t)
                key = f"Q({L(t.state)},{ACTION_NAME[t.action]})"
                prog[("q", key, f"pass {p} game {gi} step {si}")] = u["new"]
                say(f"  {p:>4} {gi:>4} {si:>4}  {key:<13} {u['old']:+10.6f} {u['reward']:+7g} "
                    f"{u['max_next']:+10.6f} {u['target']:+10.6f} {u['new']:+10.6f}")
    say()
    say("  final Q-table:")
    say(f"  {'state':>5} {'Q(stick)':>10} {'Q(hit)':>10}  N(stick) N(hit)  greedy")
    for s in states:
        qs, qh = ql.q[(s, 0)], ql.q[(s, 1)]
        for a in ACTIONS:
            prog[("q", f"Q({L(s)},{ACTION_NAME[a]})", "final")] = ql.q[(s, a)]
        greedy = "tie (stick/hit)" if qs == qh else ACTION_NAME[ql.greedy_actions(s)[0]]
        untried = [ACTION_NAME[a] for a in ACTIONS if ql.visits.get((s, a), 0) == 0]
        note = f"  (untried: {', '.join(untried)})" if untried else ""
        say(f"  {L(s):>5} {qs:+10.6f} {qh:+10.6f}  {ql.visits.get((s, 0), 0):>8} {ql.visits.get((s, 1), 0):>6}  {greedy}{note}")
    say()

    # ---------------------------------------------------------------- compare
    paper = []
    with open(ROOT / "paper" / "paper_results.csv", newline="") as f:
        paper = list(csv.DictReader(f))
    rows = []
    mismatches = 0
    for r in paper:
        key = (r["method"], r["item"], r["stage"])
        if key not in prog:
            raise KeyError(f"paper entry without program value: {key}")
        pv, gv = float(r["paper_value"]), float(prog[key])
        diff = gv - pv
        if diff == 0:
            why = "exact match"
        elif abs(diff) < 5e-4:
            why = "paper value rounded"
        else:
            why = "MISMATCH"
            mismatches += 1
        note = (r.get("note") or "").strip()
        if why == "MISMATCH" and note:
            why = f"MISMATCH - {note}"
        rows.append((r["method"], r["item"], r["stage"], r["paper_value"], f"{gv:.6f}", f"{diff:+.6f}", why))
    on_paper = {(r["method"], r["item"], r["stage"]) for r in paper}
    # Program values that were not written on paper: listed, never invented as paper values.
    for key in prog:
        if key not in on_paper and (key[0] in ("model", "mc") or key[2] in ("final",)):
            rows.append((*key, "-", f"{float(prog[key]):.6f}", "-", "not written on paper"))
    not_on_paper = sum(1 for k in prog if k not in on_paper)

    md = ["# Part C - paper versus program", "",
          "Generated by `python part_c_replay.py`. Paper values are transcribed in `paper/paper_results.csv` "
          "from the handwritten pages `paper/part_b_*.jpg` exactly as written (including errors); "
          "program values keep full precision. Rows marked 'not written on paper' are program results for "
          "values the paper does not contain (every individual TD/Q update is in `replay_log.txt`).", "",
          "| Method | State / state-action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    md += ["| " + " | ".join(c.replace("|", "\\|") for c in r) + " |" for r in rows]
    md += ["", f"Compared with paper: {len(paper)} values, mismatches: {mismatches}. "
           f"Program values not on paper: {not_on_paper} (of {len(prog)})."]
    (OUT / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(OUT / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "item", "stage", "paper", "program", "difference", "explanation"])
        w.writerows(rows)

    say("=" * 72)
    say(f"Paper vs program: {len(paper)} paper values compared, mismatches = {mismatches}, "
        f"program values not on paper = {not_on_paper}")
    say(f"Written: {OUT.relative_to(ROOT)}/replay_log.txt, comparison.md, comparison.csv")
    (OUT / "replay_log.txt").write_text(out.getvalue(), encoding="utf-8")


if __name__ == "__main__":
    main()
