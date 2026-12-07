"""The four learning methods, written from scratch.

Every learner sees only observations, actions, observed rewards and observed
successors (Transition objects). None of them reads hidden cards or the
environment's internal state.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional

from .common import ACTIONS, ALPHA, END, GAMMA, Transition

MISSING = float("nan")


# ---------------------------------------------------------------------------
# 1. Model-based learning + fixed-policy evaluation
# ---------------------------------------------------------------------------
class LearnedModel:
    """Counts outcomes and estimates T(s,a,s') and R(s,a,s') from experience."""

    def __init__(self) -> None:
        self.sa_count: Dict[tuple, int] = defaultdict(int)
        self.sas_count: Dict[tuple, int] = defaultdict(int)
        self.sas_reward_sum: Dict[tuple, float] = defaultdict(float)
        self.states: set = set()  # every nonterminal state that was observed
        self.successors: Dict[tuple, List] = defaultdict(list)  # (s,a) -> [s']

    def observe(self, t: Transition) -> None:
        sa = (t.state, t.action)
        sas = (t.state, t.action, t.next_state)
        if self.sas_count[sas] == 0:
            self.successors[sa].append(t.next_state)
        self.sa_count[sa] += 1
        self.sas_count[sas] += 1
        self.sas_reward_sum[sas] += t.reward
        self.states.add(t.state)
        if t.next_state != END:
            self.states.add(t.next_state)

    def observed(self, s, a) -> bool:
        return self.sa_count.get((s, a), 0) > 0

    def prob(self, s, a, s2) -> float:
        return self.sas_count[(s, a, s2)] / self.sa_count[(s, a)]

    def mean_reward(self, s, a, s2) -> float:
        return self.sas_reward_sum[(s, a, s2)] / self.sas_count[(s, a, s2)]

    def outcomes(self, s, a):
        """[(s', count, probability, mean reward)] for an observed pair."""
        return [
            (s2, self.sas_count[(s, a, s2)], self.prob(s, a, s2), self.mean_reward(s, a, s2))
            for s2 in self.successors[(s, a)]
        ]

    def evaluate(
        self,
        policy: Callable,
        gamma: float = GAMMA,
        sweeps: Optional[int] = None,
        tol: Optional[float] = None,
        max_sweeps: int = 10_000,
    ):
        """Synchronous policy evaluation in the learned model, from V0 = 0.

        V_{k+1}(s) = sum_{s'} T(s,pi(s),s') [R(s,pi(s),s') + gamma V_k(s')]

        Missing information is kept as NaN instead of being filled with zero:
          * if (s, pi(s)) was never observed, V(s) is missing;
          * if a successor's value is missing, the backup is missing too.
        Returns (history, converged, n_sweeps); history[k] is V_k.
        """
        states = sorted(self.states)
        v = {s: 0.0 if self.observed(s, policy(s)) else MISSING for s in states}
        history = [dict(v)]
        converged = False
        n = 0
        limit = sweeps if sweeps is not None else max_sweeps
        while n < limit:
            new = {}
            for s in states:
                a = policy(s)
                if not self.observed(s, a):
                    new[s] = MISSING
                    continue
                total = 0.0
                for s2, _, p, r in self.outcomes(s, a):
                    cont = 0.0 if s2 == END else v.get(s2, MISSING)
                    total += p * (r + gamma * cont)
                new[s] = total
            n += 1
            delta = max(
                (abs(new[s] - v[s]) for s in states if not math.isnan(new[s]) and not math.isnan(v[s])),
                default=0.0,
            )
            v = new
            history.append(dict(v))
            if tol is not None and delta < tol:
                converged = True
                break
        return history, converged, n

    def value_status(self, policy: Callable, values: Dict) -> Dict:
        """Explain each state's value: observed, policy action unobserved, or
        affected by a successor whose value is missing."""
        status = {}
        for s in self.states:
            a = policy(s)
            if not self.observed(s, a):
                status[s] = "policy-action-unobserved"
            elif math.isnan(values.get(s, MISSING)):
                status[s] = "missing-successor"
            else:
                status[s] = "estimated"
        return status


# ---------------------------------------------------------------------------
# 2. Direct evaluation: every-visit Monte Carlo
# ---------------------------------------------------------------------------
class EveryVisitMC:
    def __init__(self, gamma: float = GAMMA) -> None:
        self.gamma = gamma
        self.return_sum: Dict = defaultdict(float)
        self.count: Dict = defaultdict(int)

    def process_episode(self, episode: List[Transition]):
        """Process one complete game. Returns [(state, return)] for every visit."""
        g = 0.0
        visits = []
        for t in reversed(episode):
            g = t.reward + self.gamma * g
            visits.append((t.state, g))
        visits.reverse()
        for s, ret in visits:
            self.return_sum[s] += ret
            self.count[s] += 1
        return visits

    def value(self, s) -> float:
        return self.return_sum[s] / self.count[s] if self.count.get(s) else MISSING

    def values(self) -> Dict:
        return {s: self.value(s) for s in self.count}


# ---------------------------------------------------------------------------
# 3. TD(0) policy evaluation
# ---------------------------------------------------------------------------
class TD0:
    def __init__(self, alpha: float = ALPHA, gamma: float = GAMMA) -> None:
        self.alpha, self.gamma = alpha, gamma
        self.v: Dict = defaultdict(float)
        self.visits: Dict = defaultdict(int)

    def update(self, t: Transition) -> dict:
        old = self.v[t.state]
        succ = 0.0 if t.next_state == END else self.v[t.next_state]
        target = t.reward + self.gamma * succ
        new = old + self.alpha * (target - old)
        self.v[t.state] = new
        self.visits[t.state] += 1
        return dict(old=old, reward=t.reward, successor=succ, target=target, new=new)

    def values(self) -> Dict:
        return {s: self.v[s] for s in self.visits}


# ---------------------------------------------------------------------------
# 4. Q-learning
# ---------------------------------------------------------------------------
class QLearner:
    def __init__(self, alpha: float = ALPHA, gamma: float = GAMMA) -> None:
        self.alpha, self.gamma = alpha, gamma
        self.q: Dict = defaultdict(float)  # (s, a) -> value, unseen pairs are 0
        self.visits: Dict = defaultdict(int)

    def max_q(self, s) -> float:
        if s == END:
            return 0.0
        return max(self.q[(s, a)] for a in ACTIONS)

    def update(self, t: Transition) -> dict:
        key = (t.state, t.action)
        old = self.q[key]
        best_next = self.max_q(t.next_state)
        target = t.reward + self.gamma * best_next
        new = old + self.alpha * (target - old)
        self.q[key] = new
        self.visits[key] += 1
        return dict(old=old, reward=t.reward, max_next=best_next, target=target, new=new)

    def greedy_actions(self, s) -> List[int]:
        best = self.max_q(s)
        return [a for a in ACTIONS if self.q[(s, a)] == best]

    def greedy(self, s, rng) -> int:
        """Greedy action; ties are broken randomly with the seeded generator."""
        best = self.greedy_actions(s)
        return best[0] if len(best) == 1 else int(best[rng.integers(len(best))])

    def act(self, s, epsilon: float, rng) -> int:
        """Epsilon-greedy. With epsilon 0 the exploration branch is skipped."""
        if epsilon > 0 and rng.random() < epsilon:
            return int(rng.integers(len(ACTIONS)))  # uniform over stick/hit
        return self.greedy(s, rng)

    def states(self) -> set:
        return {s for (s, _a) in self.visits}


def group_by_game(rows: Iterable[Transition], game_ids: Iterable[int]):
    games: Dict[int, List[Transition]] = {}
    for g, t in zip(game_ids, rows):
        games.setdefault(g, []).append(t)
    return [games[g] for g in sorted(games)]
