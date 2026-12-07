"""Shared definitions: states, actions, the END marker and the fixed policy."""
from __future__ import annotations

from typing import NamedTuple, Tuple, Union

# A Blackjack observation: (player sum, dealer showing card, usable ace 0/1).
State = Tuple[int, int, int]

# Terminal marker with zero continuation value. Not a playable state.
END = "END"

STICK, HIT = 0, 1  # Gymnasium action numbers
ACTIONS = (STICK, HIT)
ACTION_NAME = {STICK: "stick", HIT: "hit"}

GAMMA = 1.0
ALPHA = 0.1


class Transition(NamedTuple):
    state: State
    action: int
    reward: float
    next_state: Union[State, str]  # a State, or END for a terminal transition


def fixed_policy(state: State) -> int:
    """Baseline from the assignment: hit below 20, stick at 20 or 21."""
    return HIT if state[0] < 20 else STICK


def state_str(state) -> str:
    if state == END:
        return END
    total, dealer, ace = state
    return f"({total},{dealer},{'ace' if ace else 'no-ace'})"
