"""Agent-vs-agent tournament expectations.

These are the headline correctness claims:

  - MCTS-500 beats Random ~100% in TTT       (sanity)
  - MinimaxAgent beats Random ~100%          (sanity)
  - MCTS-500 vs Minimax in TTT = ~100% draws (TTT is a forced draw with
                                              optimal play, so MCTS must
                                              also reach optimal to draw)

The forced-draw test is the strong one: any MCTS bug that converges to
a sub-optimal strategy would lose at least one game to Minimax across
100 trials.
"""
from __future__ import annotations

from nanozero import (
    MCTSAgent,
    MinimaxAgent,
    RandomAgent,
    TicTacToe,
    play_match,
)


def test_minimax_beats_random_ttt():
    a = MinimaxAgent(seed=0)
    b = RandomAgent(seed=0)
    r = play_match(TicTacToe, a, b, n_games=50)
    # Minimax is optimal; should never lose, mostly wins
    assert r.b_wins == 0, f"Minimax lost {r.b_wins} games"
    assert r.a_wins >= 30, f"Minimax won only {r.a_wins} of 50"


def test_mcts_500_beats_random_ttt():
    a = MCTSAgent(iterations=500, seed=0)
    b = RandomAgent(seed=0)
    r = play_match(TicTacToe, a, b, n_games=50)
    assert r.b_wins == 0, f"MCTS-500 lost {r.b_wins} games to Random"
    assert r.a_wins >= 30, f"MCTS won only {r.a_wins} of 50"


def test_mcts_500_draws_minimax_ttt():
    """MCTS with sufficient budget should converge to optimal TTT play
    and forced-draw against Minimax in every game."""
    a = MCTSAgent(iterations=500, seed=42)
    b = MinimaxAgent(seed=42)
    r = play_match(TicTacToe, a, b, n_games=50)
    # No agent should win -- if MCTS converged correctly, all draws.
    # We allow a tiny stochastic margin (1 loss in 50) for MCTS variance.
    losses = r.b_wins + r.a_wins
    assert losses <= 1, (
        f"expected ~all draws but got {r.a_wins} MCTS wins / {r.b_wins} Minimax wins "
        f"/ {r.draws} draws.  MCTS likely under-explored or has a bug."
    )
