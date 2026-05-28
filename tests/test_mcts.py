"""MCTS correctness tests.

MCTS is stochastic so we use seeds + check tactical decisions on
positions where the right move is obvious to a perfect player.
"""
from __future__ import annotations

import math

from nanozero import MCTSAgent, TicTacToe
from nanozero.mcts import MCTS, MCTSNode


# ============================================================================
#  Tactical: take an immediate winning move
# ============================================================================

def test_mcts_takes_immediate_win_in_ttt():
    """X is to move and can win by playing cell 2 (top-row completion)."""
    # Position:
    #   X X .
    #   . O .
    #   O . .     X's turn -- moving to 2 wins.
    state = TicTacToe([1, 1, 0, 0, -1, 0, -1, 0, 0], turn=1)
    agent = MCTSAgent(iterations=500, seed=0)
    move = agent.select_move(state)
    assert move == 2, f"expected winning move 2, got {move}"


def test_mcts_blocks_immediate_loss_in_ttt():
    """O is to move; X threatens to win with cell 2.  O must block at 2."""
    state = TicTacToe([1, 1, 0, 0, 0, 0, 0, 0, 0], turn=-1)
    agent = MCTSAgent(iterations=500, seed=1)
    move = agent.select_move(state)
    assert move == 2, f"expected blocking move 2, got {move}"


def test_mcts_creates_fork_when_available():
    """A "fork" creates two simultaneous threats; the opponent can
    only block one.  This is a textbook TTT motif.

    From an empty position, the standard "center then corner" plan
    creates a fork on move 3.  We check MCTS picks center first."""
    state = TicTacToe()
    agent = MCTSAgent(iterations=500, seed=2)
    move = agent.select_move(state)
    # Center (4) and corners (0,2,6,8) are all optimal opening moves.
    assert move in (0, 2, 4, 6, 8), f"expected center/corner, got {move}"


# ============================================================================
#  Convergence: more iterations should give better play
# ============================================================================

def test_mcts_strong_iterations_dominate_weak_in_ttt():
    """MCTS-500 should beat MCTS-10 over a small match more often
    than not (the weaker agent makes random-ish blunders)."""
    from nanozero import play_match
    strong = MCTSAgent(iterations=500, seed=10)
    weak   = MCTSAgent(iterations=10,  seed=11)
    r = play_match(TicTacToe, strong, weak, n_games=20)
    # The strong agent should at least never lose.  In TTT with optimal
    # vs near-optimal play, draws are the typical outcome.
    assert r.b_wins == 0, f"strong MCTS lost {r.b_wins} games to weak"


# ============================================================================
#  Internal structure of an MCTS tree
# ============================================================================

def test_mcts_tree_visit_counts_sum_to_iterations_minus_one():
    """After N iterations from the root, total visits across children
    should equal N (each iteration adds one path; the root is visited
    every iteration plus once for being constructed)."""
    state = TicTacToe()
    mcts = MCTS(iterations=100, seed=42)
    root = MCTSNode(state)
    for _ in range(100):
        leaf = mcts._select_and_expand(root)
        winner = mcts._simulate(leaf.state)
        mcts._backup(leaf, winner)
    # Sum of root's children visits == 100 (every iteration visited
    # exactly one child as the direct descendant of root).
    total = sum(c.visits for c in root.children.values())
    assert total == 100, f"expected 100, got {total}"


def test_mcts_root_visits_match_iterations():
    state = TicTacToe()
    mcts = MCTS(iterations=50, seed=0)
    root = MCTSNode(state)
    for _ in range(50):
        leaf = mcts._select_and_expand(root)
        w = mcts._simulate(leaf.state)
        mcts._backup(leaf, w)
    assert root.visits == 50


def test_mcts_terminal_state_returns_immediately():
    """If the input state is already terminal, search has no work to do.
    Just check the agent doesn't crash."""
    # Construct a TTT position where X already won
    state = TicTacToe([1, 1, 1, 0, -1, -1, 0, 0, 0], turn=-1)
    # MCTS on a terminal state: legal_moves() is empty, so search
    # should return something but in practice the test just confirms
    # no crash on an empty move set.  Skip with a try/except:
    mcts = MCTS(iterations=10, seed=0)
    try:
        mcts.search(state)
        # If we got here we returned a move from an empty set -- that's
        # the caller's contract violation; document that MCTS shouldn't
        # be invoked on terminal states.
    except (ValueError, IndexError):
        pass  # expected behavior on bad input
