"""Round-robin tournament: Random, Minimax, MCTS at 100, 500, 2000 iterations."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanozero import (
    Connect4,
    MCTSAgent,
    MinimaxAgent,
    RandomAgent,
    TicTacToe,
    play_match,
)


def section(title: str) -> None:
    print()
    print("=" * 72)
    print(f"  {title}")
    print("=" * 72)


def main():
    print("nanozero -- agent tournaments")
    print("-" * 30)

    # ------------------------------------------------------------------
    #  Tic-Tac-Toe
    # ------------------------------------------------------------------
    section("Tic-Tac-Toe (100 games per matchup, seats swapped)")
    matchups = [
        (MCTSAgent(iterations=500,  seed=0), RandomAgent(seed=0)),
        (MCTSAgent(iterations=500,  seed=1), MinimaxAgent(seed=0)),
        (MCTSAgent(iterations=100,  seed=2), MinimaxAgent(seed=0)),
        (MinimaxAgent(seed=0),               RandomAgent(seed=0)),
    ]
    for a, b in matchups:
        t0 = time.time()
        r = play_match(TicTacToe, a, b, n_games=100)
        elapsed = time.time() - t0
        print(f"  {r}    ({elapsed:.1f}s)")
    print()
    print("  EXPECTED:")
    print("    MCTS-500  vs Random      -> MCTS wins ~100% (Random has zero strategy)")
    print("    MCTS-500  vs Minimax     -> ~100% draws (TTT is a forced draw with optimal play)")
    print("    MCTS-100  vs Minimax     -> MCTS loses some / draws most (under-explored)")
    print("    Minimax   vs Random      -> Minimax wins ~all (some draws when Random gets lucky)")

    # ------------------------------------------------------------------
    #  Connect Four
    # ------------------------------------------------------------------
    section("Connect Four (10 games per matchup, MCTS at 1000 iterations)")
    matchups = [
        (MCTSAgent(iterations=1000, seed=10), RandomAgent(seed=10)),
        (MCTSAgent(iterations=300,  seed=11), RandomAgent(seed=11)),
    ]
    for a, b in matchups:
        t0 = time.time()
        r = play_match(Connect4, a, b, n_games=10)
        elapsed = time.time() - t0
        print(f"  {r}    ({elapsed:.1f}s)")
    print()
    print("  EXPECTED:")
    print("    MCTS-1000 vs Random  -> MCTS wins ~all  (C4 isn't even close vs random)")
    print("    MCTS-300  vs Random  -> MCTS wins majority but possible fluke losses")


if __name__ == "__main__":
    main()
