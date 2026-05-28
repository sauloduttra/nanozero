"""Interactive: play Connect Four (or Tic-Tac-Toe) against the MCTS agent."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nanozero import Connect4, MCTSAgent, TicTacToe


def play(game_name: str = "connect4", iterations: int = 5000) -> None:
    if game_name.lower() in ("ttt", "tictactoe", "tic-tac-toe"):
        state = TicTacToe()
        prompt = "Your move (0-8, cells row-major top-left to bottom-right): "
    else:
        state = Connect4()
        prompt = "Your move (column 0-6): "

    agent = MCTSAgent(iterations=iterations, seed=42)
    you = 1   # human plays +1 (X)

    print(f"You are X (+1).  AI is O (-1), using MCTS with {iterations} iterations/move.")
    print(state.render())

    while not state.is_terminal():
        if state.current_player() == you:
            while True:
                try:
                    move = int(input(f"\n{prompt}").strip())
                    if move in state.legal_moves():
                        break
                    print(f"  illegal -- legal moves: {state.legal_moves()}")
                except (ValueError, EOFError, KeyboardInterrupt):
                    print("\nbye.")
                    return
            state = state.make_move(move)
        else:
            print(f"\nAI thinking ({iterations} rollouts)...")
            move = agent.select_move(state)
            print(f"AI plays {move}")
            state = state.make_move(move)
        print(state.render())

    w = state.winner()
    print()
    if w == 0:           print("  Result: draw.")
    elif w == you:       print("  Result: you win.  (suspicious!)")
    else:                print("  Result: AI wins.")


if __name__ == "__main__":
    game = sys.argv[1] if len(sys.argv) > 1 else "connect4"
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    play(game, iters)
