"""nanozero - Monte Carlo Tree Search game AI from scratch.

Implements the algorithmic backbone of AlphaGo Zero / AlphaZero / MuZero
without the neural network -- pure UCB1 tree search with random rollouts.
Two games (Tic-Tac-Toe and Connect Four) and three agents (Random,
Minimax with alpha-beta pruning, and MCTS).

Quick start:

    from nanozero import TicTacToe, MCTSAgent, RandomAgent
    from nanozero.agents import play_match

    game = TicTacToe()
    a, b = MCTSAgent(iterations=500), RandomAgent()
    result = play_match(game, a, b, n_games=100)
    # MCTS should win nearly every game

The v0.2.0 promise on the roadmap: PUCT-style MCTS guided by a
nanograd-trained policy + value net (the actual AlphaZero algorithm).
"""
from nanozero.agents import (
    Agent,
    MCTSAgent,
    MinimaxAgent,
    RandomAgent,
    play_match,
)
from nanozero.game import Connect4, Game, TicTacToe
from nanozero.mcts import MCTS, MCTSNode

__all__ = [
    "Game", "TicTacToe", "Connect4",
    "MCTS", "MCTSNode",
    "Agent", "RandomAgent", "MinimaxAgent", "MCTSAgent",
    "play_match",
]

__version__ = "0.1.0"
