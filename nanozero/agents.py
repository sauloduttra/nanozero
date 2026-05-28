"""Agents: Random, Minimax with alpha-beta, MCTS.

All implement the `Agent.select_move(state) -> move` interface so they
swap freely in tournaments.
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Hashable

from nanozero.game import Game, TicTacToe
from nanozero.mcts import MCTS


class Agent(ABC):
    @abstractmethod
    def select_move(self, state: Game) -> Hashable: ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ============================================================================
#  Random
# ============================================================================

class RandomAgent(Agent):
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def select_move(self, state: Game) -> Hashable:
        return self.rng.choice(state.legal_moves())


# ============================================================================
#  Minimax with alpha-beta (used as TTT oracle in tests)
# ============================================================================

class MinimaxAgent(Agent):
    """Optimal Tic-Tac-Toe player via full game-tree search with
    alpha-beta pruning.  For TTT the search tree is small enough
    (~5,500 nodes) that we explore the whole thing in microseconds."""

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def select_move(self, state: Game) -> Hashable:
        player = state.current_player()
        best_score = -float("inf")
        best_moves = []
        for m in state.legal_moves():
            child = state.make_move(m)
            score = -self._negamax(child, -float("inf"), float("inf"), -player)
            if score > best_score:
                best_score = score
                best_moves = [m]
            elif score == best_score:
                best_moves.append(m)
        return self.rng.choice(best_moves)   # break ties randomly

    def _negamax(self, state: Game, alpha: float, beta: float, player: int) -> float:
        if state.is_terminal():
            return state.reward(player)
        best = -float("inf")
        for m in state.legal_moves():
            child = state.make_move(m)
            v = -self._negamax(child, -beta, -alpha, -player)
            if v > best: best = v
            if best > alpha: alpha = best
            if alpha >= beta: break
        return best


# ============================================================================
#  MCTS
# ============================================================================

class MCTSAgent(Agent):
    def __init__(self, iterations: int = 500, c: float | None = None,
                 seed: int | None = None):
        import math
        self.mcts = MCTS(iterations=iterations,
                         c=c if c is not None else math.sqrt(2),
                         seed=seed)
        self.iterations = iterations

    def select_move(self, state: Game) -> Hashable:
        return self.mcts.search(state)

    @property
    def name(self) -> str:
        return f"MCTSAgent(iters={self.iterations})"


# ============================================================================
#  Tournament harness
# ============================================================================

@dataclass
class MatchResult:
    a_name: str
    b_name: str
    a_wins: int
    b_wins: int
    draws:  int

    @property
    def n_games(self) -> int:
        return self.a_wins + self.b_wins + self.draws

    @property
    def a_win_rate(self) -> float:
        return self.a_wins / self.n_games if self.n_games else 0.0

    @property
    def draw_rate(self) -> float:
        return self.draws / self.n_games if self.n_games else 0.0

    def __str__(self) -> str:
        return (f"{self.a_name:32s} vs {self.b_name:32s} : "
                f"{self.a_wins:3d}W {self.draws:3d}D {self.b_wins:3d}L "
                f"  (a wins {self.a_win_rate * 100:.0f}%, "
                f"draws {self.draw_rate * 100:.0f}%)")


def play_match(game_factory, agent_a: Agent, agent_b: Agent,
               n_games: int = 100, swap_seats: bool = True) -> MatchResult:
    """Play `n_games` between agent_a and agent_b.  If swap_seats=True,
    alternate who plays first.  Returns wins/losses/draws FROM A's
    perspective (so if seats are swapped, the result accounts for that).
    """
    a_wins = b_wins = draws = 0
    for g_idx in range(n_games):
        state = game_factory()
        # Map "+1 player" to one of the two agents this game
        if swap_seats and g_idx % 2 == 1:
            plus, minus = agent_b, agent_a
        else:
            plus, minus = agent_a, agent_b
        while not state.is_terminal():
            agent = plus if state.current_player() == 1 else minus
            move = agent.select_move(state)
            state = state.make_move(move)
        w = state.winner()
        # Map back to A's perspective
        winner_agent = plus if w == 1 else (minus if w == -1 else None)
        if   winner_agent is agent_a: a_wins += 1
        elif winner_agent is agent_b: b_wins += 1
        else:                         draws += 1
    return MatchResult(agent_a.name, agent_b.name, a_wins, b_wins, draws)
