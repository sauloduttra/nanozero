"""Monte Carlo Tree Search with UCB1.

The four phases of MCTS, one iteration:

  1. SELECT.  Starting from the root, descend the tree picking the child
     that maximizes the UCB1 score:

        UCB1(child) = Q(child) + c * sqrt(ln(N_parent) / N_child)

     where Q is the average reward observed through that child and
     N is visit count.  The exploration constant c trades off
     exploitation (Q) against exploration (sqrt(...)).  c = sqrt(2)
     is the standard "UCB1 constant" from Auer-Cesa-Bianchi-Fischer 2002.

  2. EXPAND.  Once we reach a node with unexplored legal moves, add one
     new child for an unexplored move and select it.

  3. SIMULATE.  From the new child, play out the game with uniformly-random
     moves until terminal.  Return the result.

  4. BACKUP.  Walk from the new leaf back to the root, incrementing each
     node's visit count and accumulating the result -- NEGATED at each
     level to reflect the alternating-player perspective.

After N iterations, `search()` returns the root child with the highest
VISIT COUNT (not highest Q -- visits are robust to noise; in AlphaZero
this is also the policy target).

References:
  Browne et al. 2012 -- "A Survey of MCTS Methods" (IEEE TCIAIG)
  Kocsis & Szepesvari 2006 -- "Bandit based Monte-Carlo Planning"
                              (the original UCT paper)
"""
from __future__ import annotations

import math
import random
from typing import Hashable

from nanozero.game import Game


class MCTSNode:
    """Tree node owns a (immutable) game state + UCB stats + children."""
    __slots__ = ("state", "parent", "move", "children", "visits",
                 "total_value", "untried_moves", "player_to_move")

    def __init__(self, state: Game, parent: "MCTSNode | None" = None,
                 move: Hashable | None = None):
        self.state          = state
        self.parent         = parent
        self.move           = move
        self.children: dict[Hashable, "MCTSNode"] = {}
        self.visits         = 0
        self.total_value    = 0.0    # sum of rewards from PLAYER-TO-MOVE's perspective at parent
        # Cache legal moves at construction time
        self.untried_moves: list[Hashable] = list(state.legal_moves())
        self.player_to_move = state.current_player() if not state.is_terminal() else 0

    @property
    def q_value(self) -> float:
        return self.total_value / self.visits if self.visits else 0.0

    def is_fully_expanded(self) -> bool:
        return not self.untried_moves

    def is_leaf(self) -> bool:
        return not self.children

    def best_child_by_uct(self, c: float) -> "MCTSNode":
        """UCB1 selection.  Score is from the PARENT's perspective:
        the parent picked this child to maximize parent's expected value,
        which equals NEGATIVE of the child node's perspective (alternating
        players).  We store total_value already from parent's view so
        q_value >= 0 means "good for the parent".
        """
        log_visits_parent = math.log(self.visits) if self.visits > 0 else 0.0
        best, best_score = None, -float("inf")
        for child in self.children.values():
            if child.visits == 0:
                # Unvisited children should never be encountered after
                # expansion fills them; defensively give them +inf.
                return child
            exploit = child.q_value
            explore = c * math.sqrt(log_visits_parent / child.visits)
            score = exploit + explore
            if score > best_score:
                best, best_score = child, score
        return best  # type: ignore[return-value]


class MCTS:
    """Run MCTS searches against a game state.

    iterations -- the rollout budget per search() call.  Tic-Tac-Toe
                  reaches optimal play at ~500 iterations; Connect 4
                  benefits from 5000-20000.
    c          -- exploration constant (default sqrt(2)).
    seed       -- optional PRNG seed for reproducible behaviour in tests.
    """

    def __init__(self, iterations: int = 500, c: float = math.sqrt(2),
                 seed: int | None = None):
        self.iterations = iterations
        self.c = c
        self.rng = random.Random(seed)

    def search(self, root_state: Game) -> Hashable:
        """Return the move with the highest visit count after `iterations`
        rollouts from `root_state`."""
        root = MCTSNode(root_state)
        for _ in range(self.iterations):
            leaf = self._select_and_expand(root)
            result = self._simulate(leaf.state)
            self._backup(leaf, result)
        # Choose the most-visited child.  Visit count is more robust than
        # raw Q on noisy estimates and is the AlphaZero policy target.
        best_move = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
        return best_move

    # ----- phases ---------------------------------------------------------

    def _select_and_expand(self, node: MCTSNode) -> MCTSNode:
        """Walk down using UCB1 until we hit a node that either
        (a) is terminal, or (b) has an unexpanded move.  In case (b),
        expand one new child and return it."""
        while not node.state.is_terminal():
            if not node.is_fully_expanded():
                # Expand a random unvisited move
                idx = self.rng.randrange(len(node.untried_moves))
                move = node.untried_moves.pop(idx)
                child_state = node.state.make_move(move)
                child = MCTSNode(child_state, parent=node, move=move)
                node.children[move] = child
                return child
            node = node.best_child_by_uct(self.c)
        return node

    def _simulate(self, state: Game) -> int:
        """Random playout from `state` to terminal.  Returns the winner
        in canonical form (+1, -1, or 0).

        No need to .copy() the state: every `make_move` returns a fresh
        object (immutable interface), so we never mutate the input.
        Skipping the deepcopy saves ~10x in Connect 4 rollouts.
        """
        current = state
        while not current.is_terminal():
            moves = current.legal_moves()
            move = self.rng.choice(moves)
            current = current.make_move(move)
        return current.winner()

    def _backup(self, node: MCTSNode, winner: int) -> None:
        """Propagate the simulation result from `node` up to the root.

        The reward attributed to each node is from the PARENT's
        perspective (since the parent chose to descend through this
        child).  So a node where it's player X's turn carries the
        value of the OUTCOME for the player who just moved -- which is
        -X (player Y), since we negate when changing perspective.
        """
        cur: MCTSNode | None = node
        while cur is not None:
            cur.visits += 1
            # The value at `cur` is the outcome from the perspective of
            # whoever was ABOUT TO MOVE at `cur`'s parent (i.e., NOT
            # cur.player_to_move).  Equivalently:  reward = +1 if the
            # winner is the OPPONENT of cur.player_to_move.
            if winner == 0:
                cur.total_value += 0.0
            elif cur.player_to_move == 0:
                # terminal node: use the original move's player
                cur.total_value += 0.0
            else:
                opponent = -cur.player_to_move
                cur.total_value += (1.0 if winner == opponent else -1.0)
            cur = cur.parent
