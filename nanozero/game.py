"""Game abstraction + two concrete games.

The `Game` interface is the contract every agent talks to.  Subclasses
fill in the rules; agents stay game-agnostic.

  current_player()  -> 1 or -1 (we use these as canonical labels)
  legal_moves()     -> list of action identifiers (game-specific)
  make_move(move)   -> returns a NEW game state (immutable interface)
  is_terminal()     -> bool
  winner()          -> 1 if player 1 won, -1 if player -1, 0 if draw
                       (only call after is_terminal() returns True)
  reward(player)    -> +1 if `player` won, -1 if lost, 0 if draw
  copy()            -> independent copy (used by MCTS for simulation)
  render()          -> human-readable string for terminal play
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Hashable


class Game(ABC):
    @abstractmethod
    def current_player(self) -> int: ...
    @abstractmethod
    def legal_moves(self) -> list[Hashable]: ...
    @abstractmethod
    def make_move(self, move: Hashable) -> "Game": ...
    @abstractmethod
    def is_terminal(self) -> bool: ...
    @abstractmethod
    def winner(self) -> int: ...
    @abstractmethod
    def render(self) -> str: ...

    def reward(self, player: int) -> int:
        w = self.winner()
        if w == 0:        return 0
        return 1 if w == player else -1

    def copy(self) -> "Game":
        return deepcopy(self)


# ============================================================================
#  Tic-Tac-Toe
# ============================================================================

class TicTacToe(Game):
    """3x3 Tic-Tac-Toe.

    Board is a length-9 list; cell index 0..8 in row-major order
    (top-left = 0, bottom-right = 8).
    Cell value: 0 = empty, +1 = X (player 1), -1 = O (player -1).
    """

    # 3-in-a-row lines: rows, columns, diagonals
    LINES = (
        (0, 1, 2), (3, 4, 5), (6, 7, 8),     # rows
        (0, 3, 6), (1, 4, 7), (2, 5, 8),     # cols
        (0, 4, 8), (2, 4, 6),                # diagonals
    )

    def __init__(self, board: list[int] | None = None, turn: int = 1):
        self.board: list[int] = list(board) if board else [0] * 9
        self.turn: int = turn

    def current_player(self) -> int:
        return self.turn

    def legal_moves(self) -> list[int]:
        if self._winner_from_board() != 0:
            return []
        return [i for i, c in enumerate(self.board) if c == 0]

    def make_move(self, move: int) -> "TicTacToe":
        if self.board[move] != 0:
            raise ValueError(f"cell {move} already occupied")
        new_board = list(self.board)
        new_board[move] = self.turn
        return TicTacToe(new_board, -self.turn)

    def is_terminal(self) -> bool:
        return self._winner_from_board() != 0 or not any(c == 0 for c in self.board)

    def winner(self) -> int:
        return self._winner_from_board()

    def _winner_from_board(self) -> int:
        for a, b, c in self.LINES:
            s = self.board[a] + self.board[b] + self.board[c]
            if s == 3:  return 1
            if s == -3: return -1
        return 0

    def render(self) -> str:
        chars = {0: ".", 1: "X", -1: "O"}
        rows = ["  " + " ".join(chars[self.board[r * 3 + c]] for c in range(3))
                for r in range(3)]
        return "\n".join(rows)

    def __hash__(self) -> int:
        return hash((tuple(self.board), self.turn))

    def __eq__(self, other) -> bool:
        return isinstance(other, TicTacToe) and self.board == other.board and self.turn == other.turn


# ============================================================================
#  Connect Four
# ============================================================================

class Connect4(Game):
    """Connect Four on a 7-wide x 6-tall board.

    Board is 6 rows x 7 cols, stored row-major.  Row 0 is the BOTTOM
    (gravity convention).  Move = column 0..6; piece drops to lowest
    empty row in that column.
    """

    ROWS = 6
    COLS = 7

    def __init__(self, board: list[int] | None = None, turn: int = 1):
        if board is None:
            self.board = [0] * (self.ROWS * self.COLS)
        else:
            self.board = list(board)
        self.turn = turn

    def _cell(self, row: int, col: int) -> int:
        return self.board[row * self.COLS + col]

    def _set(self, row: int, col: int, val: int) -> None:
        self.board[row * self.COLS + col] = val

    def current_player(self) -> int:
        return self.turn

    def legal_moves(self) -> list[int]:
        if self._winner_from_board() != 0:
            return []
        # A column is playable iff its top row is empty.
        top = self.ROWS - 1
        return [c for c in range(self.COLS) if self._cell(top, c) == 0]

    def make_move(self, move: int) -> "Connect4":
        # Find lowest empty row in column `move`
        for row in range(self.ROWS):
            if self._cell(row, move) == 0:
                new_game = Connect4(self.board, self.turn)
                new_game._set(row, move, self.turn)
                new_game.turn = -self.turn
                return new_game
        raise ValueError(f"column {move} is full")

    def is_terminal(self) -> bool:
        if self._winner_from_board() != 0:
            return True
        return all(self.board)        # board full -> draw

    def winner(self) -> int:
        return self._winner_from_board()

    def _winner_from_board(self) -> int:
        """Scan for any 4-in-a-row.  Slow but unambiguous; for a 7x6
        board it's well under a microsecond per call."""
        # Horizontal
        for r in range(self.ROWS):
            for c in range(self.COLS - 3):
                s = sum(self._cell(r, c + k) for k in range(4))
                if s == 4:  return 1
                if s == -4: return -1
        # Vertical
        for c in range(self.COLS):
            for r in range(self.ROWS - 3):
                s = sum(self._cell(r + k, c) for k in range(4))
                if s == 4:  return 1
                if s == -4: return -1
        # Diagonal up-right
        for r in range(self.ROWS - 3):
            for c in range(self.COLS - 3):
                s = sum(self._cell(r + k, c + k) for k in range(4))
                if s == 4:  return 1
                if s == -4: return -1
        # Diagonal up-left
        for r in range(self.ROWS - 3):
            for c in range(3, self.COLS):
                s = sum(self._cell(r + k, c - k) for k in range(4))
                if s == 4:  return 1
                if s == -4: return -1
        return 0

    def render(self) -> str:
        chars = {0: " . ", 1: " X ", -1: " O "}
        rows = []
        for r in range(self.ROWS - 1, -1, -1):
            rows.append("|" + "|".join(chars[self._cell(r, c)] for c in range(self.COLS)) + "|")
        rows.append(" " + "  ".join(str(c) for c in range(self.COLS)))
        return "\n".join(rows)
