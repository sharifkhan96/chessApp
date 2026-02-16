import turtle
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple, Iterable


# =========================
# Helpers
# =========================

FILES = "abcdefgh"
RANKS = "12345678"


def in_bounds(f: int, r: int) -> bool:
    return 0 <= f < 8 and 0 <= r < 8


def to_square(f: int, r: int) -> str:
    return f"{FILES[f]}{RANKS[r]}"


def from_square(sq: str) -> Tuple[int, int]:
    return FILES.index(sq[0]), RANKS.index(sq[1])


def opponent(color: str) -> str:
    return "black" if color == "white" else "white"


# =========================
# Move
# =========================

@dataclass(frozen=True)
class Move:
    piece_id: str
    src: str
    dst: str
    capture_id: Optional[str] = None
    special: Optional[str] = None  # future: "castle_k", "castle_q", "en_passant", "promo"


# =========================
# Pieces (OOP)
# =========================

@dataclass
class Piece:
    id: str
    color: str
    square: str
    has_moved: bool = False

    @property
    def kind(self) -> str:
        return "piece"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        return []

    def _moves_in_rays(self, board: "Board", deltas: List[Tuple[int, int]]) -> Iterable[Move]:
        fx, ry = from_square(self.square)
        for dx, dy in deltas:
            x, y = fx + dx, ry + dy
            while in_bounds(x, y):
                dst = to_square(x, y)
                occ = board.occupant(dst)
                if occ is None:
                    yield Move(self.id, self.square, dst)
                else:
                    if board.pieces[occ].color != self.color:
                        yield Move(self.id, self.square, dst, capture_id=occ)
                    break
                x += dx
                y += dy


class Pawn(Piece):
    @property
    def kind(self) -> str:
        return "pawn"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        fx, ry = from_square(self.square)
        direction = 1 if self.color == "white" else -1

        # one step forward
        one = (fx, ry + direction)
        if in_bounds(*one):
            one_sq = to_square(*one)
            if board.occupant(one_sq) is None:
                yield Move(self.id, self.square, one_sq)

                # two steps forward if not moved and clear
                if not self.has_moved:
                    two = (fx, ry + 2 * direction)
                    if in_bounds(*two):
                        two_sq = to_square(*two)
                        if board.occupant(two_sq) is None:
                            yield Move(self.id, self.square, two_sq)

        # diagonal captures
        for dx in (-1, 1):
            cap = (fx + dx, ry + direction)
            if in_bounds(*cap):
                cap_sq = to_square(*cap)
                occ = board.occupant(cap_sq)
                if occ is not None and board.pieces[occ].color != self.color:
                    yield Move(self.id, self.square, cap_sq, capture_id=occ)


class Knight(Piece):
    @property
    def kind(self) -> str:
        return "knight"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        fx, ry = from_square(self.square)
        jumps = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
        for dx, dy in jumps:
            x, y = fx + dx, ry + dy
            if not in_bounds(x, y):
                continue
            dst = to_square(x, y)
            occ = board.occupant(dst)
            if occ is None:
                yield Move(self.id, self.square, dst)
            else:
                if board.pieces[occ].color != self.color:
                    yield Move(self.id, self.square, dst, capture_id=occ)


class Bishop(Piece):
    @property
    def kind(self) -> str:
        return "bishop"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        return self._moves_in_rays(board, [(1, 1), (1, -1), (-1, 1), (-1, -1)])


class Rook(Piece):
    @property
    def kind(self) -> str:
        return "rook"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        return self._moves_in_rays(board, [(1, 0), (-1, 0), (0, 1), (0, -1)])


class Queen(Piece):
    @property
    def kind(self) -> str:
        return "queen"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        return self._moves_in_rays(
            board,
            [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)],
        )


class King(Piece):
    @property
    def kind(self) -> str:
        return "king"

    def pseudo_legal_moves(self, board: "Board") -> Iterable[Move]:
        fx, ry = from_square(self.square)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                x, y = fx + dx, ry + dy
                if not in_bounds(x, y):
                    continue
                dst = to_square(x, y)
                occ = board.occupant(dst)
                if occ is None:
                    yield Move(self.id, self.square, dst)
                else:
                    if board.pieces[occ].color != self.color:
                        yield Move(self.id, self.square, dst, capture_id=occ)


# =========================
# Board (state + mapping)
# =========================

class Board:
    def __init__(self, origin_x: int = -280, origin_y: int = -280, cell: int = 80) -> None:
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.cell = cell

        self.square_to_xy: Dict[str, Tuple[int, int]] = {}
        for r in range(8):
            for f in range(8):
                sq = to_square(f, r)
                x = origin_x + f * cell
                y = origin_y + r * cell
                self.square_to_xy[sq] = (x, y)

        self.pieces: Dict[str, Piece] = {}
        self.occ: Dict[str, Optional[str]] = {sq: None for sq in self.square_to_xy}

        self.square_turtles: Dict[str, turtle.Turtle] = {}
        self.piece_turtles: Dict[str, turtle.Turtle] = {}

    def xy(self, square: str) -> Tuple[int, int]:
        return self.square_to_xy[square]

    def occupant(self, square: str) -> Optional[str]:
        return self.occ[square]

    def add_piece(self, piece: Piece) -> None:
        self.pieces[piece.id] = piece
        self.occ[piece.square] = piece.id

    def remove_piece(self, pid: str) -> None:
        if pid not in self.pieces:
            return
        sq = self.pieces[pid].square
        self.occ[sq] = None
        del self.pieces[pid]

    def move_piece(self, mv: Move) -> None:
        piece = self.pieces[mv.piece_id]

        if mv.capture_id is not None:
            self.remove_piece(mv.capture_id)

        self.occ[piece.square] = None
        piece.square = mv.dst
        piece.has_moved = True
        self.occ[mv.dst] = piece.id


# =========================
# Game (controller + UI)
# =========================

class Game:
    def __init__(self) -> None:
        turtle.tracer(0, 0)
        self.screen = turtle.Screen()
        self.screen.title("Chess (OOP, no exec)")
        self.screen.bgcolor("#404040")

        self.board = Board(origin_x=-280, origin_y=-280, cell=80)

        self.active_color = "white"
        self.selected_piece_id: Optional[str] = None

        self.square_color1 = "#18242b"
        self.square_color2 = "#84c9FB"
        self.highlight_color = "#CF6679"

        self._register_shapes()
        self._draw_board()
        self._setup_start_position()
        self._draw_pieces()

        turtle.tracer(1, 0)

    def _register_shapes(self) -> None:
        """
        Simple clean chess silhouettes.
        Names must match piece.kind: pawn, rook, knight, bishop, queen, king
        """

        # Pawn
        self.screen.register_shape("pawn", (
            (0, 14),
            (6, 10),
            (4, 5),
            (8, 1),
            (8, -6),
            (-8, -6),
            (-8, 1),
            (-4, 5),
            (-6, 10),
        ))

        # Rook
        self.screen.register_shape("rook", (
            (-10, -10),
            (10, -10),
            (10, -2),
            (6, -2),
            (6, 7),
            (10, 7),
            (10, 12),
            (-10, 12),
            (-10, 7),
            (-6, 7),
            (-6, -2),
            (-10, -2),
        ))

        # Knight (simple horse head)
        self.screen.register_shape("knight", (
            (-9, -10),
            (9, -10),
            (9, -2),
            (2, 0),
            (7, 6),
            (1, 13),
            (-6, 9),
            (-6, 0),
            (-9, -2),
        ))

        # Bishop
        self.screen.register_shape("bishop", (
            (0, 16),
            (6, 10),
            (4, 4),
            (8, 0),
            (8, -8),
            (-8, -8),
            (-8, 0),
            (-4, 4),
            (-6, 10),
        ))

        # Queen
        self.screen.register_shape("queen", (
            (-10, -10),
            (10, -10),
            (10, -2),
            (7, 2),
            (4, 9),
            (0, 13),
            (-4, 9),
            (-7, 2),
            (-10, -2),
        ))

        # King (with small cross top)
        self.screen.register_shape("king", (
            (-10, -10),
            (10, -10),
            (10, -2),
            (4, 0),
            (4, 8),
            (8, 8),
            (8, 12),
            (2, 12),
            (2, 16),
            (-2, 16),
            (-2, 12),
            (-8, 12),
            (-8, 8),
            (-4, 8),
            (-4, 0),
            (-10, -2),
        ))

    def _draw_board(self) -> None:
        for sq in self.board.square_to_xy.keys():
            t = turtle.Turtle(visible=False)
            t.shape("square")
            t.penup()
            t.turtlesize(4)  # 4*20 = 80 pixels
            x, y = self.board.xy(sq)
            t.goto(x, y)

            f, r = from_square(sq)
            is_dark = (f + r) % 2 == 0
            t.fillcolor(self.square_color1 if is_dark else self.square_color2)

            t.onclick(lambda x, y, s=sq: self.on_square_click(s))
            t.showturtle()
            self.board.square_turtles[sq] = t

    def _setup_start_position(self) -> None:
        for f in range(8):
            self.board.add_piece(Pawn(id=f"wp{f+1}", color="white", square=to_square(f, 1)))
        self.board.add_piece(Rook("wr1", "white", "a1"))
        self.board.add_piece(Knight("wk1", "white", "b1"))
        self.board.add_piece(Bishop("wb1", "white", "c1"))
        self.board.add_piece(Queen("wq", "white", "d1"))
        self.board.add_piece(King("wk", "white", "e1"))
        self.board.add_piece(Bishop("wb2", "white", "f1"))
        self.board.add_piece(Knight("wk2", "white", "g1"))
        self.board.add_piece(Rook("wr2", "white", "h1"))

        for f in range(8):
            self.board.add_piece(Pawn(id=f"bp{f+1}", color="black", square=to_square(f, 6)))
        self.board.add_piece(Rook("br1", "black", "a8"))
        self.board.add_piece(Knight("bk1", "black", "b8"))
        self.board.add_piece(Bishop("bb1", "black", "c8"))
        self.board.add_piece(Queen("bq", "black", "d8"))
        self.board.add_piece(King("bk", "black", "e8"))
        self.board.add_piece(Bishop("bb2", "black", "f8"))
        self.board.add_piece(Knight("bk2", "black", "g8"))
        self.board.add_piece(Rook("br2", "black", "h8"))

    def _draw_pieces(self) -> None:
        shapes = set(self.screen.getshapes())

        for pid, piece in self.board.pieces.items():
            if piece.kind not in shapes:
                raise ValueError(
                    f"Shape '{piece.kind}' not registered. Registered: {self.screen.getshapes()}"
                )

            t = turtle.Turtle(visible=False)
            t.penup()
            t.shape(piece.kind)
            t.turtlesize(3.6)
            t.left(90)

            if piece.color == "white":
                t.color("black")
                t.fillcolor("white")
            else:
                t.color("white")
                t.fillcolor("black")

            x, y = self.board.xy(piece.square)
            t.goto(x, y)

            t.onclick(lambda x, y, p=pid: self.on_piece_click(p))
            t.showturtle()
            self.board.piece_turtles[pid] = t

    # =========================
    # Click handlers
    # =========================

    def on_piece_click(self, pid: str) -> None:
        piece = self.board.pieces.get(pid)
        if piece is None:
            return

        if piece.color != self.active_color:
            if self.selected_piece_id is not None:
                self.on_square_click(piece.square)
            return

        self._unhighlight_selected()
        self.selected_piece_id = pid
        self._highlight_selected()

    def on_square_click(self, square: str) -> None:
        if self.selected_piece_id is None:
            return

        moves = self.legal_moves_for_selected()
        chosen = next((m for m in moves if m.dst == square), None)
        if chosen is None:
            return

        self.apply_move(chosen)

    # =========================
    # Rules
    # =========================

    def legal_moves_for_selected(self) -> List[Move]:
        pid = self.selected_piece_id
        if pid is None or pid not in self.board.pieces:
            return []
        piece = self.board.pieces[pid]
        return list(piece.pseudo_legal_moves(self.board))

    # =========================
    # Apply move + update UI
    # =========================

    def apply_move(self, mv: Move) -> None:
        self._unhighlight_selected()

        if mv.capture_id is not None:
            cap_t = self.board.piece_turtles.get(mv.capture_id)
            if cap_t is not None:
                cap_t.goto(1000, 1000)
                cap_t.hideturtle()
                del self.board.piece_turtles[mv.capture_id]

        self.board.move_piece(mv)

        moved_t = self.board.piece_turtles[mv.piece_id]
        x, y = self.board.xy(mv.dst)
        moved_t.goto(x, y)

        self.selected_piece_id = None
        self.active_color = opponent(self.active_color)

    # =========================
    # Highlight helpers
    # =========================

    def _highlight_selected(self) -> None:
        if self.selected_piece_id is None:
            return
        t = self.board.piece_turtles[self.selected_piece_id]
        t.fillcolor(self.highlight_color)

    def _unhighlight_selected(self) -> None:
        if self.selected_piece_id is None:
            return
        pid = self.selected_piece_id
        if pid not in self.board.pieces:
            return
        piece = self.board.pieces[pid]
        t = self.board.piece_turtles[pid]
        t.fillcolor("white" if piece.color == "white" else "black")


def main() -> None:
    Game()
    turtle.done()


if __name__ == "__main__":
    main()
