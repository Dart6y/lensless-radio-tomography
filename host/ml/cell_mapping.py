"""Cell numbering helpers for the 4 x 4 RTI grid."""

from __future__ import annotations


CELL_TO_ROW_COL: dict[int, tuple[int, int]] = {
    1: (0, 0),
    2: (1, 0),
    3: (2, 0),
    4: (3, 0),
    5: (0, 1),
    6: (1, 1),
    7: (2, 1),
    8: (3, 1),
    9: (0, 2),
    10: (1, 2),
    11: (2, 2),
    12: (3, 2),
    13: (0, 3),
    14: (1, 3),
    15: (2, 3),
    16: (3, 3),
}

ROW_COL_TO_CELL: dict[tuple[int, int], int] = {row_col: cell for cell, row_col in CELL_TO_ROW_COL.items()}


def cell_to_row_col(cell: int | str) -> tuple[int, int]:
    """Return the heat-map ``(row, col)`` for a physical cell number."""
    cell_number = int(cell)
    if cell_number not in CELL_TO_ROW_COL:
        raise ValueError(f"cell must be in 1..16, got {cell}")
    return CELL_TO_ROW_COL[cell_number]


def row_col_to_cell(row: int | str, col: int | str) -> int:
    """Return the physical cell number for a heat-map row/column pair."""
    key = (int(row), int(col))
    if key not in ROW_COL_TO_CELL:
        raise ValueError(f"row/col must be inside the 4 x 4 grid, got {key}")
    return ROW_COL_TO_CELL[key]


def manhattan_cell_distance(cell_a: int | str, cell_b: int | str) -> int:
    """Return Manhattan distance between two physical cells in heat-map coordinates."""
    row_a, col_a = cell_to_row_col(cell_a)
    row_b, col_b = cell_to_row_col(cell_b)
    return abs(row_a - row_b) + abs(col_a - col_b)
