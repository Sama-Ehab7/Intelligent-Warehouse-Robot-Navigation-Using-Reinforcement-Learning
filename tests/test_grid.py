
import pytest

from environment.grid import WarehouseGrid
from environment.config import STATIC_SHELVES


def test_grid_dimensions():
    grid = WarehouseGrid()
    assert grid.grid.shape == (12, 12)


def test_start_position():
    grid = WarehouseGrid()
    assert grid.get_cell((0, 0)) == grid.START


def test_goal_position():
    grid = WarehouseGrid()
    assert grid.get_cell((11, 11)) == grid.GOAL


def test_static_obstacles():
    grid = WarehouseGrid()
    assert grid.is_obstacle((1, 0))
    assert grid.is_obstacle((5, 2))
    assert grid.is_obstacle((9, 2))


def test_empty_cell():
    grid = WarehouseGrid()
    assert grid.is_walkable((0, 1))


def test_obstacle_is_not_walkable():
    grid = WarehouseGrid()
    assert not grid.is_walkable((1, 0))
    assert not grid.is_walkable((5, 2))


def test_outside_grid():
    grid = WarehouseGrid()
    assert not grid.is_inside((12, 5))
    assert not grid.is_inside((-1, 0))


def test_goal_is_reachable():
    grid = WarehouseGrid()
    assert grid.has_valid_path()


def test_invalid_obstacle_position():
    with pytest.raises(ValueError):
        WarehouseGrid(obstacles={(20, 20)})


def test_obstacle_cannot_overlap_start():
    with pytest.raises(ValueError):
        WarehouseGrid(obstacles={(0, 0)})


# --------------------------------
# Shelf Tests
# --------------------------------

def test_static_shelves_are_loaded():
    grid = WarehouseGrid()
    assert grid.shelves == set(STATIC_SHELVES)


def test_shelf_has_separate_cell_type():
    grid = WarehouseGrid()
    assert grid.get_cell((4, 3)) == grid.SHELF


def test_shelf_is_detected():
    grid = WarehouseGrid()
    assert grid.is_shelf((4, 3))


def test_shelf_is_not_walkable():
    grid = WarehouseGrid()
    assert not grid.is_walkable((4, 3))


def test_empty_cell_is_not_a_shelf():
    grid = WarehouseGrid()
    assert not grid.is_shelf((0, 1))


def test_shelf_outside_grid_is_rejected():
    with pytest.raises(ValueError):
        WarehouseGrid(shelves={(20, 20)})


def test_shelf_cannot_overlap_start():
    with pytest.raises(ValueError):
        WarehouseGrid(shelves={(0, 0)})


def test_shelf_cannot_overlap_goal():
    with pytest.raises(ValueError):
        WarehouseGrid(shelves={(11, 11)})


def test_shelf_cannot_overlap_obstacle():
    with pytest.raises(ValueError):
        WarehouseGrid(
            obstacles={(2, 2)},
            shelves={(2, 2)}
        )


def test_custom_shelves_are_supported():
    custom_shelves = {(4, 4), (5, 4)}

    grid = WarehouseGrid(shelves=custom_shelves)

    assert grid.shelves == custom_shelves
    assert grid.is_shelf((4, 4))
    assert grid.is_shelf((5, 4))
