
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from environment.grid import WarehouseGrid


def main():

    # Create warehouse
    warehouse = WarehouseGrid()

    # Get grid matrix
    grid = warehouse.get_grid()

    # Define colors for each cell type
    colors = [
        "white",       # 0 - Empty
        "dimgray",     # 1 - Obstacle
        "limegreen",   # 2 - Start
        "red",         # 3 - Goal
        "saddlebrown"  # 4 - Shelf
    ]

    cmap = ListedColormap(colors)
    norm = BoundaryNorm(
        [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
        cmap.N
    )

    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))

    ax.imshow(
        grid,
        cmap=cmap,
        norm=norm
    )

    # Add grid coordinates
    ax.set_xticks(range(warehouse.width))
    ax.set_yticks(range(warehouse.height))

    ax.set_xticklabels(range(warehouse.width))
    ax.set_yticklabels(range(warehouse.height))

    # Draw cell borders
    ax.set_xticks(
        [x - 0.5 for x in range(warehouse.width + 1)],
        minor=True
    )

    ax.set_yticks(
        [y - 0.5 for y in range(warehouse.height + 1)],
        minor=True
    )

    ax.grid(
        which="minor",
        color="black",
        linewidth=1
    )

    # Add legend
    legend_items = [
        Patch(facecolor="white", edgecolor="black", label="Empty Cell"),
        Patch(facecolor="dimgray", label="Obstacle"),
        Patch(facecolor="limegreen", label="Start"),
        Patch(facecolor="red", label="Goal"),
        Patch(facecolor="saddlebrown", label="Shelf")
    ]

    ax.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3
    )

    ax.set_title(
        "Intelligent Warehouse - Grid Layout",
        fontsize=15
    )

    ax.set_xlabel("X (Columns)")
    ax.set_ylabel("Y (Rows)")

    # Keep row 0 at the top
    ax.invert_yaxis()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
