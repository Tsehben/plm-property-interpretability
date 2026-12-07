"""One figure style and one way to save, so every figure matches."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

BLUE, ORANGE, GREY, LIGHT = "#1f6fb4", "#e8820c", "#444444", "#b8bfc7"


def use_style() -> None:
    """Call once at the top of a notebook."""
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
        "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.2,
        "legend.frameon": False, "lines.linewidth": 2.0, "lines.markersize": 5.5,
    })


def layer_axis(ax, layers) -> range:
    """Evenly spaced layer ticks (32 and 33 would otherwise collide). Returns x."""
    x = range(len(layers))
    ax.set_xticks(list(x))
    ax.set_xticklabels(layers)
    ax.set_xlabel("ESM-2 layer")
    return x


def chance_line(ax, y: float = 0.5) -> None:
    ax.axhline(y, color="#888888", ls=":", lw=1.0, zorder=0)


def save(fig, folder, name: str) -> Path:
    """Write `name`.png and `name`.svg into `folder`; return the PNG path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.svg")
    fig.savefig(folder / f"{name}.png")
    return folder / f"{name}.png"
