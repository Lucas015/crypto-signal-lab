"""Shared chart styling for the notebooks.

Deliberately outside ``csl`` — the research core never imports matplotlib, so it
stays installable in an environment with no plotting stack.

The palette is a validated categorical set: hues are assigned in fixed slot order
and never cycled, and the three-series set clears colourblind separation on the
light chart surface (worst all-pairs deutan ΔE 9.2, normal-vision 24.0). Because
the aqua slot sits just under 3:1 contrast, every chart using it carries direct
labels or a legend rather than leaning on hue alone.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- chart chrome ---------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# --- categorical slots, in fixed order -----------------------------------
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
SERIES = (BLUE, ORANGE, AQUA)

#: Reference/context marks. Not a series — buy-and-hold is the baseline the
#: strategies are read against, so it is drawn as grey chrome, not as a peer.
REFERENCE = INK_MUTED

#: Reserved status colour, used only for the "this is broken" callout.
CRITICAL = "#d03b3b"


def use_style() -> None:
    """Apply the house style to matplotlib's global rcParams."""
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "figure.dpi": 130,
            "savefig.facecolor": SURFACE,
            "savefig.bbox": "tight",
            "axes.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,  # grid behind the marks, never over them
            "axes.prop_cycle": mpl.cycler(color=list(SERIES)),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 2.0,
            "lines.markersize": 6.0,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 9.5,
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Helvetica Neue",
                "Helvetica",
                "Arial",
                "DejaVu Sans",
            ],
        }
    )


#: Extra title padding, in points, needed to clear a subtitle line. The subtitle
#: is drawn in axes coordinates just above the frame, so the title has to be
#: lifted past it explicitly or the two overlap.
_SUBTITLE_PAD = 21


def titles(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    """Left-aligned title with an optional explanatory subtitle.

    The subtitle carries the reading instruction — what the reader should take
    from the chart — so a figure lifted out of the notebook still makes sense.
    """
    ax.set_title(title, pad=_SUBTITLE_PAD if subtitle else None)
    if subtitle:
        ax.text(
            0.0,
            1.015,
            subtitle,
            transform=ax.transAxes,
            fontsize=8.5,
            color=INK_SECONDARY,
            va="bottom",
            ha="left",
        )


def ygrid(ax: plt.Axes) -> None:
    """Horizontal hairline grid only — vertical gridlines add noise on a time axis."""
    ax.grid(axis="y", linewidth=0.8, color=GRID)
    ax.grid(axis="x", visible=False)


def label_last(ax: plt.Axes, x, y, text: str, color: str, dy: float = 0.0) -> None:
    """Direct-label a line at its right end.

    Mandatory when the aqua slot is on screen (sub-3:1 contrast), and better than
    a legend regardless: it removes the colour-to-name lookup entirely.
    """
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, dy),
        textcoords="offset points",
        color=color,
        fontsize=8.5,
        fontweight="bold",
        va="center",
        ha="left",
        annotation_clip=False,
    )
