"""What the figures share.

They are drawn without ``matplotlib.pyplot``, so a script's or notebook's own figures, and the backend that shows them,
stay as they are.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from .errors import PocketknifeWarning


def new_figure(**kwargs: Any):
    from matplotlib.figure import Figure

    return Figure(**kwargs)


def subplots(nrows: int = 1, ncols: int = 1, *, figsize=None, layout: str | None = None, **kwargs: Any):
    """``pyplot.subplots`` without pyplot: (figure, axes)."""
    figure = new_figure(figsize=figsize, layout=layout)
    return figure, figure.subplots(nrows, ncols, **kwargs)


def save(figure, path: Path) -> str:
    figure.savefig(path, dpi=120, bbox_inches="tight")
    return path.name


def drawn(plot: Callable[..., str | None], *args: Any) -> str | None:
    """``plot(*args)``, a function that writes a figure to its last argument and returns the file name.

    A figure must not void a finished analysis.  If Matplotlib cannot draw it (often a label whose $...$ is LaTeX, but
    not a formula to Matplotlib), it is drawn again with every text as it is written, and left out if that fails too; a
    warning says so."""
    import matplotlib

    for plain in (False, True):
        try:
            with matplotlib.rc_context({"text.parse_math": False, "text.usetex": False} if plain else {}):
                return plot(*args)
        except Exception as error:  # noqa: BLE001
            reason = " ".join(f"{type(error).__name__}: {error}".split())
            warnings.warn(f"figure {Path(args[-1]).name}: Matplotlib could not draw it ({reason}); "
                          + ("it is left out" if plain else "its texts are shown as they are written"),
                          PocketknifeWarning, stacklevel=2)
    return None


def legend_label(name: str) -> str:
    """``name`` for a legend, from which Matplotlib leaves out labels that begin with an underscore."""
    return f" {name}" if name.startswith("_") else name


def line_styles(names: Iterable[str]) -> dict[str, dict[str, Any]]:
    """A colour and marker per name, all different for up to 60 names."""
    import matplotlib

    names = list(names)
    size = 10 if len(names) <= 10 else 20
    colors = matplotlib.colormaps[f"tab{size}"]
    return {name: {"color": colors(j % size), "marker": "osD"[j // size % 3]} for j, name in enumerate(names)}
