"""Bright, LaTeX-like Matplotlib style without an external LaTeX installation.

Only Matplotlib is required. No forced figure or axes aspect ratio.
"""
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

COLORS = {
    'blue': '#245DDD',
    'green': '#258D2E',
    'red': '#DF282B',
    'purple': '#8C48C9',
    'orange': '#ED8B24',
    'cyan': '#009DAA',
    'black': '#111111',
    'gray': '#858585',
}
PALETTE = tuple(COLORS[k] for k in ('blue', 'green', 'red', 'purple', 'orange', 'cyan'))

STYLE = {
    # STIX is shipped with Matplotlib: no TeX engine required.
    'text.usetex': False,
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 17,
    'axes.labelsize': 23,
    'axes.titlesize': 21,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 17,
    'axes.unicode_minus': False,
    'axes.linewidth': 1.6,
    'axes.prop_cycle': mpl.cycler(color=PALETTE),
    'lines.linewidth': 2.8,
    'lines.markersize': 8.5,
    'lines.markeredgewidth': 2.3,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'xtick.major.size': 8,
    'ytick.major.size': 8,
    'xtick.minor.size': 4,
    'ytick.minor.size': 4,
    'xtick.major.width': 1.6,
    'ytick.major.width': 1.6,
    'xtick.minor.width': 1.0,
    'ytick.minor.width': 1.0,
    'axes.grid': False,
    'legend.frameon': False,
    'legend.handlelength': 2.4,
    'legend.labelspacing': 0.35,
    'legend.borderaxespad': 0.4,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
    'savefig.dpi': 350,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
}


@contextmanager
def scientific_style():
    """Apply publication style temporarily; automatically restore rcParams."""
    with mpl.rc_context(STYLE):
        yield


def apply_plot_style():
    """Apply globally until Matplotlib rcParams are reset."""
    mpl.rcParams.update(STYLE)


def create_figure(figsize=(8.0, 6.6), *, box_aspect=None, constrained=True):
    """Create figure and axes. box_aspect=1 makes plotting box square, if desired."""
    fig, ax = plt.subplots(figsize=figsize, layout='constrained' if constrained else None)
    if box_aspect is not None:
        ax.set_box_aspect(box_aspect)
    return fig, ax


def style_axes(ax, *, xlabel=None, ylabel=None, title=None, xlim=None,
               ylim=None, minor_ticks=True, grid=False, box_aspect=None):
    """Format an existing axes without changing its scientific contents."""
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=9)
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=10)
    if title is not None:
        ax.set_title(title, pad=8)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if box_aspect is not None:
        ax.set_box_aspect(box_aspect)
    if minor_ticks:
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    if grid:
        ax.grid(True, which='major', alpha=0.20, linewidth=0.8)
    ax.tick_params(axis='both', which='major', pad=7)
    return ax


def plot_open_circles(ax, x, y, *, color=None, label=None, **kwargs):
    """Thick connecting line with white-filled circular markers."""
    if color is None:
        color = COLORS['blue']
    params = dict(color=color, label=label, marker='o', markerfacecolor='white',
                  markeredgecolor=color, markeredgewidth=2.3)
    params.update(kwargs)
    return ax.plot(x, y, **params)


def plot_static_square(ax, x, y, *, color=None, label=None, **kwargs):
    """Single standalone static-data marker (not part of a line)."""
    if color is None:
        color = COLORS['black']
    params = dict(color=color, label=label, linestyle='None', marker='s',
                  markersize=10, markerfacecolor=color, markeredgecolor=color)
    params.update(kwargs)
    return ax.plot(x, y, **params)


def add_legend(ax, *, loc='best', **kwargs):
    """Use only when labels exist; by default frameless."""
    return ax.legend(loc=loc, frameon=False, **kwargs)


def save_figure(fig, filename, *, dpi=350):
    """Export: vector PDF/SVG or high-resolution PNG, tightly cropped."""
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=dpi, bbox_inches='tight', pad_inches=0.08)
    return filename


# Compatibility aliases for older scripts.
make_figure = create_figure
finish_axes = style_axes
