"""Figures and numbers for the SIPTA blog post on probly.

Run from the project root:

    uv run python docs/blog/isipta/make_figures.py

Writes two PNG files next to the post (``docs/blog/isipta/probly/``) and prints
the numbers quoted in the text. The toy problem is synthetic.
"""

from __future__ import annotations

import glob
import logging
from pathlib import Path
from typing import Any

from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import mpltern  # noqa: F401  # registers the "ternary" projection
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from sklearn.datasets import make_blobs
import torch
from torch import nn

from probly.decider import categorical_from_maximin
from probly.method.credal_ensembling import credal_ensembling
from probly.plot import PlotConfig, use_probly_style
from probly.representer import RepresentativeConvexCredalSetRepresenter

OUT = Path(__file__).parent / "probly"
OUT.mkdir(parents=True, exist_ok=True)

CONFIG = PlotConfig()
PINK = CONFIG.color_positive
INK = "#272727"  # text and outline color of the paper figures
TITLE = "black"
MUTED = "#7f8c8d"
CLASSES = ["dog", "fox", "cat"]
DPI = 200

# Fira Sans is the font of the paper figures. It is not bundled with matplotlib,
# so it is registered from the usual font folders (TeX Live ships it).
FONT_PATTERNS = (
    "/usr/local/texlive/*/texmf-dist/fonts/opentype/public/fira/FiraSans-*.otf",
    "~/Library/Fonts/FiraSans-*.[ot]tf",
    "/Library/Fonts/FiraSans-*.[ot]tf",
    "/usr/share/fonts/**/FiraSans-*.[ot]tf",
    "~/.local/share/fonts/**/FiraSans-*.[ot]tf",
)


def register_fira_sans() -> bool:
    """Make Fira Sans and Fira Mono known to matplotlib and report whether they were found."""
    patterns = [*FONT_PATTERNS, *(pattern.replace("FiraSans", "FiraMono") for pattern in FONT_PATTERNS)]
    paths = [path for pattern in patterns for path in glob.glob(str(Path(pattern).expanduser()), recursive=True)]
    for path in sorted(paths):
        font_manager.fontManager.addfont(path)
    return bool(paths)


HAS_FIRA_SANS = register_fira_sans()
use_probly_style()
plt.rcParams["font.monospace"] = ["Fira Mono", *plt.rcParams["font.monospace"]]
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
if not HAS_FIRA_SANS:
    logger.warning("Fira Sans not found: figures fall back to DejaVu Sans and will not match the paper figures")


# --------------------------------------------------------------------------- helpers
def style_simplex(ax: Any) -> None:  # noqa: ANN401  # mpltern axes are untyped
    """Class names in the corners, no ticks, dark outline."""
    for axis in (ax.taxis, ax.laxis, ax.raxis):
        axis.set_ticks([])
        axis.set_label_position("corner")
        axis.set_label_rotation_mode("horizontal")
        axis.label.set_color(INK)
        axis.label.set_fontsize(13)
        axis.label.set_fontweight("regular")
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(1.0)


def simplex_axes(fig: plt.Figure, position: tuple[int, int, int], title: str, subtitle: str | None = None) -> Any:  # noqa: ANN401  # mpltern axes are untyped
    """Add a clean ternary axis with class names in the corners."""
    ax = fig.add_subplot(*position, projection="ternary")
    ax.set_tlabel(CLASSES[0])
    ax.set_llabel(CLASSES[1])
    ax.set_rlabel(CLASSES[2])
    style_simplex(ax)
    ax.text(
        0.5,
        1.30,
        title,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
        color=TITLE,
    )
    if subtitle:
        ax.text(
            0.5,
            1.21,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.5,
            family="monospace",
            color=MUTED,
        )
    return ax


def fill_polygon(ax: Any, vertices: np.ndarray, color: str = PINK, alpha: float = 0.2) -> None:  # noqa: ANN401
    """Fill and outline a polygon given by barycentric vertices in winding order."""
    closed = np.vstack([vertices, vertices[:1]])
    ax.fill(closed[:, 0], closed[:, 1], closed[:, 2], color=color, alpha=alpha, linewidth=0)
    ax.plot(closed[:, 0], closed[:, 1], closed[:, 2], color=color, linewidth=1.8)


def hull_vertices(points: np.ndarray) -> np.ndarray:
    """Vertices of the convex hull of barycentric points, in winding order."""
    hull = ConvexHull(points[:, :2])
    return points[hull.vertices]


def clip_simplex(constraints: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Polygon ``{p in simplex : a @ p >= b for all (a, b)}`` via Sutherland-Hodgman clipping."""
    polygon = [np.eye(3)[i] for i in range(3)]
    for a, b in constraints:
        clipped = []
        for i, current in enumerate(polygon):
            previous = polygon[i - 1]
            f_cur, f_prev = a @ current - b, a @ previous - b
            if (f_cur >= 0) != (f_prev >= 0):
                t = f_prev / (f_prev - f_cur)
                clipped.append(previous + t * (current - previous))
            if f_cur >= 0:
                clipped.append(current)
        polygon = clipped
    return np.array(polygon)


def interval_polygon(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Polygon of all distributions p with lower <= p <= upper."""
    constraints = []
    for k in range(3):
        e = np.eye(3)[k]
        constraints += [(e, float(lower[k])), (-e, -float(upper[k]))]
    return clip_simplex(constraints)


def bound_line(ax: Any, k: int, value: float) -> None:  # noqa: ANN401
    """Draw the line p_k = value across the simplex."""
    rest = 1.0 - value
    ends = np.zeros((2, 3))
    ends[:, k] = value
    others = [i for i in range(3) if i != k]
    ends[0, others[0]] = rest
    ends[1, others[1]] = rest
    ax.plot(ends[:, 0], ends[:, 1], ends[:, 2], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)


def save(fig: plt.Figure, name: str) -> None:
    """Write a figure into the post folder."""
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("wrote %s", path)


# --------------------------------------------------------------------------- figure 1
def figure_representations() -> None:
    """Four ways to describe a credal set on the 3-class simplex."""
    fig = plt.figure(figsize=(13.0, 3.9))

    # (a) convex hull of finitely many distributions
    ax = simplex_axes(fig, (1, 4, 1), "Convex hull", "ConvexCredalSet")
    members = np.array(
        [
            [0.62, 0.26, 0.12],
            [0.50, 0.14, 0.36],
            [0.30, 0.22, 0.48],
            [0.28, 0.46, 0.26],
            [0.47, 0.40, 0.13],
            [0.42, 0.28, 0.30],
        ]
    )
    fill_polygon(ax, hull_vertices(members))
    ax.scatter(
        members[:, 0], members[:, 1], members[:, 2], color=PINK, s=26, zorder=3, edgecolor="white", linewidth=0.8
    )

    # (b) probability intervals
    ax = simplex_axes(fig, (1, 4, 2), "Probability intervals", "ProbabilityIntervalsCredalSet")
    lower, upper = np.array([0.25, 0.15, 0.20]), np.array([0.55, 0.45, 0.42])
    for k in range(3):
        bound_line(ax, k, lower[k])
        bound_line(ax, k, upper[k])
    fill_polygon(ax, interval_polygon(lower, upper))

    # (c) distance ball around a nominal distribution (total variation)
    ax = simplex_axes(fig, (1, 4, 3), "Distance ball", "DistanceBasedCredalSet")
    nominal, radius = np.array([0.45, 0.30, 0.25]), 0.14
    fill_polygon(ax, interval_polygon(nominal - radius, nominal + radius))
    ax.scatter(*nominal[:, None], color=PINK, s=30, zorder=3, edgecolor="white", linewidth=0.8)

    # (d) relative-likelihood level set of a Dirichlet
    ax = simplex_axes(fig, (1, 4, 4), "Dirichlet level set", "DirichletLevelSetCredalSet")
    alphas, threshold = np.array([7.0, 4.5, 3.5]), 0.35
    grid = np.array([[i, j, 200 - i - j] for i in range(1, 200) for j in range(1, 200 - i)]) / 200.0
    log_density = ((alphas - 1.0) * np.log(grid)).sum(-1)
    mode = (alphas - 1.0) / (alphas.sum() - 3.0)
    relative = np.exp(log_density - ((alphas - 1.0) * np.log(mode)).sum())
    ax.tricontourf(grid[:, 0], grid[:, 1], grid[:, 2], relative, levels=[threshold, 1.01], colors=[PINK], alpha=0.2)
    ax.tricontour(grid[:, 0], grid[:, 1], grid[:, 2], relative, levels=[threshold], colors=[PINK], linewidths=1.8)
    ax.scatter(*mode[:, None], color=PINK, s=30, zorder=3, edgecolor="white", linewidth=0.8)

    fig.subplots_adjust(wspace=0.32, top=0.74, bottom=0.08, left=0.03, right=0.97)
    save(fig, "credal-representations.png")


# --------------------------------------------------------------------------- toy problem
def train(member: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 300) -> None:
    """Plain full-batch training loop; probly does not prescribe one."""
    optimizer = torch.optim.Adam(member.parameters(), lr=1e-2)
    for _ in range(epochs):
        optimizer.zero_grad()
        nn.functional.cross_entropy(member(x), y).backward()
        optimizer.step()


def build_toy_problem() -> list[nn.Module]:
    """Train a credal ensembling predictor on three synthetic Gaussian clusters."""
    torch.manual_seed(1)
    x_np, y_np = make_blobs(
        n_samples=150, centers=[[-2.0, -1.0], [0.0, 2.5], [2.0, -1.0]], cluster_std=1.2, random_state=1
    )
    x, y = torch.tensor(x_np, dtype=torch.float32), torch.tensor(y_np)

    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 3))
    model = credal_ensembling(net, num_members=10, predictor_type="logit_classifier")
    for member in model:
        train(member, x, y)
    return model


# --------------------------------------------------------------------------- figure 2
def figure_credal_ensembling(model: list[nn.Module], x_query: torch.Tensor) -> None:
    """Credal ensembling for one query instance and three values of alpha."""
    alphas = [0.0, 0.3, 0.6]
    with torch.no_grad():
        credal_sets = [RepresentativeConvexCredalSetRepresenter(model, alpha=a).represent(x_query) for a in alphas]

    members = credal_sets[0].tensor.probabilities[0].numpy()
    full = credal_sets[0]
    decision = categorical_from_maximin(full).probabilities.argmax(-1)[0]
    logger.info("credal ensembling example, alpha=0:")
    logger.info("  lower %s upper %s", np.round(full.lower()[0].numpy(), 3), np.round(full.upper()[0].numpy(), 3))
    logger.info("  maximin decision: %s", CLASSES[decision])
    logger.info("  classes most probable for some member: %s", sorted({CLASSES[i] for i in members.argmax(-1)}))

    fig = plt.figure(figsize=(10.5, 4.0))
    for i, (alpha, credal_set) in enumerate(zip(alphas, credal_sets, strict=True)):
        kept = credal_set.tensor.probabilities[0].numpy()
        logger.info("  alpha=%s: %d of %d members kept", alpha, len(kept), len(members))
        ax = simplex_axes(fig, (1, 3, i + 1), f"\u03b1 = {alpha:g}", f"{len(kept)} of {len(members)} members kept")
        fill_polygon(ax, hull_vertices(kept))
        ax.scatter(
            members[:, 0],
            members[:, 1],
            members[:, 2],
            facecolor="white",
            edgecolor=PINK,
            s=24,
            linewidth=1.0,
            zorder=3,
            clip_on=False,
        )
        ax.scatter(
            kept[:, 0],
            kept[:, 1],
            kept[:, 2],
            color=PINK,
            s=24,
            zorder=4,
            edgecolor="white",
            linewidth=0.6,
            clip_on=False,
        )

    fig.suptitle("Credal ensembling", fontsize=15, fontweight="bold", color=TITLE, y=1.02)
    fig.subplots_adjust(wspace=0.3, top=0.74, bottom=0.08, left=0.03, right=0.97)
    save(fig, "credal-ensembling.png")


# --------------------------------------------------------------------------- figure 3
def efficiency(points: np.ndarray) -> float:
    """One minus the mean width of the class-wise probability intervals."""
    return float(1.0 - (points.max(0) - points.min(0)).mean())


def covers(points: np.ndarray, target: np.ndarray) -> bool:
    """Whether the convex hull of barycentric points contains the target distribution."""
    return bool(Delaunay(points[:, :2]).find_simplex(target[:2]) >= 0)


def figure_first_order_evaluation() -> None:
    """Coverage and efficiency on the simplex (left) next to the CIFAR-10H results of the paper (right)."""
    truth = np.array([0.58, 0.24, 0.18])
    large = np.array(
        [[0.72, 0.16, 0.12], [0.50, 0.10, 0.40], [0.22, 0.26, 0.52], [0.20, 0.55, 0.25], [0.48, 0.44, 0.08]]
    )
    small = np.array([[0.40, 0.28, 0.32], [0.30, 0.36, 0.34], [0.32, 0.44, 0.24], [0.44, 0.36, 0.20]])
    sets = {"large": large, "small": small}
    for name, points in sets.items():
        logger.info("%s credal set: covered=%s efficiency=%.2f", name, covers(points, truth), efficiency(points))

    fig = plt.figure(figsize=(11.0, 4.5))
    ax = fig.add_axes((0.05, 0.31, 0.36, 0.48), projection="ternary")
    ax.set_tlabel(CLASSES[0])
    ax.set_llabel(CLASSES[1])
    ax.set_rlabel(CLASSES[2])
    style_simplex(ax)

    large_hull = np.vstack([hull_vertices(large), hull_vertices(large)[:1]])
    ax.fill(large_hull[:, 0], large_hull[:, 1], large_hull[:, 2], color=PINK, alpha=0.2, linewidth=0)
    ax.plot(large_hull[:, 0], large_hull[:, 1], large_hull[:, 2], color=PINK, linewidth=1.6, linestyle=(0, (4, 2)))
    fill_polygon(ax, hull_vertices(small), alpha=0.55)
    ax.scatter(*truth[:, None], marker="*", s=170, color=INK, edgecolor="white", linewidth=0.8, zorder=5)

    handles = [
        Line2D([], [], marker="*", markersize=12, color=INK, markeredgecolor="white", linestyle="none"),
        Patch(facecolor=PINK, alpha=0.55, edgecolor=PINK),
        Patch(facecolor=PINK, alpha=0.2, edgecolor=PINK, linestyle=(0, (4, 2))),
    ]
    labels = [
        "ground-truth distribution",
        f"small credal set: not covered, efficiency {efficiency(small):.2f}",
        f"large credal set: covered, efficiency {efficiency(large):.2f}",
    ]
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.23, 0.0), frameon=False, fontsize=10.5, labelcolor=INK
    )
    fig.text(
        0.23, 0.915, "Coverage and efficiency", ha="center", va="center", fontsize=15, fontweight="bold", color=TITLE
    )

    # The right panel is Figure 8 of the paper, cropped from the PDF. It is scaled so that
    # its title has the same size as the title of the left panel, and placed so that both
    # titles sit at the same height.
    paper_scale = 0.9
    ax_paper = fig.add_axes((0.4775, 0.087, 0.55 * paper_scale, paper_scale))
    ax_paper.imshow(plt.imread(OUT / "coverage-efficiency.png"))
    ax_paper.axis("off")

    save(fig, "first-order-evaluation.png")


if __name__ == "__main__":
    figure_representations()
    figure_first_order_evaluation()
    credal_model = build_toy_problem()
    # A query far from the training data, where the ensemble members disagree.
    figure_credal_ensembling(credal_model, torch.tensor([[-4.0, 4.25]]))
