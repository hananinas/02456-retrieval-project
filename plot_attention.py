"""Static attention figures: two token columns joined by edges whose width is the attention weight.

    python plot_attention.py                              # the example sentences, layer 12 head 3
    python plot_attention.py --head 12:3 12:mean rollout  # several panels side by side
    python plot_attention.py --text "Your own sentence."

--head takes LAYER:HEAD, LAYER:mean or rollout. Layers count from 1, heads from 0.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[0]
sys.path.insert(0, str(ROOT))


def display_token(token: str) -> str:
    return token.replace("\u0120", " ").replace("\u010a", "\u21b5")


def prepare(encoder) -> None:
    """Make an HF tower return attention weights."""
    if hasattr(encoder, "collect_attention"):
        encoder.model.set_attn_implementation("eager")
        encoder.collect_attention = True

SENTENCES = {
    "trophy": "The trophy didn't fit into the brown suitcase because it was too big.",
    "animal": "The animal didn't cross the street because it was too tired.",
    "rain": "Although the rain started right after we left the park and soaked our jackets, we still enjoyed it.",
    "bee": ("According to all known laws of aviation, there is no way a bee should be able to fly. "
            "Its wings are too small to get its fat little body off the ground. "
            "The bee, of course, flies anyway because bees don't care what humans think is impossible."),
}

MIN_WEIGHT = 0.05  # edges lighter than this are hidden
SCALE = 8.0  # line width in points of a weight of 1
MAX_LEN = 128
DPI = 200
PANEL_WIDTH = 5.0  # inches
ROW_HEIGHT = 0.24  # inches per token


def parse_view(spec: str, layers: int, heads: int):
    """'rollout' or (layer, head) with head an int or 'mean'."""
    if spec == "rollout":
        return spec
    layer, _, head = spec.partition(":")
    try:
        layer = int(layer)
        head = head if head == "mean" else int(head)
    except ValueError:
        sys.exit(f"bad --head '{spec}': use LAYER:HEAD, LAYER:mean or rollout")
    if not 1 <= layer <= layers or (head != "mean" and not 0 <= head < heads):
        sys.exit(f"--head '{spec}' is out of range: layers 1-{layers}, heads 0-{heads - 1}")
    return layer, head


def view_name(view) -> str:
    return view if view == "rollout" else f"L{view[0]}H{view[1]}"


def view_title(view) -> str:
    if view == "rollout":
        return "Rollout"
    return f"Layer {view[0]}, " + ("average of the heads" if view[1] == "mean" else f"head {view[1]}")


def attention_stack(encoder, tokenizer, text: str):
    """Tokens, a special-token mask and the attention weights, shape (layers, heads, T, T)."""
    import torch

    enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        encoder(enc["input_ids"], enc["attention_mask"])
    attn = torch.stack([layer[0] for layer in encoder.attention_maps()]).float().numpy()
    ids = enc["input_ids"][0].tolist()
    special_ids = set(tokenizer.all_special_ids)
    tokens = [display_token(token).strip() or "\u2423" for token in tokenizer.convert_ids_to_tokens(ids)]
    return tokens, [token_id in special_ids for token_id in ids], attn


def words_only(attn: np.ndarray, special: list[bool]) -> np.ndarray:
    """Zero the weight on special tokens and renormalise every row."""
    kept = attn * (~np.asarray(special)).astype(attn.dtype)
    return kept / np.maximum(kept.sum(axis=-1, keepdims=True), 1e-6)


def view_matrix(attn: np.ndarray, view) -> np.ndarray:
    """(T, T) matrix; row = token paying attention, column = token attended to."""
    if view == "rollout":
        eye = np.eye(attn.shape[-1], dtype=attn.dtype)
        total = eye.copy()
        for layer in attn:
            total = (0.5 * layer.mean(axis=0) + 0.5 * eye) @ total
        return total
    layer, head = view
    return attn[layer - 1].mean(axis=0) if head == "mean" else attn[layer - 1, head]


def draw_panel(ax, matrix: np.ndarray, labels: list[str], title: str) -> None:
    import matplotlib
    from matplotlib.collections import LineCollection

    count = len(labels)
    colours = matplotlib.colormaps["viridis"](np.linspace(0.0, 1.0, max(count, 1)))
    ys = -np.arange(count, dtype=float)
    rows, cols = np.nonzero(matrix >= MIN_WEIGHT)
    order = np.argsort(matrix[rows, cols])
    rows, cols = rows[order], cols[order]
    segments = [[(0.0, ys[j]), (1.0, ys[i])] for i, j in zip(rows, cols)]
    ax.add_collection(LineCollection(segments, linewidths=matrix[rows, cols] * SCALE,
                                     colors=colours[cols], alpha=0.7))
    for x, align, offset, heading in ((0.0, "right", -0.04, "Tokens it looks at"), (1.0, "left", 0.04, "Token being encoded")):
        ax.scatter([x] * count, ys, c=colours, s=16, zorder=3)
        ax.text(x, 1.0, heading, ha="center", va="bottom", fontsize=10, fontweight="bold")
        for y, label in zip(ys, labels):
            ax.text(x + offset, y, label, ha=align, va="center", fontsize=9)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-count + 0.4, 2.0)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="out/full/hf_mean")
    parser.add_argument("--head", nargs="+", default=["12:3"], metavar="VIEW")
    parser.add_argument("--only", nargs="+", choices=list(SENTENCES), help="only these built-in sentences")
    parser.add_argument("--text", action="append", help="extra sentence to plot; repeat for several")
    parser.add_argument("--drop-special", action="store_true", help="leave out [CLS] and [SEP]")
    parser.add_argument("--out-dir", default="outputs/figures")
    args = parser.parse_args()

    if not (Path(args.checkpoint) / "meta.json").exists():
        sys.exit(f"no checkpoint at {args.checkpoint}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.training.build import load_towers

    _, encoder, _, tokenizer = load_towers(args.checkpoint, "cpu")
    prepare(encoder)

    sentences = {slug: SENTENCES[slug] for slug in (args.only or SENTENCES)}
    for number, text in enumerate(args.text or [], 1):
        sentences[f"custom{number}"] = text
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for slug, text in sentences.items():
        tokens, special, attn = attention_stack(encoder, tokenizer, text)
        views = [parse_view(spec, attn.shape[0], attn.shape[1]) for spec in args.head]
        keep = list(range(len(tokens)))
        if args.drop_special:
            attn = words_only(attn, special)
            keep = [i for i, is_special in enumerate(special) if not is_special]
        labels = [tokens[i] for i in keep]

        fig, axes = plt.subplots(1, len(views), figsize=(PANEL_WIDTH * len(views), ROW_HEIGHT * len(labels) + 1.5),
                                 squeeze=False)
        for ax, view in zip(axes[0], views):
            draw_panel(ax, view_matrix(attn, view)[np.ix_(keep, keep)], labels, view_title(view))
        fig.tight_layout()
        path = out_dir / f"{slug}_{'-'.join(view_name(v) for v in views)}{'_nospecial' if args.drop_special else ''}.png"
        fig.savefig(path, dpi=DPI)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
