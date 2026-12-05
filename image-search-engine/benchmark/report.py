"""Turn results/results.csv into tables (Markdown + LaTeX) and figures.

    .venv\\Scripts\\python -m benchmark.report
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import pandas as pd  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIG = RESULTS / "figures"

# Validated categorical slots 1-3 (safe all-pairs for scatter), fixed per family.
FAMILY_COLOR = {"OpenAI CLIP": "#2a78d6", "OpenCLIP LAION-2B": "#eb6834", "SigLIP": "#1baf7a",
                "Custom": "#898781"}
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"

TABLE_COLS = {
    "model": "Model",
    "params_M": "Params (M)",
    "embed_dim": "Dim",
    "input_res": "Res",
    "flickr30k_t2i_R@1": "Flickr T→I R@1",
    "flickr30k_t2i_R@10": "Flickr T→I R@10",
    "coco_t2i_R@1": "COCO T→I R@1",
    "coco_t2i_R@10": "COCO T→I R@10",
    "coco_i2t_R@1": "COCO I→T R@1",
    "pets_i2i_P@10": "Pets I→I P@10",
    "pets_i2i_mAP@R": "Pets I→I mAP@R",
    "img_per_s": "Img/s",
    "text_query_ms": "Text query (ms)",
    "peak_vram_gb": "VRAM (GB)",
}


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def family_legend(fig, families):
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7, color=FAMILY_COLOR[f], label=f)
               for f in families]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               fontsize=8, labelcolor=INK2, bbox_to_anchor=(0.5, 1.0))


def scatter_speed_vs_accuracy(df, metric, title, fname):
    fig, ax = plt.subplots(figsize=(7, 4.4), facecolor=SURFACE)
    style_axes(ax)
    for _, r in df.iterrows():
        ax.scatter(r.img_per_s, r[metric], s=60, color=FAMILY_COLOR.get(r.family, MUTED),
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(r.model, (r.img_per_s, r[metric]), xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ticks = [t for t in (50, 100, 200, 500, 1000, 2000, 5000)
             if df.img_per_s.min() / 1.5 <= t <= df.img_per_s.max() * 1.5]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Image encoder throughput (images/s, fp16, batch 64) - log scale", color=INK2, fontsize=8.5)
    ax.set_ylabel(title, color=INK2, fontsize=8.5)
    family_legend(fig, [f for f in FAMILY_COLOR if f in set(df.family)])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / f"{fname}.png", dpi=200)
    fig.savefig(FIG / f"{fname}.pdf")
    plt.close(fig)


def bars_by_task(df, panels, fname):
    panels = [(c, t) for c, t in panels if c in df.columns]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.38 * len(df) + 1.4),
                             sharey=True, facecolor=SURFACE)
    axes = [axes] if len(panels) == 1 else axes
    order = df.iloc[::-1]
    for ax, (col, title) in zip(axes, panels):
        style_axes(ax)
        ax.grid(axis="y", visible=False)
        ax.barh(order.model, order[col], height=0.62,
                color=[FAMILY_COLOR.get(f, MUTED) for f in order.family])
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        lo = order[col].min()
        ax.set_xlim(max(0, lo - (order[col].max() - lo) * 0.6), order[col].max() * 1.02)
    family_legend(fig, [f for f in FAMILY_COLOR if f in set(df.family)])
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / f"{fname}.png", dpi=200)
    fig.savefig(FIG / f"{fname}.pdf")
    plt.close(fig)


ACC_GROUPS = [  # (group header, [(column, sub-header)])
    (r"Flickr30k T$\rightarrow$I", [("flickr30k_t2i_R@1", "R@1"), ("flickr30k_t2i_R@5", "R@5"),
                                    ("flickr30k_t2i_R@10", "R@10")]),
    (r"COCO 5K T$\rightarrow$I", [("coco_t2i_R@1", "R@1"), ("coco_t2i_R@5", "R@5"),
                                  ("coco_t2i_R@10", "R@10")]),
    (r"COCO I$\rightarrow$T", [("coco_i2t_R@1", "R@1")]),
    (r"Pets I$\rightarrow$I", [("pets_i2i_P@1", "P@1"), ("pets_i2i_mAP@R", "mAP@R")]),
]
EFF_COLS = [("params_M", "Params (M)", "{:.0f}", None), ("embed_dim", "Dim", "{:.0f}", None),
            ("input_res", "Res.", "{:.0f}", None), ("img_per_s", "Img/s", "{:.0f}", "max"),
            ("text_query_ms", "Text q. (ms)", "{:.1f}", "min"),
            ("image_query_ms", "Img q. (ms)", "{:.1f}", "min"),
            ("peak_vram_gb", "VRAM (GB)", "{:.2f}", None)]


def _latex_model(name):
    return name.replace("_", r"\_")


def _fmt(v, fmt, best):
    s = fmt.format(v)
    return rf"\textbf{{{s}}}" if best else s


def latex_tables(df):
    """Two booktabs tables sized for an A4 single column: accuracy and efficiency."""
    groups = [(h, [(c, s) for c, s in cols if c in df.columns]) for h, cols in ACC_GROUPS]
    groups = [(h, cols) for h, cols in groups if cols]
    flat = [c for _, cols in groups for c, _ in cols]
    best = {c: df[c].max() for c in flat}
    n = len(flat)
    lines = [r"\begin{tabular}{l" + "c" * n + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{{len(c)}}}{{c}}{{{h}}}" for h, c in groups) + r" \\"]
    pos, rules = 2, []
    for _, cols in groups:
        rules.append(rf"\cmidrule(lr){{{pos}-{pos + len(cols) - 1}}}")
        pos += len(cols)
    lines += ["".join(rules), "Model & " + " & ".join(s for _, cols in groups for _, s in cols) + r" \\",
              r"\midrule"]
    prev_family = None
    for _, r in df.iterrows():
        if prev_family is not None and r.family != prev_family:
            lines.append(r"\midrule")
        prev_family = r.family
        cells = [_fmt(r[c], "{:.1f}", abs(r[c] - best[c]) < 1e-9) for c in flat]
        lines.append(_latex_model(r.model) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    acc = "\n".join(lines) + "\n"

    cols = [c for c in EFF_COLS if c[0] in df.columns]
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(h for _, h, _, _ in cols) + r" \\", r"\midrule"]
    prev_family = None
    for _, r in df.iterrows():
        if prev_family is not None and r.family != prev_family:
            lines.append(r"\midrule")
        prev_family = r.family
        cells = []
        for c, _, fmt, mode in cols:
            target = df[c].max() if mode == "max" else df[c].min() if mode == "min" else None
            cells.append(_fmt(r[c], fmt, target is not None and abs(r[c] - target) < 1e-9))
        lines.append(_latex_model(r.model) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return acc, "\n".join(lines) + "\n"


def main():
    df = pd.read_csv(RESULTS / "results.csv")
    # canonical model order (re-running one model appends it to the end of the CSV)
    from .models import ALL
    order = {(m.arch, m.pretrained): i for i, m in enumerate(ALL)}
    labels = {(m.arch, m.pretrained): m.label for m in ALL}
    df["model"] = [labels.get((a, p), m) for a, p, m in zip(df.arch, df.pretrained, df.model)]
    df = (df.assign(_o=[order.get((a, p), len(order)) for a, p in zip(df.arch, df.pretrained)])
            .sort_values("_o", kind="stable").drop(columns="_o").reset_index(drop=True))
    FIG.mkdir(parents=True, exist_ok=True)

    cols = [c for c in TABLE_COLS if c in df.columns]
    table = df[cols].rename(columns=TABLE_COLS)
    (RESULTS / "results.md").write_text(table.to_markdown(index=False, floatfmt=".1f"), encoding="utf-8")
    latex = table.to_latex(index=False, float_format="%.1f", escape=True).replace("→", r"$\rightarrow$")
    (RESULTS / "results.tex").write_text(latex, encoding="utf-8")
    acc, eff = latex_tables(df)
    (RESULTS / "table_accuracy.tex").write_text(acc, encoding="utf-8")
    (RESULTS / "table_efficiency.tex").write_text(eff, encoding="utf-8")

    if "coco_t2i_R@1" in df:
        scatter_speed_vs_accuracy(df, "coco_t2i_R@1", "COCO 5K text→image Recall@1 (%)", "speed_vs_coco_t2i")
    if "pets_i2i_mAP@R" in df:
        scatter_speed_vs_accuracy(df, "pets_i2i_mAP@R", "Oxford Pets image→image mAP@R (%)", "speed_vs_pets_i2i")
    bars_by_task(df, [("flickr30k_t2i_R@1", "Flickr30k T→I R@1 (%)"),
                      ("coco_t2i_R@1", "COCO 5K T→I R@1 (%)"),
                      ("pets_i2i_mAP@R", "Pets I→I mAP@R (%)")], "accuracy_by_task")
    print(table.to_markdown(index=False, floatfmt=".1f"))
    print(f"\nWrote tables and figures to {RESULTS}")


if __name__ == "__main__":
    main()
