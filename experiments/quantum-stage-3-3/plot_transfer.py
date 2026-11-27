"""Plot paired MRR differences on the original and independent routes."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = {"residual_mlp": "Residual MLP", "pqc_trainable": "Trainable PQC", "pqc_frozen": "Frozen PQC",
        "pqc_separable": "PQC without CNOTs", "classical_matched": "Matched classical",
        "classical_identity": "Identity mixer"}


def plot(table: Path, output: Path) -> None:
    with table.open(newline="", encoding="utf-8") as stream:
        rows = {(row["dataset"], row["arm"]): row for row in csv.DictReader(stream)
                if row["control"] == "cosplace" and row["metric"] == "MRR"}
    figure, panels = plt.subplots(1, 2, figsize=(9.1, 4), sharex=True, sharey=True, layout="constrained")
    specs = (("gardens_val", "Gardens Point validation", "#116b8a"), ("corridor", "Corridor transfer", "#b4511e"))
    for panel, (dataset, title, color) in zip(panels, specs, strict=True):
        for index, arm in enumerate(ARMS):
            row = rows[dataset, arm]
            point, lo, hi = (float(row[key]) for key in ("mean_delta", "ci95_low_5", "ci95_high_5"))
            panel.plot([lo, hi], [index, index], color=color, linewidth=2, solid_capstyle="round")
            panel.scatter(point, index, color=color, s=33, zorder=3)
        panel.axvline(0, color="#777777", linestyle="--", linewidth=1)
        panel.set_title(title)
        panel.set_yticks(range(len(ARMS)), labels=list(ARMS.values()))
        panel.spines[["top", "right"]].set_visible(False)
    panels[0].invert_yaxis()
    figure.supxlabel("Paired MRR difference from CosPlace, 95% five-frame block intervals")
    svg = StringIO()
    with plt.rc_context({"svg.hashsalt": "quantum-stage-3-3"}):
        figure.savefig(svg, format="svg", metadata={"Date": None})
    output.write_text("\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n", encoding="utf-8")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.table, args.output)
