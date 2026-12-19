"""Generate the two APUB panels per sample size and corresponding tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "pb_apub": "PB-APUB",
    "wlb_apub": "WLB-APUB",
}
METHODS = tuple(LABELS)
SAMPLE_SIZES = (100, 200, 1000)


def plot(rows,OUTPUT,family):
    figure, axes = plt.subplots(len(METHODS), len(SAMPLE_SIZES), figsize=(12, 5.5), squeeze=False)
    for row_index, method in enumerate(METHODS):
        for column_index, sample_size in enumerate(SAMPLE_SIZES):
            axis = axes[row_index, column_index]
            selected = sorted((row for row in rows if row["method"] == method and row["N"] == sample_size), key=lambda row: row["level"])
            x_values = [row["level"] for row in selected]
            axis.plot(x_values, [row["mean_regret"] for row in selected], color="navy", marker="o", markersize=3)
            axis.fill_between(x_values, [row["p20"] for row in selected], [row["p80"] for row in selected], color="navy", alpha=0.2)
            axis.set_ylim(0, 26 if family == "normal" else 30)
            axis.set_title(f"{LABELS[method]}, N={sample_size}")
            axis.set_xlabel(r"Nominal level $\gamma$")
            axis.set_ylabel("True-cost regret")
            coverage_axis = axis.twinx()
            coverage_axis.plot(x_values, [row["coverage"] for row in selected], color="red", marker="o", markersize=3)
            coverage_axis.set_ylim(0, 1.02)
            coverage_axis.set_ylabel("Coverage", color="red")
    figure.tight_layout()
    figure.savefig(OUTPUT)
    figure.savefig(OUTPUT.with_suffix(".png"), dpi=140)
    plt.close(figure)

def write_table(rows, stream, family):
    row_end = r"\\" + "\n"
    for sample_size in SAMPLE_SIZES:
        stream.write(
            "\\begin{longtable}{llrrrr}\n"
            f"\\caption{{APUB results (mixed {family}) for $N={sample_size}$.}}\\label{{tab:{family}-N-{sample_size}}}\\\\\n"
            "\\toprule Method & Level & Mean regret & 20th pct. & 80th pct. & Coverage (\\%) "
            + row_end
            + "\\midrule\\endfirsthead\n"
            "\\multicolumn{6}{c}{\\tablename\\ \\thetable\\ continued}"
            + row_end
            + "\\toprule Method & Level & Mean regret & 20th pct. & 80th pct. & Coverage (\\%) "
            + row_end
            + "\\midrule\\endhead\n"
            + "\\bottomrule\\endfoot\n"
        )
        for method, label in LABELS.items():
            level_symbol = r"\gamma"
            selected = sorted(
                (row for row in rows if row["N"] == sample_size and row["method"] == method),
                key=lambda row: row["level"],
            )
            for row in selected:
                stream.write(
                    f"{label} & ${level_symbol}={row['level']:.1f}$ & "
                    f"{row['mean_regret']:.2f} & {row['p20']:.2f} & {row['p80']:.2f} & "
                    f"{100 * row['coverage']:.1f} \\\\\n"
                )
        stream.write("\\end{longtable}\n")


