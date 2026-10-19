"""Reproducible, input-driven molecular follow-up analyses.

This module intentionally does not contain patient data or a hard-coded gene
panel. Expression matrices and annotations are supplied by the user.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


def _bh(results):
    if not results:
        return pd.DataFrame(columns=["gene", "statistic", "p_value", "fdr"])
    table = pd.DataFrame(results)
    table["fdr"] = multipletests(table["p_value"], method="fdr_bh")[1]
    return table.sort_values(["fdr", "p_value"])


def compare_gene_panel(table, group_column, group_a, group_b, genes):
    """Compare a targeted expression panel between two outcome groups."""
    if group_column not in table:
        raise KeyError(f"Missing group column: {group_column}")
    groups = table[group_column]
    results = []
    for gene in genes:
        if gene not in table:
            continue
        left = table.loc[groups == group_a, gene].dropna()
        right = table.loc[groups == group_b, gene].dropna()
        if left.empty or right.empty:
            continue
        statistic, p_value = mannwhitneyu(left, right, alternative="two-sided")
        results.append({"gene": gene, "statistic": statistic, "p_value": p_value,
                        "group_a_median": left.median(), "group_b_median": right.median()})
    return _bh(results)


def single_cell_markers(expression, metadata, cluster_column, genes=None):
    """Calculate one-vs-rest marker statistics for annotated scRNA-seq clusters."""
    if cluster_column not in metadata:
        raise KeyError(f"Missing cluster column: {cluster_column}")
    genes = list(expression.columns if genes is None else genes)
    results = []
    for cluster in metadata[cluster_column].dropna().unique():
        in_cluster = metadata[cluster_column].to_numpy() == cluster
        for gene in genes:
            if gene not in expression:
                continue
            left = expression.loc[in_cluster, gene].dropna()
            right = expression.loc[~in_cluster, gene].dropna()
            if left.empty or right.empty:
                continue
            statistic, p_value = mannwhitneyu(left, right, alternative="greater")
            results.append({
                "cluster": cluster, "gene": gene, "statistic": statistic,
                "p_value": p_value, "pct_in_cluster": float((left > 0).mean()),
                "mean_in_cluster": float(left.mean()),
            })
    return _bh(results)


def cell_composition(metadata, cluster_column, outcome_column):
    """Return cluster proportions and a chi-square table by outcome."""
    counts = pd.crosstab(metadata[outcome_column], metadata[cluster_column])
    proportions = counts.div(counts.sum(axis=1), axis=0)
    return counts, proportions


def main():
    parser = argparse.ArgumentParser(description="Analyze supplied transcriptomic matrices.")
    parser.add_argument("--expression", required=True,
                        help="CSV with rows as cells/samples and genes as columns")
    parser.add_argument("--metadata", required=True,
                        help="CSV with rows in the same order as expression")
    parser.add_argument("--output", default="molecular_results")
    parser.add_argument("--cluster-column", default="cluster")
    parser.add_argument("--outcome-column", default="outcome")
    parser.add_argument("--panel", nargs="+", help="Targeted gene panel")
    parser.add_argument("--group-a", default="DFS")
    parser.add_argument("--group-b", default="AWD")
    args = parser.parse_args()

    expression = pd.read_csv(args.expression)
    metadata = pd.read_csv(args.metadata)
    if len(expression) != len(metadata):
        raise ValueError("Expression and metadata must have the same number of rows")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.panel:
        compare_gene_panel(
            pd.concat([metadata[[args.outcome_column]], expression], axis=1),
            args.outcome_column, args.group_a, args.group_b, args.panel,
        ).to_csv(output / "gene_panel_comparison.csv", index=False)
    markers = single_cell_markers(expression, metadata, args.cluster_column)
    markers.to_csv(output / "cluster_markers.csv", index=False)
    counts, proportions = cell_composition(
        metadata, args.cluster_column, args.outcome_column
    )
    counts.to_csv(output / "cell_counts.csv")
    proportions.to_csv(output / "cell_proportions.csv")


if __name__ == "__main__":
    main()
