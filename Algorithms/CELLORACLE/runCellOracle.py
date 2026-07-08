#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROMOTER_BASE_GRN_LOADERS = {
    "human": "load_human_promoter_base_GRN",
    "mouse": "load_mouse_promoter_base_GRN",
    "rat": "load_rat_promoter_base_GRN",
    "pig": "load_Pig_promoter_base_GRN",
    "chicken": "load_chicken_promoter_base_GRN",
    "zebrafish": "load_zebrafish_promoter_base_GRN",
    "xenopus_tropicalis": "load_xenopus_tropicalis_promoter_base_GRN",
    "drosophila": "load_drosophila_promoter_base_GRN",
    "c_elegans": "load_Celegans_promoter_base_GRN",
    "s_cerevisiae": "load_Scerevisiae_promoter_base_GRN",
}

BASE_GRN_METADATA_COLUMNS = {"peak_id", "gene_short_name"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CellOracle for GRNScope.")
    parser.add_argument("--inFile", required=True)
    parser.add_argument("--outFile", required=True)
    parser.add_argument("--detailsFile", required=True)
    parser.add_argument("--clusterFile", default="")
    parser.add_argument("--species", default="human")
    parser.add_argument("--baseGrn", default="auto")
    parser.add_argument("--clusterName", default="Global")
    parser.add_argument("--maxGenes", type=int, default=3000)
    parser.add_argument("--maxCells", type=int, default=30000)
    parser.add_argument("--minCells", type=int, default=50)
    parser.add_argument("--pValueCutoff", type=float, default=0.05)
    parser.add_argument("--maxRegulatorsPerTarget", type=int, default=20)
    parser.add_argument("--randomSeed", type=int, default=1729)
    return parser.parse_args()


def detect_delimiter(path: str) -> str:
    """Cheaply infer the column delimiter from the header line.

    Replaces pandas' ``sep=None`` sniffing, which forces the ~5x slower Python
    parser engine over the whole matrix. Defaults to comma.
    """
    with open(path, "r", newline="") as handle:
        first_line = handle.readline()
    if not first_line:
        return ","
    counts = {delimiter: first_line.count(delimiter) for delimiter in (",", "\t", ";", " ")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def selected_expression_columns(path: str, max_cells: int, random_seed: int) -> list[str] | None:
    if max_cells <= 0:
        return None

    header = pd.read_csv(
        path, sep=detect_delimiter(path), engine="c", nrows=0
    ).columns.astype(str).tolist()
    if len(header) <= max_cells + 1:
        return None

    rng = np.random.default_rng(random_seed)
    selected = np.sort(rng.choice(len(header) - 1, size=max_cells, replace=False)) + 1
    return [header[0], *[header[index] for index in selected]]


def read_expression(path: str, max_cells: int, random_seed: int) -> pd.DataFrame:
    expression = pd.read_csv(
        path,
        sep=detect_delimiter(path),
        engine="c",
        index_col=0,
        usecols=selected_expression_columns(path, max_cells, random_seed),
    )
    if expression.empty:
        raise ValueError("Expression matrix is empty.")
    expression = expression.apply(pd.to_numeric, errors="coerce")
    if expression.isna().any().any():
        raise ValueError("Expression matrix contains non-numeric values after preprocessing.")
    expression.index = expression.index.astype(str)
    expression.columns = expression.columns.astype(str)
    return expression.astype(np.float32, copy=False)


def read_cluster_labels(path: str, cell_names: list[str]) -> pd.Series | None:
    if not path:
        return None

    cluster_path = Path(path)
    if not cluster_path.exists():
        return None

    labels_df = pd.read_csv(cluster_path, sep=None, engine="python", header=None)
    if labels_df.empty or labels_df.shape[1] < 2:
        raise ValueError("Cluster label file must contain two columns: cell_id and cluster.")

    first_cell = str(labels_df.iloc[0, 0]).strip().lower()
    first_label = str(labels_df.iloc[0, 1]).strip().lower()
    if first_cell in {"cell", "cell_id", "cellid", "cell id", "cells"} and first_label in {
        "cluster",
        "cluster_id",
        "clusterid",
        "cluster id",
        "cell_type",
        "celltype",
        "cell type",
        "label",
        "group",
    }:
        labels_df = labels_df.iloc[1:, :]

    labels_df = labels_df.iloc[:, :2].copy()
    labels_df.columns = ["cell_id", "cluster"]
    labels_df["cell_id"] = labels_df["cell_id"].astype(str).str.strip()
    labels_df["cluster"] = labels_df["cluster"].astype(str).str.strip()
    labels_df = labels_df[(labels_df["cell_id"] != "") & (labels_df["cluster"] != "")]

    if labels_df["cell_id"].duplicated().any():
        raise ValueError("Cluster label file cell identifiers must be unique.")

    labels = labels_df.set_index("cell_id")["cluster"]
    missing = [cell_name for cell_name in cell_names if cell_name not in labels.index]
    if missing:
        preview = ", ".join(missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise ValueError(
            f"Cluster label file is missing labels for {len(missing)} cells: {preview}{suffix}"
        )

    return labels.reindex(cell_names).astype(str)


def cap_genes_by_variance(expression: pd.DataFrame, max_genes: int) -> pd.DataFrame:
    if max_genes <= 0 or expression.shape[0] <= max_genes:
        return expression
    variances = expression.var(axis=1).to_numpy(dtype=np.float64)
    selected = np.argpartition(variances, -max_genes)[-max_genes:]
    selected = selected[np.argsort(variances[selected])[::-1]]
    selected = np.sort(selected)
    return expression.iloc[selected, :]


def load_base_grn(species: str, base_grn: str):
    import celloracle as co

    normalized_species = species.strip().lower()
    normalized_base = base_grn.strip()

    if normalized_base == "mouse_scATAC_atlas" and normalized_species != "mouse":
        raise ValueError("CellOracle mouse scATAC atlas base GRN is only available for mouse.")

    if normalized_species == "mouse" and normalized_base in {"auto", "mouse_scATAC_atlas"}:
        for loader_name in (
            "load_mouse_scATAC_atlas_base_GRN",
            "load_TFinfo_df_mm9_mouse_atac_atlas",
        ):
            loader = getattr(co.data, loader_name, None)
            if loader is not None:
                return loader()

    loader_name = PROMOTER_BASE_GRN_LOADERS.get(normalized_species)
    if loader_name is None:
        raise ValueError(f"Unsupported CellOracle species: {species}")

    loader = getattr(co.data, loader_name, None)
    if loader is None:
        raise ValueError(
            f"Installed CellOracle does not provide base-GRN loader {loader_name}."
        )
    return loader()


def normalize_gene_key(gene_name: object) -> str:
    return str(gene_name).strip().upper()


def build_gene_lookup(genes: set[str]) -> dict[str, str]:
    lookup: dict[str, str] = {}
    for gene_name in genes:
        clean_name = str(gene_name).strip()
        if not clean_name:
            continue
        lookup.setdefault(normalize_gene_key(clean_name), clean_name)
    return lookup


def build_tf_dict_from_base_grn(base_grn: pd.DataFrame, genes: set[str]) -> dict[str, list[str]]:
    if not isinstance(base_grn, pd.DataFrame):
        raise ValueError("The CellOracle base GRN loader did not return a table.")

    if "gene_short_name" not in base_grn.columns:
        raise ValueError("The CellOracle base GRN must include a gene_short_name column.")

    gene_lookup = build_gene_lookup(genes)
    target_keys = base_grn["gene_short_name"].map(normalize_gene_key)
    target_mask = target_keys.isin(gene_lookup)
    target_overlap_count = int(target_mask.sum())

    if target_overlap_count == 0:
        raise ValueError(
            "The CellOracle base GRN has no target genes overlapping the expression "
            "matrix. Check that the selected species and uploaded gene identifiers use "
            "matching gene symbols."
        )

    candidate_tf_columns: list[tuple[object, str]] = []
    for column in base_grn.columns:
        column_name = str(column).strip()
        if column_name in BASE_GRN_METADATA_COLUMNS:
            continue
        matched_gene = gene_lookup.get(normalize_gene_key(column_name))
        if matched_gene is not None:
            candidate_tf_columns.append((column, matched_gene))

    if not candidate_tf_columns:
        raise ValueError(
            "CellOracle could not find any regulator TF genes shared by the base GRN "
            "and the expression matrix. CellOracle needs at least one TF from the "
            "species-specific base GRN to be present in the uploaded expression genes. "
            "Use gene symbols that match the selected species, or include TF genes "
            "during preprocessing."
        )

    filtered = base_grn.loc[
        target_mask,
        ["gene_short_name", *[col for col, _ in candidate_tf_columns]],
    ].copy()
    filtered["__target_gene"] = filtered["gene_short_name"].map(
        lambda gene_name: gene_lookup[normalize_gene_key(gene_name)]
    )

    numeric_tf_columns = []
    for column, matched_gene in candidate_tf_columns:
        series = pd.to_numeric(filtered[column], errors="coerce").fillna(0)
        series.name = matched_gene
        numeric_tf_columns.append(series)

    tf_matrix = pd.concat(numeric_tf_columns, axis=1)
    tf_matrix = tf_matrix.T.groupby(level=0).sum().T
    tf_matrix["__target_gene"] = filtered["__target_gene"]
    grouped = tf_matrix.groupby("__target_gene", sort=False).sum(numeric_only=True)

    tf_dict: dict[str, list[str]] = {}
    for target_gene, row in grouped.iterrows():
        regulators = [str(tf_name) for tf_name in row.index[row.to_numpy(dtype=float) > 0]]
        if regulators:
            tf_dict[str(target_gene)] = regulators

    if not tf_dict:
        raise ValueError(
            "CellOracle found overlapping target genes and TF genes, but the base GRN "
            "does not contain any active TF-target candidate pairs for those genes."
        )

    return tf_dict


def make_embedding(matrix) -> np.ndarray:
    cell_count = matrix.shape[0]
    if cell_count == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if cell_count == 1:
        return np.zeros((1, 2), dtype=np.float32)

    try:
        from sklearn.decomposition import TruncatedSVD

        n_components = min(2, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if n_components <= 0:
            return np.zeros((cell_count, 2), dtype=np.float32)
        embedding = TruncatedSVD(
            n_components=n_components,
            random_state=1729,
        ).fit_transform(matrix)
    except Exception:
        embedding = np.zeros((cell_count, min(2, matrix.shape[1])), dtype=np.float32)

    if embedding.shape[1] < 2:
        embedding = np.pad(embedding, ((0, 0), (0, 2 - embedding.shape[1])))
    return np.asarray(embedding[:, :2], dtype=np.float32)


def import_expression_into_oracle(oracle, adata, cluster_column_name: str) -> None:
    for method_name in (
        "import_anndata_as_normalized_count",
        "import_anndata_as_raw_count",
    ):
        method = getattr(oracle, method_name, None)
        if method is None:
            continue
        try:
            method(
                adata=adata,
                cluster_column_name=cluster_column_name,
                embedding_name="X_grnscope",
            )
            return
        except TypeError:
            method(adata=adata, cluster_column_name=cluster_column_name)
            return

    raise ValueError("Installed CellOracle Oracle object cannot import AnnData.")


def choose_knn_params(cell_count: int, gene_count: int) -> tuple[int, int]:
    max_components = max(1, min(cell_count - 1, gene_count - 1, 50))
    n_pca_dims = max(1, max_components)
    k = int(0.025 * cell_count)
    k = max(2, k)
    k = min(k, max(1, cell_count - 1))
    return n_pca_dims, k


def run_links(oracle, cluster_column_name: str):
    # get_links fits a bagging ridge regression per gene per cluster; this is the
    # dominant cost. n_jobs=-1 runs those fits across all cores. Results are
    # unchanged (each per-gene fit is independent). The nested fallbacks tolerate
    # CellOracle versions that don't accept n_jobs/alpha/verbose_level.
    try:
        return oracle.get_links(
            cluster_name_for_GRN_unit=cluster_column_name,
            alpha=10,
            verbose_level=0,
            n_jobs=-1,
        )
    except TypeError:
        try:
            return oracle.get_links(
                cluster_name_for_GRN_unit=cluster_column_name,
                alpha=10,
                verbose_level=0,
            )
        except TypeError:
            return oracle.get_links(cluster_name_for_GRN_unit=cluster_column_name)


def run_oracle(
    expression: pd.DataFrame,
    tf_dict: dict[str, list[str]],
    cluster_labels: pd.Series | None,
) -> list[pd.DataFrame]:
    import anndata as ad
    import celloracle as co
    from scipy import sparse

    values = sparse.csr_matrix(expression.T.to_numpy(dtype=np.float32, copy=True))
    adata = ad.AnnData(X=values)
    adata.layers["raw_count"] = values.copy()
    adata.layers["normalized_count"] = values.copy()
    adata.obs_names = list(expression.columns)
    adata.var_names = list(expression.index)
    adata.obs["grnscope_global"] = "Global"
    if cluster_labels is not None:
        adata.obs["grnscope_cluster"] = cluster_labels.reindex(adata.obs_names).to_numpy()
    adata.obsm["X_grnscope"] = make_embedding(values)

    oracle = co.Oracle()
    import_expression_into_oracle(oracle, adata, "grnscope_global")
    oracle.import_TF_data(TFdict=tf_dict)

    n_pca_dims, k = choose_knn_params(expression.shape[1], expression.shape[0])
    try:
        oracle.perform_PCA()
    except TypeError:
        oracle.perform_PCA(n_components=n_pca_dims)

    try:
        oracle.knn_imputation(
            n_pca_dims=n_pca_dims,
            k=k,
            balanced=True,
            b_sight=k * 8,
            b_maxl=k * 4,
        )
    except TypeError:
        oracle.knn_imputation()

    link_tables = links_to_dataframes(run_links(oracle, "grnscope_global"), "Global")
    if cluster_labels is not None:
        link_tables.extend(links_to_dataframes(run_links(oracle, "grnscope_cluster"), None))
    return link_tables


def links_to_dataframes(links, fallback_scope: str | None) -> list[pd.DataFrame]:
    if hasattr(links, "links_dict"):
        tables: list[pd.DataFrame] = []
        for scope_name, table in links.links_dict.items():
            if table is None:
                continue
            scope = fallback_scope or str(scope_name)
            scoped = table.copy()
            scoped["scope"] = scope
            tables.append(scoped)
        if tables:
            return tables

    if isinstance(links, pd.DataFrame):
        scoped = links.copy()
        scoped["scope"] = fallback_scope or "Global"
        return [scoped]

    raise ValueError("CellOracle did not return a usable link table.")


def normalize_link_columns(links_df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "TF": "source",
        "tf": "source",
        "regulator": "source",
        "target_gene": "target",
        "gene_short_name": "target",
        "coef": "coef_mean",
        "coef_mean": "coef_mean",
    }
    links = links_df.rename(columns={k: v for k, v in rename_map.items() if k in links_df.columns})

    if "source" not in links.columns or "target" not in links.columns:
        raise ValueError(
            "CellOracle link table must contain source/target columns or TF/target_gene columns."
        )

    if "coef_mean" not in links.columns:
        for candidate in ("coef_abs", "score", "importance"):
            if candidate in links.columns:
                links["coef_mean"] = pd.to_numeric(links[candidate], errors="coerce")
                break

    if "coef_mean" not in links.columns:
        raise ValueError("CellOracle link table does not contain a coefficient column.")

    links["source"] = links["source"].astype(str).str.strip()
    links["target"] = links["target"].astype(str).str.strip()
    links["coef_mean"] = pd.to_numeric(links["coef_mean"], errors="coerce")
    if "coef_abs" not in links.columns:
        links["coef_abs"] = links["coef_mean"].abs()
    else:
        links["coef_abs"] = pd.to_numeric(links["coef_abs"], errors="coerce").fillna(
            links["coef_mean"].abs()
        )

    if "p" in links.columns:
        links["p"] = pd.to_numeric(links["p"], errors="coerce")
    elif "p_value" in links.columns:
        links["p"] = pd.to_numeric(links["p_value"], errors="coerce")
    if "-logp" in links.columns:
        links["neg_logp"] = pd.to_numeric(links["-logp"], errors="coerce")
    elif "neg_logp" in links.columns:
        links["neg_logp"] = pd.to_numeric(links["neg_logp"], errors="coerce")

    links = links[
        (links["source"] != "")
        & (links["target"] != "")
        & links["coef_mean"].notna()
        & np.isfinite(links["coef_mean"])
    ].copy()
    if "scope" not in links.columns:
        links["scope"] = "Global"
    links["scope"] = links["scope"].astype(str).str.strip().replace("", "Global")
    return links


def filter_and_cap_links(
    links: pd.DataFrame,
    *,
    p_value_cutoff: float,
    max_regulators_per_target: int,
) -> pd.DataFrame:
    filtered = links.copy()
    if "p" in filtered.columns and p_value_cutoff > 0:
        filtered = filtered[(filtered["p"].isna()) | (filtered["p"] <= p_value_cutoff)]

    filtered["_abs_score"] = filtered["coef_abs"].abs()
    filtered.sort_values(
        ["scope", "target", "_abs_score", "source"],
        ascending=[True, True, False, True],
        inplace=True,
    )
    filtered = filtered.drop_duplicates(["scope", "source", "target"], keep="first")

    if max_regulators_per_target > 0:
        filtered = filtered.groupby(["scope", "target"], sort=False).head(max_regulators_per_target)

    filtered.sort_values(
        ["scope", "_abs_score", "source", "target"],
        ascending=[True, False, True, True],
        inplace=True,
    )
    return filtered.drop(columns=["_abs_score"])


def main() -> None:
    args = parse_args()
    expression = read_expression(args.inFile, args.maxCells, args.randomSeed)
    expression = cap_genes_by_variance(expression, args.maxGenes)
    cluster_labels = read_cluster_labels(args.clusterFile, list(expression.columns))

    if expression.shape[1] < args.minCells:
        raise ValueError(
            f"CellOracle requires at least {args.minCells} cells for this scope; "
            f"got {expression.shape[1]}."
        )

    gene_set = set(map(str, expression.index))
    tf_dict = build_tf_dict_from_base_grn(
        load_base_grn(args.species, args.baseGrn),
        gene_set,
    )

    links = pd.concat(run_oracle(expression, tf_dict, cluster_labels), ignore_index=True)
    links = normalize_link_columns(links)
    ranked_links = filter_and_cap_links(
        links,
        p_value_cutoff=args.pValueCutoff,
        max_regulators_per_target=args.maxRegulatorsPerTarget,
    )

    details_path = Path(args.detailsFile)
    details_path.parent.mkdir(parents=True, exist_ok=True)
    ranked_links.to_csv(details_path, sep="\t", index=False)

    out_edges = ranked_links[["source", "target", "coef_mean", "scope"]].rename(
        columns={
            "source": "Gene1",
            "target": "Gene2",
            "coef_mean": "EdgeWeight",
            "scope": "Scope",
        }
    )
    out_edges.to_csv(args.outFile, sep="\t", index=False)


if __name__ == "__main__":
    main()
