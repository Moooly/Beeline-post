import csv
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import sparse
except ImportError:
    sparse = None


def _detect_delimiter(expression_path):
    """
    Cheaply infer the column delimiter from the header line.

    Reads only the first line and picks the most frequent candidate delimiter.
    This replaces pandas' ``sep=None`` sniffing, which forces the ~5x slower
    Python parser engine over the whole file. Defaults to comma when the header
    contains none of the candidates (e.g. a single-column file).
    """
    with open(expression_path, 'r', newline='') as handle:
        first_line = handle.readline()
    if not first_line:
        return ','
    counts = {delimiter: first_line.count(delimiter) for delimiter in (',', '\t', ';', ' ')}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ','


def _read_csv_fast(expression_path, **kwargs):
    """
    Read a CSV using the fast C parser with an explicitly detected delimiter.

    Falls back to the slower Python engine only if the C engine cannot parse
    the file, preserving the original robustness of ``sep=None`` sniffing.
    """
    delimiter = _detect_delimiter(expression_path)
    try:
        return pd.read_csv(expression_path, sep=delimiter, engine='c', **kwargs)
    except (pd.errors.ParserError, ValueError):
        return pd.read_csv(expression_path, sep=None, engine='python', **kwargs)


def read_expression_sparse(expression_path, chunksize=1000, dtype=np.float64):
    if sparse is None:
        return read_expression_dense(expression_path, dtype=dtype)

    expression_path = Path(expression_path)
    chunks = _read_csv_fast(
        expression_path,
        header=0,
        index_col=0,
        chunksize=max(1, int(chunksize)),
    )
    genes = []
    sparse_chunks = []
    columns = None
    nonzero_count = 0

    for chunk in chunks:
        chunk_columns = chunk.columns.astype(str).tolist()
        if columns is None:
            columns = chunk_columns
        elif columns != chunk_columns:
            raise ValueError(f"{expression_path} has inconsistent columns across chunks.")

        genes.extend(chunk.index.astype(str).tolist())
        values = np.asarray(chunk.values, dtype=dtype)
        sparse_chunk = sparse.csr_matrix(values)
        sparse_chunks.append(sparse_chunk)
        nonzero_count += int(sparse_chunk.nnz)

    if columns is None or not sparse_chunks:
        raise ValueError(f"Expression matrix is empty: {expression_path}")

    matrix = (
        sparse_chunks[0].tocsr()
        if len(sparse_chunks) == 1
        else sparse.vstack(sparse_chunks, format='csr', dtype=dtype)
    )
    total_values = matrix.shape[0] * matrix.shape[1]
    density = nonzero_count / total_values if total_values else 0.0
    return matrix, genes, columns, density


def read_expression_dense(expression_path, dtype=np.float64):
    expression_data = _read_csv_fast(
        Path(expression_path),
        header=0,
        index_col=0,
    )
    if expression_data.empty:
        raise ValueError(f"Expression matrix is empty: {expression_path}")

    genes = expression_data.index.astype(str).tolist()
    columns = expression_data.columns.astype(str).tolist()
    matrix = np.asarray(expression_data.values, dtype=dtype)
    total_values = matrix.shape[0] * matrix.shape[1]
    density = np.count_nonzero(matrix) / total_values if total_values else 0.0
    return matrix, genes, columns, density


def expression_metadata(expression_path):
    with open(expression_path, 'r', newline='') as handle:
        sample = handle.read(65536)
        handle.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=',\t;')
        except csv.Error:
            first_line = sample.splitlines()[0] if sample.splitlines() else ''
            dialect = csv.excel_tab if '\t' in first_line else csv.excel
        reader = csv.reader(handle, dialect)
        try:
            header = next(reader)
        except StopIteration:
            return [], []
        cells = [str(value) for value in header[1:]]
        genes = [str(row[0]) for row in reader if row and str(row[0]).strip()]
        return genes, cells


def cell_positions(all_cells, selected_cells):
    position_by_cell = {str(cell): index for index, cell in enumerate(all_cells)}
    missing = [str(cell) for cell in selected_cells if str(cell) not in position_by_cell]
    if missing:
        preview = ', '.join(missing[:5])
        raise KeyError(f"Expression matrix is missing {len(missing)} pseudotime cells: {preview}")
    return [position_by_cell[str(cell)] for cell in selected_cells]


def dense_values(matrix):
    if hasattr(matrix, 'toarray'):
        return matrix.toarray()
    return np.asarray(matrix)


def write_gene_by_cell_dataframe(
    expression_matrix,
    genes,
    cell_indices,
    out_path,
    *,
    delimiter=',',
    include_gene_column=True,
    gene_column_label='',
    cell_names=None,
):
    values = dense_values(expression_matrix[:, cell_indices])
    cell_names = [] if cell_names is None else [str(cell) for cell in cell_names]
    df = pd.DataFrame(values, index=genes, columns=cell_names)
    if include_gene_column:
        df.insert(loc=0, column=gene_column_label, value=df.index)
        df.to_csv(out_path, sep=delimiter, header=True, index=False)
    else:
        df.to_csv(out_path, sep=delimiter, header=False, index=False)


def write_cell_by_gene_dataframe(
    expression_matrix,
    genes,
    cell_indices,
    out_path,
    *,
    delimiter=',',
    include_header=True,
    include_index=False,
    index_values=None,
    append_columns=None,
):
    values = dense_values(expression_matrix[:, cell_indices].T)
    df = pd.DataFrame(values, columns=genes)
    if include_index:
        if index_values is None:
            raise ValueError("index_values are required when include_index=True")
        df.index = [str(value) for value in index_values]
    for name, column_values in append_columns or []:
        df[name] = list(column_values)
    df.to_csv(out_path, sep=delimiter, header=include_header, index=include_index)
