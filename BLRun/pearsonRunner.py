import pandas as pd
import numpy as np

from BLRun.runner import Runner
from BLRun.sparse_utils import read_expression_sparse


class PearsonRunner(Runner):
    """Concrete runner for pairwise Pearson correlation GRN inference.
    Runs entirely within the BEELINE conda environment; no Docker image is used.
    The image field in the config should be set to 'local'."""

    def generateInputs(self):
        '''
        Verifies that the expression data file exists in the input directory.
        No file copying is required because Pearson runs locally without Docker.

        :param self.input_dir: Path — directory containing input files
        :param self.exprData: str — expression data filename
        :raises FileNotFoundError: if the expression data file is missing
        '''
        if not (self.input_dir / self.exprData).exists():
            raise FileNotFoundError(
                f"Expression data file not found: {self.input_dir / self.exprData}")

    def run(self):
        '''
        Computes pairwise Pearson correlation between all gene pairs.
        Each gene's expression is first normalized by its maximum expression value
        across all cells, bringing values into the range [0, 1] for non-negative data.
        Genes with zero maximum expression are left unnormalized (divisor replaced with 1).
        Writes the full (genes x genes) correlation matrix to working_dir/outFile.txt.

        :param self.input_dir: Path — directory containing expression data
        :param self.exprData: str — CSV filename; rows = genes, columns = cells
        :param self.working_dir: Path — output location for outFile.txt
        :output working_dir/outFile.txt: tab-separated (genes x genes) correlation matrix
        '''
        ExpressionData, genes, cells, density = read_expression_sparse(
            self.input_dir / self.exprData,
            chunksize=self.params.get('csvChunkSize', 1000),
        )
        gene_count, cell_count = ExpressionData.shape
        max_edges_per_target = self._resolve_max_edges_per_target() or max(0, gene_count - 1)
        block_size = int(self.params.get('pearsonBlockSize', 256))
        block_size = max(1, block_size)

        if hasattr(ExpressionData, 'tocsr'):
            matrix = ExpressionData.tocsr(copy=True)
            max_per_gene = matrix.max(axis=1).toarray().ravel()
            safe_max = np.where(max_per_gene == 0, 1.0, max_per_gene)
            matrix = matrix.multiply((1.0 / safe_max)[:, None]).tocsr()
            row_sums = np.asarray(matrix.sum(axis=1)).ravel()
            squared = matrix.copy()
            squared.data = np.square(squared.data)
            row_square_sums = np.asarray(squared.sum(axis=1)).ravel()
        else:
            matrix = np.asarray(ExpressionData, dtype=np.float64)
            max_per_gene = matrix.max(axis=1)
            safe_max = np.where(max_per_gene == 0, 1.0, max_per_gene)
            matrix = matrix / safe_max[:, None]
            row_sums = matrix.sum(axis=1)
            row_square_sums = np.square(matrix).sum(axis=1)

        centered_square_sums = row_square_sums - np.square(row_sums) / float(cell_count)
        centered_square_sums = np.maximum(centered_square_sums, 0.0)
        row_norms = np.sqrt(centered_square_sums)

        rows = []
        all_indices = np.arange(gene_count)
        for start in range(0, gene_count, block_size):
            end = min(start + block_size, gene_count)
            block = matrix[start:end, :]
            cross = matrix @ block.T
            if hasattr(cross, 'toarray'):
                cross = cross.toarray()
            else:
                cross = np.asarray(cross)

            numerator = cross - np.outer(row_sums, row_sums[start:end]) / float(cell_count)
            denominator = np.outer(row_norms, row_norms[start:end])
            with np.errstate(divide='ignore', invalid='ignore'):
                corr_block = numerator / denominator
            corr_block[~np.isfinite(corr_block)] = np.nan

            for offset, target_index in enumerate(range(start, end)):
                scores = corr_block[:, offset]
                scores[target_index] = np.nan
                valid = all_indices[np.isfinite(scores)]
                if valid.size == 0:
                    continue
                take_count = min(max_edges_per_target, valid.size)
                abs_scores = np.abs(scores[valid])
                if take_count < valid.size:
                    selected = valid[np.argpartition(abs_scores, -take_count)[-take_count:]]
                else:
                    selected = valid
                selected = selected[np.argsort(np.abs(scores[selected]))[::-1]]
                for source_index in selected:
                    rows.append((genes[source_index], genes[target_index], float(scores[source_index])))

        out_df = pd.DataFrame(rows, columns=['Gene1', 'Gene2', 'EdgeWeight'])
        if not out_df.empty:
            out_df = out_df.iloc[out_df['EdgeWeight'].abs().argsort()[::-1]]
        out_df.to_csv(self.working_dir / 'outFile.txt', sep='\t', index=False)

    def parseOutput(self):
        '''
        Reads the gene x gene correlation matrix from working_dir/outFile.txt and
        writes a ranked edge list to output_dir/rankedEdges.csv.
        Both directions of each gene pair are included (the matrix is symmetric).
        Self-correlations (Gene1 == Gene2) are excluded.
        Edges are ranked by absolute correlation value, descending.

        :param self.working_dir: Path — directory containing outFile.txt
        :output output_dir/rankedEdges.csv: tab-separated edge list with columns
            Gene1 (str), Gene2 (str), EdgeWeight (float, signed Pearson r)
        '''
        outFile = self.working_dir / 'outFile.txt'
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        OutDF = pd.read_csv(outFile, sep='\t', header=0)
        self._write_ranked_edges(OutDF[['Gene1', 'Gene2', 'EdgeWeight']])
