import os
import pandas as pd

from BLRun.runner import Runner
from BLRun.sparse_utils import read_expression_sparse, write_cell_by_gene_dataframe


class GRNBoost2Runner(Runner):
    """Concrete runner for the GRNBoost2 GRN inference algorithm."""

    def generateInputs(self):
        '''
        Function to generate desired inputs for GRNBoost2.
        If the folder/files under self.input_dir exist,
        this function will not do anything.
        '''

        # Create ExpressionData.csv file in the created input directory
        GRNBOOST2_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not GRNBOOST2_EXPRESSION_FILE.exists():
            ExpressionData, genes, cells, density = read_expression_sparse(
                self.input_dir / self.exprData,
                chunksize=self.params.get('csvChunkSize', 1000),
            )
            write_cell_by_gene_dataframe(
                ExpressionData,
                genes,
                list(range(len(cells))),
                GRNBOOST2_EXPRESSION_FILE,
                delimiter='\t',
                include_header=True,
                include_index=True,
                index_values=cells,
            )

    def run(self):
        '''
        Function to run GRNBOOST2 algorithm
        '''

        cmdToRun = ' '.join(['docker run --rm',
                            f"-v {self.working_dir}:/usr/working_dir",
                            '--expose=41269',
                            f'{self.image} /bin/sh -c \"time -v -o',
                            "/usr/working_dir/time.txt",
                            'python runArboreto.py --algo=GRNBoost2',
                            '--inFile=/usr/working_dir/ExpressionData.csv',
                            '--outFile=/usr/working_dir/outFile.txt',
                            f"--maxRegulatorsPerTarget={self._resolve_max_edges_per_target() or 0}",
                            f"--randomSeed={self._resolve_random_seed()}",
                            '\"'])

        self._run_docker(cmdToRun)

    def parseOutput(self):
        '''
        Function to parse outputs from GRNBOOST2.
        '''
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # Read output
        OutDF = pd.read_csv(outFile, sep = '\t', header = 0)

        self._write_ranked_edges(OutDF.rename(columns={
            'TF': 'Gene1', 'target': 'Gene2', 'importance': 'EdgeWeight'
        })[['Gene1', 'Gene2', 'EdgeWeight']])
