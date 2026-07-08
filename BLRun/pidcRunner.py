import os
import pandas as pd

from BLRun.runner import Runner
from BLRun.sparse_utils import read_expression_sparse, write_gene_by_cell_dataframe


class PIDCRunner(Runner):
    """Concrete runner for the PIDC GRN inference algorithm."""

    def generateInputs(self):
        '''
        Function to generate desired inputs for PIDC.
        If the folder/files under self.input_dir exist,
        this function will not do anything.
        '''

        # Create ExpressionData.csv file in the created input directory
        PIDC_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not PIDC_EXPRESSION_FILE.exists():
            ExpressionData, genes, cells, density = read_expression_sparse(
                self.input_dir / self.exprData,
                chunksize=self.params.get('csvChunkSize', 1000),
            )
            write_gene_by_cell_dataframe(
                ExpressionData,
                genes,
                list(range(len(cells))),
                PIDC_EXPRESSION_FILE,
                delimiter='\t',
                include_gene_column=True,
                gene_column_label='',
                cell_names=cells,
            )

    def run(self):
        '''
        Function to run PIDC algorithm
        '''

        # --sysimage loads the precompiled NetworkInference/LightGraphs image
        # baked into the container (see Algorithms/PIDC/Dockerfile), eliminating
        # Julia's per-run JIT warm-up. Requires the rebuilt PIDC image.
        cmdToRun = ' '.join(['docker run --rm',
                            f"-v {self.working_dir}:/usr/working_dir",
                            f'{self.image} /bin/sh -c \"time -v -o',
                            "/usr/working_dir/time.txt",
                            'julia --sysimage /pidc_sysimage.so runPIDC.jl',
                            "/usr/working_dir/ExpressionData.csv", "/usr/working_dir/outFile.txt", '\"'])

        self._run_docker(cmdToRun)

    def parseOutput(self):
        '''
        Function to parse outputs from PIDC.
        '''
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # Read output (headerless: col 0 = Gene1, col 1 = Gene2, col 2 = EdgeWeight)
        OutDF = pd.read_csv(outFile, sep = '\t', header = None)

        self._write_ranked_edges(pd.DataFrame({
            'Gene1':      OutDF[0],
            'Gene2':      OutDF[1],
            'EdgeWeight': OutDF[2],
        }))
