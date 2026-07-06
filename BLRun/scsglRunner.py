import os
import pandas as pd

from BLRun.runner import Runner
from BLRun.sparse_utils import read_expression_sparse, write_gene_by_cell_dataframe


class SCSGLRunner(Runner):
    """Concrete runner for the scSGL GRN inference algorithm."""

    def generateInputs(self):
        '''
        Function to generate desired inputs for scSGL.
        If the folder/files under self.input_dir exist,
        this function will not do anything.
        '''

        # Create ExpressionData.csv file in the created input directory
        SCSGL_EXPRESSION_FILE = self.working_dir / "ExpressionData.csv"
        if not SCSGL_EXPRESSION_FILE.exists():
            ExpressionData, genes, cells, density = read_expression_sparse(
                self.input_dir / self.exprData,
                chunksize=self.params.get('csvChunkSize', 1000),
            )
            write_gene_by_cell_dataframe(
                ExpressionData,
                genes,
                list(range(len(cells))),
                SCSGL_EXPRESSION_FILE,
                delimiter=',',
                include_gene_column=True,
                gene_column_label='',
                cell_names=cells,
            )

        SCSGL_GROUND_TRUTH_FILE = self.working_dir / "GroundTruthNetwork.csv"
        if not SCSGL_GROUND_TRUTH_FILE.exists():
            groundTruthNetworkData = pd.read_csv(self.ground_truth_file,
                                         header = 0, index_col = 0)

            # Write reference network data in SCSGL folder
            groundTruthNetworkData.to_csv(SCSGL_GROUND_TRUTH_FILE,
                                 sep = ',', header  = True)

    def run(self):
        '''
        Function to run SCSGL algorithm
        '''

        pos_density = str(self.params['pos_density'])
        neg_density = str(self.params['neg_density'])
        assoc = str(self.params['assoc'])

        cmdToRun = ' '.join(['docker run --rm',
                            f"-v {self.working_dir}:/usr/working_dir",
                            '--expose=41269',
                            f'{self.image} /bin/sh -c \"time -v -o',
                            "/usr/working_dir/time.txt", 'python run_scSGL.py',
                            '--expression_file=/usr/working_dir/ExpressionData.csv',
                            '--ground_truth_net_file=/usr/working_dir/GroundTruthNetwork.csv',
                            '--out_file=/usr/working_dir/outFile.txt',
                            '--pos_density='+pos_density, '--neg_density='+neg_density, '--assoc='+assoc,
                            f"--randomSeed={self._resolve_random_seed()}",
                            '\"'])

        self._run_docker(cmdToRun)

    def parseOutput(self):
        '''
        Function to parse outputs from SCSGL.
        '''
        workDir = self.working_dir
        outFile = workDir / 'outFile.txt'

        # Quit if output file does not exist
        if not outFile.exists():
            print(str(outFile) + ' does not exist, skipping...')
            return

        # Read output file
        OutDF = pd.read_csv(outFile, sep = '\t', header = 0)

        OutDF.sort_values(by="EdgeWeight", ascending=False, inplace=True)

        self._write_ranked_edges(OutDF[['Gene1', 'Gene2', 'EdgeWeight']])
