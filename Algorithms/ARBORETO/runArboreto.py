from optparse import OptionParser
import csv
import math
import os
import sys
import pandas as pd
from arboreto.algo import diy, grnboost2, genie3
try:
    from arboreto.core import EARLY_STOP_WINDOW_LENGTH, RF_KWARGS, SGBM_KWARGS
except ImportError:
    EARLY_STOP_WINDOW_LENGTH = 25
    RF_KWARGS = {
        'n_estimators': 1000,
        'max_features': 'sqrt',
        'n_jobs': 1,
    }
    SGBM_KWARGS = {}
from arboreto.utils import load_tf_names
from distributed import Client, LocalCluster

def parseArgs(args):
    parser = OptionParser()

    parser.add_option('', '--algo', type = 'str',
                      help='Algorithm to run. Can either by GENIE3 or GRNBoost2')

    parser.add_option('', '--inFile', type='str',
                      help='Path to input tab-separated expression SamplesxGenes file')

    parser.add_option('', '--outFile', type = 'str',
                      help='File where the output network is stored')
    parser.add_option('', '--maxRegulatorsPerTarget', type='int', default=20,
                      help='Keep only this many highest-ranked regulators per target after scoring.')
    parser.add_option('', '--randomSeed', type='int', default=1729,
                      help='Seed passed to stochastic tree models.')

    (opts, args) = parser.parse_args(args)

    return opts, args

def write_network(network, out_file, max_regulators_per_target):
    if max_regulators_per_target is None or max_regulators_per_target <= 0:
        network.to_csv(out_file, index = False, sep = '\t')
        return

    counts = {}
    with open(out_file, 'w', newline='') as output_handle:
        writer = csv.writer(output_handle, delimiter='\t')
        writer.writerow(['TF', 'target', 'importance'])
        for edge in network.itertuples(index=False):
            target = getattr(edge, 'target')
            count = counts.get(target, 0)
            if count >= max_regulators_per_target:
                continue
            importance = getattr(edge, 'importance')
            try:
                importance = float(importance)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(importance):
                continue
            writer.writerow([getattr(edge, 'TF'), target, importance])
            counts[target] = count + 1

def main(args):
    opts, args = parseArgs(args)
    inDF = pd.read_csv(opts.inFile, sep = '\t', index_col = 0, header = 0)

    client = Client(processes = False)    

    if opts.algo == 'GENIE3':
        rf_kwargs = dict(RF_KWARGS)
        rf_kwargs.pop('random_state', None)
        # Halve the random-forest ensemble size (arboreto's default is 1000).
        # 500 trees preserve GENIE3's ranking essence while roughly halving
        # per-target fitting time, the dominant cost of this algorithm.
        rf_kwargs['n_estimators'] = int(os.environ.get('GENIE3_N_ESTIMATORS', 500))
        network = diy(
            inDF.to_numpy(),
            regressor_type='RF',
            regressor_kwargs=rf_kwargs,
            client_or_address=client,
            gene_names=inDF.columns,
            seed=opts.randomSeed,
        )
        write_network(network, opts.outFile, opts.maxRegulatorsPerTarget)

    elif opts.algo == 'GRNBoost2':
        gbm_kwargs = dict(SGBM_KWARGS)
        gbm_kwargs.pop('random_state', None)
        network = diy(
            inDF.to_numpy(),
            regressor_type='GBM',
            regressor_kwargs=gbm_kwargs,
            client_or_address=client,
            gene_names=inDF.columns,
            early_stop_window_length=EARLY_STOP_WINDOW_LENGTH,
            seed=opts.randomSeed,
        )
        write_network(network, opts.outFile, opts.maxRegulatorsPerTarget)

    else:
        print("Wrong algorithm name. Should either be GENIE3 or GRNBoost2.")
                        
if __name__ == "__main__":
    main(sys.argv)
