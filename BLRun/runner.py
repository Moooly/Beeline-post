from abc import ABC, abstractmethod
import concurrent.futures
import os
from pathlib import Path
import subprocess
import pandas as pd

class Runner(ABC):
    """
    Abstract base_input class for BEELINE GRN inference algorithm runners.

    Subclasses must implement generateInputs, run, and parseOutput.
    Attributes set here reflect the fields accessed by runner implementations.
    """

    def __init__(self, root: Path, config: dict):
        """
        Parameters
        ----------
        root : Path
            Root path from which all subpaths are resolved.
        config : dict
            Merged configuration for a single dataset + algorithm run.
            Expected structure:
              input:
                input_dir:   <str>  input directory (absolute, or relative to root)
              dataset:
                dataset_id:          <str>  dataset group label (path segment under input_dir)
                run_id:              <str>  run label (path segment under dataset_id)
                exprData:            <str>  expression data filename
                pseudoTimeData:      <str>  pseudotime data filename
                groundTruthNetwork:  <str>  ground truth network filename
              output_settings:
                output_dir: <str>  output directory (absolute, or relative to root)
              algo_name: <str>  name of the algorithm (appended to output_dir)
              params: <dict>  algorithm-specific parameters
        """
        inp = config['input']
        ds  = config['dataset']

        input_dir_path  = Path(inp['input_dir'])
        output_dir_path = Path(config['output_settings']['output_dir'])
        # experiment_id : str — optional; when set, an experiment_id segment is
        # inserted between output_dir and the dataset path so multiple experiment
        # runs can coexist under the same base output directory.
        experiment_id_prefix = config['output_settings'].get('experiment_id', '')

        base_input = input_dir_path if input_dir_path.is_absolute() else root / input_dir_path

        base_output = output_dir_path if output_dir_path.is_absolute() else root / output_dir_path
        if experiment_id_prefix:
            base_output = base_output / experiment_id_prefix
        base_output = base_output / ds['dataset_id'] / ds['run_id'] / config['algo_name']

        base_input = base_input.resolve()
        base_output = base_output.resolve()

        # input_dir: run-level input directory (expression data, pseudo-time).
        self.input_dir  = base_input / ds['dataset_id'] / ds['run_id']
        self.output_dir = base_output
        self.working_dir = base_output / "working_dir"

        # Erase working directory so stale inputs from prior runs are not reused.
        if self.working_dir.exists():
            for item in sorted(self.working_dir.rglob('*'), reverse=True):
                item.unlink() if (item.is_file() or item.is_symlink()) else item.rmdir()
            self.working_dir.rmdir()

        # Pre-create output_dir and working_dir so docker cannot claim them as root.
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        
        # Precompute progress message for CLI output.
        self.running_message = (
            f"Running {config['algo_name']} | dataset: {ds['dataset_id']} | run: {ds['run_id']}"
        )

        self.exprData           = ds.get('exprData',           'ExpressionData.csv')
        self.pseudoTimeData     = ds.get('pseudoTimeData',     'PseudoTime.csv')
        self.clusterLabelData   = ds.get('clusterLabelData',   'ClusterLabels.csv')
        self.groundTruthNetwork = ds.get('groundTruthNetwork', 'GroundTruthNetwork.csv')
        # ground_truth_file: full path to the dataset-level ground truth CSV.
        self.ground_truth_file  = base_input / ds['dataset_id'] / self.groundTruthNetwork
        
        # image: Docker image name used to run this algorithm (e.g. "grnbeeline/genie3:base").
        # Mandatory — every algorithm entry in the config must supply this field.
        if 'image' not in config or not config['image']:
            raise ValueError("Algorithm config must include a non-empty 'image' field.")
        if not isinstance(config['image'], str):
            raise TypeError(f"'image' must be a str, got {type(config['image'])}")
        self.image = config['image']

        # Unwrap single-element lists so runners receive scalar values.
        # YAML config files commonly wrap param values in brackets
        # (e.g. `pVal: [0.01]`), which YAML parses as a list.
        raw_params = config.get('params', {})
        self.params = {
            k: (v[0] if isinstance(v, list) and len(v) == 1 else v)
            for k, v in raw_params.items()
        }

    @abstractmethod
    def generateInputs(self):
        """Prepare algorithm-specific input files from the dataset."""

    @abstractmethod
    def run(self):
        """Execute the inference algorithm."""

    @abstractmethod
    def parseOutput(self) -> None:
        """
        Parse raw algorithm output and write a ranked edge list to disk.

        Implementations should build a DataFrame with columns Gene1, Gene2,
        EdgeWeight and pass it to self._write_ranked_edges(). Returns early
        without writing if the expected output file is missing.
        """

    def _exec_to_log(self, cmd: str, log_path: Path, mode: str = 'w') -> int:
        """
        Run a shell command, streaming combined stdout/stderr to log_path.

        Returns the process exit code without raising, so callers can decide how
        to aggregate failures across several commands.
        """
        with open(log_path, mode) as f:
            proc = subprocess.Popen(
                cmd, shell=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True,
            )
            for line in proc.stdout:
                f.write(line)
                f.flush()
            proc.wait()
        return proc.returncode

    def _run_docker(self, cmd: str, append: bool = False) -> None:
        """
        Execute a shell command and write combined stdout/stderr to output.txt.

        Parameters
        ----------
        cmd : str
            Shell command to execute (passed to the shell verbatim).
        append : bool
            If True, append to an existing output.txt. Use for runners that
            invoke docker in a loop so all container output is collected in
            one file. Defaults to False (overwrite).
        """
        if not isinstance(cmd, str):
            raise TypeError(f"cmd must be str, got {type(cmd)}")
        if not isinstance(append, bool):
            raise TypeError(f"append must be bool, got {type(append)}")

        returncode = self._exec_to_log(
            cmd, self.output_dir / 'output.txt', 'a' if append else 'w'
        )
        if returncode != 0:
            raise RuntimeError(
                f"Docker command failed (exit {returncode}). "
                f"See {self.output_dir / 'output.txt'} for details."
            )

    def _max_parallel_runs(self, n_cmds: int) -> int:
        """
        Resolve how many docker commands to run concurrently.

        Independent per-trajectory (or per-run) docker invocations have no data
        dependency, so they can run in parallel. Defaults to one worker per
        command, capped by the host CPU count. Set BEELINE_MAX_PARALLEL_RUNS
        (or GRNSCOPE_MAX_PARALLEL_RUNS) to a positive integer to cap it, or to
        0/1 to force the original sequential behavior (useful when each container
        is itself multi-threaded, e.g. via OpenBLAS, to avoid oversubscription).
        """
        raw = (
            os.environ.get('BEELINE_MAX_PARALLEL_RUNS')
            or os.environ.get('GRNSCOPE_MAX_PARALLEL_RUNS')
        )
        if raw is not None:
            try:
                configured = int(raw)
            except (TypeError, ValueError):
                return 1
            return max(1, min(configured, n_cmds)) if configured >= 1 else 1
        return max(1, min(n_cmds, os.cpu_count() or 1))

    def _run_docker_batch(self, cmds: list) -> None:
        """
        Run a list of independent docker commands, concurrently when allowed.

        Each command's combined stdout/stderr is written to its own part log,
        and the part logs are concatenated (in submission order) into output.txt
        afterward, so the on-disk log matches the previous sequential behavior.
        Raises RuntimeError if any command exits non-zero, after all have run.

        Parameters
        ----------
        cmds : list of str
            Shell commands to execute. Order is preserved in the combined log.
        """
        if not cmds:
            return
        if not all(isinstance(c, str) for c in cmds):
            raise TypeError("cmds must be a list of str")

        max_workers = self._max_parallel_runs(len(cmds))
        part_logs = [self.output_dir / f'output.part{i}.txt' for i in range(len(cmds))]
        returncodes = [None] * len(cmds)

        if max_workers <= 1:
            for i, cmd in enumerate(cmds):
                returncodes[i] = self._exec_to_log(cmd, part_logs[i])
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(self._exec_to_log, cmd, part_logs[i]): i
                    for i, cmd in enumerate(cmds)
                }
                for future in concurrent.futures.as_completed(future_to_index):
                    returncodes[future_to_index[future]] = future.result()

        with open(self.output_dir / 'output.txt', 'w') as combined:
            for part in part_logs:
                if part.exists():
                    combined.write(part.read_text())
                    part.unlink()

        failed = [i for i, rc in enumerate(returncodes) if rc != 0]
        if failed:
            raise RuntimeError(
                f"{len(failed)} of {len(cmds)} docker command(s) failed "
                f"(indices {failed}, exit codes {[returncodes[i] for i in failed]}). "
                f"See {self.output_dir / 'output.txt'} for details."
            )

    DEFAULT_MAX_EDGES_PER_TARGET = 20

    def _resolve_max_edges_per_target(self):
        raw_value = (
            self.params.get('maxRegulatorsPerTarget')
            or self.params.get('maxEdgesPerTarget')
            or self.params.get('topK')
            or os.environ.get('BEELINE_MAX_REGULATORS_PER_TARGET')
            or os.environ.get('GRNSCOPE_MAX_REGULATORS_PER_TARGET')
        )
        if isinstance(raw_value, str) and raw_value.strip().lower() in {
            '0', 'all', 'none', 'false', 'off'
        }:
            return None
        if raw_value is None:
            return self.DEFAULT_MAX_EDGES_PER_TARGET
        try:
            parsed_value = int(raw_value)
        except (TypeError, ValueError):
            return self.DEFAULT_MAX_EDGES_PER_TARGET
        return parsed_value if parsed_value > 0 else None

    def _resolve_random_seed(self):
        normalized_algo_name = self.__class__.__name__.replace('Runner', '').upper()
        raw_value = (
            self.params.get('randomSeed')
            or self.params.get('seed')
            or self.params.get('random_state')
            or os.environ.get(f'BEELINE_{normalized_algo_name}_SEED')
            or os.environ.get('BEELINE_RANDOM_SEED')
            or os.environ.get(f'GRNSCOPE_{normalized_algo_name}_SEED')
            or os.environ.get('GRNSCOPE_RANDOM_SEED')
        )
        if isinstance(raw_value, str) and raw_value.strip().lower() in {
            '', 'none', 'false', 'off'
        }:
            return None
        if raw_value is None:
            return 1729
        try:
            return int(raw_value)
        except (TypeError, ValueError):
            return 1729

    def _cap_ranked_edges_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        if not {'Gene1', 'Gene2', 'EdgeWeight'}.issubset(df.columns):
            missing = {'Gene1', 'Gene2', 'EdgeWeight'} - set(df.columns)
            raise ValueError(f"ranked edge DataFrame is missing columns: {sorted(missing)}")

        columns = ['Gene1', 'Gene2', 'EdgeWeight']
        edges = df[columns].copy()
        max_edges_per_target = self._resolve_max_edges_per_target()
        if max_edges_per_target is None:
            return edges

        return edges.groupby('Gene2', sort=False).head(max_edges_per_target)

    def _write_ranked_edges(self, df: pd.DataFrame) -> None:
        """
        Write a ranked edge list to self.output_dir/rankedEdges.csv.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with columns Gene1, Gene2, EdgeWeight.

        Returns
        -------
        None

        Raises
        ------
        FileNotFoundError
            If self.output_dir does not exist at the time of writing.
        TypeError
            If df is not a pd.DataFrame.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"df must be pd.DataFrame, got {type(df)}")
        if not self.output_dir.is_dir():
            raise FileNotFoundError(
                f"Output directory does not exist: {self.output_dir}")
        self._cap_ranked_edges_dataframe(df).to_csv(
            self.output_dir / 'rankedEdges.csv',
            sep='\t',
            index=False,
        )
