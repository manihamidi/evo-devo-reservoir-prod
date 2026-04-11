"""
Usage:
    python slurm_hyper_search_dispatcher.py --params_file test_sweep [--test] [--jobs_per_node 8]
"""

import sys
import os
import time
import argparse
from pathlib import Path
from datetime import datetime
from subprocess import Popen
import multiprocessing

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

from src.utils import slurm

def parse_args():
    parser = argparse.ArgumentParser(description='Run multiple processes to sweep over parameters')
    parser.add_argument('--params_file', type=str, required=True,
                        help='Filename prefix for parameter sweep (in training/param_files/)')
    parser.add_argument('--path_to_script', type=str, default='train_growth.py',
                        help='Path to the training script to execute (origin is assumed to be project root)')
    parser.add_argument('--test', action='store_true', help='Run only the first 10 parameter sets for testing')
    parser.add_argument('--jobs_per_node', type=int, default=None,
                        help='Number of parallel jobs to run per node (defaults to num_cores // 4)')
    return parser.parse_args()

def load_params(params_file, test_mode, test_limit=10):
    path = os.path.join(project_root, 'training', 'param_files', f'{params_file}_sweep')
    with open(path, 'r') as f:
        lines = f.read().splitlines()
    return lines[:test_limit] if test_mode else lines

def get_slurm_context(total_jobs, jobs_per_node):
    job_id = os.environ.get('SLURM_ARRAY_JOB_ID')
    task_id = int(os.environ.get('SLURM_ARRAY_TASK_ID', 0))
    task_count = int(os.environ.get('SLURM_ARRAY_TASK_COUNT', 1))

    if job_id:
        jobs_per_node = min(jobs_per_node, (total_jobs + task_count - 1) // task_count)
        start_idx = task_id * jobs_per_node
        end_idx = min(start_idx + jobs_per_node, total_jobs)
    else:
        job_id = 'local'
        task_id = 0
        task_count = 1
        start_idx = 0
        end_idx = min(jobs_per_node, total_jobs)

    return job_id, task_id, task_count, start_idx, end_idx

def dispatch_jobs(param_lines, script_path, slurm_array_job_id,
                  task_id, env_vars):
    processes = []
    python_exe = sys.executable
    logs_root = env_vars["LOGS_PATH"]
    logs_dir = os.path.join(logs_root, "logs")
    os.makedirs(logs_dir, exist_ok=True)  # Ensure the logs directory exists

    for i, param_line in enumerate(param_lines):
        param_id = env_vars["START_IDX"] + i
        proc_env = os.environ.copy()
        proc_env.update({
            'SUBPROC_ID': str(param_id),
            'PARAMS_ID': str(param_id),
            'NUM_JOBS_THIS_NODE': str(len(param_lines)),
        })

        args = param_line.strip().split()

        # Create unique log filenames
        job_prefix = f"{slurm_array_job_id}_{task_id}.subproc_{param_id:03d}"
        out_path = os.path.join(logs_dir, f"{job_prefix}.out")
        err_path = os.path.join(logs_dir, f"{job_prefix}.err")

        print(f"[Node {task_id}] Launching subprocess {param_id} with output to {out_path}", flush=True)

        # Open output files and launch process
        out_file = open(out_path, 'w')
        err_file = open(err_path, 'w')
        proc = Popen([python_exe, script_path] + args,
                     env=proc_env,
                     stdout=out_file,
                     stderr=err_file)
        processes.append(proc)

    return processes

def monitor_processes(procs, task_id):
    completed = [False] * len(procs)
    print("Monitoring subprocesses...", flush=True)
    while not all(completed):
        completed = [p.poll() is not None for p in procs]
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        print(f"{timestamp} - Node {task_id}: {sum(completed)} / {len(procs)} completed.", flush=True)
        time.sleep(30)

def main():
    args = parse_args()
    print(f"Project Root: {project_root}", flush=True)
    print(f"Running in {'TEST' if args.test else 'FULL'} mode on {args.params_file}", flush=True)

    params = load_params(args.params_file, args.test)
    total_jobs = len(params)
    num_cores = multiprocessing.cpu_count()

    # Determine jobs_per_node and threads_per_job
    jobs_per_node = args.jobs_per_node or max(1, num_cores // 4)
    threads_per_job = max(1, num_cores // jobs_per_node)

    job_id, task_id, task_count, start_idx, end_idx = get_slurm_context(total_jobs, jobs_per_node)
    params_subset = params[start_idx:end_idx]

    logs_path = slurm.get_log_dir(results_dir=os.path.join(project_root, 'trained_models'))
    print(f"Results will be saved in: {logs_path}", flush=True)

    print(f"[{task_id}/{task_count}] Dispatching {len(params_subset)} jobs (lines {start_idx} to {end_idx - 1})", flush=True)
    print(f"Each job gets {threads_per_job} threads on {num_cores} available cores", flush=True)

    env_vars = {
        "NUM_CORES": num_cores,
        "THREADS_PER_JOB": threads_per_job,
        "LOGS_PATH": logs_path,
        "START_IDX": start_idx,
        "SLURM_ARRAY_JOB_ID": job_id,
        "TASK_ID": task_id,

        # 'OMP_NUM_THREADS': str(threads_per_job),  # we set this in slurm file
        # 'MKL_NUM_THREADS': str(threads_per_job),   # gpt suggested this, but MPCDF docs does not.
    }
    path_to_script = Path(project_root, args.path_to_script)
    if not path_to_script.exists():
        raise FileNotFoundError(f"script ({path_to_script}) does not exist")

    processes = dispatch_jobs(params_subset, str(path_to_script), job_id, task_id, env_vars)
    monitor_processes(processes, task_id)

if __name__ == '__main__':
    main()
