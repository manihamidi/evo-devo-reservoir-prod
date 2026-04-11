import os
from datetime import datetime
import glob


def get_log_dir(results_dir, reuse_dir_when_local=True):
    """ safe log directory creation

    given multiple nodes and multiple subprocesses per node attempting to make this directory and write to it, first
    I check whether there is already a directory with the current SLURM ID that is being run (across all nodes, and
    all subprocesses per node), and if so I just return it. But I also do another try/except block in case two
    subprocesses (perhaps from different nodes) attempt to make this directory for the first time with exactly the
    same time-stamp. In this case, whoever is second will just get the same path as the existing folder.

    reuse_dir_when_local:  when run is local, there is no env var called
     SLURM_ARRAY_JOB_ID, so the id that's used in folder name is 'None'.
     But this results in overlap between local runs that we may want to store
     in different directories. Setting this to False ensures tha ta nw directory
     is created (with the current timestamp) and a "slurm" id of "None".
    """
    if not os.path.exists(results_dir):
        os.makedirs(results_dir, exist_ok=True)
    slurm_array_job_id = os.environ.get('SLURM_ARRAY_JOB_ID', None)
    slurm_array_job_id_is_valid = True if slurm_array_job_id is not None else False
    dir_name = f"SLURM_ARRAY_JOB_ID={slurm_array_job_id}"
    dir_regex = os.path.join(results_dir, f"SLURM_ARRAY_JOB_ID={slurm_array_job_id}_*")
    hits = glob.glob(dir_regex)
    # assumes every run has a different SLURM_ARRAY_JOB_ID
    # allows for exception when the id is None and instructed to use reuse

    if len(hits) == 1 and (slurm_array_job_id_is_valid or reuse_dir_when_local):
        return hits[0]
    elif len(hits) == 0 or (~slurm_array_job_id_is_valid and ~reuse_dir_when_local):
        print(f"regex: {dir_regex} returned 0 hits, creating directory now")
        timestamp = datetime.now().strftime("%b-%d-%Y-%H_%M_%S")
        dir_path = os.path.join(results_dir, f"{dir_name}_{timestamp}")
        try:   # in the rare event that two subprocesses from two different nodes try mkdir with exact same timestamp
            os.mkdir(dir_path)
            return os.path.abspath(dir_path)
        except FileExistsError as e:
            return os.path.abspath(dir_path)
    else:
        raise Exception(f"Found multiple directories matching regex {dir_regex}: {hits}")


def get_env_vars():
    slurm_array_job_id = os.environ.get('SLURM_ARRAY_JOB_ID', None)
    slurm_task_id = os.environ.get('SLURM_ARRAY_TASK_ID', None)
    subproc_id = os.environ.get('SUBPROC_ID', None)
    params_id = os.environ.get('PARAMS_ID', None)
    logs_path = os.environ.get('LOGS_PATH', None)
    env_vars = {'SLURM_ARRAY_JOB_ID': slurm_array_job_id, 'SLURM_ARRAY_TASK_ID': slurm_task_id,
                   'SUBPROC_ID': subproc_id, 'PARAMS_ID': params_id, 'LOGS_PATH': logs_path}
    print("Running train.py with:", env_vars)
    return env_vars

