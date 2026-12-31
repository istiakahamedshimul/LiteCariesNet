"""Run many trainings, one at a time on every GPU, and keep each finished one."""

import os
import pickle
import queue
import subprocess
import sys
import threading
import time


def prediction_file(folder, model, part, repeat=0):
    return os.path.join(folder, f"{model}_part{part}_start{repeat}.pkl")


def weights_file(folder, model, part, repeat=0):
    return os.path.join(folder, f"{model}_part{part}_start{repeat}.pt")


def load_predictions(folder, model, part, repeat=0):
    with open(prediction_file(folder, model, part, repeat), "rb") as handle:
        return pickle.load(handle)


def is_done(folder, model, part, repeat=0):
    return os.path.exists(prediction_file(folder, model, part, repeat))


def run_jobs(jobs, extra_arguments, folder):
    """jobs: list of (model, part, repeat). Every job is one call of scripts/train_one.py."""
    import torch
    waiting = queue.Queue()
    for job in jobs:
        if is_done(folder, *job):
            print("already done:", *job)
        else:
            waiting.put(job)
    failed = []
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "train_one.py")

    def work(gpu):
        while True:
            try:
                model, part, repeat = waiting.get_nowait()
            except queue.Empty:
                return
            environment = dict(os.environ)
            if torch.cuda.is_available():
                environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            started = time.time()
            command = [sys.executable, script, "--model", model, "--part", str(part), "--repeat", str(repeat),
                       "--out", folder, *extra_arguments]
            result = subprocess.run(command, env=environment)
            minutes = (time.time() - started) / 60
            print(f"{model} part {part} start {repeat}:",
                  f"done in {minutes:.1f} minutes" if result.returncode == 0 else "FAILED", flush=True)
            if result.returncode:
                failed.append((model, part, repeat))

    threads = [threading.Thread(target=work, args=(gpu,)) for gpu in range(max(1, torch.cuda.device_count()))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if failed:
        raise SystemExit(f"not finished: {failed}. Start the same command again; finished trainings are kept.")
