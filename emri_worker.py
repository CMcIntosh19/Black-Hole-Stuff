#!/usr/bin/env python
import os
from pathlib import Path
import sys
import time
from datetime import datetime, timedelta
import signal
import numpy as np
import MainLoopStreamline as ml
import Secondary as sec           # Keep this in!
from email.utils import parsedate_to_datetime
from multiprocessing import Process, Lock
import argparse
import yaml
import re
import psutil
import random
import msvcrt

def last_index_write_time(folder=None):
    try:
        index = ml.load_index(folder)
    except Exception:
        # index is being written; treat as "just written"
        return time.time()

    if not index:
        return 0.0

    for entry in reversed(index.values()):
        created = entry.get("Created")
        if created is not None:
            try:
                return parsedate_to_datetime(created).timestamp()
            except Exception:
                pass

    return 0.0

def run_single_inspiral(inspiral_cfg, write_poll=20.0, min_spacing=30.0, folder=None, lock=None):
    """
    inspiral_str : string defining initial EMRI
    write_poll   : seconds to wait when checking if it's safe to write
    min_spacing  : minimum seconds to wait between global writes
    """

    drain_requested = False
    stop_requested = False
    title = inspiral_cfg.get("label", "default")

    if folder is None:
        path = Path(__file__).resolve().parent / "saved_sims" / "multiproc_logs"
    else:
        # Accepts absolute and relative paths
        path = Path(folder).expanduser() / "multiproc_logs"
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=True)
    filename = f"inspiral_{title.replace(' ', '_')}.log"
    heartbeat_path = path / filename

    pid = os.getpid()

    def heartbeat(msg):
        """Append a message to the worker log immediately."""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with heartbeat_path.open("a", encoding="utf-8") as f:
            f.write(f"[{timestamp}] - [worker_{pid}] {msg}\n")
        print(f"[{timestamp}] - [worker_{pid}] {msg}", flush=True)

    # To bring everything to a stop and prevent horrible loops!
    def handle_shutdown(signum, frame):
        nonlocal drain_requested, stop_requested
        if not drain_requested:
            heartbeat("Drain signal received, finishing current chunk...")
            drain_requested = True
        else:
            heartbeat("Shutdown signal received, ending current chunk...")
            stop_requested = True

    def should_stop():
        return stop_requested

    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    heartbeat(f"Started {title}")
    # ---- Load latest checkpoint ONCE ----
    heartbeat("Searching index for pre-existing chunks...")  
    with lock:
        index = ml.load_index(folder)
        
    refs = [
        name for name, dat in index.items()
        if (title in dat["Label"]) and ("copy" not in dat["Label"])
    ]

    if len(refs) == 0:
        heartbeat("No pre-existing chunks found.")
        ins = False

    else:
        heartbeat("Pre-existing chunks found.")
        ins = ml.load_emri_data(refs[-1], folder=folder, quiet=True, reconstruct=False)
        if (ins["plunge"] or ins["unbind"]) or (not ins["stop"] and len(ins["raw"]) < 10**7):
            heartbeat(f"{title} already completed!")
            stop_requested = True

    chunk_counter = len(refs)

    # ---- Main evolution loop ----
    inspiral_str = make_inspiral_str(inspiral_cfg)
    while not stop_requested:
        if drain_requested:
            heartbeat("Drain signal registered, exiting...")
            break
        # Advance trajectory
        heartbeat(f"Starting chunk {chunk_counter + 1}.")
        if not ins:
            ins = eval(inspiral_str)
        else:
            #FIX THIS
            ins = ml.EMRIGenerator(
                ins["inputs"][0],
                ins["inputs"][1],
                endflag=ins["inputs"][2],
                pos=ins["raw"][-1, :4],
                veltrue=ins["raw"][-1, 4:],
                label=f"{title} {chunk_counter + 1}",
                verbose=0,
                err_target=ins["inputs"][3],
                force_stop=should_stop)

        heartbeat(f"Completed chunk {chunk_counter + 1}, attempting to save...")
        time.sleep(np.random.uniform(1, 6))
        chunk_name = ml.save_emri_data(ins, filename=False, folder=folder, auto=True, lock=lock)   
        heartbeat(f"Chunk {chunk_counter + 1} saved as {chunk_name}.")
        time.sleep(np.random.uniform(1, 5))
        chunk_counter += 1

        if ins.get("stop", False):
            break

        if ((ins["plunge"] or ins["unbind"]) or ins["stop"]) or (not ins["stop"] and len(ins["raw"]) < 10**7):
            heartbeat(f"{title} complete!")
            break

    heartbeat(f"{title} exiting cleanly.")

def format_value(val):
    # Handle lists recursively
    if isinstance(val, list):
        return "[" + ", ".join(format_value(v) for v in val) + "]"

    # Handle strings
    if isinstance(val, str):
        if val == "should_stop" or bool(re.search(r"[+\-*/()**]|np\.", val)):
            return val
        
        # Try to interpret as number
        try:
            num = float(val)
            return repr(num)
        except ValueError:
            return repr(val)

    # Booleans
    if isinstance(val, bool):
        return "True" if val else "False"

    # Numbers
    if isinstance(val, (int, float)):
        return repr(val)

    return repr(val)

def format_constructor(constructor, kwargs):
    args = ", ".join(f"{key}={format_value(value)}" for key, value in kwargs.items())
    return f"{constructor}({args})"

def make_inspiral_str(cfg):
    # Go through this list of accepted inputs
    defaults = {"a": 0.0,
                "body": {"mass": 1e-6},
                "endflag": "min_radius < 0.5", 
                "err_target": 1e-12, 
                "label": "default", 
                "cons": False, 
                "velorient": False, 
                "vel4": False, 
                "params": False, 
                "pos": False, 
                "phase": False,
                "veltrue": False, 
                "verbose": 0,
                "skip_tar": 0,
                "pure": False,
                "force_stop": "should_stop"} 

    args = []

    for keyword, default in defaults.items():
        value = cfg.get(keyword, default)

        if keyword == "body":
            if "body" not in cfg and "mu" in cfg:
                value = {"mass": cfg["mu"]}
            f_value = format_constructor("sec.SchwarzschildBH", value)

        elif keyword in ("label", "endflag"):
            f_value = repr(value)

        else:
            f_value = format_value(value)

        args.append(f"{keyword} = {f_value}")

    insp_str = "ml.EMRIGenerator(" + ", ".join(args) + ")"

    return insp_str


# ----------- Main launcher -----------

def lower_priority(proc):
    try:
        process = psutil.Process(proc.pid)

        if sys.platform.startswith("win"):
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            process.nice(10)

    except (psutil.Error, OSError) as e:
        print(f"Priority set failed: {e}", flush=True)

def main():

    main_drain_requested = False
    shutdown_requested = False

    def handle_main_shutdown(signum, frame):
        nonlocal main_drain_requested, shutdown_requested
        if main_drain_requested:
            shutdown_requested = True
            print("\nMain process received shutdown signal.", flush=True)
        else:
            main_drain_requested = True
            print("\nMain process received drain signal; use Ctrl+C again to initiate full shutdown.", flush=True)


    signal.signal(signal.SIGINT, handle_main_shutdown)
    signal.signal(signal.SIGTERM, handle_main_shutdown)

    lock = Lock()

    parser = argparse.ArgumentParser(description="Run EMRI inspirals from YAML config.")
    parser.add_argument("config", help="Path to YAML config file")
    parser.add_argument("save_dir", help="Path to save directory", default=None)
    parser.add_argument("--timeout", type=float, default=30.0)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    inspiral_cfgs = config["inspirals"]
    random.seed(10)
    random.shuffle(inspiral_cfgs)       # Shake up the entries a little bit so that Multiple Run files are more even maybe?

    # stagger write poll intervals to avoid simultaneous writes
    polls = np.random.uniform(0.5, 6, len(inspiral_cfgs))
    polls = np.cumsum(polls)

    max_workers = min(len(inspiral_cfgs), min(10, int(2 * os.cpu_count()//3))) 
    print(f"Preparing {max_workers} workers.", flush=True)

    processes = []
    active = []
    worker_info = {}

    def print_status():
        now = time.monotonic()
        alive = [proc for proc in active if proc.is_alive()]

        print("\n========== Worker Status ==========", flush=True)
        print(f"Active workers: {len(alive)} / {max_workers}")
        print(f"Finished runs:  {len(processes) - len(alive)} / {len(inspiral_cfgs)}")
        print(f"Started runs:   {len(processes)} / {len(inspiral_cfgs)}")

        if shutdown_requested:
            print("Mode: Shutting down")
        elif main_drain_requested:
            print("Mode: Draining")
        else:
            print("Mode: Normal operation")

        print(f"\n{'PID':<9}{'Started':<14}{'Elapsed':<14}{'Label':<30}")

        for proc in alive:
            info = worker_info[proc.pid]
            elapsed = str(timedelta(seconds=int(now - info["start_time"])))
            started = info["created"].strftime("%H:%M:%S")
            label = info["config"]["label"]
            print(f"{proc.pid:<9}{started:<14}{elapsed:<14}{label:<30}")
        print("===================================\n", flush=True)

    def check_keyboard():
        if msvcrt.kbhit():
            key = msvcrt.getwch()
            if key.lower() == "s":
                print_status()

    for cfg, p in zip(inspiral_cfgs, polls):
        while len(active) >= max_workers and (not shutdown_requested and not main_drain_requested):
            check_keyboard()
            for proc in active[:]:
                if not proc.is_alive():
                    proc.join()
                    active.remove(proc)
            time.sleep(0.5)

        if shutdown_requested or main_drain_requested:
            break

        proc = Process(target=run_single_inspiral, args=(cfg, p, args.timeout, args.save_dir, lock))
        proc.start()
        worker_info[proc.pid] = {"start_time": time.monotonic(),
                                 "created": datetime.now(),
                                 "config": cfg}
        lower_priority(proc)
        processes.append(proc)
        active.append(proc)
        check_keyboard()

    #for proc in active[:]:
    #    while proc.is_alive():
    #        if shutdown_requested:
    #            break
    #        time.sleep(0.2)
    #    proc.join()

    while active and not shutdown_requested:
        check_keyboard()

        for proc in active[:]:
            if not proc.is_alive():
                proc.join()
                active.remove(proc)

        if active:
            time.sleep(0.2)    

    if shutdown_requested:
        print("Shutting down workers...", flush=True)

        for proc in active[:]:
            if proc.is_alive():
                proc.terminate()

        for proc in active:
            proc.join()

        print("All workers terminated.")

if __name__ == "__main__":
    main()
