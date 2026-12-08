"""Run every tool on every object and save one result row per trial. Headless by default.

python src/run_batch.py                 # all objects, both tools -> results/smoke.csv
python src/run_batch.py --record        # also save a GIF per trial in results/videos/
python src/run_batch.py --show          # watch each trial in the viewer (real time, ~9 s per trial)
python src/run_batch.py --objects cube ink_box --tools suction
python src/run_batch.py --n 20 --out results/robust.csv   # 20 idential reps each object and tool, no randomisation
python src/run_batch.py --n 20 --seed 0 --out results/robust.csv   # 20 random reps each
python src/run_batch.py --objects sponge rice_bag --n 3 --seed 0 --record --out results/soft.csv   # soft objects

Rep number r uses seed + r for BOTH tools, so both tools get the same random changes.
Without --seed there is no randomisation.

All object keys come from assets/objects/catalog.json. The default is every object in it (rigid and soft).
Soft objects always use the vacuum suction model, and
with --record get one GIF per object and tool (rep 0 only)

With --show, each trial opens its own window and closes it when done. Closing a window
yourself mid-trial stops the batch; the trials finished so far are still saved.

--workers N runs N trials at the same time, each in its own process. The default is one per
CPU thread (os.cpu_count(), 20 on this laptop). Every trial still gets its own seed, so the
results are the same as a one-at-a-time run, and the CSV rows come out in the same order.
--workers 1 is the old one-at-a-time run. --show always runs one at a time (the viewer needs
the main process).
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from objects import CATALOG
from trial_runner import TOOLS, SUCTION_MODELS, run_trial

OUT_CSV   = "results/smoke.csv"
VIDEO_DIR = "results/videos"


def video_path(obj, rep, tool, seed):
    """Where to save this trial's GIF with --record, or None for no GIF."""
    if CATALOG[obj]["kind"] == "soft":   # soft: one GIF per object and tool, rep 0 only
        if rep == 0:
            return os.path.join(VIDEO_DIR, f"soft_{tool}_{obj}.gif")
        return None
    if seed is not None:                 # randomised: one GIF per trial, named by its real seed
        return os.path.join(VIDEO_DIR, f"{tool}_{obj}_seed{seed}.gif")
    if rep == 0:                         # smoke test: one GIF per object and tool
        return os.path.join(VIDEO_DIR, f"{tool}_{obj}.gif")
    return None


def run_one(job):
    """Run one trial. job = (tool, obj, seed, video, suction_model, show).
    Returns (row, seconds the trial took). row is None if the viewer was closed mid-trial.
    With --workers > 1 this runs in a worker process, so it must be a plain top-level function."""
    tool, obj, seed, video, suction_model, show = job
    t0 = time.time()
    row = run_trial(tool, obj, show=show, hold=False,
                    record=video, verbose=False, seed=seed,
                    suction_model=suction_model)
    return row, time.time() - t0


def print_result(job, row, seconds):
    """One progress line per finished trial."""
    tool, obj, seed = job[0], job[1], job[2]
    status = "PASS" if row["passed"] else f"FAIL {row['all_fails']}"
    print(f"{obj:12s} {tool:8s} seed={seed}  {status:40s} lift={row['lift_mm']:6.1f}mm "
          f"slip={row['slip_mm']:5.1f}mm rot={row['rot_deg']:5.1f}deg  ({seconds:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    rigid_keys = [k for k, v in CATALOG.items() if v["kind"] == "rigid"]
    soft_keys = [k for k, v in CATALOG.items() if v["kind"] == "soft"]
    ap.add_argument("--objects", nargs="+", default=list(CATALOG),
                    help="'rigid', 'soft', and/or keys in assets/objects/catalog.json (default: all of them, in file order)")
    ap.add_argument("--tools", nargs="+", default=list(TOOLS))
    ap.add_argument("--record", action="store_true", help="save a GIF per trial")
    ap.add_argument("--show", action="store_true", help="watch each trial in the viewer (real time)")
    ap.add_argument("--n", type=int, default=1, help="number of reps for each object and tool")
    ap.add_argument("--seed", type=int, default=None, help="first seed; leave out for no randomisation")
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--suction-model", choices=SUCTION_MODELS, default="vacuum",
                    help="suction physics: adhesion actuators (original) or the vacuum model in src/suction.py")
    ap.add_argument("--workers", type=int, default=os.cpu_count(),
                    help="trials to run at the same time, one process each (default: one per CPU thread; "
                         "1 = one at a time, as before)")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be 1 or more")
    # swap the group words "rigid" / "soft" for the catalog keys they stand for
    objects = []
    for name in args.objects:
        if name == "rigid":
            objects += rigid_keys          # adds every rigid key to the list
        elif name == "soft":
            objects += soft_keys
        elif name in CATALOG:
            objects.append(name)           # a single object key, as before
        else:
            ap.error(f"unknown object {name!r}: use rigid, soft or a key from catalog.json")
    args.objects = objects    

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.record:
        os.makedirs(VIDEO_DIR, exist_ok=True)

    # order: object, then rep, then tool -> both tools run one after the other with the same seed
    # job = everything one trial needs: (tool, obj, seed, video, suction_model, show)
    jobs = []
    for obj in args.objects:
        for rep in range(args.n):
            for tool in args.tools:
                if args.seed is None:
                    seed = None            # no randomisation
                else:
                    seed = args.seed + rep
                video = None
                if args.record:
                    video = video_path(obj, rep, tool, seed)
                jobs.append((tool, obj, seed, video, args.suction_model, args.show))

    if args.show and args.workers > 1:
        print("--show: running one trial at a time (the viewer needs the main process)")
        args.workers = 1
    if args.workers > len(jobs):
        args.workers = max(1, len(jobs))   # no point starting workers that would have nothing to do

    rows = []
    if args.workers == 1:
        # one trial at a time, in this process (the old way)
        for job in jobs:
            row, seconds = run_one(job)
            if row is None:   # viewer window closed mid-trial
                print(f"{job[1]:12s} {job[0]:8s} viewer closed - stopping batch")
                break
            rows.append(row)
            print_result(job, row, seconds)
    else:
        # several trials at a time, one process each. "spawn" starts every worker as a fresh
        # Python instead of a copy of this one (safer with MuJoCo and numpy threads). Each trial
        # builds its own model and random generator from its seed, so which worker runs it does
        # not matter. pool.map hands back the results in job order (not finishing order), so the
        # CSV rows are in the same order as a serial run.
        print(f"running {len(jobs)} trials on {args.workers} workers")
        spawn = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn) as pool:
            results = pool.map(run_one, jobs)
            for job, (row, seconds) in zip(jobs, results):
                rows.append(row)
                print_result(job, row, seconds)

    if not rows:
        print("no trials finished, nothing saved")
        return
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\nsaved {len(df)} trials -> {args.out}")
    # pass rate for each object and tool (mean of True/False = fraction passed)
    print(df.groupby(["object", "tool"])["passed"].mean().round(2).to_string())
    print("pass rate:", df.groupby("tool")["passed"].mean().round(2).to_dict())


if __name__ == "__main__":
    main()
