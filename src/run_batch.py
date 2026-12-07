"""Run every tool on every object and save one result row per trial. Headless by default.

python src/run_batch.py                 # all objects, both tools -> results/smoke.csv
python src/run_batch.py --record        # also save a GIF per trial in results/videos/
python src/run_batch.py --show          # watch each trial in the viewer (real time, ~9 s per trial)
python src/run_batch.py --objects cube ink_box --tools suction
python src/run_batch.py --n 20 --seed 0 --out results/robust.csv   # 20 random reps each
python src/run_batch.py --objects sponge rice_bag --n 3 --seed 0 --record --out results/soft.csv   # soft objects

Rep number r uses seed + r for BOTH tools, so both tools get the same random changes.
Without --seed there is no randomisation (the smoke test).

All object keys come from assets/objects/catalog.json. The default is every object in it (rigid and soft).
Soft objects always use the vacuum suction model, and
with --record get one GIF per object and tool (rep 0 only): results/videos/soft_<tool>_<object>.gif.

With --show, each trial opens its own window and closes it when done. Closing a window
yourself mid-trial stops the batch; the trials finished so far are still saved.
"""
import argparse
import os
import time

import pandas as pd

from objects import CATALOG
from trial_runner import TOOLS, SUCTION_MODELS, run_trial

OUT_CSV   = "results/smoke.csv"
VIDEO_DIR = "results/videos"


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
    args = ap.parse_args()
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
    trials = []
    for obj in args.objects:
        for rep in range(args.n):
            for tool in args.tools:
                trials.append((obj, rep, tool))

    rows = []
    for obj, rep, tool in trials:
        if args.seed is None:
            seed = None            # no randomisation
        else:
            seed = args.seed + rep

        video = None
        if args.record:
            if CATALOG[obj]["kind"] == "soft":   # soft: one GIF per object and tool, rep 0 only
                if rep == 0:
                    video = os.path.join(VIDEO_DIR, f"soft_{tool}_{obj}.gif")
            elif seed is not None:                 # randomised: one GIF per trial, named by its real seed
                video = os.path.join(VIDEO_DIR, f"{tool}_{obj}_seed{seed}.gif")
            elif rep == 0:                       # smoke test: one GIF per object and tool
                video = os.path.join(VIDEO_DIR, f"{tool}_{obj}.gif")

        t0 = time.time()
        row = run_trial(tool, obj, show=args.show, hold=False,
                        record=video, verbose=False, seed=seed,
                        suction_model=args.suction_model)
        if row is None:   # viewer window closed mid-trial
            print(f"{obj:12s} {tool:8s} viewer closed - stopping batch")
            break
        rows.append(row)
        status = "PASS" if row["passed"] else f"FAIL {row['all_fails']}"
        print(f"{obj:12s} {tool:8s} seed={seed}  {status:40s} lift={row['lift_mm']:6.1f}mm "
              f"slip={row['slip_mm']:5.1f}mm rot={row['rot_deg']:5.1f}deg  ({time.time() - t0:.1f}s)")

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
