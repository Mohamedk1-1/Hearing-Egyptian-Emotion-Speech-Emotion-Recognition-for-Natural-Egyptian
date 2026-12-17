"""Collect the test clips that go inside the Docker image into test_data/.

    python scripts/build_test_data.py --egyptian data/egyptian --kaggle test_export.zip

--egyptian  folder with egyptian.csv from prepare_dataset.py. Only the test split is used by default:
            the training notebooks train on the Egyptian train split and tune on dev.
            `--egyptian-splits train dev test` keeps more, for a demo only, never for results.
            The test split is checked against test_lock.json in that folder.
--kaggle    the folder or zip written by scripts/kaggle_export_test_set.py on Kaggle,
            holding the held-out test clips with their labels and the B2 (emotion2vec+) predictions.
            When it holds Egyptian clips too, those are used and --egyptian is skipped.

Writes test_data/test.csv (path, source, task, label, speaker, recording, gender, channel, origin, b2),
test_data/lock.json (is the Egyptian test set locked) and test_data/clips/, every clip as 16 kHz mono WAV.
Run it again to rebuild from scratch.
"""

import argparse
from collections import Counter
import os
import posixpath
import re
import shutil
import sys
import tempfile
import zipfile

import json

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SR = 16000
FIVE = ["neutral", "low", "angry", "happy", "surprised"]


def to_wav(src, dst):
    import librosa

    y, _ = librosa.load(src, sr=SR, mono=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, y.astype(np.float32), SR, subtype="PCM_16")
    return len(y) / SR


def egyptian_rows(folder, splits, out):
    csv = os.path.join(folder, "egyptian.csv")
    if not os.path.exists(csv):
        sys.exit(f"{csv} not found. Run scripts/prepare_dataset.py first.")
    df = pd.read_csv(csv)
    df = df[df.label.astype(str).str.lower().isin(FIVE)]
    if splits:
        df = df[df.split.isin(splits)]
    rows = []
    for r in df.itertuples():
        rel = posixpath.join("clips", "egyptian", os.path.basename(r.path))
        to_wav(os.path.join(folder, r.path), os.path.join(out, rel))
        rows.append({
            "path": rel, "source": "egyptian", "task": "five", "label": str(r.label).lower(),
            "speaker": getattr(r, "real_speaker", None) if isinstance(getattr(r, "real_speaker", None), str) else r.speaker,
            "recording": getattr(r, "recording", None), "gender": getattr(r, "gender", None),
            "channel": getattr(r, "channel", None), "origin": getattr(r, "source", None),
        })
    return rows


def lock_status(folder, splits):
    """Is the Egyptian test split in folder the one frozen by `prepare_dataset.py lock`?"""
    if splits and set(splits) - {"test"}:
        return {"locked": False, "status": f"not a test run: splits {sorted(splits)} include clips used for training or tuning"}
    from prepare_dataset import LOCK_FILE, check_lock

    if not os.path.exists(os.path.join(folder, LOCK_FILE)):
        return {"locked": False, "status": f"not locked (no {LOCK_FILE}): these numbers do not count as the final run"}
    ok, why = check_lock(folder)
    return {"locked": ok, "status": ("locked: " if ok else "DOES NOT MATCH THE LOCK: ") + why}


def kaggle_lock_status(folder, rows):
    """Do the Egyptian clips exported on Kaggle match test_lock.json in the local Egyptian folder?

    The export renames each clip to egyptian_<n>_<clip>.wav and resamples it, so clips are matched
    by name and label; check_lock (inside lock_status) checks the local audio against the lock.
    """
    from prepare_dataset import LOCK_FILE

    local = lock_status(folder, ["test"])
    if not local["locked"]:
        return local
    lock = json.load(open(os.path.join(folder, LOCK_FILE), encoding="utf-8"))
    then = Counter((os.path.basename(e["path"]), e["label"]) for e in lock["entries"])
    now = Counter((re.sub(r"^egyptian_\d+_", "", os.path.basename(r["path"])), str(r["label"]).lower())
                  for r in rows if r["source"] == "egyptian")
    if now != then:
        return {"locked": False, "status": f"DOES NOT MATCH THE LOCK: {sum((then - now).values())} locked clips missing "
                                           f"or relabelled, {sum((now - then).values())} other clips in the Kaggle export"}
    return {"locked": True, "status": f"locked: the {sum(now.values())} exported Egyptian test clips match the lock "
                                      f"from {lock['locked_at']}"}


def kaggle_rows(path, out):
    tmp = None
    if zipfile.is_zipfile(path):
        tmp = tempfile.mkdtemp()
        zipfile.ZipFile(path).extractall(tmp)
        path = tmp
    found = [os.path.join(d, "test.csv") for d, _, files in os.walk(path) if "test.csv" in files]
    if not found:
        sys.exit(f"no test.csv inside {path}")
    root = os.path.dirname(found[0])
    df = pd.read_csv(found[0])
    rows = []
    for r in df.to_dict("records"):
        rel = posixpath.join("clips", r["source"], os.path.basename(r["path"]))
        to_wav(os.path.join(root, r["path"]), os.path.join(out, rel))
        rows.append({**r, "path": rel})
    if tmp:
        shutil.rmtree(tmp)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egyptian", help="folder with egyptian.csv")
    ap.add_argument("--egyptian-splits", nargs="+", default=["test"], help="Egyptian splits to keep (default: test)")
    ap.add_argument("--kaggle", help="folder or zip from kaggle_export_test_set.py")
    ap.add_argument("--out", default="test_data")
    args = ap.parse_args(argv)
    if not args.egyptian and not args.kaggle:
        ap.error("give --egyptian, --kaggle or both")
    if os.path.exists(args.out):
        shutil.rmtree(args.out)
    os.makedirs(args.out)
    rows = kaggle_rows(args.kaggle, args.out) if args.kaggle else []
    lock = None
    if any(r["source"] == "egyptian" for r in rows):
        if args.egyptian:
            print("the Kaggle export already holds the Egyptian test clips (with B2 predictions): "
                  "--egyptian is only used to check them against test_lock.json")
            lock = kaggle_lock_status(args.egyptian, rows)
        else:
            lock = {"locked": None, "status": "checked by the training notebook on Kaggle against test_lock.json"}
        print("Egyptian test set:", lock["status"])
    elif args.egyptian:
        rows += egyptian_rows(args.egyptian, args.egyptian_splits, args.out)
        lock = lock_status(args.egyptian, args.egyptian_splits)
        print("Egyptian test set:", lock["status"])
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "test.csv"), index=False)
    if lock is not None:
        json.dump(lock, open(os.path.join(args.out, "lock.json"), "w"), indent=2)
    print(pd.crosstab([df.source, df.task], df.label))
    print(f"{len(df)} clips written to {args.out}")


if __name__ == "__main__":
    main()
