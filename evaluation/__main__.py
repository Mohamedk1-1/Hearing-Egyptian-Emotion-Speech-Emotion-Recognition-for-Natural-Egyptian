"""Evaluate the saved model on the test data and print metrics, training curves and error analysis.

This is the default command of the Docker image. No training happens here.

    python -m evaluation                       # everything, with defaults
    python -m evaluation --max-per-set 0       # every test clip, no cap
    python -m evaluation --out outputs         # where plots and CSVs go

Test data: <data>/test.csv with columns
    path    audio file, relative to test.csv
    source  egyptian, baved, anad, ...
    task    five (neutral/low/angry/happy/surprised), arousal (low/neutral/high) or category (angry/happy/surprised)
    label   the true label in that task's label set
optional: speaker, recording, gender, channel (phone, call, mic, ...), origin (youtube or volunteer),
          b2 (the emotion2vec+ zero-shot prediction, from scripts/kaggle_export_test_set.py)

Confidence intervals resample whole speakers when test.csv has a speaker column (as the
proposal asks), otherwise whole recordings, otherwise clips. When test.csv has a b2 column,
the success test from the proposal runs too: this model must beat B2 by at least 0.05 UAR
with non-overlapping 95% intervals.
<data>/lock.json (from build_test_data.py) says whether the Egyptian test set matches the lock.
"""

import argparse
import json
import os
import platform
import random
import sys
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd

SEED = 0
FIVE_TO_AROUSAL = {"neutral": "neutral", "low": "low", "angry": "high", "happy": "high", "surprised": "high"}
TELEPHONE = {"phone", "call", "telephone"}


def say(text=""):
    print(text, flush=True)


def section(title):
    say()
    say("=" * 78)
    say(title)
    say("=" * 78)


def set_seeds(threads):
    import torch

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    return torch


def label_sets(config):
    return {"five": config["five"], "arousal": config["arousal"], "category": config["category"]}


def load_tests(data, config, max_per_set):
    csv = os.path.join(data, "test.csv")
    if not os.path.exists(csv):
        raise SystemExit(f"{csv} not found: there is no test data here (see README, Submission image)")
    df = pd.read_csv(csv)
    missing = {"path", "source", "task", "label"} - set(df.columns)
    if missing:
        raise SystemExit(f"{csv} is missing columns: {sorted(missing)}")
    # test.csv built on Windows may hold "clips\\egyptian\\x.wav"; the image runs on Linux
    df["path"] = [p if os.path.isabs(p) else os.path.join(data, *p.replace("\\", "/").split("/")) for p in df.path]
    df["label"] = df.label.astype(str).str.strip().str.lower()
    df["task"] = df.task.astype(str).str.strip().str.lower()
    sets = label_sets(config)
    if not config["has_category"]:
        # An arousal-only model can still be scored on five-class data through the arousal level.
        five = df.task == "five"
        df.loc[five, "label"] = df.loc[five, "label"].map(FIVE_TO_AROUSAL)
        df.loc[five, "task"] = "arousal"
        df = df[df.task != "category"]
    bad = df[~df.apply(lambda r: r.task in sets and r.label in sets[r.task], axis=1)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have an unknown task or label, for example:\n{bad.head()}")
    df["set"] = df.source + " / " + df.task
    kept = []
    for name, part in df.groupby("set", sort=True):
        if max_per_set and len(part) > max_per_set:
            # Same clips on every machine: stratified by label with a fixed seed.
            share = max_per_set / len(part)
            part = pd.concat(
                [g.sample(max(1, int(round(len(g) * share))), random_state=SEED) for _, g in part.groupby("label", sort=True)]
            )
        kept.append(part)
    return pd.concat(kept).reset_index(drop=True), len(df)


def predict(model, df):
    import librosa

    pieces, seconds = [], []
    for path in df.path:
        y, _ = librosa.load(path, sr=model.sr)
        seconds.append(len(y) / model.sr)
        pieces.append(model.fix(y))
    pa, pc = model.probs(pieces)
    sets = label_sets(model.config)
    preds, conf = [], []
    for task, a, c in zip(df.task, pa, pc):
        if task == "five":
            p = model.five(a[None], c[None])[0]
        elif task == "arousal":
            p = a
        else:
            p = c
        preds.append(sets[task][int(p.argmax())])
        conf.append(float(p.max()))
    out = df.copy()
    out["pred"] = preds
    out["confidence"] = conf
    out["seconds"] = seconds
    for name, v in zip(model.config["arousal"], pa.T):
        out[f"p_arousal_{name}"] = v
    for name, v in zip(model.config["category"], pc.T):
        out[f"p_category_{name}"] = v
    return out


def resample_unit(part):
    """Speakers if every clip has one, else recordings, else None (single clips)."""
    for col in ["speaker", "recording"]:
        if col in part and part[col].notna().all() and part[col].nunique() > 1:
            return col
    return None


def score(preds, config, boots):
    from evaluation.metrics import accuracy, bootstrap_ci, macro_f1, uar

    sets = label_sets(config)
    rows = []
    for name, part in preds.groupby("set", sort=True):
        task = part.task.iloc[0]
        labels = sets[task]
        y = part.label.map(labels.index).values
        p = part.pred.map(labels.index).values
        unit = resample_unit(part)
        group = part[unit].values if unit else None
        lo, hi = bootstrap_ci(y, p, len(labels), n=boots, seed=SEED, groups=group)
        present = sorted(set(part.label), key=labels.index)
        angry = labels.index("angry") if "angry" in labels else None
        rows.append(
            {
                "test set": name,
                "clips": len(part),
                "classes": len(present),
                "UAR": uar(y, p, len(labels)),
                "95% CI": f"{lo:.3f} to {hi:.3f}",
                "macro-F1": macro_f1(y, p, len(labels)),
                "angry recall": float(np.mean(p[y == angry] == angry)) if angry is not None and (y == angry).any() else float("nan"),
                "accuracy": accuracy(y, p),
                "chance UAR": 1 / len(present),
            }
        )
        if task == "five":
            ar = config["arousal"]
            ya = part.label.map(FIVE_TO_AROUSAL).map(ar.index).values
            pa = part.pred.map(FIVE_TO_AROUSAL).map(ar.index).values
            lo, hi = bootstrap_ci(ya, pa, 3, n=boots, seed=SEED, groups=group)
            rows.append(
                {
                    "test set": name.replace("/ five", "/ arousal (from five)"),
                    "clips": len(part),
                    "classes": len(set(ya)),
                    "UAR": uar(ya, pa, 3),
                    "95% CI": f"{lo:.3f} to {hi:.3f}",
                    "macro-F1": macro_f1(ya, pa, 3),
                    "angry recall": float("nan"),
                    "accuracy": accuracy(ya, pa),
                    "chance UAR": 1 / len(set(ya)),
                }
            )
    return pd.DataFrame(rows)


def success_test(preds, config, boots):
    """The proposal's success test for every test set with B2 predictions.

    Success: at least +0.05 UAR over B2 and non-overlapping 95% intervals (speakers resampled).
    The paired interval of the gain is shown too, but it does not decide.
    """
    from evaluation.metrics import bootstrap_ci, uar
    from evaluation.protocol import paired_bootstrap, success_rule

    sets = label_sets(config)
    rows = []
    if "b2" not in preds:
        return pd.DataFrame(rows)
    for name, part in preds.groupby("set", sort=True):
        part = part[part.b2.notna()]
        labels = sets[part.task.iloc[0]] if len(part) else []
        part = part[part.b2.isin(labels)]
        if part.empty:
            continue
        unit = resample_unit(part)
        groups = part[unit].values if unit else None
        y = part.label.map(labels.index).values
        ours = part.pred.map(labels.index).values
        base = part.b2.map(labels.index).values
        k = len(labels)
        ci_ours = bootstrap_ci(y, ours, k, n=boots, seed=SEED, groups=groups)
        ci_base = bootstrap_ci(y, base, k, n=boots, seed=SEED, groups=groups)
        uar_ours, uar_base = uar(y, ours, k), uar(y, base, k)
        gain, apart, success = success_rule(uar_ours, ci_ours, uar_base, ci_base)
        _, lo, hi = paired_bootstrap(y, ours, base, groups if unit else np.arange(len(part)), k, n=boots, seed=SEED)
        rows.append({
            "test set": name, "clips": len(part), "resampled": f"{part[unit].nunique()} {unit}s" if unit else "clips",
            "UAR": uar_ours, "95% CI": f"{ci_ours[0]:.3f} to {ci_ours[1]:.3f}",
            "B2 UAR": uar_base, "B2 95% CI": f"{ci_base[0]:.3f} to {ci_base[1]:.3f}",
            "UAR gain over B2": gain, "paired 95% CI of gain": f"{lo:+.3f} to {hi:+.3f}",
            "intervals apart": apart, "success": success,
        })
    return pd.DataFrame(rows)


def subsets(preds, config):
    """UAR by subset, as the proposal reports it: telephone or not, YouTube or volunteer, gender."""
    from evaluation.metrics import uar

    sets = label_sets(config)
    preds = preds.copy()
    if "channel" in preds:
        known = preds.channel.notna()
        preds["telephone"] = np.where(known, np.where(preds.channel.astype(str).str.lower().isin(TELEPHONE), "telephone", "not telephone"), None)
    rows = []
    for name, part in preds.groupby("set", sort=True):
        labels = sets[part.task.iloc[0]]
        for col in ["telephone", "origin", "gender"]:
            if col not in part or part[col].notna().sum() == 0:
                continue
            for value, sub in part.dropna(subset=[col]).groupby(col, sort=True):
                rows.append({
                    "test set": name, "subset": f"{col} = {value}", "clips": len(sub),
                    "UAR": uar(sub.label.map(labels.index).values, sub.pred.map(labels.index).values, len(labels)),
                })
    return pd.DataFrame(rows, columns=["test set", "subset", "clips", "UAR"])


def training_curves(bundle, out_dir):
    from evaluation.text_plots import line_chart, table

    path = os.path.join(bundle, "training_history.csv")
    if not os.path.exists(path):
        say(f"No training_history.csv in {bundle}, so no curves to show.")
        return
    h = pd.read_csv(path)
    if "seed" not in h:
        h["seed"] = 0
    dev_cols = [c for c in h.columns if c.startswith("dev_") and c != "dev_loss"]
    loss_cols = [c for c in ["train_loss", "dev_loss"] if c in h]
    say(f"From {path}: {len(h)} epochs over {h.seed.nunique()} seed(s), logged on Kaggle during training.")
    say()
    say(
        line_chart(
            {f"{c} seed {s}": (part.epoch, part[c]) for s, part in h.groupby("seed") for c in loss_cols},
            "Loss per epoch",
        )
    )
    main = "dev_score" if "dev_score" in h else (dev_cols[0] if dev_cols else None)
    if main:
        say()
        say(line_chart({f"{main} seed {s}": (part.epoch, part[main]) for s, part in h.groupby("seed")}, f"{main} per epoch (used to pick the epoch)"))
    say()
    best = h.loc[h.groupby("seed")[main].idxmax()] if main else h.groupby("seed").tail(1)
    say("Epoch kept for each seed:")
    say(table(best[["seed", "epoch", *loss_cols, *dev_cols]].to_dict("records"), ["seed", "epoch", *loss_cols, *dev_cols]))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("Loss", loss_cols), ("Dev UAR", dev_cols)]
    panels = [(t, cols) for t, cols in panels if cols]
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False)
    for ax, (title, cols) in zip(axes[0], panels):
        for i, (s, part) in enumerate(h.groupby("seed")):
            for j, c in enumerate(cols):
                ax.plot(part.epoch, part[c], color=f"C{j}", linestyle=["-", "--", ":"][i % 3], label=f"{c} seed {s}")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves.png"), dpi=120)
    plt.close(fig)


def error_analysis(preds, config, out_dir):
    from evaluation.metrics import confusion, recalls
    from evaluation.text_plots import matrix, table

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = label_sets(config)
    for name, part in preds.groupby("set", sort=True):
        labels = sets[part.task.iloc[0]]
        y = part.label.map(labels.index).values
        p = part.pred.map(labels.index).values
        m = confusion(y, p, len(labels))
        r, support = recalls(y, p, len(labels))
        say()
        say(f"--- {name} ({len(part)} clips) ---")
        say(matrix(m, labels))
        say()
        rows = [
            {"class": l, "clips": int(n), "recall": float(rv), "predicted as this": int(m[:, i].sum())}
            for i, (l, n, rv) in enumerate(zip(labels, support, r))
        ]
        say(table(rows, ["class", "clips", "recall", "predicted as this"]))
        off = [(m[i, j], labels[i], labels[j]) for i in range(len(labels)) for j in range(len(labels)) if i != j and m[i, j]]
        off.sort(reverse=True)
        if off:
            say()
            say("Most common mistakes: " + "; ".join(f"{t} heard as {q} ({n})" for n, t, q in off[:3]))
        wrong = part[part.label != part.pred].sort_values("confidence", ascending=False)
        if len(wrong):
            say()
            say("Most confident mistakes:")
            show = wrong.head(5).assign(file=lambda d: d.path.map(os.path.basename), seconds=lambda d: d.seconds.round(1))
            say(table(show.to_dict("records"), ["file", "label", "pred", "confidence", "seconds"]))
        buckets = pd.cut(part.seconds, [0, 1.5, 3, 4.5, np.inf], labels=["under 1.5 s", "1.5 to 3 s", "3 to 4.5 s", "over 4.5 s"])
        by_len = part.assign(ok=part.label == part.pred, bucket=buckets).groupby("bucket", observed=True).ok.agg(["size", "mean"])
        say()
        say("Accuracy by clip length: " + "; ".join(f"{b} {v['mean']:.2f} (n={int(v['size'])})" for b, v in by_len.iterrows()))
        for col in ["gender", "channel", "origin", "speaker"]:
            if col in part and part[col].notna().any() and part[col].nunique() > 1:
                g = part.assign(ok=part.label == part.pred).groupby(col).ok.agg(["size", "mean"])
                say(f"Accuracy by {col}: " + "; ".join(f"{k} {v['mean']:.2f} (n={int(v['size'])})" for k, v in g.iterrows()))

        fig, ax = plt.subplots(figsize=(4.5, 4))
        norm = m / np.maximum(m.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, m[i, j], ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(name)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "confusion_" + name.replace(" / ", "_").replace(" ", "_") + ".png"), dpi=120)
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default=os.environ.get("EMOTION_BUNDLE", "models/emotion_bundle"))
    ap.add_argument("--data", default=os.environ.get("TEST_DATA", "test_data"))
    ap.add_argument("--out", default=os.environ.get("OUTPUT_DIR", "outputs"))
    ap.add_argument("--max-per-set", type=int, default=int(os.environ.get("MAX_PER_SET", 250)), help="cap clips per test set to stay under 5 minutes, 0 for all")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", 4)))
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)

    start = time.time()
    torch = set_seeds(args.threads)
    import transformers

    from backend.inference import EmotionModel
    from evaluation.text_plots import table

    os.makedirs(args.out, exist_ok=True)
    section("Hearing Egyptian Emotion: evaluation of the saved model (no training)")
    say(f"python {platform.python_version()}  torch {torch.__version__}  transformers {transformers.__version__}  numpy {np.__version__}")
    say(f"seed {SEED}, {args.threads} CPU threads, deterministic algorithms on")
    say(f"model bundle: {args.bundle}")
    say(f"test data:    {args.data}")

    model = EmotionModel(args.bundle, device="cpu")
    config = model.config
    say(f"model loaded in {time.time() - start:.0f} s: backbone {config.get('backbone', 'facebook/wav2vec2-xls-r-300m')}, "
        f"labels {model.labels}, trained on Egyptian data: {config.get('trained_on_egyptian', False)}")

    tests, total = load_tests(args.data, config, args.max_per_set)
    say(f"{len(tests)} test clips in {tests.set.nunique()} test sets" + (f" (capped at {args.max_per_set} per set from {total})" if len(tests) < total else ""))

    section("1. Metrics on the test data")
    t = time.time()
    preds = predict(model, tests)
    say(f"scored {len(preds)} clips in {time.time() - t:.0f} s")
    say()
    metrics = score(preds, config, args.bootstrap)
    say(table(metrics.to_dict("records"), list(metrics.columns)))
    say()
    units = {resample_unit(part) for _, part in preds.groupby("set")} - {None}
    say(f"UAR = unweighted average recall, the main metric. 95% CI from {args.bootstrap} bootstrap resamples"
        + (f" of whole {' / '.join(sorted(u + 's' for u in units))}" if units else "") + ".")
    parts = subsets(preds, config)
    if len(parts):
        say()
        say("By subset (telephone or not, YouTube or volunteer, gender):")
        say(table(parts.to_dict("records"), list(parts.columns)))
    say("The acoustic model alone is scored here. The text branch needs Whisper, which is too slow for a 5-minute CPU run.")

    lock_path = os.path.join(args.data, "lock.json")
    lock = json.load(open(lock_path, encoding="utf-8")) if os.path.exists(lock_path) else None
    success = success_test(preds, config, args.bootstrap)
    section("Success test: at least +0.05 UAR over B2 (emotion2vec+ zero shot), intervals apart")
    if len(success):
        say(table(success.to_dict("records"), list(success.columns)))
        say()
        say(f"Success needs both: a gain of at least 0.05 UAR over B2, and 95% intervals ({args.bootstrap} resamples) "
            "that do not overlap. The paired interval of the gain is for information. The proposal's test is the "
            "Egyptian five-class set, and it is only valid when people, not B2, labelled it.")
    else:
        say("No B2 predictions in test.csv (column b2), so the success test cannot run here. "
            "scripts/kaggle_export_test_set.py writes them.")
    if lock is not None:
        say(f"Egyptian test set lock: {lock['status']}")
    elif (preds.source == "egyptian").any():
        say("Egyptian test set lock: unknown (no lock.json); these numbers do not count as the final run.")

    ref = os.path.join(args.bundle, "results.csv")
    if os.path.exists(ref):
        section("Reference: all systems as scored on Kaggle during training (results.csv in the bundle)")
        r = pd.read_csv(ref)
        cols = [c for c in r.columns if not c.endswith(("_lo", "_hi"))]
        say(table(r[cols].to_dict("records"), cols))

    section("2. Training curves")
    training_curves(args.bundle, args.out)

    section("3. Error analysis")
    error_analysis(preds, config, args.out)

    keep = [c for c in preds.columns if c != "path"]
    preds.assign(file=preds.path.map(lambda p: os.path.relpath(p, args.data)))[["file", *keep]].to_csv(os.path.join(args.out, "predictions.csv"), index=False)
    metrics.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    if len(parts):
        parts.to_csv(os.path.join(args.out, "subsets.csv"), index=False)
    if len(success):
        success.to_csv(os.path.join(args.out, "success_test.csv"), index=False)
    json.dump({"seconds": round(time.time() - start, 1), "clips": len(preds), "seed": SEED, "threads": args.threads}, open(os.path.join(args.out, "run.json"), "w"), indent=2)

    section("Done")
    say(f"total time {time.time() - start:.0f} s")
    say(f"plots and CSVs written to {os.path.abspath(args.out)}: metrics.csv, predictions.csv, training_curves.png, confusion_*.png")
    say("To keep them, run with a folder mounted, for example:  docker run --rm -v \"${PWD}/outputs:/app/outputs\" <image>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
