"""A tiny random model bundle and test set, so the whole flow runs in tests without the real weights."""

import json
import os

import numpy as np
import pandas as pd
import pytest
import soundfile as sf


def make_bundle(folder, layer_weights=True):
    import torch
    from transformers import Wav2Vec2Config

    from backend.inference import P1

    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        conv_dim=(32, 32), conv_kernel=(10, 3), conv_stride=(5, 2),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4,
        feat_extract_norm="layer", do_stable_layer_norm=True, conv_bias=True,
    )
    os.makedirs(folder, exist_ok=True)
    cfg.save_pretrained(os.path.join(folder, "encoder_config"))
    torch.manual_seed(0)
    net = P1(os.path.join(folder, "encoder_config"), layer_weights)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, os.path.join(folder, "model.pt"))
    config = {
        "sample_rate": 16000, "max_sec": 4,
        "arousal": ["low", "neutral", "high"], "category": ["angry", "happy", "surprised"],
        "five": ["neutral", "low", "angry", "happy", "surprised"], "has_category": True,
        "text_weight": 0.3, "text_model": "none", "layer_weights": layer_weights, "seed": 0,
    }
    json.dump(config, open(os.path.join(folder, "config.json"), "w"))
    rows = [{"seed": s, "epoch": e, "train_loss": 1.5 / e + s * 0.01, "dev_loss": 1.4 / e, "dev_score": 0.3 + 0.05 * e,
             "dev_baved_arousal": 0.4 + 0.03 * e} for s in [0, 1] for e in range(1, 5)]
    pd.DataFrame(rows).to_csv(os.path.join(folder, "training_history.csv"), index=False)
    pd.DataFrame([{"system": "P3", "split": "test", "arousal_uar": 0.65}]).to_csv(os.path.join(folder, "results.csv"), index=False)
    return folder


def make_test_data(folder):
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(folder, "clips"), exist_ok=True)
    rows = []
    plan = [("egyptian", "five", l) for l in ["neutral", "low", "angry", "happy", "surprised"] * 3]
    plan += [("baved", "arousal", l) for l in ["low", "neutral", "high"] * 3]
    plan += [("anad", "category", l) for l in ["angry", "happy", "surprised"] * 2]
    for i, (source, task, label) in enumerate(plan):
        seconds = [0.8, 2.0, 3.5, 6.0][i % 4]
        y = 0.1 * rng.standard_normal(int(16000 * seconds)).astype(np.float32)
        name = f"clips/{source}_{i:03d}.wav"
        sf.write(os.path.join(folder, name), y, 16000)
        row = {"path": name, "source": source, "task": task, "label": label, "recording": f"r{i % 5}", "gender": "mf"[i % 2]}
        if source == "egyptian":
            row.update(speaker=f"s{i % 4}", channel=["phone", "mic", "call"][i % 3], origin=["volunteer", "youtube"][i % 2],
                       b2=["neutral", "low", "angry", "happy", "surprised"][(i + 1) % 5])
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(folder, "test.csv"), index=False)
    return folder


@pytest.fixture(scope="session")
def fake_bundle(tmp_path_factory):
    return make_bundle(str(tmp_path_factory.mktemp("bundle")))


@pytest.fixture(scope="session")
def fake_test_data(tmp_path_factory):
    return make_test_data(str(tmp_path_factory.mktemp("test_data")))
