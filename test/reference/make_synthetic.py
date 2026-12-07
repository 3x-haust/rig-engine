"""Generate synthetic AIDA-X / Proteus models (random weights, fixed seed) that cover
variants the public sample models do not: GRU, stacked layers, knob inputs,
in_skip/in_gain/out_gain, extra Dense+activation layers, settled-state weights,
non-48k rates, and an identity model for resampler tests.

Usage: make_synthetic.py OUT_DIR
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rnn_ref  # noqa: E402

rng = np.random.default_rng(20261207)


def U(*shape, scale=1.0):
    return (rng.uniform(-1.0, 1.0, size=shape) * scale).tolist()


def keras_lstm(n_in, H, s):
    return {"type": "lstm", "activation": "", "shape": [None, None, H],
            "weights": [U(n_in, 4 * H, scale=s), U(H, 4 * H, scale=s), U(4 * H, scale=0.2)]}


def keras_gru(n_in, H, s):
    return {"type": "gru", "activation": "", "shape": [None, None, H],
            "weights": [U(n_in, 3 * H, scale=s), U(H, 3 * H, scale=s), U(2, 3 * H, scale=0.2)]}


def keras_dense(n_in, n_out, s, act=""):
    return {"type": "dense", "activation": act, "shape": [None, None, n_out],
            "weights": [U(n_in, n_out, scale=s), U(n_out, scale=0.05)]}


def torch_rnn(unit, n_in, H, layers, s):
    G = 4 if unit == "LSTM" else 3
    sd = {}
    for n in range(layers):
        i = n_in if n == 0 else H
        sd[f"rec.weight_ih_l{n}"] = U(G * H, i, scale=s)
        sd[f"rec.weight_hh_l{n}"] = U(G * H, H, scale=s)
        sd[f"rec.bias_ih_l{n}"] = U(G * H, scale=0.2)
        sd[f"rec.bias_hh_l{n}"] = U(G * H, scale=0.2)
    sd["lin.weight"] = U(1, H, scale=0.5)
    sd["lin.bias"] = U(1, scale=0.05)
    return sd


def main(out):
    os.makedirs(out, exist_ok=True)
    models = {}

    models["aidax_gru16_2knobs.json"] = {
        "in_shape": [None, None, 3], "in_skip": 1, "in_gain": 3.0, "out_gain": -2.0,
        "layers": [keras_gru(3, 16, 0.6), keras_dense(16, 1, 0.4)],
        "metadata": {"name": "synthetic gru16 2 knobs", "samplerate": "44100", "params": ["Drive", "Tone"]},
    }
    models["aidax_lstm8_tanh_head.json"] = {
        "in_shape": [None, None, 1],
        "layers": [keras_lstm(1, 8, 0.8), keras_dense(8, 4, 0.7, "tanh"), keras_dense(4, 1, 0.6)],
        "metadata": {"name": "synthetic lstm8 with tanh head"},
    }
    stacked = {
        "in_shape": [None, None, 2],
        "layers": [keras_lstm(2, 12, 0.5), keras_lstm(12, 12, 0.5), keras_dense(12, 1, 0.5)],
        "metadata": {"name": "synthetic 2x lstm12 1 knob settled", "samplerate": 48000},
    }
    # Settled state (aida-x-train exporter convention): state after 1 s of silence,
    # appended as weights[3] (h) and weights[4] (c) of each recurrent layer.
    ref = rnn_ref.load_aidax(stacked)
    ref.run(np.zeros(1), [0.5], prewarm=48000 - 1)
    for layer, rl in zip(stacked["layers"][:2], ref.layers[:2]):
        layer["weights"] += [rl.h.tolist(), rl.c.tolist()]
    models["aidax_2xlstm12_knob_settled.json"] = stacked

    models["proteus_2xgru8.json"] = {
        "model_data": {"model": "SimpleRNN", "input_size": 1, "skip": 1, "output_size": 1,
                       "unit_type": "GRU", "num_layers": 2, "hidden_size": 8, "bias_fl": True},
        "state_dict": torch_rnn("GRU", 1, 8, 2, 0.6),
    }
    models["proteus_lstm16_2knobs_48k.json"] = {
        "model_data": {"model": "SimpleRNN", "input_size": 3, "skip": 0, "output_size": 1,
                       "unit_type": "LSTM", "num_layers": 1, "hidden_size": 16, "bias_fl": True,
                       "sample_rate": 48000},
        "state_dict": torch_rnn("LSTM", 3, 16, 1, 0.5),
    }
    # Identity (output = input) at 44.1 kHz for resampler measurements.
    models["aidax_identity_44k.json"] = {
        "in_shape": [None, None, 1], "in_skip": 1,
        "layers": [{"type": "lstm", "activation": "", "shape": [None, None, 2],
                    "weights": [[[0.0] * 8], [[0.0] * 8, [0.0] * 8], [0.0] * 8]},
                   {"type": "dense", "activation": "", "shape": [None, None, 1],
                    "weights": [[[0.0], [0.0]], [0.0]]}],
        "metadata": {"name": "identity", "samplerate": 44100},
    }

    for name, m in models.items():
        with open(os.path.join(out, name), "w") as f:
            json.dump(m, f)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(sorted(models), f)
    print("generated", len(models), "synthetic models in", out)


if __name__ == "__main__":
    main(sys.argv[1])
