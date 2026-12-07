"""Independent numpy (float64) reference for AIDA-X and Proteus models.

Written from the file formats, not from RTNeural or the plugins:
  AIDA-X (keras-style): LSTM [W (in,4H), U (H,4H), b (4H)] gates i,f,c,o;
    GRU [W (in,3H), U (H,3H), b (2,3H)] gates z,r,h with reset_after;
    Dense [W (in,out), b (out)] + optional activation; in_gain/out_gain (dB), in_skip.
  Proteus (PyTorch state_dict): LSTM weight_ih (4H,in) gates i,f,g,o; GRU (3H,in)
    gates r,z,n; Linear (1,H); output = lin(rnn(x)) + x when skip.

CLI: rnn_ref.py MODEL INPUT.f32 OUTPUT.f32 [--prewarm N] [--params a,b] [--perturb SIGMA]
--perturb adds N(0, SIGMA) noise to the input (seeded): running it with
SIGMA ~ 1e-7 (float32 rounding level) measures how sensitive the model itself is.
Input/output are raw little-endian float32 at the model's sample rate. Knob
inputs are constant; `prewarm` samples of silence run first (as the engine does).
"""
import argparse
import json
import sys

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


ACTIVATIONS = {
    "": lambda x: x,
    "linear": lambda x: x,
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
    "sigmoid": sigmoid,
    "elu": lambda x: np.where(x > 0, x, np.exp(x) - 1.0),
    "softmax": lambda x: np.exp(x - x.max()) / np.exp(x - x.max()).sum(),
}


class Lstm:
    """Gates i, f, g(c), o for both keras (columns) and torch (rows) layouts."""

    def __init__(self, Wx, Wh, b):  # Wx (4H,in), Wh (4H,H), b (4H)
        self.Wx, self.Wh, self.b = Wx, Wh, b
        self.H = Wh.shape[1]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.H)
        self.c = np.zeros(self.H)

    def step(self, x):
        H = self.H
        g = self.Wx @ x + self.Wh @ self.h + self.b
        i, f, c_hat, o = sigmoid(g[:H]), sigmoid(g[H:2 * H]), np.tanh(g[2 * H:3 * H]), sigmoid(g[3 * H:])
        self.c = f * self.c + i * c_hat
        self.h = o * np.tanh(self.c)
        return self.h


class Gru:
    """Gates given as separate (reset, update, new) blocks; reset applied after the recurrent matmul."""

    def __init__(self, Wr, Wz, Wn, Ur, Uz, Un, bxr, bxz, bxn, bhr, bhz, bhn):
        self.W = (Wr, Wz, Wn)
        self.U = (Ur, Uz, Un)
        self.bx = (bxr, bxz, bxn)
        self.bh = (bhr, bhz, bhn)
        self.H = Ur.shape[0]
        self.reset()

    def reset(self):
        self.h = np.zeros(self.H)

    def step(self, x):
        (Wr, Wz, Wn), (Ur, Uz, Un) = self.W, self.U
        (bxr, bxz, bxn), (bhr, bhz, bhn) = self.bx, self.bh
        r = sigmoid(Wr @ x + bxr + Ur @ self.h + bhr)
        z = sigmoid(Wz @ x + bxz + Uz @ self.h + bhz)
        n = np.tanh(Wn @ x + bxn + r * (Un @ self.h + bhn))
        self.h = (1.0 - z) * n + z * self.h
        return self.h


class Dense:
    def __init__(self, W, b, act=""):  # W (out,in)
        self.W, self.b, self.act = W, b, ACTIVATIONS[act]

    def reset(self):
        pass

    def step(self, x):
        return self.act(self.W @ x + self.b)


class Act:
    def __init__(self, act):
        self.act = ACTIVATIONS[act]

    def reset(self):
        pass

    def step(self, x):
        return self.act(x)


class Model:
    def __init__(self, layers, in_size, skip, in_gain=1.0, out_gain=1.0):
        self.layers, self.in_size, self.skip = layers, in_size, skip
        self.in_gain, self.out_gain = in_gain, out_gain

    def reset(self):
        for l in self.layers:
            l.reset()

    def run(self, x, params=(), prewarm=0):
        params = list(params)[: self.in_size - 1]
        params += [0.5] * (self.in_size - 1 - len(params))
        v = np.zeros(self.in_size)
        v[1:] = params
        for _ in range(prewarm):
            v[0] = 0.0
            h = v
            for l in self.layers:
                h = l.step(h)
        y = np.zeros(len(x))
        for t, s in enumerate(x):
            s = float(s) * self.in_gain
            v[0] = s
            h = v
            for l in self.layers:
                h = l.step(h)
            out = h[0] + (s if self.skip else 0.0)
            y[t] = out * self.out_gain
        return y


def a(v):
    return np.asarray(v, dtype=np.float64)


def load_aidax(d):
    in_size = d["in_shape"][-1]
    layers = []
    for l in d["layers"]:
        t, w, act = l["type"], l.get("weights", []), l.get("activation", "")
        H = l["shape"][-1]
        if t == "lstm":
            layers.append(Lstm(a(w[0]).T, a(w[1]).T, a(w[2])))
        elif t == "gru":
            W, U, b = a(w[0]).T, a(w[1]).T, a(w[2])  # W (3H,in) blocks z,r,h
            z, r, n = slice(0, H), slice(H, 2 * H), slice(2 * H, 3 * H)
            layers.append(Gru(W[r], W[z], W[n], U[r], U[z], U[n], b[0][r], b[0][z], b[0][n], b[1][r], b[1][z], b[1][n]))
        elif t in ("dense", "time-distributed-dense"):
            layers.append(Dense(a(w[0]).T, a(w[1]) if len(w) > 1 else np.zeros(H), act))
        elif t == "activation":
            layers.append(Act(act))
        else:
            raise ValueError("unsupported layer " + t)
    db = lambda k: 10.0 ** (d[k] / 20.0) if isinstance(d.get(k), (int, float)) else 1.0
    return Model(layers, in_size, d.get("in_skip", 0) == 1, db("in_gain"), db("out_gain"))


def load_proteus(d):
    md, sd = d["model_data"], d["state_dict"]
    H, in_size, n_layers = md["hidden_size"], md.get("input_size", 1), md.get("num_layers", 1)
    unit = md.get("unit_type", "LSTM").upper()
    bias = md.get("bias_fl", True)
    layers = []
    for n in range(n_layers):
        Wih, Whh = a(sd[f"rec.weight_ih_l{n}"]), a(sd[f"rec.weight_hh_l{n}"])
        G = Wih.shape[0]
        bih = a(sd[f"rec.bias_ih_l{n}"]) if bias else np.zeros(G)
        bhh = a(sd[f"rec.bias_hh_l{n}"]) if bias else np.zeros(G)
        if unit == "LSTM":
            layers.append(Lstm(Wih, Whh, bih + bhh))
        else:
            r, z, nn = slice(0, H), slice(H, 2 * H), slice(2 * H, 3 * H)
            layers.append(Gru(Wih[r], Wih[z], Wih[nn], Whh[r], Whh[z], Whh[nn], bih[r], bih[z], bih[nn], bhh[r], bhh[z], bhh[nn]))
    lin_b = a(sd["lin.bias"]) if "lin.bias" in sd else np.zeros(1)
    layers.append(Dense(a(sd["lin.weight"]), lin_b))
    return Model(layers, in_size, md.get("skip", 0) != 0)


def load(d):
    if "model_data" in d and "state_dict" in d:
        return load_proteus(d)
    return load_aidax(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--prewarm", type=int, default=0)
    ap.add_argument("--params", default="")
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with open(args.model) as f:
        m = load(json.load(f))
    x = np.fromfile(args.input, dtype="<f4").astype(np.float64)
    if args.perturb > 0:
        x = x + np.random.default_rng(args.seed).normal(0.0, args.perturb, len(x))
    params = [float(p) for p in args.params.split(",") if p]
    y = m.run(x, params, args.prewarm)
    y.astype("<f4").tofile(args.output)


if __name__ == "__main__":
    sys.exit(main())
