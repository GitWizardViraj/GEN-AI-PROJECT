"""
layers.py
---------
A tiny, dependency-free (NumPy only) deep-learning layer library.

This project intentionally avoids requiring torch/CUDA so that the
prototype runs on any laptop (no GPU, no multi-GB install) exactly like
a lab machine used for a college capstone demo. Every layer implements
a real forward pass AND a real backward pass (manual backprop), and the
whole network in `backbone.py` is trained with plain mini-batch Adam.

Layers implemented:
    Conv2D      - im2col based 2D convolution (forward + backward)
    ReLU        - elementwise non-linearity
    MaxPool2D   - 2x2 max pooling with argmax routing on backward
    Flatten     - reshape (N,C,H,W) -> (N, C*H*W)
    Dense       - fully connected layer
    Adam        - per-parameter adaptive optimizer
"""
import numpy as np


# --------------------------------------------------------------------------- #
# im2col helpers
# --------------------------------------------------------------------------- #
def _im2col(x, kh, kw, stride, pad):
    n, c, h, w = x.shape
    x_p = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    out_h = (h + 2 * pad - kh) // stride + 1
    out_w = (w + 2 * pad - kw) // stride + 1

    cols = np.zeros((n, c, kh, kw, out_h, out_w), dtype=x.dtype)
    for y in range(kh):
        y_max = y + stride * out_h
        for xx in range(kw):
            x_max = xx + stride * out_w
            cols[:, :, y, xx, :, :] = x_p[:, :, y:y_max:stride, xx:x_max:stride]
    cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * out_h * out_w, -1)
    return cols, out_h, out_w


def _col2im(cols, x_shape, kh, kw, stride, pad):
    n, c, h, w = x_shape
    out_h = (h + 2 * pad - kh) // stride + 1
    out_w = (w + 2 * pad - kw) // stride + 1
    cols = cols.reshape(n, out_h, out_w, c, kh, kw).transpose(0, 3, 4, 5, 1, 2)

    x_p = np.zeros((n, c, h + 2 * pad, w + 2 * pad), dtype=cols.dtype)
    for y in range(kh):
        y_max = y + stride * out_h
        for xx in range(kw):
            x_max = xx + stride * out_w
            x_p[:, :, y:y_max:stride, xx:x_max:stride] += cols[:, :, y, xx, :, :]
    if pad == 0:
        return x_p
    return x_p[:, :, pad:-pad, pad:-pad]


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #
class Conv2D:
    def __init__(self, in_ch, out_ch, k, stride=1, pad=0, name="conv"):
        self.name = name
        scale = np.sqrt(2.0 / (in_ch * k * k))
        self.W = np.random.randn(out_ch, in_ch, k, k).astype(np.float64) * scale
        self.b = np.zeros(out_ch, dtype=np.float64)
        self.k, self.stride, self.pad = k, stride, pad
        self.cache = None

    def forward(self, x):
        n, c, h, w = x.shape
        cols, out_h, out_w = _im2col(x, self.k, self.k, self.stride, self.pad)
        W_col = self.W.reshape(self.W.shape[0], -1).T  # (c*k*k, out_ch)
        out = cols @ W_col + self.b
        out = out.reshape(n, out_h, out_w, -1).transpose(0, 3, 1, 2)
        self.cache = (x.shape, cols)
        return out

    def backward(self, dout):
        x_shape, cols = self.cache
        n, out_ch, out_h, out_w = dout.shape
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, out_ch)

        self.dW = (dout_flat.T @ cols).reshape(self.W.shape)
        self.db = dout_flat.sum(axis=0)

        W_col = self.W.reshape(self.W.shape[0], -1)
        dcols = dout_flat @ W_col
        dx = _col2im(dcols, x_shape, self.k, self.k, self.stride, self.pad)
        return dx

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class MaxPool2D:
    def __init__(self, size=2, stride=2):
        self.size, self.stride = size, stride

    def forward(self, x):
        n, c, h, w = x.shape
        s, st = self.size, self.stride
        out_h, out_w = h // st, w // st
        x_r = x[:, :, : out_h * st, : out_w * st]
        x_r = x_r.reshape(n, c, out_h, st, out_w, st)
        out = x_r.max(axis=(3, 5))
        # build argmax mask for backward
        self.cache = (x.shape, x_r, out)
        return out

    def backward(self, dout):
        x_shape, x_r, out = self.cache
        n, c, out_h, st1, out_w, st2 = x_r.shape
        mask = (x_r == out[:, :, :, None, :, None])
        # avoid double-routing gradient when duplicate max values exist
        counts = mask.sum(axis=(3, 5), keepdims=True)
        counts[counts == 0] = 1
        dout_exp = dout[:, :, :, None, :, None] / counts
        dx_r = mask * dout_exp
        dx = dx_r.reshape(x_shape[0], x_shape[1],
                           x_shape[2] // self.stride * self.stride,
                           x_shape[3] // self.stride * self.stride)
        full = np.zeros(x_shape, dtype=dout.dtype)
        full[:, :, : dx.shape[2], : dx.shape[3]] = dx
        return full


class Flatten:
    def forward(self, x):
        self.shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self.shape)


class Dense:
    def __init__(self, in_dim, out_dim, name="dense"):
        self.name = name
        scale = np.sqrt(2.0 / in_dim)
        self.W = np.random.randn(in_dim, out_dim).astype(np.float64) * scale
        self.b = np.zeros(out_dim, dtype=np.float64)

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(x):
    z = x - x.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class Adam:
    """Standard Adam optimizer operating over a flat list of (param, grad) pairs."""

    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m, self.v, self.t = {}, {}, 0

    def step(self, param_grad_pairs):
        self.t += 1
        for i, (p, g) in enumerate(param_grad_pairs):
            key = id(p)
            if key not in self.m:
                self.m[key] = np.zeros_like(p)
                self.v[key] = np.zeros_like(p)
            self.m[key] = self.b1 * self.m[key] + (1 - self.b1) * g
            self.v[key] = self.b2 * self.v[key] + (1 - self.b2) * (g * g)
            m_hat = self.m[key] / (1 - self.b1 ** self.t)
            v_hat = self.v[key] / (1 - self.b2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
