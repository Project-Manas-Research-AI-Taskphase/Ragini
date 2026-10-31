import numpy as np

def forward(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))

    H_out = (H + 2 * pad - KH) // stride + 1
    W_out = (W + 2 * pad - KW) // stride + 1
    out = np.zeros((N, F, H_out, W_out))

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    h0 = i * stride
                    w0 = j * stride
                    patch = x_pad[n, :, h0:h0 + KH, w0:w0 + KW]
                    out[n, f, i, j] = np.sum(patch * w[f]) + b[f]

    cache = (x, w, b, stride, pad)
    return out, cache

def maxpool_forward(x, pool=2, stride=2):
    N, C, H, W = x.shape
    H_out = (H - pool) // stride + 1
    W_out = (W - pool) // stride + 1
    out = np.zeros((N, C, H_out, W_out))
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h0, w0 = i * stride, j * stride
                    out[n, c, i, j] = x[n, c, h0:h0+pool, w0:w0+pool].max()
    return out, (x, pool, stride)

def maxpool_backward(dout, cache):
    x, pool, stride = cache
    N, C, H_out, W_out = dout.shape
    dx = np.zeros_like(x)
    for n in range(N):
        for c in range(C):
            for i in range(H_out):
                for j in range(W_out):
                    h0, w0 = i * stride, j * stride
                    window = x[n, c, h0:h0+pool, w0:w0+pool]
                    r, s = np.unravel_index(np.argmax(window), window.shape)
                    dx[n, c, h0 + r, w0 + s] += dout[n, c, i, j]
    return dx

def backward(dout, cache):
    x, w, b, stride, pad = cache
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    _, _, H_out, W_out = dout.shape

    x_pad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    dx_pad = np.zeros_like(x_pad)
    dw = np.zeros_like(w)
    db = dout.sum(axis=(0, 2, 3)) 

    for n in range(N):
        for f in range(F):
            for i in range(H_out):
                for j in range(W_out):
                    h0, w0 = i * stride, j * stride
                    g = dout[n, f, i, j]
                    dw[f] += x_pad[n, :, h0:h0+KH, w0:w0+KW] * g
                    dx_pad[n, :, h0:h0+KH, w0:w0+KW] += w[f] * g

    dx = dx_pad[:, :, pad:pad + H, pad:pad + W]
    return dx, dw, db

def forward_fast(x, w, b, stride=1, pad=0):
    N, C, H, W = x.shape
    F, _, KH, KW = w.shape
    x_pad = np.pad(x, ((0,0),(0,0),(pad,pad),(pad,pad)))
    H_out = (H + 2*pad - KH)//stride + 1
    W_out = (W + 2*pad - KW)//stride + 1

    cols = np.zeros((N, C, KH, KW, H_out, W_out))
    for kh in range(KH):
        for kw in range(KW):
            cols[:, :, kh, kw] = x_pad[:, :, kh:kh+stride*H_out:stride, kw:kw+stride*W_out:stride]
    cols = cols.transpose(0,4,5,1,2,3).reshape(N*H_out*W_out, -1)

    out = cols @ w.reshape(F, -1).T + b
    out = out.reshape(N, H_out, W_out, F).transpose(0,3,1,2)
    return out, (x.shape, w, cols, stride, pad, H_out, W_out)

def backward_fast(dout, cache):
    (N, C, H, W), w, cols, stride, pad, H_out, W_out = cache
    F, _, KH, KW = w.shape
    dflat = dout.transpose(0,2,3,1).reshape(-1, F)

    db = dflat.sum(axis=0)
    dw = (cols.T @ dflat).T.reshape(w.shape)
    dcols = (dflat @ w.reshape(F, -1))
    dcols = dcols.reshape(N, H_out, W_out, C, KH, KW).transpose(0,3,4,5,1,2)

    dx_pad = np.zeros((N, C, H+2*pad, W+2*pad))
    for kh in range(KH):
        for kw in range(KW):
            dx_pad[:, :, kh:kh+stride*H_out:stride,
                         kw:kw+stride*W_out:stride] += dcols[:, :, kh, kw]
    return dx_pad[:, :, pad:pad+H, pad:pad+W], dw, db

def maxpool_fast_forward(x, pool=2):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H//pool, pool, W//pool, pool)
    out = xr.max(axis=(3, 5))
    return out, (xr, out, pool)

def maxpool_fast_backward(dout, cache):
    xr, out, pool = cache
    N, C, Hp, _, Wp, _ = xr.shape
    mask = (xr == out[:, :, :, None, :, None])
    mask = mask / mask.sum(axis=(3, 5), keepdims=True)
    dxr = mask * dout[:, :, :, None, :, None]
    return dxr.reshape(N, C, Hp*pool, Wp*pool)

def grad_check(f_forward, params, dparams, R, eps=1e-6):
    for name in params:
        p, dp = params[name], dparams[name]
        num = np.zeros_like(p)
        it = np.nditer(p, flags=['multi_index'])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + eps; lp = np.sum(f_forward() * R)
            p[idx] = old - eps; lm = np.sum(f_forward() * R)
            p[idx] = old
            num[idx] = (lp - lm) / (2 * eps)
        rel = np.max(np.abs(num - dp) / (np.abs(num) + np.abs(dp) + 1e-12))
        print(f"{name}: max relative error = {rel:.3e}")

def run_gradient_checks():
    np.random.seed(0)
    x = np.random.randn(2, 3, 6, 6)
    w = np.random.randn(4, 3, 3, 3)
    b = np.random.randn(4)
    out, cache = forward(x, w, b, stride=2, pad=1)
    R = np.random.randn(*out.shape)
    dx, dw, db = backward(R, cache)
    print("conv:")
    grad_check(lambda: forward(x, w, b, 2, 1)[0], {'x': x, 'w': w, 'b': b}, {'x': dx, 'w': dw, 'b': db}, R)

    xp = np.random.randn(2, 3, 6, 6)
    po, pc = maxpool_forward(xp)
    Rp = np.random.randn(*po.shape)
    dxp = maxpool_backward(Rp, pc)
    print("maxpool:")
    grad_check(lambda: maxpool_forward(xp)[0], {'x': xp}, {'x': dxp}, Rp)

    xr = np.random.randn(3, 4)
    o, c = relu_forward(xr)
    Rr = np.random.randn(*o.shape)
    print("relu:")
    grad_check(lambda: relu_forward(xr)[0], {'x': xr}, {'x': relu_backward(Rr, c)}, Rr)

    xf = np.random.randn(4, 5); wf = np.random.randn(5, 3); bf = np.random.randn(3)
    of, cf = fc_forward(xf, wf, bf)
    Rf = np.random.randn(*of.shape)
    dxf, dwf, dbf = fc_backward(Rf, cf)
    print("fc:")
    grad_check(lambda: fc_forward(xf, wf, bf)[0], {'x': xf, 'w': wf, 'b': bf}, {'x': dxf, 'w': dwf, 'b': dbf}, Rf)

    x2 = np.random.randn(2, 3, 7, 7); w2 = np.random.randn(4, 3, 3, 3); b2 = np.random.randn(4)
    o1, c1 = forward(x2, w2, b2, 2, 1)
    o2, c2 = forward_fast(x2, w2, b2, 2, 1)
    R2 = np.random.randn(*o1.shape)
    d1 = backward(R2, c1); d2 = backward_fast(R2, c2)
    print("fast vs loop conv, max differences:", np.abs(o1 - o2).max(), [np.abs(a - c_).max() for a, c_ in zip(d1, d2)])

    xq = np.random.randn(2, 3, 6, 6)
    a, ca = maxpool_forward(xq)
    a_fast, cb = maxpool_fast_forward(xq)
    Rq = np.random.randn(*a.shape)
    print("fast vs loop pool, max differences:",
          np.abs(a - a_fast).max(),
          np.abs(maxpool_backward(Rq, ca) - maxpool_fast_backward(Rq, cb)).max())

    s = 0.01 * np.random.randn(100, 10); y = np.random.randint(0, 10, 100)
    print("softmax loss on random scores (expect ~2.303):", softmax_loss(s, y)[0])

def relu_forward(x):
    out=np.maximum(0, x)
    cache=x
    return out, cache

def relu_backward(dout, cache):
    x = cache
    dx = dout*(x > 0)
    return dx

from torchvision import datasets
tr = datasets.MNIST('data', train=True, download=True)
te = datasets.MNIST('data', train=False, download=True)
X_train = tr.data.numpy().astype(np.float64)[:, None, :, :] / 255.0
y_train = tr.targets.numpy()
X_test  = te.data.numpy().astype(np.float64)[:, None, :, :] / 255.0
y_test  = te.targets.numpy()

def fc_forward(x, w, b):
    out = x @ w + b
    cache = (x, w)
    return out, cache

def fc_backward(dout, cache):
    x, w = cache
    dx = dout @ w.T  
    dw = x.T @ dout 
    db = dout.sum(axis=0) 
    return dx, dw, db

def softmax_loss(scores, y):
    N = scores.shape[0]
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(N), y]).mean()
    dscores = probs.copy()
    dscores[np.arange(N), y] -= 1
    dscores = dscores / N
    return loss, dscores

def init_params(seed=0):
    rng = np.random.RandomState(seed)
    return {
        'w1': rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / (1 * 3 * 3)),
        'b1': np.zeros(8),
        'w2': rng.randn(1352, 10) * np.sqrt(2.0 / 1352),
        'b2': np.zeros(10),
    }

def model_forward(X, p):
    a1, c1 = forward_fast(X, p['w1'], p['b1'])
    a2, c2 = relu_forward(a1)
    a3, c3 = maxpool_fast_forward(a2)
    N = a3.shape[0]
    flat = a3.reshape(N, -1)
    scores, c4 = fc_forward(flat, p['w2'], p['b2'])
    return scores, (c1, c2, c3, c4, a3.shape)

def model_backward(dscores, cache):
    c1, c2, c3, c4, shape3 = cache
    dflat, dw2, db2 = fc_backward(dscores, c4)
    d3 = dflat.reshape(shape3)
    d2 = maxpool_fast_backward(d3, c3)
    d1 = relu_backward(d2, c2)
    dx, dw1, db1 = backward_fast(d1, c1)
    return {'w1': dw1, 'b1': db1, 'w2': dw2, 'b2': db2}

def accuracy(X, y, p, bs=500):
    correct = 0
    for i in range(0, len(X), bs):
        s, _ = model_forward(X[i:i+bs], p)
        correct += (s.argmax(axis=1) == y[i:i+bs]).sum()
    return correct / len(X)

p = init_params(seed=0)
lr, bs, epochs = 0.05, 64, 3
rng = np.random.RandomState(0)

for epoch in range(epochs):
    perm = rng.permutation(len(X_train))
    for k, i in enumerate(range(0, len(X_train), bs)):
        idx = perm[i:i+bs]
        scores, cache = model_forward(X_train[idx], p)
        loss, dscores = softmax_loss(scores, y_train[idx])
        grads = model_backward(dscores, cache)
        for name in p:
            p[name]-=lr*grads[name]
        if k % 200 == 0:
            print(epoch, k, round(loss, 3))
    print("epoch", epoch, "test acc", round(accuracy(X_test, y_test, p), 3))

import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 8, figsize=(12, 2))
for f in range(8):
    axes[f].imshow(p['w1'][f, 0], cmap='gray')
    axes[f].set_title(f"f{f}"); axes[f].axis('off')
plt.suptitle("Learned filters")
plt.savefig("filters.png")
plt.show()

img = X_test[:1]
a1, _ = forward_fast(img, p['w1'], p['b1'])
a2, _ = relu_forward(a1)
a3, _ = maxpool_fast_forward(a2)

fig, axes = plt.subplots(3, 8, figsize=(14, 5))
for f in range(8):
    axes[0, f].imshow(img[0, 0], cmap='gray') if f == 0 else axes[0, f].axis('off')
    axes[1, f].imshow(a2[0, f], cmap='gray'); axes[1, f].axis('off')
    axes[2, f].imshow(a3[0, f], cmap='gray'); axes[2, f].axis('off')
plt.savefig("feature_maps.png")
plt.show()

'''
Output
0 0 2.339
0 200 0.263
0 400 0.364
0 600 0.253
0 800 0.179
epoch 0 test acc 0.935
1 0 0.303
1 200 0.165
1 400 0.155
1 600 0.219
1 800 0.093
epoch 1 test acc 0.955
2 0 0.094
2 200 0.132
2 400 0.37
2 600 0.085
2 800 0.094
epoch 2 test acc 0.954
'''