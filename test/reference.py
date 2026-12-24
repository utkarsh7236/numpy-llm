"""The formulas of transformer.tex as plain loops over Python numbers.

Nothing here comes from transformer.py, so a mistake has to be made twice to go unnoticed.
When the math is changed on purpose, change it here and in transformer.tex as well.
"""

import math


def softmax(scores):
    total = sum(math.exp(s) for s in scores)
    return [math.exp(s) / total for s in scores]


def matmul(X, W):
    return [[sum(x * W[k][j] for k, x in enumerate(row)) for j in range(len(W[0]))] for row in X]


def layer_norm(Y, gamma, beta, eps):
    out = []
    for row in Y:
        mean = sum(row) / len(row)
        variance = sum((y - mean)**2 for y in row) / len(row)
        out.append([g * (y - mean) / math.sqrt(variance + eps) + b
                    for y, g, b in zip(row, gamma, beta)])
    return out


def attention(Y, W_q, W_k, W_v, W_o, H):
    """Row i averages the values of rows j <= i, separately in H blocks of d/H columns."""
    Q, K, V = matmul(Y, W_q), matmul(Y, W_k), matmul(Y, W_v)
    width = len(Q[0]) // H
    U = []
    for i in range(len(Y)):
        heads = []
        for a in range(H):
            block = range(a * width, (a + 1) * width)
            weights = softmax([sum(Q[i][c] * K[j][c] for c in block) / math.sqrt(width)
                               for j in range(i + 1)])
            heads += [sum(w * V[j][c] for j, w in enumerate(weights)) for c in block]
        U.append(heads)
    return matmul(U, W_o)


def gelu(r):
    return r * (1 + math.tanh(math.sqrt(2 / math.pi) * (r + 0.044715 * r**3))) / 2


def mlp(Y, W_up, W_down):
    return matmul([[gelu(r) for r in row] for row in matmul(Y, W_up)], W_down)


def forward(tokens, p, layers, H, eps):
    """Scores for the next character at every position of one sequence."""
    p = {name: w.tolist() for name, w in p.items()}
    Y = [[e + x for e, x in zip(p['E'][c], p['P'][i])] for i, c in enumerate(tokens)]
    for n, (kind, i) in enumerate(layers, 1):
        normed = layer_norm(Y, p[f'gamma{n}'], p[f'beta{n}'], eps)
        if kind == 'attention':
            out = attention(normed, *(p[f'W_{name}{i}'] for name in 'qkvo'), H)
        else:
            out = mlp(normed, p[f'W_up{i}'], p[f'W_down{i}'])
        Y = [[y + o for y, o in zip(*rows)] for rows in zip(Y, out)]
    n = len(layers) + 1
    return matmul(layer_norm(Y, p[f'gamma{n}'], p[f'beta{n}'], eps), p['W_out'])


def loss(L, y):
    """Mean of -log p(y) over every position of every sequence."""
    terms = [math.log(sum(math.exp(s) for s in scores)) - scores[c]
             for rows, targets in zip(L, y) for scores, c in zip(rows, targets)]
    return sum(terms) / len(terms)


def learning_rate(t, eta, t_w, t_max, floor):
    """A linear rise over t_w steps, then half a cosine down to floor * eta at t_max."""
    cosine = floor + (1 - floor) / 2 * (1 + math.cos(math.pi * (t - t_w) / (t_max - t_w)))
    return eta * min(t / t_w, cosine)


def adam(theta, gradients, rates):
    """One number after a step with each gradient and learning rate, from m = v = 0."""
    m = v = 0
    for t, (g, eta) in enumerate(zip(gradients, rates), 1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        theta -= eta * (m / (1 - 0.9**t)) / (math.sqrt(v / (1 - 0.999**t)) + 1e-8)
    return theta
