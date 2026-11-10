import numpy as np
rng = np.random.default_rng(15)
G, I, B = 4, 200, 64                                  # user segments, items, batch size
s = rng.normal(0, 1, (G, I)) + 2.0 * np.log(rng.pareto(1.5, I) + 1)  # true logits: taste + popularity
p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
logQ = np.log(p.mean(0))                              # in-batch items follow the marginal

def train(correct, steps=4000, lr=0.5):
    th = np.zeros((G, I))
    for _ in range(steps):
        g = rng.integers(G, size=B)
        pos = np.array([rng.choice(I, p=p[k]) for k in g])
        logits = th[g][:, pos] - (logQ[pos] if correct else 0)  # B x B: every positive is a candidate
        logits -= logits.max(1, keepdims=True)
        sm = np.exp(logits); sm /= sm.sum(1, keepdims=True)
        grad = sm.copy(); grad[np.arange(B), np.arange(B)] -= 1
        for r in range(B):                            # d loss / d theta[g_r, pos_c]
            np.add.at(th[g[r]], pos, -lr * grad[r] / B)
    return th

def report(name, th):
    top = np.argsort(-s, 1)[:, :10]; got = np.argsort(-th, 1)[:, :10]
    rec = np.mean([len(set(top[k]) & set(got[k])) / 10 for k in range(G)])
    corr = np.mean([np.corrcoef(th[k], s[k])[0, 1] for k in range(G)])
    head = np.argsort(-logQ)[:20]
    rank = np.mean([np.mean(np.argsort(np.argsort(-th[k]))[head]) for k in range(G)])
    print(f"{name:15s} top-10 recall={rec:.2f}  corr(theta, true)={corr:.2f}  mean rank of 20 most popular={rank:.0f}")

print(f"true mean rank of the 20 most popular items: "
      f"{np.mean([np.mean(np.argsort(np.argsort(-s[k]))[np.argsort(-logQ)[:20]]) for k in range(G)]):.0f}")
report("no correction", train(False))
report("log-Q corrected", train(True))
