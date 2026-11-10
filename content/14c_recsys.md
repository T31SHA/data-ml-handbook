# Recommender Systems in Depth

tagline: Matrix factorisation, implicit feedback, two-tower retrieval, ranking metrics and the production funnel.

## The production funnel

1. **Candidate generation** (millions to hundreds): two-tower embeddings with approximate nearest neighbour search, co-visitation, popularity.
2. **Ranking** (hundreds to tens): a feature-rich model (GBM or deep network) predicting engagement.
3. **Re-ranking**: diversity, freshness, business rules, fairness constraints.

## Matrix factorisation

Approximate the rating matrix by user and item factors, $\hat r_{ui}=\mathbf p_u^\top\mathbf q_i$, by minimising over observed pairs:

$$\min_{P,Q}\sum_{(u,i)\in\Omega}(r_{ui}-\mathbf p_u^\top\mathbf q_i)^2+\lambda\left(\lVert\mathbf p_u\rVert^2+\lVert\mathbf q_i\rVert^2\right).$$

!!! derivation "Derivation: the ALS update"
    With $Q$ fixed the problem is a ridge regression for each user: $\mathbf p_u=(Q_u^\top Q_u+\lambda I)^{-1}Q_u^\top\mathbf r_u$, where $Q_u$ holds the factors of items user $u$ rated. Alternating between users and items decreases the objective at every step, and each step parallelises across rows.

@@code code/n06_mf_als.py@@
@@out code/out/n06_mf_als.txt@@

## Implicit feedback

Clicks, plays and purchases are not ratings. A missing entry is not a negative: the user may never have seen the item. Two families of models handle this.

**Weighted matrix factorisation (implicit ALS).** Define a binary preference $p_{ui}=\mathbb 1[r_{ui}>0]$ and a confidence $c_{ui}=1+\alpha r_{ui}$, and fit over *all* user-item pairs, observed or not:

$$\min_{X,Y}\sum_{u,i}c_{ui}\left(p_{ui}-\mathbf x_u^\top\mathbf y_i\right)^2+\lambda\left(\sum_u\lVert\mathbf x_u\rVert^2+\sum_i\lVert\mathbf y_i\rVert^2\right).$$

!!! derivation "Derivation: the implicit ALS update in $O(n_u k^2+k^3)$"
    With $Y$ fixed, each user is a weighted ridge regression: $\mathbf x_u=(Y^\top C^u Y+\lambda I)^{-1}Y^\top C^u\mathbf p_u$, where $C^u=\operatorname{diag}(c_{u\cdot})$. The sum runs over every item, but $Y^\top C^u Y=Y^\top Y+Y^\top(C^u-I)Y$, and $C^u-I$ is non-zero only on the $n_u$ items the user touched. Compute $Y^\top Y$ once per sweep; each user then costs $O(n_u k^2)$ to build the matrix and $O(k^3)$ to solve. Likewise $Y^\top C^u\mathbf p_u=\sum_{i:\,p_{ui}=1}c_{ui}\mathbf y_i$.

**Bayesian personalised ranking (BPR).** Optimise the order directly. For an observed item $i$ and a sampled unobserved item $j$, with $\hat x_{uij}=\hat x_{ui}-\hat x_{uj}$:

$$\max_\Theta\sum_{(u,i,j)}\log\sigma(\hat x_{uij})-\lambda\lVert\Theta\rVert^2,\qquad \frac{\partial}{\partial\Theta}\log\sigma(\hat x_{uij})=\sigma(-\hat x_{uij})\,\frac{\partial\hat x_{uij}}{\partial\Theta}.$$

The gradient weight $\sigma(-\hat x_{uij})$ vanishes once a pair is ordered correctly, so uniform negative sampling wastes most updates late in training; sampling harder negatives (higher-scored or more popular items) keeps the signal alive.

The snippet below generates play counts driven by latent taste plus a long-tailed popularity term, holds out each user's most recent 20% of interactions, and compares a popularity baseline, implicit ALS at two confidence scales, and BPR.

@@code code/n14_implicit_mf.py@@
@@out code/out/n14_implicit_mf.txt@@

The popularity baseline recommends from only 7% of the catalogue. BPR with uniform negatives barely improves on it, in line with the vanishing-gradient point above. Implicit ALS with $\alpha=1$ beats both on recall and nDCG while recommending across most of the catalogue. With $\alpha=20$ the model trusts the raw counts, which here carry no taste signal beyond "played or not", and accuracy collapses. Tune $\alpha$ and $\lambda$ on a time-based validation split, and always report a popularity baseline next to any model.

!!! pitfall "Pitfall: random splits and leaked popularity"
    A random split lets the model see a user's later behaviour and the item's future popularity. Hold out by time (globally, or each user's latest interactions) and compute popularity features only from the training window.

## Two-tower retrieval

Encode users and items separately, $s(u,i)=f(u)^\top g(i)$, so that item embeddings can be pre-computed and indexed (HNSW, IVF-PQ) and retrieval becomes a nearest-neighbour lookup. The towers are usually trained with a softmax over a sample of items rather than the full catalogue. With in-batch negatives, the other positives in the same batch act as the negatives for each example:

$$\mathcal L=-\frac1B\sum_{b=1}^{B}\log\frac{\exp\left(s(u_b,i_b)-\log Q(i_b)\right)}{\sum_{c=1}^{B}\exp\left(s(u_b,i_c)-\log Q(i_c)\right)}.$$

!!! derivation "Why the $\log Q$ term is needed"
    Items enter a batch with probability $Q(i)$, roughly proportional to their popularity. Sampled softmax with proposal $Q$ is a consistent estimator of the full softmax only when each candidate's logit is corrected by $-\log Q(i)$. Without the correction the model learns $s(u,i)\approx\log p(i\mid u)-\log Q(i)+\text{const}$: popular items are pushed down by exactly the amount they are over-sampled. In streaming training, estimate $Q(i)$ from the average gap between an item's consecutive appearances.

The snippet trains item scores for four user segments with in-batch softmax, with and without the correction, and compares the learned ranking with the true one.

@@code code/n15_logq.py@@
@@out code/out/n15_logq.txt@@

Without the correction the 20 most popular items fall to an average rank of 109 out of 200, and only 35% of the true top-10 is recovered. With it, the learned scores track the true logits and the popular items return to where they belong. A mixed negative sampler (in-batch plus a few uniformly sampled items) further reduces the bias for tail items that rarely appear in a batch.

## Cold start

| Situation | Approach |
|---|---|
| New item, no interactions | content tower (text, image, category embeddings) so $g(i)$ exists from day one |
| New user, no history | popularity within context (location, device, time), onboarding choices, session-based models |
| Sparse long tail | share parameters across items through content features; add an exploration budget |

!!! rule "Rule of thumb"
    A recommender only learns about items it shows. Reserve a small share of traffic for exploration (randomised or bandit slots) and log the propensity of each impression, so later models can be trained and evaluated with inverse-propensity weighting.

## Ranking metrics

$$\text{DCG@}k=\sum_{j=1}^{k}\frac{2^{rel_j}-1}{\log_2(j+1)},\qquad \text{nDCG@}k=\frac{\text{DCG@}k}{\text{IDCG@}k}.$$

| Metric | Measures | Note |
|---|---|---|
| Recall@k | share of relevant items retrieved | candidate-stage metric |
| nDCG@k | graded relevance with position discount | ranking-stage metric |
| MAP | precision averaged over relevant positions | binary relevance |
| Coverage, diversity | catalogue breadth | guards against filter bubbles |

!!! rule "Rule of thumb"
    Offline metrics rank candidate models; only an online experiment measures impact. Split evaluation data by time, never randomly, to avoid training on the future.

## Cheat card: Recommender systems

- Funnel: retrieval, ranking, re-ranking.
- ALS for explicit ratings; implicit ALS (confidence $1+\alpha r$) or BPR for implicit data; tune $\alpha$.
- Two-tower + ANN for retrieval; subtract $\log Q(i)$ from in-batch logits.
- Always report a popularity baseline and catalogue coverage.
- Recall@k for retrieval, nDCG@k for ranking, plus coverage.
- Time-based splits; cold start via content features, context popularity and exploration traffic.
