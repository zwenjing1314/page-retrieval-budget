"""Local fixed-capacity adaptation of MAGIC, Yuan et al., arXiv:2609.21018.

Implements Eqs. 9, 11-13 with the unprojected intermediate barycenter
convention of xandery-geek/MAGIC at 95f5b241b2b80ff5ccaaf0e78db5e84ab1b0108b.
"""
import torch
from torch.nn.functional import normalize


def farthest(x, count):
    if not 1 <= count <= len(x):
        raise ValueError("Invalid capacity")
    affinity = x @ x.T
    similarity = x @ normalize(x.sum(0), dim=0)
    indices = []
    for i in range(count):
        j = similarity.argmin().reshape(1)
        indices.append(j)
        row = affinity.index_select(0, j).squeeze(0)
        similarity = row if i == 0 else torch.maximum(similarity, row)
    return torch.cat(indices)


def prior_tokens(groups, limit=1000):
    if not groups or any(not len(g) or len(g) > limit//len(groups) for g in groups):
        raise ValueError("Prior requires visual dictionary subsampling")
    return normalize(torch.cat(groups).float(), dim=1)


class TransportPool:
    def __init__(self, count, prior, eps=.05, temperature=.05, outer=5, inner=5, damping=.982):
        self.count, self.prior = count, prior
        self.eps, self.temperature = eps, temperature
        self.outer, self.inner, self.damping = outer, inner, damping
        self.stats = []

    def plan(self, logits, mass):
        source = mass.log()
        target = (mass.sum()/len(logits)).log()
        v = torch.zeros_like(source)
        for _ in range(self.inner):
            u = target - torch.logsumexp(logits + v, 1)
            v = source - torch.logsumexp(logits + u[:, None], 0)
        return (logits + u[:, None] + v).exp()

    def __call__(self, page):
        if page.ndim != 2 or not 1 <= self.count < len(page):
            raise ValueError("Expected a page and strictly smaller target count")
        x = normalize(page.float(), dim=1)
        if self.prior is None:
            weights = x.new_ones(len(x))
            mass = weights
        else:
            demand = ((self.prior @ x.T) / self.temperature).softmax(1).sum(0)
            weights = demand * (len(x)/(demand.sum()+1e-8))
            mass = weights + 1e-8
        seeds = farthest(x, self.count)
        centers = x[seeds]
        for i in range(self.outer+1):
            logits = (normalize(centers, dim=1) @ x.T) / self.eps
            plan = self.plan(logits, mass)
            row_mass = plan.sum(1)
            barycenters = (plan/(row_mass[:, None]+1e-8)) @ x
            if i < self.outer:
                centers = (1-self.damping)*centers + self.damping*barycenters
        labels = logits.argmax(0)
        sums = centers.new_zeros(centers.shape).index_add_(0, labels, weights[:, None]*x)
        totals = weights.new_zeros(self.count).index_add_(0, labels, weights)
        means = sums / totals.clamp_min(1e-8)[:, None]
        y = normalize(torch.where(totals[:, None] > 0, means, barycenters), dim=1)
        if not torch.isfinite(y).all() or (y.norm(dim=1) < .999).any():
            raise ValueError("Invalid representatives")
        self.stats.append(dict(empty=int((totals == 0).sum()),
                               source_max_abs=float((plan.sum(0)-mass).abs().max()),
                               target_mean_rel=float((row_mass/row_mass.mean()-1).abs().mean())))
        return y
