"""Honest graph-bonus test. New 'diff' layer: each window also sees how it DIFFERS from its graph neighbours
(mean of x_j - x_i), which pooling over windows cannot see. Selection on fold seed 1, confirmation on seeds 2-4.
Test set is not touched. Compared against the same network with no edges."""
import sys, numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, r'E:\Claude\Uni\Group02_Bonn_CSE475\code\task3'); import task3 as T
from scipy.stats import wilcoxon

class DiffGNN(T.GNN):
    def __init__(s, d, h=64, p=.3, layers=2, kind='diff'):
        super().__init__(d, h, p, layers, 'gcn'); dims = [d]+[h]*layers
        s.dl = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
    def forward(s, A, x, emb=False):
        M = (A > 0).float()*(1-torch.eye(A.shape[1])); M = M/M.sum(-1, keepdim=True).clamp(min=1)
        for i, w in enumerate(s.w):
            h = w(x) + s.dl[i](M @ x - x)          # own features + contrast with neighbours
            x = s.dr(torch.relu(s.b[i](h.flatten(0, 1)).view(h.shape)))
        return s.head(torch.cat([x.mean(1), x.amax(1)], 1))

T.GNN_orig = T.GNN
def fit_diff(N, y, tr, mode):
    T.GNN = DiffGNN
    try: return T.fit_gnn(N, y, tr, mode=mode)
    finally: T.GNN = T.GNN_orig

D = T.load(); N, y = D['N'], D['y']
fs = {'No graph (same network)': lambda tr, te: T.fit_gnn(N, y, tr, mode='none')(N[te]),
      'Diff GCN temporal': lambda tr, te: fit_diff(N, y, tr, 'temporal')(N[te]),
      'Diff GCN similarity': lambda tr, te: fit_diff(N, y, tr, 'similarity')(N[te]),
      'Diff GCN union': lambda tr, te: fit_diff(N, y, tr, 'union')(N[te])}
sel = T.cv(fs, D, [1]); print(sel.groupby('model').f1_macro.mean().sort_values(), flush=True)
best = sel[sel.model != 'No graph (same network)'].groupby('model').f1_macro.mean().idxmax(); print('SELECTED', best, flush=True)
conf = T.cv({k: fs[k] for k in ('No graph (same network)', best)}, D, [2, 3, 4])
out = r'E:\Claude\Uni\Task3_experiments\graph_bonus_'
sel.to_csv(out+'selection.csv', index=False); conf.to_csv(out+'confirmation.csv', index=False)
for s in (2, 3, 4):
    c = conf[conf.fold_seed == s].pivot(index='fold', columns='model', values='f1_macro')
    d = c[best]-c['No graph (same network)']
    print(s, 'gain', round(d.mean(), 4), 'won', (d > 0).sum(), 'p1', wilcoxon(c[best], c['No graph (same network)'], alternative='greater', zero_method='zsplit').pvalue)
print(conf.groupby('model')[['f1_macro', 'accuracy']].agg(['mean', 'std']))
