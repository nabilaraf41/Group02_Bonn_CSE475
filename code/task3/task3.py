"""CSE475 Task 3: improved GCN, ablations, CV, significance. Choices use the 400 train+validation segments only."""
import sys, json, warnings; warnings.filterwarnings('ignore')
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from scipy import signal
from scipy.stats import wilcoxon, binomtest
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'code/task2')); import task2 as t2
OUT = ROOT/'outputs/task3'; OUT.mkdir(parents=True, exist_ok=True)
BANDS = [f'log_psd_{a}_{a+2}Hz' for a in range(0, 40, 2)]
LOGGED = ('std', 'rms', 'peak_to_peak', 'mean_line_length')


# ======================================================================
# TASK 3 FEATURES (41 per window): 19 Task 1 features (4 logged) + 2 Hjorth + 20 band powers
# ======================================================================
def rich(x, fs, feats):
    """41 features: the 19 of Task 1 (4 heavy-tailed ones logged), 2 Hjorth, 20 log band powers (2 Hz steps)."""
    v = feats(x, fs); d1, d2 = np.diff(x), np.diff(x, n=2); mob = d1.std()/x.std()
    f, p = signal.welch(x, fs, nperseg=min(256, len(x)))
    return {**{('log_'+k if k in LOGGED else k): (np.log(a+1e-6) if k in LOGGED else a) for k, a in v.items()},
            'log_mobility': np.log(mob), 'log_complexity': np.log(d2.std()/d1.std()/mob),
            **{n: np.log(p[(f >= a) & (f < a+2)].sum()+1e-6) for n, a in zip(BANDS, range(0, 40, 2))}}


# ======================================================================
# LOAD DATA and build the 41-feature window tensor N: shape (500 segments, 8 windows, 41)
# ======================================================================
def load():
    X, y, split, paths, fs, feats = t2.load(ROOT)
    W = [[rich(w, fs, feats) for w in np.array_split(x, t2.N_NODES)] for x in X]
    names = list(W[0][0]); N = np.array([[[w[n] for n in names] for w in s] for s in W])
    S = t2.segment_features(X, fs, feats).to_numpy()
    return dict(X=X, y=y, split=split, paths=paths, N=N, N_old=t2.node_features(X, fs, feats), S=S, names=names,
                flat=np.concatenate([N.mean(1), N.std(1), N.max(1)], 1))


# ======================================================================
# FINAL MODEL (the GCN): 2 graph layers -> mean+max readout -> linear layer -> 5 classes
# ======================================================================
class GNN(nn.Module):
    """kind: gcn | sage | gat. Two message-passing layers, mean+max readout over the 8 windows."""
    def __init__(s, d, h=64, p=.3, layers=2, kind='gcn'):
        super().__init__(); s.kind = kind; dims = [d]+[h]*layers
        s.w = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:]))
        s.n = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:])) if kind == 'sage' else None
        s.a = nn.ModuleList(nn.Linear(2*h, 1) for _ in range(layers)) if kind == 'gat' else None
        s.b = nn.ModuleList(nn.BatchNorm1d(h) for _ in range(layers)); s.dr = nn.Dropout(p); s.head = nn.Linear(2*h, 5)
    def forward(s, A, x, emb=False):
        for i, w in enumerate(s.w):
            h = w(x)
            if s.kind == 'sage':
                M = (A > 0).float()*(1-torch.eye(A.shape[1])); h = h + (M/M.sum(-1, keepdim=True).clamp(min=1)) @ s.n[i](x)
            elif s.kind == 'gat':
                q = h.unsqueeze(2).expand(-1, -1, A.shape[1], -1)
                e = Fn.leaky_relu(s.a[i](torch.cat([q, q.transpose(1, 2)], -1)).squeeze(-1), .2).masked_fill(A == 0, -1e9)
                h = torch.softmax(e, -1) @ h
            else: h = A @ h
            x = s.dr(torch.relu(s.b[i](h.flatten(0, 1)).view(h.shape)))
        return s.head(torch.cat([x.mean(1), x.amax(1)], 1))


# ======================================================================
# GRAPH: similarity edges (k=3) between the 8 windows of ONE segment
# ======================================================================
def graph(Z, mode, k=3): return np.tile(np.eye(Z.shape[1]), (len(Z), 1, 1)) if mode == 'none' else t2.build_graphs(Z, mode, k)[0]


# ======================================================================
# TRAINING: where the GCN is trained (AdamW, cosine LR, 150 epochs, 3 seeds averaged)
# ======================================================================
def fit_gnn(N, y, tr, mode='similarity', seeds=(0, 1, 2), epochs=150, k=3, smooth=.05, **kw):
    """Returns predict(N_any) -> class probabilities. Scaler and weights are fitted on tr only."""
    sc = StandardScaler().fit(N[tr].reshape(-1, N.shape[-1])); nets = []
    def prep(M):
        Z = sc.transform(M.reshape(-1, M.shape[-1])).reshape(M.shape); return torch.tensor(graph(Z, mode, k)).float(), torch.tensor(Z).float()
    A, Z = prep(N[tr]); Y = torch.tensor(y[tr])
    for s in seeds:
        torch.manual_seed(s); net = GNN(Z.shape[-1], **kw); o = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, epochs)
        for _ in range(epochs):
            net.train()
            for i in torch.randperm(len(Y)).split(32):
                if len(i) < 2: continue
                o.zero_grad(); Fn.cross_entropy(net(A[i], Z[i]), Y[i], label_smoothing=smooth).backward(); o.step()
            sch.step()
        nets.append(net.eval())
    def predict(M):
        a, z = prep(M)
        with torch.no_grad(): return np.mean([torch.softmax(n(a, z), 1).numpy() for n in nets], 0)
    predict.nets, predict.scaler, predict.prep = nets, sc, prep
    return predict


# ======================================================================
# BASELINES for fair comparison: Random Forest and SVM with the same new features
# ======================================================================
def rf(F, y, tr): return RandomForestClassifier(500, random_state=475, n_jobs=-1).fit(F[tr], y[tr]).predict_proba
def svm(F, y, tr): return make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0)).fit(F[tr], y[tr]).predict_proba


# ======================================================================
# ALL MODELS compared in cross-validation
# ======================================================================
def models(D):
    y = D['y']; g = lambda N, **kw: (lambda tr, te: fit_gnn(N, y, tr, **kw)(N[te]))
    c = lambda fit, F: (lambda tr, te: fit(F, y, tr)(F[te]))
    return {'RF, Task 2 features': c(rf, D['S']), 'RF, new features': c(rf, D['flat']), 'SVM, new features': c(svm, D['flat']),
            'No graph (same network)': g(D['N'], mode='none'), 'GCN temporal': g(D['N'], mode='temporal'),
            'GCN similarity (locked)': g(D['N']), 'GCN union': g(D['N'], mode='union')}


# ======================================================================
# ABLATION: change one thing at a time to see what helps
# ======================================================================
def ablations(D):
    N, y = D['N'], D['y']; g = lambda M=N, **kw: (lambda tr, te: fit_gnn(M, y, tr, **kw)(M[te]))
    psd = [i for i, n in enumerate(D['names']) if n.startswith('log_psd')]; red = [i for i, n in enumerate(D['names']) if n in ('log_std', 'log_peak_to_peak')]
    drop = lambda ix: np.delete(N, ix, 2)
    return {'Locked model': g(), 'Task 2 features only': g(D['N_old']), 'Without 20 band powers': g(drop(psd)), 'Without redundant std, peak-to-peak': g(drop(red)),
            '1 layer': g(layers=1), '3 layers': g(layers=3), 'Hidden 32': g(h=32), 'Hidden 128': g(h=128), 'No dropout': g(p=0.), 'k=1': g(k=1), 'k=5': g(k=5),
            'No label smoothing': g(smooth=0.), 'Single seed': g(seeds=(0,)), 'GraphSAGE': g(kind='sage'), 'GAT': g(kind='gat')}


# ======================================================================
# 5-FOLD CROSS-VALIDATION on the 400 train+validation segments ONLY (test excluded here)
# ======================================================================
def cv(fs_, D, seeds):
    dev = np.where(D['split'] != 'test')[0]; y = D['y']; rows = []
    for s in seeds:
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=s).split(dev, y[dev])):
            for n, f in fs_.items():
                p = f(dev[a], dev[b]).argmax(1)
                rows.append(dict(model=n, fold_seed=s, fold=k, f1_macro=f1_score(y[dev[b]], p, average='macro'), accuracy=(p == y[dev[b]]).mean()))
            print('cv', s, k, flush=True)
    return pd.DataFrame(rows)


# ======================================================================
# SIGNIFICANCE TEST on the test set: McNemar (two models, same 100 segments)
# ======================================================================
def mcnemar(y, a, b):
    x, z = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    return dict(only_first_correct=x, only_second_correct=z, p_exact=float(binomtest(x, x+z).pvalue) if x+z else 1.)


# ======================================================================
# FINAL TEST: train on 400, score the 100 hidden test segments ONCE
# ======================================================================
def final_test(D):
    """Locked protocol: train on 400, score the 100 test segments. Reuses the saved scores instead of scoring again."""
    f, te, tr = OUT/'test_results.csv', np.where(D['split'] == 'test')[0], np.where(D['split'] != 'test')[0]; y = D['y']
    if not f.exists():
        P = {n: models(D)[n](tr, te) for n in ['RF, Task 2 features', 'RF, new features', 'SVM, new features', 'GCN similarity (locked)']}
        pd.DataFrame([t2.evaluate(y[te], p, n) for n, p in P.items()]).to_csv(f, index=False)
        np.savez(OUT/'test_probas.npz', y=y[te], paths=D['paths'][te].astype(str), **P)
        g = P['GCN similarity (locked)'].argmax(1)
        json.dump({n: mcnemar(y[te], g, p.argmax(1)) for n, p in P.items() if n[0] != 'G'}, open(OUT/'mcnemar_test.json', 'w'), indent=1)
    return pd.read_csv(f), np.load(OUT/'test_probas.npz'), json.load(open(OUT/'mcnemar_test.json'))


# ======================================================================
# SIGNIFICANCE TEST across CV folds: Wilcoxon signed-rank
# ======================================================================
def wilcoxon_table(c, ref='GCN similarity (locked)'):
    """Wilcoxon signed-rank on the 5 paired folds of each CV repeat. Two-sided p cannot go below 0.0625 with 5 folds."""
    w = c.pivot_table(index=['fold_seed', 'fold'], columns='model', values='f1_macro'); rows = []
    for m in w.columns.drop(ref):
        for s in sorted(c.fold_seed.unique()):
            x = (w[ref]-w[m]).loc[s]
            t = wilcoxon(x) if (x != 0).any() else None
            rows.append(dict(compared_with=m, fold_seed=s, mean_gain=x.mean(), folds_won=int((x > 0).sum()), W=t.statistic if t else np.nan,
                             p_two_sided=t.pvalue if t else 1., p_one_sided=wilcoxon(x, alternative='greater').pvalue if t else 1.))
    return pd.DataFrame(rows)


# ======================================================================
# SAVE THE FINAL MODEL -> models/Group02_Bonn_best.pth and label_map.json
# ======================================================================
def save_model(pred, D):
    (ROOT/'models').mkdir(exist_ok=True)
    torch.save(dict(state_dicts=[n.state_dict() for n in pred.nets], mean=pred.scaler.mean_.tolist(), scale=pred.scaler.scale_.tolist(),
                    features=D['names'], graph='similarity', k=3), ROOT/'models/Group02_Bonn_best.pth')
    json.dump({str(i): c for i, c in enumerate(t2.CLASSES)}, open(ROOT/'models/label_map.json', 'w'))


# ======================================================================
# EXPLAINABILITY: SHAP, LIME and window occlusion for one segment
# ======================================================================
def explain(D, pred, i, seed=0):
    """SHAP, LIME and window occlusion for segment i, all for the class the model predicted."""
    import shap; from lime.lime_tabular import LimeTabularExplainer
    tr = np.where(D['split'] != 'test')[0]; N = D['N']; c = int(pred(N[[i]])[0].argmax()); rng = np.random.default_rng(seed)
    bg = N[np.concatenate([rng.choice(tr[D['y'][tr] == k], 4, replace=False) for k in range(5)])]  # 20 training segments, 4 per class
    def masked(M):  # a 0 replaces that feature (in all 8 windows) by its value in each background segment
        X = np.where(np.asarray(M)[:, None, None, :] > .5, N[i][None, None], bg[None])
        return pred(X.reshape(-1, *N.shape[1:]))[:, c].reshape(len(M), -1).mean(1)
    f = N.shape[-1]; sv = np.ravel(shap.KernelExplainer(masked, np.zeros((1, f))).shap_values(np.ones((1, f)), nsamples=1500, silent=True, l1_reg=0))
    names = [f'{n} w{w+1}' for w in range(N.shape[1]) for n in D['names']]
    L = LimeTabularExplainer(N[tr].reshape(len(tr), -1), feature_names=names, class_names=t2.CLASSES, discretize_continuous=False, random_state=seed)
    e = L.explain_instance(N[i].ravel(), lambda Z: pred(Z.reshape(-1, *N.shape[1:])), labels=(c,), num_features=328, num_samples=4000).as_map()[c]
    lime = np.zeros(N[i].size); lime[[a for a, _ in e]] = [b for _, b in e]
    T = N[tr].reshape(len(tr), -1); lime *= (N[i].ravel()-T.mean(0))/T.std(0)  # LIME gives slopes per std; slope x value = contribution
    occ = [pred(N[[i]])[0, c] - pred(np.where(np.arange(8)[None, None, :, None] == w, bg[None], N[i][None, None]).reshape(-1, *N.shape[1:]))[:, c].mean() for w in range(8)]
    return dict(predicted=c, shap=pd.Series(sv, D['names']), lime=pd.Series(lime.reshape(8, -1).sum(0), D['names']), occlusion=np.array(occ),
                base=float(masked(np.zeros((1, f)))[0]), prob=float(pred(N[[i]])[0, c]))

if __name__ == '__main__':
    D = load(); step = sys.argv[1]
    if step == 'test': print(final_test(D)[0].round(3).to_string())
    elif step == 'cv': cv(models(D), D, (2, 3, 4)).to_csv(OUT/'cv_confirmation.csv', index=False)
    elif step == 'ablation': cv(ablations(D), D, (1,)).to_csv(OUT/'ablation.csv', index=False)
    elif step == 'check':  # self-check
        A = torch.tensor(graph(D['N'][:3], 'similarity')).float(); x = torch.tensor(D['N'][:3]).float()
        assert D['N'].shape == (500, 8, 41) and np.isfinite(D['N']).all()
        for kind in ('gcn', 'sage', 'gat'): assert GNN(41, kind=kind)(A, x).shape == (3, 5)
        m = mcnemar(np.array([1, 1, 1]), np.array([1, 1, 0]), np.array([0, 1, 1])); assert m['only_first_correct'] == m['only_second_correct'] == 1
        print('task3 self-check ok')
