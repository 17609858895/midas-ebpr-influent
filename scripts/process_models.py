"""Country-blocked comparison of single-assay scores from paired community profiles."""
from pathlib import Path
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import json
import warnings
from dataclasses import dataclass
from functools import partial
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, AdaBoostClassifier)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
GUILD = ("Ca_Accumulibacter", "Tetrasphaera", "Dechloromonas")
PUBLISHED = GUILD + ("Azospira","Propionivibrio","Propioniciclava","Ca_Amarolinea","midas_g_399","midas_g_384","midas_g_945")
SEED = 2049
CONTRAST_MODES = {"PairedCountryContrast":"conservative", "CountryContrastMeanViews":"average_views",
                  "CountryContrastNoShrink":"no_shrink", "PooledContrast":"pooled"}


@dataclass
class Data:
    meta: pd.DataFrame
    counts: np.ndarray
    taxa: np.ndarray
    depth: int


def load_data(depth):
    frame = pd.read_csv(OUT / f"samples_{depth}.csv", keep_default_na=False)
    with np.load(OUT / f"genera_{depth}.npz") as data:
        counts = np.stack([data[r] for r in ("V13", "V4")])
        taxa = data["taxa"].copy()
    assert np.all(counts.sum(axis=2) == depth) and counts.shape[1] == len(frame)
    return Data(frame, counts, taxa, depth)


def mean_scale(train):
    mu = train.mean(axis=1, keepdims=True)
    sd = np.sqrt(((train - mu) ** 2).mean(axis=(0, 1)))
    return mu, np.maximum(sd, 0.012)


def selected_genera(data, train):
    observed = data.counts[:, train, :]
    mass = observed.mean(axis=(0, 1))
    eligible = ((observed > 0).mean(axis=1).min(axis=0) >= .08) & (data.taxa != "unclassified")
    selected = np.flatnonzero(eligible)
    return selected[np.argsort(-mass[selected], kind="stable")[:160]]


def features(data, train, test):
    selected = selected_genera(data, train)
    guild = np.flatnonzero(np.isin(data.taxa, GUILD))
    published = np.flatnonzero(np.isin(data.taxa, PUBLISHED))
    assert len(guild) == 3 and len(published) == len(PUBLISHED)
    # Country and process labels never enter feature extraction. Each new sample uses its own assay transform.
    rows = np.r_[train, test]
    all_counts = data.counts[:, rows, :]
    a = np.sqrt(all_counts[:, :, selected] / float(data.depth))
    markers = np.sqrt(all_counts[:, :, published] / float(data.depth))
    raw = np.sqrt(all_counts[:, :, guild].sum(axis=2, keepdims=True) / float(data.depth))
    mut, sd = mean_scale(a[:, :len(train)])
    muz, sdz = mean_scale(raw[:, :len(train)])
    mup, sdp = mean_scale(markers[:, :len(train)])
    a = (a - mut) / sd
    guild_z = (raw - muz) / sdz
    markers = (markers - mup) / sdp
    # An extra standardized sum, scaled by four, implements a prespecified weaker ridge penalty for this prior.
    mapping = dict(full=a, anchor=np.concatenate([a, 4 * guild_z], axis=2),
                   markers=markers, guild=guild_z, raw=raw)
    return {k: (np.ascontiguousarray(v[:, :len(train)]), np.ascontiguousarray(v[:, len(train):]))
            for k, v in mapping.items()}


def pairs(y, country, match=True):
    group = country if match else np.zeros(len(y), dtype=int)
    pos, neg, weight = [], [], []
    for c in np.unique(group):
        p = np.flatnonzero((group == c) & (y == 1))
        n = np.flatnonzero((group == c) & (y == 0))
        if len(p) and len(n):
            i = np.repeat(p, len(n))
            pos.extend(i); neg.extend(np.tile(n, len(p)))
            weight.extend(np.full(len(i), 1 / len(i)))
    weight = np.asarray(weight, dtype=float)
    return np.array(pos, dtype=int), np.array(neg, dtype=int), weight / weight.sum()


def concordance(margin):
    return (margin > 0).astype(float) + .5 * (margin == 0)


def by_country(y, country, score):
    rows = []
    for c in np.unique(country):
        mask = country == c
        y0, val = y[mask], score[:, mask]
        if np.unique(y0).size < 2:
            continue
        p, n = val[:, y0 == 1], val[:, y0 == 0]
        margin = p.min(axis=0)[:, None] - n.max(axis=0)[None, :]
        a = [concordance(p[i, :, None] - n[j, None, :]).mean() for i in range(2) for j in range(2)]
        rows.append(dict(country=c, pos=p.shape[1], neg=n.shape[1], robust=concordance(margin).mean(),
                         auc_v13=a[0], auc_v4=a[3], random_primer=np.mean(a)))
    return rows


def rank_loss(w, mid, diff, i, j, wt, lam, mode):
    """Score-gradient accumulation avoids explicitly constructing all feature differences."""
    n = len(mid)
    u, d = mid @ w, diff @ w
    base = u[i] - u[j]
    if mode == "averaged":
        value = 0.
        gu, gd = np.zeros(n), np.zeros(n)
        for a in (-1., 1.):
            for b in (-1., 1.):
                m = base + a * d[i] - b * d[j]
                value += .25 * (wt @ np.logaddexp(0., -m))
                h = -.25 * wt * expit(-m)
                vi, vj = np.bincount(i, h, minlength=n), np.bincount(j, h, minlength=n)
                gu += vi - vj
                gd += a * vi - b * vj
    else:
        # sqrt(d^2+eps^2) upper-bounds |d|. The exact minimum is used in every evaluation.
        q = 0. if mode == "center" else 1.
        radius = np.sqrt(d * d + 1e-4)
        m = base - q * (radius[i] + radius[j])
        value = wt @ np.logaddexp(0., -m)
        h = -wt * expit(-m)
        vi, vj = np.bincount(i, h, minlength=n), np.bincount(j, h, minlength=n)
        gu, gd = vi - vj, -q * (vi + vj) * d / radius
    grad = mid.T @ gu + diff.T @ gd + lam * w
    return value + .5 * lam * (w @ w), grad


def point_loss(w, x, y, lam, consistency):
    linear = x @ w[:-1] + w[-1]
    err = (expit(linear) - y) / linear.size
    val = np.mean(np.logaddexp(0., linear) - y * linear)
    diff = linear[0] - linear[1]
    val += .5 * consistency * np.mean(diff * diff)
    g = consistency * diff / len(y)
    err[0] += g
    err[1] -= g
    grad = np.r_[x[0].T @ err[0] + x[1].T @ err[1] + lam * w[:-1], err.sum()]
    return val + .5 * lam * (w[:-1] @ w[:-1]), grad


MODELS = {
    "CountryWorst": ("worst","full"), "CountryWorst+prior": ("worst","anchor"),
    "CountryMeanScore": ("center","full"), "CountryMeanLoss": ("averaged","full"),
    "GlobalWorst": ("global","full"), "BrokenPair": ("shuffle","full"),
    "PairedAgreement": ("agreement","full"), "LogisticRidge": ("logit","full"),
    "Ridge+prior": ("logit","anchor"), "CountryMeanLoss+prior": ("averaged","anchor"),
    "CountryMeanScore+prior": ("center","anchor"),
    "OriginalPaperMarkers": ("logit","markers"), "MarkerWorst": ("worst","markers"),
    "PAO_sum": ("fixed","raw"), "PAO_sum_calibrated": ("fixed","guild")
}


def assortment():
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    return {
        "ElasticNet": ([.03, .3, 3.], lambda v: LogisticRegression(C=v,solver="saga",penalty="elasticnet",l1_ratio=.6,max_iter=1800,tol=.001,random_state=SEED)),
        "Lasso": ([.03,.3,3.], lambda v: LogisticRegression(C=v,penalty="l1",solver="liblinear",max_iter=1000,random_state=SEED)),
        "LinearSVM": ([.003,.03,.3], lambda v: SVC(kernel="linear",C=v)),
        "RBF_SVM": ([.2, 2.,20.], lambda v: SVC(C=v)),
        "RidgeLS": ([10.,100.,1000.], lambda v: RidgeClassifier(alpha=v)),
        "PLS_DA": ([2,4,8], lambda v: PLSRegression(n_components=v,scale=False)),
        "ShrinkageLDA": ([.2,.6,.95], lambda v: LinearDiscriminantAnalysis(solver="lsqr",shrinkage=v)),
        "GaussianNB": ([.001,.1,1.], lambda v: GaussianNB(var_smoothing=v)),
        "KNN": ([7,19,41], lambda v: KNeighborsClassifier(n_neighbors=v,weights="distance")),
        "Tree": ([2,4,7], lambda v: DecisionTreeClassifier(max_depth=v,min_samples_leaf=6,random_state=SEED)),
        "RandomForest": ([2,6,12], lambda v: RandomForestClassifier(n_estimators=120,min_samples_leaf=v,n_jobs=1,random_state=SEED)),
        "ExtraTrees": ([2,6,12], lambda v: ExtraTreesClassifier(n_estimators=120,min_samples_leaf=v,n_jobs=1,random_state=SEED)),
        "GradBoost": ([1,2,3], lambda v: GradientBoostingClassifier(n_estimators=65,learning_rate=.045,max_depth=v,min_samples_leaf=6,random_state=SEED)),
        "HistogramBoost": ([3,7,15], lambda v: HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=v,l2_regularization=2,early_stopping=False,random_state=SEED)),
        "AdaBoost": ([20,45,80], lambda v: AdaBoostClassifier(n_estimators=v,learning_rate=.4,algorithm="SAMME",random_state=SEED)),
        "LightGBM": ([3,7,15], lambda v: LGBMClassifier(n_estimators=70,num_leaves=v,learning_rate=.045,min_child_samples=15,n_jobs=1,verbosity=-1,random_state=SEED)),
        "XGBoost": ([1,2,4], lambda v: XGBClassifier(n_estimators=70,max_depth=v,learning_rate=.045,n_jobs=1,tree_method="hist",random_state=SEED)),
        "CatBoost": ([2,4,6], lambda v: CatBoostClassifier(iterations=85,depth=v,learning_rate=.065,thread_count=1,verbose=False,allow_writing_files=False,random_seed=SEED)),
        "MLP": ([.1,1.,8.], lambda v: MLPClassifier(hidden_layer_sizes=(12,),alpha=v,solver="lbfgs",max_iter=350,random_state=SEED)),
    }


def model_grid(name, zoo):
    if name in CONTRAST_MODES:
        return [0.] if name in ("PooledContrast","CountryContrastNoShrink") else [0.,.75,1.5]
    if name in zoo:
        return zoo[name][0]
    if MODELS[name][0] == "fixed":
        return [0.]
    return [.04,.4,4.]


def score_model(name, param, design, y, countries, zoo):
    mode, space = MODELS.get(name, ("sklearn","full"))
    train, test = design[space]
    X = train
    if name in CONTRAST_MODES:
        from contrast import fit_contrast
        w = fit_contrast(X,y,countries,param,CONTRAST_MODES[name])
        ref, sc = train @ w, test @ w
        return (sc-ref.mean()) / max(ref.std(),1e-8)
    if mode == "fixed":
        return np.vstack([test[0, :, 0],test[1, :, 0]])
    if mode == "sklearn":
        estimator = zoo[name][1](param)
        xtrain = np.concatenate(X)
        estimator.fit(xtrain, np.tile(y, 2))
        if name == "PLS_DA":
            predict = lambda arr: estimator.predict(arr).reshape(-1)
        else:
            predict = (estimator.decision_function if hasattr(estimator, "decision_function")
                       else lambda arr: estimator.predict_proba(arr)[:,1])
        measure = lambda data: np.vstack([predict(a) for a in data])
    else:
        if mode in ("logit","agreement"):
            loss = partial(point_loss, x=X, y=y, lam=param, consistency=float(mode == "agreement"))
            n = X.shape[2] + 1
        else:
            if mode == "shuffle":
                rng = np.random.default_rng(SEED)
                perm = np.arange(len(y))
                for c in np.unique(countries):
                    for label in (0,1):
                        loc = np.flatnonzero((countries == c) & (y == label))
                        perm[loc] = rng.permutation(loc)
                X = np.stack([X[0], X[1,perm]])
            i,j,wt = pairs(y,countries,mode != "global")
            loss = partial(rank_loss, mid=(X[0]+X[1])/2, diff=(X[0]-X[1])/2, i=i,j=j,wt=wt,
                           lam=param,mode=mode)
            n = X.shape[2]
        opt = minimize(loss,np.zeros(n),jac=True,method="L-BFGS-B",
                       options={"maxiter":450,"ftol":1e-9,"gtol":2e-6,"maxls":40})
        if not opt.success:
            raise RuntimeError(f"{name}: {opt.message}")
        measure = (lambda arr: arr @ opt.x[:-1] + opt.x[-1]) if mode in ("logit","agreement") else (lambda arr: arr @ opt.x)
    ref, scores = measure(train), measure(test)
    # One common affine transform fitted on training plants makes out-of-fold score scales comparable.
    return (scores - ref.mean()) / max(ref.std(), 1e-8)


def eval_nested(data, names, scheme, tag, repeat=False, labels=None, write=True):
    meta = data.meta
    all_y = meta.ebpr.to_numpy(copy=True) if labels is None else labels
    group = meta.Country.to_numpy()
    primary = np.flatnonzero(meta.primary)
    first = meta.iloc[primary]
    outer = (GroupKFold(5).split(primary, groups=group[primary]) if scheme == "group5"
             else LeaveOneGroupOut().split(primary, groups=first[scheme].to_numpy()))
    zoo = assortment() if any(n not in MODELS and n not in CONTRAST_MODES for n in names) else {}
    predictions, tuning = [], []
    for fold, (a,b) in enumerate(outer):
        train, test = primary[a], primary[b]
        assert not set(group[train]) & set(group[test])
        repeats = np.flatnonzero((~meta.primary) & meta.WWTP_id.isin(meta.WWTP_id.iloc[test])) if repeat else []
        test_all = np.r_[test,np.asarray(repeats,int)]
        outer_design = features(data, train, test_all)
        inner = []
        for t,k in GroupKFold(3).split(train, groups=group[train]):
            fit, hold = train[t],train[k]
            inner.append((fit,hold,features(data,fit,hold)))
        for name in names:
            grid = model_grid(name, zoo)
            perf = []
            if len(grid)>1:
                for h in grid:
                    rows = []
                    for fit,hold,design in inner:
                        scores = score_model(name,h,design,all_y[fit],group[fit],zoo)
                        rows.extend(by_country(all_y[hold],group[hold],scores))
                    perf.append(np.mean([d["robust"] for d in rows]))
                ix = int(np.argmax(perf))
            else:
                ix, perf = 0, [None]
            h = grid[ix]
            s = score_model(name,h,outer_design,all_y[train],group[train],zoo)
            out = meta.iloc[test_all][["WWTP_id","Sample_id","Country","Continent","Replicate_type","primary"]].copy()
            out["ebpr"] = all_y[test_all]
            out["model"],out["fold"],out["v13"],out["v4"] = name,fold,s[0],s[1]
            predictions.append(out)
            tuning.append(dict(fold=fold,model=name,selected=h,grid=json.dumps(grid),inner=json.dumps(perf)))
        if write:
            print(tag, "fold", fold + 1, "done", flush=True)
    pred = pd.concat(predictions,ignore_index=True)
    if write:
        pred.to_csv(OUT / f"pred_{tag}.csv.gz",index=False,encoding="utf-8")
        pd.DataFrame(tuning).to_csv(OUT / f"tuning_{tag}.csv",index=False)
    return pred


def summarize(pred, tag):
    summary, detail = [], []
    for name, frame in pred.groupby("model"):
        frame = frame.loc[frame.primary]
        assert frame.WWTP_id.is_unique
        y = frame.ebpr.to_numpy()
        s = frame[["v13","v4"]].to_numpy().T
        rows = by_country(y,frame.Country.to_numpy(),s)
        for row in rows:
            detail.append(dict(model=name,**row))
        row = {k: np.mean([a[k] for a in rows]) for k in ("robust","auc_v13","auc_v4","random_primer")}
        row.update(model=name,n=len(y),countries=frame.Country.nunique(),mixed=len(rows),
                   pooled_v13=roc_auc_score(y,s[0]),pooled_v4=roc_auc_score(y,s[1]),
                   ap_v13=average_precision_score(y,s[0]),ap_v4=average_precision_score(y,s[1]))
        summary.append(row)
    score = pd.DataFrame(summary).sort_values("robust",ascending=False)
    score.to_csv(OUT / f"scores_{tag}.csv",index=False)
    pd.DataFrame(detail).to_csv(OUT / f"countries_{tag}.csv",index=False)
    print(score[["model","robust","auc_v13","auc_v4","pooled_v13","pooled_v4"]].round(3).to_string(index=False),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set",choices=["core","zoo","sensitivity","contrast"],default="core")
    parser.add_argument("--scheme",choices=["group5","Country","Continent"],default="group5")
    parser.add_argument("--depth",type=int,default=10000)
    args = parser.parse_args()
    names = list(MODELS) if args.set=="core" else (list(assortment()) if args.set=="zoo" else [
        "CountryWorst","CountryWorst+prior","CountryMeanLoss","LogisticRidge","OriginalPaperMarkers","PAO_sum_calibrated"])
    data = load_data(args.depth)
    if args.set=="contrast":
        names = list(CONTRAST_MODES)
    tag = f"{args.set}_{args.depth}_{args.scheme}"
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        pred = eval_nested(data,names,args.scheme,tag,repeat=args.depth==10000 and args.scheme=="group5")
        summarize(pred,tag)


if __name__ == "__main__":
    main()
