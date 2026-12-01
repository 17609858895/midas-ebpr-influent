"""Exploratory contrast estimator: combine two assay-specific effects across training countries."""
import numpy as np
from scipy.linalg import solve


def fit_contrast(x,y,countries,uncertainty,mode="conservative",return_details=False,return_parts=False):
    """Estimate the signed genus shifts replicated across assays, downweight imprecise countries."""
    labels=countries if mode!="pooled" else np.repeat("all",len(y))
    shifts, weights=[],[]
    for c in np.unique(labels):
        p=(labels==c)&(y==1); n=(labels==c)&(y==0)
        if not p.any() or not n.any():
            continue
        shifts.append(x[:,p].mean(axis=1)-x[:,n].mean(axis=1))
        effective=1/(1/p.sum()+1/n.sum())
        weights.append(effective/(2+effective))
    effects=np.stack(shifts)
    weights=np.asarray(weights); weights/=weights.sum()
    direction=np.sign(np.einsum("c,cp->p",weights,effects.mean(axis=1)))
    aligned=effects*direction
    conservative=aligned.mean(axis=1) if mode=="average_views" else aligned.min(axis=1)
    mean=weights@conservative
    neff=1/np.sum(weights**2)
    if len(weights)>1:
        se=np.sqrt((weights@(conservative-mean)**2)/((1-np.sum(weights**2))*neff))
    else:
        se=np.zeros_like(mean)
    target=direction*np.maximum(0,mean-uncertainty*se)
    active=np.flatnonzero(target!=0)
    beta=np.zeros_like(target)
    if len(active):
        sub=np.concatenate(x,axis=0)[:,active]
        cov=sub.T@sub/len(sub)
        # Fixed diagonal ridge regularizes collinear relative-abundance features.
        cov=.3*cov+.7*np.eye(len(active))
        beta[active]=solve(cov,target[active],assume_a="pos")
    if return_parts:
        return beta,dict(effects=effects,weights=weights,direction=direction,mean=mean,se=se,
                         target=target,active=active)
    if return_details:
        return beta,dict(active=len(active),n_groups=len(weights),neff=neff)
    return beta
