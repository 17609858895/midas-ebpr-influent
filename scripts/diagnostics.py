"""Matched ablations, geographic uncertainty, country-restricted null and dataset checks."""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import check_grad
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from process_models import (OUT,GUILD,PUBLISHED,MODELS,by_country,eval_nested,features,load_data,
                           model_grid,pairs,rank_loss,score_model,summarize)


def ablate():
    data = load_data(10000)
    extra = {"GlobalWorst+prior":("global","anchor"),"BrokenPair+prior":("shuffle","anchor"),
             "PairedAgreement+prior":("agreement","anchor")}
    MODELS.update(extra)
    p = eval_nested(data,list(extra),"group5","matched_ablations",repeat=True)
    summarize(p,"matched_ablations")
    for label, taxa in (("mask_three",GUILD),("mask_ten",PUBLISHED)):
        dat = load_data(10000)
        idx=np.flatnonzero(np.isin(dat.taxa,taxa))
        un=np.flatnonzero(dat.taxa=="unclassified").item()
        dat.counts[:,:,un] += dat.counts[:,:,idx].sum(axis=2).astype(np.uint16)
        dat.counts[:,:,idx] = 0
        assert (dat.counts.sum(axis=2)==10000).all()
        p=eval_nested(dat,["LogisticRidge","CountryWorst"],"group5",label)
        summarize(p,label)


def intervals():
    main="core_10000_group5"
    zoo="zoo_10000_group5"
    both=pd.concat([pd.read_csv(OUT/f"countries_{tag}.csv") for tag in
                    (main,zoo,"matched_ablations")])
    vals=both.pivot(index="country",columns="model",values="robust").sort_index()
    n=len(vals); rng=np.random.default_rng(370); idx=rng.integers(0,n,(10000,n))
    score=vals["CountryWorst+prior"].to_numpy()
    records=[]
    for model in vals:
        d=score-vals[model].to_numpy(); samp=d[idx].mean(axis=1)
        records.append(dict(model=model,delta=d.mean(),lo=np.quantile(samp,.025),hi=np.quantile(samp,.975),
                            wins=int((d>0).sum()),ties=int((d==0).sum()),losses=int((d<0).sum())))
    pd.DataFrame(records).to_csv(OUT/"paired_country_differences.csv",index=False)
    overall=vals.to_numpy()[idx,:].mean(axis=1)
    cis=pd.DataFrame(dict(model=vals.columns,robust=vals.mean().to_numpy(),
                          lo=np.quantile(overall,.025,axis=0),hi=np.quantile(overall,.975,axis=0)))
    cis.to_csv(OUT/"country_intervals.csv",index=False)
    all_pred=pd.read_csv(OUT/f"pred_{main}.csv.gz")
    rep=[]
    for name,part in all_pred[~all_pred.primary].groupby("model"):
        for typ,block in [("all",part),*list(part.groupby("Replicate_type"))]:
            assert block.WWTP_id.is_unique
            rows=by_country(block.ebpr.to_numpy(),block.Country.to_numpy(),block[["v13","v4"]].to_numpy().T)
            rep.append(dict(model=name,replicate_type=typ,n=len(block),mixed_countries=len(rows),
                            **{key:np.mean([r[key] for r in rows]) for key in ("robust","auc_v13","auc_v4")}))
    pd.DataFrame(rep).to_csv(OUT/"repeat_scores.csv",index=False)


def null(reps):
    data=load_data(10000)
    ix=np.flatnonzero(data.meta.primary)
    countries=data.meta.Country.to_numpy()
    y=data.meta.ebpr.to_numpy()
    cache=[]
    for a,b in GroupKFold(5).split(ix,groups=countries[ix]):
        train,test=ix[a],ix[b]
        inside=[]
        for t,k in GroupKFold(3).split(train,groups=countries[train]):
            fit,hold=train[t],train[k]
            inside.append((fit,hold,features(data,fit,hold)["anchor"]))
        cache.append((train,test,features(data,train,test)["anchor"],inside))
    name="CountryWorst+prior"
    rng=np.random.default_rng(173)
    rows=[]
    for r in range(reps+1):
        yr=y.copy()
        if r:
            for country in np.unique(countries[ix]):
                loc=ix[countries[ix]==country]
                yr[loc]=rng.permutation(yr[loc])
        measures=[]
        for train,test,design,inside in cache:
            pars=model_grid(name,{})
            values=[]
            for val in pars:
                inner=[]
                for fit,hold,mat in inside:
                    sc=score_model(name,val,{"anchor":mat},yr[fit],countries[fit],{})
                    inner+=by_country(yr[hold],countries[hold],sc)
                values.append(np.mean([d["robust"] for d in inner]))
            s=score_model(name,pars[np.argmax(values)],{"anchor":design},yr[train],countries[train],{})
            measures+=by_country(yr[test],countries[test],s)
        rows.append(dict(rep=r,robust=np.mean([d["robust"] for d in measures])))
        if r%20==0:
            print("restricted permutations",r,flush=True)
    scores=pd.DataFrame(rows);scores.to_csv(OUT/"country_label_null.csv",index=False)
    observed=scores.robust.iloc[0];nulls=scores.robust.iloc[1:]
    assert np.isclose(observed,pd.read_csv(OUT/"scores_core_10000_group5.csv").set_index("model").loc[name,"robust"])
    print("observed",observed,"null_mean",nulls.mean(),"p",(1+(nulls>=observed).sum())/(1+len(nulls)),flush=True)


def math_check():
    rng=np.random.default_rng(82);n=22;p=5
    m=rng.normal(size=(n,p));d=rng.normal(size=(n,p));y=np.tile([0,1],11);c=np.repeat([0,1],11)
    i,j,wt=pairs(y,c);w=rng.normal(size=p);records=[]
    s0=(m+d)@w;s1=(m-d)@w
    lhs=(m@w)[i]-(m@w)[j]-np.abs(d@w)[i]-np.abs(d@w)[j]
    rhs=np.minimum(s0[i],s1[i])-np.maximum(s0[j],s1[j])
    assert np.allclose(lhs,rhs)
    for mode in ("worst","averaged","center"):
        f=lambda a:rank_loss(a,m,d,i,j,wt,.4,mode)
        err=check_grad(lambda a:f(a)[0],lambda a:f(a)[1],w)
        assert err<1e-5
        records.append(dict(mode=mode,gradient_error=err,identity_max_abs=np.max(np.abs(lhs-rhs))))
    pd.DataFrame(records).to_csv(OUT/"objective_checks.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--null",type=int,default=0)
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.null:
            null(args.null)
        else:
            math_check();ablate();intervals()
