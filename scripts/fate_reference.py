"""Distinguish genus abundance changes from changes in within-genus fate composition."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ecology_partition import OUT, TABLES, FATES, MODELS


def paired_profiles(events, probabilities, sites):
    profiles=[];deltas=[]
    for site in sites:
        at_site=events.loc[events.SampleSite.eq(site)].dropna(subset=["SampleDate"])
        daily_profiles=[];daily_deltas=[]
        for _,day in at_site.groupby("SampleDate"):
            sludge=day.index[day.SampleContent.eq("AS")]
            influent=day.index[day.SampleContent.eq("IWW")]
            if len(sludge)==0 or len(influent)==0:continue
            a=probabilities[sludge];b=probabilities[influent]
            daily_profiles.append((a.mean(axis=0)+b.mean(axis=0))/2)
            daily_deltas.append(np.sqrt(a.sum(axis=2)).mean(axis=0)-np.sqrt(b.sum(axis=2)).mean(axis=0))
        profiles.append(np.mean(daily_profiles,axis=0));deltas.append(np.mean(daily_deltas,axis=0))
    return np.asarray(profiles),np.asarray(deltas)


def allocation(pos,neg,profiles,genera,observed):
    npos=pos.shape[1];nneg=neg.shape[1]
    pooled=(pos*npos)@profiles[:npos].reshape(npos,-1)+(neg*nneg)@profiles[npos:].reshape(nneg,-1)
    pooled=pooled.reshape(-1,*profiles.shape[1:])
    denom=pooled.sum(axis=-1,keepdims=True)
    share=np.divide(pooled,denom,out=np.zeros_like(pooled),where=denom>0)
    genus_change=pos@genera[:npos]-neg@genera[npos:]
    reference=np.einsum("bg,bgf->bf",genus_change,share)
    measured=pos@observed[:npos]-neg@observed[npos:]
    assert np.allclose(measured.sum(axis=1),reference.sum(axis=1),atol=1e-9)
    return np.stack([measured,reference,measured-reference],axis=1)


def main():
    events=pd.read_csv(OUT/"external_events.csv")
    external=np.load(TABLES/"external_fates.npz")
    assert np.array_equal(external["events"],events.SampleID_replicates)
    plant=pd.read_csv(TABLES/"fate_by_plant.csv")
    ids=plant.loc[plant.model.eq(MODELS[0]),["site","ebpr"]].sort_values(["ebpr","site"],ascending=[False,True])
    npos=int(ids.ebpr.sum());nneg=len(ids)-npos
    assert (npos,nneg)==(33,28)
    profiles,change=paired_profiles(events,external["count"]/10000.,ids.site)
    frozen=np.load(OUT/"frozen_non_Danish_models.npz")
    rng=np.random.default_rng(176)
    nboot=6000
    def weights(n):
        picked=rng.integers(0,n,size=(nboot,n))
        freq=np.zeros((nboot,n))
        np.add.at(freq,(np.arange(nboot)[:,None],picked),1/n)
        return freq
    pos=weights(npos);neg=weights(nneg)
    rows=[]
    for model in MODELS:
        by_plant=plant.loc[plant.model.eq(model)].set_index("site").loc[ids.site]
        obs=by_plant[FATES].to_numpy()
        genus=change*(frozen[model+"_weight"]/frozen["scale"])
        assert np.allclose(genus.sum(axis=1),by_plant.total,atol=1e-9)
        result=allocation(np.full((1,npos),1/npos),np.full((1,nneg),1/nneg),profiles,genus,obs)[0]
        boot=np.concatenate([allocation(pos[i:i+128],neg[i:i+128],profiles,genus,obs) for i in range(0,nboot,128)])
        lo,hi=np.quantile(boot,[.025,.975],axis=0)
        for k,name in enumerate(["observed","fixed_composition","excess"]):
            for j,fate in enumerate(FATES):
                rows.append(dict(model=model,comparison=name,component=fate,estimate=result[k,j],lo=lo[k,j],hi=hi[k,j]))
    out=pd.DataFrame(rows)
    out.to_csv(TABLES/"fate_within_genus_reference.csv",index=False)
    print(out.loc[out.model.eq(MODELS[0])].round(4).to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
