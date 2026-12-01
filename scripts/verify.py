"""Summarize the exploratory estimator and validate cohort, split and objective invariants."""
import json
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from process_models import OUT,load_data,features
from contrast import fit_contrast


def summary():
    parts=["core_10000_group5","zoo_10000_group5","matched_ablations","contrast_10000_group5"]
    scores=pd.concat([pd.read_csv(OUT/f"scores_{t}.csv").assign(experiment=t) for t in parts])
    assert scores.model.is_unique
    scores.sort_values("robust",ascending=False).to_csv(OUT/"all_models.csv",index=False)
    countries=pd.concat([pd.read_csv(OUT/f"countries_{t}.csv") for t in parts])
    z=countries.pivot(index="country",columns="model",values="robust").sort_index()
    rng=np.random.default_rng(370)
    ix=rng.integers(0,len(z),(10000,len(z)))
    rows=[]
    for model in ["CountryWorst+prior","CountryWorst","PairedCountryContrast","CountryMeanLoss","LogisticRidge"]:
        a=z[model].to_numpy()
        for comparator in list(z.columns)+["absolute"]:
            v=a if comparator=="absolute" else a-z[comparator].to_numpy()
            boot=v[ix].mean(axis=1)
            rows.append(dict(model=model,comparator=comparator,estimate=v.mean(),
                             lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),
                             pos=int((v>0).sum()),equal=int((v==0).sum()),neg=int((v<0).sum())))
    pd.DataFrame(rows).to_csv(OUT/"contrast_country_differences.csv",index=False)
    data=load_data(10000);main=data.meta
    rows=[]
    for scheme in ("group5","Country","Continent"):
        t=pd.read_csv(OUT/f"tuning_contrast_10000_{scheme}.csv")
        prim=np.flatnonzero(main.primary)
        groups=main.Country.to_numpy()
        split=(GroupKFold(5).split(prim,groups=groups[prim]) if scheme=="group5" else
               LeaveOneGroupOut().split(prim,groups=main.iloc[prim][scheme]))
        for fold,(a,b) in enumerate(split):
            tr,te=prim[a],prim[b]
            val=t[(t.model=="PairedCountryContrast")&(t.fold==fold)].selected.item()
            x,_=features(data,tr,te)["full"]
            _,detail=fit_contrast(x,main.ebpr.to_numpy()[tr],groups[tr],val,return_details=True)
            rows.append(dict(scheme=scheme,fold=fold,uncertainty=val,held=" | ".join(sorted(set(groups[te]))),
                             n_train=len(tr),n_test=len(te),**detail))
    pd.DataFrame(rows).to_csv(OUT/"contrast_features_per_fold.csv",index=False)
    validate(scores)


def validate(all_models):
    m=load_data(10000).meta
    primary=m[m.primary];sampling=pd.crosstab(primary.Country,primary.ebpr)
    sampling.to_csv(OUT/"cohort_by_country.csv")
    pairs=int((sampling[0]*sampling[1]).sum())
    n=primary.WWTP_id.nunique()
    verified=[]
    for path in OUT.glob("pred_*.csv.gz"):
        d=pd.read_csv(path)
        for name,p in d.groupby("model"):
            a=p[p.primary]
            assert a.WWTP_id.is_unique and a.groupby("Country").fold.nunique().max()==1
            assert np.isfinite(p[["v13","v4"]]).all().all()
            if "5000" not in path.name:
                assert set(a.WWTP_id)==set(primary.WWTP_id)
        verified.append(path.name)
    frozen=pd.read_csv(OUT/"external_event_predictions.csv.gz")
    assert frozen.groupby("model").taxonomy.nunique().min()==2
    assert set(frozen.SampleContent)=={"AS","IWW"} and set(frozen.Design)=={"BioP","ChemP"}
    external=pd.read_csv(OUT/"external_plants.csv")
    paired=pd.read_csv(OUT/"external_matched_plants.csv")
    dk=primary.Country.eq("Denmark")
    assert len(primary[~dk])==236
    assert external.groupby(["model","taxonomy"]).SampleSite.nunique().eq(81).all()
    assert paired.groupby(["model","taxonomy"]).SampleSite.nunique().eq(61).all()
    null=pd.read_csv(OUT/"country_label_null.csv"); base=null.robust.iloc[0]
    notes={"primary_plants":n,"EBPR":int(primary.ebpr.sum()),"countries":len(sampling),"mixed_countries":int((sampling.min(axis=1)>0).sum()),
           "within_country_pairs":pairs,"primary_country_null_replicates":len(null)-1,
           "primary_country_null_p":float((1+(null.robust.iloc[1:]>=base).sum())/len(null)),
           "model_configurations_in_comparison":len(all_models),"country_split_files_checked":len(verified),
           "training_excluding_Denmark":236,"external_eligible_sites":81,"matched_external_sites":61,
           "numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__}
    (OUT/"verification.json").write_text(json.dumps(notes,indent=2),encoding="utf8")
    print(json.dumps(notes,indent=2))

if __name__=="__main__":
    summary()
