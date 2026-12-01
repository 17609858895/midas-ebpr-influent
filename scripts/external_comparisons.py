"""Plant-paired contrasts, regional comparisons, and a capacity/SRT sensitivity in Denmark."""
import numpy as np
import pandas as pd
from external_denmark import SOURCE, OUT, roc_and_ci


def pair_stat(a, y, allowed, bp, bn):
    scores=a[y==1,None]-a[None,y==0]; comp=(scores>0)+.5*(scores==0)
    selected=allowed[bp[:,:,None],bn[:,None,:]]
    denom=selected.sum(axis=(1,2))
    acc=(comp[bp[:,:,None],bn[:,None,:]]*selected).sum(axis=(1,2))/np.maximum(denom,1)
    return comp[allowed].mean(),np.quantile(acc[denom>0],[.025,.975])


def main():
    f=pd.read_csv(OUT/"external_plants.csv")
    cols=["PairedCountryContrast","CountryContrastMeanViews","CountryWorst","CountryWorst+prior",
          "CountryMeanLoss","LogisticRidge","OriginalPaperMarkers","PAO_sum_calibrated"]
    x=f[f.taxonomy.eq("species_bridge")].pivot(index=["SampleSite","Region","ebpr"],columns="model",values="median")
    ref=["LogisticRidge","OriginalPaperMarkers","PAO_sum_calibrated","CountryMeanLoss"]
    contrasts=[(m,n) for m in cols if m in x for n in ref if m!=n]
    deltas=roc_and_ci(x[[c for c in cols if c in x]].reset_index(),contrasts,{"cohort":"sludge"})
    pd.DataFrame(deltas).to_csv(OUT/"external_model_differences.csv",index=False)
    meta=pd.read_excel(SOURCE/"dk_S2.xlsx").set_index("SampleSite")
    df=x.reset_index().join(meta[["PEdesign","SRTtotal[d]"]],on="SampleSite",validate="one_to_one")
    y=df.ebpr.to_numpy()
    r=df.Region.to_numpy()
    capacity=np.log10(pd.to_numeric(df.PEdesign,errors="coerce").to_numpy())
    srt=pd.to_numeric(df["SRTtotal[d]"],errors="coerce").to_numpy()
    same=r[y==1,None]==r[None,y==0]
    near_capacity=np.abs(capacity[y==1,None]-capacity[None,y==0])<=.5
    near_srt=np.abs(srt[y==1,None]-srt[None,y==0])<=7
    rng=np.random.default_rng(970)
    np_,nn=(y==1).sum(),(y==0).sum()
    bp=rng.integers(0,np_,(3000,np_));bn=rng.integers(0,nn,(3000,nn))
    stats=[]
    for name in cols:
        if name not in df: continue
        for group,allowed in (("same_region",same),("same_region_size_srt",same&near_capacity&near_srt)):
            au,(lo,hi)=pair_stat(df[name].to_numpy(),y,allowed,bp,bn)
            stats.append(dict(model=name,condition=group,pairs=allowed.sum(),BioP_sites=allowed.any(axis=1).sum(),
                              ChemP_sites=allowed.any(axis=0).sum(),auc=au,lo=lo,hi=hi))
    pd.DataFrame(stats).to_csv(OUT/"external_matched_design.csv",index=False)

if __name__=="__main__":
    main()
