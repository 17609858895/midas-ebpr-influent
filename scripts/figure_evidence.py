"""Build the disclosed source tables for the revised five-figure research framework."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from process_models import ROOT,OUT,GUILD,load_data,features,selected_genera,concordance
from contrast import fit_contrast
from prepare_process import RAW
from ecology_partition import TABLES, plant_pair_weights, paired_bootstrap

SCHEMES={"Five folds":("core_10000_group5","contrast_10000_group5"),
         "One country":("sensitivity_10000_Country","contrast_10000_Country"),
         "One continent":("sensitivity_10000_Continent","contrast_10000_Continent"),
         "5k reads":("sensitivity_5000_group5","contrast_5000_group5")}
CORE="CountryWorst"
CON="PairedCountryContrast"


def cohort():
    data=load_data(10000); idx=np.flatnonzero(data.meta.primary);samples=data.meta.iloc[idx].reset_index(drop=True)
    meta=pd.read_csv(RAW/"DataS1_210413.txt",
                     sep="\t",encoding="latin1",usecols=["WWTP_id","Latitude","Longitude"])
    samples=samples.merge(meta,how="left",on="WWTP_id",validate="one_to_one")
    assert np.array_equal(samples.WWTP_id,data.meta.iloc[idx].WWTP_id)
    for k in ["Latitude","Longitude"]:
        samples[k]=pd.to_numeric(samples[k],errors="coerce")
    good=samples.dropna(subset=["Latitude","Longitude"])
    assert good.Latitude.between(-90,90).all() and good.Longitude.between(-180,180).all()
    raw=data.counts[:,idx,:]/10000.; root=np.sqrt(raw)
    pc=PCA(n_components=2,svd_solver="randomized",random_state=77)
    embed=pc.fit_transform(np.concatenate(root,axis=0)).reshape(2,len(idx),2)
    d=samples[["WWTP_id","Country","Continent","ebpr","Latitude","Longitude"]].copy()
    panel_idx=np.argsort([hashlib.sha256(s.encode()).hexdigest() for s in d.WWTP_id])[:40]
    d["draw_link"]=False;d.loc[panel_idx,"draw_link"]=True
    for k,r in enumerate(["v13","v4"]):
        d[r+"_pc1"],d[r+"_pc2"]=embed[k].T
        d[r+"_guild"]=100*raw[k][:,np.isin(data.taxa,GUILD)].sum(axis=1)
    d["within_plant"]=np.linalg.norm(root[0]-root[1],axis=1)/np.sqrt(2)
    dist=np.mean([squareform(pdist(x,"euclidean"))/np.sqrt(2) for x in root],axis=0)
    d["between_plants"]=np.nan
    for ix,frame in d.groupby(["Country","ebpr"]):
        if len(frame)<2: continue
        a=frame.index.to_numpy()
        mat=dist[np.ix_(a,a)].copy();np.fill_diagonal(mat,np.nan)
        d.loc[a,"between_plants"]=np.nanmedian(mat,axis=1)
    d.to_csv(TABLES/"plants_and_profiles.csv",index=False)
    return dict(geocoded=len(good),plant_distances=int(d.between_plants.notna().sum()),
                pca_variance=pc.explained_variance_ratio_.tolist())


def internal():
    data=load_data(10000); cp=data.meta.Country.to_numpy();prim=np.flatnonzero(data.meta.primary)
    full=pd.concat([pd.read_csv(OUT/f"pred_{tag}.csv.gz").query("primary") for tag in SCHEMES["Five folds"]])
    all_pairs=[];states=[]
    for name,frame in full[full.model.isin([CORE,CON,"CountryContrastMeanViews","LogisticRidge",
            "OriginalPaperMarkers","CountryWorst+prior","PAO_sum_calibrated"])].groupby("model"):
        for c,sub in frame.groupby("Country"):
            a=sub[sub.ebpr.eq(1)];b=sub[sub.ebpr.eq(0)]
            if len(a)*len(b)==0:continue
            x=a[["v13","v4"]].to_numpy();z=b[["v13","v4"]].to_numpy()
            delta=(x[:,None,:,None]-z[None,:,None,:]).reshape(-1,4)
            lo,hi=delta.min(axis=1),delta.max(axis=1)
            states.append(dict(model=name,country=c,correct=(lo>0).mean(),reversed=(hi<0).mean(),
                               dependent=((lo<=0)&(hi>=0)).mean()))
            if name==CORE:
                avg=delta.mean(axis=1);width=(abs(x[:,0]-x[:,1])[:,None]+abs(z[:,0]-z[:,1])[None,:]).ravel()/2
                assert np.allclose(avg-width,lo)
                q=pd.DataFrame(delta,columns=["V13_V13","V13_V4","V4_V13","V4_V4"])
                all_pairs.append(q.assign(positive=np.repeat(a.WWTP_id.to_numpy(),len(b)),negative=np.tile(b.WWTP_id.to_numpy(),len(a)),
                                            country=c,midpoint=avg,radius=width,worst=lo,best=hi))
    pairs=pd.concat(all_pairs);states=pd.DataFrame(states)
    assert len(pairs)==701 and np.allclose(states[["correct","dependent","reversed"]].sum(axis=1),1)
    pairs.to_csv(TABLES/"primer_pair_margins.csv",index=False)
    states.to_csv(TABLES/"primer_ordering_states.csv",index=False)
    tr,_=next(GroupKFold(5).split(prim,groups=cp[prim])); tr=prim[tr]
    x=features(data,tr,np.array([],dtype=int))["full"][0]
    h=pd.read_csv(OUT/"tuning_contrast_10000_group5.csv").query("model==@CON and fold==0").selected.item()
    beta,parts=fit_contrast(x,data.meta.ebpr.to_numpy()[tr],cp[tr],h,return_parts=True)
    meta=pd.DataFrame({"genus":data.taxa[selected_genera(data,tr)],"conservative":parts["mean"],
                       "se":parts["se"],"threshold":h*parts["se"],"target":parts["target"],"beta":beta})
    meta["average_views"]=abs(parts["weights"]@parts["effects"].mean(axis=1))
    meta.to_csv(TABLES/"training_genus_evidence.csv",index=False)
    fi=meta.index[meta.genus.eq("Tetrasphaera")].item()
    mixed=[c for c in np.unique(cp[tr]) if data.meta.iloc[tr].loc[cp[tr]==c,"ebpr"].nunique()==2]
    val=parts["effects"][:,:,fi]
    pd.DataFrame(dict(country=mixed,v13=val[:,0],v4=val[:,1],effective_weight=parts["weights"])).to_csv(TABLES/"training_marker_effect.csv",index=False)
    scores=[];cs=[]
    for scheme,tags in SCHEMES.items():
        for tag in tags:
            scores.append(pd.read_csv(OUT/f"scores_{tag}.csv").assign(scheme=scheme))
            cs.append(pd.read_csv(OUT/f"countries_{tag}.csv").assign(scheme=scheme))
    score=pd.concat(scores); country=pd.concat(cs)
    country["continent"]=country.country.map(data.meta.set_index("Country").Continent.to_dict())
    score.to_csv(TABLES/"geographic_scores.csv",index=False); country.to_csv(TABLES/"geographic_country_scores.csv",index=False)


def matched_sens():
    data=pd.read_csv(OUT/"external_matched_plants.csv")
    models=[CORE,"LogisticRidge","CountryContrastMeanViews",CON]
    records=[]
    for tax,block in data.groupby("taxonomy"):
        for keep in ["All"]+sorted(block.Region.unique()):
            sub=block if keep=="All" else block[block.Region.ne(keep)]
            mats=[]; boot=[]; labels=None
            for name in models:
                z=sub[sub.model.eq(name)].sort_values(["ebpr","SampleSite"])
                idx=tuple(z.SampleSite)
                if labels is not None: assert labels==idx
                labels=idx;p=z.loc[z.ebpr.eq(1),["AS","IWW"]].to_numpy();n=z.loc[z.ebpr.eq(0),["AS","IWW"]].to_numpy()
                m=concordance(p[:,None,:]-n[None,:,:]);mats.append(m[:,:,0]-m[:,:,1])
            weights=plant_pair_weights(len(p),len(n))
            for m in mats[:-1]:
                x=m-mats[-1];boot.append(paired_bootstrap(x,weights))
            points=np.array([np.mean(m-mats[-1]) for m in mats[:-1]]);boot=np.stack(boot,axis=1)
            se=boot.std(axis=0,ddof=1); cutoff=np.quantile(np.max(np.abs((boot-points)/se),axis=1),.95)
            for k,name in enumerate(models[:-1]):
                lo,hi=np.quantile(boot[:,k],[.025,.975])
                records.append(dict(taxonomy=tax,omitted_region=keep,model=name,reference=CON,n=len(z),
                   delta_delta=points[k],point_lo=lo,point_hi=hi,family_lo=points[k]-cutoff*se[k],family_hi=points[k]+cutoff*se[k]))
    pd.DataFrame(records).to_csv(TABLES/"region_and_simultaneous_interactions.csv",index=False)


def main():
    TABLES.mkdir(exist_ok=True)
    info=cohort();internal();matched_sens()
    (TABLES/"cohort_display.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info,flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
