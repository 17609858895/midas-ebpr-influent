"""Trace paired sludge-influent score changes to the published Danish growth-fate groups."""
from pathlib import Path
import hashlib
import tarfile
import json
import numpy as np
import pandas as pd
from scipy import sparse
from external_denmark import PAPER, SOURCE, OUT

TABLES = OUT / "figure_evidence"
FATES = ["growing","surviving","disappearing","inconclusive","unlisted"]
MODELS = ["CountryWorst","LogisticRidge","PairedCountryContrast","CountryContrastMeanViews"]
GROWTH_URL = PAPER + "40793_2024_604_MOESM5_ESM.xlsx"


def outcome_counts():
    import requests
    file=SOURCE/"dk_S4_growth.xlsx"
    if not file.exists():
        response=requests.get(GROWTH_URL,timeout=90)
        response.raise_for_status()
        assert response.content[:2] == b"PK"
        file.write_bytes(response.content)
    fate=pd.read_excel(file,usecols=["ASV","growth_fate"]).set_index("ASV").growth_fate
    assert fate.index.is_unique and set(fate)==set(FATES[:-1])
    sample=pd.read_excel(SOURCE/"dk_S1.xlsx")
    sites=pd.read_excel(SOURCE/"dk_S2.xlsx").set_index("SampleSite")
    sample=sample[sample.SampleSite.map(sites.Design).isin(["BioP","ChemP"]) &
                  sample.SampleContent.isin(["AS","IWW"])].sort_values(["SampleID_replicates","SampleID"])
    events=pd.read_csv(OUT/"external_events.csv").set_index("SampleID_replicates")
    groups=sample.SampleID_replicates.drop_duplicates().tolist()
    cross=pd.read_csv(OUT/"external_taxon_crosswalk.csv.gz",index_col=0)
    fit=np.load(OUT/"frozen_non_Danish_models.npz")
    taxa=fit["taxonomy"][fit["selected"]]
    with tarfile.open(SOURCE/"dk_counts.tar.gz") as archive:
        filename="ASV_table_combined.tsv"
        with archive.extractfile(filename) as data:
            header=pd.read_csv(data,sep="\t",nrows=0).columns
        targets=[c for c in header if c in set(sample.SampleID)]
        assert set(targets)==set(sample.SampleID)
        blocks=[]; ids=[]
        with archive.extractfile(filename) as data:
            for df in pd.read_csv(data,sep="\t",index_col=0,usecols=[header[0],*targets],chunksize=1100,
                                  dtype={x:np.int32 for x in targets}):
                blocks.append(sparse.csr_matrix(df[targets].to_numpy(dtype=np.int32)));ids.extend(df.index)
    samples=sparse.vstack(blocks,format="csc").T.tocsr()
    pos=pd.Index(groups).get_indexer(sample.set_index("SampleID").loc[targets,"SampleID_replicates"])
    merge=sparse.csr_matrix((np.ones(len(pos),np.int32),(pos,np.arange(len(pos)))),shape=(len(groups),len(pos)))
    raw=(merge@samples).tocsr();ix=np.flatnonzero(np.asarray(raw.sum(axis=1)).ravel()>=10000)
    assert np.array_equal(events.index.to_numpy(),np.asarray(groups)[ix])
    gf=pd.Index(FATES).get_indexer(fate.reindex(ids).fillna("unlisted"))
    gi=pd.Index(taxa).get_indexer(cross.loc[ids,"genus_4_8"])
    assert (gf>=0).all()
    result=np.zeros((len(ix),len(taxa),len(FATES)),np.uint16)
    mass=np.zeros((len(ix),len(FATES)),np.int32)
    for row,i in enumerate(ix):
        l,h=raw.indptr[i:i+2];col=raw.indices[l:h]
        seed=int.from_bytes(hashlib.sha256(("2049/"+str(events.index[row])).encode()).digest()[:8],"little")
        draw=np.random.default_rng(seed).multivariate_hypergeometric(raw.data[l:h].astype(np.int64),10000)
        sel=gi[col]>=0
        enc=len(FATES)*gi[col[sel]]+gf[col[sel]]
        result[row]=np.bincount(enc,weights=draw[sel],minlength=len(taxa)*len(FATES)).reshape(len(taxa),-1)
        mass[row]=np.bincount(gf[col],weights=draw,minlength=len(FATES))
    ref=np.load(OUT/"external_genera.npz")["species_bridge"][:,fit["selected"]]
    assert np.array_equal(result.sum(axis=2),ref) and (mass.sum(axis=1)==10000).all()
    np.savez_compressed(TABLES/"external_fates.npz",count=result,mass=mass,events=events.index.to_numpy(str),fates=FATES)
    return {"url":GROWTH_URL,"sha256":hashlib.sha256(file.read_bytes()).hexdigest(),"annotated_ASVs":len(fate)}


def analyze():
    pack=np.load(OUT/"frozen_non_Danish_models.npz")
    bundle=np.load(TABLES/"external_fates.npz")
    events=pd.read_csv(OUT/"external_events.csv")
    assert np.array_equal(bundle["events"],events.SampleID_replicates)
    probs=bundle["count"]/10000.
    mass=pd.DataFrame(bundle["mass"]/10000.,columns=FATES)
    mass=pd.concat([events[["SampleID_replicates","SampleSite","SampleDate","SampleContent","ebpr"]],mass],axis=1)
    mass.to_csv(TABLES/"fate_read_fraction.csv",index=False)
    vals=pd.read_csv(OUT/"external_event_predictions.csv.gz").query("taxonomy=='species_bridge'")
    ids=events.SampleID_replicates
    checks={};dates=[];plant=[]
    for model in MODELS:
        w=pack[model+"_weight"]/pack["scale"]
        sc=vals[vals.model.eq(model)].set_index("SampleID_replicates").loc[ids].score.to_numpy()
        rows=[]
        for (site,ebpr,date),f in events.dropna(subset=["SampleDate"]).groupby(["SampleSite","ebpr","SampleDate"]):
            ai=f.index[f.SampleContent.eq("AS")].to_numpy(); bi=f.index[f.SampleContent.eq("IWW")].to_numpy()
            if not (len(ai) and len(bi)): continue
            # Cross all same-day events equally to reproduce the day-level difference of mean scores.
            sub_a,sub_b=probs[ai,None],probs[None,bi]
            den=np.sqrt(sub_a.sum(axis=-1))+np.sqrt(sub_b.sum(axis=-1))
            change=np.divide(sub_a-sub_b,den[...,None],out=np.zeros_like(sub_a-sub_b),where=den[...,None]>0)
            part=np.einsum("ijgf,g->ijf",change,w).mean(axis=(0,1))
            actual=sc[ai].mean()-sc[bi].mean()
            rows.append(dict(model=model,site=site,ebpr=ebpr,date=date,total=actual,**dict(zip(FATES,part))))
        daily=pd.DataFrame(rows)
        error=np.max(np.abs(daily[FATES].sum(axis=1)-daily.total))
        assert error<1e-9 and len(daily)==447
        checks[model]=float(error)
        dates.append(daily)
        site=daily.groupby(["model","site","ebpr"],as_index=False)[FATES+["total"]].mean()
        assert len(site)==61 and site.ebpr.sum()==33
        plant.append(site)
    days=pd.concat(dates,ignore_index=True);sites=pd.concat(plant,ignore_index=True)
    days.to_csv(TABLES/"fate_by_day.csv.gz",index=False);sites.to_csv(TABLES/"fate_by_plant.csv",index=False)
    gen=np.random.default_rng(176)
    bp=gen.integers(0,33,size=(6000,33));bn=gen.integers(0,28,size=(6000,28))
    output=[]
    for model,df in sites.groupby("model"):
        cols=FATES+["total"];pos=df.loc[df.ebpr.eq(1),cols].to_numpy();neg=df.loc[df.ebpr.eq(0),cols].to_numpy()
        obs=pos.mean(axis=0)-neg.mean(axis=0);boot=pos[bp].mean(axis=1)-neg[bn].mean(axis=1)
        for j,k in enumerate(cols):
            lo,hi=np.quantile(boot[:,j],[.025,.975])
            output.append(dict(model=model,component=k,contrast=obs[j],lo=lo,hi=hi))
    pd.DataFrame(output).to_csv(TABLES/"fate_group_contrasts.csv",index=False)
    return checks


def plant_pair_weights(n_positive,n_negative,reps=50000):
    rng=np.random.default_rng(925)
    p=rng.multinomial(n_positive,np.full(n_positive,1/n_positive),size=reps)/n_positive
    n=rng.multinomial(n_negative,np.full(n_negative,1/n_negative),size=reps)/n_negative
    return p,n


def paired_bootstrap(mat,weights):
    p,n=weights
    return np.einsum("bi,ij,bj->b",p,mat,n,optimize=True)


def interaction():
    data=pd.read_csv(OUT/"external_matched_plants.csv")
    allrows=[]; transitions=[]; models=["PairedCountryContrast","CountryContrastMeanViews","CountryWorst",
            "CountryWorst+prior","LogisticRidge","OriginalPaperMarkers","PAO_sum_calibrated","CountryMeanLoss"]
    for tax,part in data.groupby("taxonomy"):
        vals=[]; orders=[]
        for name in models:
            z=part[part.model.eq(name)].sort_values(["ebpr","SampleSite"])
            order=tuple(z.SampleSite);orders.append(order)
            val=z[["AS","IWW"]].to_numpy()
            pos=val[z.ebpr.eq(1)];neg=val[z.ebpr.eq(0)]
            delta=pos[:,None,:]-neg[None,:,:]
            concord=(delta>0).astype(float)+.5*(delta==0)
            vals.append(concord[:,:,0]-concord[:,:,1])
            move=vals[-1]
            transitions.append(dict(taxonomy=tax,model=name,gain=np.maximum(move,0).mean(),
                loss=np.maximum(-move,0).mean(),net=move.mean(),both_correct=(concord.min(axis=2)).mean(),
                both_reversed=(1-concord.max(axis=2)).mean(),pairs=len(pos)*len(neg)))
        assert len(set(orders))==1
        weights=plant_pair_weights(len(pos),len(neg))
        diffs=[]
        for i,name in enumerate(models):
            diffs.append(paired_bootstrap(vals[i],weights))
        for i,name in enumerate(models):
            for j,other in enumerate(models):
                if i>=j: continue
                boot=diffs[i]-diffs[j];lo,hi=np.quantile(boot,[.025,.975])
                allrows.append(dict(taxonomy=tax,model=name,reference=other,
                                    delta_delta=vals[i].mean()-vals[j].mean(),lo=lo,hi=hi))
    pd.DataFrame(allrows).to_csv(TABLES/"medium_interactions.csv",index=False)
    pd.DataFrame(transitions).to_csv(TABLES/"rank_transitions.csv",index=False)


if __name__=="__main__":
    TABLES.mkdir(parents=True,exist_ok=True)
    source=outcome_counts()
    errors=analyze();interaction()
    (TABLES/"partition_verification.json").write_text(json.dumps(dict(source=source,max_error=errors),indent=2),encoding="utf8")
    print("Daily additive identity",errors,flush=True)
