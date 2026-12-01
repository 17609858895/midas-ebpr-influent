"""External single-assay assessment in the Danish BioP/ChemP study (Vestergaard et al.)."""
from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits
from process_models import OUT, ROOT, Data, features, load_data, score_model
from prepare_process import RAW

SOURCE = ROOT / "external_sources"
PAPER = "https://media.springernature.com/full/springer-static/esm/art%3A10.1186%2Fs40793-024-00604-2/MediaObjects/"
GITHUB = ("https://raw.githubusercontent.com/SofieZacho/mfd-wwtp-microbiota/"
          "279ca42fe0b4745823df47c93d511cb5cfb12663/data/")
URLS = {"dk_S1.xlsx": PAPER+"40793_2024_604_MOESM2_ESM.xlsx",
        "dk_S2.xlsx": PAPER+"40793_2024_604_MOESM3_ESM.xlsx",
        "dk_counts.tar.gz": GITHUB+"compressed_ASV_table.tar.gz",
        "dk_5_2.sintax": GITHUB+"ASVs_combined_MiDAS5.2.R1.sintax"}
NAMES = ["CountryWorst+prior", "CountryWorst", "LogisticRidge", "OriginalPaperMarkers",
         "PAO_sum_calibrated","CountryMeanLoss","Ridge+prior","CountryMeanLoss+prior",
         "PairedCountryContrast","CountryContrastMeanViews","CountryContrastNoShrink","PooledContrast"]


def ensure_sources():
    import requests
    SOURCE.mkdir(exist_ok=True)
    hashes = {}
    for name,url in URLS.items():
        path = SOURCE/name
        if not path.exists():
            result = requests.get(url,timeout=90)
            result.raise_for_status()
            path.write_bytes(result.content)
        hashes[name] = {"url":url,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT/"external_input_hashes.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")


def prepare():
    ensure_sources()
    cohort = load_data(10000)
    meta = pd.read_excel(SOURCE/"dk_S1.xlsx")
    sites = pd.read_excel(SOURCE/"dk_S2.xlsx")
    assert sites.SampleSite.is_unique and meta.SampleID.is_unique
    meta = meta.drop(columns=["Design","Region"]).merge(sites[["SampleSite","Region","Design"]],
        on="SampleSite",validate="many_to_one")
    meta = meta[meta.Design.isin(["BioP","ChemP"]) & meta.SampleContent.isin(["AS","IWW"])].copy()
    meta["ebpr"] = meta.Design.eq("BioP").astype(int)
    event_fields = ["SampleSite","SampleDate","SampleContent","Region","Design","ebpr"]
    assert not meta["SampleID_replicates"].isna().any()
    assert meta.groupby("SampleID_replicates")[event_fields].nunique().max().max() == 1
    meta = meta.sort_values(["SampleID_replicates","SampleID"]).reset_index(drop=True)
    events = meta.drop_duplicates("SampleID_replicates").set_index("SampleID_replicates")
    events["libraries"] = meta.groupby("SampleID_replicates").size()
    ann = pd.read_csv(SOURCE/"dk_5_2.sintax",sep="\t",header=None,usecols=[0,3],
                      names=["id","accepted"],keep_default_na=False,index_col="id")
    genus = ann.accepted.str.extract(r"(?:^|,)g:([^,]+)",expand=False).fillna("unclassified")
    species = ann.accepted.str.extract(r"(?:^|,)s:([^,]+)",expand=False)
    ref = pd.read_csv(RAW/"tax_complete.csv")
    pairs = ref[["Species","Genus"]].drop_duplicates().dropna()
    unique_species = pairs[~pairs.Species.duplicated(keep=False)].set_index("Species").Genus
    specific = species.map(unique_species)
    old_names = set(ref.Genus.unique())
    named = genus.where(genus.isin(old_names),"unclassified")
    chosen = specific.fillna(named)
    vocab = pd.Index(cohort.taxa)
    fallback = vocab.get_loc("unclassified")
    def encode(labels):
        ix = vocab.get_indexer(labels)
        return np.where(ix >= 0,ix,fallback)
    crosswalk = pd.DataFrame({"genus_5_2":genus, "species_5_2":species,
                              "genus_4_8":chosen, "matched_species":specific.notna()})
    crosswalk.to_csv(OUT/"external_taxon_crosswalk.csv.gz",index_label="id")
    blocks, ids = [],[]
    with tarfile.open(SOURCE/"dk_counts.tar.gz") as tar:
        with tar.extractfile("ASV_table_combined.tsv") as member:
            cols = pd.read_csv(member,sep="\t",nrows=0).columns
        targets = [i for i in cols if i in set(meta.SampleID)]
        assert set(targets) == set(meta.SampleID)
        with tar.extractfile("ASV_table_combined.tsv") as member:
            chunks = pd.read_csv(member,sep="\t",index_col=0,usecols=[cols[0],*targets],
                                 chunksize=900,dtype={c:np.int32 for c in targets})
            for frame in chunks:
                blocks.append(sparse.csr_matrix(frame[targets].to_numpy(np.int32)))
                ids.extend(frame.index)
    assert pd.Index(ids).is_unique and pd.Index(ids).isin(ann.index).all()
    matrix = sparse.vstack(blocks,format="csc").T.tocsr()
    event_index = events.index.get_indexer(meta.set_index("SampleID").loc[targets,"SampleID_replicates"])
    merging = sparse.csr_matrix((np.ones(len(targets),dtype=np.int32),(event_index,np.arange(len(targets)))),
                                shape=(len(events),len(targets)))
    reads = (merging @ matrix).tocsr()
    depth = np.asarray(reads.sum(axis=1)).ravel()
    ix = np.flatnonzero(depth >= 10000)
    events = events.iloc[ix].copy()
    groups = {"species_bridge":encode(chosen.reindex(ids)), "same_names":encode(named.reindex(ids))}
    specific_match = specific.reindex(ids).notna().to_numpy()
    results = {k:np.zeros((len(ix),len(vocab)),dtype=np.uint16) for k in groups}
    events["reads_pooled"] = depth[ix]
    species_fraction = []
    for k,i in enumerate(ix):
        start,end = reads.indptr[i:i+2]
        a = reads.data[start:end].astype(np.int64)
        cols = reads.indices[start:end]
        tag = str(events.index[k])
        seed = int.from_bytes(hashlib.sha256(("2049/"+tag).encode()).digest()[:8],"little")
        draw = np.random.default_rng(seed).multivariate_hypergeometric(a,10000)
        for key,g in groups.items():
            results[key][k] = np.bincount(g[cols],weights=draw,minlength=len(vocab))
        species_fraction.append(draw[specific_match[cols]].sum()/10000)
    events["shared_species_fraction"] = species_fraction
    for key,v in results.items():
        assert (v.sum(axis=1) == 10000).all()
        events["mapped_"+key] = 1 - v[:,fallback]/10000
    events = events[event_fields+["libraries","reads_pooled","shared_species_fraction","mapped_species_bridge","mapped_same_names"]]
    events.to_csv(OUT/"external_events.csv",encoding="utf-8-sig")
    np.savez_compressed(OUT/"external_genera.npz",**results)
    print("Danish events",len(events),"sites",events.SampleSite.nunique(),flush=True)


def danish_predictions():
    from process_models import model_grid, by_country
    from sklearn.model_selection import GroupKFold
    data = load_data(10000)
    events = pd.read_csv(OUT/"external_events.csv")
    train = np.flatnonzero(data.meta.primary & data.meta.Country.ne("Denmark"))
    y = data.meta.ebpr.to_numpy()
    country = data.meta.Country.to_numpy()
    assert "Denmark" not in set(country[train])
    # Tune only on the 25 non-Danish countries. Reuse the fixed primary features and model grid.
    inner = []
    for a,b in GroupKFold(3).split(train,groups=country[train]):
        fit,hold = train[a],train[b]
        inner.append((fit,hold,features(data,fit,hold)))
    selected = {}
    for name in NAMES:
        grid = model_grid(name,{})
        if len(grid)==1:
            selected[name]=grid[0]
            continue
        performance = []
        for val in grid:
            rows = []
            for fit,hold,design in inner:
                s = score_model(name,val,design,y[fit],country[fit],{})
                rows.extend(by_country(y[hold],country[hold],s))
            performance.append(np.mean([d["robust"] for d in rows]))
        selected[name] = grid[int(np.argmax(performance))]
    (OUT/"external_training_parameters.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    # The wrapper reuses existing fold transforms. Only the V1–V3 output is produced and evaluated.
    preds = []
    with np.load(OUT/"external_genera.npz") as pkg:
        for method in pkg.files:
            arr = pkg[method]
            concat = np.concatenate([data.counts[:,train],np.broadcast_to(arr,(2,*arr.shape))],axis=1)
            union = Data(pd.DataFrame(),concat,data.taxa,10000)
            design = features(union,np.arange(len(train)),np.arange(len(train),concat.shape[1]))
            for name in NAMES:
                record = events.copy()
                record["model"],record["taxonomy"] = name,method
                record["score"] = score_model(name,selected[name],design,y[train],country[train],{})[0]
                preds.append(record)
    pred = pd.concat(preds,ignore_index=True)
    pred.to_csv(OUT/"external_event_predictions.csv.gz",index=False)
    return pred


def roc_and_ci(inputs, contrasts, key):
    y = inputs.ebpr.to_numpy()
    names = [col for col in inputs if col not in ("ebpr","Region","SampleSite")]
    n1 = np.sum(y==1); n0 = np.sum(y==0)
    rng=np.random.default_rng(925)
    # Macro plant-level AUC and paired differences can be computed directly from classification margins.
    bp=rng.integers(0,n1,size=(3000,n1)); bn=rng.integers(0,n0,size=(3000,n0))
    distributions, point, output = {},{},[]
    for name in names:
        scores=inputs[name].to_numpy(); m=scores[y==1,None]-scores[None,y==0]
        c=(m>0)+.5*(m==0)
        boot=c[bp[:,:,None],bn[:,None,:]].mean(axis=(1,2))
        distributions[name],point[name] = boot,c.mean()
        output.append(dict(**key,measure=name,n=len(y),BioP=n1,ChemP=n0,auc=c.mean(),
                           lo=np.quantile(boot,.025),hi=np.quantile(boot,.975),ap=average_precision_score(y,scores)))
    for x,z in contrasts:
        delta=distributions[x]-distributions[z]
        output.append(dict(**key,measure=x+" minus "+z,n=len(y),BioP=n1,ChemP=n0,auc=point[x]-point[z],
                           lo=np.quantile(delta,.025),hi=np.quantile(delta,.975),ap=np.nan))
    return output


def evaluate(pred):
    summary,all_sites,paired_sites,regions=[],[],[],[]
    for (name,method),f in pred.groupby(["model","taxonomy"]):
        key=dict(model=name,taxonomy=method)
        # Average same-day events before taking the median across sampling dates; every site has one vote.
        daily=f.groupby(["SampleSite","Region","ebpr","SampleDate","SampleContent"],as_index=False).score.mean()
        sludge=f[f.SampleContent.eq("AS")].copy()
        sludge["day_or_event"]=sludge.SampleDate.fillna("undated/"+sludge.SampleID_replicates.astype(str))
        keys=["SampleSite","Region","ebpr"]
        medians=(sludge.groupby(keys+["day_or_event"]).score.mean().groupby(keys).median().rename("median"))
        first=(sludge.dropna(subset=["SampleDate"]).sort_values(["SampleSite","SampleDate","SampleID_replicates"])
               .groupby(keys).score.first().rename("first"))
        plant=pd.concat([medians,first],axis=1).reset_index()
        for measure in ("median","first"):
            summary+=roc_and_ci(plant[keys+[measure]].dropna(),[],dict(**key,cohort="all_sludge"))
        all_sites.append(plant.assign(**key))
        for region,part in plant.groupby("Region"):
            if part.ebpr.nunique()==2:
                regions.append(dict(**key,region=region,n=len(part),auc=roc_auc_score(part.ebpr,part["median"])))
        same=daily.pivot(index=["SampleSite","Region","ebpr","SampleDate"],columns="SampleContent",values="score").dropna()
        z=same.groupby(["SampleSite","Region","ebpr"])[["AS","IWW"]].median().reset_index()
        # Paired median changes preserve the alignment of the sampling dates.
        z["AS_minus_IWW"]=same.AS.sub(same.IWW).groupby(["SampleSite","Region","ebpr"]).median().to_numpy()
        summary+=roc_and_ci(z,[("AS","IWW")],dict(**key,cohort="matched_dates"))
        paired_sites.append(z.assign(**key))
    summary=pd.DataFrame(summary)
    summary.to_csv(OUT/"external_scores.csv",index=False)
    pd.concat(all_sites).to_csv(OUT/"external_plants.csv",index=False)
    pd.concat(paired_sites).to_csv(OUT/"external_matched_plants.csv",index=False)
    pd.DataFrame(regions).to_csv(OUT/"external_regions.csv",index=False)
    print(summary[(summary.taxonomy=="species_bridge") & summary.model.isin(
          ["CountryWorst+prior","OriginalPaperMarkers","PAO_sum_calibrated"])][
          ["model","cohort","measure","n","BioP","ChemP","auc","lo","hi"]].round(3).to_string(index=False),flush=True)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--rebuild",action="store_true")
    args=cli.parse_args()
    with threadpool_limits(limits=1):
        if args.rebuild or not (OUT/"external_genera.npz").exists():
            prepare()
        evaluate(danish_predictions())
