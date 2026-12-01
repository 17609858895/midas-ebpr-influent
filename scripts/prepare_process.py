"""Rebuild the paired EBPR analysis cohort from the original MiDAS 4 deposit."""
from pathlib import Path
import hashlib
import os

import numpy as np
import pandas as pd
from scipy import sparse

STUDY = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("MIDAS4_DATA", STUDY.parent / "Figshare原始数据包" / "Dueholm2021a_data"))
OUT = STUDY / "results"
REGIONS = ("V13", "V4")
LABELS = {"C,N,DN": 0, "C,N,DN,P": 1}


def seed_for(library):
    return int.from_bytes(hashlib.sha256(f"2049/{library}".encode()).digest()[:8], "little")


def read_assay(region, wanted, taxa, vocabulary):
    path = RAW / f"{region}_ASVtab.txt"
    headers = pd.read_csv(path, sep="\t", nrows=0).columns
    available = [name for name in headers[1:] if name in wanted]
    use = [headers[0], *available]
    blocks, groups = [], []
    for data in pd.read_csv(path, sep="\t", usecols=use, chunksize=1000, index_col=0,
                            dtype={name: np.int32 for name in available}):
        blocks.append(sparse.csr_matrix(data[available].to_numpy(dtype=np.int32)))
        groups.extend(vocabulary.get_indexer(taxa.reindex(data.index).fillna("unclassified")))
    table = sparse.vstack(blocks, format="csc").T.tocsr()
    groups = np.array(groups)
    assert (groups >= 0).all()
    depth = np.asarray(table.sum(axis=1)).ravel()
    matrices = {}
    for cutoff in (10000, 5000):
        selected = np.flatnonzero(depth >= cutoff)
        out = np.zeros((len(selected), len(vocabulary)), dtype=np.uint16)
        for row, i in enumerate(selected):
            start, stop = table.indptr[i:i + 2]
            counts = table.data[start:stop].astype(np.int64)
            draw = np.random.default_rng(seed_for(available[i])).multivariate_hypergeometric(counts, cutoff)
            tax_ids = groups[table.indices[start:stop]]
            out[row] = np.bincount(tax_ids, weights=draw, minlength=len(vocabulary))
        assert (out.sum(axis=1) == cutoff).all()
        matrices[cutoff] = (pd.Index(np.asarray(available)[selected]), out)
    return matrices


def main():
    OUT.mkdir(exist_ok=True)
    seq = pd.read_csv(RAW / "2020-07-03_Sequencing_metadata.txt", sep="\t", keep_default_na=False)
    plants = pd.read_csv(RAW / "DataS1_210413.txt", sep="\t", encoding="latin1", keep_default_na=False)
    fields = ["WWTP_id", "Country", "Continent", "Plant_type", "Process_type", "Temp_degC", "ClimateZone", "ind_merged"]
    plants = plants.loc[plants.Plant_type.eq("Activated sludge") & plants.Process_type.isin(LABELS), fields]
    samples = seq.merge(plants, on="WWTP_id", how="inner", validate="many_to_one")
    samples["ebpr"] = samples.Process_type.map(LABELS)
    taxa = {}
    for region in REGIONS:
        ann = pd.read_csv(RAW / f"{region}ASV_vs_MiDAS_4.8.sintax", sep="\t", header=None,
                          usecols=[0, 3], names=["id", "accepted"], keep_default_na=False, index_col="id")
        taxa[region] = ann.accepted.str.extract(r"(?:^|,)g:([^,]+)", expand=False).fillna("unclassified")
    vocab = pd.Index(sorted(set().union(*(series.unique() for series in taxa.values()))))
    db = {}
    for region in REGIONS:
        db[region] = read_assay(region, set(samples[region + "_seq_id"]), taxa[region], vocab)
        print(f"{region}: read deposit", flush=True)
    for cutoff in (10000, 5000):
        valid = np.logical_and.reduce([samples[r + "_seq_id"].isin(db[r][cutoff][0]) for r in REGIONS])
        frame = samples[valid].sort_values(["WWTP_id", "Sample_id"]).reset_index(drop=True)
        frame["primary"] = ~frame.WWTP_id.duplicated()
        assert frame.Sample_id.is_unique and frame.WWTP_id.ne("").all() and frame.Country.ne("").all()
        mats = {r: db[r][cutoff][1][db[r][cutoff][0].get_indexer(frame[r + "_seq_id"])] for r in REGIONS}
        # Drop reference columns with no counts before storage. Model filters are learned within training folds.
        seen = (mats["V13"].sum(axis=0) + mats["V4"].sum(axis=0)) > 0
        np.savez_compressed(OUT / f"genera_{cutoff}.npz", taxa=vocab.to_numpy(str)[seen],
                            **{r: m[:, seen] for r, m in mats.items()})
        frame.to_csv(OUT / f"samples_{cutoff}.csv", index=False, encoding="utf-8-sig")
        primary = frame[frame.primary]
        tab = pd.crosstab(primary.Country, primary.ebpr)
        print(cutoff, len(frame), len(primary), primary.ebpr.sum(), tab.shape[0], (tab.min(axis=1) > 0).sum(), flush=True)


if __name__ == "__main__":
    main()
