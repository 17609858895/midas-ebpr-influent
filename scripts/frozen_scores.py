"""Export single-assay frozen scores fitted on the 236 non-Danish plants and verify them."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from process_models import OUT,GUILD,load_data,selected_genera,mean_scale,features,score_model,MODELS


def apply_bundle(counts,assay,package,model):
    """Input columns must be aligned to package['taxonomy']; rows are 10,000-read libraries."""
    ix=package["selected"]
    arr=np.asarray(counts)
    if not np.all(arr.sum(axis=1)==10000):
        raise ValueError("The frozen scores use libraries standardized to 10,000 reads.")
    z=(np.sqrt(arr[:,ix]/10000.)-package["mean"][assay])/package["scale"]
    if model=="CountryWorst+prior":
        raw=np.sqrt(arr[:,package["guild"]].sum(axis=1)/10000.)
        z0=4*(raw-package["prior_mean"][assay])/package["prior_scale"].item()
        z=np.column_stack([z,z0])
    return z @ package[model+"_weight"] + package[model+"_intercept"].item()


def main():
    dat=load_data(10000);frame=dat.meta;ix=np.flatnonzero(frame.primary&frame.Country.ne("Denmark"))
    ids=selected_genera(dat,ix);guild=np.flatnonzero(np.isin(dat.taxa,GUILD))
    raw=dat.counts[:,ix]
    mu,sd=mean_scale(np.sqrt(raw[:,:,ids]/10000.))
    pm,ps=mean_scale(np.sqrt(raw[:,:,guild].sum(axis=2,keepdims=True)/10000.))
    y=frame.ebpr.to_numpy()[ix];c=frame.Country.to_numpy()[ix]
    params=json.loads((OUT/"external_training_parameters.json").read_text(encoding="utf8"))
    design=features(dat,ix,np.array([],dtype=int))
    pack={"taxonomy":dat.taxa,"selected":ids,"guild":guild,"mean":mu[:,0,:],"scale":sd,"prior_mean":pm[:,0,0],
          "prior_scale":ps,"assays":np.asarray(["V13","V4"]),"training_wwtp":frame.WWTP_id.iloc[ix].to_numpy(str)}
    names=["CountryWorst+prior","CountryWorst","LogisticRidge","PairedCountryContrast","CountryContrastMeanViews"]
    pred=pd.read_csv(OUT/"external_event_predictions.csv.gz").query("taxonomy=='species_bridge'")
    event_ids=pd.read_csv(OUT/"external_events.csv").SampleID_replicates
    ext=np.load(OUT/"external_genera.npz")["species_bridge"]
    checks=[]
    for name in names:
        space=MODELS.get(name,("contrast","full"))[1]
        x=design[space][0]
        width=x.shape[2]
        probe=np.vstack([np.zeros(width),np.eye(width)])
        both=np.stack([probe,probe])
        vals=score_model(name,params[name],{space:(x,both)},y,c,{})[0]
        pack[name+"_intercept"]=np.asarray(vals[0])
        pack[name+"_weight"]=vals[1:]-vals[0]
        score=apply_bundle(ext,0,pack,name)
        ref=pred[pred.model.eq(name)].set_index("SampleID_replicates").loc[event_ids,"score"].to_numpy()
        diff=np.max(np.abs(score-ref))
        assert diff<1e-7
        checks.append(dict(model=name,max_external_absolute_difference=diff,events=len(ref)))
    np.savez_compressed(OUT/"frozen_non_Danish_models.npz",**pack)
    pd.DataFrame(checks).to_csv(OUT/"frozen_score_checks.csv",index=False)
    print(pd.DataFrame(checks).to_string(index=False))

if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
