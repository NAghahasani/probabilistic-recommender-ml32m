"""Reproduce Chapter 5 on all locally supplied MovieLens 32M observations.

Run ``python run_experiments.py --help``. Every output directory records source
hashes, split hashes, exact configuration, software versions and model histories.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import os
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from large_data import prepare_data
from models import BinaryRecommender, OrdinalRecommender, FeatureOrdinalRecommender
from training import fit_minibatch
from features import build_movie_features
from evaluation import predict, summarize_predictions, cold_start_table, fast_user_ndcg, bootstrap_difference


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_model(path, model):
    np.savez_compressed(path, **{name:tensor.detach().cpu().numpy() for name,tensor in model.state_dict().items()})


def restore_model(path, model):
    with np.load(path, allow_pickle=False) as state:
        model.load_state_dict({name:torch.from_numpy(state[name]) for name in state.files}, strict=True)
    model.eval()
    return model


def make_model(kind, traits, data, feature_dim=0, seed=42):
    torch.manual_seed(seed)
    args = (len(data.user_ids),len(data.movies),traits)
    if kind == "binary": return BinaryRecommender(*args)
    if kind == "ordinal": return OrdinalRecommender(*args)
    return FeatureOrdinalRecommender(*args,feature_dim)


def baseline_metrics(data, indices):
    train_ratings = data.ratings[data.train]
    global_mean = float(train_ratings.mean())
    global_like = float((train_ratings>=3).mean())
    sums = np.zeros(len(data.movies))
    for start in range(0,len(data.train),250000):
        rows=data.train[start:start+250000]
        sums += np.bincount(data.items[rows],weights=data.ratings[rows],minlength=len(data.movies))
    item_mean = (sums+10*global_mean)/(data.train_item_counts+10)
    users, ratings, items = data.users[indices],data.ratings[indices],data.items[indices]
    result={}
    for name,scores in [("global_mean",np.full(len(indices),global_mean)),("shrunk_movie_mean",item_mean[items])]:
        _, values=fast_user_ndcg(users,ratings,scores)
        result[name]={"mae":float(np.abs(scores-ratings).mean()),"rmse":float(np.sqrt(np.square(scores-ratings).mean())),"ndcg5":float(values.mean())}
    result["always_like"]={"accuracy":float((ratings>=3).mean())}
    result["train_like_probability"]={"probability":global_like,"brier":float(np.square(global_like-(ratings>=3)).mean())}
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",default="ml-32m")
    parser.add_argument("--output-dir",default="results/ml32m")
    parser.add_argument("--traits",type=int,nargs="+",default=[0,1,2,4,8,16])
    parser.add_argument("--epochs",type=int,default=6)
    parser.add_argument("--batch-size",type=int,default=131072)
    parser.add_argument("--lr",type=float,default=.02)
    parser.add_argument("--reg-scale",type=float,default=5.)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--split",choices=["random","temporal"],default="random")
    parser.add_argument("--max-users",type=int,default=None,help="Development only: first N users, labelled as a subset")
    parser.add_argument("--skip-ablations",action="store_true")
    parser.add_argument("--skip-anchors",action="store_true")
    parser.add_argument("--bootstrap-draws",type=int,default=1000)
    parser.add_argument("--resume",action="store_true",help="Reuse checkpoints only when the complete run identity matches")
    args=parser.parse_args(argv)
    if args.epochs<1 or args.batch_size<1 or args.threads<1 or any(t<0 for t in args.traits) or not args.traits:
        parser.error("epochs, batch size and threads must be positive; traits must be nonnegative")
    output=Path(args.output_dir);output.mkdir(parents=True,exist_ok=True)
    (output/"checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(args.threads)
    began=time.perf_counter()
    print("Preparing and verifying data...",flush=True)
    data=prepare_data(args.data_dir,seed=args.seed,strategy=args.split,max_users=args.max_users)
    full_features=build_movie_features(data.movies)
    features=torch.from_numpy(full_features.matrix)
    write_json(output/"data_manifest.json",data.manifest)
    write_json(output/"feature_schema.json",{"names":full_features.names,"movie_ids":full_features.movie_ids})
    config={key:value for key,value in vars(args).items() if key not in ["resume","output_dir"]}
    try: commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    identity={"config":config,"data_sha256":data.manifest["sha256"],"split_sha256":{name:data.manifest[name+"_indices_sha256"] for name in ["train","validation","test"]},"source_sha256":source_hashes}
    identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    meta_path=output/"run_manifest.json"
    if meta_path.exists():
        previous=json.loads(meta_path.read_text(encoding="utf-8"))
        if not args.resume or previous["identity_sha256"]!=identity_hash:
            raise ValueError("Output already contains a different run. Use a new output directory or an exactly matching --resume.")
    write_json(meta_path,{**identity,"identity_sha256":identity_hash,"git_base_commit":commit,"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__,"device":"cpu","threads":args.threads,"status":"running"})
    print(f"Rows={data.manifest['used_rows']:,}; users={len(data.user_ids):,}; split={data.manifest['split_counts']}",flush=True)
    seen_validation=data.validation[data.train_item_counts[data.items[data.validation]]>0]
    seen_test=data.test[data.train_item_counts[data.items[data.test]]>0]
    results={"validation":{},"test":{},"selection":{},"cold_start":{},"baselines":{},"ablations":{}}
    results["baselines"]["validation_seen"]=baseline_metrics(data,seen_validation)
    results["baselines"]["test_seen"]=baseline_metrics(data,seen_test)

    def fit_or_restore(name,kind,t,feature_table=None,anchors=None):
        model=make_model(kind,t,data,0 if feature_table is None else feature_table.shape[1],args.seed)
        checkpoint=output/"checkpoints"/(name+".npz")
        history_path=output/(name+"_history.json")
        if checkpoint.exists() and history_path.exists():
            restore_model(checkpoint,model)
            details=json.loads(history_path.read_text(encoding="utf-8"))
            model.training_history=details["history"];model.best_epoch=details["best_epoch"]
        else:
            print(f"Training {name}",flush=True)
            fit_minibatch(model,data,epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,reg_scale=args.reg_scale,seed=args.seed,features=feature_table,anchor_movies=anchors)
            save_model(checkpoint,model)
            write_json(history_path,{"best_epoch":model.best_epoch,"history":model.training_history,"epoch_selection_validation_rows":model.epoch_selection_validation_rows})
        return model

    # Hyperparameter comparisons access validation only.
    for kind in ["binary","ordinal","feature_ordinal"]:
        table=[]
        for t in args.traits:
            name=f"{kind}_t{t}"
            f=features if kind=="feature_ordinal" else None
            model=fit_or_restore(name,kind,t,f)
            predictions=predict(model,data,seen_validation,features=f,batch_size=args.batch_size)
            metrics,_=summarize_predictions(data,seen_validation,predictions)
            metrics.update(traits=t,best_epoch=model.best_epoch)
            table.append(metrics)
            print(name,metrics,flush=True)
            if kind!="binary":
                write_json(output/(name+"_thresholds.json"),model.get_thresholds().detach().numpy().tolist())
            del predictions,model
        results["validation"][kind]=table
        # A single predeclared selector: maximize observed-item NDCG@5.
        best=max(table,key=lambda row:row["ndcg5"])
        results["selection"][kind]={"traits":best["traits"],"criterion":"validation_seen_ndcg5","best_epoch":best["best_epoch"]}
        write_json(output/"results.partial.json",results)

    # The models are now locked. Test scores never affect selection or fitting.
    ndcg_by_kind={}
    for kind,selected in results["selection"].items():
        t=selected["traits"]
        f=features if kind=="feature_ordinal" else None
        model=fit_or_restore(f"{kind}_t{t}",kind,t,f)
        predictions=predict(model,data,seen_test,features=f,batch_size=args.batch_size)
        metrics,user_ndcg=summarize_predictions(data,seen_test,predictions)
        results["test"][kind]={**metrics,"traits":t}
        ndcg_by_kind[kind]=user_ndcg
        if kind=="binary":
            y=data.ratings[seen_test]>=3; p=predictions["like_probs"]
            calibration=[]
            for lo in np.arange(0,1,.1):
                mask=(p>=lo)&(p<(lo+.1)) if lo<.9 else (p>=lo)&(p<=1)
                calibration.append({"lower":float(lo),"count":int(mask.sum()),"predicted":float(p[mask].mean()) if mask.any() else None,"observed":float(y[mask].mean()) if mask.any() else None})
            results["calibration"]=calibration
        del predictions
        if kind!="binary":
            all_predictions=predict(model,data,data.test,features=f,batch_size=args.batch_size)
            results["test"][kind+"_all"],_=summarize_predictions(data,data.test,all_predictions)
            results["cold_start"][kind]=cold_start_table(data,data.test,all_predictions)
            del all_predictions
        del model
    for before,after in [("binary","ordinal"),("ordinal","feature_ordinal")]:
        users_a,a=ndcg_by_kind[before];users_b,b=ndcg_by_kind[after]
        if not np.array_equal(users_a,users_b): raise ValueError("Paired user IDs do not match")
        results.setdefault("uncertainty",{})[after+"_minus_"+before]=bootstrap_difference(a,b,args.seed,args.bootstrap_draws)

    if not args.skip_ablations:
        t=results["selection"]["feature_ordinal"]["traits"]
        for label,year,genre in [("constant_only",False,False),("constant_year",True,False),("constant_genres",False,True)]:
            feature_data=build_movie_features(data.movies,include_year=year,include_genres=genre)
            f=torch.from_numpy(feature_data.matrix)
            model=fit_or_restore(f"ablation_{label}_t{t}","feature_ordinal",t,f)
            predictions=predict(model,data,seen_validation,features=f,batch_size=args.batch_size)
            metrics,_=summarize_predictions(data,seen_validation,predictions)
            results["ablations"][label]={**metrics,"traits":t,"feature_dim":f.shape[1],"partition":"validation_seen"}
            del model,predictions
        results["ablations"]["constant_year_genres"]={**next(row for row in results["validation"]["feature_ordinal"] if row["traits"]==t),"feature_dim":features.shape[1],"partition":"validation_seen"}

    if not args.skip_anchors:
        ids=data.movies.movieId.to_numpy()
        anchors=[]
        for pattern,coords in [("Mulholland Drive",[1.,0.]),("Usual Suspects",[0.,1.])]:
            matching=np.flatnonzero(data.movies.title.str.contains(pattern,case=False,regex=False,na=False).to_numpy() & (data.train_item_counts>0))
            if len(matching): anchors.append((int(matching[0]),coords))
        if len(anchors)==2:
            model=fit_or_restore("binary_anchored_t2","binary",2,anchors=anchors)
            np.savez_compressed(output/"trait_space.npz",traits=model.movie_trait.weight.detach().numpy(),counts=data.train_item_counts,movie_ids=ids,titles=data.movies.title.to_numpy(dtype=str),anchors=np.array([x[0] for x in anchors]))
            results["anchors"]=[{"movie_id":int(ids[idx]),"title":str(data.movies.title.iloc[idx]),"coordinates":coords} for idx,coords in anchors]

    # Equal-dimension cold-start diagnostic, independent of the selected dimensions.
    fixed_t=16 if 16 in args.traits else max(args.traits)
    results["cold_start_fixed_traits"]={"traits":fixed_t}
    for kind in ["ordinal","feature_ordinal"]:
        f=features if kind=="feature_ordinal" else None
        model=fit_or_restore(f"{kind}_t{fixed_t}",kind,fixed_t,f)
        predictions=predict(model,data,data.test,features=f,batch_size=args.batch_size)
        results["cold_start_fixed_traits"][kind]=cold_start_table(data,data.test,predictions)
        del model,predictions
    results["elapsed_seconds"]=time.perf_counter()-began
    results["notes"]=["All source observations used unless manifest explicitly marks a subset.","MAP point estimates; not EP posterior inference.","Per-user random rating completion is not a future-deployment evaluation.","NDCG uses linear star gains and held-out rated candidates only.","Dimension selection maximizes complete seen-validation NDCG; epoch selection minimizes NLL on a fixed validation subsample.","Bootstrap intervals reflect test-user sampling conditional on this seed and split, not training-seed uncertainty.","Ablations are descriptive validation analyses; the locked test comparisons are not reselected afterward."]
    write_json(output/"results.json",results)
    manifest=json.loads(meta_path.read_text(encoding="utf-8"));manifest.update(status="complete",elapsed_seconds=results["elapsed_seconds"]);write_json(meta_path,manifest)
    from reporting import generate_report
    generate_report(output)
    print(f"Completed in {results['elapsed_seconds']/60:.1f} minutes: {output.resolve()}",flush=True)
    return results


if __name__=="__main__":
    main()
