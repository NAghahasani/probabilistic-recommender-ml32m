"""Make small validation-only prediction examples after a completed main run."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from large_data import prepare_data
from features import build_movie_features
from run_experiments import make_model, restore_model, write_json
from evaluation import predict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="results/ml32m")
    args=parser.parse_args()
    output=Path(args.output_dir)
    results=json.loads((output/"results.json").read_text(encoding="utf-8"))
    run=json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))
    config=run["config"]
    torch.set_num_threads(config["threads"])
    data=prepare_data(config["data_dir"],seed=config["seed"],strategy=config["split"],max_users=config["max_users"])
    features=torch.from_numpy(build_movie_features(data.movies).matrix)
    np.savez_compressed(output/"id_maps.npz",user_ids=data.user_ids,movie_ids=data.movies.movieId.to_numpy(dtype=np.int32))
    candidates=data.validation[data.train_item_counts[data.items[data.validation]]>0]
    users,starts,counts=np.unique(data.users[candidates],return_index=True,return_counts=True)
    selected=np.flatnonzero(counts>=5)[:25]
    indices=[];positions=[]
    width=40
    for row,index in enumerate(selected):
        rows=candidates[starts[index]:starts[index]+min(int(counts[index]),width)]
        indices.extend(rows);positions.extend((row,col) for col in range(len(rows)))
    indices=np.array(indices,dtype=np.int32)
    labels=np.full((len(selected),width),np.nan)
    for (row,col),rating in zip(positions,data.ratings[indices]): labels[row,col]=rating
    tables={"observed_stars":labels.tolist()}
    example_rows=[]
    for kind in ["binary","ordinal","feature_ordinal"]:
        t=results["selection"][kind]["traits"]
        f=features if kind=="feature_ordinal" else None
        model=make_model(kind,t,data,features.shape[1] if f is not None else 0,config["seed"])
        restore_model(output/"checkpoints"/f"{kind}_t{t}.npz",model)
        predictions=predict(model,data,indices,features=f,batch_size=config["batch_size"])
        matrix=np.full_like(labels,np.nan)
        for (row,col),value in zip(positions,predictions["scores"]): matrix[row,col]=value
        tables[kind]=matrix
        if kind=="feature_ordinal":
            for idx,predicted in zip(indices[:15],predictions["scores"][:15]):
                example_rows.append({"user_id":int(data.user_ids[data.users[idx]]),"movie_id":int(data.movies.movieId.iloc[data.items[idx]]),"title":str(data.movies.title.iloc[data.items[idx]]),"observed_stars":float(data.ratings[idx]),"predicted_stars":float(predicted),"partition":"validation"})
    for name,first,second,vmin,vmax in [("binary_examples",tables["binary"],np.where(np.isfinite(labels),(labels>=3).astype(float),np.nan),0,1),("star_examples",tables["feature_ordinal"],labels,.5,5)]:
        fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
        for ax,matrix,title in zip(axes,[first,second],["Predicted","Observed"]):
            im=ax.imshow(np.ma.masked_invalid(matrix),aspect="auto",vmin=vmin,vmax=vmax,cmap="viridis")
            ax.set_xlabel("Held-out rating position within each user's list")
            ax.set_title(title)
        axes[0].set_ylabel("First 25 eligible validation users")
        fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label="Like probability / label" if vmin==0 else "Stars")
        fig.suptitle("Validation-only illustration; blank cells have no example")
        fig.savefig(output/"figures"/(name+".png"),dpi=160,bbox_inches="tight");plt.close(fig)
    write_json(output/"prediction_examples.json",example_rows)
    print("Saved validation-only prediction examples and heatmaps.")


if __name__=="__main__":main()
