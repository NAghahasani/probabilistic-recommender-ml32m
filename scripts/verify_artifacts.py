"""Audit completed course artifacts, provenance, notebook execution and tests."""
from pathlib import Path
import hashlib
from html.parser import HTMLParser
import json
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/"results/ml32m"


class Assets(HTMLParser):
    def __init__(self):super().__init__();self.paths=[]
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key=="src" and value:self.paths.append(value)


def main():
    failures=[];checks=[]
    def check(ok,description):
        (checks if ok else failures).append(description)
    def load(name):return json.loads((OUTPUT/name).read_text(encoding="utf-8"))
    run,data,results=load("run_manifest.json"),load("data_manifest.json"),load("results.json")
    check(run["status"]=="complete","Run status is complete")
    check(data["is_full_dataset"] and data["used_rows"]==32000204,"All 32,000,204 MovieLens 32M rows used")
    check(sum(data["split_counts"].values())==data["used_rows"],"Split counts cover all source rows")
    check(all(data["provided_md5_verified"].get(name) for name in ["ratings.csv","movies.csv"]),"Both supplied source MD5 checks passed")
    for name,digest in run["source_sha256"].items():
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,"Executed source matches: "+name)
        check(hashlib.sha256((OUTPUT/"source_snapshot"/name).read_bytes()).hexdigest()==digest,"Source snapshot matches: "+name)
    for kind,rows in results["validation"].items():
        check([r["traits"] for r in rows]==run["config"]["traits"],"Complete configured dimension sweep: "+kind)
        selected=results["selection"][kind]["traits"]
        check(selected==max(rows,key=lambda row:row["ndcg5"])["traits"],"Selection follows validation-only criterion: "+kind)
        for row in rows:
            check(0<=row["ndcg5"]<=1 and 0<=row["accuracy"]<=1,"Metric ranges: "+kind+str(row["traits"]))
    check(len({results["test"][kind]["rows"] for kind in ["binary","ordinal","feature_ordinal"]})==1,"Locked test comparison uses identical row count")
    for kind in ["ordinal","feature_ordinal"]:
        check(sum(row["rows"] for row in results["cold_start_fixed_traits"][kind])==data["split_counts"]["test"],"Cold-item buckets cover every test rating: "+kind)
    for path in OUTPUT.glob("*_thresholds.json"):
        values=json.loads(path.read_text(encoding="utf-8"))
        check(len(values)==9 and values[4]==0 and all(a<b for a,b in zip(values,values[1:])),"Threshold ordering: "+path.name)
    for path in OUTPUT.glob("*_history.json"):
        record=json.loads(path.read_text(encoding="utf-8"));history=record["history"]
        check([h["epoch"] for h in history]==list(range(1,len(history)+1)),"Sequential training history: "+path.name)
        check(1<=record["best_epoch"]<=len(history),"Selected epoch exists: "+path.name)
        selected=history[record["best_epoch"]-1]["validation_nll"]
        check(selected<=min(h["validation_nll"] for h in history)+1e-5,"Restored epoch follows validation NLL: "+path.name)
    for name in ["part1_binary.ipynb","part2_stars_features.ipynb"]:
        nb=json.loads((ROOT/name).read_text(encoding="utf-8"));cells=nb["cells"]
        check(nb["metadata"]["course_run_identity"]==run["identity_sha256"],"Notebook run identity: "+name)
        codes=[c for c in cells if c["cell_type"]=="code"]
        check([c["execution_count"] for c in codes]==list(range(1,len(codes)+1)),"Notebook cells executed in order: "+name)
        check(not any(o.get("output_type")=="error" for c in codes for o in c["outputs"]),"No notebook error outputs: "+name)
        check(len({c["id"] for c in cells})==len(cells),"Notebook cell IDs unique: "+name)
    parser=Assets();parser.feed((OUTPUT/"report.html").read_text(encoding="utf-8"))
    check(all((OUTPUT/path).exists() for path in parser.paths if not path.startswith(("http:","https:","data:"))),"Offline report image assets resolve")
    from PIL import Image
    for path in (OUTPUT/"figures").glob("*.png"):
        with Image.open(path) as im:
            check(im.width>=500 and im.height>=300,"Presentation figure dimensions: "+path.name)
    for path in [ROOT/"README.md",*list((ROOT/"docs").glob("*.md"))]:
        for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",path.read_text(encoding="utf-8")):
            if not target.startswith(("http:","https:","#")):
                check((path.parent/target.split("#")[0]).exists(),"Documentation link: "+str(path.relative_to(ROOT))+" -> "+target)
    process=subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-v"],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    log=process.stdout
    (OUTPUT/"test_run.txt").write_text(log,encoding="utf-8")
    matches=re.findall(r"Ran (\d+) tests",log)
    check(process.returncode==0,"Complete local unittest suite passes")
    checkpoint_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUTPUT/"checkpoints").glob("*.npz")}
    summary={"status":"passed" if not failures else "failed","checks_passed":len(checks),"checks":checks,"failures":failures,"tests_run":int(matches[-1]) if matches else None,"test_exit_code":process.returncode,"test_command":"python -B -m unittest discover -s tests -v","checkpoint_sha256":checkpoint_hashes,"hosted_ci_executed_here":False,"notebook_execution":"Artifact-reading cells executed in normal Python with Matplotlib output capture; no retraining in notebook verification."}
    (OUTPUT/"verification.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({key:summary[key] for key in ["status","checks_passed","tests_run","failures"]},indent=2))
    if failures:raise SystemExit(1)


if __name__=="__main__":main()
