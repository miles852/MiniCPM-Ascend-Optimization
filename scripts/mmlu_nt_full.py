from pathlib import Path
import os,csv,subprocess
import pyarrow.parquet as pq
from collections import Counter
os.chdir(Path(__file__).resolve().parents[1])
counts=Counter(pq.read_table("datasets/mmlu.parquet",columns=["subject"])["subject"].to_pylist())
assert len(counts)==57 and sum(counts.values())==14042
groups=[]
for name in sorted(counts):
 if not groups or sum(counts[n] for n in groups[-1])+counts[name]>1100:groups.append([])
 groups[-1].append(name)
data={}
for i,g in enumerate(groups):
 p=Path("results/nt-stages/mmlu-parts")/f"group-{i:02}.csv"
 if g==["professional_law"] and not p.exists():subprocess.run(["python","-u","scripts/mmlu_nt_law.py"],check=True)
 if not p.exists():
  print("Group",i+1,"/",len(groups),g,flush=True)
  subprocess.run(["bash","scripts/mmlu_nt.sh","--max-new-tokens","1","--subject",",".join(g),"--output-csv",str(p.resolve())],check=True)
 with p.open() as f:rows=[r for r in csv.DictReader(f) if r["Subject"]!="Overall"]
 assert sorted(r["Subject"] for r in rows)==g
 for r in rows:
  n=r["Subject"]
  assert int(r["Total"])==counts[n] and n not in data
  data[n]=int(r["Correct"])
 print("Validated",len(data),sum(counts[n] for n in data),flush=True)
assert set(data)==set(counts)
with open("results/nt-stages/mmlu.csv","w") as f:
 w=csv.writer(f);w.writerow(["Subject","Correct","Total","Accuracy"])
 for n,c in data.items():w.writerow([n,c,counts[n],c/counts[n]])
 w.writerow(["Overall",sum(data.values()),14042,sum(data.values())/14042])
print("Full MMLU",sum(data.values()),"/ 14042",sum(data.values())/14042)
