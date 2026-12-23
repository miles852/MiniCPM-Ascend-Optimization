from pathlib import Path
import csv,subprocess
import pyarrow as pa
from datasets import Dataset
part=Path('results/nt-stages/mmlu-parts')
path=Path('cais___mmlu/professional_law/test.arrow')
d=Dataset.from_file('datasets/'+str(path))
assert len(d)==1534
total=correct=0
for i in range(0,len(d),350):
 end=min(i+350,len(d))
 base=Path('results/nt-stages/law-parts')/str(i)
 p=base/path
 p.parent.mkdir(exist_ok=True,parents=True)
 t=d.data.table.slice(i,end-i)
 with pa.ipc.new_stream(str(p),t.schema) as f:f.write_table(t)
 out=part/f'law-{i}.csv'
 print('Law slice',i,end,flush=True)
 if not out.exists():
  subprocess.run(['bash','scripts/mmlu_nt.sh','--cache-dir',str(base.resolve()),'--max-new-tokens','1','--subject','professional_law','--output-csv',str(out.resolve())],check=True)
 with out.open() as f:r=next(csv.DictReader(f))
 assert r['Subject']=='professional_law' and int(r['Total'])==end-i
 total+=end-i;correct+=int(r['Correct'])
assert total==len(d)
with (part/'group-13.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['Subject','Correct','Total','Accuracy'])
 for name in ('professional_law','Overall'):w.writerow([name,correct,total,correct/total])
