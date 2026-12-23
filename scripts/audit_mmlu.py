"""Compare logs, grouped counts and per-subject CSVs against the original run."""
from pathlib import Path
import re,csv,json,sys
root=Path(__file__).resolve().parents[1]
out=root/"results/nt-stages"
cur=root/'results/nt-stages'
baseline=root/'logs'
def parse(log):
    text=log.read_text(errors='replace')
    samples=re.findall(r'^Sample (\d+): Correct answer: ([A-D]) \([0-3]\), Predicted: ([A-D?]) \((?:[0-3]|None)\)',text,re.M)
    return samples
def summary(path,records):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert rows[-1]['Subject']=='Overall'
    totals={row['Subject']:(int(row['Correct']),int(row['Total'])) for row in rows[:-1]}
    assert len(totals)==len(rows)-1==57
    count=sum(a==b for _,a,b in records)
    assert count==sum(x for x,_ in totals.values())==int(rows[-1]['Correct'])
    assert sum(n for _,n in totals.values())==len(records)==int(rows[-1]['Total'])==14042
    return totals,count
a=parse(root/'logs/mmlu-full')
b=parse(cur/'mmlu.log')
assert len(a)==14042 and len(b)<=len(a)
assert [z[:2] for z in a[:len(b)]]==[z[:2] for z in b]
diff=sum(x!=y for x,y in zip(a,b))
print('questions',len(b),'changed predictions',diff)
if '--partial' in sys.argv: sys.exit()
def prompts(path):
    return re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>\n<\|im_start\|>assistant',path.read_text(),re.S)
questions=prompts(root/'logs/mmlu-full')
assert len(questions)==14042 and questions==prompts(cur/'mmlu.log')
x,old=summary(baseline/'mmlu.csv',a)
y,new=summary(cur/'mmlu.csv',b)
assert x.keys()==y.keys() and all(x[k][1]==y[k][1] for k in x)
text=(cur/'mmlu.log').read_text()
assert text.count('libntkv.so =>')==text.count('libinfiniops.so =>')==20
assert len(list((cur/'mmlu-parts').glob('group-*.csv')))==16
assert len(list((cur/'mmlu-parts').glob('law-*.csv')))==5
law=0
for start in range(0,1534,350):
    with (cur/'mmlu-parts'/f'law-{start}.csv').open() as f:
        row=next(csv.DictReader(f))
        assert row['Subject']=='professional_law' and int(row['Total'])==min(350,1534-start)
        law+=int(row['Correct'])
assert y['professional_law']==(law,1534)
metrics=dict(identical_prompts=len(questions),total=len(b),subjects=len(y),correct=new,baseline_correct=old,
             unparsed=sum(z[2]=='?' for z in b),accuracy_pct=100*new/len(b),
             abs_diff_pp=100*abs(new-old)/len(b),passed=abs(new-old)*100<=len(b),
             changed_predictions=diff,changed_subject_counts=sum(x[k]!=y[k] for k in x))
print(metrics)
(out/'accuracy.json').write_text(json.dumps(metrics,indent=2)+'\n')
with (out/'subjects.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['subject','total','baseline_correct','nt4_correct'])
    w.writerows((k,x[k][1],x[k][0],y[k][0]) for k in x)
