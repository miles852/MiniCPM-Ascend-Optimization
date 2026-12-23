"""Validate the published aggregates offline and print the eight throughput ratios."""
from pathlib import Path
import csv,json,math
r=Path(__file__).resolve().parents[1]/'results'
def rows(name):
    with (r/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))
def points(name):
    data=rows(name)
    result={tuple(int(row[k]) for k in ('B','I','O')):row for row in data}
    assert len(result)==len(data)==8
    return result
base,nt=points('baseline'),points('points')
assert base.keys()==nt.keys()
print('B I O  Prefill  Decode')
for k,x in base.items():
    y=nt[k]
    assert y['same_text']=='True'
    print(*k,'%.2fx  %.2fx'%(float(y['Pnt4'])/float(x['prefill']),float(y['Dnt4'])/float(x['decode'])))
micro=rows('micro')
assert len(micro)==15
for row in micro:
    measured=100*(1-float(row['nt4_us'])/float(row['hybrid_us']))
    assert abs(measured-float(row['latency_reduction_pct']))<0.0051
m=json.loads((r/'accuracy.json').read_text())
s=rows('subjects')
assert len(s)==len(set(x['subject'] for x in s))==57
assert all(x['baseline_correct']==x['nt4_correct'] for x in s)
assert sum(int(x['total']) for x in s)==m['total']==14042
assert sum(int(x['nt4_correct']) for x in s)==m['correct']==8350
assert math.isclose(100*m['correct']/m['total'],m['accuracy_pct'])
assert m['changed_predictions']==0 and m['passed']
assert len(rows('branches'))==4 and all(x['row_dma']==x['scalar_fallback']=='3' for x in rows('branches'))
print('PASS: 8 points, 15 microbenchmarks, 57 subjects, 24 dispatch checks')
