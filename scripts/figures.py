"""Generate the architecture and msprof figures with Python's standard library."""
import csv
from html import escape
from pathlib import Path
from xml.etree import ElementTree as ET

root = Path(__file__).resolve().parents[1]
ink, muted, teal, blue = '#102c45', '#466078', '#00796c', '#315faf'
svg = []

def box(x,y,w,h,color,r=10):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{color}"/>')

def label(x,y,text,size=16,color=ink,bold=False,align='start'):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{align}">{escape(text)}</text>')

def start(height,title,sub):
    svg.clear()
    svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" font-family="Arial, sans-serif"><title>{escape(title)}</title>')
    box(0,0,1000,height,'#f3f7fb',16)
    label(32,42,title,25,ink,True)
    label(32,70,sub,16,muted)

def save(name):
    data='\n'.join(svg+['</svg>'])+'\n'
    ET.fromstring(data)
    (root/'assets'/f'{name}.svg').write_text(data)

def arrow(x,y,u,v,color=muted):
    head='-9,-5 0,10' if y==v else '-5,-9 10,0'
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="2"/>')
    svg.append(f'<path d="M{u} {v} l{head} Z" fill="{color}"/>')

def node(x,y,w,a,b,fill='#fff',color=ink):
    box(x,y,w,70,fill)
    label(x+w/2,y+27,a,18,color,True,'middle')
    label(x+w/2,y+51,b,15,muted,False,'middle')

start(530,'MiniCPM   /   KV cache write path','Ascend 910B2C   •   BF16   •   4 KV heads × 128 elements   •   T = tokens per operator call')
label(32,111,'01    BUILD',15,blue,True)
for x,a,b in [(32,'NineToothed','SSA stores + layout checks'),(362,'AscendC emitter','kv_stage = 4'),(692,'CCEC compiler','libntkv.so')]:
    node(x,126,276,a,b,'#e4edfc',blue)
for x in [308,638]:
    arrow(x,161,x+52,161,blue)
arrow(830,196,830,246,blue)
label(32,232,'02    INFERENCE',15,teal,True)
node(32,294,242,'InfiniLM','K, V + slot mapping')
node(322,294,247,'InfiniOps','ReshapeAndCacheFlash')
arrow(274,329,320,329)
for y,a,b in [(248,'NT-V4  ·  kv_4','Eligible rows, T ≥ 224'),(338,'AscendC strided','Small strided inputs'),(428,'Existing paths','Dense input or fallback')]:
    node(692,y,276,a,b,'#dcf3ed' if y==248 else '#fff',teal if y==248 else ink)
    arrow(625,y+35,690,y+35)
svg.append(f'<path d="M569 329 H625 M625 283 V463" fill="none" stroke="{muted}" stroke-width="2"/>')
label(33,425,'Fused write',17,teal,True)
label(33,451,'Load K/V rows into double-buffered UB, then write',16)
label(33,474,'directly to the physical cache slot on the NPU.',16)
save('architecture')

stats={}
for filename in ['profile-early.csv','profile.csv']:
    with (root/'results'/filename).open() as f:
        for r in csv.DictReader(f):
            v=int(r['version'])
            if r['phase']!='prefill':
                continue
            if r['type'] in {0:['ScatterNdUpdate'],1:['ScatterPaKvCache'],2:['reshape_and_cache_flash_strided'],4:['kv_4']}[v] or (v==1 and r['name'].startswith('aclnnInplaceCopy_AsStrided')):
                calls,us=stats.get(v,(0,0))
                stats[v]=(calls+int(r['count']),us+float(r['total_us']))
assert set(stats)=={0,1,2,4}
start(454,'msprof   /   KV write tasks during prefill','Batch 16   •   1,024 input tokens   •   32 output tokens   •   28 layers   •   warm-up excluded')
label(32,113,'VERSION  /  OPERATION',14,muted,True)
label(421,113,'CALLS',14,muted,True,'end')
label(465,113,'CUMULATIVE DEVICE TIME   /   ms',14,muted,True)
for i,(v,name) in enumerate([(0,'V0   ScatterNdUpdate'),(1,'V1   Pack + ScatterPaKvCache'),(2,'V2   Strided write'),(4,'NT-V4   Fused write')]):
    y=[153,247,302,357][i]
    calls,us=stats[v]
    ms=us/1000
    color=teal if v==4 else blue if v else muted
    label(32,y,name,17,color,True)
    label(421,y,f'{calls:,}',17,ink,False,'end')
    box(465,y-16,380,18,'#dfe8f1',4)
    box(465,y-16,380*ms/(3500 if not v else 50),18,color,4)
    label(966,y,f'{ms:,.3f}',17,color,True,'end')
label(465,179,'0–3,500 ms',14,muted)
label(465,213,'Zoomed scale   /   0–50 ms',14,blue,True)
label(32,411,'Separate linear scales for baseline and optimized runs. Values sum selected KV tasks only.',16,muted)
label(32,434,'Stage boundaries inferred from embedding calls. Host waiting and other operators are excluded.',15,muted)
save('profiling')
