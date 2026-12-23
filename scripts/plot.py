from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
def read(file):
    with (root/'results'/file).open() as f:
        return list(csv.DictReader(f))
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 406" font-family="Arial,sans-serif" font-size="15" fill="#14324a">','<rect width="900" height="406" rx="14" fill="#f3f7fa"/>']
def text(x,y,label,size=15):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}">{label}</text>')
text(25,37,'MiniCPM-V-2_6   /   NT-V4 throughput relative to original baseline',22)
text(26,74,'Batch    Input    Output')
for x,title in [(233,'Prefill   /   0–7×'),(574,'Decode   /   0–1.5×')]:
    text(x,74,title)
for i,(a,b) in enumerate(zip(read('baseline.csv'),read('points.csv'))):
    y=108+i*35
    for x,k in zip((34,100,162),'BIO'):
        assert a[k]==b[k]
        text(x,y,a[k])
    for x,key,field,limit,col in [(233,'prefill','Pnt4',7,'#007f77'),(574,'decode','Dnt4',1.5,'#3267ad')]:
        v=float(b[field])/float(a[key])
        svg.append(f'<rect x="{x}" y="{y-14}" width="{250*v/limit:.2f}" height="17" rx="3" fill="{col}"/>')
        text(x+255,y,f'{v:.2f}×')
for x in [233+250/7,574+250/1.5]:
    svg.append(f'<path d="M{x} 85v280" stroke="#112739" stroke-dasharray="4 4"/>')
text(25,388,'Dashed lines = 1×   |   Ascend 910B2C   |   One run per setting on separate dates   |   Different axis scales',14)
(root/'assets/throughput.svg').write_text('\n'.join(svg+['</svg>'])+'\n')
