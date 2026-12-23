import ninetoothed as nt
from ninetoothed.compiler import lower
from ninetoothed.backends.materializers.ascendc import _compile_library
from pathlib import Path
import sys
from ninetoothed.backends.emitters.kv_dma import canonical

def arrange(*args):
    return tuple(t.tile((1,512)) for t in args)

def pack(k,v,ko,vo):
    ko = k
    vo = v

art=lower(arrange,pack,tuple(nt.Tensor(2,dtype=nt.bfloat16) for _ in range(4)),backend='ascendc',kernel_name='pack')
Path("base.ascendc").write_text(art.primary_source)
for i in map(int,[s for s in sys.argv[1:] if s!="--check"]):
    src=Path(f'v{i}.ascendc').resolve()
    specialized=lower(arrange,pack,tuple(nt.Tensor(2,dtype=nt.bfloat16) for _ in range(4)),backend="ascendc",kernel_name="pack",kv_stage=i)
    if "--check" in sys.argv:
        assert src.read_text()==canonical(specialized.primary_source)
        continue
    src.write_text(canonical(specialized.primary_source))
    _compile_library(src,Path(str(src)+'.so'),arch='native')
