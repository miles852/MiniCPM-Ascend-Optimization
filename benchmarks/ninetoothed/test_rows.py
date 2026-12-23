"""Run without arguments for host checks. Use --compile and --device for 910B2C."""
import sys
from pathlib import Path
import ninetoothed as nt
from ninetoothed.compiler import lower
from ninetoothed.backends.materializers.ascendc import _compile_library
from ninetoothed.backends.emitters.kv_dma import canonical

def identity(src, dst):
    dst = src

def renamed(left, right, first, second):
    first = left
    second = right

def swapped(x, y, a, b):
    a = y
    b = x

def duplicate(x, y, a, b):
    a = x
    b = x

def add(x, y, out):
    out = x + y

def triple(x, y, z, a, b, c):
    a = y
    b = x
    c = z

def tile(*args):
    return tuple(x.tile((1,512)) for x in args)

def narrow(*args):
    return tuple(x.tile((1,128)) for x in args)

def wide(*args):
    return tuple(x.tile((1,1024)) for x in args)

def multi(*args):
    return tuple(x.tile((2,128)) for x in args)

def transposed(x,y):
    return x.permute((1,0)).tile((1,128)), y.tile((1,128))

def lower_case(fn, arrange, ty, **opts):
    args = tuple(nt.Tensor(2, dtype=ty) for _ in range(fn.__code__.co_argcount))
    return lower(arrange,fn,args,backend='ascendc',kernel_name=fn.__name__,**opts).primary_source

cases = [(identity,narrow,nt.float16,128,[0]),(renamed,tile,nt.bfloat16,512,[0,1]),
         (swapped,narrow,nt.bfloat16,128,[1,0]),(triple,wide,nt.float16,1024,[1,0,2])]
def host():
    for fn,arr,ty,w,order in cases:
        src = lower_case(fn,arr,ty,row_dma=True)
        assert '_nt_row_dma<<<' in src and '<<<1, nullptr' in src,fn
        print('accepted',fn.__name__,flush=True)
        if '--compile' in sys.argv:
            path=Path(fn.__name__+'.ascendc').resolve()
            path.write_text(src)
            _compile_library(path,Path(str(path)+'.so'),arch='native')
    for fn,arr,ty in [(duplicate,tile,nt.bfloat16),(add,tile,nt.bfloat16),(identity,multi,nt.bfloat16),
                      (identity,narrow,nt.float32),(identity,transposed,nt.bfloat16)]:
        src=lower_case(fn,arr,ty,row_dma=True)
        assert '_nt_row_dma' not in src
        assert canonical(src)==canonical(lower_case(fn,arr,ty))
        print('fallback',fn.__name__,arr.__name__,ty)
    assert 'launch_kv_4' in lower_case(renamed,tile,nt.bfloat16,kv_stage=4)
    for fn,arr,ty in [(swapped,tile,nt.bfloat16),(duplicate,tile,nt.bfloat16),
                       (renamed,narrow,nt.bfloat16),(renamed,tile,nt.float16),
                       (add,tile,nt.bfloat16),(identity,transposed,nt.bfloat16)]:
        try:
            lower_case(fn,arr,ty,kv_stage=4)
        except ValueError as e:
            assert 'KV specialization requires' in str(e),e
        else:
            raise AssertionError(fn)
    print('host PASS')

def device():
    import ctypes as ct, torch, torch_npu
    torch.npu.set_device(0)
    torch.manual_seed(135)
    for fn,arr,ty,w,order in cases:
        tp=torch.float16 if ty==nt.float16 else torch.bfloat16
        lib=ct.CDLL('./'+fn.__name__+'.ascendc.so')
        op=getattr(lib,'launch_'+fn.__name__)
        op.argtypes=[ct.c_int64]*(len(order)*10)+[ct.c_void_p]
        for rows,cols,gap,step in [(1,w,16,1),(41,w,32,1),(512,w,48,1),(2,w-1,17,1),(2,w,1,1),(2,w,0,2)]:
            xs=[torch.randn(rows,cols*step+gap,dtype=tp).npu()[:,:cols*step:step] for _ in order]
            buffers=[torch.full((rows,cols+16),-7,dtype=tp).npu() for _ in order]
            ys=[y[:,:cols] for y in buffers]
            tensors=xs+ys
            args=[t.data_ptr() for t in tensors]+[v for t in tensors for v in (*t.shape,*t.stride())]
            torch.npu.synchronize()
            assert op(*args,torch.npu.current_stream().npu_stream)==0
            torch.npu.synchronize()
            for y,j in zip(buffers,order):
                ref=torch.full((rows,cols+16),-7,dtype=tp)
                ref[:,:cols]=xs[j].cpu()
                torch.testing.assert_close(y.cpu(),ref,rtol=0,atol=0)
            print('device PASS',fn.__name__,rows,cols,gap,step,flush=True)
if __name__=='__main__':
    device() if '--device' in sys.argv else host()
