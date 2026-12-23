import argparse
import csv
import ctypes as ct
from pathlib import Path
import statistics
import time
import torch
import torch_npu
from reference import reference

ROOT = Path(__file__).resolve().parent
# tokens: (batch, input length, output length, first decode step)
CASES = {1:(1,32,1024,True), 16:(16,1024,32,True),
         32:(1,32,1024,False), 512:(16,32,1024,False),
         1024:(1,1024,32,False), 16384:(16,1024,32,False)}

CASES.update({n:(1,n,32,False) for n in (64,96,128,160,192,224,256,320,384)})
def measure(n, mode, op, warmup, repeat):
    batch, length, output, decode = CASES[n]
    pages = (length + output + 255) // 256
    blocks = batch * pages
    pos = torch.tensor([length]) if decode else torch.arange(length)
    slots = (torch.arange(batch)[:,None] * (pages*256) + pos).flatten()
    assert slots.numel() == n and slots.max() < blocks*256
    torch.manual_seed(42)
    torch.npu.synchronize()
    qkv = torch.randn(n, 4608, dtype=torch.bfloat16)
    key = qkv[:,3584:4096].as_strided((n,4,128),(4608,128,1))
    value = qkv[:,4096:].as_strided((n,4,128),(4608,128,1))
    initial = torch.full((2,blocks,256,4,128), -8., dtype=torch.bfloat16)
    expected = reference(key,value,slots,initial)
    packed = qkv.npu()
    k = packed[:,3584:4096].as_strided((n,4,128),(4608,128,1))
    v = packed[:,4096:].as_strided((n,4,128),(4608,128,1))
    assert k.stride() == v.stride() == (4608,128,1)
    cache = initial.npu()
    mapping = slots.npu()
    scale = torch.ones(1,device='npu',dtype=torch.float32)
    stream = torch.npu.current_stream().npu_stream
    fixed = (mapping.data_ptr(),scale.data_ptr(),cache[0].data_ptr(),
             cache[1].data_ptr(),n,blocks)

    def pack():
        # clone forces dense strides even for n=1.
        return (k.clone(memory_format=torch.contiguous_format),
                v.clone(memory_format=torch.contiguous_format))

    prepared = pack() if mode == 'packed' else (k,v)

    def invoke():
        a,b = pack() if mode == 'pack_inside' else prepared
        if mode == "pack_inside":
            # Drain torch_npu host queue before raw C++ dispatch.
            torch.npu.synchronize()
        assert a.stride() == b.stride() == ((4608 if mode=='strided' else 512),128,1)
        flag = op(stream,a.data_ptr(),b.data_ptr(),*fixed,a.stride(0))
        if flag < 0:
            raise RuntimeError('InfiniOps failed')
        torch.npu.synchronize()
        return flag

    torch.npu.synchronize()
    flag = invoke()
    torch.testing.assert_close(cache.cpu(),expected,rtol=0,atol=0)
    for _ in range(warmup):
        invoke()
    times = []
    for _ in range(repeat):
        start = time.perf_counter_ns()
        invoke()
        times.append((time.perf_counter_ns()-start)/1000)
    torch.testing.assert_close(cache.cpu(),expected,rtol=0,atol=0)
    return [n,mode,blocks,4608 if mode=='strided' else 512,flag,warmup,repeat,
            round(statistics.median(times),3),round(min(times),3),
            round(statistics.mean(times),3),round(max(times),3),'PASS']

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tokens',type=int,nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--modes',nargs='+',choices=['strided','packed','pack_inside'],
                   default=['strided','packed','pack_inside'])
    p.add_argument('--warmup',type=int,default=5)
    p.add_argument('--repeat',type=int,default=20)
    args = p.parse_args()
    if args.warmup < 0 or args.repeat < 1:
        p.error('invalid timing counts')
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    op = ct.CDLL(str(ROOT/'bridge.so')).run_cache
    op.argtypes = [ct.c_void_p]*7 + [ct.c_size_t,ct.c_size_t,ct.c_int64]
    op.restype = ct.c_int
    path = ROOT/'results'/('run_'+time.strftime('%Y%m%d_%H%M%S')+'.csv')
    print(path)
    with path.open('x') as f:
        w=csv.writer(f)
        w.writerow('tokens mode blocks stride contiguous warmup repeat median_us min_us mean_us max_us check'.split())
        for n in args.tokens:
            for mode in args.modes:
                row=measure(n,mode,op,args.warmup,args.repeat)
                w.writerow(row)
                f.flush()
                print(*row,flush=True)

if __name__ == '__main__':
    main()
