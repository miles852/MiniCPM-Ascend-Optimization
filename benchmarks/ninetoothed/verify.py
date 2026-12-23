import ctypes as C, torch, torch_npu, statistics as st,time,sys,csv
torch.set_num_threads(4)
torch.npu.set_device(0)
torch.manual_seed(124)
P=C.c_void_p
I=C.c_int64
stream=torch.npu.current_stream().npu_stream
sync=torch.npu.synchronize
bridge=C.CDLL('../../benchmarks/reshape_and_cache_flash/bridge.so').run_cache
bridge.argtypes=[P]*7+[I]*3
scale=torch.ones(1,device='npu')
def measure(fn):
    times=[]
    sync()
    for _ in range(25):
        t=time.perf_counter_ns()
        assert fn()>=0
        sync()
        times.append((time.perf_counter_ns()-t)/1000)
    return round(st.median(times[5:]),3)
def case(i,n,edge=False):
    op=getattr(C.CDLL(f'./v{i}.ascendc.so'),f'launch_kv_{i}')
    op.argtypes=[P]*5+[I]*4+[P]
    cap=((n+511)//256)*256 if i==4 else n
    x=torch.randn(n,4608,dtype=torch.bfloat16)
    g=x.npu()
    k,v=g[:,3584:4096],g[:,4096:]
    idx=torch.arange(n)
    if edge and i==4:
        idx=torch.randperm(cap)[:n].clone()
        idx[::7]=-1
        idx[1::13]=cap
    s=idx.npu()
    ref=torch.full((2,cap,512),-8.,dtype=x.dtype)
    out=ref.npu()
    valid=(idx>=0)&(idx<cap)
    ref[:,idx[valid]]=x[valid,3584:].reshape(-1,2,512).transpose(0,1)
    a,b=out[0].data_ptr(),out[1].data_ptr()
    args=[k.data_ptr(),v.data_ptr(),a,b,s.data_ptr() if i==4 else None,n,4608,4608,cap,stream]
    assert op(*[a,*args[1:]])==-2
    sync()
    fn=lambda:op(*args)
    t=measure(fn)
    def check():
        torch.testing.assert_close(out.cpu(),ref,rtol=0,atol=0)
    check()
    if edge: return
    out.fill_(-8)
    if i==4:
        params=[stream,k.data_ptr(),v.data_ptr(),s.data_ptr(),scale.data_ptr(),a,b,n,cap//256,4608]
        base=lambda:bridge(*params)
    else:
        u,w=out
        def base():
            u.copy_(k)
            w.copy_(v)
            return 0
    baseline=measure(base)
    check()
    print(i,n,t,baseline,'PASS',flush=True)
for i in range(1,5):
    for n in (1,16,32,39,40,41,79,80,81,223,224,225,255,256,257,512,1024,4097,16384):
        case(i,n,True)
    print('edges',i,'PASS',flush=True)
    for n in (1,16,32,224,512,1024,16384):
        case(i,n)
