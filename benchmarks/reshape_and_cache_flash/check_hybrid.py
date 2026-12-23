from benchmark import ROOT,ct,torch
torch.npu.set_device(0)
op=ct.CDLL(str(ROOT/'bridge.so')).run_cache
op.argtypes=[ct.c_void_p]*7+[ct.c_size_t,ct.c_size_t,ct.c_int64]
for n in [15,16,17,32,223,224,225,320,512]:
    expected=torch.full((2,3,256,4,128),-7,dtype=torch.bfloat16)
    cache=expected.npu()
    for step in range(2):
        qkv=torch.randn(n,4608,dtype=torch.bfloat16)
        x=qkv.npu()
        slots=torch.arange(n)+step*64+6
        slots[slots>=255]+=2
        slots[0:5]=torch.tensor([767,-1,256,255,-1])
        mapping=slots.npu()
        scale=torch.ones(1,device='npu')
        for i,s in enumerate(slots.tolist()):
            if s>=0: expected[:,s//256,s%256]=qkv[i,3584:].view(2,4,128)
        torch.npu.synchronize()
        assert op(torch.npu.current_stream().npu_stream,x[:,3584:].data_ptr(),x[:,4096:].data_ptr(),mapping.data_ptr(),scale.data_ptr(),cache[0].data_ptr(),cache[1].data_ptr(),n,3,4608)==0
        torch.npu.synchronize()
        torch.testing.assert_close(cache.cpu(),expected,rtol=0,atol=0)
    print(n,'PASS')
