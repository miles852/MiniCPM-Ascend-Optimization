#include <infini/ops.h>
#include <base/reshape_and_cache_flash.h>
#include <cstdio>
using namespace infini::ops;

// Only called with BF16 K/V and contiguous int64 slots from benchmark.py.
extern "C" int run_cache(void* stream, void* k, void* v, void* slots,
                         void* scale, void* kc, void* vc, size_t n,
                         size_t blocks, int64_t stride) {
  try {
    Device dev{Device::Type::kAscend, 0};
    auto bf = DataType::kBFloat16;
    Tensor key{k,{n,4,128},bf,dev,{stride,128,1}};
    Tensor value{v,{n,4,128},bf,dev,{stride,128,1}};
    Tensor mapping{slots,{n},DataType::kInt64,dev};
    Tensor s{scale,{1},DataType::kFloat32,dev};
    Tensor a{kc,{blocks,256,4,128},bf,dev};
    Tensor b{vc,{blocks,256,4,128},bf,dev};
    Handle h;
    h.set_stream(stream);
    using Op = ReshapeAndCacheFlash;
    Op::Call(h,Op::DefaultConfig(dev.type()),key,value,mapping,s,s,std::string("auto"),a,b);
    return key.IsContiguous() && value.IsContiguous();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -1;
  }
}
