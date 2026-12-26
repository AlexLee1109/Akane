import ctypes as c
import llama_cpp as api
from app.ai.inference.model import _prefer_native_end

chain=api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
addr=lambda i:c.cast(api.llama_sampler_chain_get(chain,i),c.c_void_p).value
try:
    for child in [api.llama_sampler_init_penalties(256,8,1.1,0.,0.),api.llama_sampler_init_temp(.8),
                  api.llama_sampler_init_dist(947)]:
        api.llama_sampler_chain_add(chain,child)
    initial=[addr(i) for i in range(3)]
    assert _prefer_native_end(api,chain,256,241)
    assert not _prefer_native_end(api,chain,256,241)
    assert [addr(i) for i in (0,1,3)]==initial
    for ids in ((3,88),(3,241),(241,3)):
        data=(api.llama_token_data*2)(*(api.llama_token_data(j,0.,0.) for j in ids))
        arr=api.llama_token_data_array(data,2,-1,True)
        api.llama_sampler_apply(chain,c.byref(arr))
        probs={t.id:t.p for t in data}
        print(probs)
        assert set(ids)==probs.keys()
        assert .83<probs[241]<.84 if 241 in ids else probs[3]==.5
finally:
    api.llama_sampler_free(chain)
