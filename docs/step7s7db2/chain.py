"""Real binding, no model. Verify a continuous stream using equal-logit draws."""
import ctypes as c
import llama_cpp as api
from app.ai.inference.model import _condition_public_temperature


def run(change):
    chain=api.llama_sampler_chain_init(api.llama_sampler_chain_default_params())
    addr=lambda i:c.cast(api.llama_sampler_chain_get(chain,i),c.c_void_p).value
    try:
        for child in [api.llama_sampler_init_penalties(16,8,1.1,0.,0.),api.llama_sampler_init_temp(.8),
                      api.llama_sampler_init_dist(947)]:
            api.llama_sampler_chain_add(chain,child)
        before=addr(0),addr(2)
        seq=[]
        for i in range(66):
            if i==2 and change:
                assert _condition_public_temperature(api,chain)
                assert (addr(0),addr(2))==before
                assert not _condition_public_temperature(api,chain)
            data=(api.llama_token_data*16)(*(api.llama_token_data(j,0.,0.) for j in range(16)))
            arr=api.llama_token_data_array(data,16,-1,True)
            api.llama_sampler_apply(chain,c.byref(arr))
            assert arr.selected>=0
            if i==2: print(change,arr.selected,[arr.data[j].id for j in range(16)], [arr.data[j].p for j in range(2)])
            token=arr.data[arr.selected].id
            api.llama_sampler_accept(chain,token)
            seq.append(arr.selected)
        return seq
    finally:
        api.llama_sampler_free(chain)

left,right=run(False),run(True)
print(left[:10],right[:10])
assert left==right
print('66 identical uniform draw ranks, same RNG and penalties, no duplicate mutation')
