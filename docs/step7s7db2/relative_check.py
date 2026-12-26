import ctypes as c
from llama_cpp import _internals as lib
import llama_cpp as api
from app.ai.inference.model import _prefer_likely_end

def samples(condition):
    sampler=lib.LlamaSampler()
    sampler.add_temp(.8)
    sampler.add_dist(320)
    if condition:
        _prefer_likely_end(sampler,241)
    output=[]
    try:
        for i in range(120):
            ids=[241,3,7] if i%4!=3 else [3,4,7]
            logits=[.2,0.,0.] if i%4==0 else ([.1,.2,0.] if i%4==1 else [0.,0.,0.])
            data=(api.llama_token_data*3)(*(api.llama_token_data(k,v,0.) for k,v in zip(ids,logits)))
            arr=api.llama_token_data_array(data,3,-1,False)
            api.llama_sampler_apply(sampler.sampler,c.byref(arr))
            token=arr.data[arr.selected].id
            output.append(token)
            api.llama_sampler_accept(sampler.sampler,token)
    finally:
        sampler.close()
    return output

a,b=samples(False),samples(True)
assert b==[241 if i and (i%4==0 or (i%4==1 and t==7)) else t for i,t in enumerate(a)]
print('relative choice test',sum(t!=u for t,u in zip(a,b)))
