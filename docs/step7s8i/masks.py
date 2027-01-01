"""Compare the entire Gemma vocabulary mask on both native libraries."""
import ctypes
import hashlib
import json
from pathlib import Path
import numpy as np
from llama_cpp import llama_cpp as api
from app.ai.inference import resources as r
from app.ai.inference.templates import SPOKEN_REPLY_TOKEN, SPOKEN_REPLY_SEPARATOR, SPOKEN_DELEGATE
from app.ai.inference.cancellation import TurnCancellationOwner
from contextlib import ExitStack
from uuid import uuid4

path = next(Path('models').glob('gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf'))
qwen = next(Path('models').glob('Qwen3.5-9B-Q4_K_M.gguf'))
policy = r.local_native_memory(path, qwen, 4096, 2048)
token = TurnCancellationOwner().begin(uuid4())
result = {}
for file in (path, qwen):
    r.check_model_holders(file, name=file.name)
with ExitStack() as stack:
    base = r.mac_memory()
    policy.check(base, base, entry=True, allocation_bytes=policy.gemma_allocation_bytes)
    stack.enter_context(r.guard_sequential_work(token, memory_policy=policy, baseline=base))
    params = api.llama_model_default_params()
    params.vocab_only = True
    model = api.llama_model_load_from_file(bytes(path), params)
    assert model
    stack.callback(api.llama_model_free, model)
    vocab = api.llama_model_get_vocab(model)
    n = api.llama_vocab_n_tokens(vocab)
    assert n == 262144

    def lookup(text):
        row = (api.llama_token * 1)()
        assert api.llama_tokenize(vocab, text.encode(), len(text.encode()), row, 1, False, False) == 1
        return row[0]

    reply, sep, delegate = map(lookup, [SPOKEN_REPLY_TOKEN, SPOKEN_REPLY_SEPARATOR, SPOKEN_DELEGATE])
    rule = f'root ::= <[{reply}]> <[{sep}]> | <[{delegate}]>'
    for label, grammar, accept in [('start',rule,None), ('reply',rule,reply), ('delegate',rule,delegate),
                                    ('range','root ::= <[10-50,99]>',None),
                                    ('mixed','root ::= "abc" | <[20]>',None)]:
        sampler = api.llama_sampler_init_grammar(vocab, grammar.encode(), b'root')
        assert sampler
        try:
            if accept is not None:
                api.llama_sampler_accept(sampler, accept)
            data = (api.llama_token_data * n)()
            view = np.ctypeslib.as_array(data)
            view['id'] = np.arange(n)
            view['logit'] = np.arange(n)
            candidates = api.llama_token_data_array(data, n, -1, False)
            api.llama_sampler_apply(sampler, ctypes.byref(candidates))
            ids = np.flatnonzero(np.isfinite(view['logit'])).tolist()
            assert ids
            if label == 'start':
                assert ids == sorted([reply, delegate])
            if label == 'reply':
                assert ids == [sep]
            result[label] = dict(count=len(ids), sha256=hashlib.sha256(bytes(data)).hexdigest())
        finally:
            api.llama_sampler_free(sampler)
for file in (path, qwen):
    r.check_model_holders(file, name=file.name)
print(json.dumps(result, indent=2))
