"""Single-request branch-wise search with actual aLoRA forwards, no batching.

Not PEFT beam support. Every branch has a separate KV copy, so invocation
offsets never become misaligned by batch beam reordering. No output repair.
"""
import copy
import time
import torch
from .cache_bridge import cache_digest


@torch.inference_mode()
def decode(engine,history,cap,width,prefix=None):
    assert width in (2,4)
    x=engine.encode(history)
    pos,delta=engine.position(x)
    total=x['input_ids'].shape[1]
    activation=engine.invocation_start(x['input_ids'])
    reused=prefix['ids'].shape[1] if prefix else 0
    if prefix:
        assert torch.equal(x['input_ids'][:,:reused],prefix['ids'])
        assert 0<reused<=activation
    kwargs={k:v for k,v in x.items() if k not in ('input_ids','attention_mask','position_ids','token_type_ids')}
    torch.cuda.synchronize();started=time.perf_counter()
    kv=copy.deepcopy(prefix['kv']) if prefix else None
    with engine.select('alora'):
        out=engine.model(input_ids=x['input_ids'][:,reused:],attention_mask=x['attention_mask'],
            position_ids=pos[:,:,reused:],cache_position=torch.arange(reused,total,device=engine.device),
            past_key_values=kv,use_cache=True,logits_to_keep=1,
            alora_offsets=[total-activation],**kwargs)
        active=[dict(tokens=[],score=0.0,kv=out.past_key_values,logits=out.logits[:,-1,:])]
        finished=[]
        steps=0
        for step in range(cap):
            expansions=[]
            for parent in active:
                probs=parent['logits'].float().log_softmax(-1)[0]
                values,indices=probs.topk(2*width)
                for value,token in zip(values.tolist(),indices.tolist()):
                    expansions.append(dict(tokens=parent['tokens']+[token],score=parent['score']+value,parent=parent))
            expansions.sort(key=lambda a:a['score'],reverse=True)
            new=[]
            for rank,candidate in enumerate(expansions):
                if candidate['tokens'][-1] in engine.eos:
                    if rank<width:
                        finished.append(dict(tokens=candidate['tokens'],score=candidate['score'],ended=True))
                else:
                    new.append(candidate)
                if len(new)==width:
                    break
            steps=step+1
            if not new:
                active=[];break
            # With unnormalized log probabilities, no future token can increase
            # an unfinished cumulative score. This is an admissible early stop.
            if finished and max(c['score'] for c in new)<=max(c['score'] for c in finished):
                active=[];break
            if step==cap-1:
                active=[dict(tokens=c['tokens'],score=c['score'],ended=False) for c in new]
                break
            active=[]
            absolute=total+step
            for c in new:
                branch_kv=copy.deepcopy(c['parent']['kv'])
                token=torch.tensor([[c['tokens'][-1]]],device=engine.device)
                decode_pos=(torch.tensor([absolute],device=engine.device).view(1,1,1)+delta.view(1,1,1)).expand(3,1,1)
                out=engine.model(input_ids=token,attention_mask=torch.ones((1,absolute+1),device=engine.device,dtype=torch.long),
                    position_ids=decode_pos,cache_position=torch.tensor([absolute],device=engine.device),
                    past_key_values=branch_kv,use_cache=True,logits_to_keep=1,alora_offsets=[1])
                active.append(dict(tokens=c['tokens'],score=c['score'],kv=out.past_key_values,logits=out.logits[:,-1,:]))
    options=finished+[dict(tokens=c['tokens'],score=c['score'],ended=c.get('ended',False)) for c in active]
    assert options
    chosen=max(options,key=lambda c:c['score'])
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    if prefix:assert cache_digest(prefix['kv'])==prefix['sha256']
    return dict(mode='alora',decoder='branchwise_beam',beam_width=width,tokens=chosen['tokens'],
        text=engine.processor.decode(chosen['tokens'],skip_special_tokens=True,clean_up_tokenization_spaces=False),
        input_tokens=total,reused_base_prefix_tokens=reused,activation_start=activation,
        generation_seconds=seconds,reached_cap=len(chosen['tokens'])==cap and not chosen['ended'],
        ended=chosen['ended'],sequence_log_probability=chosen['score'],searched_steps=steps,
        alternatives=sorted(options,key=lambda c:c['score'],reverse=True)[:width])

