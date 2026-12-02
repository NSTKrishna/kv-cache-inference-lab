"""Real-model benchmark: HF baselines and experimental paged decode."""
import argparse, csv, gc, json, platform, statistics, time
from pathlib import Path
import torch
from paged_runtime import PagedPool, prefill, decode

MODEL='HuggingFaceTB/SmolLM2-135M'
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL); p.add_argument('--revision',default=None)
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--prompt-tokens',nargs='+',type=int,default=[32,128])
    p.add_argument('--new-tokens',type=int,default=16)
    p.add_argument('--block-sizes',nargs='+',type=int,default=[4,16,32])
    p.add_argument('--trials',type=int,default=3); p.add_argument('--out',default='results')
    p.add_argument('--modes',nargs='+',choices=['no_cache','dynamic','static','sdpa','flash','paged'],default=['no_cache','dynamic','static','sdpa','paged'])
    a=p.parse_args()
    if min(a.prompt_tokens+a.block_sizes+[a.new_tokens,a.trials])<1: p.error('lengths and trials must be positive')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    dev=('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu') if a.device=='auto' else a.device
    dtype=torch.float16 if dev=='cuda' else torch.float32
    torch.manual_seed(0)
    def sync():
        if dev=='cuda': torch.cuda.synchronize()
        elif dev=='mps': torch.mps.synchronize()
    def clean():
        gc.collect()
        if dev=='cuda': torch.cuda.empty_cache()
    tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
    model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,torch_dtype=dtype,attn_implementation='eager').to(dev).eval()
    c=model.config
    if c.model_type!='llama': raise ValueError('Reference runtime requires a Llama-style model')
    if max(a.prompt_tokens)+max(a.new_tokens,4)>c.max_position_embeddings: raise ValueError('Context exceeds configured maximum')
    L,H,D=c.num_hidden_layers,c.num_key_value_heads,getattr(c,'head_dim',c.hidden_size//c.num_attention_heads)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    env=dict(model=a.model,revision=getattr(c,'_commit_hash',None),device=dev,dtype=str(dtype),torch=torch.__version__,transformers=transformers.__version__,platform=platform.platform(),gpu=torch.cuda.get_device_name() if dev=='cuda' else None,layers=L,kv_heads=H,head_dim=D,args=vars(a))
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    def make_pool(s,n): return PagedPool(L,(n+s-1)//s,H,s,D,device=dev,dtype=dtype)
    def get_ids(n):
        base=tok.encode('The red cat drinks milk. The quick brown fox jumps over the lazy dog. ',add_special_tokens=False)
        return torch.tensor([(base*((n+len(base)-1)//len(base)))[:n]],device=dev)
    def run_hf(ids,mode):
        model.set_attn_implementation({'sdpa':'sdpa','flash':'flash_attention_2'}.get(mode,'eager'))
        opts=dict(max_new_tokens=a.new_tokens,min_new_tokens=a.new_tokens,do_sample=False,use_cache=mode!='no_cache',pad_token_id=tok.eos_token_id)
        if mode=='static': opts.update(cache_implementation='static',disable_compile=True)
        return model.generate(ids,attention_mask=torch.ones_like(ids),**opts)[:,ids.shape[1]:]
    def run_paged(ids,s):
        model.set_attn_implementation('eager')
        pool=make_pool(s,ids.shape[1]+a.new_tokens)
        logits=prefill(model,pool,'r',ids); generated=[]
        for i in range(a.new_tokens):
            # Match HF min_new_tokens: suppress EOS for the entire fixed-length run.
            eos=model.generation_config.eos_token_id
            if eos is not None:
                logits=logits.clone(); logits[:, [eos] if isinstance(eos,int) else eos]=-float('inf')
            token=logits.argmax(-1,keepdim=True); generated.append(token)
            if i+1<a.new_tokens: logits=decode(model,pool,'r',token)
        used=pool.allocated_bytes('r'); total=pool.pool_bytes(); n=pool.lengths['r']
        pool.release('r')
        return torch.cat(generated,1),used,total,n
    @torch.inference_mode()
    def validate(ids,s):
        model.set_attn_implementation('eager')
        pool=make_pool(s,ids.shape[1]+4)
        native=model(input_ids=ids,use_cache=True); cache=native.past_key_values
        ref=native.logits[:,-1,:]; logits=prefill(model,pool,'check',ids)
        maxerr=(logits-ref).abs().max().item(); matches=0
        for _ in range(4):
            token=ref.argmax(-1,keepdim=True) # same token to both paths
            native=model(input_ids=token,past_key_values=cache,use_cache=True)
            cache=native.past_key_values; ref=native.logits[:,-1,:]
            logits=decode(model,pool,'check',token)
            maxerr=max(maxerr,(logits.float()-ref.float()).abs().max().item())
            matches+=int(logits.argmax(-1).item()==ref.argmax(-1).item())
            torch.testing.assert_close(logits.float(),ref.float(),atol=0.15 if dtype==torch.float16 else 1e-3,rtol=0.02 if dtype==torch.float16 else 1e-3)
        pool.release('check'); return maxerr,matches
    rows=[]; checks=[]
    with torch.inference_mode():
        for n in a.prompt_tokens:
            ids=get_ids(n)
            if 'paged' in a.modes:
                for s in a.block_sizes:
                    err,matches=validate(ids,s); checks.append(dict(prompt_tokens=n,block_size=s,max_abs_logit_error=err,top1_matches=matches,steps=4))
            baseline=run_hf(ids,'dynamic')
            modes=[(m,0) for m in a.modes if m!='paged']+([('paged',s) for s in a.block_sizes] if 'paged' in a.modes else [])
            # Warm each configuration; alternate ordering by trial.
            for mode,s in modes:
                (run_paged(ids,s) if s else run_hf(ids,mode)); sync()
            for trial in range(a.trials):
                for mode,s in (modes if trial%2==0 else modes[::-1]):
                    clean(); sync()
                    if dev=='cuda':
                        baseline_mem=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
                    else: baseline_mem=None
                    start=time.perf_counter()
                    if s: result,used,total,cached_n=run_paged(ids,s)
                    else: result=run_hf(ids,mode); used=total=cached_n=None
                    sync(); elapsed=time.perf_counter()-start
                    peak=torch.cuda.max_memory_allocated()-baseline_mem if dev=='cuda' else None
                    rows.append(dict(mode=mode,block_size=s,prompt_tokens=n,new_tokens=result.shape[1],trial=trial+1,seconds=elapsed,tokens_per_second=result.shape[1]/elapsed,exact_token_match=bool(torch.equal(result,baseline)),peak_extra_cuda_bytes=peak,paged_assigned_bytes=used,paged_pool_bytes=total,paged_cached_tokens=cached_n))
                    print(n,mode,s,trial+1,round(elapsed,4),flush=True)
                    with (out/'raw.csv').open('w',newline='') as f:
                        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    (out/'correctness.json').write_text(json.dumps(checks,indent=2))
    for n in a.prompt_tokens:
        for mode,s in dict.fromkeys((r['mode'],r['block_size']) for r in rows if r['prompt_tokens']==n):
            group=[r['seconds'] for r in rows if (r['prompt_tokens'],r['mode'],r['block_size'])==(n,mode,s)]
            print(f'{n} {mode} {s}: median {statistics.median(group):.4f}s')
if __name__=='__main__': main()
