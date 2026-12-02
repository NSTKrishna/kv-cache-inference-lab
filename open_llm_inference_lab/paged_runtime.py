"""Reference paged decode for Llama/SmolLM2. Not a fused GPU kernel."""
import math
import torch

class PagedPool:
    def __init__(self, layers, blocks, heads, block_size, dim, *, device, dtype):
        self.layers, self.blocks, self.heads, self.S, self.dim = layers, blocks, heads, block_size, dim
        self.k = [torch.empty(blocks, heads, block_size, dim, device=device, dtype=dtype) for _ in range(layers)]
        self.v = [torch.empty_like(x) for x in self.k]
        # Deliberately noncontiguous order to test block-table indirection.
        self.free = list(range(0, blocks, 2)) + list(range(1, blocks, 2))
        self.tables, self.lengths = {}, {}
    def create(self, rid):
        if rid in self.tables: raise ValueError('duplicate request')
        self.tables[rid], self.lengths[rid] = [], 0
    def reserve(self, rid, n):
        old = self.lengths[rid]
        end = old + n
        needed = math.ceil(end/self.S) - len(self.tables[rid])
        if needed > len(self.free): raise MemoryError('KV block pool exhausted')
        for _ in range(needed): self.tables[rid].append(self.free.pop(0))
        self.lengths[rid] = end
        return old
    def write(self, rid, layer, start, k, v):
        # k/v [Hkv, T, D]; chunk writes avoid per-token copies on prefill.
        assert k.shape == v.shape and k.ndim == 3
        assert start + k.shape[1] <= self.lengths[rid]
        i = 0
        while i < k.shape[1]:
            logical, off = divmod(start+i, self.S)
            p = self.tables[rid][logical]
            count = min(self.S-off, k.shape[1]-i)
            self.k[layer][p,:,off:off+count].copy_(k[:,i:i+count])
            self.v[layer][p,:,off:off+count].copy_(v[:,i:i+count])
            i += count
    def tiles(self, rid, layer):
        n = self.lengths[rid]
        for j,p in enumerate(self.tables[rid]):
            valid = min(self.S, n-j*self.S)
            if valid > 0: yield self.k[layer][p,:,:valid], self.v[layer][p,:,:valid]
    def release(self, rid):
        self.free.extend(self.tables.pop(rid)); del self.lengths[rid]
    def bytes_per_block(self):
        return 2*self.layers*self.heads*self.S*self.dim*self.k[0].element_size()
    def allocated_bytes(self, rid): return len(self.tables[rid])*self.bytes_per_block()
    def pool_bytes(self): return self.blocks*self.bytes_per_block()

def block_attention(q, tiles, scale=None):
    """q [Hq,D], tiles of [Hkv,T,D]. Stable GLOBAL softmax; no full KV gather."""
    hq, d = q.shape
    scale = d**-0.5 if scale is None else scale
    qf = q.float()
    m = torch.full((hq,), -float('inf'), device=q.device)
    z = torch.zeros(hq, device=q.device)
    acc = torch.zeros((hq,d), device=q.device)
    for k,v in tiles:
        assert hq % k.shape[0] == 0
        g = hq//k.shape[0]
        # GQA: consecutive query heads share each KV head.
        k = k.float().repeat_interleave(g, dim=0)
        v = v.float().repeat_interleave(g, dim=0)
        scores = torch.einsum('hd,htd->ht',qf,k)*scale
        new_m = torch.maximum(m,scores.amax(dim=-1))
        old_factor = torch.exp(m-new_m)
        weights = torch.exp(scores-new_m[:,None])
        z = z*old_factor + weights.sum(dim=-1)
        acc = acc*old_factor[:,None] + torch.einsum('ht,htd->hd',weights,v)
        m = new_m
    return (acc/z[:,None]).to(q.dtype)

def prefill(model, pool, rid, ids):
    """Native model prefill; copy actual per-layer KV into the paged pool."""
    assert ids.shape[0] == 1
    pool.create(rid)
    pool.reserve(rid, ids.shape[1])
    out = model(input_ids=ids,use_cache=True)
    cache = out.past_key_values
    for i in range(pool.layers):
        if hasattr(cache, 'layers'):
            k,v = cache.layers[i].keys, cache.layers[i].values
        else:
            k,v = cache[i]
        pool.write(rid,i,0,k[0],v[0])
    return out.logits[:,-1,:].clone()

def decode(model, pool, rid, token):
    """Run ALL pretrained decoder layers for one actual token, with paged KV."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    assert token.shape == (1,1)
    pos = pool.reserve(rid,1)
    base = model.model
    x = base.embed_tokens(token)
    position_ids = torch.tensor([[pos]],device=x.device)
    cos,sin = base.rotary_emb(x,position_ids)
    for i, layer in enumerate(base.layers):
        a = layer.self_attn
        residual = x
        h = layer.input_layernorm(x)
        d = pool.dim
        q = a.q_proj(h).view(1,1,-1,d).transpose(1,2)
        k = a.k_proj(h).view(1,1,-1,d).transpose(1,2)
        v = a.v_proj(h).view(1,1,-1,d).transpose(1,2)
        q,k = apply_rotary_pos_emb(q,k,cos,sin)
        pool.write(rid,i,pos,k[0],v[0])
        o = block_attention(q[0,:,0,:],pool.tiles(rid,i),a.scaling)
        x = residual + a.o_proj(o.reshape(1,1,-1))
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return model.lm_head(base.norm(x))[:,-1,:]
