import torch
from paged_runtime import PagedPool, block_attention

def test_noncontiguous_gqa():
    torch.manual_seed(9)
    p=PagedPool(2,8,3,4,8,device='cpu',dtype=torch.float32)
    p.create('A'); p.reserve('A',3)
    p.create('B'); p.reserve('B',9)
    p.reserve('A',4)
    assert p.tables['A']==[0,1] and p.tables['B']==[2,4,6]
    q=torch.randn(9,8)
    for layer in range(2):
        for rid,n in [('A',7),('B',9)]:
            k,v=torch.randn(3,n,8),torch.randn(3,n,8)
            p.write(rid,layer,0,k,v)
            actual=block_attention(q,p.tiles(rid,layer))
            kr,vr=k.repeat_interleave(3,0),v.repeat_interleave(3,0)
            expected=torch.einsum('ht,htd->hd', (torch.einsum('hd,htd->ht',q,kr)/8**0.5).softmax(-1),vr)
            torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    p.release('A'); p.release('B'); assert len(p.free)==8

if __name__=='__main__':
    test_noncontiguous_gqa(); print('PASS: noncontiguous allocation, GQA, global softmax, partial blocks, release')
