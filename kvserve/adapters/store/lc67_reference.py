"""Slow independent tensor reference for startup/testing only, never measured requests."""
import torch
def rounded(x):return x.to(torch.bfloat16).float()
def had(x):
    shape=x.shape
    for step in (1,2,4,8,16,32,64,128):
        y=x.reshape(*shape[:-1],-1,2,step)
        a=y[...,0,:];b=y[...,1,:]
        x=torch.stack((rounded(a+b),rounded(a-b)),dim=-2).reshape(shape)
    return x
def reference(codec,rows):
    padded=(len(rows)+3)//4*4;ids=rows+[rows[-1]]*(padded-len(rows))
    out=[];codes=[];stats=[]
    for part in (0,1):
        data=torch.stack([t[ids,0] if part==0 else t[ids,0].transpose(-1,-2) for t in codec.tensors[part::2]]).reshape(12,padded*64,256).view(torch.float8_e5m2).float()
        transformed=rounded(had(data*codec.signs.float()[:,None,:])*.0625)
        levels=torch.tensor(codec.levels,device=data.device,dtype=torch.float32)
        if part==0:
            x=transformed.reshape(12,padded//4,256,256);lo=x.amin(-2,keepdim=True);hi=x.amax(-2,keepdim=True)
            span=torch.maximum(rounded(hi-lo),torch.tensor(1e-5,device=data.device,dtype=torch.bfloat16).float())
            scale=rounded(span/(levels[:,None,None,None]-1))
        else:
            x=transformed;lo=x.amin(-1,keepdim=True);hi=x.amax(-1,keepdim=True)
            span=torch.maximum(rounded(hi-lo),torch.tensor(1e-5,device=data.device,dtype=torch.bfloat16).float())
            scale=rounded(span/(levels[:,None,None]-1))
        q=rounded(rounded(x-lo)/scale).round().clamp_min(0)
        q=torch.minimum(q,levels.reshape((12,)+(1,)*(q.ndim-1)))
        dequant=rounded(rounded(q*scale)+lo).reshape(12,padded*64,256)
        restored=rounded(had(dequant)*(.0625*codec.signs.float()[:,None,:])).reshape(12,padded,64,256)
        out.append(restored[:,:len(rows)].clamp(-57344,57344).to(torch.float8_e5m2).view(torch.uint8));codes.append(q.reshape(-1).to(torch.uint8));stats.append((lo.reshape(-1).to(torch.bfloat16),scale.reshape(-1).to(torch.bfloat16)))
    return out,codes,stats
