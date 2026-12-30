"""Independent CPU replay of MZC1. No accelerator or model execution."""
import numpy as np, hashlib,struct
import torch
from pathlib import Path
from functools import lru_cache
def sha(x): return hashlib.sha256(x).hexdigest()
@lru_cache(None)
def cuts():
    a=(Path(__file__).resolve().parents[1] / 'kernels/best280h/thresholds.inc').read_text().split('{')[1].split('}')[0].strip().strip(',')
    tab=np.fromstring(a,sep=',',dtype=np.uint32)
    assert tab.size==65536
    return tab.reshape(256,256)
def ordered(a):
    return np.where((a&127)==127,128,np.where(a>=128,255-a,a^128)).astype('u1')
def one(x,key,level):
    x=ordered(np.ascontiguousarray(x))
    n=x.shape[0]
    if key:
        index=np.arange(0,n,4)
        a=np.minimum.reduceat(x.min(1),index,axis=0)
        b=np.maximum.reduceat(x.max(1),index,axis=0)
        stop=cuts()[a,b].repeat(4,axis=0)[:n,None,:]
    else:
        a=x.min(2);b=x.max(2)
        stop=cuts()[a,b][:,:,None]
    if level==2:q=(x>=(stop&255)).astype('u1')
    else:q=(x>=((stop>>8)&255)).astype('u1')+(x>=(stop>>16)).astype('u1')
    return np.stack([b,a],axis=-1),q
def frame(data,pp,h,levels):
    # Per-page quantized tensors with the transport layout written independently from the HIP kernels.
    km,vm,k,v,L=[],[],[],[],[]
    for i,lev in enumerate(levels,46*pp):
        a=data[i]
        x,y=(a[:,:,h,:192],a[:,:,h,192:]) if i%4==3 else (a[:,0,:,h,:],a[:,1,:,h,:])
        s,q=one(x,1,lev);km.append(s);k.append(q)
        s,q=one(y,0,lev);vm.append(s);v.append(q)
        L.extend([lev]*len(a))
    n=len(L);g=sum(map(len,km)); meta=b''.join(np.concatenate(ms).tobytes() for ms in (km,vm))
    assert len(meta)==(g*192+n*64)*2
    K=np.concatenate(k).reshape(n,4,16,3,16,4).transpose(0,3,2,4,1,5).reshape(n,3,256,16)
    v=np.concatenate(v).reshape(n,2,32,192)
    V=np.concatenate([v[:,:,:,:128].reshape(n,2,256,16),v[:,:,:,128:].reshape(n,2,256,8)],axis=-1)
    return n,g,np.array(L),meta,K,V
def masks(K,V,L):
    hi=L==3
    bitsK=np.where(hi[:,None,None,None],K!=1,K!=0)
    bitsV=np.where(hi[:,None,None,None],V!=1,V!=0)
    row=np.empty((len(L),3072),'u1')
    row[:,:1536]=np.packbits(bitsK,axis=-1,bitorder='little').reshape(len(L),-1)
    arr=row[:,1536:].reshape(len(L),2,768)
    Vp=np.packbits(bitsV,axis=-1,bitorder='little')
    arr[:,:,:512]=Vp[:,:,:,:2].reshape(len(L),2,-1);arr[:,:,512:]=Vp[:,:,:,2]
    return row,bitsK,bitsV
def reference(F):
    n,g,L,meta,K,V=F
    row,bk,bv=masks(K,V,L)
    sizes=np.zeros((n,5),'i4')
    h=hashlib.sha256();h.update(meta);h.update(row)
    for page in np.flatnonzero(L==3):
        for k in range(5):
            q,m=(K[page,k],bk[page,k]) if k<3 else (V[page,k-3],bv[page,k-3])
            z=np.packbits(q[m]==2,bitorder='little').tobytes()
            z+=b'\x00'*(-len(z)%16)
            sizes[page,k]=len(z)
            h.update(z)
    return h.hexdigest(),sizes,n,g
def audit(wire,ref):
    want,sz,n,g=ref
    length,errors,nn,gg,magic=struct.unpack_from('<5I',wire)
    assert (length,errors,nn,gg,magic)==(len(wire),0,n,g,0x31435a4d)
    t=np.frombuffer(wire,dtype='<u4',count=n*5,offset=64).reshape(n,5)
    meta=(64+20*n+127)&~127
    end=meta+2*(g*192+n*64)+3072*n
    assert not any(wire[64+20*n:meta])
    off=(t&0xfffff)*16
    size=(t>>20)*16
    assert np.array_equal(size,sz)
    used=off[size>0].argsort()
    assert np.array_equal(off[size>0][used],end+np.cumsum(size[size>0][used])-size[size>0][used])
    assert end+int(size.sum())==length
    h=hashlib.sha256();h.update(wire[meta:end])
    for start,count in zip(off.ravel(),size.ravel()):
        if count:h.update(wire[start:start+count])
    assert h.hexdigest()==want,('CPU vs packet',want,h.hexdigest())
    return want


def ref(x,k,l):
    def br(v):return v.bfloat16().float()
    y=x.contiguous().view(torch.float8_e4m3fn).float().view(-1,192)
    groups=y.split(256) if k else (y,)
    z=[]
    for y in groups:
        mn=y.amin(0 if k else 1,keepdim=True);mx=y.amax(0 if k else 1,keepdim=True)
        scale=br(br(mx-mn).clip(min=float(br(torch.tensor(1.e-5))))/(l-1))
        q=br(br(y-mn)*scale.reciprocal()).round().clip(0,l-1)
        z.append(br(br(q*scale)+mn).clip(-448,448).to(torch.float8_e4m3fn).view(torch.uint8))
    return torch.cat(z,0).view(x.shape)
def expected(fr,data,lev):
    h=hashlib.sha256()
    for j,l in enumerate(lev,fr.pp*46):
        x=torch.from_numpy(data[j])
        if j%4==3:
            k,v=x[:,:,fr.h,:192],x[:,:,fr.h,192:]
            out=torch.cat((ref(k,True,l),ref(v,False,l)),dim=-1)
        else:
            k,v=x[:,0,:,fr.h],x[:,1,:,fr.h]
            out=torch.stack((ref(k,True,l),ref(v,False,l)),dim=1)
        h.update(out.contiguous().numpy())
    return h.hexdigest()


def e4(x):
    x=np.asarray(x);u=(x&127).astype(np.int16)
    return np.where(x&128,-1.,1.)*np.where(u<8,u/512.,np.exp2((u>>3)-7.)*(1+(u&7)/8.))
def fp8(x):
    z=np.ascontiguousarray(np.abs(x),dtype=np.float32)
    i=z.view(np.uint32)-(120<<23)
    w=np.where(z<1/64,np.rint(z*512),(i+0x7ffff+((i>>20)&1))>>20)
    return np.asarray(w,np.uint8)|(((x<0)&(w!=0)).astype(np.uint8)<<7)
def group(m):return {4:256,5:64,6:32}[m]
def q4(x,mode):
    t=x.reshape(-1,group(mode));m=np.max(t&127,axis=1,keepdims=True)
    val=e4(t);top=e4(m)
    q=np.floor(7*np.abs(val)/np.where(top==0,1,top)+.5).astype(np.uint8)
    return m,q|((t>>4)&8)
def rec4(m,q):
    return fp8(np.where(q&8,-1.,1.)*(q&7)*e4(m)/7.).reshape(-1,8,256)
def unpack4(payload,p,mode):
    n=p*2048//group(mode)
    assert len(payload)==64+n+p*1024
    m=np.frombuffer(payload,dtype='u1',count=n,offset=64).reshape(n,1)
    assert m.max()<127
    v=np.frombuffer(payload,dtype='u1',offset=64+n)
    q=np.stack((v&15,v>>4),axis=1).reshape(n,-1)
    return rec4(m,q)


def original(y):
    p=y.cpu().numpy().copy().view('<u2').reshape(-1,256)
    exp=(p>>7)&255
    esc=((exp<123)|(exp>129)).sum(-1,dtype=np.int64)
    size=int(64+356*len(p)+np.minimum((esc+3)&-4,160).sum())
    return size,p,esc

def inspect(data,info,source_id):
    size,p,esc=info
    n=len(p)
    assert len(data)==size and source_id in (0,4)
    h=np.frombuffer(data,dtype='<u4',count=16)
    assert h[:5].tolist()==[size,0x31314254,n,source_id,123] and not h[5:].any()
    tags=np.frombuffer(data,dtype='<u4',count=n,offset=64).astype('i8')
    assert np.array_equal(tags!=0,esc!=0)
    literal=tags>>31!=0
    assert np.array_equal(literal,esc>=160)
    offsets=tags & 0x7fffffff
    lengths=np.minimum(160,(esc+3)&-4)
    occupied=esc>0
    order=np.argsort(offsets[occupied])
    start=64+n*356
    assert start+lengths.sum()==size
    assert np.array_equal(offsets[occupied][order],start+np.cumsum(lengths[occupied][order])-lengths[occupied][order])
    w=np.frombuffer(data,dtype='u1')
    fixed=w[64+4*n:start].reshape(n,352)
    sg=fixed[:,:256].astype('u2')
    lo=fixed[:,256:320].astype('u2')
    hi=(fixed[:,320:,None]>>np.array([0,4],dtype='u2'))&15
    codes=(lo|(hi.reshape(n,64)<<8))
    exp=(codes[:,:,None]>>np.arange(0,12,3))&7
    a=(exp==7)
    assert np.array_equal(a[~literal].sum((1,2)),esc[~literal])
    exp+=123
    if np.any(literal):
        sp=w[offsets[literal,None]+np.arange(160)]
        exp[literal]=np.concatenate((fixed[literal,256:],sp),axis=1).reshape(-1,64,4)
    a[literal]=False
    col=a.transpose(0,2,1).reshape(n,-1)
    j,k=np.nonzero(col)
    rel=np.cumsum(col,1,dtype=np.int64)[j,k]-1
    exp[j,k%64,k//64]=w[offsets[j]+rel]
    for i in range(3):
        pad=esc+i<lengths
        assert not w[(offsets+esc+i)[pad]].any()
    check=(sg&127)|((sg&128)<<8)|(exp.reshape(n,256)<<7)
    assert np.array_equal(check,p)
    return int(esc.sum())
