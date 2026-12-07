"""Scalar MixHQ packet format retained from the OpenMRCR reference codec."""

from collections import defaultdict
import ctypes as C
import hashlib
import json

import numpy as np
import torch

from aime_codec import LC, LC_CHAIN, restore_entry
from codecs_ref import pack4


DTYPES = {str(t): t for t in (torch.uint8, torch.bfloat16, torch.float32, torch.int16,
                             torch.int32, torch.int64, torch.float16, torch.bool)}


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def reference_label(tensor):
    return str(tensor.dtype), tuple(tensor.shape), digest(tensor)


class WireLC(LC):
    def compress(self, symbols):
        source = symbols.to("cuda")
        out = torch.empty(self.maximum(source.numel()), dtype=torch.uint8, device="cuda")
        length = C.c_longlong()
        rc = self.encode(LC_CHAIN, source.data_ptr(), source.numel(), out.data_ptr(), out.numel(),
                         C.byref(length), torch.cuda.current_stream().cuda_stream)
        if rc or not 0 < length.value <= out.numel():
            raise ValueError(f"LC encode failed with status {rc}")
        return out[:length.value].cpu()

    def decompress(self, payload, count):
        source = payload.to("cuda")
        out = torch.empty(count, dtype=torch.uint8, device="cuda")
        written = C.c_longlong()
        rc = self.decode(LC_CHAIN, source.data_ptr(), source.numel(), out.data_ptr(), count,
                         C.byref(written), torch.cuda.current_stream().cuda_stream)
        decoded = out.cpu()
        if rc or written.value != count:
            raise ValueError(f"LC decode failed with status {rc}")
        return decoded


class Bundle:
    def __init__(self, directory, lc):
        self.root = directory
        self.lc = lc
        self.blobs = []
        self.byte_by_group = defaultdict(int)
        self.handle = (directory / "wire.bin").open("w+b")
        self.index = {}
        self.read_cache = {}

    def blob(self, tensor, category, transform=None):
        data = tensor.contiguous()
        if not data.numel():
            raise ValueError("Empty wire tensor")
        key = (reference_label(data), transform, category)
        if key in self.index:
            index = self.index[key]
            self.blobs[index]["references"] += 1
            return index
        raw = data.view(torch.uint8).flatten()
        stored, transform_used = raw, "raw"
        if transform == "symbols":
            encoded = self.lc.compress(raw)
            if len(encoded) < len(raw):
                stored, transform_used = encoded, "lc"
        elif transform in ("addressing", "verified_planes"):
            if data.element_size() == 1:
                planes = raw
            else:
                planes = raw.view(-1, data.element_size()).T.contiguous().flatten()
            encoded = self.lc.compress(planes)
            if len(encoded) < len(raw):
                try:
                    if torch.equal(self.lc.decompress(encoded, planes.numel()), planes):
                        stored, transform_used = encoded, "lc_planes"
                except ValueError:
                    pass
        size = stored.numel()
        index = len(self.blobs)
        record = {"offset": self.handle.tell(), "size": size, "raw": raw.numel(),
                  "shape": list(data.shape), "dtype": str(data.dtype), "codec": transform_used,
                  "sha256": key[0][-1], "category": category, "references": 1}
        self.blobs.append(record)
        self.index[key] = index
        self.handle.write(stored.numpy().tobytes())
        self.byte_by_group[category] += size
        return index

    def unblob(self, index):
        if index in self.read_cache:
            return self.read_cache[index]
        frame = self.blobs[index]
        self.handle.seek(frame["offset"])
        contents = self.handle.read(frame["size"])
        if len(contents) != frame["size"]:
            raise ValueError("Truncated LC wire frame")
        wire = torch.frombuffer(bytearray(contents), dtype=torch.uint8)
        dtype = DTYPES[frame["dtype"]]
        if frame["codec"] != "raw":
            wire = self.lc.decompress(wire, frame["raw"])
            width = torch.empty((), dtype=dtype).element_size()
            if frame["codec"] == "lc_planes":
                wire = wire.view(width, -1).T.contiguous().flatten()
        value = wire.view(dtype).reshape(frame["shape"])
        if digest(value) != frame["sha256"]:
            raise ValueError(f"Wire digest mismatch for {frame['category']} {frame['codec']} {frame['shape']}")
        if frame["references"] > 1:
            self.read_cache[index] = value
        return value

    def record_value(self, value):
        if isinstance(value, torch.Tensor):
            return {"tensor": self.blob(value, "addressing", "addressing")}
        if isinstance(value, dict):
            return {k: self.record_value(v) for k, v in value.items()}
        return value

    def load_value(self, value):
        if isinstance(value, dict):
            if set(value) == {"tensor"}:
                return self.unblob(value["tensor"])
            return {k: self.load_value(v) for k, v in value.items()}
        return value

    def quant_record(self, encoded, category, symbols, lossless_metadata=False):
        record = {k: v for k, v in encoded.items() if not isinstance(v, torch.Tensor)}
        record["tensors"] = {}
        for name, v in encoded.items():
            if isinstance(v, torch.Tensor):
                code = name == "data"
                transform = ("symbols" if symbols and code else
                             "verified_planes" if lossless_metadata and v.element_size()>1 else None)
                record["tensors"][name] = self.blob(v, category, transform)
        return record

    def load_quant(self, item):
        metadata = {k: v for k, v in item.items() if k != "tensors"}
        return {**metadata, **{k: self.unblob(v) for k, v in item["tensors"].items()}}


def partition_decode(bundle, item):
    item = bundle.load_quant(item)
    if item.get("algorithm") != "mixhq_affine":
        raise ValueError("Expected the fixed 4-bit affine high tier")
    item["data"] = pack4(item["data"])
    return restore_entry(item)[:, 0, :]


def pack_width(symbols, width):
    symbols = np.asarray(symbols, dtype=np.uint8).reshape(-1)
    if not symbols.size:
        return b""
    pad = -len(symbols) % 8
    symbols = np.pad(symbols, (0,pad)) if pad else symbols
    if width == 8:
        return symbols[:len(symbols)-pad if pad else len(symbols)].tobytes()
    shifts = np.arange(8,dtype=np.uint64)*width
    chunks = np.sum(symbols.reshape(-1,8).astype(np.uint64)<<shifts,axis=1,dtype=np.uint64)
    return chunks.astype("<u8").view(np.uint8).reshape(-1,8)[:,:width].copy().tobytes()


def unpack_width(data, width, count):
    if not count:
        return np.empty(0,dtype=np.uint8)
    if width == 8:
        return np.frombuffer(data,dtype=np.uint8,count=count).copy()
    bytes_ = np.frombuffer(data,dtype=np.uint8).reshape(-1,width)
    chunks = np.zeros((len(bytes_),8),dtype=np.uint8)
    chunks[:,:width] = bytes_
    shifts = np.arange(8,dtype=np.uint64)*width
    return ((chunks.view("<u8")>>shifts)&((1<<width)-1)).astype(np.uint8).reshape(-1)[:count]


def palette_encode(x, widths):
    counts=np.bincount(x,minlength=256)
    lut=np.argsort(-counts,kind="stable")
    cumulative=np.cumsum(counts[lut])
    sizes=[((len(x)+7)//8)*w + len(x)-int(cumulative[(1<<w)-2]) + (1<<w)-1+72 for w in widths]
    optimum=int(np.argmin(sizes))
    if sizes[optimum]>=len(x):
        return x.tobytes(), {"mode":"raw","bytes":len(x)}
    w=widths[optimum]
    sentinel=(1<<w)-1
    palette=lut[:sentinel].astype(np.uint8)
    encode=np.full(256,sentinel,dtype=np.uint8)
    encode[palette]=np.arange(sentinel,dtype=np.uint8)
    ids=encode[x]
    coded=pack_width(ids,w)
    tail=x[ids==sentinel].tobytes()
    payload=coded+tail
    return payload,{"mode":"palette","w":w,"prefix":len(coded),"lut":palette.tolist(),"bytes":len(payload)}


def palette_decode(data, row, count):
    if row["mode"]=="raw":
        return np.frombuffer(data,dtype=np.uint8,count=count).copy()
    ids=unpack_width(data[:row["prefix"]],row["w"],count)
    lut=np.array(row["lut"]+[0],dtype=np.uint8)
    values=lut[ids]
    values[ids==len(lut)-1]=np.frombuffer(data[row["prefix"]:],dtype=np.uint8)
    return values


class QuantBundle(Bundle):
    def packed_binary(self, values):
        packed=pack_width(values,1)
        if not values.size:
            return packed, "bit"
        symbols=torch.from_numpy(values.copy()).byte()
        dest=self.lc.compress(symbols)
        if dest.numel() < len(packed) and torch.equal(self.lc.decompress(dest,len(values)),symbols):
            return dest.numpy().tobytes(),"lc"
        return packed,"bit"

    def load_binary(self, payload, mode, values):
        if mode=="bit":
            return unpack_width(payload,1,values)
        value=torch.from_numpy(np.frombuffer(payload,dtype=np.uint8).copy())
        return self.lc.decompress(value,values).numpy()

    def ternary_payload(self, arr):
        y=arr.reshape(-1)
        n=y.size
        nonzero=np.flatnonzero(y)
        signs=(y[nonzero]==2).astype(np.uint8)
        coord_bits=pack_width(signs,1)
        if len(nonzero):
            gaps=np.diff(nonzero,prepend=-1)
            units=np.minimum(gaps,255).astype(np.uint8)
            escapes=gaps[units==255].astype("<u4").tobytes()
            packed, desc=palette_encode(units,(2,3,4,5,6,7))
            gap_payload=packed+escapes+coord_bits
            gap_meta={"mode":"gaps","nonzero":int(len(nonzero)),"gap_palette":desc,
                      "escape_bytes":len(escapes),"sign_offset":len(packed)+len(escapes)}
        else:
            return b"",{"mode":"none"}
        stride=32
        pad=-n%stride
        scan=np.pad(y,(0,pad)) if pad else y
        boolean=(scan.reshape(-1,stride)!=0)
        active=boolean.any(axis=1)
        active_bits, m1=self.packed_binary(active.astype(np.uint8))
        active_data,m2=self.packed_binary(boolean[active].reshape(-1).astype(np.uint8))
        bundle=active_bits+active_data+coord_bits
        block_meta={"mode":"blocks","stride":stride,"blocks":len(active),"active":int(active.sum()),
                    "nonzero":int(len(nonzero)),"m1":m1,"m2":m2,
                    "offset1":len(active_bits),"offset2":len(active_bits)+len(active_data)}
        plain=pack_width(y,2)
        return min(((gap_payload,gap_meta),(bundle,block_meta),(plain,{"mode":"fixed2"})),
                   key=lambda r:len(r[0])+len(json.dumps(r[1])))

    def ternary_decode(self, payload, spec, n):
        kind=spec["mode"]
        if kind=="fixed2":
            return unpack_width(payload,2,n)
        y=np.zeros(n,dtype=np.uint8)
        if kind=="none":
            return y
        if kind=="gaps":
            meta=spec["gap_palette"]
            gaps=palette_decode(payload[:meta["bytes"]],meta,spec["nonzero"]).astype(np.int64)
            gaps[gaps==255]=np.frombuffer(payload[meta["bytes"]:spec["sign_offset"]],dtype="<u4")
            locations=np.cumsum(gaps)-1
            y[locations]=unpack_width(payload[spec["sign_offset"]:],1,spec["nonzero"])+1
            return y
        stride=spec["stride"]
        active=self.load_binary(payload[:spec["offset1"]],spec["m1"],spec["blocks"]).astype(bool)
        signs=unpack_width(payload[spec["offset2"]:],1,spec["nonzero"])
        mask=self.load_binary(payload[spec["offset1"]:spec["offset2"]],spec["m2"],spec["active"]*stride)
        groups=np.zeros((spec["blocks"],stride),dtype=np.uint8)
        compact=np.zeros(mask.size,dtype=np.uint8)
        compact[mask!=0]=signs+1
        groups[active]=compact.reshape(-1,stride)
        return groups.reshape(-1)[:n]

    def compact_store(self,tensor,category,transform):
        data=tensor.contiguous()
        signature=(reference_label(data),transform,category)
        if signature in self.index:
            index=self.index[signature]
            self.blobs[index]["references"]+=1
            return index
        raw=data.view(torch.uint8).flatten().numpy()
        spec={}
        if transform=="low_ternary":
            packed,spec=self.ternary_payload(raw)
        elif transform=="dense3":
            packed=pack_width(raw,3)
            spec={"mode":"fixed3"}
        elif transform=="gdn_nibbles":
            a=np.stack([raw&15,raw>>4],axis=-1).reshape(-1)
            packed,meta=palette_encode(a,(2,3))
            if len(packed)+len(json.dumps(meta))>=len(raw):
                return super().blob(data,category,None)
            spec={"mode":"nibbles","alpha":meta}
        else:
            width=data.element_size()
            planes=raw.reshape(-1,width).T.copy()
            frames=[palette_encode(x,(2,3,4,5,6,7)) for x in planes]
            packed=b"".join(x[0] for x in frames)
            spec={"mode":"planes","planes":[x[1] for x in frames]}
            if len(packed)+len(json.dumps(spec))>=len(raw):
                return super().blob(data,category,None)
        index=len(self.blobs)
        record={"offset":self.handle.tell(),"size":len(packed),"raw":len(raw),"shape":list(data.shape),
                "dtype":str(data.dtype),"codec":"quant_compact","spec":spec,
                "sha256":signature[0][-1],"category":category,"references":1}
        self.handle.write(packed)
        self.blobs.append(record)
        self.byte_by_group[category]+=len(packed)
        self.index[signature]=index
        return index

    def blob(self,tensor,category,transform=None):
        if transform in ("low_ternary","dense3"):
            return self.compact_store(tensor,category,transform)
        if category in ("exact","gdn_conv","gdn_ssm") and transform=="verified_planes":
            return self.compact_store(tensor,category,"exact_palette")
        if category in ("gdn_conv","gdn_ssm") and tensor.dtype==torch.uint8 and transform is None:
            return self.compact_store(tensor,category,"gdn_nibbles")
        return super().blob(tensor,category,transform)

    def unblob(self,index):
        if index in self.read_cache:
            return self.read_cache[index]
        d=self.blobs[index]
        if d["codec"]!="quant_compact":
            return super().unblob(index)
        self.handle.seek(d["offset"])
        payload=self.handle.read(d["size"])
        if d["size"]!=len(payload):
            raise ValueError("Truncated scalar-quant frame")
        spec=d["spec"]
        kind=spec["mode"]
        if kind=="planes":
            width=len(spec["planes"])
            offset=0
            planes=[]
            for p in spec["planes"]:
                stop=offset+p["bytes"]
                planes.append(palette_decode(payload[offset:stop],p,d["raw"]//width))
                offset=stop
            y=np.stack(planes,axis=1).reshape(-1)
        elif kind=="nibbles":
            cells=palette_decode(payload,spec["alpha"],d["raw"]*2).reshape(-1,2)
            y=cells[:,0]|(cells[:,1]<<4)
        elif kind=="fixed3":
            y=unpack_width(payload,3,d["raw"])
        else:
            y=self.ternary_decode(payload,spec,d["raw"])
        tensor=torch.from_numpy(np.ascontiguousarray(y)).view(DTYPES[d["dtype"]]).reshape(d["shape"])
        if digest(tensor)!=d["sha256"]:
            raise ValueError(f"Scalar packet digest failed: {d['category']}/{kind}/{d['shape']}")
        if d["references"]>1:
            self.read_cache[index]=tensor
        return tensor

    def quantized(self, encoded, category, transform):
        rec={k:v for k,v in encoded.items() if not isinstance(v,torch.Tensor)}
        rec["tensors"]={}
        for k,v in encoded.items():
            if isinstance(v,torch.Tensor):
                rec["tensors"][k]=self.blob(v,category,transform if k=="data" else None)
        return rec


def quant_low(x,thresholds,role):
    original,dim=x.shape
    if role=="k":
        block=512
        missing=(-original)%block
        padding=x[-1:].expand(missing,-1)
        z=torch.cat((x,padding)) if missing else x
        tx=z.reshape(-1,block,dim)
        th=torch.cat((thresholds,thresholds[-1:].expand(missing))) if missing else thresholds
        limits=th.reshape(-1,block,1)
        axis=1
    else:
        block=1
        tx=x.reshape(original,1,dim)
        limits=thresholds.reshape(original,1,1)
        axis=2
    center=tx.mean(axis,keepdim=True)
    res=tx-center
    rms=res.square().mean(axis,keepdim=True).sqrt().clamp_min(1e-8)
    keep=res.abs()>limits*rms
    aff=torch.where(keep,res.sign(),0.)
    scale=(res*aff).sum(axis,keepdim=True)/(aff.square().sum(axis,keepdim=True).clamp_min(1))
    center=center-(aff*scale).mean(axis,keepdim=True)
    sign=torch.where(aff>0,1,torch.where(aff<0,2,0)).to(torch.uint8)
    return {"data":sign.reshape(-1,dim)[:original].contiguous(),
            "scale":scale.to(torch.bfloat16),"center":center.to(torch.bfloat16),
            "axis":role,"block":block}


def dequant_low(record):
    ids=record["data"]
    rows,dim=ids.shape
    if record["axis"]=="k":
        block=record["block"]
        missing=(-rows)%block
        if missing:
            ids=torch.cat((ids,torch.zeros((missing,dim),dtype=torch.uint8)))
        ids=ids.reshape(-1,block,dim)
    else:
        ids=ids.reshape(rows,1,dim)
    sign=torch.where(ids==1,1.,torch.where(ids==2,-1.,0.))
    return (sign*record["scale"].float()+record["center"].float()).reshape(-1,dim)[:rows].to(torch.bfloat16)


def encode_high(entry,ids):
    """Match baseline 16-level reconstruction, quantizing only protected values."""
    role=entry["role"]
    raw=entry["data"]
    selected=raw[ids].float()
    if role=="k":
        lo=raw.amin(dim=0,keepdim=True).float()
        hi=raw.amax(dim=0,keepdim=True).float()
    else:
        lo=selected.amin(dim=-1,keepdim=True)
        hi=selected.amax(dim=-1,keepdim=True)
    scale=(hi-lo).clamp_min(1e-5)/15
    codes=((selected-lo)/scale).round().clamp(0,15).to(torch.uint8).flatten()
    return {"algorithm":"mixhq_affine","data":codes,"scale":scale,"offset":lo,
            "levels":16,"meta":{"n":codes.numel(),"shape":list(selected.shape),"dtype":"bfloat16"}}
