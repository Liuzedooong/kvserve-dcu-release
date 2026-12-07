"""Prompt-only OpenMRCR routing, retained from the frozen quality protocol."""

import json
import re
from time import perf_counter

import torch


ORDINAL = re.compile(
    r"\b([1-9][0-9]*)(?:st|nd|rd|th)\b\s*(?:\(\s*1\s+indexed\s*\)\s*)?"
    r"([^.!?\n]{2,160}\babout\b[^.!?\n]{1,180})(?=[.!?\n]|$)", re.I
)
CREATION = re.compile(r"^\s*(?:write|draft|compose|create|generate)\s+", re.I)
ARTICLE = re.compile(r"^(?:a|an|the)\s+", re.I)
LOW_THRESHOLD=2.10
FIRST_ANCHOR=128
LAST_ANCHOR=64
ROLE_MARGIN=12


def canonical(text):
    text=CREATION.sub("",text)
    text=ARTICLE.sub("",text.strip())
    text=re.sub(r"\s+"," ",text.strip().rstrip(".!?")).casefold()
    return text


def resolve_reference(messages):
    """Return the requested prior assistant turn, or None for the uniform policy."""
    if not messages or messages[-1].get("role")!="user" or not isinstance(messages[-1].get("content"),str):
        return None
    refs=list(ORDINAL.finditer(messages[-1]["content"]))
    if len(refs)!=1:
        return None
    ref=refs[0]
    ordinal=int(ref[1])
    subject=canonical(ref[2])
    matches=[]
    for i in range(len(messages)-1):
        a,b=messages[i:i+2]
        if a.get("role")!="user" or b.get("role")!="assistant" or not isinstance(a.get("content"),str):
            continue
        if canonical(a["content"])==subject:
            matches.append(i+1)
    return matches[ordinal-1] if ordinal<=len(matches) else None


def message_spans(tokenizer,tokens,messages):
    """Use the chat-template delimiters already present in the tokenized request."""
    marker=tokenizer.convert_tokens_to_ids("<|im_start|>")
    starts=[i for i,t in enumerate(tokens) if t==marker]
    if len(starts) not in (len(messages),len(messages)+1,len(messages)+2):
        return None
    roles=[tokenizer.decode(tokens[p+1:p+4]).split("\n",1)[0] for p in starts]
    expected=[m["role"] for m in messages]
    skip=int(roles[:1]==["system"] and expected[:1]!=["system"])
    bounded=roles[skip:skip+len(expected)]
    rest=roles[skip+len(expected):]
    if bounded!=expected or rest not in ([],["assistant"]):
        return None
    ends=starts[1:]+[len(tokens)]
    return list(zip(starts,ends))[skip:skip+len(expected)]


def protected_ranges(messages,spans,reference,length):
    """Protect the referred exchange and chat anchors; all inputs are prompt-side."""
    marks=[(0,min(length,FIRST_ANCHOR)),(max(0,length-LAST_ANCHOR),length),
           (spans[reference-1][0],spans[reference][1]),(spans[-1][0],length)]
    for (a,b),m in zip(spans,messages):
        if m["role"]=="user" and b-a<=64:
            marks.append((a,b))
        else:
            marks.extend(((a,min(a+ROLE_MARGIN,b)),(max(a,b-ROLE_MARGIN),b)))
    return marks


def base_mask(length,ranges,target):
    """A generic fixed-budget codec entry. None requests the uniform policy."""
    mask=torch.zeros(length,dtype=torch.bool)
    for a,b in ranges:
        if not 0<=a<b<=length:
            raise ValueError("Invalid protected token range")
        mask[a:b]=True
    if int(mask.sum())>target or target>=length:
        return None
    return mask


def tier_policy(tokenizer,rows,root):
    plans={}
    for row in rows:
        begin=perf_counter()
        sid=row["sample_id"]
        messages=json.loads((root / row["prompt_file"]).read_text())
        ref=resolve_reference(messages)
        spans=message_spans(tokenizer,row["tokens"],messages)
        if ref is None or spans is None:
            plans[sid]={"mode":"uniform16","reason":"unresolved-or-ambiguous"}
            continue
        n=len(row["tokens"])
        ranges=protected_ranges(messages,spans,ref,n)
        required=base_mask(n,ranges,n-1)
        if required is None:
            plans[sid]={"mode":"uniform16","reason":"protected-span-covers-cache"}
            continue
        minimum=int(required.sum())
        plans[sid]={"mode":"explicit-range","target_message":ref,"target_range":spans[ref],
                    "required_ranges":ranges,"minimum_tokens":minimum,"length":n,
                    "route_cpu_ms":(perf_counter()-begin)*1000}
    return plans
