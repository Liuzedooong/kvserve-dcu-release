"""Step5 dedicated single-request worker. Derived from the v2.1 discovery and KL hooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.attn(?:\.hcu_flash_([kv]))?$")


def _safe_index_copy(dst, idx, src) -> None:
    import torch

    if "float8" in str(dst.dtype):
        dst.view(torch.uint8).index_copy_(0, idx, src.contiguous().view(torch.uint8))
    else:
        dst.index_copy_(0, idx, src)


def _gather_kv_pages(t, pg_t, width: int):
    # Supports BOTH [P, 64, H_kv, D] (NHD, SWA) AND [P, H_kv, 64, D] (HND, FullAttn)!
    if t.shape[1] == 64 and t.shape[2] != 64:
        return t.index_select(0, pg_t).reshape(-1, t.shape[2], width), True
    return t.index_select(0, pg_t).permute(0, 2, 1, 3).reshape(
        -1, t.shape[1], width
    ), False


def _scatter_kv_pages(t, pg_t, block, is_nhd: bool, width: int) -> None:
    if is_nhd:
        _safe_index_copy(t, pg_t, block.reshape(len(pg_t), 64, t.shape[2], width))
    else:
        _safe_index_copy(
            t, pg_t, block.reshape(len(pg_t), 64, t.shape[1], width).permute(0, 2, 1, 3)
        )


def _ranks(runner) -> tuple[int, int]:
    pp = int(getattr(runner, "pp_rank", -1))
    tp = int(getattr(runner, "tp_rank", -1))
    if pp < 0 or tp < 0:
        try:
            from vllm.distributed.parallel_state import get_pp_group, get_tp_group

            if pp < 0:
                pp = int(get_pp_group().rank_in_group)
            if tp < 0:
                tp = int(get_tp_group().rank_in_group)
        except Exception:
            pass
    return pp, tp


def _discover_caches(runner) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Return (layers_dict, indexers_dict) on this PP rank."""
    import torch

    raw_map: dict[str, torch.Tensor] = {}
    debug_notes: list[str] = []

    def _add_entry(nm: str, obj):
        if torch.is_tensor(obj):
            if obj.ndim == 4:
                raw_map[nm] = obj
            elif obj.ndim == 5:
                if obj.shape[0] == 2:
                    k_t, v_t = obj[0], obj[1]
                    raw_map[f"{nm}.hcu_flash_k"] = k_t
                    raw_map[f"{nm}.hcu_flash_v"] = v_t
                elif obj.shape[1] == 2:
                    k_t, v_t = obj[:, 0], obj[:, 1]
                    raw_map[f"{nm}.hcu_flash_k"] = k_t
                    raw_map[f"{nm}.hcu_flash_v"] = v_t
        elif isinstance(obj, (list, tuple)):
            for i, el in enumerate(obj):
                if torch.is_tensor(el):
                    if el.ndim == 5:
                        _add_entry(nm, el)
                    elif el.ndim == 4:
                        raw_map[f"{nm}.__i{i}" if len(obj) > 1 else nm] = el
        elif isinstance(obj, dict):
            for k, v in obj.items():
                if torch.is_tensor(v):
                    _add_entry(str(k), v)

    for holder_nm, holder in (
        ("runner", runner),
        ("model_state", getattr(runner, "model_state", None)),
        ("kv_cache_manager", getattr(runner, "kv_cache_manager", None)),
    ):
        if holder is None:
            continue
        for attr in (
            "_cache_tensors_by_region",
            "kv_caches",
            "_kv_caches",
            "gpu_caches",
        ):
            obj = getattr(holder, attr, None)
            if isinstance(obj, dict) and obj:
                debug_notes.append(
                    f"{holder_nm}.{attr}:dict({len(obj)}) sample={list(obj.keys())[:4]}"
                )
                _add_entry(f"{holder_nm}.{attr}", obj)

    # Walk static_forward_context
    try:
        from vllm.config import get_current_vllm_config

        ctx = get_current_vllm_config().compilation_config.static_forward_context
        debug_notes.append(f"sfc:len={len(ctx)} sample={list(ctx.keys())[:4]}")
        for name, mod in ctx.items():
            for a in ("kv_cache", "_kv_cache", "hcu_flash_k", "hcu_flash_v"):
                t = getattr(mod, a, None)
                if t is not None:
                    nm_use = name if a in ("kv_cache", "_kv_cache") else f"{name}.{a}"
                    _add_entry(nm_use, t)
    except Exception as e:
        debug_notes.append(f"sfc_err:{e!r}")

    # Walk runner.model modules directly for any 4D cache tensors on self_attn.attn
    if not raw_map and getattr(runner, "model", None) is not None:
        try:
            for name, mod in runner.model.named_modules():
                if ".self_attn.attn" not in name and not name.endswith(".attn"):
                    continue
                for a in (
                    "kv_cache",
                    "_kv_cache",
                    "k_cache",
                    "v_cache",
                    "hcu_flash_k",
                    "hcu_flash_v",
                ):
                    t = getattr(mod, a, None)
                    if t is not None:
                        nm_use = (
                            name if a in ("kv_cache", "_kv_cache") else f"{name}.{a}"
                        )
                        _add_entry(nm_use, t)
                # Record tensor attrs of first matching attn module for debugging
                if not raw_map and len(debug_notes) < 20:
                    tattrs = [
                        f"{an}:{type(getattr(mod, an)).__name__}"
                        for an in dir(mod)
                        if "cache" in an.lower()
                        or "flash" in an.lower()
                        or "kv" in an.lower()
                    ]
                    debug_notes.append(f"mod:{name} attrs={tattrs[:12]}")
        except Exception as e:
            debug_notes.append(f"model_walk_err:{e!r}")

    # Group id map if available
    gid_map: dict[str, int] = {}
    kvc_cfg = getattr(runner, "kv_cache_config", None)
    if kvc_cfg is not None:
        for gid, grp in enumerate(getattr(kvc_cfg, "kv_cache_groups", [])):
            for lname in getattr(grp, "layer_names", []):
                gid_map[lname] = gid
    for attr in ("_layer_group_indices",):
        d = getattr(runner, attr, None)
        if isinstance(d, dict):
            gid_map.update(d)

    # Check runner attributes mentioning cache if still empty
    if not raw_map:
        rc = [a for a in dir(runner) if "cache" in a.lower() or "kv" in a.lower()]
        debug_notes.append(f"runner_kv_attrs={rc[:30]}")
        ms = getattr(runner, "model_state", None)
        if ms is not None:
            mc = [a for a in dir(ms) if "cache" in a.lower() or "kv" in a.lower()]
            debug_notes.append(f"model_state_kv_attrs={mc[:30]}")
        debug_notes.append(
            f"raw_map_len={len(raw_map)} gid_len={len(gid_map)} gid_sample={list(gid_map.keys())[:4]}"
        )

    # Also build mapping from vllm_hcu step4_dsa._INDEXERS
    indexers: dict[str, Any] = {}
    try:
        from vllm_hcu.model_executor.layers.step4_dsa import _INDEXERS

        for nm, idx_obj in _INDEXERS.items():
            if nm in raw_map or any(nm in rn for rn in raw_map):
                indexers[nm] = idx_obj
        if not indexers:
            indexers = dict(_INDEXERS)
    except Exception:
        pass

    layers: dict[int, dict[str, Any]] = {}
    for name, t in raw_map.items():
        if name.endswith(".step5_summary_v1") or not hasattr(t, "ndim") or t.ndim != 4:
            continue
        m = LAYER_RE.search(name)
        if not m:
            # Handle .__i0 / suffix forms cleanly
            m = re.search(
                r"(?:^|\.)layers\.(\d+)\.self_attn\.attn(?:\.hcu_flash_([kv]))?(?:\.__i(\d+))?",
                name,
            )
            if not m:
                continue
            lid = int(m.group(1))
            part = m.group(2)
            if not part:
                if m.group(3) == "0":
                    part = "k"
                elif m.group(3) == "1":
                    part = "v"
                else:
                    part = "both"
        else:
            lid = int(m.group(1))
            part = m.group(2) or "both"
        base_nm = name.split(".__i", 1)[0]
        gid = gid_map.get(base_nm, gid_map.get(base_nm.rsplit(".hcu_flash_", 1)[0], 0))
        entry = layers.setdefault(lid, {})
        entry[part] = {"name": name, "tensor": t, "gid": int(gid)}

    if not layers:
        runner._kvs_debug_notes = debug_notes
    else:
        runner._kvs_debug_notes = []
    return layers, indexers


def _get_req_seq_len(runner, scheduler_output, ib) -> tuple[str | None, int, int]:
    """Return (req_id, num_computed_before, end_seq_len) if single active req."""
    nst = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
    if len(nst) != 1:
        return None, 0, -1
    rid, n_sched = next(iter(nst.items()))
    n_comp = 0
    for nr in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
        if getattr(nr, "req_id", None) == rid:
            n_comp = int(getattr(nr, "num_computed_tokens", 0))
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        rids = getattr(cached, "req_ids", []) or []
        ncts = getattr(cached, "num_computed_tokens", []) or []
        for rr, nc in zip(rids, ncts):
            if rr == rid:
                n_comp = int(nc)
    # Also check runner.req_states.num_computed_tokens if populated
    end_len = n_comp + int(n_sched)
    if ib is not None:
        try:
            seq_np = getattr(ib, "seq_lens_np", None)
            if seq_np is not None and len(seq_np) >= 1:
                sl = int(seq_np[0])
                if sl > 0:
                    end_len = max(end_len, sl)
        except Exception:
            pass
    return rid, n_comp, end_len


def _get_block_ids_for_gid(
    runner, gid: int, seq_len: int, block_size: int = 64
) -> list[int]:
    """Extract active physical block IDs for request 0 and cache group gid."""
    n_blk = (seq_len + block_size - 1) // block_size
    bt = getattr(runner, "_kvs_last_bt", None)
    t = None
    if isinstance(bt, (list, tuple)) and gid < len(bt):
        t = bt[gid]
    elif isinstance(bt, dict) and gid in bt:
        t = bt[gid]
    elif hasattr(bt, "ndim") and bt.ndim == 2:
        t = bt
    if t is None:
        # Fallback to runner.block_tables
        bts = getattr(runner, "block_tables", None)
        if bts is not None:
            for attr in ("input_block_tables", "block_tables"):
                cand = getattr(bts, attr, None)
                if isinstance(cand, (list, tuple)) and gid < len(cand):
                    sub = cand[gid]
                    t = getattr(sub, "gpu", getattr(sub, "cpu", sub))
                    break
    if t is None:
        return []
    row = t[0, :n_blk].detach().cpu().tolist()
    return [int(x) for x in row if int(x) >= 0]


def handle_after_execute(runner, scheduler_output, ctrl: dict[str, Any]) -> None:
    import torch

    mode = ctrl.get("mode", "idle")
    if mode not in ("prefill", "compress", "continuation_kl", "hit"):
        return

    pp_rank, tp_rank = _ranks(runner)
    state = getattr(runner, "execute_model_state", None)
    ib = (
        getattr(state, "input_batch", None)
        if state is not None
        else getattr(runner, "_kvs_last_ib", None)
    )
    rid, n_comp, end_len = _get_req_seq_len(runner, scheduler_output, ib)
    if rid is None:
        return

    out_dir = Path(ctrl["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "hit":
        if pp_rank == 1 and tp_rank == 0:
            receipt = out_dir / f"hit_{ctrl['tag']}.json"
            if not receipt.exists():
                receipt.write_text(json.dumps({"tag": ctrl["tag"], "cached": n_comp}))
        return
    # ---------- continuation_kl (pp_rank=1, all TP ranks call compute_logits!) ----------
    if mode == "continuation_kl":
        if not bool(getattr(runner, "is_last_pp_rank", pp_rank == 1)):
            return
        if state is None or state.hidden_states is None or ib is None:
            return
        n_tok = (
            int(ib.num_scheduled_tokens[0])
            if hasattr(ib, "num_scheduled_tokens")
            else 0
        )
        want_tok = int(ctrl.get("cont_len", 0))
        if n_tok < want_tok or state.hidden_states.shape[0] < want_tok or want_tok < 2:
            return
        hs_cont = state.hidden_states[n_tok - want_tok : n_tok - 1]
        with torch.no_grad():
            logits = runner.model.compute_logits(hs_cont)
        if tp_rank != 0 or logits is None:
            return
        import kvs_kl as tp

        ref_path = Path(ctrl["ref_path"])
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        if ctrl.get("build_ref", False):
            ids, probs, tail = tp.compute_ref_topk(logits, k=int(ctrl.get("topk", 128)))
            torch.save({"ref_ids": ids, "ref_probs": probs, "ref_tail": tail}, ref_path)
            res = {
                "tag": ctrl["tag"],
                "mode": "build_ref",
                "positions": int(hs_cont.shape[0]),
                "n_comp_cached": int(n_comp),
                "n_tok_sched": n_tok,
                "want_tok": want_tok,
                "vocab": int(logits.shape[-1]),
                "mean_kl": 0.0,
            }
        else:
            ref = torch.load(ref_path, map_location="cpu", weights_only=True)
            per_pos = tp.topk_ghost_kl(
                logits, ref["ref_ids"], ref["ref_probs"], ref["ref_tail"]
            )
            ans_start = int(ctrl.get("ans_start", 0))
            ans_end = int(ctrl.get("ans_end", per_pos.numel()))
            ret_kl = (
                float(per_pos[ans_start:ans_end].mean().item())
                if ctrl.get("is_retrieval", False)
                and 0 <= ans_start < ans_end <= per_pos.numel()
                else None
            )
            res = {
                "tag": ctrl["tag"],
                "mode": "eval_kl",
                "positions": int(per_pos.numel()),
                "n_comp_cached": int(n_comp),
                "n_tok_sched": n_tok,
                "want_tok": want_tok,
                "vocab": int(logits.shape[-1]),
                "mean_kl": round(float(per_pos.mean().item()), 8),
                "retrieval_kl": round(ret_kl, 8) if ret_kl is not None else None,
            }
        (out_dir / f"kl_{ctrl['tag']}.json").write_text(json.dumps(res))
        print(f"[kvs_s5_hook] {res}", flush=True)
        return

    # ---------- prefill / compress (BOTH pp_rank 0 and 1, ALL tp_ranks 0..3) ----------
    expected_len = ctrl.get("trigger_seq_len")
    if expected_len is not None:
        el = int(expected_len)
        if not (int(end_len) == el or int(n_comp) == el or int(end_len) == el + 1):
            return
        # Always bound read/write to the exact prompt prefix length!
        end_len = el

    if mode == "prefill":
        return
    layers, indexers = _discover_caches(runner)
    if not layers:
        notes = "\n".join(getattr(runner, "_kvs_debug_notes", []))
        (out_dir / f"err_nolayers_{ctrl['tag']}_pp{pp_rank}_r{tp_rank}.txt").write_text(
            f"no layers found\n{notes}\n"
        )
        return

    from kvs_wire import WINDOW, check, decode, encode, plan

    recipe = ctrl["recipe"]
    check(pp_rank in (0, 1) and tp_rank in range(4), "unknown rank")
    check(
        set(layers) == set(range(46 * pp_rank, 46 * (pp_rank + 1))),
        "expected 46 layers per stage",
    )
    check(end_len >= WINDOW and end_len % 64 == 0, "bad page boundary")
    target = out_dir / f"bytes_{ctrl['tag']}_pp{pp_rank}_r{tp_rank}.json"
    check(not target.exists(), "compression invoked twice")
    stats = {}

    def pack(x, lid, kind):
        check(x.dtype in (torch.uint8, torch.float8_e4m3fn), "expected FP8")
        width = 256 if kind == "dsa" else 192
        n = (
            end_len // 8
            if kind == "dsa"
            else WINDOW
            if kind.startswith("swa")
            else end_len
        )
        check(x.numel() == n * width, "unexpected tensor shape")
        matrix = x.contiguous().view(torch.uint8).view(n, width)
        bits, axis = plan(recipe, lid, tp_rank, kind)
        packet = encode(matrix, bits, axis, recipe["gain"])
        result = decode(packet)
        row = stats.setdefault(kind, [0, 0, 0])
        row[0] += matrix.numel()
        row[1] += packet.numel()
        row[2] += 1
        return result.view(x.dtype).reshape_as(x)

    def ids(info, swa=False):
        pages = _get_block_ids_for_gid(runner, info["gid"], end_len)
        needed = WINDOW // 64 if swa else end_len // 64
        p = pages[-needed:]
        check(
            len(p) == needed
            and len(set(p)) == needed
            and max(p) < info["tensor"].shape[0],
            f"missing, duplicate or invalid pages, group {info['gid']}",
        )
        return p

    with torch.no_grad():
        for lid, ent in sorted(layers.items()):
            if lid % 4 == 3:
                info = ent["both"]
                t = info["tensor"]
                pg = torch.tensor(ids(info), device=t.device, dtype=torch.long)
                block, nhd = _gather_kv_pages(t, pg, 384)
                for j, kind in enumerate(("full_k", "full_v")):
                    part = block[..., 192 * j : 192 * (j + 1)]
                    part.copy_(pack(part, lid, kind))
                _scatter_kv_pages(t, pg, block, nhd, 384)
            else:
                for name in ("k", "v"):
                    info = ent[name]
                    t = info["tensor"]
                    pg = torch.tensor(
                        ids(info, True), device=t.device, dtype=torch.long
                    )
                    block, nhd = _gather_kv_pages(t, pg, 192)
                    _scatter_kv_pages(t, pg, pack(block, lid, "swa_" + name), nhd, 192)
        done = set()
        for name, idx in sorted(indexers.items()):
            m = LAYER_RE.search(name)
            if not m or int(m[1]) not in layers:
                continue
            lid = int(m[1])
            check(lid % 4 == 3 and lid not in done, "invalid DSA mapping")
            done.add(lid)
            t = idx.state.summary[idx.slot]
            check(
                idx.state.regions_per_page == 8 and idx.state.geometry.region_size == 8,
                "DSA geometry",
            )
            rows = [
                x for p in ids(layers[lid]["both"]) for x in range(p * 8, p * 8 + 8)
            ]
            check(max(rows) < len(t), "DSA page out of range")
            idxs = torch.tensor(rows, device=t.device, dtype=torch.long)
            _safe_index_copy(t, idxs, pack(t.index_select(0, idxs), lid, "dsa"))
        check(done == {lid for lid in layers if lid % 4 == 3}, "missing DSA summary")
    if t.is_cuda:
        torch.cuda.synchronize()
    target.write_text(
        json.dumps(
            dict(
                tag=ctrl["tag"],
                pp=pp_rank,
                tp=tp_rank,
                length=end_len,
                stats=stats,
                recipe=recipe,
            )
        )
    )
