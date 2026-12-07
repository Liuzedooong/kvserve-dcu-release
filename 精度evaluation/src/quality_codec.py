"""Fixed cache codecs for the SGLang quality evaluation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from aime_codec import LC, aggregate, encode_entry, group, restore_entry, roundtrip
from scalar_packet import QuantBundle, WireLC, dequant_low, encode_high, partition_decode, quant_low
from search_profiles import Candidate
from turnref_policy import base_mask


def select_high(route, preset, length):
    if route["mode"] != "explicit-range":
        return None
    if route["length"] != length:
        raise ValueError("The routing mask does not match the full prefill length")
    budget = round(length * preset["high_permille"] / 1000)
    mask = base_mask(length, route["required_ranges"], budget)
    if mask is None:
        return None
    extra = budget - int(mask.sum())
    if extra:
        mask[torch.where(~mask)[0][-extra:]] = True
    return mask


def pack_mixed(entries, mask, preset, lc, scratch, candidate):
    high_rows = torch.where(mask)[0]
    low_rows = ~mask
    threshold = torch.full((int(low_rows.sum()),), preset["low_rms_threshold"])
    decoded = []
    records = []
    with TemporaryDirectory(prefix="packet-", dir=scratch) as directory:
        folder = Path(directory)
        bundle = QuantBundle(folder, lc)
        try:
            for entry in entries:
                category = group(entry)
                if category.startswith("gdn"):
                    coded = encode_entry({}, entry, candidate, {})
                    records.append({"gdn": bundle.quant_record(coded, category, False, lossless_metadata=True)})
                else:
                    high = encode_high(entry, high_rows)
                    low = quant_low(entry["data"][low_rows, 0, :].float(), threshold, entry["role"])
                    records.append({"high_rows": bundle.blob(high_rows.to(torch.int16), category, "addressing"),
                                    "high": bundle.quant_record(high, category, True, lossless_metadata=True),
                                    "low": bundle.quantized(low, category, "low_ternary")})
            bundle.handle.flush()
            manifest = folder / "manifest.json"
            manifest.write_text(json.dumps({"entries": records, "blobs": bundle.blobs}, separators=(",", ":")))
            wire = manifest.stat().st_size + (folder / "wire.bin").stat().st_size
            records_on_disk = json.loads(manifest.read_text())
            bundle.blobs = records_on_disk["blobs"]
            for entry, record in zip(entries, records_on_disk["entries"]):
                if "gdn" in record:
                    value = restore_entry(bundle.load_quant(record["gdn"]))
                else:
                    rows = bundle.unblob(record["high_rows"]).long()
                    value = torch.empty_like(entry["data"])
                    remaining = torch.ones(len(value), dtype=torch.bool)
                    remaining[rows] = False
                    value[rows, 0, :] = partition_decode(bundle, record["high"])
                    value[remaining, 0, :] = dequant_low(bundle.load_quant(record["low"]))
                decoded.append(value)
        finally:
            bundle.handle.close()
    return decoded, wire


class FixedCodec:
    def __init__(self, preset, path, scratch):
        self.preset = preset
        self.candidate = Candidate(preset["transform"], "uniform16", preset["gdn"])
        self.scratch = scratch
        self.mixed = preset["name"] == "mixhq-kv-4bit-2bit"
        self.lc = (WireLC if self.mixed else LC)(path)

    def restore(self, entries, route, rank, length):
        mask = select_high(route, self.preset, length) if self.mixed else None
        if self.mixed and mask is None and route["mode"] == "explicit-range":
            raise ValueError("Routing selected MixHQ without a valid high-tier mask")
        raw = sum(entry["data"].numel() * entry["data"].element_size() for entry in entries)
        if mask is None:
            restored, sizes = roundtrip({"entries": entries, "rank": rank}, self.candidate, {}, self.lc)
            decoded = [entry["data"] for entry in restored["entries"]]
            wire = sum(part["final_bytes"] for part in aggregate([sizes], lc=True).values())
            route_name = "uniform-kv-4bit"
        else:
            decoded, wire = pack_mixed(entries, mask, self.preset, self.lc, self.scratch, self.candidate)
            route_name = self.preset["name"]
        if len(decoded) != len(entries) or wire <= 0:
            raise ValueError("Incomplete cache reconstruction")
        for entry, value in zip(entries, decoded):
            if value.shape != entry["data"].shape or value.dtype != entry["data"].dtype or not torch.isfinite(value).all():
                raise ValueError(f"Invalid reconstruction for {entry['name']}")
        return decoded, {"raw_bytes": raw, "compressed_bytes": wire, "route": route_name,
                         "high_tokens": int(mask.sum()) if mask is not None else length}
