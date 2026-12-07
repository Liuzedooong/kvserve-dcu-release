"""Apply the small P/D adapter to the exact SCNet base. Write to an overlay."""
import hashlib
from pathlib import Path
import sys

BASE_SHA = "09d3521b4c5175c028e6e886e767b6a61560bb9627afb2a919a7c3967e3a12f0"


def patch(source):
    if hashlib.sha256(source).hexdigest() != BASE_SHA:
        raise ValueError("unexpected vLLM MooncakeConnector base")
    text = source.decode()

    def replace(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise ValueError(f"ambiguous patch context: {before!r}")
        text = text.replace(before, after)

    replace("class MooncakeXferMetadata(",
            "from kvserve_vllm_pd import PagedTransfer, select_transfer_profile\n\nkvserve_logger = init_logger(\"vllm.kvserve.pd\")\n\n\nclass MooncakeXferMetadata(")
    replace("class MooncakeXferResponseStatus(IntEnum):",
            "    kvserve_profile: str = ''\n    kvserve_destination: int = 0\n    kvserve_capacity: int = 0\n\n\nclass MooncakeXferResponseStatus(IntEnum):")
    replace("@dataclass\nclass PullReqMeta:", "    kvserve_profile: str = ''\n\n\n@dataclass\nclass PullReqMeta:")
    replace("        self.device_kv_caches = kv_caches\n",
            """        self.device_kv_caches = kv_caches
        self.kvserve = None
        self.kvserve_invalid_blocks = set()
        self.kvserve_failures_lock = threading.Lock()
        extra = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        profile = select_transfer_profile(extra)
        if profile is not None:
            capacity = int(extra.get("kvserve_pages", extra.get("kvserve_int4_pages", 64)))
            if (not 1 <= capacity <= 256 or self.is_kv_producer == self.is_kv_consumer
                    or self.num_sender_workers != 1):
                raise ValueError("invalid KVServe P/D role or capacity")
            self.kvserve = PagedTransfer(self, kv_caches, capacity, profile=profile)
            kvserve_logger.info("KVServe P/D compression active: %s pages=%d", self.kvserve.profile, capacity)
""")
    replace("        local_regions = self._get_transfer_regions(\n            self.kv_caches_base_addr,",
            """        local_profile = self.kvserve.profile if self.kvserve else ""
        if local_profile != meta.kvserve_profile:
            response = MooncakeXferResponse(
                status=MooncakeXferResponseStatus.ERROR, err_msg="KVServe compression profile mismatch")
            await sock.send_multipart((identity, self._encoder.encode(response)))
            return
        local_regions = self._get_transfer_regions(
            self.kv_caches_base_addr,""")
    begin=text.index("            (\n                src_ptrs,\n",text.index("    async def send_kv_to_decode("))
    end=text.index("            for d_req_id, send_meta in ready_reqs:\n",begin)
    old=text[begin:end]
    text=text[:begin]+"""            if self.kvserve:
                err_reqs, ok_ready_reqs, err_msg = [], [], None
                try:
                    if not 0 < meta.kvserve_capacity <= self.kvserve.capacity or meta.kvserve_destination <= 0:
                        raise ValueError("invalid KVServe destination")
                    offsets = self.kvserve.offsets({k: v[1] for k, v in meta.req_blocks.items()})
                    remote_session = f"{meta.remote_hostname}:{meta.remote_port}"
                    for req_id, send_meta in ready_reqs:
                        groups = meta.req_blocks[req_id][1]
                        count = len(groups[0]) if groups else 0
                        if count:
                            if (len(send_meta.local_block_ids) != 1
                                    or len(send_meta.local_block_ids[0]) < count
                                    or offsets[req_id]+count > meta.kvserve_capacity):
                                raise ValueError("incompatible KVServe source or destination pages")
                            dest = meta.kvserve_destination + offsets[req_id]*self.kvserve.runtime.payload_bytes
                            sent_bytes = await self.sender_loop.run_in_executor(
                                self._sender_executor, self.kvserve.send,
                                remote_session, dest, send_meta.local_block_ids[0][-count:])
                            kvserve_logger.info("KVServe P/D send req=%s pages=%d bytes=%d raw_bytes=%d",
                                        req_id, count, sent_bytes, count*self.kvserve.runtime.raw_bytes)
                        ok_ready_reqs.append((req_id, send_meta))
                except Exception as exc:
                    err_msg = str(exc)
                    logger.exception("KVServe P/D send failed")
                    err_reqs = [req_id for req_id, _ in ready_reqs]
                    ok_ready_reqs = []
                err_req_set = set(err_reqs)
            else:
"""+''.join('    '+line if line.strip() else line for line in old.splitlines(keepends=True))+text[end:]
    replace("            for d_req_id, send_meta in ready_reqs:\n                send_meta.sending -= 1",
            """            if not self.kvserve and src_ptrs and ret_value == 0:
                kvserve_logger.info("KVServe P/D raw bytes=%d transfers=%s", sum(lengths),
                    ",".join(str(send_meta.transfer_id) for _, send_meta in ok_ready_reqs))
            for d_req_id, send_meta in ready_reqs:
                send_meta.sending -= 1""")
    replace("                ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,",
            """                kvserve_profile=local_profile,
                ok_reqs=[d_req_id for d_req_id, _ in ok_ready_reqs] or None,""")
    replace("""        req_ids = set(pull_metas)
        metadata = MooncakeXferMetadata(""",
            """        if self.kvserve is None:
            return await self._receive_kv(worker_addr, pull_metas)
        async with self.kvserve.lock:
            if self.kvserve.poisoned:
                self._fail_pull_metas(pull_metas, "KVServe compression receive buffer quarantined after failure")
                self.xfer_stats.record_failed_recv()
                return
            try:
                await self._receive_kv(worker_addr, pull_metas)
            except BaseException:
                self.kvserve.poisoned = True
                raise

    async def _receive_kv(self, worker_addr, pull_metas):
        req_ids = set(pull_metas)
        metadata = MooncakeXferMetadata(""")
    replace("            req_blocks={\n                req_id: (pull_meta.transfer_id",
            """            kvserve_profile=self.kvserve.profile if self.kvserve else "",
            kvserve_destination=self.kvserve.ptr if self.kvserve else 0,
            kvserve_capacity=self.kvserve.capacity if self.kvserve else 0,
            req_blocks={
                req_id: (pull_meta.transfer_id""")
    replace("        encoded_data = self._encoder.encode(metadata)",
            """        offsets = self.kvserve.offsets({k: v[1] for k, v in metadata.req_blocks.items()}) if self.kvserve else {}
        encoded_data = self._encoder.encode(metadata)""")
    replace("                    self.process_pulling_result(response, pull_metas)\n                    if response.status",
            """                    if self.kvserve:
                        if response.kvserve_profile != self.kvserve.profile:
                            raise RuntimeError("missing KVServe compression completion acknowledgement")
                        for req_id in response.ok_reqs or ():
                            groups = pull_metas[req_id].local_block_ids
                            if groups and groups[0]:
                                self.kvserve.restore(offsets[req_id], groups[0])
                                kvserve_logger.info("KVServe P/D restored req=%s pages=%d",
                                            req_id, len(groups[0]))
                    self.process_pulling_result(response, pull_metas)
                    if response.status""")
    replace("        except zmq.ContextTerminated:\n            logger.debug(\"ZMQ context terminated, exiting Mooncake receiver thread.\")",
            """        except zmq.ContextTerminated:
            if self.kvserve:
                self.kvserve.poisoned = True
            logger.debug("ZMQ context terminated, exiting Mooncake receiver thread.")""")
    replace('            logger.error("MooncakeXferMetadata transfer failed for %s: %s", req_ids, e)',
            '''            if self.kvserve:
                self.kvserve.poisoned = True
            logger.error("MooncakeXferMetadata transfer failed for %s: %s", req_ids, e)''')
    replace("    def start_load_kv(self, forward_context: \"ForwardContext\", **kwargs) -> None:",
            """    def get_block_ids_with_load_errors(self) -> set[int]:
        worker = self.connector_worker
        if worker is None or not hasattr(worker, "kvserve"):
            return set()
        with worker.kvserve_failures_lock:
            invalid = set(worker.kvserve_invalid_blocks)
            worker.kvserve_invalid_blocks.clear()
            return invalid

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:""")
    replace("        for req_id in dict.fromkeys((*ok_reqs, *err_reqs)):",
            """        if self.kvserve and err_reqs:
            with self.kvserve_failures_lock:
                self.kvserve_invalid_blocks.update(
                    block for req_id in err_reqs
                    for group in pull_metas[req_id].local_block_ids for block in group)
        for req_id in dict.fromkeys((*ok_reqs, *err_reqs)):""")
    return text + """

class KVServeMooncakeConnector(MooncakeConnector):
    \"\"\"Explicit opt-in entry for the backported KVServe runtime.\"\"\"

"""


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(patch(Path(sys.argv[1]).read_bytes()))
