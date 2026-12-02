"""Task-owned CPU Mooncake segment; print verified client and data endpoints."""
import argparse
import json
import signal
import threading
import uuid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", required=True)
    parser.add_argument("--local-host", required=True)
    parser.add_argument("--segment-bytes", type=int, required=True)
    parser.add_argument("--local-buffer-bytes", type=int, default=128 << 20)
    parser.add_argument("--tenant-id", default="gpu-store-connector-v1")
    args = parser.parse_args()
    if min(args.segment_bytes, args.local_buffer_bytes) <= 0:
        parser.error("buffer sizes must be positive")
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    store = MooncakeDistributedStore()
    status = store.setup(args.local_host, "P2PHANDSHAKE", args.segment_bytes,
                         args.local_buffer_bytes, "tcp", "", args.master,
                         tenant_id=args.tenant_id)
    if status != 0:
        raise RuntimeError(f"owner setup failed: {status}")
    key = "gpu-store-owner-probe-" + uuid.uuid4().hex
    try:
        rpc = store.get_hostname()
        config = ReplicateConfig()
        config.preferred_segment = rpc
        if int(store.put(key, b"owner-probe", config=config)) != 0:
            raise RuntimeError("owner probe PUT failed")
        replicas = store.batch_get_replica_desc([key]).get(key, [])
        endpoints = []
        for replica in replicas:
            if replica.is_memory_replica():
                buffer = getattr(replica.get_memory_descriptor(), "buffer_descriptor", None)
                endpoint = getattr(buffer, "transport_endpoint_", None)
                if endpoint is None:
                    endpoint = getattr(buffer, "transport_endpoint", None)
                endpoints.append(endpoint() if callable(endpoint) else endpoint)
        if len(replicas) != 1 or len(endpoints) != 1 or not endpoints[0]:
            raise RuntimeError("owner probe did not reveal a single memory replica")
        print(json.dumps({"event": "owner_ready", "rpc_endpoint": rpc,
                          "transfer_endpoint": endpoints[0], "segment_bytes": args.segment_bytes,
                          "master": args.master, "tenant_id": args.tenant_id}), flush=True)
        store.remove(key, force=True)
        key = None
        done = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: done.set())
        signal.signal(signal.SIGTERM, lambda *_: done.set())
        done.wait()
    finally:
        if key is not None:
            store.remove(key, force=True)
        store.close()


if __name__ == "__main__":
    main()
