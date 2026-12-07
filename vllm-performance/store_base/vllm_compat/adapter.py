# SPDX-License-Identifier: Apache-2.0
"""Optional Store API adapter loading for MooncakeStoreConnector.

Adapters can intercept Store operations while leaving vLLM's cache layout,
hashing, scheduler lifecycle, and Mooncake connector unchanged. This is the
extension point used by external KV compression implementations.
"""

import importlib
from typing import Any, Protocol


class StoreWorkerAdapter(Protocol):
    """Optional lifecycle hooks for Store wrappers that need KV-cache state."""

    store: Any

    def initialize_worker(self, worker: Any) -> Any: ...

    def register_kv_caches(self, worker: Any, kv_caches: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


def create_store_adapter(
    store: Any, module_path: str | None, extra_config: dict[str, Any]
) -> tuple[Any, StoreWorkerAdapter | None]:
    """Load an optional Store wrapper and its worker-lifecycle adapter.

    New adapters may export ``create_store_adapter(store, extra_config)`` and
    return an object with a ``store`` attribute and all three lifecycle
    methods. Legacy modules exporting only ``wrap_store`` remain supported.
    """
    if not module_path:
        return store, None
    module = importlib.import_module(module_path)
    factory = getattr(module, "create_store_adapter", None)
    if callable(factory):
        adapter = factory(store, extra_config)
        wrapped = getattr(adapter, "store", None)
        if wrapped is None:
            raise TypeError(
                f"Store adapter {module_path!r} must return an object with a store"
            )
        return wrapped, adapter

    return wrap_store(store, module_path, extra_config), None


def wrap_store(store: Any, module_path: str | None, extra_config: dict[str, Any]):
    """Wrap a configured Mooncake Store client with an optional adapter.

    The module must export ``wrap_store(store, extra_config)`` and return an
    object implementing the Mooncake Store methods used by the worker.
    """
    if not module_path:
        return store
    module = importlib.import_module(module_path)
    factory = getattr(module, "wrap_store", None)
    if not callable(factory):
        raise TypeError(
            f"Store adapter module {module_path!r} must export callable wrap_store"
        )
    wrapped = factory(store, extra_config)
    if wrapped is None:
        raise TypeError(f"Store adapter {module_path!r} returned None")
    return wrapped
