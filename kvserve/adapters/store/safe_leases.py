"""Atomic request leases for the background-restore SGLang adapter."""
from threading import RLock
from leases import RequestLeases as OriginalLeases

class RequestLeases(OriginalLeases):
    def __init__(self):
        super().__init__();self._lock=RLock()
    def replace(self,rid,keys):
        with self._lock:return super().replace(rid,keys)
    def release(self,rid):
        with self._lock:return super().release(rid)
    def pinned(self,key):
        with self._lock:return super().pinned(key)
    def clear(self):
        with self._lock:return super().clear()
