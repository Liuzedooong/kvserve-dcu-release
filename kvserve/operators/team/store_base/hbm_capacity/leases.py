"""Request-scoped protection for cached blocks. Caller holds the store lock."""
from collections import Counter


class RequestLeases:
    def __init__(self):
        self.requests = {}
        self.references = Counter()

    def replace(self, request_id, keys):
        self.release(request_id)
        keys = set(keys)
        if keys:
            self.requests[request_id] = keys
            self.references.update(keys)

    def release(self, request_id):
        keys = self.requests.pop(request_id, set())
        self.references.subtract(keys)
        self.references += Counter()
        return len(keys)

    def pinned(self, key):
        return self.references.get(key, 0) > 0

    def clear(self):
        self.requests.clear()
        self.references.clear()
