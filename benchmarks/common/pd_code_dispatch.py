"""Select a module body when the worker imports it, before any model work."""
import linecache
import os
from pathlib import Path
import tokenize


def load(namespace, variants):
    role = os.environ['KVSERVE_PD_ROLE']
    installed = namespace['__file__']
    with tokenize.open(Path('/capture') / variants[role]) as handle:
        source = handle.read()
    if not source.endswith('\n'):
        source += '\n'
    # Keep installed paths for package-relative resources and give Triton and
    # tracebacks the actual implementation at that path in this process.
    linecache.cache[installed] = (len(source), None, source.splitlines(keepends=True), installed)
    exec(compile(source, installed, 'exec', dont_inherit=True), namespace)
