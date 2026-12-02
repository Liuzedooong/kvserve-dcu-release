"""Readiness bridge only; deliberately imports no codec or GPU module."""
def install_ple_wait(reqpool):
    if getattr(reqpool,'_store_ple_wait_installed',False):return
    original=reqpool.get_ngram_context
    def get_context(*args,**kwargs):
        counter=reqpool.layer_transfer_counter
        if counter is not None:counter.wait_until(0)
        return original(*args,**kwargs)
    reqpool.get_ngram_context=get_context
    reqpool._store_ple_wait_installed=True
