"""LC-only, bounded ingress collection before the existing TP broadcast.

No model arithmetic, codec, graph or RAW changes. Waiting is inside client TTFT.
"""
import functools,math,os,time

def collect(initial,*,active,is_generate,poll,receive,wait_ms,limit,clock=time.monotonic,target=None):
    if not initial or active or not all(is_generate(v) for v in initial) or wait_ms<=0:
        return initial,0.0
    started=clock();deadline=started+wait_ms/1000
    while (limit<0 or len(initial)<limit) and clock()<deadline and (target is None or len(initial)<target):
        timeout=max(1,min(2,math.ceil((deadline-clock())*1000)))
        if not poll(timeout):continue
        value=receive()
        if value is None:continue
        initial.append(value)
        if not is_generate(value):break
    if target is not None and len(initial)>=target:
        while (limit<0 or len(initial)<limit) and clock()<deadline and poll(0):
            value=receive()
            if value is None:break
            initial.append(value)
            if not is_generate(value):break
    return initial,(clock()-started)*1000

def install(owner):
    import zmq
    from sglang.srt.managers.scheduler_components.request_receiver import SchedulerRequestReceiver
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput,sock_recv
    if getattr(SchedulerRequestReceiver,'_kvserve_lc_burst',False):return
    wait_ms=float(os.environ.get('KVSERVE_LC_INGRESS_WAIT_MS','100'))
    if not 0<=wait_ms<=100:raise ValueError('LC ingress window must be 0..100ms')
    old=SchedulerRequestReceiver._pull_raw_reqs
    @functools.wraps(old)
    def pull(receiver):
        values=old(receiver)
        # Other TP ranks return None here. All ranks still perform exactly the
        # original single broadcast; only the ingress rank polls its own socket.
        if not values or not isinstance(receiver.recv_from_tokenizer,zmq.Socket):return values
        try:last=receiver.get_last_batch()
        except AttributeError:return values
        active=bool(last is not None and any(not r.finished() for r in getattr(last,'reqs',())))
        cap=receiver.server_args.max_running_requests or 1
        if active or len(values)>=cap:return values
        before=len(values)
        def receive():
            try:return sock_recv(receiver.recv_from_tokenizer,zmq.NOBLOCK)
            except zmq.ZMQError:return None
        values,elapsed=collect(values,active=False,is_generate=lambda v:isinstance(v,TokenizedGenerateReqInput),
            poll=receiver.recv_from_tokenizer.poll,receive=receive,wait_ms=wait_ms,
            limit=receiver.max_recv_per_poll,target=cap)
        if elapsed:
            owner._event('lc_ingress_coalesced',before=before,after=len(values),wait_ms=elapsed,max_wait_ms=wait_ms,
                         placement='before existing TP broadcast',model_arithmetic_changed=False)
        return values
    SchedulerRequestReceiver._pull_raw_reqs=pull
    SchedulerRequestReceiver._kvserve_lc_burst=True
