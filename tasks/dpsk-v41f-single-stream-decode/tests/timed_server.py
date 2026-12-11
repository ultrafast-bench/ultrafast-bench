"""Evaluator-owned CUDA-event timing around the production graph launch.

Launched outside the submitted source tree with NMB_EVAL_RUNTIME pointing at
an evaluator-restored checkout. Events never enter the captured graph.
"""
import importlib
import json
import os
import sys
sys.path.insert(0, os.environ['NMB_EVAL_RUNTIME'])
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import trust
from engine.engine import Engine
from engine import server

_GRAPH = [('torch.cuda.CUDAGraph', torch.cuda.CUDAGraph)]
_BEFORE = None


def trust_record(eng=None):
    r1 = trust.verify_timed(_BEFORE, _GRAPH)
    with open('/proc/self/maps') as maps:
        r5 = trust.r5_check(maps.read(), trust.runtime_allowed())
    r3 = trust.r3_check(trust.r3_measure(eng)) if eng is not None else dict(ok=True, mode='not measured')
    rec = dict(pid=os.getpid(), r1=r1, r3=r3, r5=r5, ok=r1['ok'] and r3['ok'] and r5['ok'])
    d = os.environ.get('NMB_TRUST_DIR')
    if d:
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'trust_{os.getpid()}.jsonl'), 'a') as f:
            f.write(json.dumps(rec) + '\n')
    return rec

_original = Engine.run_graph


def timed_run(self, profile=False):
    if not hasattr(self, '_evaluation_events'):
        self._evaluation_events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(2))
        for event in self._evaluation_events:
            event.record(self.stream)
        self.stream.synchronize()
    start, end = self._evaluation_events
    launch = self.graph.launch

    def measured_launch():
        # Align ranks before timing so rank-0 prefill artifact I/O cannot stall other ranks at round 0.
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        start.record(self.stream)
        launch()
        end.record(self.stream)

    self.graph.launch = measured_launch
    try:
        result = _original(self, profile=profile)
    finally:
        self.graph.launch = launch
    end.synchronize()
    rounds = int(self.S.ctrl[0])
    elapsed = start.elapsed_time(end)
    if rounds <= 0 or elapsed <= 0:
        raise RuntimeError('invalid evaluator timing')
    result.update(external_ms_total=elapsed, external_rounds=rounds, external_ms_per_round=elapsed / rounds)
    result.update(trust_ok=trust_record(self)['ok'])
    return result


def timed_worker(*args):
    # spawn has installed the real worker main module. Guard it and the timer before any block is loaded.
    global _BEFORE
    for name in trust.FROZEN:
        importlib.import_module(name)
    Engine.run_graph = timed_run
    _BEFORE = trust.snapshot(extra=_GRAPH)
    server.worker(*args)


if __name__ == '__main__':
    server.main(worker_entry=timed_worker)
