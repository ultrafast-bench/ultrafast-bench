"""Infra check: IPC all-reduce exactness + device-driven self-relaunching graph + audit. 4 ranks."""
import os, sys, json
import torch, torch.distributed as dist, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import rt


def worker(rank, world, port):
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world)
    pool = rt.StaticPool(rank, world, 64 << 20)
    # 1) all-reduce exactness vs rank-ordered fp32 sum
    site = pool.ar_site("t", (5, 5120), torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(1234 + rank)
    site.buf.copy_(torch.randn(5, 5120, generator=g, device="cuda").bfloat16())
    torch.cuda.synchronize(); dist.barrier()
    out = torch.empty(5, 5120, dtype=torch.float32, device="cuda")
    pool.allreduce(site, out); torch.cuda.synchronize()
    parts = [None] * world
    dist.all_gather_object(parts, site.buf.cpu())
    ref = parts[0].float()
    for p in parts[1:]:
        ref = ref + p.float()
    ok_ar = torch.equal(out.cpu(), ref)
    # 2) device-driven loop: x+=1; AR(x)->y; ctrl[0]+=1; relaunch
    ctrl = torch.zeros(8, dtype=torch.int64, device="cuda")
    site2 = pool.ar_site("x", (1024,), torch.float32)
    site2.buf.zero_()
    y = torch.zeros(1024, dtype=torch.float32, device="cuda")
    one = torch.ones(1, dtype=torch.int64, device="cuda")
    s = torch.cuda.Stream()
    torch.cuda.synchronize(); dist.barrier()

    def body(rec):
        site2.buf.add_(1.0)
        rec.mark("KA")
        pool.allreduce(site2, y)
        rec.mark("KM")
        ctrl[0:1].add_(one)
        rt.tail_relaunch(ctrl)
        rec.mark("KT")
    rg = rt.capture_round(body, s)
    # capture enqueued nothing to run; reset state, then one host launch drives N rounds
    torch.cuda.synchronize()
    site2.buf.zero_(); ctrl.zero_(); ctrl[1] = 50
    pool.epoch.zero_() if False else None
    torch.cuda.synchronize(); dist.barrier()
    mem0 = torch.cuda.memory_allocated(); free0 = torch.cuda.mem_get_info()[0]
    with torch.cuda.stream(s):
        rg.launch()
    s.synchronize()
    after_sync = ctrl.cpu().tolist()
    torch.cuda.synchronize()
    free1 = torch.cuda.mem_get_info()[0]
    res = dict(rank=rank, ok_ar=ok_ar, ctrl_after_stream_sync=after_sync, ctrl=ctrl.cpu().tolist(),
               y0=float(y[0]), expect_y0=float(world * 50), mem_delta=torch.cuda.memory_allocated() - mem0,
               free_delta=free1 - free0)
    a = rt.attribute_nodes(rg.audit(), rg.boundaries)
    res.update(roots=a["roots"], tails=a["tails"], n_nodes=a["n_nodes"],
               types=sorted(set(n["type"] for n in a["order"])),
               blocks=[(n["block"], n["name"][:60]) for n in a["order"]])
    print(json.dumps(res), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    world = 4
    mp.spawn(worker, args=(world, 29511), nprocs=world)
