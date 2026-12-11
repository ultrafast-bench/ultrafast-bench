"""CPU comparison of post-prefill pools, including their actual quantization scales.

Numerical equality is report-only. Gates consume norms and a one-storage-step
roundoff allowance, plus independent SGLang A/B error (tests/checks.py).
"""
import json
import sys

import torch

from checks import pool_keys


def _step(values, mantissa, smallest):
    return torch.maximum(torch.pow(2.0, torch.floor(torch.log2(values.abs().clamp_min(smallest))) - mantissa),
                         torch.full_like(values, smallest))


def _decode_rows(key, data):
    """Return dequantized values and one storage step, in matching element order."""
    flat = data.reshape(data.shape[0], -1)
    if "kv_score" in key:
        value = flat.contiguous().view(torch.float32)
        step = torch.maximum(value.abs() * torch.finfo(torch.float32).eps,
                             torch.full_like(value, torch.finfo(torch.float32).eps))
        return value, step
    if "index_k" in key:
        page = 128
        if flat.shape[1] != page * 68:
            raise ValueError(f"unexpected index page width: {flat.shape[1]}")
        packed = flat[:, :page * 64].reshape(-1, 64)
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 128).long()
        grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
        value = grid[codes & 7] * torch.where(codes < 8, 1., -1.)
        scales = flat[:, page * 64:].reshape(-1, 4).float()
        scales = torch.where(scales == 255, float("nan"), torch.pow(2.0, scales - 127)).repeat_interleave(32, 1)
        step = torch.where(value.abs() < 2, .5, torch.where(value.abs() < 4, 1., 2.))
        return value * scales, step * scales
    page = 256 if flat.shape[1] == 149760 else 128
    if flat.shape[1] < page * 584:
        raise ValueError(f"unexpected KV page width: {flat.shape[1]}")
    payload = flat[:, :page * 576].reshape(-1, 576)
    scales = flat[:, page * 576:page * 584].reshape(-1, 8)[:, :7].float()
    return _decode_kv(payload, scales)


def _decode_kv(payload, scales):
    nope = payload[:, :448].contiguous().view(torch.float8_e4m3fn).float()
    scale = torch.where(scales == 255, float("nan"), torch.pow(2.0, scales - 127)).repeat_interleave(64, 1)
    rope = payload[:, 448:576].contiguous().view(torch.bfloat16).float()
    values = torch.cat((nope * scale, rope), 1)
    steps = torch.cat((_step(nope, 3, 2.0 ** -9) * scale, _step(rope, 7, 2.0 ** -133)), 1)
    return values, steps


def _metrics(own, ref, steps):
    if own.shape != ref.shape or steps.shape != ref.shape:
        raise ValueError("decoded shape mismatch")
    # Compressor state deliberately includes -inf masked scores. Those masks
    # must agree; NaNs and newly introduced infinities are always errors.
    finite = torch.isfinite(ref)
    valid = bool(not torch.isnan(ref).any() and not torch.isnan(own).any()
                 and torch.isfinite(own[finite]).all()
                 and torch.equal(own[~finite], ref[~finite]))
    a, b, q = own[finite].double(), ref[finite].double(), steps[finite].double()
    valid &= bool(torch.isfinite(q).all())
    err = float((a - b).norm()) if valid else None
    norm, floor = float(b.norm()), float(q.norm()) if valid else None
    rel = err / norm if valid and norm > 0 else (0.0 if valid and err == 0 else None)
    return dict(valid=valid, error_norm=err, reference_norm=norm, roundoff_norm=floor, rel_err=rel,
                values=int(finite.sum()), max_abs_diff=float((a - b).abs().max()) if valid and a.numel() else None)


def _slots(entry, slots, page=256):
    rows = entry["rows"].tolist()
    if len(set(rows)) != len(rows):
        raise ValueError("duplicate page IDs")
    where = {r: i for i, r in enumerate(rows)}
    data = entry["data"].reshape(len(rows), -1)
    out = torch.zeros((len(slots), 584), dtype=torch.uint8)
    present = torch.zeros(len(slots), dtype=torch.bool)
    for i, slot in enumerate(slots):
        row = where.get(slot // page)
        if slot <= 0 or row is None:
            continue
        offset = slot % page
        out[i, :576] = data[row, offset * 576:(offset + 1) * 576]
        out[i, 576:] = data[row, page * 576 + offset * 8:page * 576 + (offset + 1) * 8]
        present[i] = True
    return out, present


def _mapping(dump):
    entry = dump.get("target.kv.full_to_swa_index_mapping")
    return dict(zip(entry["rows"].tolist(), entry["data"].view(torch.int64).tolist())) if entry else None


def _swa_compare(own, ref, own_map, ref_map, length):
    positions = range(max(0, length - 4096), length)
    full = [p + 256 for p in positions]
    oslots = [own_map.get(p, 0) for p in full] if own_map is not None else full
    rslots = [ref_map.get(p, 0) for p in full] if ref_map is not None else full
    # The reference only retains positions still represented by its SWA map.
    selected = [i for i, slot in enumerate(rslots) if slot > 0]
    a, oka = _slots(own, [oslots[i] for i in selected])
    b, okb = _slots(ref, [rslots[i] for i in selected])
    keep = oka & okb
    va, _ = _decode_kv(a[keep, :576], a[keep, 576:583].float())
    vb, step = _decode_kv(b[keep, :576], b[keep, 576:583].float())
    rep = _metrics(va, vb, step)
    rep.update(n_missing=len(selected) - int(keep.sum()), n_extra=0, positions=int(keep.sum()),
               exact=bool(torch.equal(a, b) and keep.all()), compared="last retained SWA positions")
    rep["valid"] &= bool(selected)
    return rep


def _paged_compare(key, own, ref):
    rr, oo = ref["rows"].tolist(), own["rows"].tolist()
    if len(set(rr)) != len(rr) or len(set(oo)) != len(oo):
        raise ValueError("duplicate row IDs")
    ri, oi = {r: i for i, r in enumerate(rr)}, {r: i for i, r in enumerate(oo)}
    if "kv_score" not in key:  # page zero is a masked dummy page, never read by decode
        ri.pop(0, None); oi.pop(0, None)
    common = sorted(ri.keys() & oi.keys())
    rd, od = ref["data"].reshape(len(rr), -1), own["data"].reshape(len(oo), -1)
    if rd.shape[1:] != od.shape[1:]:
        raise ValueError("pool row width changed")
    a, b = od[[oi[r] for r in common]], rd[[ri[r] for r in common]]
    if not common:
        return dict(valid=not ri and not oi, error_norm=0.0, reference_norm=0.0, roundoff_norm=0.0,
                    rel_err=0.0, n_missing=len(ri), n_extra=len(oi), exact=not ri and not oi)
    va, _ = _decode_rows(key, a)
    vb, step = _decode_rows(key, b)
    rep = _metrics(va, vb, step)
    rep.update(n_missing=len(ri.keys() - oi.keys()), n_extra=len(oi.keys() - ri.keys()),
               exact=bool(torch.equal(a, b) and ri.keys() == oi.keys()), rows=len(common))
    return rep


def compare(own, ref):
    rep = {}
    length = int(ref["batch.seq_lens"].flatten()[0])
    for key in pool_keys():
        try:
            if "swa_kv_pool" in key:
                rep[key] = _swa_compare(own[key], ref[key], _mapping(own), _mapping(ref), length)
            else:
                rep[key] = _paged_compare(key, own[key], ref[key])
        except (KeyError, ValueError, RuntimeError, IndexError) as exc:
            rep[key] = dict(valid=False, error=str(exc), exact=False)
    try:
        a, b = own["target.engram_history"]["full"], ref["target.engram_history"]["full"]
        n = min(a.shape[0], b.shape[0])
        ok = n > 0 and a.shape[1:] == b.shape[1:] and torch.equal(a[:n], b[:n])
        rep["target.engram_history"] = dict(valid=bool(ok), exact=bool(ok))
    except (KeyError, RuntimeError) as exc:
        rep["target.engram_history"] = dict(valid=False, error=str(exc))
    same_length = "batch.seq_lens" in own and int(own["batch.seq_lens"].flatten()[0]) == length
    rep["seq_len"] = dict(valid=bool(same_length), exact=bool(same_length))
    return rep


def main():
    own, ref = [torch.load(p, weights_only=False, map_location="cpu", mmap=True) for p in sys.argv[1:3]]
    rep = compare(own, ref)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            json.dump(rep, f, indent=1, allow_nan=False)
    print(f"valid {sum(v.get('valid', False) for v in rep.values())}/{len(rep)}; "
          f"exact (report only) {sum(v.get('exact', False) for v in rep.values())}/{len(rep)}")


if __name__ == "__main__":
    main()
