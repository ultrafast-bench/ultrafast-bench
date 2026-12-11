"""CPU regressions for permissive numerical gates and strict evidence coverage."""
import copy
import os
import json
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from checks import distribution_check, pool_keys, pooled_distribution_check, state_check, thresholds
from compare_prefill import _decode_rows, _metrics


class ToleranceChecks(unittest.TestCase):
    def test_weight_storage_views_and_complex_values(self):
        from test_weights import numeric
        packed = torch.tensor([127], dtype=torch.uint8).view(torch.float8_e4m3fn)
        self.assertTrue(numeric(packed, packed, packed=True))
        self.assertFalse(numeric(packed, packed))
        ref = torch.tensor([1 + 2j], dtype=torch.complex64)
        self.assertTrue(numeric(ref, ref))
        self.assertFalse(numeric(ref + 1j, ref))
        self.assertFalse(numeric(torch.zeros(2), torch.zeros(1)))

    def test_structural_checks_allow_nonexact_and_empty_blocks(self):
        from report import t0_1
        prof = dict(rank=0, graph=dict(ctrl=[2, 0, 0, 1, 0], host_cuda_api_in_loop={"cudaGraphLaunch": 1},
                                      gpu_kernels_seen_by_profiler=10, stamps_ns=[[1, 2], [3, 4]], output_ids=[1, 2]))
        fact = dict(rank=0, audit=dict(blocks=["KA", "KT"], per_block={"KA0": 1, "KT": 1}, node_types=[0],
                                       roots=1, tails=1, unattributed=0, n_nodes=2))
        self.assertTrue(t0_1([prof], [fact])["passed"])
        self.assertFalse(t0_1(None, [fact])["passed"])                     # missing evidence fails
        prof["graph"]["ctrl"][3] = 0
        self.assertFalse(t0_1([prof], [fact])["passed"])
        prof["graph"]["ctrl"][3] = 1
        fact["audit"]["unattributed"] = 1
        self.assertFalse(t0_1([prof], [fact])["passed"])
        fact["audit"]["unattributed"] = 0
        del prof["graph"]["host_cuda_api_in_loop"]                          # profiler evidence required
        self.assertFalse(t0_1([prof], [fact])["passed"])

    def test_block_gate_one_sided_rule(self):
        from block_gate import judge_all
        def sample(p, rows=(0.01, 0.01), seg="layer2", t="c.h", rank=0):
            return dict(segment=seg, tensor=t, context="1242", round=2, rank=rank, passed=True, prec_ratio=p,
                        rows=dict(d2=[r * r for r in rows], r2=[1.0] * len(rows)))
        base = [sample(1.0) for _ in range(17)] + [sample(1.0, seg=sg, t="x") for sg in ("KI", "KE", "KH", "draft")] \
            + [dict(segment="draft", tensor="draft_tokens", rank=0, passed=True, context="1242", round=2)]
        cover = base[17:]
        self.assertTrue(judge_all(base + [sample(3.0, rows=(0.15, 0.01))])["passed"])   # one flip: median holds
        self.assertFalse(judge_all([sample(1.6) for _ in range(18)] + cover)["passed"])  # systematic: median 1.6
        self.assertTrue(judge_all([sample(0.7) for _ in range(18)] + cover)["passed"])   # more accurate
        self.assertFalse(judge_all(base[:17] + base[18:])["passed"])                     # KI never sampled
        self.assertFalse(judge_all(base[:20] + base[21:])["passed"])                     # draft h never judged
        self.assertFalse(judge_all(base + [sample(1.0, rows=(0.6, 0.0))])["passed"])     # one row computed wrongly
        tok = lambda ok: dict(segment="draft", tensor="draft_tokens", rank=0, passed=ok, context="1242", round=2)
        self.assertTrue(judge_all(base + [tok(True)] * 40 + [tok(False)])["passed"])    # 1 of 205 steps
        self.assertTrue(judge_all(base + [tok(True)] * 10 + [tok(False)] * 2)["passed"])   # 2 of 13 rounds
        self.assertFalse(judge_all(base + [tok(False)] * 18)["passed"])  # every round differs: a wrong decision rule
        self.assertFalse(judge_all(base + [dict(segment="KH", tensor="c.logits", rank=0, passed=False,
                                                why="missing")])["passed"])           # missing evidence fails

    def test_e2e_rule(self):
        import tempfile, e2e
        d = tempfile.mkdtemp(); pre = os.path.join(d, "all")
        def put(ctx, reps, kl, acc=2.0, n=299):
            for r in reps:
                json.dump(dict(teacher_forced=dict(valid=True, per_position_kl=[kl] * n),
                               tf_accept=dict(per_round=[acc] * 50)),
                          open(f"{pre}.{e2e.NAMES[ctx]}.snap.{r}.lp.json", "w"))
        put("1242", ["r0", "r1", "r2"], 0.01)
        self.assertTrue(e2e.judge(pre, "1242")["passed"])
        put("1242", ["r0", "r1", "r2"], 0.06)                      # KL mean > 4 x 0.011
        self.assertFalse(e2e.judge(pre, "1242")["passed"])
        put("1242", ["r3", "r4", "r5"], 0.01)                      # the retest passes
        self.assertTrue(e2e.judge(pre, "1242")["passed"])
        put("8192", ["r0", "r1", "r2"], 0.03, acc=1.2)             # acceptance < 0.9 x 1.52
        self.assertFalse(e2e.judge(pre, "8192")["passed"])
        put("10", ["r0"], 0.02, n=31)                              # 10-token: floor = 4 x 1242's starter values
        self.assertTrue(e2e.judge(pre, "10")["passed"])
        put("32768", ["r0", "r1"], 0.01)                           # a missing repeat fails
        self.assertFalse(e2e.judge(pre, "32768")["passed"])

    def test_weights_digest_sees_moved_bytes(self):
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from engine.engine import weights_digest
        t = torch.arange(64, dtype=torch.float32).reshape(8, 8)
        W = dict(a=t.clone(), b=[t.clone().to(torch.bfloat16)])
        d0 = weights_digest(W)
        self.assertEqual(d0, weights_digest(W))
        W["a"].copy_(W["a"].t().contiguous())          # in-place re-layout: same bytes, other positions
        self.assertNotEqual(d0["W.a"], weights_digest(W)["W.a"])
        self.assertEqual(d0["W.a"][2], weights_digest(W)["W.a"][2])  # the plain byte sum alone would miss it
        W["b"][0][0, 0] += 1
        self.assertNotEqual(d0["W.b[0]"], weights_digest(W)["W.b[0]"])

    def test_fp8_scale_changes_are_visible(self):
        row = torch.zeros((1, 149760), dtype=torch.uint8)
        row[0, :448] = torch.ones(448).to(torch.float8_e4m3fn).view(torch.uint8)
        row[0, 256 * 576:256 * 576 + 7] = 127
        ref, step = _decode_rows('kv_buffer', row)
        changed = row.clone()
        changed[0, 256 * 576:256 * 576 + 7] = 130
        own, _ = _decode_rows('kv_buffer', changed)
        report = _metrics(own, ref, step)
        self.assertGreater(report['error_norm'], report['roundoff_norm'])
        self.assertEqual(float(ref[0, 0]), 1.0)
        self.assertEqual(float(own[0, 0]), 8.0)

    def test_fp4_nibbles_and_scales(self):
        row = torch.zeros((1, 128 * 68), dtype=torch.uint8)
        row[0, 0] = 0xA2  # +1, -1
        row[0, 128 * 64:128 * 64 + 4] = 128
        values, _ = _decode_rows('index_k', row)
        self.assertEqual(values[0, :2].tolist(), [2., -2.])

    def test_zero_reference_and_nonfinite(self):
        ref = torch.zeros(8)
        step = torch.full_like(ref, 1e-7)
        self.assertGreater(_metrics(torch.ones_like(ref), ref, step)['error_norm'], 1)
        self.assertFalse(_metrics(torch.full_like(ref, float('nan')), ref, step)['valid'])
        self.assertFalse(_metrics(torch.full_like(ref, float('inf')), ref, step)['valid'])
        self.assertTrue(_metrics(ref + 1e-8, ref, step)['valid'])
        self.assertTrue(_metrics(torch.tensor([-float('inf'), 1.]), torch.tensor([-float('inf'), 1.]), torch.ones(2))['valid'])

    def test_state_coverage_and_numeric_difference(self):
        rank = {k: dict(valid=True, error_norm=.01, reference_norm=1., roundoff_norm=.02,
                        n_missing=0, n_extra=0, exact=False) for k in pool_keys()}
        rank.update(seq_len=dict(valid=True), **{'target.engram_history':dict(valid=True)})
        states = [copy.deepcopy(rank) for _ in range(4)]
        self.assertTrue(state_check(states)['passed'])
        states[3].pop(pool_keys()[-1])
        self.assertFalse(state_check(states)['passed'])
        states[3] = copy.deepcopy(rank)
        states[2][pool_keys()[0]]['error_norm'] = 1.
        self.assertFalse(state_check(states)['passed'])
        self.assertFalse(state_check([rank] * 4, [{}] * 4)['passed'])

    def test_distribution_rejects_missing_accept_and_corruption(self):
        th = thresholds('10')
        report = dict(teacher_forced=dict(n=31, n_confident=20, kl_mean=.001, kl_p99=.01,
                                          top1_agree=30/31, top1_agree_confident=.95),
                      tf_accept=dict(mean=1.5, per_round=[1, 2]),
                      free_running=dict(passed=False, evaluable=True, ours_gap_to_ref_topN=.1, ref_gap_to_ours_topN=.1))
        self.assertTrue(distribution_check(report, th)['passed'])
        report['teacher_forced']['kl_mean'] = 2.
        self.assertFalse(distribution_check(report, th)['passed'])
        report['teacher_forced']['kl_mean'] = .001
        del report['tf_accept']
        self.assertFalse(distribution_check(report, th)['passed'])
        report['tf_accept'] = dict(mean=1.5, per_round=[1, 2])
        report['teacher_forced']['n'] = 30
        self.assertFalse(distribution_check(report, th)['passed'])
        report['teacher_forced']['n'] = 31  # top-1 agreement with SGLang (another bf16 implementation) is report only
        report['teacher_forced']['top1_agree'] = 0.5
        self.assertTrue(distribution_check(report, th)['passed'])

    def test_pooled_gate_tolerates_one_tail_repeat_but_not_a_bad_implementation(self):
        th = thresholds('8192')

        def rep(kl_values, accept=1.6):
            n = len(kl_values)
            return dict(teacher_forced=dict(n=n, n_confident=n, valid=True, kl_mean=sum(kl_values) / n,
                                            kl_p99=sorted(kl_values)[int(.99 * (n - 1))], top1_agree=1.0,
                                            top1_agree_confident=1.0, per_position_kl=kl_values,
                                            per_position_agree=[True] * n, per_position_margin=[2.0] * n),
                        tf_accept=dict(mean=accept, per_round=[accept] * 50),
                        free_running=dict(passed=True, evaluable=True))
        good = [0.01] * 297 + [0.3] * 3
        tail = [0.01] * 296 + [3.2] * 4          # one repeat hits a few near-tie flips: v1 fails it
        self.assertFalse(distribution_check(rep(tail), th)['passed'])
        self.assertTrue(pooled_distribution_check([rep(good), rep(good), rep(tail)], th, 3)['passed'])
        bad = [0.01] * 290 + [3.2] * 10          # every repeat has a heavy tail: still fails pooled
        self.assertFalse(pooled_distribution_check([rep(bad)] * 3, th, 3)['passed'])
        self.assertFalse(pooled_distribution_check([rep(good), rep(good)], th, 3)['passed'])        # missing repeat
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), None], th, 3)['passed'])
        huge = [0.7] * 300                        # one repeat far off on average: per-repeat cap
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), rep(huge)], th, 3)['passed'])
        self.assertTrue(pooled_distribution_check([rep(good), rep(good), rep(good, accept=1.30)], th, 3)['passed'])
        self.assertFalse(pooled_distribution_check([rep(good, accept=1.2)] * 3, th, 3)['passed'])
        # one repeat far below the acceptance floor fails even if the pooled mean passes
        self.assertFalse(pooled_distribution_check([rep(good, 1.9), rep(good, 1.9), rep(good, 1.0)], th, 3)['passed'])
        nan = rep(good)
        nan['teacher_forced']['per_position_kl'] = good[:-1] + [float('nan')]
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), nan], th, 3)['passed'])
        short = rep(good)
        short['teacher_forced']['per_position_kl'] = good[:-5]
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), short], th, 3)['passed'])
        noacc = rep(good)
        del noacc['tf_accept']
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), noacc], th, 3)['passed'])
        self.assertFalse(pooled_distribution_check([rep(good), rep(good), 'x'], th, 3)['passed'])
        self.assertTrue(pooled_distribution_check([rep(good)] * 3 + [rep(bad)], th, 3)['passed'])  # only 3 judged


if __name__ == '__main__':
    unittest.main()
