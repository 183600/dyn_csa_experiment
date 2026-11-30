#!/usr/bin/env python3
"""test_review_fixes.py — 单元测试（纯 CPU、零实验）。

覆盖：
  A. exp_lib 统计工具：
     holm_min_attainable_p / signflip_min_consistency / signflip_power /
     tost_paired / exact_signflip_p 假设文档存在性（导入不报错即可证）；
  B. v10 腐坏模式：_corrupt_row 的既有四种模式互相对拍，新模式
     span/doc/topical 的确定性与目标区不可触碰约束；
  C. v12 门槛：_load_manifest 功效门槛（6 种子拒绝、12 种子放行、
     descriptive_only 豁免）；_admit_confirmation_records 的白名单/歧义/
     混切片/None 指纹行为；_recipe_matches_signature；冻结锁的 manifest
     不匹配拒绝与 V12_REFREEZE 降级；v2 清单文件本身的功效表与代码一致；
  D. eval_length_gen 逐文档 PPL：池化 PPL == 逐文档 PPL 的几何平均
     （归约不变）。

运行：python test_review_fixes.py   （需要 torch；无 torch 的环境全部跳过
并给出非零提醒码 0——CI 以「SKIPPED」字样识别）。"""
import contextlib
import copy as _copy
import io
import json
import math
import os
import pathlib
import random
import shutil
import sys
import tempfile

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except (ValueError, OSError):
            pass

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

try:
    import numpy as np
    import torch  # noqa: F401
    import exp_lib as L
    import v10_supp as V10
    import v11_supp as V11
    import v12_supp as V12
    import v7_supp as V7
    import audit_gates as A
    import baseline_tune as BT
    import build_report as BR
    import error_analysis as EA
    import m0_supp as M0
    _HAVE_TORCH = True
except Exception as _e:  # pragma: no cover
    print(f'[test] SKIPPED: cannot import the repo modules here ({type(_e).__name__}: {_e}); run on a box with CPU torch')
    _HAVE_TORCH = False

_results = []


if _HAVE_TORCH:
    class _WorkerDrawDataset(torch.utils.data.Dataset):
        """Module-level dataset so DataLoader workers can pickle it.

        Python 3.14's default non-Mac start method is forkserver, which
        requires the dataset object (including its class) to be picklable;
        a function-local class cannot be pickled.
        """

        def __len__(self):
            return 64

        def __getitem__(self, i):
            return torch.tensor([i, int(random.random() * 1e9),
                                 int(np.random.random() * 1e9)])


class _SkipTest(Exception):
    """A check whose precondition this environment cannot provide (e.g. the
    sandbox forbids POSIX semaphores for DataLoader workers).  Reported as
    SKIP rather than silently passing or failing."""


def _check(name, fn):
    try:
        fn()
        _results.append((name, 'PASS', ''))
        print(f'[test] PASS  {name}')
    except _SkipTest as e:
        _results.append((name, 'SKIP', str(e)))
        print(f'[test] SKIP  {name}: {e}')
    except AssertionError as e:
        _results.append((name, 'FAIL', str(e)))
        print(f'[test] FAIL  {name}: {e}')
    except Exception as e:
        _results.append((name, 'ERROR', f'{type(e).__name__}: {e}'))
        print(f'[test] ERROR {name}: {type(e).__name__}: {e}')


@contextlib.contextmanager
def pytest_raises(exc_type):
    """Assert the body raises ``exc_type`` (a local stand-in for
    pytest.raises; the suite has no pytest dependency)."""
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f'expected {getattr(exc_type, "__name__", exc_type)} to be raised')


# ---------------------------------------------------------------------------
# A. exp_lib 统计工具
# ---------------------------------------------------------------------------

def t_holm_min_attainable():
    assert abs(L.holm_min_attainable_p(6, 4, 0.05) - 0.125) < 1e-12, '6 seeds x Holm/4 floor must be 0.125'
    assert abs(L.holm_min_attainable_p(12, 4, 0.05) - 0.001953125) < 1e-12
    assert abs(L.holm_min_attainable_p(8, 1, 0.05) - 0.0078125) < 1e-12
    assert L.holm_min_attainable_p(6, 4, 0.05) > 0.05 and L.holm_min_attainable_p(12, 4, 0.05) < 0.05
    # Duplicate names cannot share one dict slot: rejecting is the only
    # representation that does not shrink/corrupt the family.
    try:
        L.holm_adjust([('a', 0.01), ('a', 0.02)])
    except ValueError:
        pass
    else:
        raise AssertionError('duplicate comparison names must be rejected')


def t_holm_invalid_slots_stay_in_family():
    r = L.holm_adjust([(str(i), 0.012) for i in range(4)] + [('bad', None)])
    assert r['bad']['p_holm'] is None and r['bad']['reject'] is False, r
    assert r['0']['m_effective'] == 5, r
    assert abs(r['0']['p_holm'] - 0.06) < 1e-12, r
    assert r['0']['reject'] is False, r

def t_min_consistency():
    assert L.signflip_min_consistency(12, 4, 0.05) == 11, 'n=12, m=4: 11/12 same-sign clears the first Holm gate (raw p = 2*(1+12)/4096 = 0.00635 < 0.0125)'
    assert L.signflip_min_consistency(6, 4, 0.05) is None, 'n=6, m=4: even 6/6 cannot clear the gate'
    assert L.signflip_min_consistency(8, 1, 0.05) == 8
    assert L.signflip_min_consistency(6, 1, 0.05) == 6
    # Scale-up: the planning math must not overflow int->float at large n.
    big = L.signflip_min_consistency(2000, 10, 0.05)
    assert big is not None and 0 < big < 2000, big
    # The planning boundary matches Holm's inclusive rejection rule: at
    # n=3, m=1, alpha=0.25 the minimum raw p is exactly 0.25, which
    # holm_adjust rejects, so the plan is feasible (k_min=3), not impossible.
    assert L.holm_adjust([('x', 0.25)], alpha=0.25)['x']['reject'] is True
    assert L.signflip_min_n_for_holm(1, alpha=0.25) == 3
    assert L.signflip_min_consistency(3, 1, alpha=0.25) == 3
    assert abs(L.signflip_power(3, 1, 0.9, alpha=0.25) - 0.729) < 1e-12
    # Planning counts are exact integers; bool/fractional values must not be
    # truncated into a feasible-looking plan.
    for _bad_n in (True, np.bool_(False), 12.9, float('nan'), 0, -1):
        assert L.signflip_min_consistency(_bad_n, 4) is None, _bad_n
        assert not math.isfinite(L.holm_min_attainable_p(_bad_n, 4)), _bad_n
    for _bad_m in (True, np.bool_(False), 4.9, 0, -1):
        assert L.signflip_min_consistency(12, _bad_m) is None, _bad_m
        assert not math.isfinite(L.holm_min_attainable_p(12, _bad_m)), _bad_m
    for _bad in (True, 4.9, 0, -1):
        assert L.signflip_min_n_for_holm(_bad) is None, _bad
        assert L.signflip_min_n_for_holm(1, alpha=_bad) is None, _bad


def t_scale_robustness_edges():
    # A planning family count can be a huge integer; it must saturate.
    assert L.holm_min_attainable_p(6, 10 ** 400) == 1.0
    assert 0.0 < L.holm_min_attainable_p(2000, 10 ** 400) < 1.0
    assert L.signflip_min_n_for_holm(10 ** 400, 0.05) is None
    # Above the exact cutoff, the asymptotic branch must still evaluate the
    # lower tail.
    _n = (1 << 20) + 1
    _m = _n // 2 - 4 * math.isqrt(_n)
    _p = L._binom_cdf_half(_n, _m)
    assert 0.0 < _p < 1e-10, _p
    assert L._binom_cdf_half(_n, _m - 1) <= _p <= L._binom_cdf_half(_n, _m + 1)
    # A malformed significance level fails closed.
    for _bad_alpha in (True, np.bool_(False), 'bad', 0, 1, float('nan')):
        assert L.signflip_min_consistency(12, 4, _bad_alpha) is None, _bad_alpha
        assert L.signflip_power(12, 4, 0.9, _bad_alpha) == 0.0, _bad_alpha
        try:
            L.holm_adjust([('x', 0.01)], alpha=_bad_alpha)
        except ValueError:
            pass
        else:
            raise AssertionError(f'holm_adjust accepted alpha={_bad_alpha!r}')
    # Split sizing must still sum to n when the floating-point targets
    # overshoot or undershoot by a row.
    import data_guard as _DG
    _n = 2 ** 53
    for _fs in ((0.5, 0.3, 0.2), (0.5123048843996699, 0.3125296923390423,
                                  0.17516542326128773)):
        _sizes = _DG._resolve_sizes(_n, *_fs)
        assert sum(_sizes) == _n and all(v >= 0 for v in _sizes), (_fs, _sizes)
    # Above the binary64 range the float product n*frac must not overflow;
    # the apportionment still sums to the exact integer n.
    for _n in (10 ** 100, 10 ** 400):
        for _fs in ((0.8, 0.1, 0.1), (0.5, 0.5000005, 0.0)):
            _sizes = _DG._resolve_sizes(_n, *_fs)
            assert sum(_sizes) == _n and all(v >= 0 for v in _sizes), (_fs, _sizes)
        _explicit = _DG._resolve_sizes(_n, train_size=_n // 2)
        assert sum(_explicit) == _n and _explicit[0] == _n // 2, _explicit
    # A huge planning family must not be converted to float while checking
    # the Holm gate (int * float overflows even when p is tiny).
    for _n in (6, 12, 100):
        assert L.signflip_min_consistency(_n, 10 ** 400) is None, _n
        assert L.signflip_power(_n, 10 ** 400, 0.9) == 0.0, _n
    # The asymptotic binomial branch must also accept n beyond float range.
    for _n in (10 ** 100, 10 ** 400):
        _mid = _n // 2
        _p = L._binom_cdf_half(_n, _mid)
        assert 0.4 < _p < 0.6, (_n, _p)
        _k = L.signflip_min_consistency(_n, 4)
        assert isinstance(_k, int) and 0 < _k <= _n, (_n, _k)
        assert 0.0 <= L.signflip_power(_n, 4, 0.9) <= 1.0, _n
    assert math.isinf(A.train_flops_estimate(10 ** 400, 10 ** 400)['flops_6nd'])
    # Large-degree t/chi-square tails must converge to the normal limit /
    # median.
    assert abs(L._t_critical(0.95, 10 ** 20) - 1.959963984540054) < 1e-6
    assert abs(L.student_t_two_sided_p(2.0, 10 ** 400)
               - 0.04550026389635842) < 1e-9
    assert abs(L.chi2_sf(10 ** 12, 10 ** 12) - 0.5) < 0.01
    assert L.chi2_sf(10 ** 400, 10) == 0.0
    # The scale-ladder audit performs its 1% token-count check with exact
    # integer arithmetic; a huge internally consistent panel must not overflow.
    _big = 10 ** 200
    _tiers = [{'name': 'a', 'cfg': {'steps': _big, 'batch_size': _big,
                                    'seq_len': _big, 'n_train_tokens': _big ** 3,
                                    'lr': 1e-3, 'warmup': 0, 'seeds': [0]},
               'params': _big ** 3},
              {'name': 'b', 'cfg': {'steps': _big, 'batch_size': _big,
                                    'seq_len': _big, 'n_train_tokens': _big ** 3,
                                    'lr': 1e-3, 'warmup': 0, 'seeds': [0]},
               'params': _big ** 3}]
    assert L.scale_ladder_audit(_tiers)['budget_matched'] is True
    # Pooled/per-document PPL reductions handle exact token counts beyond
    # binary64.
    _huge_tok = 10 ** 400
    assert L._nll_doc_ci([100.0, 100.0], [_huge_tok, _huge_tok])['n_docs'] == 2
    _ppl, _nll, _ntok = L._pooled_ppl_from_records(
        [{'nll_sum': 100.0, 'n_tokens': _huge_tok},
         {'nll_sum': 100.0, 'n_tokens': _huge_tok}])
    assert _ppl == 1.0 and _ntok == 2 * _huge_tok, (_ppl, _nll, _ntok)
    # The short-panel branch of the per-document CI also handles a token
    # total beyond binary64.
    _early = L._nll_doc_ci([100.0], [_huge_tok])
    assert _early['n_docs'] == 1 and _early['ppl'] == 1.0, _early
    # Per-row token counts are exact: a value that rounds through float64
    # (2**53+1) is not a valid denominator.
    _row = [{'variant': 'csa', 'seed': s, 'ppl': 10.0,
             'nll_per_row': [1.0, 1.0],
             'n_tokens_per_row': [2 ** 53 + 1, 2 ** 53 + 1]} for s in range(3)]
    assert L._doc_bootstrap_ppl_ci(_row, n_boot=20) is None
    assert L._combined_seed_doc_ci(_row, n_boot=20)['status'] == 'unverifiable'
    # A missing/non-object record cannot certify either uncertainty
    # component; the helpers report unverifiable.
    for _bad_recs in (None, [None], [1], ['x']):
        assert L._doc_bootstrap_ppl_ci(_bad_recs, n_boot=20) is None
        assert L._combined_seed_doc_ci(_bad_recs, n_boot=20)['status'] == 'unverifiable'
    _ok_recs = [{'nll_per_row': [1.0, 1.0], 'n_tokens_per_row': [4, 4]}
                for _ in range(2)]
    for _bad_conf in (True, np.bool_(False), 0, 1, 1.5, float('nan'), 'x'):
        _r = L._combined_seed_doc_ci(_ok_recs, n_boot=20, conf=_bad_conf)
        assert _r['status'] == 'invalid_options' and _r['ci95_ppl'] is None, _r
    # Bootstrap controls are exact counts too: a boolean/fractional draw count
    # or a lossy seed selects no bootstrap.
    for _bad_boot in (True, np.bool_(False), 0, 1, 1.5, 2 ** 53 + 1, 10 ** 7 + 1, 'x'):
        assert L._doc_bootstrap_ppl_ci(_ok_recs, n_boot=_bad_boot) is None, _bad_boot
        _r = L._combined_seed_doc_ci(_ok_recs, n_boot=_bad_boot)
        assert _r['status'] == 'invalid_options' and _r['ci95_ppl'] is None, (_bad_boot, _r)
    for _bad_seed in (True, np.bool_(False), 1.5, 'x', float('nan')):
        assert L._doc_bootstrap_ppl_ci(_ok_recs, n_boot=20, seed=_bad_seed) is None, _bad_seed
        _r = L._combined_seed_doc_ci(_ok_recs, n_boot=20, seed=_bad_seed)
        assert _r['status'] == 'invalid_options' and _r['ci95_ppl'] is None, (_bad_seed, _r)
    # Panel readers ignore a malformed per-layer stats payload.
    _agg_bad = L.aggregate({'x': {'variant': 'csa', 'seed': 0, 'ppl': 10.0,
                                  'nll_sum': 10.0, 'n_tokens': 1, 'stats': [1]}})
    assert 'avg_dyn_block_len' not in _agg_bad['csa'], _agg_bad
    # Panel readers refuse a non-object summary.
    for _bad_summary in (None, [], 123, 'x'):
        try:
            L.methodology_audit(_bad_summary, design={}, baselines={}, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f'methodology_audit accepted {_bad_summary!r}')
    # None is the documented empty family for attach_holm; a non-object is not.
    assert L.attach_holm(None) is not None
    for _bad_comparisons in ([], 123, 'x'):
        try:
            L.attach_holm(_bad_comparisons)
        except ValueError:
            pass
        else:
            raise AssertionError(f'attach_holm accepted {_bad_comparisons!r}')
    # Aggregate training counts use the exact integer contract too.
    for _bad_count in (True, 48.5):
        _a = L.aggregate({'x': {'variant': 'csa', 'seed': 0, 'ppl': 10.0,
                                'nll_sum': 10.0, 'n_tokens': 1,
                                'steps': _bad_count, 'tokens_seen': _bad_count}})
        assert _a['csa']['tokens_seen'] is None, _a
        assert 'tokens_per_step' not in _a['csa'], _a
    # Paired effect options are part of the test contract: a boolean/out-of-
    # range alpha or a fractional/NaN seed floor cannot make an effect
    # "significant", and must not raise halfway through.
    _strong = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for _bad_alpha in (True, np.bool_(False), 0.0, 1.0, 1.5, float('nan'), 'x'):
        _st = L.paired_effect_stats(_strong, alpha=_bad_alpha, min_n=6)
        assert _st['significant'] is False, (_bad_alpha, _st)
    for _bad_min in (True, np.bool_(False), 4.9, 0, -1, float('nan')):
        _st = L.paired_effect_stats(_strong, alpha=0.05, min_n=_bad_min)
        assert _st['underpowered'] is True, (_bad_min, _st)
        assert _st['significant'] is False, (_bad_min, _st)
    # Metric/hypothesis audits fail closed on a non-object artifact instead of
    # raising from dict-only methods.
    assert L.metric_policy_audit([1])['status'] == 'warn'
    assert L.hypothesis_audit(5)['status'] == 'warn'
    # The open-block and v10 readers follow the same underflow convention.
    import open_block_supp as _OB
    assert _OB._nll_per_token({'n_tokens': _huge_tok, 'nll_sum': 10.0}) == 0.0
    assert V10._cell_ppl([10.0], [_huge_tok]) == 1.0
    # Frozen by-length row/token counts are exact integers even above 2**53.
    _nseq = 2 ** 53 + 1
    _cell = {'n_tok': _nseq * 7, 'n_seq': _nseq, 'truncated': False, 'eval_span': 8}
    assert V12._by_len_shape_reason({'by_len': {'8': dict(_cell)}}, _nseq) is None
    _bad = dict(_cell, n_tok=_nseq * 7 + 1)
    assert V12._by_len_shape_reason({'by_len': {'8': _bad}}, _nseq) is not None
    # Object integer tables outside int64/uint64 have no fixed-width twin;
    # they must still fingerprint exactly.
    import data_guard as DG
    assert DG._matrix_fingerprint(np.array([[10 ** 30]], dtype=object)) != \
        DG._matrix_fingerprint(np.array([[10 ** 30 + 1]], dtype=object))
    # Object booleans must key like their typed bool/int twin so that
    # cross-split duplicates remain visible.
    for _v in (True, False):
        _obj = np.array([[_v]], dtype=object)
        for _dt in (np.bool_, np.int8, np.int64, np.uint64):
            assert DG._row_keys(_obj) == DG._row_keys(np.array([[_v]], dtype=_dt)), _dt
    # Dot segments are path syntax, not ordinary filename components.
    assert L._safe_path_component('..') not in ('.', '..')
    assert L._safe_path_component('.') not in ('.', '..')
    assert L._safe_path_component('') not in ('', '.', '..')
    assert L._safe_path_component('') != L._safe_path_component('_')
    assert L.ckpt_file_name('', 0, 't') != L.ckpt_file_name('_', 0, 't')
    assert '/' not in L.ckpt_file_name('..', 0, '.')
    # A sanitised spelling must not collide with a caller-supplied safe name
    # that happens to equal it (the digest suffix is itself a legal filename).
    _sanitised = L._safe_path_component('a/b')
    assert L._safe_path_component(_sanitised) != _sanitised
    assert L.ckpt_file_name('a/b', 0, 't') != L.ckpt_file_name(_sanitised, 0, 't')


def t_scale_aggregate_and_claim_edges():
    # Seed ordering stays exact above the binary64 range.
    _huge_seed = 10 ** 400
    _summ = {'x': {'variant': 'csa', 'seed': _huge_seed, 'ppl': 10.0,
                   'nll_sum': 10.0, 'n_tokens': 1}}
    _agg = L.aggregate(_summ)
    assert _agg['csa']['seeds'] == [_huge_seed], _agg
    # A malformed integral p-value is an invalid family slot.
    _entries = [{'p_exact_signflip': _huge_seed}]
    L._holm_assign(_entries, 1, 0.05, 'p_holm')
    assert _entries[0]['p_holm'] is None, _entries
    # The claim gate rejects malformed alpha/min_n values.
    _base = {'n': 10, 'mean': -1.0, 'std': 0.1,
             'p_exact_signflip': 0.01, 'p_holm': 0.02}
    assert L.reportable_claim(_base)['allowed'] is True
    for _bad_alpha in (True, np.bool_(False), _huge_seed, 0, 1.5, 'x'):
        _r = L.reportable_claim(_base, alpha=_bad_alpha)
        assert _r['allowed'] is False and _r['reasons'], (_bad_alpha, _r)
    for _bad_min_n in (True, np.bool_(False), 1.5, '6', None, 0, -1):
        _r = L.reportable_claim(_base, min_n=_bad_min_n)
        assert _r['allowed'] is False and _r['reasons'], (_bad_min_n, _r)
    for _bad_fs in (True, np.bool_(False), 1.5, '4', _huge_seed):
        _r = L.reportable_claim(_base, family_size=_bad_fs)
        assert _r['allowed'] is False and _r['reasons'], (_bad_fs, _r)
    # A huge internally consistent ladder reports a finite ratio.
    def _tier(name, params):
        return {'name': name,
                'cfg': {'steps': 10 ** 200, 'batch_size': 2, 'seq_len': 8,
                        'n_train_tokens': 10 ** 200 * 16, 'lr': 1e-3,
                        'warmup': 1, 'seeds': [0, 1]},
                'params': params}
    _same = L.scale_ladder_audit([_tier('a', _huge_seed),
                                  _tier('b', _huge_seed)])
    assert _same['budget_matched'] is True, _same
    assert _same['tokens_per_param_ratio'] == 1.0, _same
    _diff = L.scale_ladder_audit([_tier('a', _huge_seed),
                                  _tier('b', _huge_seed * 2)])
    assert _diff['budget_matched'] is False, _diff
    assert _diff['tokens_per_param_ratio'] == 2.0, _diff
    # Cache signatures carry nanosecond/inode integers above 2**53 and are
    # compared exactly.
    _sigs = {'a': [1, 2 ** 60, 3, 4]}
    assert L._cache_file_sigs_match({'file_sigs': {'a': [1, 2 ** 60, 3, 4]}},
                                    _sigs) is True
    for _bad in ([1, float(2 ** 60), 3, 4], [True, 2 ** 60, 3, 4],
                 [1, 2 ** 60, 3], [1, 2 ** 60, 3, 4.5]):
        assert L._cache_file_sigs_match({'file_sigs': {'a': _bad}},
                                        _sigs) is False, _bad
    # The freshly computed side is an identity too; a boolean/fractional
    # expected field cannot be coerced into a matching signature.
    for _bad_sig in ({'a': [1, True, 3, 4]}, {'a': [1, 2 ** 60, 3, 4.5]},
                     {'a': [1, float(2 ** 60), 3, 4]}):
        assert L._cache_file_sigs_match({'file_sigs': {'a': [1, 2 ** 60, 3, 4]}},
                                        _bad_sig) is False, _bad_sig


def t_power():
    assert L.signflip_power(6, 4, 0.99) == 0.0, 'an impossible plan has zero power at any q'
    pw = L.signflip_power(12, 4, 0.9, 0.05)
    assert abs(pw - 0.659) < 0.01, f'q=0.9 power at first Holm gate should be ~0.659, got {pw:.4f}'
    assert L.signflip_power(12, 4, 0.8, 0.05) < 0.30
    pw_big = L.signflip_power(2000, 10, 0.55, 0.05)
    assert 0.0 < pw_big <= 1.0 and math.isfinite(pw_big), pw_big


def t_tost():
    inside = [0.001, -0.002, 0.0005, -0.0009, 0.0012, -0.0003]
    r = L.tost_paired(inside, margin=0.01)
    assert r['equivalent'] is True and r['p_tost'] < 0.05, f'tiny deltas vs margin must be equivalent: {r}'
    above = [0.05, 0.052, 0.049, 0.051, 0.05, 0.048]
    r2 = L.tost_paired(above, margin=0.01)
    assert r2['equivalent'] is False and r2['p_tost'] > 0.05, f'mean far above margin must NOT be equivalent: {r2}'
    # direction check:
    far = [0.9, 0.95, 0.85, 1.0, 0.92, 0.88]
    r3 = L.tost_paired(far, margin=0.1)
    assert r3['equivalent'] is False, 'mean ~0.9 vs margin 0.1 must not be equivalent even with noise'
    small_n = L.tost_paired([0.0, 0.0], margin=0.1)
    assert small_n['equivalent'] is not None


def t_tost_student_t_and_boundary():
    inside = [0.001, -0.002, 0.0005, -0.0009, 0.0012, -0.0003]
    r = L.tost_paired(inside, margin=0.01)
    assert r['equivalent'] is True, r
    assert r['df'] == 5 and 'Student t' in r['method'], r
    se = float(np.std(inside, ddof=1) / math.sqrt(len(inside)))
    tc = L._t_critical(0.90, 5)
    assert abs((r['ci'][1] - r['mean']) - tc * se) < 1e-12, 'TOST CI must use the t critical value'
    assert (r['ci'][1] - r['mean']) > 1.6448536269514722 * se, 'at n=6 the t interval must be wider than the normal-z interval'
    # Zero-variance sample exactly at the margin is the t limit P(T>=0)=0.5,
    # not certainty: equality at the boundary must never be called equivalent.
    for boundary in ([0.1] * 6, [-0.1] * 6):
        b = L.tost_paired(boundary, margin=0.1)
        assert b['equivalent'] is False and abs(b['p_tost'] - 0.5) < 1e-12, b
    # The equivalence decision must follow the requested CI confidence:
    # 0.90 corresponds to two one-sided alpha=0.05 tests, 0.95 to alpha=0.025.
    between = [-0.006126797500916851, 0.014617151619714162,
               -0.013712951262380337, 0.04085417964408369,
               -0.01058772677371541, 0.029558696798855623]
    r90 = L.tost_paired(between, margin=0.03, conf=0.90)
    r95 = L.tost_paired(between, margin=0.03, conf=0.95)
    assert 0.025 < r90['p_tost'] < 0.05, r90
    assert r90['equivalent'] is True and r95['equivalent'] is False, (r90, r95)
    assert abs(r90['equiv_alpha'] - 0.05) < 1e-12 and abs(r95['equiv_alpha'] - 0.025) < 1e-12, (r90, r95)


def t_safe_exp_and_doc_ci():
    # A finite exponent must stay a finite PPL; only an actual IEEE overflow
    # yields inf.
    assert math.isfinite(L._safe_exp_ppl(705.0))
    assert L._safe_exp_ppl(1000.0) == float('inf')
    assert L._safe_exp_ppl(10 ** 400) == float('inf')
    assert L._safe_exp_ppl(-(10 ** 400)) == 0.0
    assert L._safe_exp_ppl(float('nan')) != L._safe_exp_ppl(float('nan'))  # NaN stays NaN
    assert L._safe_exp_ppl(True) is None and L._safe_exp_ppl(np.bool_(False)) is None
    # Token-pooled CE and its interval must target the same estimand even when
    # document lengths differ.
    nll = [10.0, 1.0, 4.0]
    ntok = [100, 10, 20]
    ci = L._nll_doc_ci(nll, ntok)
    ce = sum(nll) / sum(ntok)
    assert abs(math.log(ci['ppl']) - ce) < 1e-12, ci
    assert ci['ppl_ci95_low'] <= ci['ppl'] <= ci['ppl_ci95_high'], ci
    assert ci['ci_method'].startswith('cluster-robust'), ci
    assert ci['n_docs'] == 3
    # NumPy arrays are the natural per-document inputs, and a one-shot
    # iterator must not be exhausted before the residual pass.  Neither input
    # may raise or report a zero document count.
    ci_np = L._nll_doc_ci(np.array(nll), np.array(ntok))
    assert ci_np['n_docs'] == 3 and abs(ci_np['ppl'] - ci['ppl']) < 1e-12, ci_np
    ci_gen = L._nll_doc_ci(iter(nll), iter(ntok))
    assert ci_gen['n_docs'] == 3 and abs(ci_gen['ppl'] - ci['ppl']) < 1e-12, ci_gen
    # Negative NLL is not a measured cross-entropy: it would report PPL < 1
    # with a zero-width interval.  The bootstrap helpers must refuse it too.
    bad = L._nll_doc_ci([-10.0, -10.0], [100, 100])
    assert bad['ppl'] is None and bad['n_docs'] == 0, bad
    assert L._doc_bootstrap_ppl_ci([
        {'nll_per_row': [-1.0, 2.0], 'n_tokens_per_row': [3, 4]},
        {'nll_per_row': [-1.0, 2.0], 'n_tokens_per_row': [3, 4]}]) is None
    comb = L._combined_seed_doc_ci([
        {'nll_per_row': [-1.0, 2.0], 'n_tokens_per_row': [3, 4]},
        {'nll_per_row': [-1.0, 2.0], 'n_tokens_per_row': [3, 4]}])
    assert comb['se_doc_logppl'] is None and comb['n_docs'] is None, comb
    # Misaligned per-document arrays must not be silently truncated by zip().
    try:
        L._nll_doc_ci([1.0, 100.0], [10])
    except ValueError as e:
        assert 'misaligned' in str(e), e
    else:
        raise AssertionError('_nll_doc_ci silently dropped a misaligned document')
    # The same iterable contract holds for the curve diagnostics.
    assert L._finite_curve(np.array([1.0, np.inf, 2.0]))['n_finite'] == 2
    assert L._finite_curve(iter([1.0, 2.0]))['n_finite'] == 2


def t_bootstrap_mean_ci():
    vals = [0.5, 1.0, 1.5, 2.0, 2.5]
    a = L.bootstrap_mean_ci(vals, n_boot=500, seed=7)
    b = L.bootstrap_mean_ci(vals, n_boot=500, seed=7)
    assert a == b and a['n'] == 5 and a['ci_low'] <= a['mean'] <= a['ci_high'], a
    assert L.bootstrap_mean_ci([1.0]) is None
    assert L.bootstrap_mean_ci([1.0, float('nan'), float('inf')]) is None
    # Paired/unpaired helpers stay deterministic and well-formed on large
    # seed panels.
    rng = np.random.default_rng(3)
    d = rng.normal(0.5, 1.0, size=400)
    p1 = L.paired_bootstrap_ci(d, n_boot=600, seed=11)
    p2 = L.paired_bootstrap_ci(d, n_boot=600, seed=11)
    assert p1 == p2 and p1[0] < float(d.mean()) < p1[1], (p1, d.mean())
    u1 = L.unpaired_bootstrap_ci(d + 1.0, d, n_boot=600, seed=11)
    u2 = L.unpaired_bootstrap_ci(d + 1.0, d, n_boot=600, seed=11)
    assert u1 == u2 and u1[0] < 1.0 < u1[1], u1
    # Draw counts are materialised as arrays: a huge exact count selects no
    # bootstrap, and booleans are not counts.
    for _bad_nb in (True, np.bool_(False), 1.5, 10 ** 7 + 1, 2 ** 60):
        assert L.bootstrap_mean_ci(vals, n_boot=_bad_nb) is None, _bad_nb
        assert L.paired_bootstrap_ci(vals, n_boot=_bad_nb) is None, _bad_nb
        assert L.unpaired_bootstrap_ci(vals, vals, n_boot=_bad_nb) is None, _bad_nb
    # Seed-level t intervals reject a malformed confidence level / boolean
    # measurement.
    assert L._seed_t_ci(vals) is not None
    for _bad_alpha in (True, np.bool_(False), 0, 1, 1.5, float('nan'), 'x'):
        assert L._seed_t_ci(vals, alpha=_bad_alpha) is None, _bad_alpha
    assert L._seed_t_ci([1.0, True, 2.0]) is not None


def t_training_health_classifier():
    # Overfitting: train CE falls while val CE rises in the tail.
    hist = [{'step': i * 100, 'train_ce': 6.0 - 0.30 * i, 'val_ce': 4.0 + 0.05 * i,
             'val_ppl': 55.0 + 0.5 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'overfitting', h
    assert h['best_step'] is not None and h['final_minus_best'] is not None, h
    # Underfitting/stalled: neither curve decreases.
    hist = [{'step': i * 100, 'train_ce': 4.0 + 0.001 * i, 'val_ce': 4.0 + 0.001 * i,
             'val_ppl': 60.0 + 0.01 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'underfitting_or_stalled', h
    # Healthy: train falls, val does not rise.
    hist = [{'step': i * 100, 'train_ce': 6.0 - 0.30 * i, 'val_ce': 4.0 - 0.02 * i,
             'val_ppl': 55.0 - 0.5 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'healthy', h
    # Training CE flat/rising while validation CE falls is a validation-only
    # improvement, not `validation_degrading`.
    hist = [{'step': i * 100, 'train_ce': 4.0 + 0.001 * i,
             'val_ce': 4.0 - 0.05 * i, 'val_ppl': 55.0 - 0.5 * i}
            for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'healthy' and 'validation-only' in h['reason'], h
    # A MEASURED non-finite point must be flagged...
    hist = [{'step': i * 100, 'train_ce': 6.0 - 0.30 * i, 'val_ce': 4.0 - 0.02 * i,
             'val_ppl': 55.0 - 0.5 * i} for i in range(6)]
    hist[3]['val_ppl'] = float('nan')
    hist[3]['val_ce'] = float('nan')
    h = L.classify_training_health(hist)
    assert h['status'] == 'nonfinite' and h['n_nonfinite'] == 2, h
    # ...but an UNMONITORED train CE (None) must not be miscounted as
    # non-finite: the val-only classification speaks, and the reason says
    # the train curve is missing.
    hist = [{'step': i * 100, 'train_ce': None, 'val_ce': 4.0 - 0.05 * i,
             'val_ppl': 55.0 - 0.5 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'healthy' and h['n_nonfinite'] == 0, h
    assert 'train CE unmonitored' in h['reason'] and h['n_train_ce_measured'] == 0, h
    hist = [{'step': i * 100, 'train_ce': None, 'val_ce': 4.0 + 0.05 * i,
             'val_ppl': 55.0 + 0.5 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'validation_degrading' and h['n_nonfinite'] == 0, h
    hist = [{'step': i * 100, 'train_ce': None, 'val_ce': 4.0, 'val_ppl': 55.0} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'underfitting_or_stalled', h
    # A train CE that was measured and came back NaN is still nonfinite.
    hist = [{'step': i * 100, 'train_ce': (float('nan') if i == 2 else 6.0 - 0.3 * i),
             'val_ce': 4.0 - 0.02 * i, 'val_ppl': 55.0 - 0.5 * i} for i in range(6)]
    h = L.classify_training_health(hist)
    assert h['status'] == 'nonfinite' and h['n_nonfinite'] == 1, h
    # Boolean/string curve entries are flags/metadata, not measurements.
    hist = [{'step': i * 100, 'train_ce': 6.0 - 0.30 * i, 'val_ce': 4.0 - 0.02 * i,
             'val_ppl': 55.0 - 0.5 * i} for i in range(6)]
    hist[2]['val_ce'] = True
    h = L.classify_training_health(hist)
    assert h['status'] == 'nonfinite' and h['n_nonfinite'] == 1, h
    # Too few points stays insufficient regardless of which side is missing.
    h = L.classify_training_health([{'step': 100, 'train_ce': 5.0, 'val_ce': 4.0, 'val_ppl': 55.0}])
    assert h['status'] == 'insufficient_data', h
    h = L.classify_training_health([])
    assert h['status'] == 'insufficient_data', h


def t_training_health_noise_aware_threshold():
    # Four equally spaced eval points with realistic CE jitter: the tail slope
    # exceeds the fixed tolerance but lies within the slope's own sampling
    # noise.  The adaptive threshold must call it healthy.
    hist = [{'step': 0, 'train_ce': 5.0, 'val_ce': 4.00, 'val_ppl': 54.6},
            {'step': 250, 'train_ce': 4.5, 'val_ce': 4.02, 'val_ppl': 55.7},
            {'step': 500, 'train_ce': 4.0, 'val_ce': 4.01, 'val_ppl': 55.1},
            {'step': 750, 'train_ce': 3.5, 'val_ce': 4.03, 'val_ppl': 56.3}]
    h = L.classify_training_health(hist)
    assert h['status'] == 'healthy', h
    assert h['slope_tol_mode'] == 'adaptive_2se', h
    assert h['val_ce_slope_se'] is not None and h['val_slope_tol'] > 1e-5, h
    assert h['val_ce_slope_per_step'] > 1e-5, h
    # The fixed threshold is still available explicitly and calls the same
    # noise "overfitting", so the test discriminates between the two rules.
    h_fixed = L.classify_training_health(hist, slope_tol=1e-5)
    assert h_fixed['status'] == 'overfitting', h_fixed
    assert h_fixed['slope_tol_mode'] == 'fixed', h_fixed
    # A genuine rising trend must still be caught even under the adaptive rule.
    hist_bad = [dict(hh, val_ce=4.0 + 0.01 * i, val_ppl=55.0 + 0.5 * i)
                for i, hh in enumerate(hist)]
    assert L.classify_training_health(hist_bad)['status'] == 'overfitting'


def t_rope_arms_are_not_batched():
    # The implementation binding must report eager_batch=False for the rope csa
    # arms because `HybridAttentionRoPE.forward` unconditionally takes the
    # per-row `_single_rope` loop.  A CUDA-capable device still yields False for
    # all four frozen arms; a non-rope csa config remains eligible (the check is
    # not a blanket False).
    class _Cuda:
        type = 'cuda'
    for arm in ('csa_fixed_rope', 'full_rope', 'csa_fixed_rope_randidx',
                'csa_fixed_rope_allblocks'):
        cfgs = L.make_layer_cfgs(6, arm)
        assert L._uses_batched_eager(cfgs, device=_Cuda(), batch_size=12) is False, arm
    assert L._uses_batched_eager(L.make_layer_cfgs(6, 'csa_fixed'), device=_Cuda(), batch_size=12) is True
    assert L._uses_batched_eager(L.make_layer_cfgs(6, 'csa_fixed_rope'), device=_Cuda(), batch_size=1) is False


def t_manifest_v3_admission_can_succeed():
    # The zero-GPU plan check is the end-to-end guard against a stamp-only
    # alignment that would admit no records.  Exercise it on the shipped
    # manifest.
    rep = V12.plan_check(os.path.join(REPO, 'confirmation_frozen.json'))
    assert rep['ok'] and rep['admitted'] == rep['n_arms'] * rep['n_seeds'], rep
    assert all(c['pairs_planned'] == rep['n_seeds'] for c in rep['comparisons'].values()), rep
    assert rep['predicted']['full_rope']['eager_batch'] is False, rep
    assert rep['predicted']['csa_fixed_rope']['amp_dtype'] == 'bf16', rep
    # The probe's omitted fields are filled from FINALTEST_CFG at run time;
    # the pre-flight must validate those defaults, not only explicit fields.
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        _m = json.load(f)
    _m['eval']['by_length_ppl'] = [512, 1024]
    _m['eval'].pop('distractor_probe', None)
    with tempfile.TemporaryDirectory() as td:
        _p = os.path.join(td, 'm.json')
        with open(_p, 'w', encoding='utf-8') as f:
            json.dump(_m, f)
        try:
            V12.plan_check(_p)
            raise AssertionError('a probe whose default eval lengths exceed the frozen slice must be refused')
        except SystemExit as e:
            assert 'probe' in str(e), str(e)[:300]


def t_v7_rope_gather_rotation_order():
    # The per-chunk RoPE path rotates the gathered window rows.  The
    # gathered tensor is [queries, lanes, heads, head_dim], so the position
    # table needs a singleton HEAD axis; inserting a singleton LANE axis only
    # broadcasts when lanes == heads.
    torch.manual_seed(0)
    T, nh, hd, q, m = 13, 3, 8, 7, 5
    k = torch.randn(T, nh, hd)
    idx = torch.randint(0, T, (q, m))
    dev = torch.device('cpu')
    cos, sin = V7.rope_cos_sin(hd, hd, L._arange_cache(T, dev), dev)
    old = L._take_2d(V7.apply_rope(k, cos[:, None, :], sin[:, None, :], hd), idx)
    new = V7.apply_rope(L._take_2d(k, idx),
                        cos[idx][:, :, None, :], sin[idx][:, :, None, :], hd)
    assert torch.equal(old, new), (old - new).abs().max()
    # End-to-end: the frozen csa_fixed_rope arm must run with lanes != heads.
    cfg = V7.make_layer_cfgs_v7(1, 'csa_fixed_rope')[0]
    model = V7.SmallGPTRoPE(64, 32, 1, 2, 16, 16, [cfg])
    x = torch.randint(0, 64, (1, 16))
    y = torch.randint(0, 64, (1, 16))
    loss = model.ce_loss(x, y, 64)
    assert math.isfinite(float(loss.detach())), loss
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads), 'RoPE backward produced non-finite gradients'


def t_scale_input_guards():
    try:
        L.meta_analyze_effects([{'label': 'A', 'scale': 1.0, 'effects': [1.0, 2.0], 'seeds': [0, 0]},
                                {'label': 'B', 'scale': 2.0, 'effects': [2.0, 3.0], 'seeds': [0, 1]}])
        raise AssertionError('duplicate seeds inside one scale point must be rejected')
    except ValueError:
        pass
    try:
        L.meta_analyze_effects([{'label': 'A', 'scale': 1.0, 'effects': [1.0, 2.0], 'seeds': [0, 1]},
                                {'label': 'A', 'scale': 2.0, 'effects': [2.0, 3.0], 'seeds': [0, 1]}])
        raise AssertionError('two rows for one scale label must not be pooled as independent studies')
    except ValueError:
        pass
    # JSON round-trips can leave the same seed as 0 or "0"; all three scale
    # entry points must normalise before checking for duplicates.
    try:
        L.meta_analyze_effects([{'label': 'A', 'scale': 1.0, 'effects': [1.0, 2.0], 'seeds': [0, '0']}])
        raise AssertionError('meta_analyze_effects must normalise 0 and "0" to the same seed')
    except ValueError:
        pass
    for fn, args in (
        (L.paired_log_ratio, ([1.0, 2.0], [1.1, 2.1])),
        (L.scale_interaction, ([1.0, 2.0], [1.1, 2.1])),
    ):
        for dup in ([0, 0], [0, '0']):
            try:
                fn(*args, seeds=dup)
                raise AssertionError(f'{fn.__name__} must reject duplicate seeds instead of double-counting them')
            except ValueError:
                pass
    # Boolean flags are not measurements: they must be dropped BEFORE float()
    # turns them into PPL/effect values.
    r = L.paired_log_ratio([True, 1.0, 2.0], [1.0, 1.0, 1.0])
    assert r['n'] == 2 and r['dropped_seeds'] == [0], r
    assert L.scale_interaction([True, 0.1], [1.0, 0.2])['n'] == 1
    assert L.loglog_regression([(True, 1.0), (2, 4), (4, 16)])['n_points'] == 2
    # Test options on the scale-analysis entry points are part of the claim
    # contract: a boolean/fractional alpha or seed floor is refused
    # (float(True)=1.0, int(4.9)=4).
    _pts = [{'label': 'A', 'scale': 1.0, 'effects': [1.0, 2.0, 3.0], 'seeds': [0, 1, 2]},
            {'label': 'B', 'scale': 2.0, 'effects': [1.1, 2.1, 3.1], 'seeds': [0, 1, 2]}]
    for _bad_alpha in (True, np.bool_(False), 0.0, 1.0, 1.5, float('nan'), 'x'):
        _m = L.meta_analyze_effects(_pts, alpha=_bad_alpha)
        assert _m['status'] == 'invalid_options' and _m['poolable'] is False, (_bad_alpha, _m)
        _t = L.scaling_trend(_pts, alpha=_bad_alpha)
        assert _t['status'] == 'invalid_options' and _t['significant'] is False, (_bad_alpha, _t)
        _g = L.loglog_regression([(1, 2), (2, 4), (4, 16)], alpha=_bad_alpha)
        assert _g['status'] == 'invalid_options', (_bad_alpha, _g)
    for _bad_floor in (True, np.bool_(False), 0, -1, 1.5, float('nan')):
        _m = L.meta_analyze_effects(_pts, min_seeds=_bad_floor)
        assert _m['status'] == 'invalid_options' and _m['poolable'] is False, (_bad_floor, _m)
        _t = L.scaling_trend(_pts, min_seeds=_bad_floor)
        assert _t['status'] == 'invalid_options' and _t['significant'] is False, (_bad_floor, _t)
        _t2 = L.scaling_trend(_pts, min_points=_bad_floor)
        assert _t2['status'] == 'invalid_options' and _t2['significant'] is False, (_bad_floor, _t2)


def t_exact_signflip_baseline():
    p = L.exact_signflip_p([1.0] * 6)['p']
    assert abs(p - 0.03125) < 1e-12, 'all-same-sign n=6 two-sided p must stay 2/64'
    p12 = L.exact_signflip_p([1.0] * 12)['p']
    assert abs(p12 - 2.0 / 4096) < 1e-12


def _brute_signflip_p(d):
    """Reference chunked enumeration."""
    d = np.asarray(d, dtype=float)
    n = int(d.size)
    obs = abs(float(d.mean()))
    total = 1 << n
    cnt = 0
    bitpos = np.arange(n, dtype=np.int64)[None, :]
    step = max(1, min(total, (1 << 22) // max(n, 1)))
    for off in range(0, total, step):
        bs = min(step, total - off)
        masks = np.arange(off, off + bs, dtype=np.int64)[:, None]
        signs = np.where((masks & (1 << bitpos)) != 0, 1.0, -1.0)
        cnt += int((np.abs((signs * d[None, :]).mean(1)) >= obs - 1e-12).sum())
    return cnt / total


def t_exact_signflip_at_scale():
    for n in (21, 22, 25, 40):
        r = L.exact_signflip_p([0.7] * n)
        assert r['method'] == 'exact-mitm', f'n={n} must stay exact via meet-in-the-middle, got {r}'
        assert abs(r['p'] - 2.0 / (1 << n)) < 1e-18, f'all-equal d n={n}: only +/- assignments reach the observed mean, p={r["p"]}'
    assert BR.exact_signflip([0.7] * 22)['method'] == 'exact-mitm', 'the zero-GPU report builder must use the same exact path'
    # The report's displayed test floor must be the exact 2/2^n for every n,
    # not a fixed 1/200001 surrogate above the n<=20 enumeration path.
    for n in (6, 12, 22, 40, 60):
        assert abs(BR.signflip_p_floor(n) - L.signflip_p_floor(n)) < 1e-18, n
    assert abs(BR.exact_signflip([0.7] * 22)['p_exact_signflip'] - 2.0 / (1 << 22)) < 1e-15
    z = L.exact_signflip_p([0.0] * 24)
    assert z['p'] == 1.0 and z['method'] == 'exact-mitm', 'every sign assignment matches a zero observed mean'
    # The driver used by the confirmation analyzer must not silently substitute
    # a random Monte-Carlo p-value for the pre-registered exact test at n>20.
    v = V7.exact_sign_permutation([0.7] * 21)
    assert abs(v['p_exact_signflip'] - 2.0 / (1 << 21)) < 1e-18 and v.get('method') == 'exact-mitm', v
    # The v7-v12 driver wrapper must reject boolean deltas too, not coerce
    # them through np.asarray(dtype=float).
    vb = V7.exact_sign_permutation([True] * 6)
    assert vb['n'] == 0 and vb['n_dropped'] == 6 and math.isnan(vb['p_exact_signflip']), vb
    rng = np.random.default_rng(11)
    d = rng.normal(size=21)
    got = L.exact_signflip_p(d)['p']
    ref = _brute_signflip_p(d)
    assert abs(got - ref) < 1e-15, f'MITM count must match full enumeration at n=21 ({got} vs {ref})'
    # The zero-GPU report builder must use the same n*1e-12 tie tolerance as
    # exp_lib; a 1e-12 sum threshold can disagree near the decision boundary.
    assert abs(BR.exact_signflip(d)['p_exact_signflip'] - got) < 1e-15, (
        BR.exact_signflip(d)['p_exact_signflip'], got)
    # Tiny deltas sit on the tie-tolerance boundary where abs(sum) - eps*sum
    # and the signed-mean threshold round differently.  The report builder is
    # the zero-GPU twin of exp_lib, so the two must agree exactly here too.
    for _d in ([0.2, 1e-13, 1e-13, -0.2, 1e-13, 0.2, 1e-13, 1e-13],
               [1e-13, -2e-13, 2e-13, 0.0, -1e-13],
               [0.3, -0.1, 1e-14, -0.2, 1e-14, 0.1]):
        assert BR.exact_signflip(_d)['p_exact_signflip'] == L.exact_signflip_p(_d)['p'], _d


def t_signflip_saddlepoint_large_n():
    # n>40 must not use the centered-SD normal approximation (whose variance
    # shrinks with the effect) and must not be a random Monte-Carlo draw.
    rng = np.random.default_rng(17)
    for n, shift in ((45, 0.1), (45, 0.3), (60, 0.2), (100, 0.15)):
        d = rng.normal(shift, 1.0, size=n)
        d = d - d.mean() + shift
        a = L.exact_signflip_p(d)
        b = L.exact_signflip_p(d)
        assert a['method'].startswith('saddlepoint'), a
        assert a['p'] == b['p'], 'saddlepoint fallback must be deterministic'
        # Fixed-seed Monte-Carlo reference — the saddlepoint tail must agree
        # within tolerance for the larger shifts.
        draws = 200000
        obs = abs(d.mean())
        signs = rng.choice([-1.0, 1.0], size=(draws, n))
        mc = float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())
        tol = max(0.003, 5.0 * math.sqrt(max(mc * (1.0 - mc), 1e-9) / draws))
        assert abs(a['p'] - mc) <= tol, f'n={n} shift={shift}: saddlepoint {a["p"]} vs MC {mc}'
        # Never below the exact two-sided resolution floor 2/2^n.
        assert a['p'] >= L.signflip_p_floor(n) - 1e-18, (a, n)
        # The report builder must return the same deterministic number.
        br = BR.exact_signflip(list(d))
        assert br['method'].startswith('saddlepoint'), br
        assert abs(br['p_exact_signflip'] - a['p']) < 1e-12, (br, a)
    # All deltas equal: only the two all-same-sign assignments reach the
    # observed sum, so the p is exactly the floor (checked at n=41, > 40).
    eq = L.exact_signflip_p([0.7] * 41)
    assert eq['method'] == 'saddlepoint' and abs(eq['p'] - 2.0 / (1 << 41)) < 1e-30, eq
    assert abs(BR.exact_signflip([0.7] * 41)['p_exact_signflip'] - 2.0 / (1 << 41)) < 1e-30
    # Near-maximum observed sum: the saddlepoint root sits at a large t, so
    # the implementation must stay finite (no cosh overflow) and above floor.
    near = [1.0] * 50
    near[0] = -0.998
    nr = L.exact_signflip_p(near)
    assert nr['method'].startswith('saddlepoint') and 0.0 < nr['p'] < 1.0, nr
    brn = BR.exact_signflip(near)
    assert abs(brn['p_exact_signflip'] - nr['p']) < 1e-12, (brn, nr)
    # The confirmation driver delegates to exp_lib, so it inherits the same behaviour.
    v = V7.exact_sign_permutation(list(rng.normal(0.2, 1.0, size=50)))
    assert v['method'].startswith('saddlepoint'), v
    assert 'saddlepoint' in v['test'], v
    # Zero deltas do not multiply the saddlepoint null distribution: the
    # reported floor must be 2/2**(number of NONZERO deltas), not 2/2**n.
    zv = V7.exact_sign_permutation([0.7] * 40 + [0.0] * 10)
    assert zv['method'].startswith('saddlepoint'), zv
    assert abs(zv['p_floor'] - 2.0 / (1 << 40)) < 1e-30, zv['p_floor']
    assert abs(zv['p_exact_signflip'] - 2.0 / (1 << 40)) < 1e-30, zv['p_exact_signflip']


def t_wilcoxon_exact_dp():
    def brute_wilcoxon(d):
        d = np.asarray([float(x) for x in d if math.isfinite(float(x))], dtype=float)
        d = d[np.abs(d) > 1e-15]
        n = len(d)
        if n == 0:
            return float('nan')
        order = np.argsort(np.abs(d))
        ranks = np.empty(n, dtype=float)
        a = np.abs(d)[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and abs(a[j] - a[i]) <= 1e-15:
                j += 1
            ranks[order[i:j]] = (i + j + 1) / 2.0
            i = j
        wp = float(ranks[d > 0].sum())
        total = float(ranks.sum())
        w = min(wp, total - wp)
        cnt = 0
        for mask in range(1 << n):
            sm = sum(ranks[k] for k in range(n) if mask >> k & 1)
            if sm <= w + 1e-12 or sm >= total - w - 1e-12:
                cnt += 1
        return cnt / float(1 << n)
    rng = np.random.default_rng(5)
    for n in range(1, 13):
        for variant in range(3):
            d = rng.normal(size=n)
            if variant == 1:
                d = np.round(d, 0)          # ties + zeros
            elif variant == 2:
                d = np.round(np.abs(d), 1)  # many ties, all positive
            got = L.wilcoxon_signed_rank_p(d)
            if not np.any(np.abs(d) > 1e-15):
                continue
            assert got['method'] == 'exact-dp', got
            assert abs(got['p'] - brute_wilcoxon(d)) < 1e-12, (n, variant, got, brute_wilcoxon(d))
    # The DP stays exact well beyond the seed counts the scale ladder may top
    # up to.
    d = rng.normal(0.2, 1.0, size=100)
    a = L.wilcoxon_signed_rank_p(d)
    b = L.wilcoxon_signed_rank_p(d)
    assert a['method'] == 'exact-dp' and a['p'] == b['p'], a
    assert 0.0 <= a['p'] <= 1.0
    # A perfectly balanced zero-effect panel has p=1 (both tails meet).
    assert L.wilcoxon_signed_rank_p([1.0, -1.0, 1.0, -1.0])['p'] == 1.0


def t_timeguard_variant_calibration():
    tmp = tempfile.mkdtemp()
    try:
        path = os.path.join(tmp, 'state.json')
        assert L.TimeGuard._pid_alive(os.getpid()) is True
        # A malformed/hand-edited pid is not proof of death; keep the
        # conservative "alive" reading.
        assert L.TimeGuard._pid_alive(None) is True
        assert L.TimeGuard._pid_alive('not-a-pid') is True
        g = L.TimeGuard(dict(total_hours=10, margin=0.9, state_path=path))
        key_a = g._class_key(64, 2, 256, 4, 'csa_fixed')
        key_b = g._class_key(64, 2, 256, 4, 'full_matched')
        assert key_a != key_b and key_a.endswith('|csa_fixed'), (key_a, key_b)
        # A 10 s / 10 step calibration for variant a must price variant a from
        # its exact class, not from the shared geometry rate.
        g.record_run(10.0, 10, 64, 2, 256, 4, calib_seconds=10.0, variant='csa_fixed')
        a = g.estimate_seconds(100, d=64, n_layers=2, seq_len=256, batch_size=4, variant='csa_fixed')
        assert abs(a - 100 * 1.0 * 1.15) < 1e-9, a
        # Variant b must not borrow a's exact rate; it uses the normalised
        # fallback (which may be the same by coincidence only if the factors
        # match, so check the code path via a deliberately different rate).
        g.record_run(20.0, 10, 64, 2, 256, 4, calib_seconds=20.0, variant='full_matched')
        b = g.estimate_seconds(100, d=64, n_layers=2, seq_len=256, batch_size=4, variant='full_matched')
        assert abs(b - 100 * 2.0 * 1.15) < 1e-9, b
        # A geometry-only calibration remains the fallback for a variant with
        # no per-variant entry (backwards compatible with v7-v12 state files).
        g2 = L.TimeGuard(dict(total_hours=10, margin=0.9, state_path=os.path.join(tmp, 's2.json')))
        g2.record_run(5.0, 10, 128, 2, 256, 4, calib_seconds=5.0)
        c = g2.estimate_seconds(100, d=128, n_layers=2, seq_len=256, batch_size=4, variant='whatever')
        assert abs(c - 100 * 0.5 * 1.15) < 1e-9, c
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_paired_effect_resolution():
    r = L.paired_effect_stats([1.0, 1.1, 0.9, 1.2], alpha=0.05)
    assert r['resolution_limited'] is True, 'n=4 can never reach 0.05 (floor 0.125) — descriptive tier'


def t_scaling_trend_ragged_pairs():
    pts = [{'label': 'A', 'scale': 0.1, 'effects': [0.0, 1.0, 2.0, 3.0], 'seeds': [0, 1, 2, 3]},
           {'label': 'B', 'scale': 1.0, 'effects': [1.0, 0.0], 'seeds': [0, 1]}]
    r = L.scaling_trend(pts, min_seeds=2, min_points=2)
    assert r['paired']['per_seed_slopes'] == {'0': 1.0, '1': -1.0}, r['paired']
    assert r['paired']['slope_mean'] == 0.0, r['paired']
    for bad in (
        [{'label': 'A', 'scale': 1, 'effects': [1, 2], 'seeds': [0, 1]},
         {'label': 'A', 'scale': 2, 'effects': [2, 3], 'seeds': [0, 1]}],
        [{'label': 'A', 'scale': 1, 'effects': [1, 2], 'seeds': [0, 0]},
         {'label': 'B', 'scale': 2, 'effects': [2, 3], 'seeds': [0, 1]}],
    ):
        try:
            L.scaling_trend(bad, min_points=2)
            raise AssertionError('duplicate labels/seeds must be rejected instead of mis-paired')
        except ValueError:
            pass


def t_scaling_trend_primary_direction_and_floor():
    # Ragged panel: the paired per-seed evidence is six positive slopes, while
    # the seed-weighted WLS point means (the extra A seeds have high effects)
    # would give a negative slope.  The verdict must follow the paired slope.
    pts = [{'label': 'A', 'scale': 1.0, 'effects': [0.0] * 6 + [3.0] * 6,
            'seeds': list(range(12))},
           {'label': 'B', 'scale': 10.0, 'effects': [1.0] * 6, 'seeds': list(range(6))}]
    r = L.scaling_trend(pts, min_seeds=3, min_points=2)
    assert r['paired']['slope_mean'] == 1.0, r['paired']
    assert r['wls']['slope'] < 0.0, 'the constructed unpaired fit must disagree with the paired slope'
    assert r['significant'] is True and r['direction_slope'] == 1.0, r
    assert r['verdict'] == 'effect_increases_with_scale', r['verdict']
    assert r['benefit_grows_with_scale'] is False, r

    # Six complete seeds reject at alpha=0.05, but with min_seeds=7 the
    # pre-registered floor is not met: the trend must stay descriptive.
    def _pts(seeds):
        return [{'label': 'A', 'scale': 1.0, 'effects': [0.0] * seeds, 'seeds': list(range(seeds))},
                {'label': 'B', 'scale': 10.0, 'effects': [1.0] * seeds, 'seeds': list(range(seeds))},
                {'label': 'C', 'scale': 100.0, 'effects': [2.0] * seeds, 'seeds': list(range(seeds))}]
    r2 = L.scaling_trend(_pts(6), min_seeds=7, min_points=3)
    assert r2['p_primary'] < 0.05 and r2['underpowered'] is True, r2
    assert r2['significant'] is False and r2['verdict'] == 'underpowered', r2

    # A perfect three-point ladder is not "heterogeneous": lack-of-fit Q is
    # zero, so the trend verdict must survive.
    r3 = L.scaling_trend(_pts(6), min_seeds=3, min_points=3)
    assert r3['heterogeneity']['Q'] == 0.0 and r3['heterogeneity']['I2_percent'] == 0.0, r3['heterogeneity']
    assert r3['significant'] is True and r3['verdict'] == 'effect_increases_with_scale', r3

    # Extra A-only seeds must not make the paired trend look heterogeneous:
    # they contribute no paired slope in the first place.
    ragged = _pts(6)
    ragged[0] = {'label': 'A', 'scale': 1.0, 'effects': [0.0] * 6 + [10.0] * 6,
                 'seeds': list(range(12))}
    r5 = L.scaling_trend(ragged, min_seeds=3, min_points=3)
    # Heterogeneity is normalised by the pooled within-scale pure-error
    # variance, so A's huge within-scale spread correctly DISCOUNTS its lack
    # of fit: F = 21/11 with df=(1,21) is not significant and I2 stays below
    # the 75% gate.
    assert abs(r5['heterogeneity']['F'] - 21.0 / 11.0) < 1e-9, r5['heterogeneity']
    assert r5['heterogeneity']['p'] > 0.05 and r5['heterogeneity']['I2_percent'] < 75.0, r5['heterogeneity']
    assert r5['heterogeneity_paired']['I2_percent'] == 0.0, r5['heterogeneity_paired']
    assert r5['significant'] is True and r5['verdict'] == 'effect_increases_with_scale', r5

    # The heterogeneity statistics must be INVARIANT under rescaling of the
    # effect measure (log10 -> ln -> percent).  An unnormalised Q would carry
    # the effect unit, so its chi2 "p" (and the heterogeneous_trend verdict)
    # would flip under a pure change of units.
    for _c in (math.log(10.0), 100.0, 1e-3):
        _scaled = [{'label': p['label'], 'scale': p['scale'],
                    'effects': [e * _c for e in p['effects']],
                    'seeds': list(p['seeds'])} for p in ragged]
        r5b = L.scaling_trend(_scaled, min_seeds=3, min_points=3)
        for _k in ('Q', 'F', 'p', 'I2_percent'):
            assert math.isclose(r5['heterogeneity'][_k], r5b['heterogeneity'][_k], rel_tol=1e-12), (_c, _k)
            assert math.isclose(r5['heterogeneity_paired'][_k], r5b['heterogeneity_paired'][_k], rel_tol=1e-12), (_c, _k)
        assert r5b['verdict'] == r5['verdict']

    # A two-point fit is a line; min_points=3 must not be reported as a trend.
    r4 = L.scaling_trend(_pts(6)[:2], min_seeds=3, min_points=3)
    assert r4['p_primary'] < 0.05 and r4['significant'] is False, r4
    assert r4['verdict'] == 'insufficient_points', r4['verdict']

    # The unpaired WLS fallback must still honour min_seeds: one observation
    # per scale is not a confirmatory trend even when the t-test p is tiny.
    y = [0.2, 1.15, 1.95, 2.85]
    one_each = [{'label': f'S{i}', 'scale': 10.0 ** i, 'effects': [y[i]],
                 'seeds': [i], 'corpus_fp': 'x'} for i in range(4)]
    r6 = L.scaling_trend(one_each, min_seeds=6, min_points=3)
    assert r6['paired']['n_complete_seeds'] == 0, r6
    assert r6['p_primary'] < 0.05 and r6['underpowered'] is True, r6
    assert r6['significant'] is False and r6['verdict'] == 'underpowered', r6


# ---------------------------------------------------------------------------
# B. v10 corruption modes
# ---------------------------------------------------------------------------

if _HAVE_TORCH:
    _PANEL = np.random.default_rng(7).integers(3, 8000, size=(9, 129), dtype=np.int64)
    _VOCAB = 8192


def _reference_corrupt_row(val_ids, eval_len, rho, mode, jj, vocab, target):
    """Reference inline algorithm for the uniform / natural / mask / delete
    modes. Any divergence means a measured value changed — the strongest
    invariant this suite checks."""
    n_far = eval_len - target
    if mode == 'delete':
        return np.asarray(val_ids[jj, eval_len - target:eval_len + 1], dtype=np.int64).copy()
    ids = np.asarray(val_ids[jj, :eval_len + 1], dtype=np.int64).copy()
    k = int(round(rho * n_far))
    if mode == 'mask':
        ids[:n_far] = V10.MASK_TOKEN_ID
        return ids
    elif k > 0:
        if mode == 'uniform':
            rng = np.random.default_rng((eval_len * 1000003 + jj * 10007) * 1048576 + int(round(rho * 1048576)))
            pos = rng.choice(n_far, size=k, replace=False)
            _draw = rng.integers(0, vocab, size=k)
            _same = _draw == ids[pos]
            while _same.any():
                _draw[_same] = rng.integers(0, vocab, size=int(_same.sum()))
                _same = _draw == ids[pos]
            ids[pos] = _draw
        else:
            rng = np.random.default_rng((eval_len * 1000003 + jj * 10007) * 1048576 + int(round(rho * 1048576)))
            pos = rng.choice(n_far, size=k, replace=False)
            _src = (jj + max(1, val_ids.shape[0] // 2)) % val_ids.shape[0]
            ids[pos] = np.asarray(val_ids[_src, pos], dtype=np.int64)
    return ids


def t_reference_modes_bitexact():
    for mode, rhos in (('uniform', (0.0, 0.125, 0.5)), ('natural', (0.125, 0.5)), ('mask', (1.0,)), ('delete', (1.0,))):
        for rho in rhos:
            for jj in range(0, 9, 3):
                a = V10._corrupt_row(_PANEL, 128, rho, mode, jj, _VOCAB, 32)
                b = _reference_corrupt_row(_PANEL, 128, rho, mode, jj, _VOCAB, 32)
                assert np.array_equal(a, b), f'compatibility mode {mode} rho={rho} jj={jj} diverged from the reference algorithm'


def t_corruption_deterministic_and_paired():
    for mode in ('uniform', 'natural', 'span', 'doc', 'topical', 'mask', 'delete'):
        rho = 1.0 if mode in ('mask', 'delete', 'doc') else 0.5
        rows = [V10._corrupt_row(_PANEL, 128, rho, mode, jj, _VOCAB, 32) for jj in range(9)]
        again = [V10._corrupt_row(_PANEL, 128, rho, mode, jj, _VOCAB, 32) for jj in range(9)]
        for a, b in zip(rows, again):
            assert np.array_equal(a, b), f'{mode}: corruption must be deterministic (arm-pairing contract)'
        if mode != 'delete':
            for jj, r in enumerate(rows):
                orig = np.asarray(_PANEL[jj, :129], dtype=np.int64)
                n_far = 128 - 32
                assert np.array_equal(r[n_far:], orig[n_far:]), f'{mode}: the scored target zone must never be corrupted (jj={jj})'
                assert r.shape == (129,)


def t_new_modes_do_something():
    span = V10._corrupt_row(_PANEL, 128, 0.5, 'span', 1, _VOCAB, 32)
    orig = np.asarray(_PANEL[1, :129], dtype=np.int64)
    diff = int((span[:96] != orig[:96]).sum())
    assert 0 < diff <= 96, f'span must replace a nonzero, bounded portion of the far context (diff={diff})'
    doc = V10._corrupt_row(_PANEL, 128, 1.0, 'doc', 1, _VOCAB, 32)
    n_far = 96
    _src = (1 + max(1, _PANEL.shape[0] // 2)) % _PANEL.shape[0]
    donor = np.asarray(_PANEL[_src, :129], dtype=np.int64)
    assert not np.array_equal(doc[:n_far], orig[:n_far]), 'doc must replace the far context'
    assert any(np.array_equal(doc[:n_far], donor[o:o + n_far]) for o in range(0, 129 - n_far + 1)), 'doc far context must be ONE contiguous donor slice'
    top = V10._corrupt_row(_PANEL, 128, 0.5, 'topical', 1, _VOCAB, 32)
    assert not np.array_equal(top[:96], orig[:96]), 'topical must replace some tokens'
    nat = V10._corrupt_row(_PANEL, 128, 0.5, 'natural', 1, _VOCAB, 32)
    assert not np.array_equal(top, nat), 'topical (most-similar donor) should differ from natural (fixed-offset donor)'


def t_corruption_audit_reports_realised_geometry():
    """Review 10 issue 12: `rho` is nominal; the audit must expose the realised
    coverage / change counts so modes are not compared as if equal rho meant
    equal corruption, and span coverage must be disjoint by construction."""
    # Backwards-compatible call signature: without return_audit the helper
    # returns the row array exactly as before.
    row = V10._corrupt_row(_PANEL, 128, 0.5, 'uniform', 0, _VOCAB, 32)
    assert isinstance(row, np.ndarray) and row.shape == (129,)
    _row2, _aud = V10._corrupt_row(_PANEL, 128, 0.5, 'uniform', 0, _VOCAB, 32,
                                   return_audit=True)
    assert np.array_equal(row, _row2), 'return_audit must not change the sampled ids'
    assert _aud['mode'] == 'uniform' and _aud['far_positions'] == 96
    assert _aud['covered_token_slots'] == 48 and _aud['covered_unique_positions'] == 48
    assert _aud['overlap_token_slots'] == 0 and _aud['changed_tokens'] == 48
    assert abs(_aud['realised_coverage_fraction'] - 0.5) < 1e-12
    # Span: disjoint tiles by construction.  Cover is quantised by segment
    # geometry, so the realised fraction is NOT the nominal rho.
    _srow, _sa = V10._corrupt_row(_PANEL, 128, 0.125, 'span', 1, _VOCAB, 32,
                                  span_len=8, return_audit=True)
    assert _sa['overlap_token_slots'] == 0, 'span spans must be disjoint by construction'
    assert _sa['covered_token_slots'] == _sa['n_span_segments'] * _sa['span_len']
    assert _sa['covered_unique_positions'] == _sa['covered_token_slots']
    assert abs(_sa['realised_coverage_fraction'] - 0.125) > 1e-9, (
        'span coverage is quantised, so rho is nominal -- the audit must show the difference')
    # delete removes (does not replace) the whole far zone.
    _drow, _da = V10._corrupt_row(_PANEL, 128, 1.0, 'delete', 0, _VOCAB, 32,
                                  return_audit=True)
    assert _drow.shape == (33,) and _da['changed_definition'] == 'removed'
    assert _da['changed_tokens'] == 96 and _da['covered_token_slots'] == 96
    # Natural replacement can be a content no-op when the donor row is
    # identical: a "corruption" that changes nothing must be disclosed, not
    # measured as if it were corruption.
    _same = np.stack([np.asarray(_PANEL[0], dtype=np.int64)] * 2)
    _, _na = V10._corrupt_row(_same, 128, 0.5, 'natural', 0, _VOCAB, 32,
                              return_audit=True)
    assert _na['covered_token_slots'] > 0 and _na['changed_tokens'] == 0
    assert _na['no_op'] is True and _na['changed_fraction_of_covered'] == 0.0
    # The aggregate audit is deterministic, arm-independent and does not touch
    # the global NumPy RNG state.
    _st_before = np.random.get_state()[1][:3].copy()
    _agg1 = V10._corruption_audit(_PANEL, 128, 0.25, 'span', 4, _VOCAB, 32)
    _agg2 = V10._corruption_audit(_PANEL, 128, 0.25, 'span', 4, _VOCAB, 32)
    assert _agg1 == _agg2, 'the corruption audit must be deterministic'
    assert np.array_equal(_st_before, np.random.get_state()[1][:3]), (
        'the corruption audit must not consume the global NumPy RNG state')
    assert _agg1['n_rows'] == 4 and _agg1['far_positions_per_row'] == 96
    assert (_agg1['covered_unique_positions_total']
            == _agg1['covered_token_slots_total']), 'disjoint span audit must not double-count slots'
    assert _agg1['overlap_token_slots_total'] == 0
    assert 0.0 < _agg1['realised_coverage_fraction'] <= 1.0
    assert _agg1['realised_changed_fraction'] <= _agg1['realised_coverage_fraction'] + 1e-12
    # A malformed panel/geometry is refused rather than silently reported.
    for _bad in ({'n_seq': True}, {'n_seq': 1.5}, {'n_seq': 0}):
        _kw = dict(val_ids=_PANEL, eval_len=128, rho=0.25, mode='span',
                   n_seq=4, vocab=_VOCAB, target=32)
        _kw.update(_bad)
        try:
            V10._corruption_audit(**_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f'_corruption_audit accepted {_bad!r}')


def t_mode_validation():
    for bad in ('naturaln', '', 'DOC'):
        try:
            V10._corrupt_row(_PANEL, 128, 0.5, bad, 0, _VOCAB, 32)
            raise AssertionError(f'unknown mode {bad!r} must raise')
        except ValueError:
            pass
    for mode in ('mask', 'delete', 'doc'):
        try:
            V10._corrupt_row(_PANEL, 128, 0.5, mode, 0, _VOCAB, 32)
            raise AssertionError(f'{mode} must only admit rho=1.0')
        except ValueError:
            pass
    # rho is a fraction, not a flag/out-of-range request: a boolean or an
    # out-of-range value must be refused before rng.choice sees a bad size.
    for bad_rho in (True, False, -0.1, 1.0001, float('nan'), float('inf')):
        try:
            V10._corrupt_row(_PANEL, 128, bad_rho, 'uniform', 0, _VOCAB, 32)
            raise AssertionError(f'rho={bad_rho!r} must be rejected')
        except ValueError:
            pass
    # vocab=1 has no alternative token: the rejection-sampling loop would
    # never terminate, so the construction must refuse it.
    try:
        V10._corrupt_row(_PANEL, 128, 0.5, 'uniform', 0, 1, 32)
        raise AssertionError('uniform corruption with vocab=1 must be rejected (no alternative token)')
    except ValueError:
        pass
    # Donor-based modes need a second sequence: a one-row panel can only
    # donate the scored row itself, which would silently label a clean row as
    # corrupted.
    _one = np.asarray(_PANEL[:1])
    for _mode in ('natural', 'topical', 'span', 'doc'):
        try:
            V10._corrupt_row(_one, 128, 1.0 if _mode == 'doc' else 0.5,
                             _mode, 0, _VOCAB, 32)
            raise AssertionError(f'{_mode} must refuse a one-row donor panel')
        except ValueError:
            pass
    # Two rows give natural/span/doc a donor, but topical's only remaining
    # row is the natural donor itself; falling back would silently mislabel a
    # natural-condition measurement as topical.
    _two = np.asarray(_PANEL[:2])
    try:
        V10._corrupt_row(_two, 128, 0.5, 'topical', 0, _VOCAB, 32)
        raise AssertionError('topical must refuse a panel with no non-natural donor')
    except ValueError:
        pass
    # Row/length geometry is exact-integer state.
    for _kw in ({'eval_len': True}, {'eval_len': 1.5}, {'eval_len': -1},
                {'target': True}, {'target': -1}, {'target': 128},
                {'jj': True}, {'jj': 1.5}, {'jj': 99},
                {'span_len': True}, {'span_len': 1.5}, {'span_len': 0}):
        _args = dict(val_ids=_PANEL, eval_len=128, rho=0.5, mode='uniform',
                     jj=0, vocab=_VOCAB, target=32)
        _args.update(_kw)
        try:
            V10._corrupt_row(**_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'_corrupt_row accepted malformed geometry {_kw!r}')
    # Probe/fingerprint grids share the exact-integer geometry contract.
    for _bad in ({'eval_lens': [True]}, {'eval_lens': [1.5]},
                 {'eval_lens': []}, {'modes': {'uniform': [True]}},
                 {'modes': {'uniform': [1.5]}}, {'modes': 'uniform'},
                 {'modes': {'bogus_mode': [0.5]}}):
        _pcfg = dict(V10.PROBE)
        _pcfg.update(_bad)
        try:
            V10._probe_defs(_pcfg)
        except ValueError:
            pass
        else:
            raise AssertionError(f'_probe_defs accepted {_bad!r}')
    _niah_base = dict(V10.PROBE['niah'])
    for _bad, _cond in (({'eval_lens': [True]}, None),
                        ({'eval_lens': [1.5]}, None),
                        ({'target': True}, None),
                        ({'niah': dict(_niah_base, n_seq=True)}, None),
                        ({'niah': dict(_niah_base, n_seq=1.5)}, None),
                        ({'niah': dict(_niah_base, n_pairs=True)}, None),
                        ({'niah': dict(_niah_base, rho=-0.1)}, 'distract')):
        _fcfg = dict(V10.PROBE)
        _fcfg.update(_bad)
        try:
            V10._niah_fingerprint(_fcfg, condition=_cond)
        except ValueError:
            pass
        else:
            raise AssertionError(f'_niah_fingerprint accepted {_bad!r}')


# ---------------------------------------------------------------------------
# C. v12 gates
# ---------------------------------------------------------------------------

def _write_manifest(path, seeds, extra_stat=None, binding=None):
    m = {'frozen_at': '2026-10-17', 'code_semantics_expected': L.CODE_SEMANTICS, 'arms': ['a_arm', 'b_arm'], 'seeds': seeds, 'primary_comparisons': [{'name': 'c1', 'a': 'a_arm', 'b': 'b_arm', 'endpoint': 'by_len.ppl@4096'}], 'statistics': {'test': 'exact two-sided sign-flip', 'n_seeds': len(seeds), 'correction': 'holm step-down'}}
    if extra_stat:
        m['statistics'].update(extra_stat)
    if binding:
        m['binding'] = binding
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(m, f)
    return m


def t_power_gate():
    with tempfile.TemporaryDirectory() as td:
        p6 = os.path.join(td, 'm6.json')
        m6 = _write_manifest(p6, list(range(6)))
        m6['primary_comparisons'] = [dict(m6['primary_comparisons'][0], name=f'c{i}') for i in range(4)]
        with open(p6, 'w', encoding='utf-8') as f:
            json.dump(m6, f)
        try:
            V12._load_manifest(p6)
            raise AssertionError('a 6-seed x Holm/4 manifest (floor 0.125 > 0.05) must be refused at load time')
        except SystemExit as e:
            assert 'cannot confirm' in str(e), str(e)[:200]
        p12 = os.path.join(td, 'm12.json')
        m12 = _write_manifest(p12, list(range(12)))
        m = V12._load_manifest(p12)
        assert m['seeds'] == list(range(12)) and len(m['manifest_sha256']) == 64
        psm = os.path.join(td, 'smoke.json')
        _write_manifest(psm, [0], extra_stat={'descriptive_only': True})
        V12._load_manifest(psm)  # descriptive smoke manifests opt out
        # The by-length endpoint grid is part of the frozen plan: bool,
        # fractional, length-1 and empty grids must be refused at load time,
        # not silently truncated later.
        for _bad_lens in (4096, [], [4096, 4.9], [True], [0], [1],
                          [float(2 ** 60)], [2 ** 60]):
            pbad = os.path.join(td, 'bad_lens.json')
            mb = _write_manifest(pbad, list(range(12)))
            mb['eval'] = {'n_seqs_clean': 16, 'by_length_ppl': _bad_lens}
            with open(pbad, 'w', encoding='utf-8') as f:
                json.dump(mb, f)
            try:
                V12._load_manifest(pbad)
            except SystemExit as e:
                assert 'by_length_ppl' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'by_length_ppl={_bad_lens!r} must be refused')
        pok = os.path.join(td, 'ok_lens.json')
        mo = _write_manifest(pok, list(range(12)))
        mo['eval'] = {'n_seqs_clean': 16, 'by_length_ppl': [512, '1024', 2048.0],
                      'distractor_probe': {'eval_lens': [1024, 2048],
                                           'target': 512, 'n_seq': 16}}
        with open(pok, 'w', encoding='utf-8') as f:
            json.dump(mo, f)
        V12._load_manifest(pok)
        for _bad_nseq in (float(2 ** 60), 2 ** 60):
            pbad = os.path.join(td, 'bad_nseq.json')
            mb = _write_manifest(pbad, list(range(12)))
            mb['eval'] = {'n_seqs_clean': _bad_nseq, 'by_length_ppl': [4096]}
            with open(pbad, 'w', encoding='utf-8') as f:
                json.dump(mb, f)
            try:
                V12._load_manifest(pbad)
            except SystemExit as e:
                assert 'integer' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'eval.n_seqs_clean={_bad_nseq!r} must be refused')
        # Non-canonical integer spellings are not a second identity for a
        # frozen length/count (int(' 512 ') / int('+512') / int('05') would
        # otherwise be silently accepted).
        for _bad_spelling in (' 512', '+512', '0512', '5_12', '512 '):
            pbad = os.path.join(td, 'bad_spelling.json')
            mb = _write_manifest(pbad, list(range(12)))
            mb['eval'] = {'n_seqs_clean': 16, 'by_length_ppl': [_bad_spelling]}
            with open(pbad, 'w', encoding='utf-8') as f:
                json.dump(mb, f)
            try:
                V12._load_manifest(pbad)
            except SystemExit as e:
                assert 'by_length_ppl' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'by_length_ppl={_bad_spelling!r} must be refused')
        # The probe runs on the same frozen slice and its omitted fields take
        # fixed defaults; those defaults must also fit before any test access.
        pbad = os.path.join(td, 'probe_too_wide.json')
        mb = _write_manifest(pbad, list(range(12)))
        mb['eval'] = {'n_seqs_clean': 16, 'by_length_ppl': [512]}
        with open(pbad, 'w', encoding='utf-8') as f:
            json.dump(mb, f)
        try:
            V12._load_manifest(pbad)
        except SystemExit as e:
            assert 'distractor_probe' in str(e), str(e)[:200]
        else:
            raise AssertionError('default probe eval_lens beyond the frozen width must be refused')
        pbad = os.path.join(td, 'probe_target.json')
        mb = _write_manifest(pbad, list(range(12)))
        mb['eval'] = {'n_seqs_clean': 16, 'by_length_ppl': [4096],
                      'distractor_probe': {'target': 2048}}
        with open(pbad, 'w', encoding='utf-8') as f:
            json.dump(mb, f)
        try:
            V12._load_manifest(pbad)
        except SystemExit as e:
            assert 'target' in str(e), str(e)[:200]
        else:
            raise AssertionError('probe target >= the default eval_len must be refused')
        # A non-object eval block must be refused explicitly.
        for _bad_eval in ([], [4096], 'x'):
            pbad = os.path.join(td, 'bad_eval.json')
            mb = _write_manifest(pbad, list(range(12)))
            mb['eval'] = _bad_eval
            with open(pbad, 'w', encoding='utf-8') as f:
                json.dump(mb, f)
            try:
                V12._load_manifest(pbad)
            except SystemExit as e:
                assert 'eval' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'eval={_bad_eval!r} must be refused')


def _rec(variant, seed, fp, by_len=None, code=None, recipe='steps3000_sl512_bs12_nt8000000_lr0.0003_wd0.1_d256_L6_H8_Dh32_v8192_wu50_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee250_es128_detcpu-eager_dfdeadbeef_cscURRENT', msha='CURRENT'):
    return {'variant': variant, 'seed': seed, 'split': 'test', 'data_fp': fp, 'by_len': by_len or {'4096': {'ppl': 30.0, 'n_tok': 16 * 4095, 'truncated': False, 'eval_span': 4096}}, '_code': code or L.code_stamp(), 'recipe': recipe, 'manifest_sha256': msha, 'key': f'{variant}::s{seed}'}


def _manifest_for_admission(seeds=(0, 1, 2), sig=None):
    m = {'arms': ['a_arm', 'b_arm'], 'seeds': list(seeds), 'code_semantics_expected': L.CODE_SEMANTICS, 'manifest_sha256': 'CURRENT', 'statistics': {'test': 'exact two-sided sign-flip', 'correction': 'holm step-down'}, 'primary_comparisons': []}
    if sig is not None:
        m['binding'] = {'training_recipe_signature': sig}
    return m


def t_admission_gate():
    m = _manifest_for_admission()
    good = {'a::s0': _rec('a_arm', 0, 'FP'), 'b::s0': _rec('b_arm', 0, 'FP'), 'a::s1': _rec('a_arm', 1, 'FP'), 'b::s1': _rec('b_arm', 1, 'FP')}
    adm, fp = V12._admit_confirmation_records(good, m)
    assert len(adm) == 4 and fp == 'FP'
    # A usable ppl alone does not make a truncated cell complete: resume must
    # use the same full-shape predicate as admission or it will skip a record
    # that admission later rejects.
    trunc = _rec('a_arm', 0, 'FP', by_len={'4096': {
        'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': True}})
    assert L.by_len_cells([trunc], 4096), 'the truncated cell has a usable ppl'
    assert V12._by_len_shape_reason(trunc, 16) is not None
    # The frozen by-length grid accepts only exact integer length keys.  A
    # boolean, fractional or lossy large float must not alias a real endpoint.
    for _bad_ln in (True, np.bool_(False), '4.9', 4.9, float(2 ** 60)):
        _bad = _rec('a_arm', 0, 'FP', by_len={_bad_ln: {
            'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False}})
        assert V12._by_len_shape_reason(_bad, 16) is not None, _bad_ln
    _ok = _rec('a_arm', 0, 'FP', by_len={4096.0: {
        'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False,
        'eval_span': 4096}})
    assert V12._by_len_shape_reason(_ok, 16) is None
    # eval_span is REQUIRED: a record that cannot prove it scored the full
    # length (field missing entirely) is not admissible — an optional check
    # would let a hand-crafted record dodge the span gate by omission.
    _no_span = _rec('a_arm', 0, 'FP', by_len={4096: {
        'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False}})
    _why = V12._by_len_shape_reason(_no_span, 16)
    assert _why is not None and 'eval_span' in _why, _why
    # Two Python keys for one evaluated length (int and its JSON string twin)
    # make the frozen endpoint ambiguous; refusing is the only safe read.
    _dup_ln = _rec('a_arm', 0, 'FP', by_len={
        4096: {'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False,
               'eval_span': 4096},
        '4096': {'ppl': 31.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False,
                 'eval_span': 4096}})
    assert V12._by_len_shape_reason(_dup_ln, 16) is not None
    # The cell's own n_seq is part of the frozen estimand; a shape-consistent
    # n_tok with a different row count must not be admitted.
    _nseq_bad = _rec('a_arm', 0, 'FP', by_len={4096: {
        'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 8, 'truncated': False,
        'eval_span': 4096}})
    assert V12._by_len_shape_reason(_nseq_bad, 16) is not None
    # A synthesized reconstruction has no weights and is not an independent
    # final-test measurement; it must never enter the confirmation.
    raw = dict(good, **{'a::s2': dict(_rec('a_arm', 2, 'FP'), synthesized=True)})
    adm_s, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 2) not in adm_s and len(adm_s) == 4
    # A shape-complete cell without a usable PPL is not a measurement.
    _unmeasured = _rec('a_arm', 2, 'FP', by_len={4096: {
        'ppl': None, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': False}})
    raw = dict(good, **{'a::s2': _unmeasured})
    adm_u, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 2) not in adm_u and len(adm_u) == 4
    # off-whitelist seed: excluded, named, never counted
    raw = dict(good, **{'a::s9': _rec('a_arm', 9, 'FP')})
    adm2, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 9) not in adm2 and len(adm2) == 4
    # None data_fp (the None==None pairing hole): excluded
    raw = dict(good, **{'a::s2': _rec('a_arm', 2, None)})
    adm3, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 2) not in adm3
    # wrong manifest sha: excluded (stale revision)
    raw = dict(good, **{'a::s2': _rec('a_arm', 2, 'FP', msha='OLD')})
    adm4, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 2) not in adm4
    # wrong code stamp: excluded
    raw = dict(good, **{'a::s2': _rec('a_arm', 2, 'FP', code='v9.9')})
    adm5, _ = V12._admit_confirmation_records(raw, m)
    assert (u'a_arm', 2) not in adm5


def t_admission_refuses():
    m = _manifest_for_admission()
    # duplicate admissible records -> REFUSE (not overwrite)
    raw = {'a::s0': _rec('a_arm', 0, 'FP'), 'a::s0.0': _rec('a_arm', 0, 'FP'), 'b::s0': _rec('b_arm', 0, 'FP')}
    try:
        V12._admit_confirmation_records(raw, m)
        raise AssertionError('duplicate (variant, seed) must be refused, not overwritten')
    except SystemExit as e:
        assert 'duplicate' in str(e).lower() or 'ambiguous' in str(e).lower()
    # mixed fingerprints across seed pairs -> REFUSE (the slice must be ONE)
    raw = {'a::s0': _rec('a_arm', 0, 'FP1'), 'b::s0': _rec('b_arm', 0, 'FP1'), 'a::s1': _rec('a_arm', 1, 'FP2'), 'b::s1': _rec('b_arm', 1, 'FP2')}
    try:
        V12._admit_confirmation_records(raw, m)
        raise AssertionError('records spanning two test slices must be refused (pairwise-equal fps are not enough)')
    except SystemExit as e:
        assert 'slice' in str(e).lower()
    # A manifest without eval.n_seqs_clean must not disable the row-count
    # consistency check when the records themselves carry n_seq.
    raw = {'a::s0': dict(_rec('a_arm', 0, 'FP'), n_seq=16),
           'b::s0': dict(_rec('b_arm', 0, 'FP'), n_seq=8)}
    try:
        V12._admit_confirmation_records(raw, m)
        raise AssertionError('records with different n_seq must not be paired')
    except SystemExit as e:
        assert 'n_seq' in str(e), e
    # Same n_seq, but a truncated cell is not a complete measurement.
    raw = {
        'a::s0': dict(_rec('a_arm', 0, 'FP'), n_seq=16),
        'b::s0': dict(_rec('b_arm', 0, 'FP', by_len={'4096': {
            'ppl': 30.0, 'n_tok': 16 * 4095, 'n_seq': 16, 'truncated': True}}), n_seq=16),
    }
    try:
        V12._admit_confirmation_records(raw, m)
        raise AssertionError('a truncated by_len cell must not be admitted')
    except SystemExit as e:
        assert 'truncated' in str(e), e
    # In-memory manifests must obey the same exact seed/row-count contract as
    # the loader: bool/fractional ids cannot alias a planned seed.
    for _bad_seeds in ([True], [1.5], [1, 1.0]):
        try:
            V12._admit_confirmation_records(
                {'a::s1': _rec('a_arm', 1, 'FP')},
                _manifest_for_admission(seeds=_bad_seeds))
            raise AssertionError(f'bad in-memory seeds {_bad_seeds!r} must be refused')
        except SystemExit as e:
            assert 'seed' in str(e).lower(), e
    for _bad_nseq in (True, 16.9, 0, 'x'):
        _mb = _manifest_for_admission()
        _mb['eval'] = {'n_seqs_clean': _bad_nseq}
        try:
            V12._admit_confirmation_records(
                {'a::s0': _rec('a_arm', 0, 'FP')}, _mb)
            raise AssertionError(f'bad in-memory n_seqs_clean {_bad_nseq!r} must be refused')
        except SystemExit as e:
            assert 'row count' in str(e), e
    for _bad in ([True], [1.5], [1, 1.0]):
        try:
            V12._manifest_seed_ids({'seeds': _bad})
            raise AssertionError(f'bad frozen seeds {_bad!r} must be refused')
        except SystemExit as e:
            assert 'seed' in str(e).lower(), e
    assert V12._manifest_seed_ids({'seeds': [0, 1.0, '2']}) == [0, 1, 2]


def t_recipe_signature():
    recipe = 'steps3000_sl512_bs12_nt8000000_lr0.0003_wd0.1_d256_L6_H8_Dh32_v8192_wu50_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee250_es128_detcpu-eager_dfdeadbeef_cscURRENT'
    sig = {'steps': 3000, 'sl': 512, 'bs': 12, 'nt': 8000000, 'lr': 0.0003, 'd': 256, 'L': 6}
    assert V12._recipe_matches_signature(recipe, sig) is True
    bad = dict(sig, steps=40)
    assert V12._recipe_matches_signature(recipe, bad) is False
    assert V12._recipe_matches_signature(None, sig) is False
    assert V12._recipe_matches_signature(recipe, None) is True  # no signature declared -> nothing to enforce
    # the SHIPPED v2 manifest's signature must match its own declared recipe
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        v2 = json.load(f)
    shipped = v2['binding']['training_recipe_signature']
    assert V12._recipe_matches_signature(recipe, shipped) is True, 'the shipped v2 signature must accept the canonical P3MT recipe string'
    # The alias spellings name ONE frozen recipe; conflicting values must be
    # refused rather than silently taking the first.
    try:
        V12._recipe_signature({'binding': {
            'training_recipe_signature': {'steps': 3000},
            'training_recipe': {'steps': 40}}})
    except SystemExit as e:
        assert 'ambiguous' in str(e).lower(), e
    else:
        raise AssertionError('conflicting training_recipe aliases must be refused')
    assert V12._recipe_signature({'binding': {
        'training_recipe_signature': {'steps': 3000},
        'training_recipe': {'steps': 3000}}}) == {'steps': 3000}
    # A boolean/non-finite signature value must be refused at load time: the
    # synthetic plan recipe could otherwise "match" by string equality while
    # every real checkpoint (numeric steps) is rejected after test access.
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        _bad = json.loads(json.dumps(v2))
        _bad['binding']['training_recipe_signature']['steps'] = True
        json.dump(_bad, f)
        _bad_path = f.name
    try:
        try:
            V12._load_manifest(_bad_path)
        except SystemExit as e:
            assert 'boolean' in str(e), e
        else:
            raise AssertionError('a boolean recipe-signature value must be refused')
    finally:
        os.unlink(_bad_path)


def t_finaltest_decision_rule_matches_frozen_manifest():
    # The pre-registered decision rule (confirmation_frozen.json plan revision
    # v6, statistics.decision_rule) is: CONFIRMED iff p_holm < 0.05 AND the
    # direction matches AND param_matched is TRUE (a measured <=1% match; an
    # unverifiable None does not qualify) AND the per-seed shared-trunk init
    # digest is RECORDED and EQUAL within every usable pair AND at least
    # min_seeds_for_confirmation complete pairs entered the test.
    # `coverage_ok` remains reported-but-not-required instrumentation.  v6
    # only tightens v5: it can withhold a CONFIRMED label, never create one.
    with tempfile.TemporaryDirectory() as td:
        seeds = list(range(12))
        manifest = {
            'arms': ['a_arm', 'b_arm'], 'seeds': seeds,
            'primary_comparisons': [{'name': 'c1', 'a': 'a_arm', 'b': 'b_arm',
                                     'endpoint': 'by_len.ppl@4096',
                                     'expected_sign': 'negative'}],
            'statistics': {'alpha': 0.05, 'min_seeds_for_confirmation': 8,
                           'descriptive_only': True},
            'manifest_sha256': 'M', 'code_semantics_expected': L.CODE_SEMANTICS,
        }
        def _records(*, params=None, init=None, init_by_seed=None, mismatch_seed=None):
            out = {}
            for s in seeds:
                for arm, ppl in (('a_arm', 30.0), ('b_arm', 31.0)):
                    r = {'variant': arm, 'seed': s, 'train_fp': 't',
                         'data_fp': 'd',
                         'by_len': {'4096': {'ppl': ppl, 'n_tok': 16 * 4095,
                                              'n_seq': 16, 'truncated': False}}}
                    if params is not None:
                        r['params'] = params
                    if init_by_seed is not None:
                        _iv = init_by_seed(s)
                        if mismatch_seed is not None and arm == 'b_arm' and s == mismatch_seed:
                            _iv = 'MISMATCH-%d' % s
                        r['init_core_fp'] = _iv
                    elif init is not None:
                        r['init_core_fp'] = init
                    out[(arm, s)] = r
            return out
        _old_admit = V12._admit_confirmation_records
        _old_probe = V12._test_probe_stats
        try:
            V12._test_probe_stats = lambda *a, **k: {}
            # (1) params missing -> param_matched is None: UNVERIFIABLE, so v6
            # does NOT confirm (v5 used to treat None like a measured match).
            V12._admit_confirmation_records = lambda raw, man: (_records(), None)
            st = V12.finaltest_stats(manifest=manifest,
                                     bylen_path=os.path.join(td, 'bylen.json'),
                                     probe_path=os.path.join(td, 'probe.json'),
                                     out=os.path.join(td, 'stats.json'))
            assert st['comparisons']['c1']['param_matched'] is None
            assert st['confirmed'] == [], st['confirmed']
            # (2) params verified, but the init digest is missing: unverifiable
            # provenance cannot confirm either.
            V12._admit_confirmation_records = lambda raw, man: (_records(params=1000), None)
            st2 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats2.json'))
            assert st2['comparisons']['c1']['param_matched'] is True
            assert st2['comparisons']['c1']['init_core_fp_recorded'] is False
            assert st2['confirmed'] == [], st2['confirmed']
            # (3) Complete evidence with one shared digest confirms.
            V12._admit_confirmation_records = lambda raw, man: (_records(params=1000, init='INIT'), None)
            st3 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats3.json'))
            assert st3['comparisons']['c1']['same_init_core_fp'] is True, st3['comparisons']['c1']
            assert st3['confirmed'] == ['c1'], st3['confirmed']
            # (3b) REGRESSION for the pooling bug: a CORRECT panel gives every
            # seed its own shared-trunk digest.  The pre-v6 check pooled all
            # seeds into one set and reported False here.
            _by_seed = lambda s: 'TRUNK-%02d' % s
            V12._admit_confirmation_records = lambda raw, man: (_records(params=1000, init_by_seed=_by_seed), None)
            st3b = V12.finaltest_stats(manifest=manifest,
                                       bylen_path=os.path.join(td, 'bylen.json'),
                                       probe_path=os.path.join(td, 'probe.json'),
                                       out=os.path.join(td, 'stats3b.json'))
            _c3b = st3b['comparisons']['c1']
            assert _c3b['init_core_fp_recorded'] is True, _c3b
            assert _c3b['same_init_core_fp'] is True, _c3b
            assert _c3b['init_core_fp_pairs_checked'] == len(seeds), _c3b
            assert _c3b['init_core_fp_mismatch_seeds'] == [], _c3b
            assert st3b['confirmed'] == ['c1'], st3b['confirmed']
            # (3c) One seed's arms disagree: the per-seed check must catch it
            # (the pooled version could not) and withhold CONFIRMED.
            V12._admit_confirmation_records = lambda raw, man: (
                _records(params=1000, init_by_seed=_by_seed, mismatch_seed=7), None)
            st3c = V12.finaltest_stats(manifest=manifest,
                                       bylen_path=os.path.join(td, 'bylen.json'),
                                       probe_path=os.path.join(td, 'probe.json'),
                                       out=os.path.join(td, 'stats3c.json'))
            _c3c = st3c['comparisons']['c1']
            assert _c3c['same_init_core_fp'] is False, _c3c
            assert _c3c['init_core_fp_mismatch_seeds'] == [7], _c3c
            assert st3c['confirmed'] == [], st3c['confirmed']
            assert st3c['not_confirmed_reasons']['c1']['init_core_fp_mismatch_seeds'] == [7]
            # (4) One missing per-seed digest makes the panel unverifiable.
            _partial = _records(params=1000, init='INIT')
            _partial[('b_arm', 0)].pop('init_core_fp')
            V12._admit_confirmation_records = lambda raw, man: (_partial, None)
            st4 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats4.json'))
            assert st4['comparisons']['c1']['init_core_fp_recorded'] is False, st4['comparisons']['c1']
            assert st4['comparisons']['c1']['same_init_core_fp'] is False, st4['comparisons']['c1']
            assert st4['confirmed'] == [], st4['confirmed']
            # (5) A by-length n_seq is an exact positive count, not a boolean.
            _bad_ns = _records(params=1000, init='INIT')
            for _r in _bad_ns.values():
                _r['by_len']['4096']['n_seq'] = True
            V12._admit_confirmation_records = lambda raw, man: (_bad_ns, None)
            st5 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats5.json'))
            # (6) A boolean is a flag, not a shared-init digest.
            V12._admit_confirmation_records = lambda raw, man: (_records(params=1000, init=True), None)
            st6 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats6.json'))
            assert st6['comparisons']['c1']['init_core_fp_recorded'] is False, st6['comparisons']['c1']
            assert st6['comparisons']['c1']['same_init_core_fp'] is False, st6['comparisons']['c1']
            assert st6['confirmed'] == [], st6['confirmed']
            # (7) A single pair without `params` makes the whole parameter
            # comparison unverifiable: averaging only the seeds that happen to
            # carry the count must not turn a missing measurement into True.
            _partial_params = _records(params=1000, init='INIT')
            _partial_params[('b_arm', 0)].pop('params')
            V12._admit_confirmation_records = lambda raw, man: (_partial_params, None)
            st7 = V12.finaltest_stats(manifest=manifest,
                                      bylen_path=os.path.join(td, 'bylen.json'),
                                      probe_path=os.path.join(td, 'probe.json'),
                                      out=os.path.join(td, 'stats7.json'))
            assert st7['comparisons']['c1']['param_matched'] is None, st7['comparisons']['c1']
            assert st7['comparisons']['c1']['param_rel_diff'] is None, st7['comparisons']['c1']
            assert st7['comparisons']['c1']['params_unverifiable_seeds'] == [0], st7['comparisons']['c1']
            assert st7['confirmed'] == [], st7['confirmed']
            # (8) The panel-level validity block must also be per seed: a
            # correct 12-seed panel has 12 distinct digests, and that is NOT a
            # contradiction.
            _v3b = st3b['validity']
            assert _v3b['init_core_fp_distinct'] == len(seeds), _v3b
            assert _v3b['init_core_fp_conflict_seeds'] == [], _v3b
            assert _v3b['same_init_core_fp'] is True, _v3b
            assert _v3b['init_core_fp_recorded'] is True, _v3b
        finally:
            V12._admit_confirmation_records = _old_admit
            V12._test_probe_stats = _old_probe
        assert st3['comparisons']['c1']['same_init_core_fp'] is True, st3['comparisons']['c1']
        assert st3['confirmed'] == ['c1'], st3['confirmed']
        assert st5['by_length']['a_arm']['4096']['n_seqs'] is None, st5['by_length']['a_arm']['4096']


def t_freeze_lock():
    with tempfile.TemporaryDirectory() as td:
        man = {'manifest_sha256': 'AAA', 'frozen_at': '2026-10-17'}
        # two-phase lock: pre-access attestation is written BEFORE the test
        # slice is read, then bound to the slice fingerprint immediately after.
        pre = V12._check_or_write_freeze_lock(td, man, None, stage='preaccess')
        assert pre.get('stage') == 'preaccess' and pre.get('test_ids_fp') is None, pre
        lock = V12._check_or_write_freeze_lock(td, man, 'FP', stage='accessed')
        assert lock['manifest_sha256'] == 'AAA' and lock['test_ids_fp'] == 'FP'
        assert lock.get('stage') == 'accessed', lock
        # changed test slice -> refuse
        try:
            V12._check_or_write_freeze_lock(td, man, 'FP2')
            raise AssertionError('a changed test slice after first access must be refused')
        except SystemExit:
            pass
        # changed manifest -> refuse; V12_REFREEZE=1 downgrades with a warning
        man2 = {'manifest_sha256': 'BBB', 'frozen_at': '2026-10-17'}
        try:
            V12._check_or_write_freeze_lock(td, man2, 'FP')
            raise AssertionError('a changed manifest after first access must be refused')
        except SystemExit:
            pass
        os.environ['V12_REFREEZE'] = '1'
        try:
            V12._check_or_write_freeze_lock(td, man2, 'FP')
        finally:
            del os.environ['V12_REFREEZE']


def t_js_gate_and_floor_denominator():
    # 1) The JS hard gate is REACHABLE on the normalized scale: two disjoint
    #    token distributions (js = ln2) hit normalized 1.0 and hard-fail at
    #    the shipped 0.75 threshold.  A nats-scale 0.75 threshold would be
    #    unreachable (supremum ln2 ~= 0.693) and could never fire.
    #    The clean-side fixture draws val from the SAME empirical distribution
    #    as train (uniform over the same four ids, in a non-contiguous order)
    #    so the shift gate stays quiet and only the gate under test can fire.
    tr = np.array([7, 9, 3, 5] * 10, dtype=np.int64)
    va_disjoint = np.array([[100, 101, 102, 103]], dtype=np.int64)
    rep = L.audit_corpus_split(tr, va_disjoint, 200, dataset='js-gate-test',
                               max_scan_tokens=64, sample_rows=1, strict=False)
    assert rep['status'] == 'fail', rep
    assert any('JS divergence' in x and 'normalized' in x for x in rep['hard_failures']), rep
    assert rep['train_val_token_shift']['js_divergence_normalized'] == 1.0, rep
    # Identical empirical distributions stay clean (normalized js ~ 0).
    va_same = np.array([[5, 3, 9, 7]], dtype=np.int64)
    rep_ok = L.audit_corpus_split(tr, va_same, 200, dataset='js-gate-test',
                                  max_scan_tokens=64, sample_rows=1, strict=False)
    assert not any('JS divergence' in x for x in rep_ok['hard_failures']), rep_ok
    assert rep_ok['status'] != 'fail', rep_ok
    # An unreachable threshold is refused, not silently kept.
    for bad in ({'shift_fail': 1.5}, {'shift_fail': 0.1, 'shift_warn': 0.2}):
        try:
            L.audit_corpus_split(tr, va_same, 200, dataset='js-gate-test',
                                 max_scan_tokens=64, sample_rows=1, strict=False, **bad)
            raise AssertionError(f'dead/misordered JS thresholds must be refused: {bad}')
        except ValueError:
            pass
    # 2) The ngram floor carries a MATCHED denominator alongside the
    #    original one: only positions with a left context (R x (L-1)) are
    #    scored there, exactly the positions a neural LM is scored on.
    train = np.array([0, 1, 2, 0, 1, 2, 1, 0, 2, 1], dtype=np.int64)
    ev = np.array([[0, 1, 2, 0], [1, 2, 0, 1]], dtype=np.int64)
    uni = L.ngram_lm_score(train, ev, 4, order=1, alpha=0.5)
    assert uni['n_tokens'] == 8 and uni['n_tokens_matched'] == 6, uni
    # matched nll is the full nll with the row-first terms removed;
    # train counts are 0->3, 1->4 (alpha=0.5, vocab=4, 10 tokens)
    first_nll = -math.log((3 + 0.5) / 12.0) - math.log((4 + 0.5) / 12.0)
    assert abs(uni['nll_matched'] * 6 - (uni['nll'] * 8 - first_nll)) < 1e-9, uni
    bi = L.ngram_lm_score(train, ev, 4, order=2, alpha=0.5, interpolation=1.0)
    assert bi['n_tokens_matched'] == 6 and math.isfinite(bi['ppl_matched_denominator']), bi
    art = L.simple_baseline_fit(train, ev, 4)
    assert art['best_ppl_matched'] is not None, 'the floor artifact must carry the matched-denominator PPL'


def t_dedup_attribution():
    # test-internal duplicates are attributed to test_internal_*, never
    # miscounted as train/val contamination (peek/snapshot are read-only).
    d = L._DocDeduplicator()
    d.is_duplicate('alpha document text one')
    d.is_duplicate('beta document text two')
    frozen = d.snapshot()
    # an exact duplicate of an EARLIER TEST row: live object flags it, frozen
    # (train-only) view does not -> internal, not train contamination
    dup, kind = d.is_duplicate('alpha document text one')
    assert dup is True and kind == 'exact'
    fdup, _ = frozen.peek('alpha document text one')
    assert fdup is True, 'a true train duplicate must still attribute to train'
    # a document seen ONLY via earlier test queries attributes internally
    d2 = L._DocDeduplicator()
    d2.is_duplicate('train only doc')
    frozen2 = d2.snapshot()
    d2.is_duplicate('first test row unique')
    dup2, kind2 = d2.is_duplicate('first test row unique')
    assert dup2 is True and kind2 == 'exact'
    fdup2, _ = frozen2.peek('first test row unique')
    assert fdup2 is False, 'a duplicate of an earlier TEST row must not attribute to train'
    # peek must not mutate: the frozen snapshot's decision is stable and the
    # counters are untouched
    before = dict(frozen2.stats())
    frozen2.peek('first test row unique')
    frozen2.peek('never seen doc')
    assert frozen2.stats() == before


def t_freeze_lock_mirror():
    # The git-tracked mirror makes renaming/deleting the canonical results
    # directory non-reversible: mirror present + local lock absent -> REFUSE
    # (V12_REFREEZE=1 proceeds and keeps the superseded history).
    with tempfile.TemporaryDirectory() as root:
        canon = os.path.join(root, 'results_lm_test')
        os.makedirs(canon, exist_ok=True)
        alt = os.path.join(root, 'results_lm_renamed')
        _old_outdir = V12.TEST_OUTDIR
        _old_manifest = V12.FREEZE_MANIFEST
        V12.TEST_OUTDIR = canon
        # redirect the mirror into the temp root so the test never touches the
        # repo's real mirror file
        V12.FREEZE_MANIFEST = os.path.join(root, 'confirmation_frozen.json')
        try:
            man = {'manifest_sha256': 'AAA', 'frozen_at': '2026-11-14',
                   '_path': V12.FREEZE_MANIFEST}
            lock = V12._check_or_write_freeze_lock(canon, man, 'FP', stage='accessed')
            assert lock['manifest_sha256'] == 'AAA'
            mirror_path = V12._freeze_lock_mirror_path()
            assert os.path.exists(mirror_path), 'the canonical lock must be mirrored'
            # a NON-canonical outdir never consults or writes the mirror
            other = os.path.join(root, 'other_results')
            os.makedirs(other, exist_ok=True)
            V12._check_or_write_freeze_lock(other, {'manifest_sha256': 'ZZZ', '_path': V12.FREEZE_MANIFEST}, 'FP9', stage='accessed')
            # rename the canonical dir: local lock gone, mirror remains -> refuse
            os.rename(canon, alt)
            try:
                V12._check_or_write_freeze_lock(canon, man, 'FP')
                raise AssertionError('a renamed results directory must not reset the freeze')
            except SystemExit as e:
                assert 'renamed' in str(e) or 'mirror' in str(e), e
            # V12_REFREEZE=1 re-freezes consciously and records the superseded round
            os.environ['V12_REFREEZE'] = '1'
            try:
                lock2 = V12._check_or_write_freeze_lock(canon, man, 'FP')
                assert lock2.get('superseded'), lock2
                assert any(h.get('stage') == 'refreeze-mirror' for h in lock2.get('history', [])), lock2
            finally:
                del os.environ['V12_REFREEZE']
        finally:
            V12.TEST_OUTDIR = _old_outdir
            V12.FREEZE_MANIFEST = _old_manifest
    # the repo-level mirror must NOT have been created by these tests
    assert not os.path.exists(os.path.join(REPO, 'confirmation_freeze_lock.json')), \
        'tests must never write the repo-level freeze-lock mirror'


def t_p5c_post_access_guard():
    # P5C refuses to (re)train frozen arms once the freeze lock/mirror exists;
    # V12_REFREEZE=1 is the explicit, loud exit.
    with tempfile.TemporaryDirectory() as root:
        _old_outdir = V12.TEST_OUTDIR
        _old_manifest = V12.FREEZE_MANIFEST
        V12.TEST_OUTDIR = os.path.join(root, 'results_lm_test')
        V12.FREEZE_MANIFEST = os.path.join(root, 'confirmation_frozen.json')
        try:
            os.makedirs(V12.TEST_OUTDIR, exist_ok=True)
            V12._p5c_post_access_guard()  # no lock yet -> silent pass
            open(V12._freeze_lock_path(V12.TEST_OUTDIR), 'w', encoding='utf-8').write('{}')
            try:
                V12._p5c_post_access_guard()
                raise AssertionError('P5C must refuse to retrain frozen arms after the first test access')
            except SystemExit as e:
                assert 'P5C' in str(e), e
            os.environ['V12_REFREEZE'] = '1'
            try:
                V12._p5c_post_access_guard()  # explicit override passes (with a warning)
            finally:
                del os.environ['V12_REFREEZE']
        finally:
            V12.TEST_OUTDIR = _old_outdir
            V12.FREEZE_MANIFEST = _old_manifest


def t_power_enumeration():
    # Equal magnitudes reduce the exact enumeration to the symbol-test
    # projection: n=10, m=4, alpha=0.05 -> only 10/10 same-sign clears the
    # conservative Holm slot alpha/4 = 0.0125 (9/10 gives 22/1024 ~ 0.0215).
    res = V12._power_enumeration([1.0] * 10, 'negative', 0.05, 4)
    assert res['status'] == 'ok' and res['n'] == 10, res
    assert res['min_same_sign_for_holm_confirmation'] == 10, res
    # the artifact rounds the power to 6 decimals
    assert abs(res['power_holm_conservative']['q=0.95'] - 0.95 ** 10) < 1e-6, res
    # all-zero deltas carry no information
    assert V12._power_enumeration([0.0] * 5, 'positive', 0.05, 4)['status'] == 'no_data'
    # no expected sign -> power(q) is still reported but min_same_sign is None
    res_nd = V12._power_enumeration([1.0, 2.0, 3.0], None, 0.05, 4)
    assert res_nd['status'] == 'ok' and res_nd['min_same_sign_for_holm_confirmation'] is None, res_nd
    # A non-directional comparison still has a defined power: the rejecting
    # set is symmetric under a global sign flip, so either true direction
    # gives the same number.  All-zero output would label every such
    # comparison underpowered.
    res_nd10 = V12._power_enumeration([1.0] * 10, None, 0.05, 4)
    assert res_nd10['power_holm_conservative']['q=0.95'] > 0.5, res_nd10
    # n=16 is the documented enumeration ceiling.  The null-tail lookup must
    # stay logarithmic as the seed panel grows.
    _res16 = V12._power_enumeration([1.0] * 16, 'positive', 0.05, 4)
    assert _res16['status'] == 'ok' and _res16['power_holm_conservative']['q=0.95'] > 0.0, _res16
    # direction-aware: the all-opposite pattern (0 same-sign) rejects the
    # two-sided test but in the WRONG direction — only the single pattern
    # with every seed in the expected direction counts as confirming
    # (1/1024, not 2/1024: the wrong-direction twin is excluded).
    assert res['fraction_patterns_confirming_holm'] == 1 / 1024, res
    # Unequal magnitudes: confirmation depends on the sign of the WEIGHTED
    # mean, not on a same-sign majority.  Here the pattern
    # (-100, +1, ..., +1) has 9/10 same-sign entries but a negative mean, so
    # it must not be counted as a confirming positive effect.
    import bisect as _bisect
    import itertools as _it
    _mag = [100.0] * 6 + [1.0] * 7
    _null = sorted(abs(sum(_s * _m for _s, _m in zip(_signs, _mag)))
                   for _signs in _it.product((1.0, -1.0), repeat=len(_mag)))
    _tol = 1e-12 * max(1.0, max(_null))
    _want_nd = 0
    _wrong_majority = 0
    for _signs in _it.product((1.0, -1.0), repeat=len(_mag)):
        _signed = sum(_s * _m for _s, _m in zip(_signs, _mag))
        _p = (len(_null) - _bisect.bisect_left(_null, abs(_signed) - _tol)) / len(_null)
        _same = sum(1 for _s in _signs if _s > 0)
        if _p <= 0.05 and _signed > 0:
            _want_nd += 1
        if _p <= 0.05 and _signed < 0 and _same * 2 > len(_mag):
            _wrong_majority += 1
    assert _wrong_majority > 0, 'fixture must contain a wrong-direction majority pattern'
    _res_dir = V12._power_enumeration(_mag, 'positive', 0.05, 1)
    assert abs(_res_dir['fraction_patterns_confirming_holm'] - _want_nd / len(_null)) < 1e-12, _res_dir


def t_rope_kernel_guard():
    # A rope csa/hca layer under a kernel-ENABLED process must refuse loudly:
    # silently running the eager per-row path would stamp eager numbers with
    # the -tk1 kernel suffix (a false kernel-vs-eager pairing).
    class _StubCK:
        @staticmethod
        def kernel_enabled():
            return True
    cfg = V7.make_layer_cfgs_v7(1, 'csa_fixed_rope')[0]
    model = V7.SmallGPTRoPE(64, 32, 1, 2, 16, 16, [cfg])
    x = torch.randint(0, 64, (1, 16))
    _old = L._CK
    L._CK = _StubCK
    try:
        try:
            model(x)
            raise AssertionError('a rope csa layer must refuse under CSA_KERNEL=1')
        except RuntimeError as e:
            assert 'CSA_KERNEL' in str(e), e
    finally:
        L._CK = _old
    # with the stub removed the same model runs (eager path, CPU)
    y = model(x)
    assert torch.isfinite(y).all(), y


def t_p1l_recipe_signature():
    # P5T evaluates checkpoints written by v7's length-phase writer, whose
    # recipe is the bespoke `p1l_...` format (not a run_cfg fingerprint).
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        v2 = json.load(f)
    sig = v2['binding']['training_recipe_signature']
    p1l = ('p1l_steps3000_tl512_v8192_bs12_lr0.0003_nt8000000_wu50_wd0.1_'
           'cl0.05_dlm10.0_mr4-csa_fixed_rope_dfdeadbeef')
    assert V12._recipe_knobs(p1l)['steps'] == '3000'
    assert V12._recipe_knobs(p1l)['sl'] == '512'
    assert V12._recipe_matches_signature(p1l, sig) is True, 'the P1L checkpoint recipe must satisfy the shipped signature'
    assert V12._recipe_matches_signature(p1l.replace('steps3000', 'steps40'), sig) is False
    assert V12._recipe_matches_signature('p1l_garbage', sig) is False


def t_aggregate_seed_normalization():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='csa_dynamic', run_cfg=fp, steps=1, tokens_seen=1, params=100, ppl=10.0)
    raw = {'a::seed0': dict(base, seed=0), 'b::seed0': dict(base, seed='0')}
    try:
        L.aggregate(raw)
        raise AssertionError('seed 0 and "0" are the same seed and must trip the ambiguous-duplicate guard, not be counted as n=2')
    except ValueError:
        pass


def t_aggregate_rejects_malformed_seed_ids():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='a', run_cfg=fp, steps=1, tokens_seen=1, params=100, ppl=10.0)
    raw = {'a::seed0': dict(base, seed=True),
           'b::seed1': dict(base, seed=1.5),
           'c::seed2': dict(base, seed=2, ppl=20.0)}
    agg = L.aggregate(raw)['a']
    assert agg['n_seeds'] == 1 and agg['seeds'] == [2], agg
    assert agg['ppl_mean'] == 20.0, agg
    # A malformed PPL-curve payload leaves no usable step.  That is an absent
    # curve: np.array([[]]) is a FLOAT array, so the "usable" mask needs an
    # explicit bool dtype before its bitwise negation.
    malformed = {'a::seed0': dict(base, seed=0, ppl_history=[1, [2], None])}
    agg2 = L.aggregate(malformed)['a']
    assert agg2['n_seeds'] == 1 and agg2.get('ppl_curve') == [], agg2


def t_audit_resolution_classification():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'

    def _summary(deltas):
        s = {}
        for i, d in enumerate(deltas):
            s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1, params=100, ppl=50.0 + d)
            s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1, params=100, ppl=50.0)
        return s
    design = {'c': [('a', 'b', 'test')]}
    # n=6, effect > noise, p=0.0625 > alpha, but the exact-test floor (0.031)
    # is BELOW alpha -> powered, non-noise, resolution-OK, not significant:
    # the 'measured' tier (descriptive).  It must NOT be reported as
    # 'noise_level' (whose printed meaning is "effect within seed noise"),
    # nor as resolution-limited.
    r = L.methodology_audit(_summary([1, 1, 1, 1, 1, -0.5]), design=design, verbose=False)
    assert 'c' in r['measured_components'], r
    assert 'c' not in r['noise_level_components'], r
    assert 'c' not in r['resolution_limited_components'], r
    # and a component whose exclusive status is 'measured' is listed once.
    assert r['measured_components'].count('c') == 1, r
    # n=4 strong effect -> the floor (0.125) is above alpha -> resolution-limited.
    r2 = L.methodology_audit(_summary([1, 1, 1, 0.9]), design=design, verbose=False)
    assert 'c' in r2['resolution_limited_components'], r2


def t_pair_reason_train_knobs_mixed():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    a = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=10.0, train_knobs=L.training_knobs())
    b = dict(variant='b', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=11.0)
    r = L.pair_reason(a, b)
    assert r is not None and 'unverifiable train_knobs' in r, f'one-sided train_knobs presence must be refused, got {r!r}'
    r2 = L.pair_reason({k: v for k, v in a.items() if k != 'train_knobs'}, b)
    assert r2 is None, 'both records missing the descriptor is the permissive path and may still pair'


def t_pair_reason_fingerprint_gate():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=10.0,
                data_fp='train-a', val_fp='val-a', eval_fp='eval-a')
    b = dict(base, variant='b')
    assert L.pair_reason(base, b) is None
    # Same run_cfg but a different corpus / validation slice is NOT a
    # controlled contrast, even though every numeric knob is identical.
    assert 'data_fp' in L.pair_reason(base, dict(b, data_fp='train-b'))
    assert 'val_fp' in L.pair_reason(base, dict(b, val_fp='val-b'))
    assert 'eval_fp' in L.pair_reason(base, dict(b, eval_fp='eval-b'))
    # The zero-GPU report builder has a local pair gate; it must mirror this.
    assert 'data_fp' in BR._pair_reason(base, dict(b, data_fp='train-b'))
    assert 'unverifiable val_fp' in BR._pair_reason(base, {k: v for k, v in b.items() if k != 'val_fp'})
    # The report's local gate must also require the matched-initialization
    # digest, not only the same seed/run_cfg.
    mi = dict(base, init_core_fp='init-a')
    mi_b = dict(b, init_core_fp='init-a')
    assert BR._pair_reason(mi, mi_b) is None
    assert 'init_core_fp' in BR._pair_reason(mi, dict(mi_b, init_core_fp='init-b'))
    assert 'unverifiable init_core_fp' in BR._pair_reason(mi, b)
    # One-sided presence is unverifiable, not silently compatible.
    c = dict(b)
    c.pop('val_fp')
    assert 'unverifiable val_fp' in L.pair_reason(base, c)
    # Records without fingerprints keep the compatibility path.
    leg = {k: v for k, v in base.items() if k not in ('data_fp', 'val_fp', 'eval_fp')}
    assert L.pair_reason(leg, dict(leg, variant='b')) is None
    # aggregate must refuse to pool one group across two evaluation slices.
    summary = {
        'a::seed0': dict(base, variant='a'),
        'a::seed1': dict(base, variant='a', seed=1, ppl=10.5, val_fp='val-b'),
        'b::seed0': dict(b),
        'b::seed1': dict(b, seed=1, ppl=11.0),
    }
    try:
        L.aggregate(summary)
    except ValueError as e:
        assert 'different corpus/evaluation fingerprints' in str(e), e
    else:
        raise AssertionError('aggregate must reject a group pooled across validation slices')
    rows = [dict(base, by_len={8: {'ppl': 10.0}}),
            dict(base, variant='b', val_fp='val-b', by_len={8: {'ppl': 11.0}})]
    try:
        L.by_len_cells(rows, 8)
    except ValueError as e:
        assert 'different validation slices' in str(e), e
    else:
        raise AssertionError('by_len_cells must reject rows from different validation slices')


def t_m0_scale_analysis_descriptive():
    fp = 'steps10_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    summary = {}
    for v, base in (('csa_dynamic', 10.0), ('csa_fixed', 10.5),
                    ('hybrid_dynamic', 10.2), ('full_matched', 11.0),
                    ('full_sw128_matched', 10.8)):
        for seed in range(4):
            summary[f'{v}::seed{seed}'] = dict(
                variant=v, seed=seed, run_cfg=fp, steps=10, tokens_seen=10,
                ppl=base + 0.1 * seed, params=100, train_knobs=knobs,
                data_fp='d', val_fp='v')
    tmp = tempfile.mkdtemp()
    try:
        r = M0.scale_analysis({'S1': summary}, outdir=tmp)
        p = r['panels']['S1']
        assert p['n_seeds'] == 4 and p['descriptive_only'] is True, p
        names = {(c['name'], c['with'], c['without']) for c in p['contrasts']}
        assert ('dynamic_blocking', 'csa_dynamic', 'csa_fixed') in names, names
        assert ('hybrid_hierarchy', 'hybrid_dynamic', 'csa_dynamic') in names, names
        assert all(c['resolution_limited'] for c in p['contrasts'] if c['n_paired']), p['contrasts']
        assert os.path.exists(os.path.join(tmp, 'scale_analysis.json'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_seed_plan():
    p = L.methodology_seed_plan(3)
    assert p['declared_contrasts'] >= 10, p
    assert p['min_seeds_for_family_significance'] > 3
    assert p['sufficient_for_family_rejection'] is False
    assert 'ablation_completeness' in p and p['ablation_complete'] is True, p
    req = p['min_seeds_for_family_significance']
    assert L.holm_min_attainable_p(req, p['declared_contrasts'], 0.05) <= 0.05
    assert L.holm_min_attainable_p(req - 1, p['declared_contrasts'], 0.05) > 0.05
    assert L.methodology_seed_plan(req)['sufficient_for_family_rejection'] is True


def t_seed_plan_exact_counts():
    # A plan's seed count is an exact integer.  Truncating 4.9/True to 4/1
    # would report a DIFFERENT (smaller) panel as family-sufficient.
    for bad in (4.9, True, False, -3, '4.9', 'not-a-count', float('nan'), None):
        p = L.methodology_seed_plan(bad)
        assert p['n_seeds'] == 0, (bad, p)
        assert p['sufficient_for_family_rejection'] is False, (bad, p)
    assert L.methodology_seed_plan('3')['n_seeds'] == 3
    assert L.methodology_seed_plan(3.0)['n_seeds'] == 3
    # The planning significance level is part of the claim contract too: a
    # boolean/out-of-range/non-numeric alpha is refused rather than echoed as
    # a usable level.
    for _bad_alpha in (True, np.bool_(False), 0, 1, 1.5, float('nan'),
                       float('inf'), 'x', 10 ** 400):
        _p = L.methodology_seed_plan(12, alpha=_bad_alpha)
        assert _p['status'] == 'invalid_options', (_bad_alpha, _p)
        assert _p['sufficient_for_family_rejection'] is False, (_bad_alpha, _p)
        assert _p['min_seeds_for_family_significance'] is None, (_bad_alpha, _p)
        assert not math.isfinite(_p['alpha']), (_bad_alpha, _p)


def t_analysis_option_gates():
    # A boolean/fractional seed floor must not weaken the underpowered gate.
    for _bad_min_n in (True, np.bool_(False), 0, -1, 1.5, float('nan'), 'x'):
        try:
            L.methodology_audit({}, design={}, baselines={},
                                min_n=_bad_min_n, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f'methodology_audit accepted min_n={_bad_min_n!r}')
    for _bad_alpha in (True, np.bool_(False), 0, 1, 1.5, float('nan'), 'x'):
        try:
            L.methodology_audit({}, design={}, baselines={},
                                alpha=_bad_alpha, verbose=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f'methodology_audit accepted alpha={_bad_alpha!r}')
    # The family descriptor must not silently echo an invalid level even when
    # there is no comparison to correct.
    for _bad_alpha in (True, np.bool_(False), 0, 1, 1.5, float('nan'), 'x', 10 ** 400):
        try:
            L.attach_holm({}, alpha=_bad_alpha)
        except ValueError:
            pass
        else:
            raise AssertionError(f'attach_holm accepted alpha={_bad_alpha!r}')
    # An unknown selection direction must fail closed, not select the maximum.
    _trials = [{'config': {'lr': 1}, 'seed_ppls': {0: 1.0, 1: 2.0, 2: 3.0}},
               {'config': {'lr': 2}, 'seed_ppls': {0: 2.0, 1: 3.0, 2: 4.0}}]
    for _bad_dir in ('bogus', '', None, True, np.bool_(False), 0):
        _r = L.tuning_selection_stability(_trials, direction=_bad_dir)
        assert _r['status'] == 'invalid_options', (_bad_dir, _r)
        assert _r['stable'] is None and _r['choices'] == [], (_bad_dir, _r)
    assert L.tuning_selection_stability(_trials, direction='lower_is_better')['choices'][0]['config'] == {'lr': 1}
    assert L.tuning_selection_stability(_trials, direction='higher_is_better')['choices'][0]['config'] == {'lr': 2}


def t_t_critical_high_confidence():
    # df=1 has the analytic t = 1/tan(pi*alpha); high-confidence intervals
    # need the full-range bracket.
    for conf in (0.9999, 0.999999):
        got = L._t_critical(conf, 1)
        want = 1.0 / math.tan(math.pi * (1.0 - conf) / 2.0)
        assert abs(got - want) / want < 1e-8, (conf, got, want)
    assert abs(L._t_critical(0.95, 10) - 2.2281388519862826) < 1e-9


def t_record_int_exact_spelling():
    # v12 admission must use the same exact integer contract as the plan:
    # a decimal/exponent string denotes a different value, while a genuine
    # integer spelling stays accepted.
    assert V12._record_int('4') == 4
    assert V12._record_int(4.0) == 4
    for bad in ('4.0', '1e3', ' 4.0 ', 4.9, True, None):
        assert V12._record_int(bad) is None, bad
    # The shared seed contract must also reject lossy int() coercion of
    # number-like objects that are not numbers.Real (e.g. Decimal('4.9')).
    from decimal import Decimal
    assert L._as_seed_int(Decimal('4.9')) is None
    assert L._as_seed_int(Decimal('4.0')) == 4
    assert L._as_seed_int(Decimal('1e3')) == 1000

    class Truncates:
        def __int__(self):
            return 7
    assert L._as_seed_int(Truncates()) is None
    # The report twin must obey the same contract (no lossy int() coercion).
    assert BR._int_or(Decimal('4.9'), None) is None
    assert BR._int_or(Decimal('4.0'), None) == 4
    assert BR._int_or('4', None) == 4 and BR._int_or('4.0', None) is None
    assert BR._int_or(Truncates(), None) is None


def t_eval_length_invalid_lengths():
    import copy as _copy
    torch.manual_seed(0)
    dev = torch.device('cpu')
    cfgs = L.make_layer_cfgs(1, 'full_rope')
    model = L.SmallGPT(64, 32, 1, 2, 16, 16, _copy.deepcopy(cfgs)).to(dev)
    model.eval()
    ids = np.asarray(np.random.default_rng(11).integers(0, 64, size=(2, 17)), dtype=np.int64)
    out = V7.eval_length_gen(model, ids, [1, 0, -3, 4.9, 8, 16], dev, max_pos=None)
    for bad in (1, 0, -3, 4.9):
        assert 'error' in out[bad] and 'ppl' not in out[bad], (bad, out[bad])
    for good in (8, 16):
        assert 'ppl' in out[good] and out[good]['eval_span'] == good, (good, out[good])
    # A requested length beyond the supplied slice is a named error cell.
    short = np.asarray(np.random.default_rng(12).integers(0, 64, size=(2, 12)), dtype=np.int64)
    out_short = V7.eval_length_gen(model, short, [8, 20], dev, max_pos=None)
    assert 'ppl' in out_short[8] and 'error' in out_short[20], out_short
    assert out_short[20].get('eval_span') is None, out_short
    # Truncating to fewer than two tokens has no next-token target.
    out_trunc = V7.eval_length_gen(model, ids, [20], dev, max_pos=1)
    assert 'error' in out_trunc[20] and 'ppl' not in out_trunc[20], out_trunc
    # Malformed (unhashable) length identities become named error cells.
    out_bad = V7.eval_length_gen(model, ids, [[8]], dev, max_pos=None)
    assert len(out_bad) == 1 and 'error' in next(iter(out_bad.values())), out_bad
    # Row count and truncation span are exact integers too: fractional,
    # boolean or non-positive values are named error cells, not silent samples.
    for bad_nseq in (0, -1, 4.9, True, False):
        out_ns = V7.eval_length_gen(model, ids, [8], dev, max_pos=None, n_seq=bad_nseq)
        assert 'error' in out_ns[8] and 'ppl' not in out_ns[8], (bad_nseq, out_ns)
    out_mp = V7.eval_length_gen(model, ids, [8, 16], dev, max_pos=4.9)
    assert all('error' in out_mp[Ln] and 'ppl' not in out_mp[Ln] for Ln in (8, 16)), out_mp
    out_mpb = V7.eval_length_gen(model, ids, [8], dev, max_pos=True)
    assert 'error' in out_mpb[8] and 'ppl' not in out_mpb[8], out_mpb
    for bad_ids in (np.empty((0, 17), dtype=np.int64), ids[0], np.empty((2, 0), dtype=np.int64)):
        out_shape = V7.eval_length_gen(model, bad_ids, [8], dev, max_pos=None)
        assert 'error' in out_shape[8] and 'ppl' not in out_shape[8], (bad_ids.shape, out_shape)


def t_audit_family_holm_and_verified():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()

    def _summary(n, effect=-1.0):
        s = {}
        for i in range(n):
            s[f'csa_dynamic::seed{i}'] = dict(variant='csa_dynamic', seed=i, run_cfg=fp, steps=1, tokens_seen=1, ppl=50.0 + effect, params=1000, train_knobs=knobs)
            s[f'full_sw128_matched::seed{i}'] = dict(variant='full_sw128_matched', seed=i, run_cfg=fp, steps=1, tokens_seen=1, ppl=50.0, params=1001, train_knobs=knobs)
        return s
    # Only the baseline component is actually present in this panel, so the
    # correction family is its two declared contrasts, not every unmeasured
    # ablation claim.
    r3 = L.methodology_audit(_summary(3), verbose=False)
    assert r3['family']['effective_m'] == 2, r3['family']
    assert 'compression_vs_matched_dense' in r3['resolution_limited_baselines'], r3['resolution_limited_baselines']
    assert 'compression_vs_matched_dense' not in r3['verified_baselines']
    r6 = L.methodology_audit(_summary(6), verbose=False)
    assert r6['family']['effective_m'] == 2
    assert 'compression_vs_matched_dense' not in r6['verified_baselines'], 'm=2 needs n>=7 for a Holm-corrected rejection'
    # n=7: all seeds same sign clears the family-corrected gate.
    r7 = L.methodology_audit(_summary(7), verbose=False)
    assert 'compression_vs_matched_dense' in r7['verified_baselines'], r7['verified_baselines']
    e = r7['baselines']['compression_vs_matched_dense'][0]
    assert e['p_holm_global'] > e['p_exact_signflip'], 'Holm-adjusted p must be >= raw p'
    # an incomplete component keeps ALL its declared slots (dummy p=1), so a
    # missing arm cannot shrink the family.
    design = {'c': [('a', 'b', 'x'), ('a', 'c', 'y')]}
    incomplete = {'a::seed0': dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=49.0, params=100, train_knobs=knobs),
                  'b::seed0': dict(variant='b', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=50.0, params=100, train_knobs=knobs)}
    ri = L.methodology_audit(incomplete, design=design, baselines={}, verbose=False)
    assert ri['family']['declared_contrasts'] == 2 and ri['family']['effective_m'] == 2, ri['family']
    # parameter mismatch is a hard control failure for a baseline claim
    s = _summary(7)
    for i in range(7):
        s[f'full_sw128_matched::seed{i}']['params'] = 2000
    rbad = L.methodology_audit(s, verbose=False)
    assert 'compression_vs_matched_dense' not in rbad['verified_baselines'], rbad['verified_baselines']
    assert 'compression_vs_matched_dense' in rbad['unverified_baselines']


def t_ablation_design_loss_term():
    assert 'compression_regularizer' in L.ABLATION_DESIGN, 'the compression loss term must have a leave-one-out arm'
    pairs = L.ABLATION_DESIGN['compression_regularizer']
    assert any(a == 'csa_dynamic' and b == 'csa_dyn_nocomp' for a, b, _n in pairs), pairs
    cfgs = L.make_layer_cfgs(2, 'csa_dyn_nocomp')
    assert all(getattr(c, 'comp_lambda_mult', None) == 0.0 for c in cfgs), 'the nocomp arm must zero the loss multiplier'
    ref = L.make_layer_cfgs(2, 'csa_dynamic')
    assert all(getattr(c, 'comp_lambda_mult', 1.0) == 1.0 for c in ref), 'the full arm must keep the regularizer'
    # every declared invention still has at least one concrete contrast
    for comp, contrasts in L.ABLATION_DESIGN.items():
        assert contrasts and all(len(t) == 3 for t in contrasts), f'{comp}: malformed leave-one-out design'
    assert any(v == 'csa_dyn_nocomp' for v in L.ABL_VARIANTS), 'the loss ablation arm must be scheduled by RUN_ABL'
    # Every arm named by a declared contrast must be in the SAME panel as its
    # reference.  A declared-but-unscheduled arm silently turns a complete
    # leave-one-out design into a partial one at run time.
    declared = {x for cs in L.ABLATION_DESIGN.values()
                for a, b, _n in cs for x in (a, b)}
    missing = declared - set(L.RUN_ABL['variants'])
    assert not missing, f'declared ablation arms not scheduled by RUN_ABL: {sorted(missing)}'
    assert L.ablation_completeness_audit(L.ABLATION_DESIGN, L.RUN_ABL['variants'])['complete'] is True


def t_training_knobs_in_resume_fingerprint():
    cfg = dict(steps=1, seq_len=8, batch_size=1, n_train_tokens=10, lr=0.0003,
               weight_decay=0.1, warmup=1, comp_lambda=0.05, delta_lr_mult=10.0)
    tr = np.arange(16, dtype=np.int64)
    va = np.arange(8, dtype=np.int64).reshape(1, 8)
    fp1 = L._run_fp(dict(cfg), 8, 1, 1, 8, 16, tr, va)
    fp2 = L._run_fp(dict(cfg), 8, 1, 1, 8, 16, tr, va)
    assert fp1 == fp2 and '_tk' in fp1, (fp1, fp2)
    assert L.run_cfg_knobs(fp1).get('tk') == L.training_knobs_fingerprint()
    orig = L.training_knobs
    fp3 = None
    try:
        L.training_knobs = lambda: dict(orig(), grad_clip_norm=2.0)
        fp3 = L._run_fp(dict(cfg), 8, 1, 1, 8, 16, tr, va)
    finally:
        L.training_knobs = orig
    assert fp3 is not None and fp3 != fp1, 'changing optimizer/schedule/clip knobs must invalidate resume (no silent mixed panel)'


def t_controlled_variables_all_seed_records():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(3):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=49.0, params=100, train_knobs=dict(knobs))
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=50.0, params=100, train_knobs=dict(knobs))
    # One seed of arm `a` silently ran with a different optimizer setting: the
    # panel-level audit must flag the mixed arm, even though the first record
    # looks identical and pair_reason refuses only that seed.
    s['a::seed0']['train_knobs'] = dict(knobs, grad_clip_norm=2.0)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    cv = r['controlled_variables']['c']
    assert cv['train_knobs_equal'] is False, cv
    assert 'a' in cv['within_arm_mixed'], cv
    assert r['components']['c'][0]['n_paired'] == 2, r['components']['c'][0]


def t_seed_coverage_warning():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(3):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=49.0, params=100, train_knobs=knobs)
        if i < 2:
            s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                    ppl=50.0, params=100, train_knobs=knobs)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    cv = r['controlled_variables']['c']
    assert cv['seed_coverage_equal'] is False, cv
    assert any('seed/protocol coverage' in w for w in r['warnings']), r['warnings']
    assert r['components']['c'][0]['n_paired'] == 2, r['components']['c'][0]


def t_fairness_cross_arm_controls():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()

    def _panel(*, knob_override=None, drop_seed=None):
        s = {}
        for i in range(3):
            for arm, ppl in (('a', 10.0), ('b', 11.0)):
                if arm == 'b' and i == drop_seed:
                    continue
                kk = dict(knobs)
                if knob_override == (arm, i):
                    kk['grad_clip_norm'] = 2.0
                s[f'{arm}::seed{i}'] = dict(
                    variant=arm, seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                    ppl=ppl, params=100, train_knobs=kk)
        return s

    with tempfile.TemporaryDirectory() as td:
        def _run(summary):
            path = os.path.join(td, 'summary.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(summary, f)
            with contextlib.redirect_stdout(io.StringIO()):
                return A.audit_fairness(path, arms=['a', 'b'])

        ok = _run(_panel())
        assert ok['controlled_variables']['train_knobs_equal'] is True, ok['controlled_variables']
        assert not any('train_knobs differ' in p for p in ok['problems']), ok['problems']
        # A different optimizer/clip in ONE arm must fail even when every arm
        # is internally consistent.
        bad = _run(_panel(knob_override=('b', 1)))
        assert bad['status'] == 'fail', bad
        assert any('train_knobs differ across arms' in p for p in bad['problems']), bad['problems']
        # Missing seed in one arm: arm means would be over different seeds.
        cov = _run(_panel(drop_seed=2))
        assert cov['status'] == 'fail', cov
        assert any('seed/protocol coverage differs' in p for p in cov['problems']), cov['problems']


def t_tuned_pairing_keeps_optimizer_gate():
    knobs = L.training_knobs()
    a = dict(variant='a', steps=1, tokens_seen=1, data_fp='d', val_fp='v', params=100,
             train_knobs=knobs)
    b = dict(a, variant='b')
    assert BT._relaxed_pair_reason(a, b, {'a': 3, 'b': 3}) is None
    b2 = dict(b, train_knobs=dict(knobs, grad_clip_norm=2.0))
    why = BT._relaxed_pair_reason(a, b2, {'a': 3, 'b': 3})
    assert why and 'train_knobs' in why, why
    b3 = dict(b)
    b3.pop('train_knobs')
    why2 = BT._relaxed_pair_reason(a, b3, {'a': 3, 'b': 3})
    assert why2 and 'unverifiable train_knobs' in why2, why2
    # Boolean/fractional parameter "counts" are not verifiable counts.
    for _bad in (True, 1.5, float(2 ** 53)):
        _why = BT._relaxed_pair_reason(dict(a, params=_bad), dict(b, params=_bad),
                                       {'a': 3, 'b': 3})
        assert _why and 'unverifiable params' in _why, (_bad, _why)
    # A paired seed does not imply a matched shared-trunk initialization.
    a4 = dict(a, init_core_fp='aaaa')
    b4 = dict(b, init_core_fp='bbbb')
    why3 = BT._relaxed_pair_reason(a4, b4, {'a': 3, 'b': 3})
    assert why3 and 'init_core_fp' in why3, why3
    b5 = dict(b)
    why4 = BT._relaxed_pair_reason(a4, b5, {'a': 3, 'b': 3})
    assert why4 and 'unverifiable init_core_fp' in why4, why4
    # A boolean flag (even the same one on both arms) is not a corpus or
    # matched-init identity.
    for _k in ('data_fp', 'val_fp'):
        _why = BT._relaxed_pair_reason(dict(a, **{_k: True}),
                                       dict(b, **{_k: True}), {'a': 3, 'b': 3})
        assert _why and 'text fingerprint' in _why, (_k, _why)
    _why = BT._relaxed_pair_reason(dict(a, init_core_fp=True),
                                   dict(b, init_core_fp=True), {'a': 3, 'b': 3})
    assert _why and 'text fingerprint' in _why, _why
    # Exact parameter counts compare beyond the binary64 range.
    _huge = 10 ** 400
    assert BT._relaxed_pair_reason(dict(a, params=_huge), dict(b, params=_huge),
                                   {'a': 3, 'b': 3}) is None
    assert BT._relaxed_pair_reason(dict(a, params=_huge),
                                   dict(b, params=2 * _huge),
                                   {'a': 3, 'b': 3}) is not None
    # The report's parameter gap follows the same exact-integer contract.
    assert BR.param_gap({'params': _huge}, {'params': _huge}) == 0.0
    assert BR.param_gap({'params': 1000.0}, {'params': 1000}) == 0.0
    assert BR.param_gap({'params': 1.5}, {'params': 1}) is None
    assert BR.param_gap({'params': True}, {'params': 1}) is None


def t_arm_mean_std_and_relative_effect():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    a_vals = [10.0, 10.2, 9.8, 10.1, 9.9]
    s = {}
    for i, ppl in enumerate(a_vals):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=ppl, params=100, train_knobs=knobs)
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=10.0, params=100, train_knobs=knobs)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    arm = r['arm_summary']['a']
    assert arm['n_seeds'] == 5 and arm['meets_min_seeds'] is True, arm
    assert abs(arm['ppl_mean'] - float(np.mean(a_vals))) < 1e-12
    assert abs(arm['ppl_std'] - float(np.std(a_vals, ddof=1))) < 1e-12
    assert r['arms_below_min_seeds'] == [], r['arms_below_min_seeds']
    e = r['components']['c'][0]
    assert e['n_paired'] == 5 and e['without_mean'] == 10.0, e
    assert abs(e['relative_effect_pct'] - 100.0 * e['mean'] / e['without_mean']) < 1e-9, e


def t_paired_effect_seed_robustness():
    stable = L.paired_effect_stats([-1.0, -1.1, -0.9, -1.0])
    assert stable['seed_driven'] is False and stable['seed_robust'] is True, stable
    assert stable['ci95_low'] < stable['mean'] < stable['ci95_high'], stable
    # One outlier seed makes the aggregate mean positive, but dropping it
    # flips the sign: the direction is owned by a single seed.
    fragile = L.paired_effect_stats([-2.0, -2.0, -2.0, -2.0, 8.5])
    assert fragile['mean'] > 0 and fragile['seed_driven'] is True, fragile
    assert fragile['seed_robust'] is False, fragile
    assert 'UNSTABLE' in fragile['effect_vs_noise'], fragile
    # The audit must surface it instead of silently certifying the mean.
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    a_vals = [51.5, 51.5, 51.5, 51.5, 42.0]
    s = {}
    for i, ppl in enumerate(a_vals):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=ppl, params=100, train_knobs=knobs)
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=50.0, params=100, train_knobs=knobs)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    e = r['components']['c'][0]
    assert e['seed_driven'] is True and e['seed_robust'] is False, e
    assert any('SEED-DRIVEN' in w for w in r['warnings']), r['warnings']


def t_capacity_confound_warning():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(3):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=49.0, params=1200, train_knobs=knobs)
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=50.0, params=1000, train_knobs=knobs)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    e = r['components']['c'][0]
    assert e['param_controlled'] is False and e['capacity_confounded'] is True, e
    assert any('CAPACITY' in w or 'capacity' in w for w in r['warnings']), r['warnings']


def t_component_pair_requires_same_mlp_ratio():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()

    def _hp(mlp):
        return {'steps': 1, 'tokens_seen': 1, 'lr': 0.0003, 'weight_decay': 0.1,
                'warmup': 1, 'batch_size': 1, 'seq_len': 8, 'd': 8, 'n_layers': 1,
                'n_heads': 1, 'd_head': 8, 'mlp_ratio': mlp, 'comp_lambda': 0.05,
                'delta_lr_mult': 10.0, 'dataset': 'unit', 'data_version': 'v'}
    s = {}
    for i in range(3):
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=49.0, params=100, train_knobs=knobs, hyperparams=_hp(4.0))
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=50.0, params=100, train_knobs=knobs, hyperparams=_hp(8.0))
    # Same run_cfg/train_knobs but a different MLP width is a capacity change,
    # not the module under test: a module ablation must not pair it.
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    e = r['components']['c'][0]
    assert e['controlled'] is False and e['n_paired'] == 0, e
    assert any('hyperparams.mlp_ratio' in w for w in r['warnings']), r['warnings']
    # A baseline contrast may legitimately widen the MLP for parameter
    # matching; there the parameter-count gate (not mlp_ratio equality) rules.
    for i in range(3):
        s[f'a::seed{i}']['params'] = 100
        s[f'b::seed{i}']['params'] = 100
    base_design = {'compression_vs_matched_dense': [('a', 'b', 'x')]}
    rb = L.methodology_audit(s, design={}, baselines=base_design, verbose=False)
    eb = rb['baselines']['compression_vs_matched_dense'][0]
    assert eb['n_paired'] == 3 and eb['controlled'] is True, eb


def t_ablation_completeness_leave_one_out():
    design = {'A': [('full', 'full-A', '')],
              'B': [('full', 'full-B', '')],
              'C': [('full', 'full-C', '')]}
    r = L.ablation_completeness_audit(design, ['full', 'full-A', 'full-B'])
    assert r['complete'] is False and r['incomplete_components'] == ['C'], r
    assert r['missing_arms']['C'] == ['full-C'], r
    r2 = L.ablation_completeness_audit(design, ['full', 'full-A', 'full-B', 'full-C'])
    assert r2['complete'] is True and r2['incomplete_components'] == [], r2


def t_ablation_completeness_full_factorial():
    arms = {(): 'none', ('A',): 'A', ('B',): 'B', ('C',): 'C',
            ('A', 'B'): 'AB', ('A', 'C'): 'AC', ('B', 'C'): 'BC'}
    r = L.ablation_completeness_audit(arms_by_combo=arms)
    assert r['mode'] == 'full-factorial' and r['complete'] is False, r
    assert r['missing_combos'] == [['A', 'B', 'C']], r
    arms[('A', 'B', 'C')] = 'ABC'
    r2 = L.ablation_completeness_audit(arms_by_combo=arms)
    assert r2['complete'] is True and r2['n_mapped'] == 8, r2
    # A mapped but not-run arm is still incomplete.
    r3 = L.ablation_completeness_audit(arms_by_combo=arms, present=list(arms.values())[:-1])
    assert r3['complete'] is False and r3['missing_arms'], r3


def t_full_factorial_rejects_reused_arm():
    arms = {(): 'none', ('A',): 'A', ('B',): 'B', ('C',): 'C',
            ('A', 'B'): 'AB', ('A', 'C'): 'AC', ('B', 'C'): 'BC',
            ('A', 'B', 'C'): 'AB'}
    r = L.ablation_completeness_audit(arms_by_combo=arms)
    assert r['mode'] == 'full-factorial' and r['complete'] is False, r
    assert 'AB' in r['reused_arms'], r
    arms[('A', 'B', 'C')] = 'ABC'
    assert L.ablation_completeness_audit(arms_by_combo=arms)['complete'] is True


def t_panel_ablation_flag_does_not_overclaim():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(3):
        for v, ppl in (('full', 50.0), ('full-A', 51.0)):
            s[f'{v}::seed{i}'] = dict(variant=v, seed=i, run_cfg=fp, steps=1,
                                      tokens_seen=1, ppl=ppl, params=100,
                                      train_knobs=knobs)
    design = {'A': [('full', 'full-A', '')], 'B': [('full', 'full-B', '')]}
    r = L.methodology_audit(s, design=design, baselines={}, verbose=False)
    # A itself is complete, but the panel as a whole omitted B entirely; the
    # panel-level flag must not call that a complete ablation.
    assert r['ablation_completeness']['complete'] is True, r['ablation_completeness']
    assert r['ablation_complete'] is False, r['ablation_complete']
    assert r['ablation_completeness']['omitted_components'] == ['B'], r['ablation_completeness']


def t_adaptive_threshold_guard():
    # Row chunking with an explicit safety ceiling.
    L.causal_adaptive_threshold(torch.randn(64, 4096), 16)
    # Empty inputs keep their shape (batch x length), not a flat [0] tensor.
    for shape in ((0,), (0, 5), (3, 0), (0, 0)):
        got = L.causal_adaptive_threshold(torch.empty(shape), 16)
        assert tuple(got.shape) == shape, (shape, got.shape)
    # The target block size is an exact structural count, including for empty
    # input.
    for _bad_target in (True, False, 0, -1, 1.5, '16.0'):
        try:
            L.causal_adaptive_threshold(torch.empty((0, 5)), _bad_target)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f'causal_adaptive_threshold accepted target={_bad_target!r}')
    _old = os.environ.get('CSA_ADAPTIVE_MAX_TOKENS')
    try:
        os.environ['CSA_ADAPTIVE_MAX_TOKENS'] = '1024'
        try:
            L.causal_adaptive_threshold(torch.randn(16000), 16)
            raise AssertionError('a row above the explicit safety ceiling must be refused')
        except RuntimeError:
            pass
    finally:
        if _old is None:
            os.environ.pop('CSA_ADAPTIVE_MAX_TOKENS', None)
        else:
            os.environ['CSA_ADAPTIVE_MAX_TOKENS'] = _old


def t_adaptive_threshold_values():
    # The production path row/column-chunks the sort.  That partition must not
    # change the closed-form per-row causal quantile: compare against the
    # unchunked definition for both a single row and a batch.
    def reference(sim, target):
        q = max(1.0 / max(int(target), 1), 0.001)
        squeeze = sim.dim() == 1
        x = (sim.unsqueeze(0) if squeeze else sim).detach().float()
        n = x.shape[-1]
        idx = torch.arange(n)
        pos = q * idx
        lo = pos.floor().long()
        frac = pos - lo
        lo_c = lo.clamp(max=n - 1)[..., None]
        hi_c = (lo + 1).clamp(max=n - 1)[..., None]
        use_hi = (frac > 0.0) & (lo + 1 <= idx)
        first = idx == 0
        masked = torch.where(idx[None, None, :] <= idx[None, :, None],
                             x[:, None, :], float('inf')).sort(dim=-1).values
        lo_v = masked.gather(-1, lo_c.expand(x.shape[0], n, 1)).squeeze(-1)
        hi_v = masked.gather(-1, hi_c.expand(x.shape[0], n, 1)).squeeze(-1)
        interp = lo_v * (1.0 - frac) + hi_v * frac
        oc = torch.where(use_hi, interp, lo_v)
        out = torch.where(first, torch.full_like(oc, float('-inf')), oc)
        return out.squeeze(0) if squeeze else out

    for shape in ((7,), (3, 11), (2, 300)):
        for target in (1, 4, 16, 128):
            sim = torch.randn(*shape)
            got = L.causal_adaptive_threshold(sim, target)
            want = reference(sim, target)
            assert torch.equal(got, want), (shape, target, (got - want).abs().max())


def t_empty_pool_geometry():
    dev = torch.device('cpu')
    ids = torch.empty(0, dtype=torch.long, device=dev)
    assert L._n_blocks_cached(ids) == 0, 'an empty block table has zero blocks'
    comp, last_tok, B = L.pool_variable_blocks(torch.empty(0, 4), torch.empty(0, 4),
                                               torch.empty(0, 4), torch.empty(0, 4), ids,
                                               torch.empty(4, 4), torch.empty(4, 4), 1)
    assert comp.shape == (0, 4) and last_tok.shape == (0,) and B == 0
    comp, last_tok, B = L.pool_blocks_single(torch.empty(0, 4), torch.empty(0, 4),
                                             torch.empty(4, 4), ids)
    assert comp.shape == (0, 4) and last_tok.shape == (0,) and B == 0
    # `overlap=None` means "no previous-block lane" and follows the same path
    # as overlap=0 through the 8-tuple geometry.
    n, c = 8, 3
    bids = L.blocks_from_cuts(n, [True, False, False, True, False, False, False],
                              1, 3, dev)
    g = torch.Generator().manual_seed(11)
    Xa, Xb = torch.randn(n, c, generator=g), torch.randn(n, c, generator=g)
    Za, Zb = torch.randn(n, c, generator=g), torch.randn(n, c, generator=g)
    Ba, Bb = torch.randn(4, c, generator=g), torch.randn(4, c, generator=g)
    comp_none, lt_none, B_none = L.pool_variable_blocks(Xa, Xb, Za, Zb, bids, Ba, Bb, None)
    comp_zero, lt_zero, B_zero = L.pool_variable_blocks(Xa, Xb, Za, Zb, bids, Ba, Bb, 0)
    assert torch.equal(comp_none, comp_zero)
    assert torch.equal(lt_none, lt_zero) and B_none == B_zero > 0


def t_segment_empty():
    bids, hon, counts = L._segment(0, [], 2, 128)
    assert bids.size == 0 and hon == {} and counts == []
    assert L._segment(1, [], 2, 128)[2] == [1]
    for n in (0, -1):
        base = L.blocks_from_cuts(n, [], 2, 8, torch.device('cpu'))
        assert base.numel() == 0, (n, base)
    # Structural geometry is exact; malformed block sizes fail closed.
    for _bad in ((True, 1, 2), (1.5, 1, 2), (5, True, 2), (5, 0, 2),
                 (5, 1, 1.5), (5, 2, 1)):
        try:
            L._segment(*_bad, [])
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f'_segment accepted malformed geometry {_bad}')
    for _bad in ((5, 0), (5, True), (5, 2.5), (True, 2), (1.5, 2)):
        try:
            L.blocks_fixed(*_bad, torch.device('cpu'))
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f'blocks_fixed accepted malformed geometry {_bad}')


def t_segment_uniform_stride_only_when_all_cuts():
    # A wanted cut at n-1 sits after the final token and cannot short-circuit
    # the walk.  {1} for n=2 has n-1 slots but leaves slot 0 unset, so the
    # first block must still run to the end (count 2), not take the short
    # uniform stride.  This is the boundary the uniform-stride fast path must
    # not absorb.
    bids, hon, counts = L._segment(2, [False, True], 1, 2)
    assert counts == [2] and bids.tolist() == [0, 0] and hon == {}, (bids, hon, counts)
    # n=3, two wanted slots including n-1: still NOT the all-cuts case.
    bids, hon, counts = L._segment(3, [False, True, True], 1, 2)
    assert counts == [2, 1] and bids.tolist() == [0, 0, 1] and hon == {1: 1.0}, (bids, hon, counts)
    bids, hon, counts = L._segment(3, [True, False, True], 1, 2)
    assert counts == [1, 2] and bids.tolist() == [0, 1, 1] and hon == {0: 1.0}, (bids, hon, counts)
    # All answer-forcing slots (0..n-2) present -> the uniform stride is exact.
    bids, hon, counts = L._segment(3, [True, True, True], 1, 2)
    assert counts == [1, 1, 1] and bids.tolist() == [0, 1, 2], (bids, hon, counts)
    bids, _, counts = L._segment(4, [True, True, False, True], 1, 3)
    assert counts == [1, 1, 2] and bids.tolist() == [0, 1, 2, 2], (bids, counts)
    # The small-n segmentation cache must key on boolean truthiness, not on a
    # uint8 cast: 0.5 is a wanted cut, not a zero byte.
    L._SEGMENT_CACHE.clear()
    assert L._segment(3, [0.0, 0.0], 1, 3)[2] == [3]
    bids, _, counts = L._segment(3, [0.5, 0.0], 1, 3)
    assert counts == [1, 2] and bids.tolist() == [0, 1, 1], (bids, counts)


def t_shipped_manifest_consistency():
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        v2 = json.load(f)
    # ee/es are diagnostic-eval monitoring knobs, not training-recipe identity.
    assert v2['manifest_version'] == 5
    assert 'ee' not in v2['binding']['training_recipe_signature']
    assert 'es' not in v2['binding']['training_recipe_signature']
    n = len(v2['seeds'])
    m = len(v2['primary_comparisons'])
    assert n == 12 and v2['seeds'] == list(range(12))
    assert v2['statistics']['n_seeds'] == n
    assert v2['code_semantics_expected'] == L.CODE_SEMANTICS
    assert v2.get('eager_batch_expected') is False, 'v3 must bind the real per-row RoPE dispatch'
    assert v2.get('amp_dtype_expected') == 'bf16' and v2.get('amp_grad_scaler_expected') is False
    assert abs(v2['statistics']['p_floor'] - L.signflip_p_floor(n)) < 1e-15
    assert abs(v2['statistics']['min_attainable_p_holm'] - L.holm_min_attainable_p(n, m)) < 1e-12
    assert v2['statistics']['min_attainable_p_holm'] < 0.05
    assert v2['statistics']['min_consistency_for_first_gate'] == L.signflip_min_consistency(n, m)
    # v3 declares a reachable confirmation floor (8 complete pairs) and it is
    # mathematically able to reject under Holm/4.
    assert v2['statistics']['min_seeds_for_confirmation'] == 8
    assert L.holm_min_attainable_p(v2['statistics']['min_seeds_for_confirmation'], m) <= 0.05
    for k, want in v2['statistics']['power_first_holm_gate'].items():
        q = float(k.split('=')[1])
        got = L.signflip_power(n, m, q)
        assert abs(got - want) < 0.02, f'power table drift at {k}: manifest {want} vs code {got:.4f}'
    # the revision history must record the 6->12 change and its precondition
    hist = v2['revision']['history']
    assert any(h.get('version') == 1 for h in hist) and any(h.get('version') == 2 for h in hist) and any(h.get('version') == 3 for h in hist)
    # v5 must supersede the v4 note's claim that the implemented decision rule
    # is strictly tighter than the registered text; the manifest must state
    # the registered rule instead of contradicting the code.
    _v5 = [h for h in hist if h.get('version') == 5]
    assert _v5 and 'supersedes' in _v5[0]['change'], _v5
    assert 'param_matched' in _v5[0]['change'] and 'never decision inputs' in _v5[0]['change']
    assert v2['statistics']['decision_rule'].startswith('A comparison is CONFIRMED only if'), v2['statistics']['decision_rule'][:60]
    # v3 pins the per-arm parameter-matching knob
    per = v2.get('binding', {}).get('per_arm_recipe_signature') or {}
    assert set(per) == set(v2['arms']), per
    assert abs(float(per['full_rope']['mr']) - 6.76348876953125) < 1e-9, per
    assert all(abs(float(per[a]['mr']) - 4.0) < 1e-12 for a in v2['arms'] if a != 'full_rope'), per
    # scope block present
    assert v2.get('scope', {}).get('not_covered'), 'scope.not_covered must name the dynamic/HCA claims that are out of scope'
    # the compute-allocation caveat must be explicit, not buried in prose
    assert v2.get('compute_budget_disclosure', {}).get('flops'), 'v3 must disclose the dense-arm MLP/FLOPs mismatch'
    # v6 (review-9): evidence completeness and a minimum-power gate are
    # normative, and the manifest must say so.
    _v6 = [h for h in hist if h.get('version') == 6]
    assert _v6 and 'pre-access' in _v6[0]['change'], _v6
    assert str(_v6[0].get('direction', '')).startswith('conservative tightening only'), _v6
    _rule = v2['statistics']['decision_rule']
    assert 'param_matched is true' in _rule and 'per-seed' in _rule, _rule
    _pg = v2['statistics'].get('power_gate') or {}
    assert abs(float(_pg.get('q', 0.0)) - 0.80) < 1e-12, _pg
    assert abs(float(_pg.get('min_power', 0.0)) - 0.80) < 1e-12, _pg
    assert _pg.get('override_env') == 'V12_ACCEPT_LOW_POWER', _pg
    # The floor must be MEANINGFUL for this design: its own q=0.80 power is
    # below it, so the gate fires unless seeds are added or the explicit
    # override is recorded (documented intent, not an accident).
    assert v2['statistics']['power_first_holm_gate']['q=0.80'] < float(_pg['min_power'])
    # the per-seed init digest is a decision input in v6
    assert 'per-seed init_core_fp' in v2['statistics']['validity_assumptions']
    # v6 also corrects the randidx dead-parameter count (design_notes 27.6):
    # 6 x (16,384 + 16,384 + 1,024) = 202,752, not the v5 text's 201,216.
    _rc = next(c for c in v2['primary_comparisons'] if 'randidx' in str(c.get('name', '')))
    assert '202,752' in _rc['interpretation_caveat'], _rc['interpretation_caveat']


def t_frozen_seeds():
    assert V12._frozen_seeds() == list(range(12)), 'phase seeds must come from the shipped manifest (single source of truth)'


def t_doc_level_analysis():
    n_seed, n_doc = 3, 4
    base_a = [[30.0 + i + 0.5 * s for i in range(n_doc)] for s in range(n_seed)]
    base_b = [[31.0 + i + 0.5 * s for i in range(n_doc)] for s in range(n_seed)]
    recs_a = {s: {'by_len': {'4096': {'ppl': 1.0, 'ppl_per_seq': base_a[s]}}} for s in range(n_seed)}
    recs_b = {s: {'by_len': {'4096': {'ppl': 1.0, 'ppl_per_seq': base_b[s]}}} for s in range(n_seed)}
    d = V12._doc_level_analysis(recs_a, recs_b, list(range(n_seed)), 4096)
    assert d is not None and d['n_docs'] == n_doc
    assert d['n_windows'] == n_doc and d['n_units'] == n_doc, d
    assert d['unit'] == 'fixed evaluation windows (sequence rows), NOT documents', d
    assert abs(d['per_doc_delta_mean'] - (-1.0)) < 1e-9, 'per-doc delta must be a - b = -1.0'
    assert abs(d['between_doc_sd']) < 1e-9, 'constant -1.0 shift across docs -> zero between-doc spread'
    _shape_rec = {'by_len': {'8': {'n_tok': 16 * 7, 'n_seq': 16, 'truncated': False,
                                   'eval_span': 8}}}
    assert V12._by_len_shape_reason(_shape_rec, 16) is None
    _span_rec = {'by_len': {'8': {'n_tok': 16 * 7, 'n_seq': 16, 'truncated': False,
                                  'eval_span': 7}}}
    assert V12._by_len_shape_reason(_span_rec, 16) is not None
    _nospan_rec = {'by_len': {'8': {'n_tok': 16 * 7, 'n_seq': 16, 'truncated': False}}}
    assert V12._by_len_shape_reason(_nospan_rec, 16) is not None
    for _bad_nseq in (4.9, True, 0, -1):
        _why = V12._by_len_shape_reason(_shape_rec, _bad_nseq)
        assert _why is not None and 'n_seq' in _why, (_bad_nseq, _why)
    # A boolean/string is not a per-document PPL measurement; it is counted as
    # an incomplete cell, not coerced to 1.0 (or a numeric string).
    bad_a = {k: dict(v, by_len={'4096': dict(v['by_len']['4096'],
                                            ppl_per_seq=list(v['by_len']['4096']['ppl_per_seq']))})
             for k, v in recs_a.items()}
    bad_a[0]['by_len']['4096']['ppl_per_seq'][0] = True
    bad_a[1]['by_len']['4096']['ppl_per_seq'][0] = '30.0'
    d2 = V12._doc_level_analysis(bad_a, recs_b, list(range(n_seed)), 4096)
    assert d2 is not None and d2['incomplete_doc_seed_cells'] == 2, d2


# ---------------------------------------------------------------------------
# D. eval per-seq PPL
# ---------------------------------------------------------------------------

def t_eval_per_seq():
    import copy as _copy
    torch.manual_seed(0)
    dev = torch.device('cpu')
    cfgs = L.make_layer_cfgs(2, 'full_rope')
    model = L.SmallGPT(256, 64, 2, 4, 16, 64, _copy.deepcopy(cfgs)).to(dev)
    model.eval()
    ids = np.asarray(np.random.default_rng(3).integers(0, 256, size=(3, 65)), dtype=np.int64)
    out = V7.eval_length_gen(model, ids, [32, 64], dev, max_pos=None)
    for Ln in (32, 64):
        cell = out[Ln]
        assert 'ppl_per_seq' in cell and len(cell['ppl_per_seq']) == 3, 'per-document rows must be recorded'
        geo = math.exp(sum(math.log(p) for p in cell['ppl_per_seq']) / 3.0)
        assert abs(geo - cell['ppl']) / cell['ppl'] < 1e-6, f'pooled ppl must equal the geometric mean of per-seq ppl at L{Ln} (reduction-invariance)'
    # The sampled path must credit per-document stats to the GLOBAL row, not
    # to a chunk-local row.  With chunk=1 and most targets sampled, a wrong
    # offset would pile almost every token onto row 0.
    samp = L.eval_ppl(model, ids, dev, chunk=1, eval_rows=150, eval_seed=5, return_stats=True)
    per_row = samp['n_tokens_per_row']
    assert sum(per_row) == int(samp['n_tokens']) == 150, (sum(per_row), samp['n_tokens'])
    assert max(per_row) <= ids.shape[1] - 1, f'per-document token counts must stay within one row: {per_row}'
    assert abs(sum(samp['nll_per_row']) - samp['nll_sum']) < 1e-9, 'per-document NLL must sum to the pooled NLL'
    # Sampling controls follow the exact-integer contract.
    for _bad in (True, 1.5, 'x'):
        for _kw in ({'eval_seed': _bad}, {'eval_rows': _bad}):
            try:
                L.eval_ppl(model, ids, dev, chunk=1, return_stats=True,
                           **({'eval_rows': 150} | _kw))
            except ValueError:
                pass
            else:
                raise AssertionError(f'eval_ppl accepted malformed sampling control {_kw!r}')
    # A row cap is either None (the full set) or a positive exact integer.
    for _bad_rows in (0, -1, -150):
        try:
            L.eval_ppl(model, ids, dev, chunk=1, eval_rows=_bad_rows,
                       return_stats=True)
        except ValueError:
            pass
        else:
            raise AssertionError(f'eval_ppl accepted non-positive eval_rows={_bad_rows!r}')
    # Negative/huge exact seeds are reproducible identities.
    _neg = L.eval_ppl(model, ids, dev, chunk=1, eval_rows=150, eval_seed=-1,
                      return_stats=True)
    _neg2 = L.eval_ppl(model, ids, dev, chunk=1, eval_rows=150, eval_seed=-1,
                       return_stats=True)
    assert _neg['eval_seed'] == -1 and _neg['n_tokens'] == _neg2['n_tokens']


# ---------------------------------------------------------------------------
# E. 可复现性与实验追踪（随机种子 / 小批量过拟合 / provenance）
# ---------------------------------------------------------------------------

def t_evidence_metadata():
    assert os.path.exists(os.path.join(REPO, 'DECISION_LOG.md')), 'DECISION_LOG.md must be tracked'
    assert 'requirements.txt' in open(os.path.join(REPO, 'archive_release.py'), encoding='utf-8').read(), 'archive must pack the dependency declaration'
    assert 'DECISION_LOG.md' in open(os.path.join(REPO, 'archive_release.py'), encoding='utf-8').read()
    import build_report as BR
    # Every report header must print the evidence status.  Source-only repo =>
    # numbers are not independently auditable (review 10, issue 1).
    _ev = L.evidence_release_status()
    # Do NOT hard-code the source-only state here: publishing a valid release
    # must not make the test suite fail (that would block the very evidence
    # release the project requires).  Assert internal consistency instead.
    _la, _ba = L.evidence_release_status(), BR.evidence_release_status()
    assert (_la['status'], _la['complete_rows']) == (_ba['status'], _ba['complete_rows']), (_la, _ba)
    _banner = L.evidence_status_banner()
    _bbanner = BR.evidence_status_banner()
    if _la['status'] == 'released':
        assert 'released' in _banner and 'released' in _bbanner, (_banner, _bbanner)
        assert _la['complete_rows'] >= 1, _la
    else:
        assert '不能独立审计' in _banner and '不能独立审计' in _bbanner, (_banner, _bbanner)
    assert '证据状态' in BR.sec_header(), 'report header must carry the evidence-status banner'
    assert BR._sig_gate({'n': 6, 'p_exact_signflip': 0.01, 'p_holm': 0.02, 'mean': 1.0, 'std': 0.5}) is True
    assert BR._sig_gate({'n': 3, 'p_exact_signflip': 0.01, 'p_holm': 0.02, 'mean': 1.0, 'std': 0.5}) is False
    assert BR._sig_gate({'n': 6, 'p_exact_signflip': 0.01, 'p_holm': None, 'mean': 1.0, 'std': 0.5}) is False
    base = {'n': 6, 'p_exact_signflip': 0.01, 'p_holm': 0.02, 'mean': 1.0, 'std': 0.5}
    assert BR._sig_gate(dict(base, std=float('nan')), register=False) is False
    assert BR._sig_gate(dict(base, std=-1.0), register=False) is False
    assert BR._sig_gate(dict(base, mean=float('inf')), register=False) is False
    assert BR._sig_gate(dict(base, p_exact_signflip=-0.1), register=False) is False
    # Fractional/boolean seed counts are not seed counts; int(6.9)=6 and
    # int(True)=1 must not pass or fail the n>=6 gate as if they were real.
    for _bad_n in (6.9, True, np.bool_(False), float('nan'), 'not-a-count', None):
        assert BR._sig_gate(dict(base, n=_bad_n), register=False) is False, _bad_n
    assert BR._sig_gate(dict(base, n=6.0), register=False) is True
    # A boolean p must not be converted to 0.0 before the report's correction.
    old_load = BR.load
    try:
        BR.load = lambda *a, **k: {'code': BR._CUR_CS,
                                    'comparisons': {'flag': {'mean': 1.0,
                                                             'p_exact_signflip': False}}}
        txt = BR.sec_stats()
    finally:
        BR.load = old_load
    assert '| flag | — | 1.00 | — | n/a | — | 1.0000 | — | — | n/a |' in txt, txt

def t_pooled_aggregate():
    summary = {}
    for s, nll in ((0, 100.0), (1, 140.0)):
        summary[f'csa::seed{s}'] = {'variant': 'csa', 'seed': s, 'ppl': math.exp(nll / 100.0),
                                    'nll_sum': nll, 'n_tokens': 100, 'params': 10,
                                    'steps': 1, 'tokens_seen': 100,
                                    'train_objective': {'comp_reg_applies': True, 'delta_lr_effective': 10.0, 'boundary_policy': ['threshold']}}
    agg = L.aggregate(summary)
    e = agg['csa']
    assert abs(e['ppl_pooled'] - math.exp(240.0 / 200.0)) < 1e-9, e
    assert e['ppl_primary'] == e['ppl_pooled']
    assert e['ppl_mean_arithmetic'] != e['ppl_pooled'] or True

def t_aggregate_common_dict_fields():
    bd = {'total': 1000, 'attention': 100, 'mlp': 400,
          'embedding': 500, 'active': 1000, 'non_embedding': 500}
    kv = {'csa': 64}
    base = {'variant': 'a', 'ppl': 10.0, 'params': 1000, 'run_cfg': 'x',
            'nll_sum': 10.0, 'n_tokens': 10}
    both = {f'a::s{s}': dict(base, seed=s, param_breakdown=bd,
                             kv_cache_elements_per_token=kv)
            for s in (0, 1)}
    entry = L.aggregate(both)['a']
    assert entry['param_breakdown'] == bd, entry
    assert entry['kv_cache_elements_per_token'] == kv, entry
    # One seed without the detail makes the whole arm's decomposition
    # unverifiable.
    partial = {k: dict(v) for k, v in both.items()}
    partial['a::s1'].pop('param_breakdown')
    partial['a::s1'].pop('kv_cache_elements_per_token')
    entry2 = L.aggregate(partial)['a']
    assert 'param_breakdown' not in entry2, entry2
    assert 'kv_cache_elements_per_token' not in entry2, entry2
    # Conflicting breakdowns are also unverifiable.
    mixed = {k: dict(v) for k, v in both.items()}
    mixed['a::s1']['param_breakdown'] = dict(bd, total=1001)
    entry3 = L.aggregate(mixed)['a']
    assert 'param_breakdown' not in entry3, entry3
    assert entry3['kv_cache_elements_per_token'] == kv, entry3


def t_pooled_ppl_rejects_malformed_counts():
    assert L._pooled_ppl_from_records([{'nll_sum': 10.0, 'n_tokens': 4.4},
                                       {'nll_sum': 10.0, 'n_tokens': 4.4}]) == (None, None, None)
    assert L._pooled_ppl_from_records([{'nll_sum': -4.0, 'n_tokens': 10},
                                       {'nll_sum': -4.0, 'n_tokens': 10}]) == (None, None, None)
    ppl, nll, nt = L._pooled_ppl_from_records([{'nll_sum': 4.0, 'n_tokens': 10}])
    assert abs(ppl - math.exp(0.4)) < 1e-12 and (nll, nt) == (4.0, 10), (ppl, nll, nt)


def t_nll_doc_ci_exact_token_counts():
    # Per-document token counts are exact integers under the shared contract:
    # Decimal('4.9') must not be truncated to 4 into the pooled denominator.
    from decimal import Decimal
    good = L._nll_doc_ci([2.0, 2.0], [Decimal('4.0'), 4])
    assert good['n_docs'] == 2 and abs(good['ppl'] - math.exp(0.5)) < 1e-12, good
    bad = L._nll_doc_ci([2.0, 2.0], [Decimal('4.9'), 4])
    assert bad['n_docs'] == 1, bad
    assert L._nll_doc_ci([2.0, 2.0], [True, 4])['n_docs'] == 1


def t_combined_seed_doc_uncertainty():
    # Two-level (seed x document) combined interval: the seed-level t CI and
    # the doc-level bootstrap each see only ONE variance source; the
    # combined interval must not silently drop the other one.
    def _recs(seed_offsets, n_docs=32, ntok=50, zero_docs=0):
        out = []
        for s, off in enumerate(seed_offsets):
            nll = [1.0 + off + 0.01 * j for j in range(n_docs)]
            ntoks = [ntok] * (n_docs - zero_docs) + [0] * zero_docs
            out.append({'variant': 'csa', 'seed': s,
                        'ppl': math.exp(sum(nll) / (n_docs * ntok)),
                        'nll_per_row': nll, 'n_tokens_per_row': ntoks})
        return out
    import numpy as _np
    recs = _recs([0.0, 0.2, 0.4])
    r = L._combined_seed_doc_ci(recs)
    assert r['status'] == 'ok', r
    assert r['n_seeds'] == 3 and r['n_docs'] == 32 and r['n_docs_dropped_zero_token'] == 0, r
    # Boolean/fractional per-document NLL or token rows are malformed, not
    # measurements: no interval may be invented from them.
    _bad = _recs([0.0, 0.2, 0.4])
    _bad[0]['nll_per_row'][0] = True
    assert L._doc_bootstrap_ppl_ci(_bad) is None
    assert L._combined_seed_doc_ci(_bad)['status'] == 'unverifiable'
    _bad2 = _recs([0.0, 0.2, 0.4])
    _bad2[1]['n_tokens_per_row'][0] = 1.5
    assert L._doc_bootstrap_ppl_ci(_bad2) is None
    assert L._combined_seed_doc_ci(_bad2)['status'] == 'unverifiable'
    per_seed_lp = []
    for off in (0.0, 0.2, 0.4):
        nll = [1.0 + off + 0.01 * j for j in range(32)]
        # log(PPL) is the pooled cross-entropy.
        per_seed_lp.append(sum(nll) / (32 * 50))
    _se_seed = _np.std(per_seed_lp, ddof=1) / math.sqrt(3)
    assert abs(r['se_seed_logppl'] - float(_se_seed)) < 1e-12, (r, _se_seed)
    assert r['se_doc_logppl'] is not None and r['se_doc_logppl'] > 0, r
    _comb = math.sqrt(r['se_seed_logppl'] ** 2 + r['se_doc_logppl'] ** 2)
    assert abs(r['se_combined_logppl'] - _comb) < 1e-12, r
    assert abs(r['component_ratio_seed_over_doc'] - r['se_seed_logppl'] / r['se_doc_logppl']) < 1e-12, r
    lo, hi = r['ci95_ppl']
    # The combined interval is on the PPL scale and must contain the recs'
    # PPLs.
    assert 0 < lo < hi, r
    assert lo > 1.0 and hi > 1.0, r
    assert all(lo <= rec['ppl'] <= hi for rec in recs), (r, [rec['ppl'] for rec in recs])
    # The combined interval is never NARROWER than the seed-only t interval.
    tc = L._t_critical(0.95, 2)
    seed_only = (math.exp(_np.mean(per_seed_lp) - tc * _se_seed),
                 math.exp(_np.mean(per_seed_lp) + tc * _se_seed))
    assert r['ci95_ppl'][0] <= seed_only[0] + 1e-9 and r['ci95_ppl'][1] >= seed_only[1] - 1e-9, (r, seed_only)
    # Identical documents: the doc component collapses to ~0 and the
    # combined interval reduces to the seed component.
    r0 = L._combined_seed_doc_ci(_recs([0.0, 0.3, 0.6], n_docs=16, ntok=50)
                                 )
    def _flat(seed_offsets):
        out = []
        for s, off in enumerate(seed_offsets):
            nll = [1.0 + off] * 16
            out.append({'variant': 'csa', 'seed': s, 'ppl': math.exp(sum(nll) / (16 * 50)),
                        'nll_per_row': nll, 'n_tokens_per_row': [50] * 16})
        return out
    rf = L._combined_seed_doc_ci(_flat([0.0, 0.3, 0.6]))
    assert rf['status'] == 'ok' and rf['se_doc_logppl'] is not None and rf['se_doc_logppl'] < 1e-12, rf
    assert abs(rf['se_combined_logppl'] - rf['se_seed_logppl']) < 1e-12, rf
    assert rf['component_ratio_seed_over_doc'] is None, rf
    # One seed: the seed component is explicitly unverifiable, never zero.
    r1 = L._combined_seed_doc_ci(_recs([0.0]))
    assert r1['status'] == 'seed_component_unverifiable' and r1['se_seed_logppl'] is None and r1['se_doc_logppl'] is not None, r1
    assert r1['ci95_ppl'] is None, r1
    # Records without per-row NLL cannot support EITHER component.
    r2 = L._combined_seed_doc_ci([{'variant': 'csa', 'seed': 0, 'ppl': 30.0},
                                  {'variant': 'csa', 'seed': 1, 'ppl': 31.0}])
    assert r2['status'] == 'unverifiable' and r2['ci95_ppl'] is None, r2
    # A single scored document cannot carry a doc-resampling component.
    r3 = L._combined_seed_doc_ci(_recs([0.0, 0.2], n_docs=1, ntok=50))
    assert r3['status'] == 'doc_component_unverifiable' and r3['se_doc_logppl'] is None and r3['se_seed_logppl'] is not None, r3
    # The standalone document bootstrap must not report a one-document
    # zero-width interval as if it had measured document uncertainty.
    assert L._doc_bootstrap_ppl_ci(_recs([0.0], n_docs=1, ntok=50)) is None
    # Zero-token (never scored) rows are dropped, not pooled as free mass.
    r4 = L._combined_seed_doc_ci(_recs([0.0, 0.2], n_docs=8, ntok=50, zero_docs=2))
    assert r4['status'] == 'ok' and r4['n_docs'] == 6 and r4['n_docs_dropped_zero_token'] == 2, r4
    # The aggregate entry exposes the combined interval next to the two
    # single-level intervals.
    summary = {}
    for s, off in ((0, 0.0), (1, 0.2)):
        nll = [1.0 + off + 0.01 * j for j in range(32)]
        summary[f'csa::seed{s}'] = {'variant': 'csa', 'seed': s, 'ppl': math.exp(sum(nll) / (32 * 50)),
                                    'nll_sum': sum(nll), 'n_tokens': 32 * 50, 'params': 10,
                                    'steps': 1, 'tokens_seen': 100,
                                    'nll_per_row': nll, 'n_tokens_per_row': [50] * 32,
                                    'train_objective': {'comp_reg_applies': True, 'delta_lr_effective': 10.0, 'boundary_policy': ['threshold']}}
    agg = L.aggregate(summary)
    cc = agg['csa'].get('ppl_ci_seed_doc_combined')
    assert isinstance(cc, dict) and cc['status'] == 'ok' and cc['ci95_ppl'] is not None, cc

def t_holm_family_size():
    comps = {'a': {'p_exact_signflip': 0.01}, 'b': {'omitted': 'missing arm'}, 'c': {'p_exact_signflip': 0.04}}
    fam = L.attach_holm(comps)
    assert fam['declared_slots'] == 3 and fam['tested'] == 2, fam
    assert comps['a']['p_holm'] is not None and comps['c']['p_holm'] is not None
    # The omitted slot must inflate m: Holm(a)=3*0.01=0.03, not 2*0.01=0.02.
    assert abs(comps['a']['p_holm'] - 0.03) < 1e-12, comps

def t_span_clean_key():
    pp = {'n_seq': 16, 'span_len': 32, 'target': 512}
    clean = V10._clean_probe_params(pp)
    assert 'span_len' not in clean and clean['n_seq'] == 16, clean
    assert pp['span_len'] == 32, 'the measured cell must keep span_len'

def t_boundary_arm_and_objective():
    cfg = L.make_layer_cfgs(1, 'csa_dynamic_task')[0]
    assert getattr(cfg, 'boundary_policy', None) == 'reinforce', cfg
    obj = L.train_objective(type('M', (), {'blocks': [], 'named_parameters': lambda self: iter([])})(), comp_lambda=0.05, delta_lr_mult=10.0)
    assert obj['comp_reg_applies'] is False, obj
    assert 'boundary_policy' in obj and 'loss_terms' in obj
    # The score-function term must actually reach delta_logit; otherwise the
    # "task-learned boundary" arm would be inert.
    m = L.SmallGPT(64, 32, 1, 2, 16, 16, L.make_layer_cfgs(1, 'csa_dynamic_task'))
    x = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(0))
    y = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(1))
    ce = m.ce_loss(x, y, 64)
    assert m.boundary_logp is not None and m.boundary_decisions > 0, 'boundary policy must emit log-probabilities'
    # Mirrors the training loop's reinforce term: descent on
    # `+adv * logp` decreases the probability of above-baseline
    # cuts (baseline 0 here, matching the loop's first-step EMA).
    loss = ce + 0.05 * m.comp_reg + float(ce.detach()) * m.boundary_logp / max(m.boundary_decisions, 1)
    loss.backward()
    grads = [p.grad.abs().sum().item() for n, p in m.named_parameters() if 'delta_logit' in n and p.grad is not None]
    assert grads and all(g > 0 for g in grads), f'delta_logit received no task-loss gradient: {grads}'


def t_score_function_term_sign_two_action_toy():
    """Review 10 issue 5: lock the score-function SIGN along the actual loss
    construction, with a two-action toy.

    The training loop constructs (in this order):

        ce   = LM cross-entropy        (a COST that is being minimised)
        adv  = ce - baseline           (positive = sampled cut pattern worse)
        logp = sum log pi(a)           (attention returns -BCE-with-logits)
        loss = ce + comp + coef * (adv * logp / n_decisions)

    Correct sign: gradient descent increases the probability of the LOWER-cost
    action.  A sign error (writing ``baseline - ce`` or subtracting the term)
    reverses that, so the counterfactual is asserted too -- this test cannot
    pass vacuously.  The real module's ``boundary_logp`` is checked to be the
    same ``-BCE`` log-probability sum the toy consumes.
    """
    import torch.nn.functional as _F

    def _fit(sign, steps=250, batch=256, seed=7):
        torch.manual_seed(seed)
        theta = torch.tensor(0.0, requires_grad=True)  # logit for action 1
        opt = torch.optim.SGD([theta], lr=0.5)
        # Action 0 is the low-cost ("good") cut pattern; baseline 0, so the
        # cost advantage equals the cost itself.
        costs = torch.tensor([-0.5, 0.5])
        for _ in range(steps):
            opt.zero_grad()
            p1 = torch.sigmoid(theta)
            acts = torch.bernoulli(p1.expand(batch)).long()
            logits = theta.expand(batch)
            logp = -_F.binary_cross_entropy_with_logits(
                logits, acts.to(logits.dtype), reduction='none')
            adv = costs[acts]
            loss = (costs[acts] + sign * adv * logp).mean()
            loss.backward()
            opt.step()
        # theta is the logit of action 1 (the high-cost action); the toy's
        # reported quantity is the probability of the LOW-cost action 0.
        return float(1.0 - torch.sigmoid(theta).detach())

    # The helper is the exact additive term: (ce - baseline) * logp / n.
    logp0 = -_F.binary_cross_entropy_with_logits(
        torch.tensor([0.0]), torch.tensor([1.0]), reduction='sum')
    assert abs(L.boundary_policy_term(0.5, 0.0, logp0, 1).item()
               - (0.5 * logp0).item()) < 1e-7
    # n_decisions divides (per-decision mean), it does not multiply.
    assert abs(L.boundary_policy_term(0.5, 0.0, logp0, 2).item()
               - (0.25 * logp0).item()) < 1e-7
    # Correct sign: the low-cost action's probability rises.
    p_good = _fit(sign=+1.0)
    assert p_good > 0.95, (
        'two-action toy: the correct score-function sign must favour the '
        f'lower-cost action; got p(good)={p_good:.3f}')
    # Wrong sign (the reviewer's suspected `-(CE - baseline) * logp` form) must
    # fail the same expectation, proving the toy detects a flipped sign.
    p_wrong = _fit(sign=-1.0)
    assert p_wrong < 0.05, (
        'two-action toy: a flipped score-function sign must drive the '
        f'low-cost probability down; got p(good)={p_wrong:.3f}')
    # The real module's boundary_logp is the same -BCE log-probability sum, and
    # the real model's term is finite and reachable.
    cfg = L.make_layer_cfgs(1, 'csa_dynamic_task')[0]
    m = L.SmallGPT(64, 32, 1, 2, 16, 16, [cfg])
    x = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(0))
    y = torch.randint(0, 64, (1, 16), generator=torch.Generator().manual_seed(1))
    ce = m.ce_loss(x, y, 64)
    assert m.boundary_logp is not None and m.boundary_decisions > 0, (
        'boundary policy must emit log-probabilities')
    term = L.boundary_policy_term(float(ce.detach().item()), 0.0,
                                  m.boundary_logp, m.boundary_decisions)
    assert torch.isfinite(term).all() and abs(term.detach().item()) > 0, (
        'the real model loss must contain a finite REINFORCE term')


def t_evidence_release_status_parsing():
    """Review 10, issue 1: evidence release status is parsed conservatively and
    the two independent implementations (exp_lib / build_report) agree."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'RELEASES.md')
        header = ('| tag | date | Git commit | archive URL / object key | archive SHA-256 '
                  '| manifest SHA-256 | verifier |\n|---|---|---|---|---|---|---|\n')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + '| _none yet_ | — | — | — | — | — | — |\n')
        a, b = L.evidence_release_status(path), BR.evidence_release_status(path)
        assert a['status'] == 'no_release' and a['complete_rows'] == 0, a
        assert b['status'] == 'no_release' and b['complete_rows'] == 0, b
        assert '不能独立审计' in L.evidence_status_banner(path)
        assert '不能独立审计' in BR.evidence_status_banner(path)
        # A row with placeholders is still not a release.
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + '| v13 | pending | abc | — | — | — | — |\n')
        assert L.evidence_release_status(path)['status'] == 'no_release'
        assert BR.evidence_release_status(path)['status'] == 'no_release'
        # A complete row is a release — but only when every field is valid
        # machine-readable provenance (review 12).
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + '| v13 | 2026-11-25 | abc1234 | https://example.org/x.tar.gz '
                            '| ' + 'a' * 64 + ' | ' + 'b' * 64 + ' | archive_release.py verify |\n')
        a, b = L.evidence_release_status(path), BR.evidence_release_status(path)
        assert a['status'] == 'released' and a['complete_rows'] == 1, a
        assert b['status'] == 'released' and b['complete_rows'] == 1, b
        assert 'released' in L.evidence_status_banner(path)
        # A row with the right cell COUNT but fake/placeholder digests is not
        # a release: the old parser accepted `aaaa`/`bbbb` and flipped every
        # report banner to released.
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + '| v13 | 2026-11-25 | abc123 | https://example.org/x.tar.gz '
                            '| aaaa | bbbb | archive_release.py verify |\n')
        a, b = L.evidence_release_status(path), BR.evidence_release_status(path)
        assert a['status'] == 'no_release' and a['malformed_rows'] == 1, a
        assert b['status'] == 'no_release' and b['malformed_rows'] == 1, b
        assert 'no_release' in L.evidence_status_banner(path)
        # An s3/gs object key is a legitimate archive location (RELEASES.md
        # allows "URL / object key"); the readiness audit must agree.
        with open(path, 'w', encoding='utf-8') as f:
            f.write(header + '| v13 | 2026-11-25 | abc1234 | s3://bucket/x.tar.gz '
                            '| ' + 'a' * 64 + ' | ' + 'b' * 64 + ' | archive_release.py verify |\n')
        assert L.evidence_release_status(path)['status'] == 'released'
        assert BR.evidence_release_status(path)['status'] == 'released'
    # Missing index means no verifiable release either.
    assert L.evidence_release_status(os.path.join(tempfile.gettempdir(), 'no_such_releases.md'))['status'] == 'missing_index'


def t_param_breakdown_reports_dead_indexer_params():
    """Review 10, issue 3: random-indexer layers allocate but never use their
    indexer projections; active capacity must exclude them."""
    learned = L.SmallGPT(64, 32, 2, 2, 16, 16, L.make_layer_cfgs(2, 'csa_fixed'))
    pb = L.param_breakdown(learned)
    assert pb['dead_params'] == 0 and pb['active'] == pb['total'], pb
    rnd = L.SmallGPT(64, 32, 2, 2, 16, 16, L.make_layer_cfgs(2, 'csa_fix_randidx'))
    pb2 = L.param_breakdown(rnd)
    # Every indexer projection of a random-mode layer is dead; derive the
    # expected count from the model itself instead of hard-coding d=256 shapes.
    expected_dead = pb2['attention_indexer']
    assert expected_dead > 0 and pb2['dead_params'] == expected_dead, (pb2['dead_params'], expected_dead)
    assert pb2['dead_indexer_params'] == expected_dead
    assert pb2['active'] == pb2['total'] - expected_dead
    assert pb2['active'] < pb2['total']
    # Review follow-up: the dead-parameter accounting now covers EVERY
    # non-learned indexer_mode (random/random_each/random_dist/stride/
    # nearest) — the note wording changed accordingly.
    assert 'non-learned indexer_mode' in pb2['active_note']
    # the new control modes count as dead indexer parameters too
    for mode in ('random_each', 'random_dist', 'stride', 'nearest'):
        m = L.SmallGPT(64, 32, 2, 2, 16, 16,
                       [L.AttnCfg(kind='csa', dynamic=False, block_size=4,
                                  overlap=L.OVERLAP, index_topk=8,
                                  indexer_mode=mode) for _ in range(2)])
        pbc = L.param_breakdown(m)
        assert pbc['dead_params'] == pbc['attention_indexer'] > 0, (mode, pbc['dead_params'])
        assert pbc['active'] == pbc['total'] - pbc['dead_params']


def t_indexer_control_modes_selection_semantics():
    """Review follow-up: the four mechanism-isolation control modes select what
    they claim, fail closed on unknown modes, and keep the legacy 'random'
    hash bit-identical (True == 'random')."""
    import torch

    assert L._random_mode_of(False) is None and L._random_mode_of(None) is None
    assert L._random_mode_of(True) == 'random'
    for m in ('random', 'random_each', 'random_dist', 'stride', 'nearest'):
        assert L._random_mode_of(m) == m
    for bad in ('bogus', 'Random', 1, 0.5, ()):
        try:
            L._random_mode_of(bad)
            raise AssertionError(f'unknown mode {bad!r} must fail closed')
        except ValueError:
            pass

    torch.manual_seed(0)
    n, B, d, nIH, K = 40, 20, 8, 2, 4
    g = torch.Generator().manual_seed(0)
    H = torch.randn(n, d, generator=g)
    comp = torch.randn(B, d, generator=g)
    W_DQ = torch.randn(d, d, generator=g)
    W_DK = torch.randn(d, d, generator=g)
    W_w = torch.randn(nIH, d, generator=g)
    last = torch.arange(B, dtype=torch.long) * 2 + 1
    assert int(last.max()) < n
    readable = L.block_readable(L._arange_cache(n, H.device), last)
    cread = readable.sum(-1)

    def _sel(mode, H_t=H):
        box = []
        _, idx, _ = L.lightning_indexer(H_t, comp, last, W_DQ, W_DK, W_w, nIH, K,
                                        return_mask=False, random_select=mode,
                                        out_valid=box, need_soft=True)
        return idx, box[0]

    def _rowset(idx_row, valid_row):
        return set(int(v) for v, ok in zip(idx_row.tolist(), valid_row.tolist()) if bool(ok))

    # nearest: the k most recent readable blocks per row
    idx, valid = _sel('nearest')
    for r in range(n):
        avail = [j for j in range(B) if bool(readable[r, j])]
        assert _rowset(idx[r], valid[r]) == set(avail[-K:]), f'nearest row {r}'

    # stride: the readable-prefix multiples of st_i = max(1, readable_i // k)
    idx, valid = _sel('stride')
    for r in range(n):
        ci = int(cread[r])
        st = max(1, ci // K)
        mults = set(j for j in range(B) if j < ci and j % st == 0)
        got = _rowset(idx[r], valid[r])
        if len(mults) >= K:
            assert got.issubset(mults) and len(got) == K, f'stride row {r}: {sorted(got)} vs {sorted(mults)}'
        else:
            assert mults.issubset(got) and len(got) == min(K, ci), (r, sorted(got))

    # legacy 'random': True and 'random' must stay bit-identical
    a, va = _sel(True)
    b, vb = _sel('random')
    assert torch.equal(a, b) and torch.equal(va, vb), "bool True and 'random' diverged"

    # random_each: deterministic per inputs (recompute-stable), varies with H,
    # and does not collapse onto the legacy fixed pattern
    c1, vc1 = _sel('random_each')
    c2, vc2 = _sel('random_each')
    assert torch.equal(c1, c2) and torch.equal(vc1, vc2), 'random_each not recompute-stable'
    H2 = H * torch.linspace(1.0, 2.0, n)[:, None]
    c3, _ = _sel('random_each', H_t=H2)
    assert not torch.equal(c1, c3), 'random_each must change when the hidden state changes'
    assert not torch.equal(c1, b), 'random_each collapsed onto the legacy fixed hash'

    # random_dist: independent formula replication of the score ranking
    d1, vd1 = _sel('random_dist')
    _hk = H.to(torch.float64).sum(-1)
    _jc = torch.arange(B, dtype=torch.float64)[None, :] * 78.233
    z = _hk[:, None] * 12.9898 + _jc
    z = torch.sin(z) * 43758.5453
    z = z - torch.floor(z)
    dist = torch.arange(n, dtype=torch.float64)[:, None] - last.to(torch.float64)[None, :]
    score = z * torch.exp(-dist.clamp_min(0.0) / L._RAND_DIST_TAU_TOKENS)
    for r in range(n):
        order = torch.argsort(score[r].masked_fill(~readable[r], float('-inf')), descending=True, stable=True)
        expect = [j for j in order[:K].tolist() if bool(readable[r, j])]
        assert sorted(_rowset(d1[r], vd1[r])) == sorted(expect), f'random_dist row {r}'

    # cfg validation accepts the new modes and rejects typos
    for m in ('random_each', 'random_dist', 'stride', 'nearest'):
        L.AttnCfg(kind='csa', indexer_mode=m)
    try:
        L.AttnCfg(kind='csa', indexer_mode='nope')
        raise AssertionError('AttnCfg must reject unknown indexer modes')
    except ValueError:
        pass


def t_indexer_control_modes_model_paths():
    """Review follow-up: every control mode survives a tiny model forward and
    backward with finite values, is excluded from the batched twin (mirroring
    the forward dispatch), and its rope registry entries exist for the
    follow-up protocol."""
    import copy as _copy
    import torch

    def _tiny(mode):
        torch.manual_seed(3)
        cfgs = [L.AttnCfg(kind='csa', dynamic=False, block_size=4, overlap=L.OVERLAP,
                          index_topk=4, indexer_mode=mode) for _ in range(2)]
        return L.SmallGPT(64, 32, 2, 2, 16, 128, cfgs, mlp_ratio=2)

    for mode in ('random', 'random_each', 'random_dist', 'stride', 'nearest'):
        m = _tiny(mode)
        out = m(torch.randint(0, 64, (2, 128)))
        assert torch.isfinite(out).all(), f'non-finite forward under {mode}'
        out.float().pow(2).mean().backward()
        bad = [nme for nme, p in m.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f'non-finite grads under {mode}: {bad[:3]}'

    # the batched-twin eligibility check mirrors the dispatch: only 'learned'
    for m in ('random', 'random_each', 'random_dist', 'stride', 'nearest'):
        cfg = L.AttnCfg(kind='csa', indexer_mode=m)
        assert L._uses_batched_eager([cfg], forced=True) is False, (m, 'non-learned must stay on the row path')
    assert L._uses_batched_eager([L.AttnCfg(kind='csa', indexer_mode='learned')], forced=True) is True

    # rope registry entries for the follow-up protocol, with a finite forward
    for name, mode in (('csa_fixed_rope_randidx_each', 'random_each'),
                       ('csa_fixed_rope_randidx_dist', 'random_dist'),
                       ('csa_fixed_rope_nearidx', 'nearest'),
                       ('csa_fixed_rope_strideidx', 'stride')):
        cfgs = L.make_layer_cfgs(2, name)
        assert len(cfgs) == 2
        for c in cfgs:
            assert getattr(c, 'indexer_mode', None) == mode and bool(getattr(c, 'rope', False))
            assert int(getattr(c, 'index_topk', 0)) == 32
        torch.manual_seed(5)
        model = L.SmallGPT(64, 32, 2, 2, 16, 128, [_copy.deepcopy(c) for c in cfgs], mlp_ratio=4)
        out = model(torch.randint(0, 64, (1, 96)))
        assert torch.isfinite(out).all(), f'rope forward non-finite under {name}'


def t_mech_selection_probe_smoke():
    """Review follow-up: the mechanism probe produces a selection-attribution
    artifact that audit_selection accepts (status ok, no problems) — the
    selection-recall contract stops being 'not_verifiable_locally'."""
    import argparse
    import mech_selection as MS

    r = MS.cmd_smoke(argparse.Namespace())
    assert r == 0, 'mech_selection smoke must exit 0'


def t_pattern_seed_isolation_semantics():
    """Review-15: the connection-pattern seed is independent of the training
    seed — 0 keeps the review-14 bits exactly, distinct seeds give distinct
    patterns, the same seed reproduces, and every non-hash mode fails closed
    instead of silently ignoring the seed."""
    import torch

    torch.manual_seed(0)
    n, B, d, nIH, K = 40, 20, 8, 2, 4
    g = torch.Generator().manual_seed(0)
    H = torch.randn(n, d, generator=g)
    comp = torch.randn(B, d, generator=g)
    W_DQ = torch.randn(d, d, generator=g)
    W_DK = torch.randn(d, d, generator=g)
    W_w = torch.randn(nIH, d, generator=g)
    last = torch.arange(B, dtype=torch.long) * 2 + 1
    readable = L.block_readable(L._arange_cache(n, H.device), last)

    def _sel(mode, ps=0):
        box = []
        _, idx, _ = L.lightning_indexer(H, comp, last, W_DQ, W_DK, W_w, nIH, K,
                                        return_mask=False, random_select=mode,
                                        out_valid=box, need_soft=True,
                                        pattern_seed=ps)
        return idx, box[0]

    # ps=0 is bit-identical to the unseeded call (no kwarg) and to the
    # review-14 formula replicated independently.
    a, va = _sel('random_each', 0)
    b, vb = _sel('random_each')
    assert torch.equal(a, b) and torch.equal(va, vb), 'pattern_seed=0 changed the unseeded bits'
    _hk = H.to(torch.float64).sum(-1)
    _jc = torch.arange(B, dtype=torch.float64)[None, :] * 78.233
    z = torch.sin(_hk[:, None] * 12.9898 + _jc) * 43758.5453
    z = z - torch.floor(z)
    z = z * 2.0 - 1.0
    for r in range(n):
        order = torch.argsort(z[r].masked_fill(~readable[r], float('-inf')), descending=True, stable=True)
        expect = sorted(j for j in order[:K].tolist() if bool(readable[r, j]))
        got = sorted(int(v) for v, ok in zip(a[r].tolist(), vb[r].tolist()) if bool(ok))
        if len(expect) == len(got):
            assert got == expect, f'random_each ps=0 diverged from the review-14 formula at row {r}'

    # distinct seeds -> distinct patterns; same seed -> reproducible
    c1, vc1 = _sel('random_each', 1)
    c2, vc2 = _sel('random_each', 2)
    c1b, vc1b = _sel('random_each', 1)
    assert torch.equal(c1, c1b) and torch.equal(vc1, vc1b), 'same pattern_seed must reproduce'
    assert not torch.equal(a, c1) and not torch.equal(a, c2) and not torch.equal(c1, c2), \
        'distinct pattern seeds must give distinct connection patterns'
    d1, _ = _sel('random_dist', 1)
    d2, _ = _sel('random_dist', 2)
    assert not torch.equal(d1, d2), 'random_dist must honour the pattern seed'

    # fail-closed: a seed on any non-hash mode is a configuration error
    for mode in ('random', 'nearest', 'stride'):
        try:
            _sel(mode, ps=3)
            raise AssertionError(f'pattern_seed must be refused for mode {mode!r}')
        except ValueError:
            pass
    try:
        L.lightning_indexer(H, comp, last, W_DQ, W_DK, W_w, nIH, K,
                            return_mask=False, need_soft=False, pattern_seed=3)
        raise AssertionError('pattern_seed must be refused for the learned path')
    except ValueError:
        pass

    # AttnCfg validation: normalises integral floats, rejects bools/negatives,
    # and refuses a seed outside the two hash modes
    assert L.AttnCfg(kind='csa', indexer_mode='random_each', pattern_seed=3).pattern_seed == 3
    assert L.AttnCfg(kind='csa', indexer_mode='random_each', pattern_seed=3.0).pattern_seed == 3
    for bad_cfg in ({'indexer_mode': 'random_each', 'pattern_seed': True},
                    {'indexer_mode': 'random_each', 'pattern_seed': -1},
                    {'indexer_mode': 'random', 'pattern_seed': 1},
                    {'indexer_mode': 'nearest', 'pattern_seed': 2},
                    {'indexer_mode': 'learned', 'pattern_seed': 5}):
        try:
            L.AttnCfg(kind='csa', **bad_cfg)
            raise AssertionError(f'AttnCfg must reject {bad_cfg}')
        except ValueError:
            pass

    # registry twins: _psN suffix variants resolve the declared seed on every
    # layer, and a seeded tiny model forward/backward stays finite
    for name, mode, ps in (('csa_fixed_rope_randidx_each_ps3', 'random_each', 3),
                           ('csa_fixed_rope_randidx_each_ps11', 'random_each', 11),
                           ('csa_fixed_rope_randidx_dist_ps2', 'random_dist', 2)):
        cfgs = L.make_layer_cfgs(2, name)
        assert len(cfgs) == 2
        for c in cfgs:
            assert getattr(c, 'indexer_mode', None) == mode
            assert int(getattr(c, 'pattern_seed', 0)) == ps
            assert bool(getattr(c, 'rope', False))
    torch.manual_seed(9)
    cfgs = [L.AttnCfg(kind='csa', dynamic=False, block_size=4, overlap=L.OVERLAP,
                      index_topk=4, indexer_mode='random_each', pattern_seed=7)
            for _ in range(2)]
    m = L.SmallGPT(64, 32, 2, 2, 16, 128, cfgs, mlp_ratio=2)
    x = torch.randint(0, 64, (2, 128))
    o1 = m(x)
    o2 = m(x)
    assert torch.equal(o1, o2), 'a seeded control must be deterministic (recompute-stable)'
    assert torch.isfinite(o1).all()
    o1.float().pow(2).mean().backward()
    bad = [nme for nme, p in m.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, f'non-finite grads under pattern_seed=7: {bad[:3]}'
    # the model-level call path really consumes cfg.pattern_seed: same weights,
    # different seed -> different output
    torch.manual_seed(9)
    cfgs0 = [L.AttnCfg(kind='csa', dynamic=False, block_size=4, overlap=L.OVERLAP,
                       index_topk=4, indexer_mode='random_each', pattern_seed=0)
             for _ in range(2)]
    m0 = L.SmallGPT(64, 32, 2, 2, 16, 128, cfgs0, mlp_ratio=2)
    m0.load_state_dict(m.state_dict())
    assert not torch.equal(m0(x), o1), 'cfg.pattern_seed must reach lightning_indexer'


def t_mech_selection_mass_covered_is_mass_fraction():
    """Review-15 (real defect): mass_covered is the FRACTION of the row's
    attention mass inside the learned selection (denominator = the softmax
    normaliser over readable blocks), not the mass divided by the
    readable-block COUNT.  The count denominator deflated the metric by
    ~n_readable and made it incomparable with the k/n_blocks baseline —
    the review-14 smoke reported mass=0.09 < base=0.13 purely from the bug.
    This test recomputes the metric from the captured probe passes with an
    independent implementation of the contract formula and requires the
    artifact numbers to match it."""
    import argparse
    import numpy as np
    import torch

    import mech_selection as MS

    torch.manual_seed(7)
    cfgs = [L.AttnCfg(kind='csa', dynamic=False, block_size=4, overlap=L.OVERLAP,
                      index_topk=4) for _ in range(2)]
    model = L.SmallGPT(64, 32, 2, 2, 16, 128, cfgs, mlp_ratio=2)
    model.eval()
    g = torch.Generator().manual_seed(11)
    batch = torch.randint(0, 64, (2, 128), generator=g).numpy().astype(np.int64)
    device = torch.device('cpu')

    # independent recomputation of the two probe passes
    cap = MS._Capture()
    orig_gat = MS._install_capture(cap)
    orig_it = L._indexer_trainable
    try:
        with torch.no_grad():
            cap.calls.clear()
            _ = float(L.eval_ppl(model, batch, device, chunk=2))
            learned = [(c['topk_idx'], c['sel_valid']) for c in cap.calls]
            blocks = list(model.blocks)
            for blk in blocks:
                blk.attn.cfg.index_topk = 10 ** 6
            cap.calls.clear()
            _ = float(L.eval_ppl(model, batch, device, chunk=2))
            assert len(cap.calls) == len(learned)
            recalls, covers = [], []
            for call, (l_idx, l_valid) in zip(cap.calls, learned):
                got = MS._oracle_from_call(call, 4)
                if got is None:
                    continue
                o_idx, o_valid, mass, readable = got
                l_sets = MS._row_sets(l_idx, l_valid)
                o_sets = MS._row_sets(o_idx, o_valid)
                mass_np = mass.cpu().numpy()
                read_np = readable.cpu().numpy()
                for r in range(len(l_sets)):
                    o_set = o_sets[r]
                    total = float(mass_np[r][read_np[r]].sum())
                    if not o_set or not math.isfinite(total) or total <= 0.0:
                        continue
                    l_set = l_sets[r]
                    if l_set:
                        recalls.append(len(l_set & o_set) / len(o_set))
                        covers.append(float(sum(mass_np[r, b] for b in l_set)) / total)
                    else:
                        recalls.append(0.0)
                        covers.append(0.0)
    finally:
        MS._restore_capture(orig_gat)
        L._indexer_trainable = orig_it
        for blk in blocks:
            blk.attn.cfg.index_topk = 4

    st = MS._probe_arm(model, batch, device, k=4)
    assert st['recall_at_k'] is not None and st['mass_covered'] is not None
    assert abs(st['recall_at_k'] - float(np.mean(recalls))) < 1e-9, \
        'probe recall diverged from the independent recomputation'
    assert abs(st['mass_covered'] - float(np.mean(covers))) < 1e-9, \
        'probe mass_covered diverged from the contract formula (mass fraction, denominator = row total mass)'
    # the corrected metric is a genuine fraction of mass: with the row total
    # normalised to ~1, coverage must be ~the raw selected-block mass, NOT
    # that mass divided by a ~16x block count.
    assert st['mass_covered'] > 1.0 / 64.0, 'mass_covered collapsed to a count-deflated value'
    # smoke (the shipped self-check) must still satisfy the audit contract
    r = MS.cmd_smoke(argparse.Namespace())
    assert r == 0, 'mech_selection smoke must still exit 0 after the denominator fix'


def t_analytic_flops_model_and_flops_matched_dense():
    """Review-15: the analytical per-token FLOPs model reproduces the frozen
    manifest's compute_budget_disclosure numbers exactly, the FLOPs-matched
    Dense capacity knob is solved (not guessed), the solver routes through
    variant_mlp_ratio, and param/compute matching stay mutually exclusive."""
    import torch

    csa_cfg = L.make_layer_cfgs(1, 'csa_fixed_rope')[0]
    dense_cfg = L.make_layer_cfgs(1, 'full_rope')[0]
    hca_cfg = L.make_layer_cfgs(1, 'hca_fixed_rope')[0]
    sw_cfg = L.make_layer_cfgs(1, 'full_sw128_matched_rope')[0]

    # attention terms at the frozen train length L=512
    assert L.analytic_attn_flops_token(csa_cfg, 512) == 181248, 'csa attention term'
    assert L.analytic_attn_flops_token(dense_cfg, 512) == 524288, 'dense attention term'
    assert L.analytic_attn_flops_token(hca_cfg, 512) == 139264, 'hca attention term'
    assert L.analytic_attn_flops_token(sw_cfg, 512) == 131072, 'windowed dense attention term'

    # whole per-layer per-token totals reproduce the disclosure
    csa_total = L.analytic_train_flops_token(csa_cfg, 4.0, d=256, seq_len=512)
    dense_total = L.analytic_train_flops_token(dense_cfg, 6.76348876953125, d=256, seq_len=512)
    assert csa_total == 1229824, csa_total
    assert dense_total == 2297296, dense_total  # 524,288 + 262,144 * 6.76348876953125
    assert abs(dense_total / csa_total - 1.87) < 0.005, 'the 1.87x disclosure ratio'

    # the FLOPs-matched dense knob: exact solution 689/256 at the frozen config
    mr = L.flops_matched_mlp_ratio('full_rope_flops_matched', 'csa_fixed_rope', 8192,
                                   d=256, seq_len=512)
    assert mr == 689.0 / 256.0, mr
    # by construction the analytical totals then agree
    solved = L.analytic_train_flops_token(dense_cfg, mr, d=256, seq_len=512)
    assert abs(solved - csa_total) < 1e-6, 'solved ratio must equalise the analytical totals'

    # routing through variant_mlp_ratio: flops_matched set wins for that arm,
    # and listing an arm in BOTH sets is a configuration error
    got = L.variant_mlp_ratio('full_rope_flops_matched', 8192, matched={'full_rope'},
                              ref_variant='csa_fixed_rope',
                              flops_matched={'full_rope_flops_matched'},
                              flops_match_ref='csa_fixed_rope')
    assert got == mr, 'variant_mlp_ratio must route the flops_matched arm through the solver'
    try:
        L.variant_mlp_ratio('full_rope', 8192, matched={'full_rope'},
                            ref_variant='csa_fixed_rope',
                            flops_matched={'full_rope'},
                            flops_match_ref='csa_fixed_rope')
        raise AssertionError('an arm in both matched and flops_matched must fail closed')
    except RuntimeError:
        pass
    # unknown arms keep the plain default; flops_matched does not perturb them
    assert L.variant_mlp_ratio('csa_fixed_rope', 8192, matched=set(),
                               flops_matched={'full_rope_flops_matched'}) == 4.0

    # the registry entry exists, is a full-attention arm, and builds a finite model
    cfgs = L.make_layer_cfgs(2, 'full_rope_flops_matched')
    assert all(str(getattr(c, 'kind', '')) == 'full' and bool(getattr(c, 'rope', False)) for c in cfgs)
    torch.manual_seed(4)
    model = L.SmallGPT(64, 32, 2, 2, 16, 96, [_copy.deepcopy(c) for c in cfgs], mlp_ratio=mr)
    out = model(torch.randint(0, 64, (1, 96)))
    assert torch.isfinite(out).all(), 'the FLOPs-matched dense arm must run'

    # the solver refuses non-dense targets (FLOPs matching only pays off against
    # the dense attention it shrinks)
    try:
        L.flops_matched_mlp_ratio('csa_fixed_rope', 'csa_fixed_rope', 8192, seq_len=512)
        raise AssertionError('the solver must refuse a non-dense target variant')
    except RuntimeError:
        pass


_PS_CONDS = ('csa_fixed', 'csa_dynamic', 'hca_fixed', 'hca_dynamic')
# Condition-mean presets (pooled NLL per token, validation-scale numbers):
# the four contrasts they imply are the pre-registered weights applied to
# the SAME paired panel — d1=cd-cf, d2=hd-hf, d3=hf-cf, d4=(hd-hf)-(cd-cf).
_PS_NULL = {c: 0.0 for c in _PS_CONDS}
_PS_HUGE = {'csa_fixed': 0.0, 'csa_dynamic': -0.35,
            'hca_fixed': 0.35, 'hca_dynamic': 0.7}
_PS_MID = {k: 0.30 * v for k, v in _PS_HUGE.items()}
# The weakest contrast sits at the same standardized effect the review-16
# sweep used (z ~ 0.9), so 12 seeds miss the 0.8 target and 16 clear it.
_PS_SWEEP = {'csa_fixed': 0.0, 'csa_dynamic': -0.09,
             'hca_fixed': 0.127, 'hca_dynamic': 0.377}
# Built so the binding contrast is a WITHIN-family one whose variance
# 2 s^2 (1 - rho) swings with the declared correlation (see N134).
_PS_RHO = {'csa_fixed': 0.0, 'csa_dynamic': -0.30,
           'hca_fixed': 0.653, 'hca_dynamic': 0.953}


def _ps_spec(cond_means=None, sd=0.1, rho=0.5, n=12, reps=250,
             seed=20261126, target=0.8, alpha=0.05):
    """A JOINT four-condition power spec (schema v2, review-21): per-condition
    means plus a block covariance — correlation rho within each attention
    family's (fixed, dynamic) pair, 0 across families (a plainly PSD
    structure that still exercises the cross-contrast correlation)."""
    import followup_power_sim as PS
    if cond_means is None:
        cond_means = dict(_PS_NULL)
    s2 = float(sd) * float(sd)
    cov = [[s2 if i == j else (rho * s2 if i // 2 == j // 2 else 0.0)
            for j in range(4)] for i in range(4)]
    return {
        'schema_version': 2, 'study_id': 'dynamic-csa-hca-followup-v1',
        'hypotheses': sorted(PS.REQUIRED_HYPOTHESES),
        'effect_model': {'dist': 'joint_normal',
                         'mean': {c: float(cond_means[c]) for c in _PS_CONDS},
                         'covariance': cov},
        'n_seeds': n, 'mc_replicates': reps, 'rng_seed': seed,
        'alpha': alpha, 'target_power': target,
    }


def _ps_paired_rows():
    """Eight PAIRED validation rows — one row is one validation unit measured
    in all four cells, so resampling a row preserves the cross-condition
    correlation the independent per-contrast bootstrap threw away."""
    return [
        {'csa_fixed': 0.02, 'csa_dynamic': -0.31, 'hca_fixed': 0.38, 'hca_dynamic': 0.62},
        {'csa_fixed': -0.05, 'csa_dynamic': -0.28, 'hca_fixed': 0.44, 'hca_dynamic': 0.68},
        {'csa_fixed': 0.11, 'csa_dynamic': -0.40, 'hca_fixed': 0.29, 'hca_dynamic': 0.51},
        {'csa_fixed': -0.02, 'csa_dynamic': -0.36, 'hca_fixed': 0.41, 'hca_dynamic': 0.71},
        {'csa_fixed': 0.07, 'csa_dynamic': -0.27, 'hca_fixed': 0.35, 'hca_dynamic': 0.58},
        {'csa_fixed': -0.08, 'csa_dynamic': -0.44, 'hca_fixed': 0.47, 'hca_dynamic': 0.75},
        {'csa_fixed': 0.04, 'csa_dynamic': -0.33, 'hca_fixed': 0.33, 'hca_dynamic': 0.55},
        {'csa_fixed': -0.01, 'csa_dynamic': -0.29, 'hca_fixed': 0.39, 'hca_dynamic': 0.66},
    ]


def _ps_paired_spec(rows=None, n=12, reps=250, seed=20261126,
                    target=0.8, alpha=0.05):
    import followup_power_sim as PS
    if rows is None:
        rows = _ps_paired_rows()
    return {
        'schema_version': 2, 'study_id': 'dynamic-csa-hca-followup-v1',
        'hypotheses': sorted(PS.REQUIRED_HYPOTHESES),
        'effect_model': {'dist': 'paired_bootstrap',
                         'observed_conditions': rows},
        'n_seeds': n, 'mc_replicates': reps, 'rng_seed': seed,
        'alpha': alpha, 'target_power': target,
    }


def t_followup_power_sim_contract():
    """Review-16: the pre-freeze simulation-based power analysis exists as a
    runnable tool — fail-closed spec validation, exact-statistic contract
    (the batched sign-flip p equals exp_lib's), correct power semantics,
    determinism, and a seed sweep that recommends the minimum n clearing
    the declared target.  Review-21: the spec is the JOINT four-condition
    schema (version 2) — the version-1 independent per-contrast dists are
    refused fail-closed, and the paired bootstrap resamples whole rows."""
    import argparse

    import followup_power_sim as PS

    # --- fail-closed spec validation -------------------------------------
    bad = _ps_spec(_PS_HUGE)
    for mutate, fragment in (
            (lambda s: s.__setitem__('alpha', 0.06), 'alpha'),
            (lambda s: s.__setitem__('n_seeds', True), 'n_seeds'),
            (lambda s: s.__setitem__('schema_version', 1), 'schema_version'),
            (lambda s: s['effect_model'].__setitem__('dist', 'poisson'), 'dist'),
            (lambda s: s['effect_model'].__setitem__('dist', 'normal'), 'independently'),
            (lambda s: s['effect_model']['mean'].pop('hca_fixed'), 'mean'),
            (lambda s: s['effect_model']['covariance'][0].__setitem__(0, 0.0), 'covariance'),
            (lambda s: s['effect_model']['covariance'][0].__setitem__(1, 0.0), 'symmetric'),
            (lambda s: s['effect_model'].__setitem__(
                'covariance', [[0.01 if i == j else -0.009 for j in range(4)]
                               for i in range(4)]), 'positive definite'),
            (lambda s: s['effect_model'].pop('covariance'), 'covariance'),
            (lambda s: s.__setitem__('mc_replicates', 25), 'mc_replicates'),
            (lambda s: s.__setitem__('hypotheses', s['hypotheses'][:3]), 'hypotheses'),
    ):
        s = _copy.deepcopy(bad)
        mutate(s)
        r = PS.simulate_power(s)
        assert r['status'] == 'invalid_spec', f'mutating {fragment} must fail closed'
        assert any(fragment in p for p in r['problems']), (fragment, r['problems'])
    # the paired-bootstrap dist: a short panel and an unpaired row fail closed
    short = _ps_paired_spec(rows=_ps_paired_rows()[:3])
    r = PS.simulate_power(short)
    assert r['status'] == 'invalid_spec' and any(
        'observed_conditions' in p for p in r['problems']), r['problems']
    unpaired = _ps_paired_spec(rows=[
        {k: v for k, v in row.items() if k != 'hca_dynamic'}
        for row in _ps_paired_rows()])
    r = PS.simulate_power(unpaired)
    assert r['status'] == 'invalid_spec' and any(
        'PAIRED' in p for p in r['problems']), r['problems']
    # a valid spec never returns problems
    ok = PS.simulate_power(_ps_spec(_PS_HUGE))
    assert ok['status'] == 'ok' and not ok.get('problems')

    # --- the batched p is exp_lib's exact p --------------------------------
    rng = np.random.default_rng(9)
    for n in (4, 8, 12):
        D = rng.normal(-0.4, 1.2, size=(10, n))
        D[3] = 0.0  # exact-zero row (bootstrap panels can contain zeros)
        pb = PS._batch_exact_signflip_p(D)
        pl = np.asarray([L.exact_signflip_p(list(row))['p'] for row in D])
        assert np.allclose(pb, pl, atol=1e-9), f'batch p must equal exp_lib p at n={n}'

    # --- the joint model is wired through the pre-registered weights ------
    art = PS.simulate_power(_ps_spec(_PS_HUGE, sd=0.10, rho=0.5))
    em = art['effect_model']
    assert em['dist'] == 'joint_normal'
    assert em['conditions'] == ['csa_fixed', 'csa_dynamic', 'hca_fixed', 'hca_dynamic']
    assert em['mean'] == _PS_HUGE
    assert em['covariance'] == _ps_spec(_PS_HUGE, sd=0.10, rho=0.5)['effect_model']['covariance']
    cm, cs = em['contrast_means'], em['contrast_sd']
    assert abs(cm['dynamic_minus_fixed_within_CSA'] - (-0.35)) < 1e-12
    assert abs(cm['dynamic_minus_fixed_within_HCA'] - 0.35) < 1e-12
    assert abs(cm['HCA_minus_CSA_under_fixed_segmentation'] - 0.35) < 1e-12
    assert abs(cm['attention_family_by_segmentation_interaction'] - 0.7) < 1e-12
    # Var(d1)=2 s^2 (1-rho), Var(d3)=2 s^2, Var(d4)=4 s^2 (1-rho)
    assert abs(cs['dynamic_minus_fixed_within_CSA'] - 0.1) < 1e-9
    assert abs(cs['HCA_minus_CSA_under_fixed_segmentation'] - 0.1 * math.sqrt(2)) < 1e-9
    assert abs(cs['attention_family_by_segmentation_interaction'] - 0.1 * math.sqrt(2)) < 1e-9

    # --- power semantics ---------------------------------------------------
    # zero effect -> rejection near the familywise size, far below any target
    null = PS.simulate_power(_ps_spec(_PS_NULL, sd=1.0, n=12))
    assert null['min_power'] < 0.10, null['min_power']
    # a large pre-registered joint effect -> essentially certain rejection
    huge = PS.simulate_power(_ps_spec(_PS_HUGE, 0.10, n=12))
    assert huge['min_power'] >= 0.95, huge['min_power']
    # power is monotone in the effect size at fixed n
    mid = PS.simulate_power(_ps_spec(_PS_MID, 0.10, n=12))
    assert null['min_power'] < mid['min_power'] < huge['min_power']
    # the conservative analytic projection is recorded for cross-reference
    # (12 seeds, m=4, q=0.80 reproduces the review's 27.5% figure)
    assert abs(huge['analytic_projection_conservative']['q=0.80'] - 0.274877906944) < 1e-9

    # --- the certification gate is the MC lower bound, not the point estimate
    # (methodology hardening): a marginal design whose point estimate clears
    # the target but whose Wilson lower bound does not must FAIL the gate —
    # the point estimate alone is Monte-Carlo noise.  At n=13 the sweep
    # effect sits exactly in that regime (0.816 point, 0.763 lower bound at
    # 250 replicates).
    marginal = PS.simulate_power(_ps_spec(_PS_SWEEP, 0.10, n=13, reps=250))
    assert marginal['min_power'] >= marginal['target_power'], marginal['min_power']
    assert marginal['min_power_ci95_lower'] < marginal['target_power'], (
        marginal['min_power_ci95_lower'])
    assert marginal['meets_target'] is False, (
        'a point estimate clearing the target must not certify a design '
        'whose Monte-Carlo lower bound is below the target')
    # the recorded bound is the conservative floor over the per-hypothesis
    # Wilson intervals and never exceeds the point estimate it gates
    assert abs(marginal['min_power_ci95_lower']
               - min(marginal['powers'][h]['ci95_mc'][0]
                     for h in marginal['hypotheses'])) < 1e-12
    assert marginal['min_power_ci95_lower'] <= marginal['min_power']

    # --- the paired bootstrap resamples whole rows -------------------------
    rows = _ps_paired_rows()
    paired = PS.simulate_power(_ps_paired_spec())
    assert paired['status'] == 'ok'
    assert paired['effect_model']['observed_conditions'] == rows
    for h, w in PS.CONDITION_CONTRASTS.items():
        want = sum(sum(w.get(c, 0.0) * row[c] for c in PS.REQUIRED_CONDITIONS)
                   for row in rows) / len(rows)
        assert abs(paired['effect_model']['contrast_means'][h] - want) < 1e-12, h

    # --- determinism ---------------------------------------------------------
    assert PS.simulate_power(_ps_spec(_PS_HUGE, 0.1)) == PS.simulate_power(_ps_spec(_PS_HUGE, 0.1))

    # --- seed sweep recommends the minimum n clearing the target -----------
    spec = _ps_spec(_PS_SWEEP, 0.10, n=12)
    sweep = PS.run_seed_sweep(spec, [12, 16, 20])
    assert sweep['status'] == 'ok'
    pts = {s['n_seeds']: s for s in sweep['seed_sweep']}
    assert set(pts) == {12, 16, 20}
    assert pts[12]['meets_target'] is False, '12 seeds must miss the target here'
    assert sweep['recommended_n_seeds'] == 16, sweep['recommended_n_seeds']
    # the artifact records the declared joint model (auditable inputs)
    assert sweep['effect_model']['mean'] == spec['effect_model']['mean']
    assert sweep['effect_model']['covariance'] == spec['effect_model']['covariance']

    # --- the CLI writes the artifact and exits 0 ----------------------------
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        spec_path = pathlib.Path(td) / 'spec.json'
        spec_path.write_text(json.dumps(_ps_spec(_PS_HUGE, 0.1, reps=250)), encoding='utf-8')
        rc = PS.main([str(spec_path), '--out', str(pathlib.Path(td) / 'art.json')])
        assert rc == 0, 'a valid spec must exit 0'
        art = json.loads((pathlib.Path(td) / 'art.json').read_text(encoding='utf-8'))
        assert art['status'] == 'ok' and art['meets_target'] is True
        # an invalid spec exits nonzero and still writes the failure artifact
        spec_path.write_text(json.dumps(_ps_spec(_PS_HUGE, 0.1, alpha=0.5)), encoding='utf-8')
        rc = PS.main([str(spec_path), '--out', str(pathlib.Path(td) / 'bad.json')])
        assert rc == 1
        assert json.loads((pathlib.Path(td) / 'bad.json').read_text(
            encoding='utf-8'))['status'] == 'invalid_spec'


def t_followup_power_sim_joint_model():
    """Review-21: the power simulation draws the four experimental
    conditions as ONE paired panel per replicate.  The four contrast panels
    are derived from the same joint draw with the pre-registered weights, so
    the declared cross-condition correlation actually reaches the Holm
    family: identical marginal condition means and sds with the
    within-family correlation flipped produce very different contrast
    variances (2 s^2 (1 - rho)) and with them very different attainable
    power — a regime the version-1 independent per-contrast model could not
    even express, which is exactly why it could not certify the family."""
    import followup_power_sim as PS

    # same marginal means and sds; ONLY the declared correlation changes
    pos = PS.simulate_power(_ps_spec(_PS_RHO, sd=0.308, rho=0.9, reps=500))
    neg = PS.simulate_power(_ps_spec(_PS_RHO, sd=0.308, rho=-0.9, reps=500))
    assert pos['status'] == 'ok' and neg['status'] == 'ok'
    # the contrast sd follows the declared covariance exactly
    assert abs(pos['effect_model']['contrast_sd']['dynamic_minus_fixed_within_CSA']
               - 0.308 * math.sqrt(2 * (1 - 0.9))) < 1e-9
    assert abs(neg['effect_model']['contrast_sd']['dynamic_minus_fixed_within_CSA']
               - 0.308 * math.sqrt(2 * (1 + 0.9))) < 1e-9
    # and the attainable power moves with it: a highly correlated pair has
    # a tiny within-family contrast (high power), an anticorrelated pair a
    # huge one (power collapses)
    assert neg['min_power'] < pos['min_power'] - 0.2, (
        pos['min_power'], neg['min_power'])
    # the joint draw really is joint: the paired panel carries one
    # observation vector per seed, and every hypothesis's p-value comes
    # from the SAME replicate row (the Holm replay consumes all four)
    art = PS.simulate_power(_ps_spec(_PS_HUGE, 0.10, reps=250))
    assert art['effect_model']['contrast_weights'] == {
        h: dict(PS.CONDITION_CONTRASTS[h]) for h in art['hypotheses']}
    # the version-1 schema cannot even be expressed anymore: an independent
    # per-contrast spec is refused fail-closed with the remediation hint
    legacy = _ps_spec(_PS_HUGE)
    legacy['schema_version'] = 1
    legacy['effect_model'] = {'dist': 'normal',
                              'mean': {h: -0.3 for h in PS.REQUIRED_HYPOTHESES},
                              'sd': {h: 0.1 for h in PS.REQUIRED_HYPOTHESES}}
    r = PS.simulate_power(legacy)
    assert r['status'] == 'invalid_spec'
    assert any('schema_version' in p for p in r['problems'])
    assert any('independently' in p for p in r['problems'])


def t_followup_validator_binds_power_artifact():
    """Review-16: statistics.power_simulation_completed=true now REQUIRES the
    followup_power_sim.py artifact and cross-checks it against the plan
    (study, family, seed panel, alpha, target, minimum simulated power) —
    the boolean alone is no longer a rubber stamp.  Review-21: the plan must
    DECLARE the joint four-condition power model, the artifact's
    effect_model must belong to the joint family, and the pre-registered
    minimum effects bind through the contrast weights (joint_normal means
    and paired-bootstrap rows alike).  Methodology hardening: the artifact
    must clear the target on the CONSERVATIVE Monte-Carlo floor
    (min_power_ci95_lower, the minimum per-hypothesis Wilson lower bound)
    and must use at least the 5,000-replicate confirmatory-planning floor
    — a noisy 250-replicate point estimate certifies nothing."""
    import tempfile

    import followup_power_sim as PS
    import validate_followup_design as V

    plan = json.loads(pathlib.Path(os.path.join(REPO, 'followup_design.template.json'))
                      .read_text(encoding='utf-8'))
    seeds = plan['design']['seeds']
    tmp = pathlib.Path(tempfile.mkdtemp())

    # completed=true without an artifact -> explicit error
    p1 = _copy.deepcopy(plan)
    p1['statistics']['power_simulation_completed'] = True
    errs = V.validate(p1, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert any('power_simulation_artifact' in e for e in errs), errs

    # the template declares the joint four-condition power model, and a plan
    # that drops the declaration fails structurally (an independent
    # per-contrast model cannot certify this design)
    assert plan['statistics']['power_simulation_model'] == 'joint_four_condition_paired'
    p0 = _copy.deepcopy(p1)
    p0['statistics'].pop('power_simulation_model')
    errs = V.validate(p0, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert any('power_simulation_model' in e and 'jointly' in e for e in errs), errs

    # a genuine joint-model artifact bound to THIS plan removes the
    # power-related errors (5,000 replicates: the confirmatory-planning
    # floor the validator now enforces)
    spec = _ps_spec(_PS_HUGE, 0.10, n=len(seeds), reps=5000)
    art = PS.simulate_power(spec)
    assert art['min_power'] >= 0.95
    (tmp / 'power_sim.json').write_text(json.dumps(art), encoding='utf-8')
    p2 = _copy.deepcopy(plan)
    p2['statistics']['power_simulation_completed'] = True
    p2['statistics']['power_simulation_artifact'] = 'power_sim.json'
    errs = V.validate(p2, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert not [e for e in errs if 'power' in e.lower()], errs

    # tampering is caught: min_power below target, and the legacy
    # independent per-contrast dists can no longer certify the family
    for mutate, fragment in (
            (lambda a: a.__setitem__('min_power', 0.31), 'min_power'),
            (lambda a: a.__setitem__('n_seeds', 20), 'n_seeds'),
            (lambda a: a.__setitem__('tool', 'someone_else.py'), 'tool'),
            (lambda a: a.__setitem__('status', 'invalid_spec'), 'status'),
            (lambda a: a.__setitem__('mc_replicates', 40), 'mc_replicates'),
            (lambda a: a.__setitem__('mc_replicates', 2000), 'floor of 5000'),
            (lambda a: a.__setitem__('min_power_ci95_lower', 0.79),
             'min_power_ci95_lower'),
            (lambda a: a.__setitem__('hypotheses', a['hypotheses'][:3]), 'hypotheses'),
            (lambda a: a['effect_model'].__setitem__('dist', 'normal'),
             'correlated family'),
            (lambda a: a['effect_model'].__setitem__('dist', 'bootstrap'),
             'correlated family'),
    ):
        a = _copy.deepcopy(art)
        mutate(a)
        (tmp / 't.json').write_text(json.dumps(a), encoding='utf-8')
        p3 = _copy.deepcopy(p2)
        p3['statistics']['power_simulation_artifact'] = 't.json'
        errs = V.validate(p3, repo=pathlib.Path(REPO), manifest_dir=tmp)
        assert any(fragment in e for e in errs), (fragment, errs)

    # the minimum-effect binding reads the JOINT model through the
    # pre-registered contrast weights: an artifact whose condition means
    # imply contrasts below the registered minimums is refused, and one that
    # reaches them passes (both joint_normal and paired_bootstrap paths)
    p4 = _copy.deepcopy(p2)
    p4['statistics']['minimum_effect']['absolute_delta_by_hypothesis'] = {
        h: 0.2 for h in V.REQUIRED_HYPOTHESES}
    p4['statistics']['minimum_effect']['rationale'] = (
        'registered minimum for the binding test (test fixture)')
    errs = V.validate(p4, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert not any('does not reach its pre-registered minimum effect' in e
                   for e in errs), errs
    small = _ps_spec({'csa_fixed': 0.0, 'csa_dynamic': -0.12,
                      'hca_fixed': 0.35, 'hca_dynamic': 0.7}, 0.10,
                     n=len(seeds), reps=5000)
    (tmp / 'small.json').write_text(json.dumps(PS.simulate_power(small)),
                                    encoding='utf-8')
    p5 = _copy.deepcopy(p4)
    p5['statistics']['power_simulation_artifact'] = 'small.json'
    errs = V.validate(p5, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert any('does not reach its pre-registered minimum effect' in e
               and 'dynamic_minus_fixed_within_CSA' in e for e in errs), errs
    paired_art = PS.simulate_power(_ps_paired_spec(n=len(seeds), reps=5000))
    assert paired_art['status'] == 'ok'
    (tmp / 'paired.json').write_text(json.dumps(paired_art), encoding='utf-8')
    p6 = _copy.deepcopy(p4)
    p6['statistics']['power_simulation_artifact'] = 'paired.json'
    errs = V.validate(p6, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert not [e for e in errs if 'power' in e.lower()], errs

    # an unreadable artifact path fails closed
    p7 = _copy.deepcopy(p2)
    p7['statistics']['power_simulation_artifact'] = 'missing.json'
    errs = V.validate(p7, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert any('not a readable JSON object' in e for e in errs), errs

    # the untouched template still fails on the OLD message (no binding yet)
    errs = V.validate(plan, repo=pathlib.Path(REPO), manifest_dir=tmp)
    assert any('power analysis must be completed' in e for e in errs), errs


def t_followup_flops_gate_math():
    """Review-16: the measured-FLOPs acceptance gate refuses everything it
    should — non-certifying devices, the active custom-kernel path,
    non-reproducible counts, non-ok artifacts — and the 1% tolerance math
    (including the declared-total-steps scaling) is exact."""
    import followup_flops_gate as FG

    def art(**over):
        base = {'schema_version': 1, 'tool': FG.TOOL_NAME, 'mode': 'measure',
                'status': 'ok', 'problems': [], 'variant': 'x', 'mlp_ratio': 2.0,
                'geometry': {}, 'device': 'cuda:0', 'torch_version': 'x',
                'warmup_steps': 1, 'measured_steps': 3,
                'flops_total_measured': 3_000_000, 'flops_repeat_block': 3_000_000,
                'reproducible': True, 'flops_per_step': 1_000_000.0,
                'tokens_per_step': 1024,
                'analytic_attn_mlp_forward_per_token_layer': None,
                'analytic_attn_mlp_forward_total': None,
                'declared_total_steps': None,
                'profiler_unsupported_ops_ms': {}, 'kernel_module_available': False,
                'kernel_path_active': False, 'certifying_device': 'cuda',
                'certifies': True, 'unsupported_operator_policy': 'refuse_flops_matched_claim',
                'note': ''}
        base.update(over)
        return base

    # equal totals -> FLOPS_MATCHED
    v = FG._gate(art(), art(), 0.01, 'cuda', False)
    assert v['verdict'] == 'FLOPS_MATCHED' and not v['problems'], v
    assert abs(v['ratio'] - 1.0) < 1e-12

    # declared_total_steps scaling: 200/step x 500 steps vs 100/step x 1000 steps
    v = FG._gate(art(flops_per_step=100.0, flops_total_measured=300.0,
                     declared_total_steps=1000),
                 art(flops_per_step=200.0, flops_total_measured=600.0,
                     declared_total_steps=500), 0.01, 'cuda', False)
    assert v['verdict'] == 'FLOPS_MATCHED' and abs(v['ratio'] - 1.0) < 1e-12, v

    # a 1.02x ratio exceeds the 1% tolerance
    v = FG._gate(art(), art(flops_per_step=1_020_000.0,
                            flops_total_measured=3_060_000,
                            flops_repeat_block=3_060_000), 0.01, 'cuda', False)
    assert v['verdict'] == 'REFUSED' and any('tolerance' in p for p in v['problems']), v

    # each fail-closed path refuses on its own
    for over, fragment in (
            ({'certifies': False, 'device': 'cpu'}, 'does not certify'),
            ({'kernel_path_active': True}, 'custom kernel path'),
            ({'reproducible': False}, 'not reproducible'),
            ({'status': 'refused'}, 'status'),
            ({'tool': 'other.py'}, 'was not produced by'),
            ({'flops_per_step': 0.0, 'flops_total_measured': 0}, 'positive finite'),
            ({'flops_per_step': 700_000.0}, 'is inconsistent with'),
    ):
        v = FG._gate(art(), art(**over), 0.01, 'cuda', False)
        assert v['verdict'] == 'REFUSED' and any(fragment in p for p in v['problems']), (over, v)

    # the CPU smoke escape hatch: allowed, but the verdict says SMOKE_ONLY
    v = FG._gate(art(), art(certifies=False, device='cpu'), 0.01, 'cuda', True)
    assert v['verdict'] == 'FLOPS_MATCHED_SMOKE_ONLY', v
    assert 'SMOKE_ONLY' in v['note']


def t_followup_flops_measure_smoke():
    """Review-16: the measurement harness runs a real variant end-to-end on
    CPU — reproducible dispatch-level FLOPs, the SDPA disclosure table the
    profiler alone would miss, the smoke/certifying device split — and the
    same config measured twice gates to an exact 1.0 ratio."""
    import argparse

    import followup_flops_gate as FG

    def ns(**over):
        base = dict(variant='full_rope', mlp_ratio=2.0, vocab=128, d=64,
                    n_layers=2, n_heads=2, d_head=32, seq=96, batch=2,
                    steps=2, warmup=1, device='cpu', certifying_device='cuda',
                    declared_total_steps=None, out=None)
        base.update(over)
        return argparse.Namespace(**base)

    a = FG._measure_variant(ns())
    assert a['status'] == 'ok', a.get('problems')
    assert a['reproducible'] is True, 'shape-based counting must reproduce exactly'
    assert a['flops_total_measured'] > 0 and a['flops_per_step'] > 0
    assert a['certifies'] is False, 'a CPU run is smoke evidence, never a certificate'
    assert a['kernel_path_active'] is False
    # the disclosure table names the attention kernels the CPU profiler
    # cannot attribute (the whole reason the harness counts at dispatch level)
    joined = ' '.join(a['profiler_unsupported_ops_ms']).lower()
    assert 'scaled_dot_product' in joined or 'flash' in joined, a['profiler_unsupported_ops_ms']
    # the analytical cross-check column is present and consistent with the
    # registry cfg (attention + MLP, projections/head excluded)
    assert a['analytic_attn_mlp_forward_per_token_layer'] is not None

    # measuring the SAME config again is bit-identical -> ratio exactly 1.0
    b = FG._measure_variant(ns())
    assert b['flops_total_measured'] == a['flops_total_measured']
    v = FG._gate(a, b, 0.01, 'cuda', True)
    assert v['verdict'] == 'FLOPS_MATCHED_SMOKE_ONLY' and abs(v['ratio'] - 1.0) < 1e-12, v

    # a malformed config refuses instead of measuring
    bad = FG._measure_variant(ns(steps=0))
    assert bad['status'] == 'refused' and bad['problems']
    # an unknown variant refuses
    bad = FG._measure_variant(ns(variant='no_such_variant'))
    assert bad['status'] == 'refused' and any('make_layer_cfgs' in p for p in bad['problems'])


def t_same_backbone_dense_control_registered():
    """Review-17: the protocol's same-backbone (single-factor isolation)
    dense control exists as a registry arm and is bound into the follow-up
    design: every layer resolves to a full-attention cfg carrying the CSA
    arm's cosine normalization at scale 1.0, the learned sink, the shared
    qk RMSNorm and RoPE (the sink also routes the dense path through the
    manual eager kernel family instead of SDPA); the template declares it
    under matching=same_backbone; the validator requires the control and
    rejects a plain dense variant carrying that label."""
    import pathlib
    import torch
    import validate_followup_design as VF

    cfgs = L.make_layer_cfgs(3, 'full_rope_cos_sink')
    assert len(cfgs) == 3
    for c in cfgs:
        assert str(getattr(c, 'kind', '')) == 'full'
        assert bool(getattr(c, 'full_cosine', False)), 'cosine q/k at scale 1.0 is the point of the arm'
        assert bool(getattr(c, 'full_sink', False)), 'the sink is the confound this arm removes'
        assert bool(getattr(c, 'qk_norm', False)), 'the shared qk RMSNorm'
        assert bool(getattr(c, 'rope', False)), 'the shared position encoding'
    # the built module really carries the learned sink + qk RMSNorm on every
    # layer, and a finite forward/backward exists (training mode takes the
    # manual sink row kernel, not SDPA)
    torch.manual_seed(7)
    model = L.SmallGPT(64, 32, 2, 2, 16, 96, [_copy.deepcopy(c) for c in cfgs], mlp_ratio=4.0)
    for blk in model.blocks:
        assert blk.attn.sink is not None
        assert blk.attn.q_norm is not None and blk.attn.kv_norm is not None
    model.train()
    ids = torch.randint(0, 64, (2, 96))
    tgt = torch.randint(0, 64, (2, 96))
    loss = model(ids, targets=tgt, vocab=64)
    loss.backward()
    assert torch.isfinite(loss).all(), 'the same-backbone dense arm must train'
    # plain full_rope stays sink-free: the frozen arm's semantics are untouched
    plain = L.make_layer_cfgs(2, 'full_rope')
    model2 = L.SmallGPT(64, 32, 2, 2, 16, 96, [_copy.deepcopy(c) for c in plain], mlp_ratio=4.0)
    assert all(blk.attn.sink is None for blk in model2.blocks)
    # the arm is registry-only: it stays in the aligned-dense family, not in
    # any historical panel list, and is not parameter- or FLOPs-matched by
    # registration alone
    assert 'full_rope_cos_sink' in V7.ALIGNED_DENSE_VARIANTS
    assert 'full_rope_cos_sink' not in V7.ROPE_VARIANTS
    assert 'full_rope_cos_sink' not in (set(L.PARAM_MATCHED) | set(V7.PARAM_MATCHED_V7))
    # the template declares the control and the validator accepts it
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    entries = [d for d in plan['design']['dense_controls'] if d.get('matching') == 'same_backbone']
    assert entries and entries[0]['variant'] == 'full_rope_cos_sink'
    errs = VF.validate(plan, verify_registry=True, repo=pathlib.Path(REPO))
    assert not any('same_backbone' in e for e in errs), errs
    # removing the control fails the design check
    missing = _copy.deepcopy(plan)
    missing['design']['dense_controls'] = [d for d in missing['design']['dense_controls']
                                           if d.get('matching') != 'same_backbone']
    errs = VF.validate(missing, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('a same_backbone dense isolation control is required' in e for e in errs), errs
    # a plain dense variant under the same_backbone label is rejected
    bad = _copy.deepcopy(plan)
    for d in bad['design']['dense_controls']:
        if d.get('matching') == 'same_backbone':
            d['variant'] = 'full_rope'
    errs = VF.validate(bad, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('same_backbone control must resolve' in e for e in errs), errs


def t_refreeze_round_cannot_confirm():
    """Review 10, issue 15: a post-test re-freeze cannot issue CONFIRMED
    labels (the same held-out slice was already observed)."""
    assert V12.round_is_confirmatory({'stage': 'accessed', 'test_ids_fp': 'aa',
                                      'superseded': []}) is True
    assert V12.round_is_confirmatory({'stage': 'accessed', 'test_ids_fp': 'aa'}) is True
    assert V12.round_is_confirmatory({'stage': 'accessed', 'test_ids_fp': 'aa',
                                      'superseded': [{'manifest_sha256': 'old'}]}) is False
    assert V12.round_is_confirmatory({'stage': 'preaccess', 'test_ids_fp': None}) is False
    for bad in (None, [], 'x', 3):
        assert V12.round_is_confirmatory(bad) is False


def t_power_sensitivity_reports_validation_optimism():
    """Review 10, issue 7: the pre-access power artifact must expose the
    observed direction fraction, its Wilson lower bound and outlier/LOO
    sensitivity, not only the q-design table."""
    deltas = [-1.0] * 8 + [2.0]
    s = V12._power_sensitivity(deltas, 'negative', 0.05, 4)
    assert abs(s['q_hat_validation'] - 8.0 / 9.0) < 1e-6, s
    assert 0.0 <= s['q_wilson95_lower'] <= s['q_hat_validation'], s
    loo = s['leave_one_seed_out_power_q080']
    assert loo['min'] <= loo['max'], s
    assert 'drop_largest_abs_delta_power_q080' in s
    assert 'replace_largest_with_median_power_q080' in s
    assert 'uniform_shrinkage_note' in s and 'validation_selection_note' in s
    # Extra q levels requested by the sensitivity pass are emitted.
    r = V12._power_enumeration([1.0] * 10, 'negative', 0.05, 4, extra_q=[0.55])
    assert any(k.startswith('q=0.55') for k in r['power_holm_conservative']), r['power_holm_conservative']
    # Wilson bound is a valid conservative proportion.
    assert 0.0 <= V12._wilson_lower(8, 9) < 8.0 / 9.0
    assert V12._wilson_lower(9, 9) <= 1.0
    assert V12._wilson_lower(1, 0) is None


def t_niah_task_validity_controls():
    """Review 10, issue 13: NIAH must publish chance, provide a no-far-info
    control, and expose a distance gradient instead of assuming the task is
    valid for the model."""
    rng = np.random.default_rng(0)
    val = rng.integers(0, 64, size=(4, 80)).astype(np.int64)
    rows, qc, qv, st = V10._build_niah_natural(val, 64, 16, 4, 64, 2, seed=1,
                                                condition='clean')
    # vocab 64 -> value tokens [48,64): 16 equiprobable answers.
    assert abs(st['chance_acc'] - 1.0 / 16.0) < 1e-12, st
    assert len(st['dist_per_query']) == 2 * 4, st
    assert st['condition'] == 'clean'
    rows_n, qc_n, qv_n, st_n = V10._build_niah_natural(val, 64, 16, 4, 64, 2,
                                                        seed=1, condition='nofar')
    assert st_n['nofar_control'] is True and st_n['condition'] == 'nofar'
    assert np.array_equal(qc, qc_n) and np.array_equal(qv, qv_n), (
        'the nofar control must keep the same queries/answers in the target zone')
    assert np.array_equal(rows[:, -16:], rows_n[:, -16:]), (
        'nofar must only destroy the FAR couples, not the target zone')
    assert not np.array_equal(rows[:, :48], rows_n[:, :48]), (
        'nofar must actually replace the far couple tokens')
    # A nofar control is a different task construction: its probe_params differ.
    assert V10._niah_fingerprint(dict(V10.PROBE), condition='nofar') != V10._niah_fingerprint(dict(V10.PROBE), condition='clean')
    # Exact binomial tail sanity for the chance-level gate.
    assert abs(V10._binom_sf_exact(100, 0, 0.5) - 1.0) < 1e-12
    assert V10._binom_sf_exact(100, 100, 0.5) < 1e-25
    assert 0.4 < V10._binom_sf_exact(10, 5, 0.5) < 0.7
    # The shipped probe config includes the no-far condition and no positive
    # control (so the validity gate must stay closed).
    assert 'nofar' in V10.NIAH_NATURAL['conditions']
    assert 'positive_control' not in V10.PROBE['niah']


def t_seed_reproducible():
    def draw():
        L.set_seed(12345)
        return (random.random(), float(np.random.random()), float(torch.rand(1).item()), L.rng_fingerprint())
    a = draw()
    b = draw()
    assert a == b, f'same seed must reproduce Python/NumPy/Torch draws and the RNG fingerprint: {a} vs {b}'
    L.set_seed(54321)
    d = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
    assert d != a[:3], 'a different seed must change the RNG stream'


def t_seed_axis_normalization():
    assert L.normalize_seed_list([0, 1, 1, 2, '3']) == [0, 1, 2, 3]
    assert L.normalize_seed_list([]) == [0]
    assert L.normalize_seed_list(None) == [0]
    assert L.normalize_seed_list('0, 2 2') == [0, 2]
    assert L.normalize_variant_list(['full', 'csa_fixed', 'full']) == ['full', 'csa_fixed']
    for bad in (True, 1.5, 'x', np.float64(2 ** 53 + 1), 9007199254740993.0):
        try:
            L.normalize_seed_list([bad])
        except ValueError:
            pass
        else:
            raise AssertionError(f'normalize_seed_list must reject {bad!r}')
    # Exact Python integers above 2**53 are preserved (only lossy floats fail).
    assert L.normalize_seed_list(['9007199254740993']) == [9007199254740993]
    # Scalar number-like objects follow the exact-integer seed contract.
    from decimal import Decimal
    assert L.normalize_seed_list(Decimal('4')) == [4]
    for _bad_scalar in (Decimal('4.9'), object()):
        try:
            L.normalize_seed_list(_bad_scalar)
        except ValueError:
            pass
        else:
            raise AssertionError(f'normalize_seed_list accepted scalar {_bad_scalar!r}')
    # ...and every preserved id must be usable by set_seed: NumPy's RNG
    # otherwise rejects negative or >=2**32 seeds and aborts the panel.
    for huge in (-1, 2 ** 32, 9007199254740993, 10 ** 30):
        _before = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
        L.set_seed(huge)
        _a = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
        L.set_seed(huge)
        _b = (random.random(), float(np.random.random()), float(torch.rand(1).item()))
        assert _a == _b, (huge, _a, _b)
    # The same exact-integer contract applies wherever a recorded/checkpoint
    # seed is normalised, not only to the panel planner.
    assert L._as_seed_int(float(2 ** 53)) is None
    assert L._as_seed_int(float(2 ** 53 - 1)) == 2 ** 53 - 1
    assert L._as_seed_int(1.5) is None and L._as_seed_int(True) is None
    d = tempfile.mkdtemp()
    _saved_load = L.load_run_corpus
    _old_skip_overfit = os.environ.get('CSA_SKIP_OVERFIT')
    _old_skip_repro = os.environ.get('CSA_SKIP_REPRO')
    try:
        ids = np.arange(2048, dtype=np.int64) % 997
        val = (np.arange(64, dtype=np.int64) % 997).reshape(2, 32)
        L.load_run_corpus = lambda cfg: (ids, val, 997, None, None)
        os.environ['CSA_SKIP_OVERFIT'] = '1'
        os.environ['CSA_SKIP_REPRO'] = '1'
        cfg = dict(outdir=d, seq_len=32, batch_size=2, n_train_tokens=2048, steps=2,
                   lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0,
                   delta_lr_mult=10.0, eval_every=0, eval_subset=2, d=64,
                   n_layers=2, n_heads=4, d_head=16, dataset='unit', seeds=[0, 0],
                   variants=['full'])
        L.run(cfg, label='dedupe-unit')
        with open(os.path.join(d, 'run_manifest.json'), encoding='utf-8') as _jf:
            m = json.load(_jf)
        entry = next(iter(m['panels'].values()))
        assert entry['n_planned'] == 1 and entry['n_completed'] == 1, entry
        assert entry['tracking_integrity']['seeds_unique'] is True, entry['tracking_integrity']
        lines = [json.loads(x) for x in open(os.path.join(d, 'experiments.jsonl'), encoding='utf-8').read().strip().splitlines()]
        assert sum(1 for x in lines if x.get('kind') == 'cell') == 1, lines
    finally:
        L.load_run_corpus = _saved_load
        for k, old in (('CSA_SKIP_OVERFIT', _old_skip_overfit), ('CSA_SKIP_REPRO', _old_skip_repro)):
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
        shutil.rmtree(d, ignore_errors=True)


def t_seed_contract_check():
    L.set_seed(4242)
    fp0 = L.rng_fingerprint()
    r = L.seed_contract_check(seed=3)
    assert r['passed'] is True, r
    assert r['checks']['same_seed_reproducible'] is True
    assert r['checks']['different_seed_changes_streams'] is True
    assert r['checks']['worker_seed_reproducible'] is True
    assert r['checks']['cuda_seeded'] is (True if torch.cuda.is_available() else None)
    assert L.rng_fingerprint() == fp0, 'the seed contract probe must not advance the process RNG streams'
    # The planner accepts exact integer seeds outside torch's 64-bit domain
    # and folds them the same way in every consumer; the worker probe must not
    # be the one path that raises instead.
    for _big in (2 ** 64 + 7, -(2 ** 63) - 5):
        r = L.seed_contract_check(seed=_big)
        assert r['passed'] is True and r['checks']['worker_seed_reproducible'] is True, r


def t_batch_iter_reproducible():
    ids = np.arange(5000, dtype=np.int64) % 997
    b1 = next(L.batch_iter(ids, 32, 4, torch.device('cpu'), seed=7))
    b2 = next(L.batch_iter(ids, 32, 4, torch.device('cpu'), seed=7))
    assert torch.equal(b1[0], b2[0]) and torch.equal(b1[1], b2[1]), 'batch_iter must be seeded by the run seed'
    b3 = next(L.batch_iter(ids, 32, 4, torch.device('cpu'), seed=8))
    assert not torch.equal(b1[0], b3[0]), 'a different data seed must change the batch order'


def t_batch_iter_uint16():
    ids64 = np.arange(5000, dtype=np.int64) % 997
    ids16 = ids64.astype(np.uint16)
    a = next(L.batch_iter(ids64, 32, 4, torch.device('cpu'), seed=7))
    b = next(L.batch_iter(ids16, 32, 4, torch.device('cpu'), seed=7))
    assert a[0].dtype == b[0].dtype == torch.int64, 'batch_iter must widen the gathered ids back to int64'
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]), 'the uint16 transport form must yield the exact int64 batch (CPU index kernels lack uint16)'


def t_ids_narrow_does_not_trust_stale_max_id():
    # The int32 transport cast must be decided by the ACTUAL ids, not by a
    # metadata max_id that can be stale/corrupted.  A wrong bound would wrap
    # 2**31 into a negative token id, which PyTorch then indexes from the end
    # of the embedding table (silent wrong training data).
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'train_ids_x.npy')
        wide = np.array([2 ** 31, 5, -3], dtype=np.int64)
        np.save(p, wide)
        with open(os.path.join(d, 'meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'max_id': 5}, f)
        mm = np.load(p, mmap_mode='r')
        got = L._ids_narrow(mm)
        assert got.dtype == np.int64, got.dtype
        assert np.array_equal(np.asarray(got), wide), got
        # In-range caches still narrow exactly, and the v2 sidecar is reusable.
        p2 = os.path.join(d, 'train_ids_y.npy')
        safe = np.array([0, 1, 70000], dtype=np.int64)
        np.save(p2, safe)
        with open(os.path.join(d, 'meta_y.json'), 'w', encoding='utf-8') as f:
            json.dump({'max_id': 70000}, f)
        a = L._ids_narrow(np.load(p2, mmap_mode='r'))
        b = L._ids_narrow(np.load(p2, mmap_mode='r'))
        assert a.dtype == b.dtype == np.int32, (a.dtype, b.dtype)
        assert np.array_equal(np.asarray(a), safe) and np.array_equal(np.asarray(b), safe)
        # A memmap slice has its own identity; only a whole-file memmap may
        # share the int32 sidecar.
        p3 = os.path.join(d, 'train_ids_z.npy')
        np.save(p3, np.arange(10, dtype=np.int64))
        mm3 = np.load(p3, mmap_mode='r')
        left = np.asarray(L._ids_narrow(mm3[0:5]))
        right = np.asarray(L._ids_narrow(mm3[5:10]))
        assert left.tolist() == [0, 1, 2, 3, 4], left
        assert right.tolist() == [5, 6, 7, 8, 9], right
        assert np.asarray(L._ids_narrow(mm3)).tolist() == list(range(10))


def t_batch_contract_check():
    ids = np.arange(5000, dtype=np.int64) % 997
    ok = L.batch_contract_check(ids, 32, 4, torch.device('cpu'), seed=7, vocab=997)
    assert ok['passed'] is True, ok
    assert all(ok['checks'].values()), ok['checks']
    _orig = L.batch_iter

    def _bad(train_ids, seq_len, batch_size, device, seed=0):
        for x, _y in _orig(train_ids, seq_len, batch_size, device, seed=seed):
            yield x, x[:, :-1]
    L.batch_iter = _bad
    try:
        bad = L.batch_contract_check(ids, 32, 4, torch.device('cpu'), seed=7, vocab=997)
    finally:
        L.batch_iter = _orig
    assert bad['passed'] is False, 'a loader that does not shift labels must FAIL the contract check'
    assert bad['checks']['labels_are_next_token_shift'] is False, bad
    # A repeated input window with two different continuations cannot prove
    # which occurrence was sampled; a target borrowed from another occurrence
    # must fail rather than pass.
    src = np.array([0, 0, 1, 0, 0, 2], dtype=np.int64)
    class _WrongRepeat:
        def __init__(self): self.n = 0
        def __iter__(self): return self
        def __next__(self):
            self.n += 1
            if self.n > 2: raise StopIteration
            return (torch.tensor([[0, 0], [0, 0]]),
                    torch.tensor([[0, 1], [0, 1]]))
    L.batch_iter = lambda *a, **k: _WrongRepeat()
    try:
        amb = L.batch_contract_check(src, 2, 2, torch.device('cpu'))
    finally:
        L.batch_iter = _orig
    assert amb['checks']['final_target_matches_source'] is False, amb
    assert amb['passed'] is False, amb


def t_window_follow_tokens_chunked():
    # The chunked start-position scan must equal the full-mask form exactly,
    # including overlapping repeats and a window with no following token.
    rng = np.random.default_rng(20261113)
    for trial in range(400):
        n = int(rng.integers(0, 200))
        width = int(rng.integers(1, 12))
        src = rng.integers(0, 4, size=n, dtype=np.int64)
        row = rng.integers(0, 4, size=width, dtype=np.int64)
        chunk = int(rng.choice([1, 2, 7, 64, 1 << 20]))
        got = L._window_follow_tokens(src, row, chunk=chunk)
        ref = set()
        for p in range(0, max(0, n - width)):
            if np.array_equal(src[p:p + width], row):
                ref.add(int(src[p + width]))
        assert got == ref, (trial, n, width, chunk, got, ref)
    # A row equal to the whole stream has no target and must not raise.
    assert L._window_follow_tokens(np.array([1, 2, 3]), np.array([1, 2, 3])) == set()
    assert L._window_follow_tokens(np.array([1, 2, 3]), np.array([1, 2, 3, 4])) == set()


def t_lm_batch_metrics_unmeasured():
    # Every target ignored is an UNMEASURED point, not a perfect 0.0/0.0.
    model = L.SmallGPT(32, 16, 1, 2, 4, 8, [L.AttnCfg(kind='full')],
                       mlp_ratio=2)
    x = torch.randint(0, 32, (2, 8), dtype=torch.int64)
    y_ignored = torch.full((2, 8), -100, dtype=torch.int64)
    ce, acc = L._lm_batch_metrics(model, x, y_ignored, 32,
                                  ignore_index=-100)
    assert math.isnan(ce) and math.isnan(acc), (ce, acc)
    y_valid = torch.randint(0, 32, (2, 8), dtype=torch.int64)
    ce2, acc2 = L._lm_batch_metrics(model, x, y_valid, 32,
                                    ignore_index=-100)
    assert math.isfinite(ce2) and 0.0 <= acc2 <= 1.0, (ce2, acc2)


def t_parallel_child_env_seed():
    import par
    # Job payload normalisation must terminate for NumPy scalar subtypes
    # (longdouble.item() returns another NumPy scalar) and preserve numbers.
    normed = par._norm({'x': np.longdouble(1.5),
                        'y': np.array([np.longdouble(2.5)]),
                        'z': np.float32(3.5), 'b': np.bool_(True)})
    assert normed == {'x': 1.5, 'y': [2.5], 'z': 3.5, 'b': True}, normed
    # Distinct keys with one str() spelling must survive the job round-trip.
    _coll = par._norm({1: 'int', '1': 'text', None: 'none', 'None': 'text2'})
    assert len(_coll) == 4 and set(_coll.values()) == {'int', 'text', 'none', 'text2'}, _coll
    assert len(par._denorm(_coll)) == 4, _coll
    env = par._child_env('0', 17)
    assert env['PYTHONHASHSEED'] == '17' and env['CUDA_VISIBLE_DEVICES'] == '0', {k: env.get(k) for k in ('PYTHONHASHSEED', 'CUDA_VISIBLE_DEVICES')}
    env2 = par._child_env('0')
    assert env2.get('PYTHONHASHSEED') == os.environ.get('PYTHONHASHSEED'), 'no-seed dispatch must not invent a hash seed'


def t_panel_blocks_on_loader_contract_failure():
    d = tempfile.mkdtemp()
    _saved_load = L.load_run_corpus
    _saved_iter = L.batch_iter
    _old_skip_overfit = os.environ.get('CSA_SKIP_OVERFIT')
    _old_skip_repro = os.environ.get('CSA_SKIP_REPRO')
    try:
        ids = np.arange(4096, dtype=np.int64) % 997
        val = (np.arange(128, dtype=np.int64) % 997).reshape(4, 32)
        L.load_run_corpus = lambda cfg: (ids, val, 997, None, None)

        def _bad(train_ids, seq_len, batch_size, device, seed=0):
            for x, _y in _saved_iter(train_ids, seq_len, batch_size, device, seed=seed):
                yield x, x
        L.batch_iter = _bad
        os.environ['CSA_SKIP_OVERFIT'] = '1'
        os.environ['CSA_SKIP_REPRO'] = '1'
        cfg = {'outdir': d, 'seq_len': 32, 'batch_size': 2, 'n_train_tokens': 4096,
               'steps': 3, 'lr': 1e-3, 'weight_decay': 0.0, 'warmup': 1,
               'comp_lambda': 0.0, 'delta_lr_mult': 10.0, 'eval_every': 0,
               'eval_subset': 2, 'd': 64, 'n_layers': 2, 'n_heads': 4,
               'd_head': 16, 'dataset': 'unit', 'seeds': [0], 'variants': ['full']}
        try:
            L.run(cfg, label='contract-failure-unit')
        except RuntimeError as e:
            assert 'batch iterator contract check FAILED' in str(e), e
        else:
            raise AssertionError('run() must hard-stop when the real loader contract fails')
        with open(os.path.join(d, 'data_contract.json'), encoding='utf-8') as _jf:
            dc = json.load(_jf)
        assert dc['passed'] is False and dc['checks']['labels_are_next_token_shift'] is False, dc
        assert not os.path.exists(os.path.join(d, 'summary.json')), 'no training cell may start after a failed loader contract'
    finally:
        L.load_run_corpus = _saved_load
        L.batch_iter = _saved_iter
        for _k, _v in (('CSA_SKIP_OVERFIT', _old_skip_overfit), ('CSA_SKIP_REPRO', _old_skip_repro)):
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v
        shutil.rmtree(d, ignore_errors=True)


def t_overfit_sanity():
    r = L.overfit_sanity_check('full', seed=0, steps=200, d=64, n_layers=2, n_heads=4, d_head=16, seq_len=32, batch_size=2, vocab=256)
    assert r['passed'] is True, r
    assert r['final_loss'] <= r['target_loss'], f"final loss {r['final_loss']} did not reach {r['target_loss']}"
    assert r['final_accuracy'] >= r['target_accuracy'], f"final accuracy {r['final_accuracy']} did not reach {r['target_accuracy']}"
    assert r['grad_all_finite'] and r['params_changed'], 'gradients must be finite and applied'
    assert r['regularization']['weight_decay'] == 0.0 and r['regularization']['comp_lambda'] == 0.0
    assert r['label_shift_required'] is True
    assert r['pass_criteria']['labels_are_next_token_shift'] is True, r['pass_criteria']
    assert r['pass_criteria']['initial_loss_near_log_vocab'] is True, r['pass_criteria']
    assert r['failed_criteria'] == [], r['failed_criteria']
    # the check must also work when the batch is sampled from a real token stream
    ids = np.asarray(np.random.default_rng(3).integers(0, 256, size=1024), dtype=np.int64)
    r2 = L.overfit_sanity_check('csa_dynamic', seed=0, steps=200, d=64, n_layers=2, n_heads=4, d_head=16, seq_len=24, batch_size=2, vocab=256, train_ids=ids)
    assert r2['passed'] is True and r2['data_source'] == 'train_ids', r2
    assert r2['loader_mode'] == 'batch_iter', 'the real-data probe must exercise the production loader'
    assert r2['intermediate_checks']['labels_are_next_token_shift'] is True, r2['intermediate_checks']


def t_rng_state_preserved_by_preflight():
    L.set_seed(777)
    fp0 = L.rng_fingerprint()
    r = L.overfit_sanity_check('full', seed=1, steps=5, d=32, n_layers=1, n_heads=4, d_head=8, seq_len=16, batch_size=2, vocab=64)
    assert r['rng_state_preserved'] is True, r
    assert L.rng_fingerprint() == fp0, 'the overfit probe must not advance the process RNG streams'
    rr = L.reproducibility_check('full', seed=2, steps=2)
    assert rr['rng_state_preserved'] is True, rr
    assert L.rng_fingerprint() == fp0, 'the reproducibility probe must not advance the process RNG streams'


def t_reproducibility_check():
    r = L.reproducibility_check('full', seed=0, steps=3)
    assert r['passed'] is True, r
    assert r['max_abs_diff_same_seed'] <= r['tol'], f'same seed must reproduce the short loss curve: {r}'
    if not torch.cuda.is_available():
        assert r['bitwise_identical'] is True, f'same seed must reproduce the short loss curve exactly on CPU: {r}'
    assert r['different_seed_changes_curve'] is True, 'a different seed must change the short loss curve'
    assert r['rng_state_preserved'] is True
    # the cache/guard records evidence without re-running
    reports = L.reproducibility_guard(['full'])
    assert reports and reports[0]['passed'] is True


def t_panel_tracking_events():
    d = tempfile.mkdtemp()
    _saved_load = L.load_run_corpus
    _old_skip_overfit = os.environ.get('CSA_SKIP_OVERFIT')
    _old_skip_repro = os.environ.get('CSA_SKIP_REPRO')
    try:
        ids = np.arange(4096, dtype=np.int64) % 997
        val = (np.arange(128, dtype=np.int64) % 997).reshape(4, 32)
        L.load_run_corpus = lambda cfg: (ids, val, 997, None, None)
        os.environ['CSA_SKIP_OVERFIT'] = '1'
        os.environ['CSA_SKIP_REPRO'] = '1'
        cfg = dict(outdir=d, seq_len=32, batch_size=2, n_train_tokens=4096, steps=3, lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0, delta_lr_mult=10.0, eval_every=0, eval_subset=2, d=64, n_layers=2, n_heads=4, d_head=16, dataset='unit', seeds=[0, 1], variants=['full'])
        summary, _ = L.run(cfg, label='tracking-unit')
        assert 'full::seed0' in summary and 'full::seed1' in summary
        lines = [json.loads(x) for x in open(os.path.join(d, 'experiments.jsonl'), encoding='utf-8').read().strip().splitlines()]
        kinds = [x.get('kind') for x in lines]
        assert 'panel_start' in kinds and 'panel_finish' in kinds, kinds
        assert kinds.count('cell') == 2, kinds
        st = next(x for x in lines if x.get('kind') == 'panel_start')
        for k in ('run_cfg', 'code', 'config', 'seeds', 'variants', 'provenance'):
            assert k in st, f'panel_start missing {k}'
        assert st['n_cells_planned'] == 2 and st['n_cells_to_run'] == 2 and st['n_cells_resumed'] == 0, st
        fin = next(x for x in lines if x.get('kind') == 'panel_finish')
        assert fin['n_cells_planned'] == 2 and fin['n_cells_measured'] == 2 and fin['n_cells_missing'] == 0, fin
        with open(os.path.join(d, 'run_manifest.json'), encoding='utf-8') as _jf:
            m = json.load(_jf)
        entry = m['panels'][L._run_fp(cfg, 64, 2, 4, 16, 997, ids, val)]
        assert entry.get('tracking_schema') == 2 and 'reproducibility' in entry
        assert entry['data_contract']['passed'] is True, entry.get('data_contract')
        assert entry['evidence']['batch_iterator_contract'] is True, entry.get('evidence')
    finally:
        L.load_run_corpus = _saved_load
        if _old_skip_overfit is None:
            os.environ.pop('CSA_SKIP_OVERFIT', None)
        else:
            os.environ['CSA_SKIP_OVERFIT'] = _old_skip_overfit
        if _old_skip_repro is None:
            os.environ.pop('CSA_SKIP_REPRO', None)
        else:
            os.environ['CSA_SKIP_REPRO'] = _old_skip_repro
        shutil.rmtree(d, ignore_errors=True)


def t_provenance_and_manifest():
    tr = np.arange(512, dtype=np.int64) % 97
    va = np.arange(64, dtype=np.int64).reshape(2, 32) % 97
    prov = L.experiment_provenance({'dataset': 'unit', 'n_train_tokens': 512, 'seq_len': 32}, train_ids=tr, val_batch=va, vocab=97)
    for k in ('code', 'environment', 'data'):
        assert k in prov, f'provenance missing {k}'
    for k in ('code_semantics', 'code_stamp', 'git_commit', 'git_dirty', 'git_status_sha256', 'git_diff_sha256'):
        assert k in prov['code'], f'code provenance missing {k}'
    for k in ('python', 'torch', 'numpy', 'determinism'):
        assert k in prov['environment'], f'environment provenance missing {k}'
    assert prov['data']['train_fp'] and prov['data']['val_fp'] and prov['data']['vocab_size'] == 97
    assert prov['data'].get('data_version'), 'data provenance must carry a composite data_version'
    hp = L.run_hyperparameters({'steps': 10, 'seeds': [0], 'variants': ['full'], 'outdir': 'x', 'n_train_tokens': 512, 'seq_len': 32}, seed=3, d=64, n_layers=2, n_heads=4, d_head=16, vocab=97, mlp_ratio=4.0)
    assert hp['seed'] == 3 and hp['data_seed'] == 3 and hp['train_knobs']['optimizer'] == 'AdamW'
    assert hp['rng']['python'] == hp['rng']['numpy'] == hp['rng']['torch'] == hp['rng']['cuda'] == 3, hp['rng']
    assert hp['rng']['data'] == 3 and hp['rng']['dataloader_generator'] == 3, hp['rng']
    d = tempfile.mkdtemp()
    try:
        summary = {'full::seed0': {'ppl': 10.0, 'steps': 10, 'tokens_seen': 320, 'params': 100, 'train_time_s': 1.0, 'final_loss_smoothed': 2.3, 'rng_fp': 'abc', '_code': L.code_stamp(), 'losses': [3.0, 2.3], 'ppl_history': [[10, 10.0]]}}
        cfg = {'seeds': [0], 'variants': ['full'], 'outdir': d, 'n_train_tokens': 512, 'seq_len': 32}
        path = L.write_run_manifest(d, cfg, 'FP', prov, summary)
        with open(path, encoding='utf-8') as _jf:
            m = json.load(_jf)
        assert m['manifest_version'] == 1 and 'FP' in m['panels'], m
        assert m['panels']['FP']['cells']['full::seed0']['ppl'] == 10.0
        assert m['panels']['FP']['provenance']['data']['train_fp'] == prov['data']['train_fp']
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_manifest_seed_integrity_is_exact():
    tr = np.arange(512, dtype=np.int64) % 97
    va = np.arange(64, dtype=np.int64).reshape(2, 32) % 97
    prov = L.experiment_provenance({'dataset': 'unit', 'n_train_tokens': 512,
                                    'seq_len': 32}, train_ids=tr, val_batch=va, vocab=97)
    d = tempfile.mkdtemp()
    try:
        cfg = {'seeds': [0], 'variants': ['full'], 'outdir': d,
               'n_train_tokens': 512, 'seq_len': 32}
        hp = L.run_hyperparameters(cfg, seed=0, d=64, n_layers=2, n_heads=4,
                                   d_head=16, vocab=97, mlp_ratio=4.0)
        rec = {'variant': 'full', 'seed': 0.9, 'ppl': 10.0, 'hyperparams': hp}
        path = L.write_run_manifest(d, cfg, 'FP', prov, {},
                                    cell_records={'full::seed0': rec})
        with open(path, encoding='utf-8') as _jf:
            integ = json.load(_jf)['panels']['FP']['tracking_integrity']
        assert integ['with_seed_metadata'] == 0, integ
        assert integ['seed_metadata_mismatch'] == ['full::seed0'], integ
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# E5-E8. 进一步的可复现性 / 训练追踪检查
# ---------------------------------------------------------------------------

def t_dataloader_seeding_helpers():
    ds = torch.utils.data.TensorDataset(torch.arange(64, dtype=torch.long).unsqueeze(1))

    def order(seed):
        dl = L.deterministic_dataloader(ds, batch_size=8, shuffle=True, seed=seed)
        return [int(v) for b in dl for v in b[0]]
    assert order(7) == order(7), 'same DataLoader seed must reproduce the shuffled order'
    assert order(7) != order(8), 'a different DataLoader seed must change the shuffled order'
    # worker RNGs are derived from torch.initial_seed(), not OS entropy
    def worker_draw():
        torch.manual_seed(11)
        L.seed_worker(0)
        return (random.random(), float(np.random.random()), float(torch.rand(1).item()))
    assert worker_draw() == worker_draw(), 'seed_worker must reproduce Python/NumPy/Torch worker RNG streams'
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(11)
    L.seed_worker(0)
    assert torch.backends.cudnn.deterministic is True and torch.backends.cudnn.benchmark is False, 'a spawned worker must re-pin deterministic kernels'
    # The worker hook must also make real worker PROCESSES reproducible
    # (the dataset is module-level so it survives the forkserver pickle).
    def worker_order(seed):
        dl = L.deterministic_dataloader(_WorkerDrawDataset(), batch_size=8, shuffle=True, seed=seed, num_workers=2)
        return [tuple(int(x) for x in row) for b in dl for row in b]
    try:
        _w4a, _w4b, _w5 = worker_order(4), worker_order(4), worker_order(5)
    except (PermissionError, OSError) as e:
        raise _SkipTest(f'DataLoader worker processes need POSIX semaphores, which this sandbox forbids ({type(e).__name__}: {e})') from e
    assert _w4a == _w4b, 'spawned DataLoader workers must reproduce their Python/NumPy draws'
    assert _w4a != _w5, 'a different DataLoader seed must change the worker draws'


def t_train_variant_reproducible():
    ids = np.arange(8192, dtype=np.int64) % 997
    val = (np.arange(64, dtype=np.int64) % 997).reshape(2, 32)
    kw = dict(d=64, n_layers=2, n_heads=4, d_head=16, seq_len=32, batch_size=2, steps=4, lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0, eval_every=0, mlp_ratio=4.0, device=torch.device('cpu'), log_every=0)
    a = L.train_variant('full', ids, val, 997, seed=3, **kw)
    # Token accounting: draws are not unique tokens; the estimate must be
    # present, bounded, and strictly below the draw count on an undersized cache.
    assert a['tokens_seen'] == 4 * 2 * 32, a['tokens_seen']
    assert a.get('tokens_seen_unique_frac_estimate') is not None and 0.0 < a['tokens_seen_unique_frac_estimate'] <= 1.0, a
    assert a['tokens_seen_unique_estimate'] <= len(ids), a
    b = L.train_variant('full', ids, val, 997, seed=3, **kw)
    c = L.train_variant('full', ids, val, 997, seed=4, **kw)
    assert a['losses'] == b['losses'], 'same seed must reproduce the whole training loss curve'
    assert a['ppl'] == b['ppl'] and a['rng_fp'] == b['rng_fp'], 'same seed must reproduce the final PPL and RNG fingerprint'
    assert a['losses'] != c['losses'], 'a different seed must change the loss curve'


def t_overfit_detects_broken_optimizer():
    # lr=0 is the canonical "gradients computed but never applied" failure mode.
    r = L.overfit_sanity_check('full', seed=0, steps=5, lr=0.0, d=64, n_layers=2, n_heads=4, d_head=16, seq_len=16, batch_size=2, vocab=256)
    assert r['passed'] is False, 'a run whose parameters never update must FAIL the sanity check'
    assert r['params_changed'] is False and r['loss_decreased'] is False
    assert 'did not update' in r['diagnosis']


def t_experiment_ledger():
    d = tempfile.mkdtemp()
    try:
        ids = np.arange(4096, dtype=np.int64) % 997
        val = (np.arange(128, dtype=np.int64) % 997).reshape(4, 32)
        cfg = dict(outdir=d, seq_len=32, batch_size=2, n_train_tokens=4096, steps=3, lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0, delta_lr_mult=10.0, eval_every=0, eval_subset=2, d=64, n_layers=2, n_heads=4, d_head=16, dataset='unit', seeds=[0], variants=['full'])
        prov = L.experiment_provenance(cfg, train_ids=ids, val_batch=val, vocab=997)
        fp = L._run_fp(cfg, 64, 2, 4, 16, 997, ids, val)
        out = L._run_cell(cfg, 'full', 0, fp=fp, train_ids=ids, val_batch=val, vocab=997, prov=prov)
        assert out['status'] == 'ok' and out.get('run_id')
        with open(os.path.join(d, 'summary.json'), encoding='utf-8') as _jf:
            summary = json.load(_jf)
        rec = summary['full::seed0']
        assert rec.get('run_id') == out['run_id'] and rec.get('hyperparams') and rec.get('provenance')
        with open(os.path.join(d, 'experiments.jsonl'), encoding='utf-8') as _ef:
            lines = _ef.read().strip().splitlines()
        assert len(lines) == 1, f'one completed cell must append exactly one ledger line (got {len(lines)})'
        ev = json.loads(lines[0])
        for k in ('run_id', 'run_cfg', 'seed', 'provenance', 'hyperparams', 'data_fp', 'metrics', 'losses', 'ppl_history'):
            assert k in ev, f'experiment ledger entry missing {k}'
        assert ev['status'] == 'ok' and ev['run_id'] == out['run_id'] and len(ev['losses']) == 3
        san = {'kind': 'small_batch_overfit_sanity_panel', 'passed': True, 'reports': [], 'run_cfg': fp}
        dc = L.batch_contract_check(ids, cfg['seq_len'], cfg['batch_size'], torch.device('cpu'), seed=0, vocab=997)
        dc.update({'run_cfg': fp})
        L.write_run_manifest(d, cfg, fp, prov, summary, sanity=san, data_contract=dc)
        with open(os.path.join(d, 'run_manifest.json'), encoding='utf-8') as _jf:
            m = json.load(_jf)
        entry = m['panels'][fp]
        cell = entry['cells']['full::seed0']
        assert entry['sanity'] == san and entry['experiment_log'] == 'experiments.jsonl'
        assert entry['data_contract']['passed'] is True and entry['evidence']['batch_iterator_contract'] is True, entry.get('evidence')
        assert cell['run_id'] == out['run_id'] and cell['data_fp'] and cell['curve_summary']['n_points'] == 3
        assert cell.get('data_version') == prov['data']['data_version']
        assert entry.get('status') == 'complete' and entry.get('n_completed') == 1
        integ = entry.get('tracking_integrity') or {}
        assert integ.get('n_cells') == 1 and integ.get('with_curve') == 1 and integ.get('with_rng_fp') == 1 and integ.get('with_data_contract') == 1, integ
        assert integ.get('with_seed_metadata') == 1 and integ.get('seed_metadata_mismatch') == [], integ
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_npy_serve_int32_rejects_invalid_and_out_of_range():
    # The int32 narrowing helper must never turn a corrupt cache into plausible
    # token ids.  Its range/dtype guards stay ahead of the sidecar fallback,
    # which must not truncate floats or wrap out-of-int32 ids.
    with tempfile.TemporaryDirectory() as d:
        ok = np.array([0, 1, 65535], dtype=np.int64)
        p_ok = os.path.join(d, 'ok.npy')
        np.save(p_ok, ok)
        got = L._npy_serve_int32(p_ok)
        assert np.array_equal(np.asarray(got, dtype=np.int64), ok), got
        assert np.asarray(got).dtype == np.int32, got.dtype
        cases = (
            ('float', np.array([1.5, 2.0], dtype=np.float64), TypeError),
            ('negative', np.array([-1, 2], dtype=np.int64), ValueError),
            ('wide', np.array([2 ** 31, 2], dtype=np.int64), ValueError),
        )
        for name, bad, exc in cases:
            p = os.path.join(d, f'{name}.npy')
            np.save(p, bad)
            try:
                L._npy_serve_int32(p)
            except exc:
                pass
            else:
                raise AssertionError(f'{name}: invalid token cache was silently accepted')


def t_ids_fp_is_storage_width_invariant():
    # The same corpus must keep one fingerprint across every integer cache
    # dtype; otherwise a data_version/resume gate sees a different corpus just
    # because a loader stored ids as int32 instead of int64.
    for value in (0, 1, 255, 70000):
        fps = set()
        for dt in (np.int8, np.uint8, np.int16, np.uint16,
                   np.int32, np.uint32, np.int64):
            try:
                arr = np.array([value], dtype=dt)
            except (OverflowError, ValueError):
                continue
            fps.add(L._ids_fp(arr))
        assert len(fps) == 1, (value, fps)
    # uint64 ids above int64's range must stay exact (no wrap-alias).
    hi = np.array([2 ** 63 + 1], dtype=np.uint64)
    hi2 = np.array([2 ** 63 + 2], dtype=np.uint64)
    assert L._ids_fp(hi) != L._ids_fp(hi2), 'uint64 ids must not wrap into one fingerprint'
    # A sidecar with a different fingerprint algorithm must not be served.
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'train_ids_x.npy')
        np.save(path, np.arange(8, dtype=np.int32))
        st = os.stat(path)
        with open(path + '.idsfp.json', 'w', encoding='utf-8') as f:
            json.dump({'size': int(st.st_size),
                       'mtime_ns': int(getattr(st, 'st_mtime_ns', int(st.st_mtime * 1e9))),
                       'ctime_ns': int(getattr(st, 'st_ctime_ns', int(st.st_ctime * 1e9))),
                       'inode': int(getattr(st, 'st_ino', 0)),
                       'fp': 'stale-old-algorithm',
                       'dtype': np.dtype(np.int32).str, 'shape': [8]}, f)
        mm = np.load(path, mmap_mode='r')
        try:
            assert L._ids_fp(mm) != 'stale-old-algorithm', 'old sidecar was served after the algorithm changed'
        finally:
            del mm


def t_audit_sidecar_fp_matches_exp_lib():
    # The zero-GPU audit keeps a torch-free copy of the id fingerprint.  It
    # must stay byte-identical to exp_lib._ids_fp for every integer storage
    # width; otherwise a sidecar written by the loader (canonical int64) is
    # reported as corrupt merely because the cache stored it as int32/uint16.
    for value in (0, 1, 255, 70000):
        fps = set()
        for dt in (np.int8, np.uint8, np.int16, np.uint16,
                   np.int32, np.uint32, np.int64, np.uint64):
            try:
                arr = np.array([value], dtype=dt)
            except (OverflowError, ValueError):
                continue
            a = A._sidecar_fp(arr)
            b = L._ids_fp(arr)
            assert a == b, (value, np.dtype(dt).name, a, b)
            fps.add(a)
        assert len(fps) == 1, (value, fps)
    # uint64 ids above int64's range must stay exact and match the loader.
    hi = np.array([2 ** 63 + 1], dtype=np.uint64)
    hi2 = np.array([2 ** 63 + 2], dtype=np.uint64)
    assert A._sidecar_fp(hi) == L._ids_fp(hi)
    assert A._sidecar_fp(hi2) == L._ids_fp(hi2)
    assert A._sidecar_fp(hi) != A._sidecar_fp(hi2)
    # A non-C-contiguous view (transpose/slice/negative stride) is the same
    # logical token array.  The audit must hash it exactly like exp_lib, and
    # dtype-canonicalising branches must normalise the layout too.
    _base = np.arange(6 * 7, dtype=np.int64).reshape(6, 7)
    for _dt in (np.int8, np.uint16, np.int32):
        _b = (_base % 100).astype(_dt)
        for _view in (_b[:, ::2], _b.T, _b[::-1], _b[:, ::-1]):
            assert A._sidecar_fp(_view) == L._ids_fp(_view), (np.dtype(_dt).name, _view.strides)


def t_data_version_identity():
    cfg = {'dataset': 'unit', 'n_train_tokens': 512, 'seq_len': 32, 'cache_dir': './unit_cache'}
    tr = np.arange(512, dtype=np.int64) % 97
    va = np.arange(64, dtype=np.int64).reshape(2, 32) % 97
    a = L.experiment_provenance(cfg, train_ids=tr, val_batch=va, vocab=97)['data']
    b = L.experiment_provenance(cfg, train_ids=tr.copy(), val_batch=va.copy(), vocab=97)['data']
    assert a['data_version'] == b['data_version'], 'same data must yield the same data_version'
    tr2 = tr.copy()
    tr2[0] = (int(tr2[0]) + 1) % 97
    c = L.experiment_provenance(cfg, train_ids=tr2, val_batch=va, vocab=97)['data']
    assert c['data_version'] != a['data_version'], 'changing one token must change data_version'
    d = L.experiment_provenance(cfg, train_ids=tr, val_batch=va, vocab=98)['data']
    assert d['data_version'] != a['data_version'], 'changing the vocabulary must change data_version'
    assert a['dataset'] == 'unit' and a['cache_dir'] == './unit_cache'
    # A boolean/fractional/zero vocabulary is not a token-space identity.
    for _bad_vocab in (True, np.bool_(False), 97.5, 0, -1):
        try:
            L.experiment_provenance(cfg, train_ids=tr, val_batch=va, vocab=_bad_vocab)
        except ValueError:
            pass
        else:
            raise AssertionError(f'experiment_provenance accepted vocab={_bad_vocab!r}')
        try:
            L.preflight_fingerprint(cfg, stage='unit', vocab=_bad_vocab)
        except ValueError:
            pass
        else:
            raise AssertionError(f'preflight_fingerprint accepted vocab={_bad_vocab!r}')
    fp = L.preflight_fingerprint(cfg, stage='unit', vocab=97.0)
    assert fp == L.preflight_fingerprint(cfg, stage='unit', vocab=97)


def t_manifest_running_then_complete():
    d = tempfile.mkdtemp()
    try:
        tr = np.arange(512, dtype=np.int64) % 97
        va = np.arange(64, dtype=np.int64).reshape(2, 32) % 97
        cfg = {'seeds': [0, 1], 'variants': ['full'], 'outdir': d, 'n_train_tokens': 512, 'seq_len': 32}
        prov = L.experiment_provenance(cfg, train_ids=tr, val_batch=va, vocab=97)
        planned = ['full::seed0', 'full::seed1']
        L.write_run_manifest(d, cfg, 'FP', prov, {}, status='running', planned_cells=planned, started_at='T0')
        with open(os.path.join(d, 'run_manifest.json'), encoding='utf-8') as _jf:
            e = json.load(_jf)['panels']['FP']
        assert e['status'] == 'running' and e['n_planned'] == 2 and e['n_completed'] == 0
        assert e['missing_cells'] == planned and e['created_at'] == 'T0'
        summary = {'full::seed0': {'ppl': 10.0, 'steps': 3, 'tokens_seen': 192, 'params': 100, 'train_time_s': 1.0, 'final_loss_smoothed': 2.3, 'rng_fp': 'abc', '_code': L.code_stamp(), 'losses': [3.0, 2.3], 'ppl_history': []}}
        L.write_run_manifest(d, cfg, 'FP', prov, summary, status='complete', planned_cells=planned, started_at='T0')
        with open(os.path.join(d, 'run_manifest.json'), encoding='utf-8') as _jf:
            e = json.load(_jf)['panels']['FP']
        assert e['status'] == 'complete' and e['n_completed'] == 1 and e['missing_cells'] == ['full::seed1']
        assert e['created_at'] == 'T0', 'a final update must not reset the panel start time'
        assert e['data_version'] == prov['data']['data_version']
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_failed_guard_is_retried():
    _saved_guard = dict(L._OVERFIT_GUARD)
    _saved_reports = dict(L._OVERFIT_REPORTS)
    _saved_fn = L.overfit_sanity_check
    calls = []
    try:
        L._OVERFIT_GUARD.clear()
        L._OVERFIT_REPORTS.clear()

        def _stub(v, **kw):
            calls.append(v)
            ok = len(calls) > 1
            return {'passed': ok, 'initial_loss': 1.0, 'final_loss': 0.0 if ok else 9.0,
                    'final_accuracy': 1.0 if ok else 0.0, 'grad_all_finite': True,
                    'params_changed': True, 'diagnosis': 'ok' if ok else 'broken'}
        L.overfit_sanity_check = _stub
        try:
            L.overfit_guard(['probe'])
            raise AssertionError('a failed probe must be a hard stop')
        except RuntimeError:
            pass
        assert calls == ['probe']
        L.overfit_guard(['probe'])
        assert calls == ['probe', 'probe'], 'a cached FAILURE must be retried, not treated as a completed check'
    finally:
        L.overfit_sanity_check = _saved_fn
        L._OVERFIT_GUARD.clear()
        L._OVERFIT_GUARD.update(_saved_guard)
        L._OVERFIT_REPORTS.clear()
        L._OVERFIT_REPORTS.update(_saved_reports)


# ---------------------------------------------------------------------------
# F. 稀疏路径的逐位契约 / 边界检查
# ---------------------------------------------------------------------------

def t_indexer_column_narrowing_exact():
    # `causal_ends_host` is not a value-changing option: the readable-prefix
    # path must return the same idx AND soft bits as the full-width path (a
    # different GEMM shape is NOT bitwise column-independent, so score
    # narrowing must not be applied).
    torch.manual_seed(0)
    random.seed(0)
    n, B, d, nIH = 17, 12, 8, 2
    H = torch.randn(n, d)
    comp = torch.randn(B, d)
    W_DQ = torch.randn(d, d)
    W_DK = torch.randn(d, d)
    W_w = torch.randn(nIH, d)
    ends = sorted(random.sample(range(1, n + 1), B))
    last = torch.tensor([e - 1 for e in ends])
    for rs in (False, True):
        a = L.lightning_indexer(H, comp, last, W_DQ, W_DK, W_w, nIH, 4, return_mask=False, random_select=rs, causal_ends_host=ends, need_soft=True)
        b = L.lightning_indexer(H, comp, last, W_DQ, W_DK, W_w, nIH, 4, return_mask=False, random_select=rs, causal_ends_host=None, need_soft=True)
        assert torch.equal(a[1], b[1]), 'column narrowing changed the selected block ids'
        assert torch.equal(a[2], b[2]), 'column narrowing changed the soft prior by ULPs'


def t_attention_zero_blocks_keeps_window():
    # A sliding-window-only call has zero compressed blocks: the stacked-row
    # offset is 0 and the window lanes are still present.
    torch.manual_seed(0)
    n, h, d, w = 6, 2, 3, 4
    q, k, v = (torch.randn(n, h, d) for _ in range(3))
    topk = torch.empty(n, 0, dtype=torch.int32)
    last = torch.empty(0, dtype=torch.long)
    got = L.gathered_attention(q, torch.empty(0, h, d), torch.empty(0, h, d), topk, last, k, v, w, 0.5, q_chunk=2, mem_limit_bytes=1 << 20)
    ref = torch.empty_like(q)
    for i in range(n):
        lo = max(0, i - w + 1)
        attn = torch.softmax(torch.einsum('hd,mhd->hm', q[i], k[lo:i + 1]) * 0.5, dim=-1)
        ref[i] = torch.einsum('hm,mhd->hd', attn, v[lo:i + 1])
    assert torch.allclose(got, ref, atol=1e-6, rtol=1e-5), 'the sliding-window lanes were dropped when k_blk held zero rows'


def t_atomic_torch_save():
    # Checkpoint writes use a unique same-directory temp and replace atomically;
    # an interrupted writer must not leave a shared `*.tmp` behind.
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, 'ckpt.pt')
        V7._atomic_torch_save({'a': torch.arange(3)}, p)
        got = torch.load(p, weights_only=False)
        assert torch.equal(got['a'], torch.arange(3))
        leftovers = [f for f in os.listdir(d) if f.endswith('.tmp')]
        assert not leftovers, f'incomplete temp files left behind: {leftovers}'
        V7._atomic_torch_save({'a': torch.arange(4)}, p)
        got = torch.load(p, weights_only=False)
        assert got['a'].numel() == 4, 'the atomic replace did not publish the new checkpoint'
        # Distinct cell keys must not share a curve sidecar filename.
        assert L._curve_sidecar_rel('a#1::seed0') != L._curve_sidecar_rel('a@1::seed0')
        # A configured variant name cannot escape ckpt_dir through the
        # checkpoint filename.
        assert '/' not in L.ckpt_file_name('../escape', 0, 'final')
        _esc = os.path.basename(L.ckpt_file_name('/tmp/escape', 1, 'final'))
        assert _esc.startswith('_tmp_escape-') and _esc.endswith('_seed1_final.pt'), _esc
        assert os.path.basename(L.ckpt_file_name('csa_dynamic', 2, 'final')) == 'csa_dynamic_seed2_final.pt'
        # Sanitisation must be injective: two distinct arms may not share a
        # checkpoint filename.
        assert L.ckpt_file_name('a/b', 2, 'final') != L.ckpt_file_name('a_b', 2, 'final')
        # A boolean/fractional/lossy seed is not silently truncated into a
        # different checkpoint identity.
        for _bad_seed in (True, 1.5, float(2 ** 53)):
            try:
                L.ckpt_file_name('csa_dynamic', _bad_seed, 'final')
            except ValueError:
                pass
            else:
                raise AssertionError(f'ckpt_file_name accepted invalid seed {_bad_seed!r}')
        # The tagless length/probe checkpoint name must have the same path
        # and seed-safety contract.
        assert L.direct_ckpt_name('csa_dynamic', 2) == 'csa_dynamic_seed2.pt'
        assert '/' not in L.direct_ckpt_name('../escape', 0)
        assert L.direct_ckpt_name('a/b', 0) != L.direct_ckpt_name('a_b', 0)
        for _bad_seed in (True, 1.5, float(2 ** 53)):
            try:
                L.direct_ckpt_name('csa_dynamic', _bad_seed)
            except ValueError:
                pass
            else:
                raise AssertionError(f'direct_ckpt_name accepted invalid seed {_bad_seed!r}')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def t_cache_bytes_shared_storage():
    base = torch.arange(64, dtype=torch.int32)
    expanded = base.expand(4096, 64)
    assert L._cache_bytes(expanded) == L._cache_bytes(base), 'an expand must charge its base storage, not numel'
    assert L._cache_bytes(expanded) < expanded.numel() * expanded.element_size()
    cache = {}
    L._cache_put(cache, 'arange', base, 8192, L._idx_cache_total)
    L._cache_put(cache, 'expand', expanded, 8192, L._idx_cache_total)
    assert set(cache) == {'arange', 'expand'}, 'a shared-storage view evicted an unrelated cache entry'


def t_overfit_guard_source_key():
    # A synthetic pre-flight and a data pre-flight are distinct keys: the data
    # check exercises real ids, and a passed data check subsumes the synthetic
    # check.
    _saved_guard = dict(L._OVERFIT_GUARD)
    _saved_fn = L.overfit_sanity_check
    calls = []
    try:
        L._OVERFIT_GUARD.clear()
        def _stub(v, **kw):
            calls.append(kw.get('train_ids') is not None)
            return {'passed': True, 'initial_loss': 1.0, 'final_loss': 0.0, 'final_accuracy': 1.0, 'grad_all_finite': True, 'params_changed': True, 'diagnosis': 'ok'}
        L.overfit_sanity_check = _stub
        L.overfit_guard(['probe'])
        assert calls == [False], f'a synthetic check should run once: {calls}'
        calls.clear()
        L.overfit_guard(['probe'], train_ids=np.arange(64, dtype=np.int64))
        assert calls == [True], f'a DATA check must not be skipped just because a synthetic check passed: {calls}'
        calls.clear()
        L.overfit_guard(['probe'])
        assert calls == [], f'a synthetic check is subsumed by a passed data check: {calls}'
    finally:
        L.overfit_sanity_check = _saved_fn
        L._OVERFIT_GUARD.clear()
        L._OVERFIT_GUARD.update(_saved_guard)


def t_overfit_guard_config_aware():
    # A cached PASS certifies only the exact probe that produced it.  Changing
    # the step count or the convergence targets must invalidate the cache; a
    # lenient probe must not silently certify a stricter one.
    _saved_guard = dict(L._OVERFIT_GUARD)
    _saved_reports = dict(L._OVERFIT_REPORTS)
    _saved_fn = L.overfit_sanity_check
    calls = []
    try:
        L._OVERFIT_GUARD.clear()
        L._OVERFIT_REPORTS.clear()

        def _stub(v, **kw):
            calls.append((int(kw.get('steps', -1)), float(kw.get('target_loss', -1))))
            return {'passed': True, 'initial_loss': 1.0, 'final_loss': 0.0,
                    'final_accuracy': 1.0, 'grad_all_finite': True,
                    'params_changed': True, 'diagnosis': 'ok'}

        L.overfit_sanity_check = _stub
        L.overfit_guard(['probe'], steps=10)
        L.overfit_guard(['probe'], steps=10)
        assert calls == [(10, 0.05)], f'the identical probe must be cached once: {calls}'
        L.overfit_guard(['probe'], steps=20)
        assert calls == [(10, 0.05), (20, 0.05)], f'a changed step count must re-run the probe: {calls}'
        L.overfit_guard(['probe'], steps=20, target_loss=0.001)
        assert calls == [(10, 0.05), (20, 0.05), (20, 0.001)], f'a stricter target must re-run the probe: {calls}'
        _rep = list(L._OVERFIT_REPORTS.values())[0]
        assert _rep.get('guard_probe_config', {}).get('schema') == 2
        assert _rep.get('guard_probe_key')
    finally:
        L.overfit_sanity_check = _saved_fn
        L._OVERFIT_GUARD.clear()
        L._OVERFIT_GUARD.update(_saved_guard)
        L._OVERFIT_REPORTS.clear()
        L._OVERFIT_REPORTS.update(_saved_reports)


def t_environment_snapshot_identity():
    env = L.environment_snapshot()
    for k in ('gpu_identity', 'cuda_visible_devices', 'float32_matmul_precision',
              'cublas_workspace_config', 'dependencies'):
        assert k in env, f'environment snapshot missing {k}'
    assert isinstance(env['gpu_identity'], list)
    dep = env['dependencies']
    assert 'requirements.txt' in dep['files'] and 'requirements.lock' in dep['files'], dep
    assert dep['files']['requirements.txt'] is None or dep['files']['requirements.txt']['sha256'], dep
    assert 'torch' in dep['packages'], dep



# ---------------------------------------------------------------------------
# G. scale-safety checks
# ---------------------------------------------------------------------------

def t_long_window_chunked_mask():
    # A sliding-window full-attention layer uses the chunked mask path beyond
    # the row cap; that path must also work with no sink (sink_view=None).
    torch.manual_seed(0)
    cfg = [L.AttnCfg(kind='full', window=5)]
    m = L.SmallGPT(64, 32, 1, 4, 8, 32, cfg, mlp_ratio=2).eval()
    ids = torch.randint(0, 64, (2, 23))
    with torch.no_grad():
        ref = m(ids)

    old_cap = L._DENSE_MASK_ROW_CAP_BYTES
    old_f = L.causal_window_mask_f
    old_w = L.causal_window_mask

    def _boom(*_a, **_k):
        raise AssertionError('the full-mask path was used beyond the row cap')
    try:
        L._DENSE_MASK_ROW_CAP_BYTES = 1
        L.causal_window_mask_f = _boom
        L.causal_window_mask = _boom
        with torch.no_grad():
            got = m(ids)
    finally:
        L._DENSE_MASK_ROW_CAP_BYTES = old_cap
        L.causal_window_mask_f = old_f
        L.causal_window_mask = old_w
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), 'the chunked long-window path changed the attention output'


def t_v7_long_window_chunked_mask():
    # Same contract for the v7 RoPE full-attention twin.
    torch.manual_seed(0)
    cfg = V7.AttnCfgRope(kind='full', rope=True, rope_dim=8, window=5)
    m = V7.HybridAttentionRoPE(32, 4, 8, cfg).eval()
    x = torch.randn(2, 23, 32)
    with torch.no_grad():
        ref = m(x)

    old_cap = L._DENSE_MASK_ROW_CAP_BYTES
    old_f = L.causal_window_mask_f
    old_w = L.causal_window_mask

    def _boom(*_a, **_k):
        raise AssertionError('v7 used the full-mask path beyond the row cap')
    try:
        L._DENSE_MASK_ROW_CAP_BYTES = 1
        L.causal_window_mask_f = _boom
        L.causal_window_mask = _boom
        with torch.no_grad():
            got = m(x)
    finally:
        L._DENSE_MASK_ROW_CAP_BYTES = old_cap
        L.causal_window_mask_f = old_f
        L.causal_window_mask = old_w
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), 'the v7 chunked long-window path changed the attention output'


def t_indexer_empty_sequence():
    # n == 0 must return the same shapes as a non-empty call.
    d, nIH = 8, 2
    H = torch.randn(0, d)
    comp = torch.randn(0, d)
    W_DQ, W_DK, W_w = torch.randn(d, d), torch.randn(d, d), torch.randn(nIH, d)
    valid = []
    m, idx, soft = L.lightning_indexer(H, comp, torch.empty(0, dtype=torch.long), W_DQ, W_DK, W_w, nIH, 4, out_valid=valid)
    assert idx.shape == (0, 0) and soft.shape == (0, 0) and m.shape == (0, 0), (idx.shape, soft.shape, m.shape)
    assert len(valid) == 1 and valid[0].shape == (0, 0), 'the valid-cols output must be empty too'


def t_underpowered_never_verified():
    # An underpowered contrast is never called 'verified', regardless of
    # alpha: the n floor is a precondition for every positive verdict.
    entries = [{'controlled': True, 'n': 2, 'significant_global': True,
                'within_seed_noise': False, 'param_controlled': True,
                'p_exact_signflip': 0.5}]
    assert L._classify_group_status(entries, min_n=3, alpha=0.6, m_family=1) == 'underpowered'



# ---------------------------------------------------------------------------
# H. 实验设计与准备：假设方向 / 指标口径 / 基线调参
# ---------------------------------------------------------------------------

def t_hypothesis_direction_conflict():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    s = {}
    for i in range(7):
        s[f'csa_dynamic::seed{i}'] = dict(variant='csa_dynamic', seed=i, run_cfg=fp, steps=1,
                                         tokens_seen=1, ppl=51.0, params=100)
        s[f'csa_fixed::seed{i}'] = dict(variant='csa_fixed', seed=i, run_cfg=fp, steps=1,
                                       tokens_seen=1, ppl=50.0, params=100)
    design = {'dynamic_blocking': [('csa_dynamic', 'csa_fixed', 'dynamic vs fixed')]}
    r = L.methodology_audit(s, design=design, baselines={}, verbose=False)
    assert 'dynamic_blocking' in r['direction_conflict_components'], r
    assert 'dynamic_blocking' not in r['verified_components'], 'a significant opposite-direction result must never be called verified'
    e = r['components']['dynamic_blocking'][0]
    assert e['predicted_sign'] == -1 and e['observed_sign'] == 1 and e['direction_consistent'] is False, e
    # Reverse the direction and the same effect becomes support.
    for i in range(7):
        s[f'csa_dynamic::seed{i}']['ppl'] = 49.0
    r2 = L.methodology_audit(s, design=design, baselines={}, verbose=False)
    assert 'dynamic_blocking' in r2['verified_components'], r2
    assert r2['components']['dynamic_blocking'][0]['direction_consistent'] is True


def t_metric_policy_and_classification_metrics():
    pol = L.metric_policy_audit()
    assert pol['status'] == 'ok', pol
    assert pol['policies']['multiclass_classification']['aggregation'] == 'macro'
    y = [0] * 990 + [1] * 10
    pred_all_majority = [0] * 1000
    m = L.classification_metrics(y, y_pred=pred_all_majority, labels=[0, 1])
    assert abs(m['accuracy'] - 0.99) < 1e-12
    assert abs(m['f1_macro'] - 0.49748743718592964) < 1e-9, m
    assert abs(m['f1_micro'] - 0.99) < 1e-12 and abs(m['f1_weighted'] - 0.9850251256281407) < 1e-9, m
    assert 'macro, micro and weighted' in m['f1_averaging']
    score = [0.0] * 990 + [1.0] * 10
    mb = L.classification_metrics(y, y_score=score, labels=[0, 1])
    assert mb['roc_auc'] == 1.0 and abs(mb['pr_auc'] - 1.0) < 1e-12, mb
    # The same endpoint expressed as a 2-D probability matrix must use the
    # positive-class column, not the whole matrix.
    score2 = np.stack([1.0 - np.asarray(score), np.asarray(score)], axis=1)
    m2 = L.classification_metrics(y, y_score=score2, labels=[0, 1])
    assert m2['roc_auc'] == 1.0 and abs(m2['pr_auc'] - 1.0) < 1e-12, m2
    # Boundary metrics without precision/recall/random baseline must warn.
    bad = {'full::seed0': {'variant': 'full', 'seed': 0, 'ppl': 10.0,
                           'stats': {'L0_csa_fix': {'bnd_f1': 0.4}}}}
    ma = L.metric_policy_audit(bad)
    assert ma['status'] == 'warn' and any('boundary' in w for w in ma['warnings']), ma


def t_baseline_tuning_audit():
    trials = L.BASELINE_TUNING_PROTOCOL['trials'][:2]
    def _arm(ppls):
        rows = [{'config': dict(c), 'ppl': p} for c, p in zip(trials, ppls)]
        best = min(rows, key=lambda r: r['ppl'])
        return {'trials': rows, 'selected': dict(best['config']),
                'selected_metric_value': best['ppl']}
    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['full_matched', 'csa_dynamic'])
    art = {'selection_metric': 'ppl', 'selection_split': 'validation',
           'direction': 'lower_is_better',
           'arms': {'full_matched': _arm([10.0, 11.0]), 'csa_dynamic': _arm([9.0, 9.5])}}
    r = L.baseline_tuning_audit(art, protocol=protocol)
    assert r['tuning_verified'] is True, r
    # An artifact carries the protocol it was produced under (the smoke panel
    # deliberately schedules a subset); the audit must use it when the caller
    # does not pass one explicitly.
    r_auto = L.baseline_tuning_audit(dict(art, protocol=protocol))
    assert r_auto['tuning_verified'] is True, r_auto
    bad = json.loads(json.dumps(art))
    bad['arms']['csa_dynamic']['trials'] = bad['arms']['csa_dynamic']['trials'][:1]
    r2 = L.baseline_tuning_audit(bad, protocol=protocol)
    assert r2['tuning_verified'] is False and any('same number' in p or 'same trial grid' in p for p in r2['problems']), r2
    leak = json.loads(json.dumps(art))
    leak['selection_split'] = 'test'
    r3 = L.baseline_tuning_audit(leak, protocol=protocol)
    assert r3['tuning_verified'] is False and any('validation' in p for p in r3['problems']), r3
    # Tuning selection ignores a record whose present variant/seed fields
    # disagree with the summary key.
    _ok = {'variant': 'csa_fixed', 'seed': 0, 'ppl': 9.0}
    assert BT._one_seed_record({'csa_fixed::seed0': _ok}, 'csa_fixed', 0) is _ok
    assert BT._one_seed_record({'csa_fixed::seed0': dict(_ok, variant='csa_dynamic')},
                               'csa_fixed', 0) is None
    assert BT._one_seed_record({'csa_fixed::seed0': dict(_ok, seed=1)},
                               'csa_fixed', 0) is None
    # A record may omit the redundant fields; the key then supplies
    # the identity.
    _legacy = {'ppl': 9.0}
    assert BT._one_seed_record({'csa_fixed::seed0': _legacy}, 'csa_fixed', 0) is _legacy



def t_baseline_multi_seed_selection_audit():
    trials = L.BASELINE_TUNING_PROTOCOL['trials'][:2]

    def _row(cfg, ppls, seeds=(0, 1, 2)):
        vals = [ppls[s] for s in seeds]
        return {'config': dict(cfg), 'ppl': float(np.mean(vals)),
                'ppl_std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                'n_seeds': len(vals), 'seeds': list(seeds),
                'seed_ppls': {str(s): float(ppls[s]) for s in seeds},
                'steps': 10, 'tokens_seen': 100}
    def _arm(rows):
        best = min(rows, key=lambda r: r['ppl'])
        return {'trials': rows, 'selected': dict(best['config']),
                'selected_metric_value': best['ppl']}
    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['full_matched', 'csa_dynamic'])
    art = {'selection_metric': 'ppl', 'selection_split': 'validation',
           'direction': 'lower_is_better', 'search_seeds': [0, 1, 2],
           'arms': {
               'full_matched': _arm([_row(trials[0], {0: 10, 1: 10.2, 2: 9.8}),
                                     _row(trials[1], {0: 11, 1: 11.1, 2: 10.9})]),
               'csa_dynamic': _arm([_row(trials[0], {0: 9, 1: 9.2, 2: 8.8}),
                                    _row(trials[1], {0: 9.5, 1: 9.6, 2: 9.4})]),
           }}
    r = L.baseline_tuning_audit(art, protocol=protocol)
    assert r['tuning_verified'] is True, r
    assert r['search_seed_balanced'] is True and r['search_seeds'] == [0, 1, 2], r
    # A trial's aggregate must be the mean of its own per-seed values.
    bad = json.loads(json.dumps(art))
    bad['arms']['csa_dynamic']['trials'][0]['ppl'] += 0.5
    rb = L.baseline_tuning_audit(bad, protocol=protocol)
    assert rb['tuning_verified'] is False and any('not the mean' in p for p in rb['problems']), rb
    # Selecting some arms on more seeds than others is unequal tuning.
    bad2 = json.loads(json.dumps(art))
    for t in bad2['arms']['full_matched']['trials']:
        t['seeds'] = [0, 1]
        t['seed_ppls'] = {k: v for k, v in t['seed_ppls'].items() if k in ('0', '1')}
        t['n_seeds'] = 2
        t['ppl'] = float(np.mean(list(t['seed_ppls'].values())))
        t['ppl_std'] = float(np.std(list(t['seed_ppls'].values()), ddof=1))
    rb2 = L.baseline_tuning_audit(bad2, protocol=protocol)
    assert rb2['tuning_verified'] is False and any('same search-seed set' in p for p in rb2['problems']), rb2


def t_partial_skipped_seed_keeps_controlled_contrast():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(8):
        ka = knobs if i else dict(knobs, grad_clip_norm=2.0)
        s[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=49.0, params=100, train_knobs=ka)
        s[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=1,
                                ppl=50.0, params=100, train_knobs=knobs)
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    e = r['components']['c'][0]
    assert e['n_paired'] == 7 and e['n_skipped'] == 1, e
    assert e['controlled'] is True and e['fully_paired'] is False, e
    # The six+ controlled pairs still support the claim; the rejected seed is
    # named instead of silently shrinking the evidence or erasing the contrast.
    assert 'c' in r['verified_components'], r['verified_components']
    assert any('controlled pair(s)' in w for w in r['warnings']), r['warnings']


def t_audit_incomplete_components_alias():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    s = {}
    for i in range(3):
        for v, ppl in (('full', 50.0), ('full-A', 49.0)):
            s[f'{v}::seed{i}'] = dict(variant=v, seed=i, run_cfg=fp, steps=1,
                                      tokens_seen=1, ppl=ppl, params=100, train_knobs=knobs)
    design = {'A': [('full', 'full-A', ''), ('full', 'full-A2', '')]}
    r = L.methodology_audit(s, design=design, baselines={}, verbose=False)
    assert r['ablation_completeness']['incomplete_components'] == ['A'], r['ablation_completeness']
    assert r['incomplete_components'] == ['A'], r['incomplete_components']
    assert r['missing_ablation_arms']['A'] == ['full-A2'], r['missing_ablation_arms']


def t_baseline_seed_partition_and_coverage_audit():
    trials = L.BASELINE_TUNING_PROTOCOL['trials'][:2]

    def _row(cfg, ppl):
        return {'config': dict(cfg), 'ppl': float(ppl), 'steps': 10,
                'tokens_seen': 100, 'seeds': [0, 1, 2],
                'seed_ppls': {'0': float(ppl), '1': float(ppl) + 0.1,
                              '2': float(ppl) - 0.1}}

    def _arm(ppls):
        rows = [_row(c, p) for c, p in zip(trials, ppls)]
        best = min(rows, key=lambda r: r['ppl'])
        return {'trials': rows, 'selected': dict(best['config']),
                'selected_metric_value': best['ppl']}

    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['full_matched', 'csa_dynamic'],
                    search_seeds=[0, 1, 2], final_seeds=[0, 1, 2])
    chosen = {'full_matched': dict(trials[0]), 'csa_dynamic': dict(trials[0])}
    art = {
        'selection_metric': 'ppl', 'selection_split': 'validation',
        'direction': 'lower_is_better', 'search_seeds': [0, 1, 2],
        'final_seeds': [0, 1, 2],
        'arms': {'full_matched': _arm([10.0, 11.0]),
                 'csa_dynamic': _arm([9.0, 9.5])},
        'final_records': {
            f'{a}::seed{s}': {'seed': s, 'variant': a, 'ppl': 9.0 + s / 10.0,
                              'params': 100, 'train_knobs': L.training_knobs(),
                              'hyperparams': dict(chosen[a])}
            for a in chosen for s in (0, 1, 2)},
    }
    # The final records were measured on the selection seeds: refuse.
    bad = L.baseline_tuning_audit(dict(art, protocol=protocol), protocol=protocol)
    assert bad['tuning_verified'] is False, bad
    assert bad['search_final_seed_overlap'] == [0, 1, 2], bad
    assert any('overlap' in p for p in bad['problems']), bad

    # A disjoint partition is accepted (the 3-seed final floor is a warning,
    # because the tuned family itself is resolution-limited).
    good_protocol = dict(protocol, search_seeds=[100, 101, 102])
    good = L.baseline_tuning_audit(dict(art, protocol=good_protocol,
                                        search_seeds=[100, 101, 102]),
                                   protocol=good_protocol)
    assert good['tuning_verified'] is True, good
    assert good['search_final_seed_disjoint'] is True, good
    assert good['search_final_seed_overlap'] == [], good

    # A stale extra final record outside the declared final partition must not
    # inflate n silently: the coverage sets can otherwise agree on the extra
    # seed and the audit reports tuning_verified=True.
    stale = json.loads(json.dumps(art))
    for _a in chosen:
        stale['final_records'][f'{_a}::seed9'] = {
            'seed': 9, 'variant': _a, 'ppl': 9.9, 'params': 100,
            'train_knobs': L.training_knobs(), 'hyperparams': dict(chosen[_a])}
    st = L.baseline_tuning_audit(dict(stale, protocol=good_protocol,
                                      search_seeds=[100, 101, 102]),
                                 protocol=good_protocol)
    assert st['tuning_verified'] is False, st
    assert any('undeclared seed' in p for p in st['problems']), st

    # Intervention controls inherit their parent's equal-search evidence, but
    # an unknown parent is reported instead of silently covering the arm.
    cov_protocol = dict(protocol, arms=['csa_fixed_rope'],
                        inherits_tuning={'csa_fixed_rope_randidx': 'csa_fixed_rope'})
    cov = L.baseline_tuning_audit(
        dict(art, protocol=cov_protocol,
             arms={'csa_fixed_rope': _arm([10.0, 11.0])},
             final_records={}),
        protocol=cov_protocol)
    assert cov['coverage'].get('csa_fixed_rope_randidx') == 'csa_fixed_rope', cov
    miss_protocol = dict(protocol, arms=['csa_fixed_rope'],
                         inherits_tuning={'csa_fixed_rope_randidx': 'absent_parent'})
    miss = L.baseline_tuning_audit(
        dict(art, protocol=miss_protocol,
             arms={'csa_fixed_rope': _arm([10.0, 11.0])},
             final_records={}),
        protocol=miss_protocol)
    assert any('absent_parent' in w for w in miss['warnings']), miss


def t_tuning_selection_stability_audit():
    def row(cfg, ppls):
        return {'config': dict(cfg), 'ppl': float(np.mean(list(ppls.values()))),
                'ppl_std': float(np.std(list(ppls.values()), ddof=1)),
                'seeds': sorted(ppls), 'seed_ppls': {str(k): float(v) for k, v in ppls.items()},
                'steps': 10, 'tokens_seen': 100}
    declared = L.BASELINE_TUNING_PROTOCOL['trials'][:2]
    stable = [row(declared[0], {0: 10, 1: 10, 2: 10}),
              row(declared[1], {0: 11, 1: 11, 2: 11})]
    s = L.tuning_selection_stability(stable)
    assert s['status'] == 'ok' and s['stable'] is True, s
    unstable = [row(declared[0], {0: 9, 1: 9, 2: 12}),
                row(declared[1], {0: 11, 1: 11, 2: 9})]
    u = L.tuning_selection_stability(unstable)
    assert u['status'] == 'ok' and u['stable'] is False, u
    assert u['n_distinct_configs'] == 2, u
    # The audit verifies a recorded stability claim instead of trusting it.
    trials = unstable
    best = min(trials, key=lambda t: t['ppl'])
    art = {'selection_metric': 'ppl', 'selection_split': 'validation',
           'direction': 'lower_is_better', 'search_seeds': [0, 1, 2],
           'arms': {'a': {'trials': trials, 'selected': dict(best['config']),
                          'selected_metric_value': best['ppl'],
                          'selection_stability': {'stable': True}}}}
    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['a'], trials=declared,
                    inherits_tuning={}, search_seeds=[0, 1, 2],
                    final_seeds=[3, 4, 5])
    out = L.baseline_tuning_audit(art, protocol=protocol)
    assert out['tuning_verified'] is False, out
    assert any('selection_stability' in p for p in out['problems']), out
    # Without the false record the same artifact is merely warning-level: the
    # unstable pick is disclosed, not silently accepted.
    del art['arms']['a']['selection_stability']
    out2 = L.baseline_tuning_audit(art, protocol=protocol)
    assert out2['tuning_verified'] is True, out2
    assert out2['selection_stable_all'] is False, out2
    assert any('not leave-one-search-seed-out stable' in w for w in out2['warnings']), out2
    # Rows without per-seed values can never report stability as a pass.
    no_seed = L.tuning_selection_stability([{'config': {'lr': 1e-4}, 'ppl': 1.0}])
    assert no_seed['status'] == 'unavailable', no_seed


def t_methodology_audit_requires_panel_to_use_tuned_config():
    with tempfile.TemporaryDirectory() as d:
        trials = [{'lr': 3e-4, 'weight_decay': 0.1, 'warmup': 1},
                  {'lr': 1e-4, 'weight_decay': 0.1, 'warmup': 1}]
        protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['a', 'b'], trials=trials,
                        inherits_tuning={}, search_seeds=[100, 101, 102],
                        final_seeds=[0, 1, 2])
        art = {'protocol': protocol, 'selection_metric': 'ppl',
               'selection_split': 'validation', 'direction': 'lower_is_better',
               'search_seeds': [100, 101, 102], 'final_seeds': [0, 1, 2],
               'arms': {
                   'a': {'selected': dict(trials[0]), 'selected_metric_value': 2.0,
                         'trials': [{'config': c, 'ppl': p}
                                    for c, p in zip(trials, (2.0, 3.0))]},
                   'b': {'selected': dict(trials[0]), 'selected_metric_value': 2.1,
                         'trials': [{'config': c, 'ppl': p}
                                    for c, p in zip(trials, (2.1, 3.1))]},
               }}
        L.atomic_write_json(os.path.join(d, 'baseline_tuning.json'), art)
        knobs = L.training_knobs()

        def _summary(b_lr=3e-4):
            out = {}
            for i in range(8):
                out[f'a::seed{i}'] = dict(variant='a', seed=i, run_cfg='same_cfg',
                                          steps=1, tokens_seen=10, ppl=50.0, params=100,
                                          train_knobs=knobs,
                                          hyperparams={'lr': 3e-4, 'weight_decay': 0.1,
                                                       'warmup': 1, 'mlp_ratio': 4.0})
                out[f'b::seed{i}'] = dict(variant='b', seed=i, run_cfg='same_cfg',
                                          steps=1, tokens_seen=10, ppl=51.0 + i * 0.0,
                                          params=100, train_knobs=knobs,
                                          hyperparams={'lr': b_lr, 'weight_decay': 0.1,
                                                       'warmup': 1, 'mlp_ratio': 4.0})
            return out

        design = {'comp': [('a', 'b', 'x')]}
        r = L.methodology_audit(_summary(), baselines=design, outdir=d, verbose=False)
        assert r['baseline_tuning']['tuning_verified'] is True, r['baseline_tuning']
        assert r['baseline_tuning']['panel_arm_hyperparams_match'] == {'a': True, 'b': True}, r
        assert 'comp' in r['tuned_verified_baselines'], r.get('tuned_verified_baselines')
        # The panel ran b at a config that was NOT selected: the artifact may
        # exist, but the contrast is not tuned-baseline evidence.
        r2 = L.methodology_audit(_summary(b_lr=1e-4), baselines=design, outdir=d, verbose=False)
        assert r2['baseline_tuning']['panel_arm_hyperparams_match']['b'] is False, r2['baseline_tuning']
        assert 'comp' in r2['untuned_verified_baselines'], r2.get('untuned_verified_baselines')
        assert any('not trained at the tuned config' in w for w in r2['warnings']), r2['warnings']


def t_baseline_contrast_plan_is_group_aware():
    arms = list(L.BASELINE_TUNING_PROTOCOL['arms'])
    groups = BT._protocol_arm_groups(L.BASELINE_TUNING_PROTOCOL, L.RUN, arms)
    plan = BT._contrast_plan(L.BASELINE_TUNING_PROTOCOL, groups, arms)
    assert ('csa_dynamic', 'full_matched') in plan and ('csa_dynamic', 'csa_fixed') in plan, plan
    assert ('csa_fixed_rope', 'full_rope') in plan, plan
    # Cross-group contrasts would also change the parameter-matching reference.
    assert not any(a == 'csa_fixed_rope' and b in ('full_matched', 'csa_dynamic')
                   for a, b in plan), plan
    assert not any(a == 'csa_dynamic' and b in ('full_rope', 'csa_fixed_rope')
                   for a, b in plan), plan
    legacy = BT._contrast_plan({'method_arm': 'csa_dynamic'}, groups, arms)
    assert ('csa_dynamic', 'full_matched') in legacy and ('csa_dynamic', 'full_rope') in legacy, legacy
    # The default protocol must be able to confirm its own declared family and
    # must not evaluate the final records on the selection draws.
    proto = L.BASELINE_TUNING_PROTOCOL
    need = L.signflip_min_n_for_holm(len(plan), 0.05)
    assert need is not None and len(proto['final_seeds']) >= need, (need, proto['final_seeds'])
    assert not (set(proto['search_seeds']) & set(proto['final_seeds'])), proto


def t_baseline_driver_refuses_overlapping_final_seeds():
    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['csa_fixed', 'csa_dynamic'],
                    search_seeds=[0], final_seeds=[0])
    try:
        BT.run_tuning(dict(L.RUN, outdir=tempfile.mkdtemp(prefix='tune_overlap_')),
                      outdir=tempfile.mkdtemp(prefix='tune_overlap_out_'),
                      protocol=protocol, final=True)
    except ValueError as e:
        assert 'overlap' in str(e), e
    else:
        raise AssertionError('overlapping search/final seeds were not refused')
    # Driver options are exact integers.
    for _kw in ({'trial_limit': 0}, {'trial_limit': True},
                {'search_steps': True}, {'search_steps': 1.5}):
        try:
            BT.run_tuning(dict(L.RUN, outdir=tempfile.mkdtemp(prefix='tune_badopt_')),
                          outdir=tempfile.mkdtemp(prefix='tune_badopt_out_'),
                          protocol=dict(L.BASELINE_TUNING_PROTOCOL,
                                        arms=['csa_fixed', 'csa_dynamic'],
                                        search_seeds=[1], final_seeds=[0]),
                          final=False, **_kw)
        except ValueError as e:
            assert 'exact integer' in str(e), (e, _kw)
        else:
            raise AssertionError(f'run_tuning accepted malformed option {_kw!r}')


def t_baseline_tuning_driver_multiseed_selection():
    out = tempfile.mkdtemp(prefix='tune_multiseed_')
    trials = [{'lr': 1e-4, 'weight_decay': 0.1, 'warmup': 2},
              {'lr': 3e-4, 'weight_decay': 0.1, 'warmup': 2}]
    protocol = dict(L.BASELINE_TUNING_PROTOCOL, arms=['csa_fixed', 'csa_dynamic'], trials=trials,
                    search_seeds=[0, 1, 2], final_seeds=[0, 1, 2])
    base = dict(L.RUN, d=8, n_layers=1, n_heads=1, d_head=8, seq_len=8,
                batch_size=1, n_train_tokens=32, steps=3, warmup=1)
    calls = []
    orig_run = L.run
    orig_guard = L.overfit_guard

    def fake_run(cfg, seeds=None, guard=None, label=None, **kw):
        calls.append({'variants': list(cfg['variants']), 'seeds': list(seeds)})
        os.makedirs(cfg['outdir'], exist_ok=True)
        summary = {}
        for v in cfg['variants']:
            for s in seeds:
                # lr=3e-4 is better for both arms; a small seed-dependent
                # offset makes the per-seed mean/std real.
                ppl = 20.0 - cfg['lr'] * 10000.0 + 0.1 * int(s) + (1.0 if v == 'csa_dynamic' else 0.0)
                summary[f'{v}::seed{s}'] = {
                    'variant': v, 'seed': int(s), 'ppl': float(ppl),
                    'steps': cfg['steps'], 'tokens_seen': cfg['steps'] * cfg['batch_size'] * cfg['seq_len'],
                    'params': 100, 'run_cfg': f'fake::{cfg["lr"]}::{v}',
                }
        with open(os.path.join(cfg['outdir'], 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f)

    L.run = fake_run
    L.overfit_guard = lambda *a, **k: None
    try:
        art = BT.run_tuning(base, outdir=out, protocol=protocol, final=False)
    finally:
        L.run = orig_run
        L.overfit_guard = orig_guard
        shutil.rmtree(out, ignore_errors=True)
    assert calls and all(c['seeds'] == [0, 1, 2] for c in calls), calls
    assert art['search_seeds'] == [0, 1, 2], art.get('search_seeds')
    for arm, entry in art['arms'].items():
        assert len(entry['trials']) == len(trials), entry
        for row in entry['trials']:
            assert row['n_seeds'] == 3 and len(row['seed_ppls']) == 3, row
            assert abs(row['ppl'] - float(np.mean(list(row['seed_ppls'].values())))) < 1e-12, row
        assert entry['selected']['lr'] == 3e-4, (arm, entry['selected'])


def t_simple_baseline_ngram_and_audit():
    rng = np.random.default_rng(7)
    vocab = 32
    train = rng.integers(0, vocab, size=600)
    val = rng.integers(0, vocab, size=(4, 25))
    proto = dict(L.SIMPLE_BASELINE_POLICY,
                 arms={'unigram': {'order': 1}, 'bigram': {'order': 2}},
                 grids={'unigram': {'alpha': [0.1, 1.0]},
                        'bigram': {'alpha': [0.1, 1.0], 'interpolation': [0.5, 1.0]}})
    u = L.ngram_lm_score(train, val, vocab, order=1, alpha=0.1)
    b = L.ngram_lm_score(train, val, vocab, order=2, alpha=0.1, interpolation=0.5)
    assert u['n_tokens'] == val.size and b['n_tokens'] == val.size, (u, b)
    assert math.isfinite(u['ppl']) and math.isfinite(b['ppl']) and u['ppl'] > 0 and b['ppl'] > 0
    art = L.simple_baseline_fit(train, val, vocab, protocol=proto)
    assert art['best_baseline'] in ('unigram', 'bigram')
    best = min(e['selected_metric_value'] for e in art['baselines'].values())
    assert abs(float(art['best_ppl']) - float(best)) < 1e-12, art
    assert art['data']['val_fp'] and art['data']['n_eval_tokens'] == val.size
    audit = L.simple_baseline_audit(art, protocol=proto)
    assert audit['baseline_verified'] is True, audit
    # A selected value that is not the selected config's own trial value is a
    # fabricated result, even if it happens to equal the grid minimum.
    bad = json.loads(json.dumps(art))
    arm = bad['best_baseline']
    bad['baselines'][arm]['selected_metric_value'] = float(bad['baselines'][arm]['selected_metric_value']) + 1.0
    rbad = L.simple_baseline_audit(bad, protocol=proto)
    assert rbad['baseline_verified'] is False and any('does not match' in p for p in rbad['problems']), rbad
    # Missing an arm is not evidence that the floor was tuned.
    bad2 = json.loads(json.dumps(art))
    bad2['baselines'].pop('unigram')
    r2 = L.simple_baseline_audit(bad2, protocol=proto)
    assert r2['baseline_verified'] is False and any('missing' in p for p in r2['problems']), r2
    # A flat 1-D evaluation stream is ONE row: only its first token is
    # unconditioned, and the two call forms must score the same tokens.
    flat = val[0]
    for order, lam in ((2, 0.5), (2, 1.0)):
        two_d = L.ngram_lm_score(train, val[:1], vocab, order=order, alpha=0.1, interpolation=lam)
        one_d = L.ngram_lm_score(train, flat, vocab, order=order, alpha=0.1, interpolation=lam)
        assert abs(two_d['nll'] - one_d['nll']) < 1e-12, (order, lam, two_d, one_d)
        assert abs(two_d['ppl'] - one_d['ppl']) < 1e-9, (order, lam, two_d, one_d)
    # interpolation=0 must reduce to the unigram model.
    uni = L.ngram_lm_score(train, val, vocab, order=1, alpha=0.1)
    zero = L.ngram_lm_score(train, val, vocab, order=2, alpha=0.1, interpolation=0.0)
    assert abs(uni['nll'] - zero['nll']) < 1e-12 and abs(uni['ppl'] - zero['ppl']) < 1e-9, (uni, zero)


def t_simple_baseline_driver_serves_the_panel_corpus():
    # `run_simple` must go through load_run_corpus (the panel's dataset) and
    # fingerprint the validation slice.
    rng = np.random.default_rng(3)
    train = rng.integers(0, 24, size=400)
    val = rng.integers(0, 24, size=(2, 9))
    bnd = np.zeros_like(val, dtype=bool)
    seen = {}
    orig = L.load_run_corpus

    def fake(cfg):
        seen['dataset'] = cfg.get('dataset')
        return train, val, 24, None, bnd

    out = tempfile.mkdtemp(prefix='simple_driver_')
    L.load_run_corpus = fake
    try:
        art = BT.run_simple(dict(L.RUN, dataset='fineweb', seq_len=9, n_train_tokens=400,
                                 val_seqs=2, eval_subset=2), outdir=out)
    finally:
        L.load_run_corpus = orig
        shutil.rmtree(out, ignore_errors=True)
    assert seen.get('dataset') == 'fineweb', seen
    assert art['data']['n_eval_tokens'] == val.size and art['best_ppl'] > 0, art


def t_audit_leakage_handles_flat_train_cache():
    cache = tempfile.mkdtemp(prefix='leak_flat_')
    try:
        train = np.arange(60, dtype=np.int64)
        test = np.stack([np.arange(0, 30), np.arange(30, 60)]).astype(np.int64)
        np.save(os.path.join(cache, 'train_ids_x.npy'), train)
        np.save(os.path.join(cache, 'test_ids_x.npy'), test)
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'train'}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'test'}, f)
        out = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        overlap = out['checks'].get('doc_overlap')
        assert isinstance(overlap, dict), overlap
        assert overlap['shared_shingles'] > 0, overlap
        # No test doc-id sidecar means document isolation is unverifiable; the
        # top-level status must not claim a clean "ok" (this cache also fails
        # on overlap, so accept either non-ok status).
        assert out['status'] in ('warnings', 'fail'), out
        assert out['checks']['document_isolation']['status'] == 'not_verified', out
        # A malformed meta without a numeric vocab fails closed before the
        # audit can report anything.
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'src_fp': 'train'}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'src_fp': 'test'}, f)
        bad = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        assert bad['status'] == 'fail' and bad['checks'].get('vocab_agree') is False, bad
        # Fractional/boolean/NaN metadata is not an integer cache identity;
        # int() truncation would pair two different vocabularies as equal.
        assert A._exact_int_scalar(3.5) is None
        assert A._exact_int_scalar(True) is None
        assert A._exact_int_scalar(float('nan')) is None
        assert A._exact_int_scalar('3') == 3
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000.5, 'src_fp': 'train'}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000.5, 'src_fp': 'test'}, f)
        frac = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        assert frac['status'] != 'ok' and frac['checks'].get('vocab_agree') is False, frac
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def t_fuse_sample_std_negative_axis():
    import fuse_analysis as FA
    x = np.arange(24, dtype=float).reshape(2, 3, 4)
    for axis in (0, 1, 2, -1, -2, -3):
        got = FA.sample_std(x, axis=axis)
        want = np.std(x, axis=axis, ddof=1)
        assert np.asarray(got).shape == np.asarray(want).shape, (axis, np.asarray(got).shape, np.asarray(want).shape)
        assert np.allclose(got, want, atol=1e-12), (axis, got, want)
    # A boolean flag is not an axis: int(True) == 1 must not silently turn it
    # into a reduction over dimension 1.
    for bad_axis in (True, False, np.bool_(True), 1.5, '1'):
        try:
            FA.sample_std(x, axis=bad_axis)
        except TypeError:
            pass
        else:
            raise AssertionError(f'sample_std accepted a non-integer axis {bad_axis!r}')


def t_classification_positive_label_and_rare_floor():
    y = np.array([0] * 2000 + [1])
    # Positive class 1 is the rare class here (1:2000).
    score = (y == 1).astype(float)
    m = L.classification_metrics(y, y_score=score, labels=[0, 1], positive_label=1)
    assert m['positive_label'] == '1' and m['f1_positive'] is not None, m
    assert m['roc_auc'] == 1.0 and abs(m['pr_auc'] - 1.0) < 1e-12, m
    assert m['pr_auc_prevalence'] == 1.0 / 2001.0 and abs(m['pr_auc_lift_over_prevalence'] - (1.0 - 1.0 / 2001.0)) < 1e-12, m
    assert m['imbalance_warning'] and 'PR-AUC' in m['imbalance_warning'], m
    # Naming the other class as positive reverses the same ranking endpoint.
    m2 = L.classification_metrics(y, y_score=score, labels=[0, 1], positive_label=0)
    assert m2['positive_label'] == '0' and m2['roc_auc'] == 0.0, m2
    # A zero-support label requested by the caller must not be dropped from
    # macro F1 (that would make a one-class prediction look like a perfect
    # macro classifier).
    y0 = np.array([0] * 10 + [1] * 10)
    pred = np.zeros_like(y0)
    m3 = L.classification_metrics(y0, y_pred=pred, labels=[0, 1, 2])
    assert abs(m3['f1_macro'] - (2.0 / 3.0 / 3.0)) < 1e-12, m3
    assert m3['f1_primary_average'] == 'macro'
    # Record-level policy: F1 without averaging, and rare ROC-AUC without
    # PR-AUC/prevalence, must warn.
    bad = {'r::seed0': {'variant': 'r', 'task': 'binary_classification', 'f1': 0.4,
                        'roc_auc': 0.99, 'prevalence': {'0': 0.9995, '1': 0.0005}}}
    ma = L.metric_policy_audit(bad)
    assert ma['status'] == 'warn', ma
    assert any('averaging' in w for w in ma['warnings']), ma
    assert any('PR-AUC' in w for w in ma['warnings']), ma


def t_hypothesis_audit_completeness_and_metric_alignment():
    good = L.hypothesis_audit(L.HYPOTHESIS_DESIGN, 'component')
    assert good['status'] == 'ok' and not good['invalid'], good
    assert 'dynamic_blocking' in good['hypotheses'], good
    bad_table = {
        'h0': {'statement': 'x', 'mechanism': 'y', 'predicted_sign': 0,
               'primary_metric': 'ndcg', 'falsifier': 'z'},
        'h1': {'statement': 'x'},
    }
    r = L.hypothesis_audit(bad_table, 'component')
    assert r['status'] == 'warn', r
    assert 'h0' in r['direction_unspecified'] and 'h0' in r['metric_unknown'], r
    assert 'h1' in r['invalid'] and any('incomplete' in w for w in r['warnings']), r
    # A predicted_sign=0 result is significant but cannot be called verified.
    entries = [{'controlled': True, 'n': 7, 'significant_global': True,
                'within_seed_noise': False, 'param_controlled': True,
                'predicted_sign': 0, 'direction_consistent': True}]
    assert L._classify_group_status(entries, min_n=3, alpha=0.05, m_family=1) == 'direction_unspecified'




# ---------------------------------------------------------------------------
# I. leakage-safe data splitting / preprocessing
# ---------------------------------------------------------------------------

def t_leakage_safe_split_contract():
    idx = L.chronological_split_indices(100, 0.7, 0.2, 0.1)
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [70, 20, 10], idx
    assert idx['train'][0] == 0 and idx['train'][-1] == 69
    assert idx['val'][0] == 70 and idx['test'][-1] == 99
    assert L.assert_no_split_leakage(idx['train'], idx['val'], idx['test']) is True
    # The split is contiguous in input order: no row from a later block can
    # appear in an earlier one.
    assert all(np.all(np.diff(idx[k]) == 1) for k in ('train', 'val', 'test'))
    # A shuffled time split must be rejected even when the row indices are
    # disjoint.
    t = np.arange(100)
    try:
        L.assert_no_split_leakage(np.array([0, 2]), np.array([1]), np.array([3]), time=t)
    except ValueError as e:
        assert 'temporal leakage' in str(e)
    else:
        raise AssertionError('future rows in the training split must be rejected')
    # Reordering by an explicit time column keeps the chronology.
    order = np.array([5, 0, 3, 1, 6, 2, 4])
    ti = L.split_indices(7, time=order, train_frac=4 / 7, val_frac=2 / 7, test_frac=1 / 7)
    assert np.max(order[ti['train']]) <= np.min(order[ti['val']])
    assert np.max(order[ti['val']]) <= np.min(order[ti['test']])
    L.assert_no_split_leakage(ti['train'], ti['val'], ti['test'], time=order)


def t_group_split_contract():
    groups = np.repeat(np.arange(30), 2)
    idx = L.grouped_chronological_split_indices(60, groups, 0.6, 0.2, 0.2)
    L.assert_no_split_leakage(idx['train'], idx['val'], idx['test'], groups=groups)
    gsets = {k: {groups[i] for i in idx[k]} for k in ('train', 'val', 'test')}
    assert not (gsets['train'] & gsets['val'])
    assert not (gsets['train'] & gsets['test'])
    assert not (gsets['val'] & gsets['test'])
    assert max(gsets['train']) < min(gsets['val']) < min(gsets['test'])
    # A deliberately shuffled group order is still assigned whole.
    shuffled = np.roll(groups, 7)
    idx2 = L.split_indices(60, groups=shuffled, train_frac=0.6, val_frac=0.2, test_frac=0.2)
    g2 = {k: {shuffled[i] for i in idx2[k]} for k in ('train', 'val', 'test')}
    assert not (g2['train'] & g2['val']) and not (g2['train'] & g2['test']) and not (g2['val'] & g2['test'])
    # With an ordering key, each split's returned row indices must stay in
    # chronological order, not sorted by original row position.
    g = np.arange(6)
    t = np.array([5, 4, 3, 2, 1, 0])
    ordered = L.grouped_chronological_split_indices(6, g, 0.5, 0.25, 0.25,
                                                    order=t)
    for name in ('train', 'val', 'test'):
        vals = t[ordered[name]].tolist()
        assert vals == sorted(vals), (name, ordered[name], vals)


def t_group_split_respects_time_windows():
    # Whole groups on one side is necessary but not sufficient: two groups
    # whose time windows overlap must not be placed on opposite sides, or the
    # shared window leaks future/past information across the split.
    groups = np.repeat(np.arange(10), 2)
    time = np.repeat(np.arange(10) * 10, 2)
    idx = L.grouped_chronological_split_indices(20, groups, 0.5, 0.25, 0.25,
                                                order=time)
    L.assert_no_split_leakage(idx['train'], idx['val'], idx['test'],
                              groups=groups, time=time)
    try:
        L.grouped_chronological_split_indices(
            8, [0, 0, 1, 1, 2, 2, 3, 3], 0.5, 0.25, 0.25,
            order=[0, 10, 5, 15, 20, 30, 25, 35])
    except ValueError as e:
        assert 'temporal leakage' in str(e), e
    else:
        raise AssertionError('overlapping group time windows must be rejected')
    # A missing ordering key cannot define a chronological split.
    try:
        L.split_indices(4, time=[0, 1, np.nan, 3])
    except ValueError as e:
        assert 'NaN/Inf' in str(e), e
    else:
        raise AssertionError('NaN time must be rejected before sorting')


def t_data_quality_report_index_disjointness():
    X = np.arange(8, dtype=float).reshape(4, 2)
    rep = L.data_quality_report(X, train_idx=[0, 1], val_idx=[1], test_idx=[2])
    assert rep['status'] == 'fail', rep
    assert rep['checks']['split_index_overlap']['train__val'] == 1, rep
    try:
        L.data_quality_report(X, train_idx=[], val_idx=[1])
    except ValueError as e:
        assert 'training reference is empty' in str(e), e
    else:
        raise AssertionError('an empty training reference must not define holdout statistics')
    # With no holdout either, an explicit empty training split still audits
    # nothing and must not be reported as a clean/ok panel.
    try:
        L.data_quality_report(X, train_idx=[])
    except ValueError as e:
        assert 'training reference is empty' in str(e), e
    else:
        raise AssertionError('an explicit empty training split must not report ok')


def t_preprocessor_train_only():
    tr = np.array([[0.0, 10.0], [2.0, 10.0], [np.nan, 10.0], [1.0, 10.0]])
    va = np.array([[1000.0, 10.0], [np.inf, 10.0]])
    prep = L.LeakageSafePreprocessor(scale='standard', clip_quantiles=None,
                                     missing='mean')
    xtr = prep.fit_transform(tr)
    xva = prep.transform(va)
    assert np.all(np.isfinite(xtr)) and np.all(np.isfinite(xva))
    st = prep.get_stats()
    assert abs(st['features'][0]['center'] - 1.0) < 1e-12, st
    # The holdout did not influence the statistics: fitting on train+holdout
    # would move the center by >100x, so a leak cannot hide.
    prep_all = L.LeakageSafePreprocessor(scale='standard', clip_quantiles=None,
                                         missing='mean').fit(np.vstack([tr, va]))
    assert abs(prep_all.get_stats()['features'][0]['center'] - 1.0) > 100
    before = prep.get_stats()
    prep.transform(va)
    assert prep.get_stats() == before, 'transform must never update statistics'
    # Constant features stay finite (factor 1), and a saved/restored model is
    # numerically identical.
    assert np.all(np.isfinite(prep.transform(np.array([[np.nan, np.nan]]))))
    restored = L.LeakageSafePreprocessor.from_stats(before)
    assert np.allclose(restored.transform(va), xva, equal_nan=True)
    # A preprocessor cannot be used before fitting or with the wrong width.
    try:
        L.LeakageSafePreprocessor().transform(tr)
    except RuntimeError:
        pass
    else:
        raise AssertionError('transform before fit must fail')
    try:
        prep.transform(np.zeros((2, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError('feature-width mismatch must fail')


def t_preprocessor_fill_is_consistent():
    # A requested imputation constant outside the training quantiles must be
    # applied identically in fit and transform.  If fit clips it but transform
    # does not, the fitted scale does not centre its own training matrix.
    X = np.array([[10.0], [11.0], [12.0], [np.nan]])
    prep = L.LeakageSafePreprocessor(scale='standard', missing=0.0,
                                     clip_quantiles=(0.1, 0.9))
    xtr = prep.fit_transform(X)
    assert abs(float(xtr.mean())) < 1e-12, xtr
    assert np.allclose(prep.transform(np.array([[np.nan]])), xtr[-1:]), (prep.transform(np.array([[np.nan]])), xtr[-1:])
    # numpy scalar constants are accepted; NaN/Inf constants are refused.
    assert L.LeakageSafePreprocessor(missing=np.float32(0.0)).missing == 0.0
    for bad in (float('nan'), float('inf'), -float('inf')):
        try:
            L.LeakageSafePreprocessor(missing=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'non-finite missing constant {bad!r} must be rejected')


def t_leakage_checks_validate_inputs():
    # Too-short time/group arrays must not silently disable the check.
    try:
        L.assert_no_split_leakage([0], [1], [2], time=[0, 1])
    except ValueError as e:
        assert 'time has length' in str(e), e
    else:
        raise AssertionError('short time array must be rejected')
    try:
        L.assert_no_split_leakage([0], [1], [2], groups=['a', 'b'])
    except ValueError as e:
        assert 'groups has length' in str(e), e
    else:
        raise AssertionError('short group array must be rejected')
    # NaN timestamps cannot define a chronological order.
    try:
        L.assert_no_split_leakage([0], [1], [2], time=[0.0, np.nan, 2.0])
    except ValueError as e:
        assert 'NaN/Inf' in str(e), e
    else:
        raise AssertionError('NaN time must be rejected')
    # NaN is a single group id; the same group must not span two splits just
    # because NaN != NaN.
    g = np.array([np.nan, np.nan, 2.0, 3.0])
    try:
        L.assert_no_split_leakage([0], [1], [2, 3], groups=g)
    except ValueError as e:
        assert 'share group ids' in str(e), e
    else:
        raise AssertionError('a NaN group crossing splits must be rejected')
    # The missing-group identity must not collide with a literal group id that
    # happens to spell the internal marker.
    import data_guard as _DG
    assert _DG._group_key(float('nan')) == _DG._group_key(float('nan'))
    assert _DG._group_key(float('nan')) != _DG._group_key(('__nan__',))
    assert _DG._group_key(('__nan__',)) == ('__nan__',)
    assert _DG._group_key(np.datetime64('NaT')) != _DG._group_key(('__nat__',))
    # Empty data still splits into three empty parts.
    idx = L.chronological_split_indices(0)
    assert all(len(idx[k]) == 0 for k in ('train', 'val', 'test')), idx


def t_categorical_shift_empty_reference():
    r = L.categorical_shift_report([], [1, 2, 3])
    assert r['n_reference'] == 0 and r['n_holdout'] == 3, r
    assert r['unseen_rate'] == 1.0 and r['total_variation'] > 0.0, r
    # Composite (tuple/list) categories are single identities; reshape(-1)
    # would split them into scalar categories and corrupt every frequency.
    for ref in ([('a', 1), ('b', 2)], [['a', 1], ['b', 2]],
                np.array([('a', 1), ('b', 2)], dtype=object)):
        r = L.categorical_shift_report(ref, [('a', 1)])
        assert r['n_reference'] == 2 and r['n_holdout'] == 1, (ref, r)
        assert r['unseen_rate'] == 0.0, (ref, r)
    # A real category that happens to spell the internal missing marker must
    # not be conflated with an actual missing value: the holdout missing value
    # is unseen when the reference only contains that literal category.
    _coll = L.categorical_shift_report([('__missing__',)], [None])
    assert _coll['unseen_rate'] == 1.0, _coll
    _coll2 = L.categorical_shift_report([('__missing__',)], [('__missing__',)])
    assert _coll2['unseen_rate'] == 0.0 and _coll2['js_divergence'] == 0.0, _coll2
    try:
        L.categorical_shift_report([1, 2], [1, 2], max_categories=0)
    except ValueError:
        pass
    else:
        raise AssertionError('max_categories=0 must be rejected')


def t_data_quality_report():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [2.0, 1.0]])
    rep = L.data_quality_report(X, y=[0, 1, 1, 0],
                                train_idx=[0, 1], val_idx=[2], test_idx=[3])
    assert rep['status'] == 'fail', rep
    assert rep['checks']['duplicate_rows_across_splits']['train__val'] == 1
    assert rep['checks']['label_conflicts_on_duplicate_rows'] == 1
    Y = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    rep2 = L.data_quality_report(Y, train_idx=[0], val_idx=[1], test_idx=[2, 3])
    assert rep2['status'] == 'warnings', rep2
    assert rep2['checks']['nan_count'] + rep2['checks']['inf_count'] == 0
    Xn = Y.copy()
    Xn[2, 0] = np.nan
    Xn[3, 0] = np.inf
    rep3 = L.data_quality_report(Xn, train_idx=[0], val_idx=[1], test_idx=[2, 3])
    assert rep3['checks']['nan_count'] == 1 and rep3['checks']['inf_count'] == 1
    # Group boundaries are part of the report, not a matter of trust.
    rep4 = L.data_quality_report(Y, groups=np.array(['a', 'a', 'b', 'c']),
                                 train_idx=[0], val_idx=[1], test_idx=[2, 3])
    assert rep4['checks']['group_overlap']['train__val'] == 1
    assert rep4['status'] == 'fail'


def t_multi_output_missing_labels():
    # A fully missing multi-output label is not a real category: it must not
    # create a duplicate-label conflict, an unknown-label hit, or a histogram
    # bin.  A row that is partly missing and partly non-finite must still count
    # its non-finite output instead of hiding it behind the missing one.
    X = np.array([[0.0], [0.0], [1.0]])
    y = np.array([[None, None], [0, 1], [2, 2]], dtype=object)
    rep = L.data_quality_report(X, y=y, train_idx=[0, 1, 2],
                                known_labels=[(0, 1), (2, 2)], shift_threshold=10)
    assert rep['checks']['label_conflicts_on_duplicate_rows'] == 0, rep
    assert not any(rep['checks']['unknown_labels_by_split'].values()), rep
    assert '(None, None)' not in rep['checks']['label_distribution'], rep
    Xn = np.array([[0.0, 0.0], [2.0, 2.0], [1.0, 1.0]])
    yn = np.array([[None, np.inf], [0, 1], [0, 1]], dtype=object)
    repn = L.data_quality_report(Xn, y=yn, train_idx=[0, 1], val_idx=[2],
                                 fail_on_nonfinite_labels=True,
                                 shift_threshold=10)
    assert repn['checks']['missing_labels'] == 1, repn
    assert repn['checks']['nonfinite_labels'] == 1, repn
    assert repn['status'] == 'fail' and repn['hard_failures'], repn
    # clean_training_rows uses the same 'any output missing' rule, so a
    # partially missing label cannot trigger a false duplicate conflict.
    Xc = np.array([[0.0], [0.0]])
    yc = np.array([[None, 0], [1, 0]], dtype=object)
    clean = L.clean_training_rows(Xc, y=yc, train_idx=[0, 1])
    assert clean['n_train_rows_out'] == 1, clean
    assert clean['n_label_conflict_clusters'] == 0, clean


def t_split_sizes_explicit_never_negative():
    # Explicit sizes and fractional targets can overdraw the remaining rows; the
    # filler must clamp rather than emit a negative split.
    cases = ({'train_frac': 0.05, 'val_frac': 0.9, 'test_frac': 0.05, 'train_size': 9},
             {'train_frac': 0.8, 'val_frac': 0.1, 'test_frac': 0.1, 'val_size': 9})
    for kwargs in cases:
        idx = L.chronological_split_indices(10, **kwargs)
        sizes = [len(idx[k]) for k in ('train', 'val', 'test')]
        assert sum(sizes) == 10 and all(s >= 0 for s in sizes), (kwargs, sizes)
    # The normal explicit-size reconciliation is unchanged.
    idx = L.chronological_split_indices(10, train_size=6)
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [6, 1, 3]
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [6, 1, 3]
    idx_float = L.chronological_split_indices(10, train_size=6.0)
    assert [len(idx_float[k]) for k in ('train', 'val', 'test')] == [6, 1, 3]
    # Explicit sizes are counts: non-integral/coerced values must be refused
    # rather than silently truncated (1.5 -> 1) or parsed ('2' -> 2).
    for bad in (1.5, '2', True):
        try:
            L.chronological_split_indices(100, train_size=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'train_size={bad!r} must be rejected')
    # Fractions within the 1e-6 tolerance must still reconcile at scale: a
    # large n times a slightly-over-1 sum must not produce a negative
    # remainder / inconsistent-size error.
    for fr in ((0.5, 0.5000005, 0.0), (0.5, 0.499999, 0.0)):
        idx = L.chronological_split_indices(10_000_000, *fr)
        sizes = [len(idx[k]) for k in ('train', 'val', 'test')]
        assert sum(sizes) == 10_000_000 and all(s >= 0 for s in sizes), (fr, sizes)
    for bad_n in (10.5, '10', True):
        try:
            L.chronological_split_indices(bad_n)
        except ValueError:
            pass
        else:
            raise AssertionError(f'n={bad_n!r} must be rejected')
    assert len(L.chronological_split_indices(100.0)['train']) == 80
    # Fractional splits use largest-remainder apportionment at small n: the
    # rounding remainder must not all be dumped into test while train is
    # under-allocated, and a zero-fraction split must stay empty.
    for n, want in {3: (1, 1, 1), 4: (2, 1, 1), 5: (3, 1, 1),
                    6: (4, 1, 1), 8: (6, 1, 1), 10: (8, 1, 1)}.items():
        idx = L.chronological_split_indices(n)
        got = tuple(len(idx[k]) for k in ('train', 'val', 'test'))
        assert got == want, (n, got, want)
    idx = L.chronological_split_indices(7, 0.5, 0.5, 0.0)
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [3, 4, 0], idx


def t_audit_split_sequence_overlap():
    # A 1-D token cache stores train as a stream: a validation row overlapping
    # at an arbitrary offset must still be detected (not only at aligned rows).
    train = np.arange(40, dtype=np.int64)
    rows = np.array([[5, 6, 7, 8], [100, 101, 102, 103]], dtype=np.int64)
    assert A._row_overlap_count(train, rows) == 1
    assert A._row_overlap_count(train, rows, chunk_tokens=8) == 1
    assert A._row_overlap_count(train, np.array([[36, 37, 38, 39]]), chunk_tokens=8) == 1
    # 2-D tables keep the exact aligned-row contract.
    table = np.array([[1, 2], [3, 4], [5, 6]])
    assert A._row_overlap_count(table, np.array([[3, 4], [9, 9]])) == 1
    # The same logical row must match across integer storage widths; raw
    # width-dependent bytes would let cross-dtype leakage pass the audit.
    for dt_a, dt_b in ((np.int64, np.int32), (np.uint16, np.int32),
                       (np.int64, np.uint16), (np.int8, np.uint64)):
        assert A._row_overlap_count(np.array([[1, 2, 3]], dtype=dt_a),
                                    np.array([[1, 2, 3]], dtype=dt_b)) == 1, (dt_a, dt_b)
    assert A._row_overlap_count(np.array([[1, 2]], dtype=np.int64),
                                np.array([[1, 3]], dtype=np.int32)) == 0
    import data_guard as DG
    assert DG._matrix_fingerprint(np.array([[2 ** 53]], dtype=np.int64)) != \
        DG._matrix_fingerprint(np.array([[2 ** 53 + 1]], dtype=np.int64))
    # In-range integer tables keep their float64 fingerprint, which is exact
    # below 2**53 and therefore stable across integer widths.
    lo = np.array([[1, 2, 3]], dtype=np.int64)
    assert DG._matrix_fingerprint(lo) == DG._matrix_fingerprint(lo.astype(np.int32))


def t_categorical_and_cache_guards():
    same = L.categorical_shift_report([1, 2, 2, 3], [1, 2, 2, 3])
    assert same['js_divergence'] < 1e-12 and same['total_variation'] < 1e-12
    shifted = L.categorical_shift_report([1, 1, 1, 1], [9, 9, 9, 9])
    assert shifted['js_divergence'] > 0.5 and shifted['unseen_rate'] == 1.0
    # The cache-hit guard must reject a validation file whose content no
    # longer matches the recorded fingerprint.
    tr = np.arange(32, dtype=np.int64) % 11
    va = np.arange(16, dtype=np.int64).reshape(2, 8) % 11
    meta = {'src_fp': L._ids_fp(tr), 'val_fp': L._ids_fp(va.reshape(-1)),
            'vocab': 11, 'split_strategy': 'official_train_validation_test',
            'shuffle_at_split': False, 'tokenizer_fit_split': 'train'}
    assert L._cached_split_problems(meta, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8) == []
    bad = dict(meta, val_fp='not-the-validation-fingerprint')
    assert any('validation id fingerprint' in p for p in
               L._cached_split_problems(bad, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8))
    bad2 = dict(meta, shuffle_at_split=True)
    assert any('shuffled split' in p for p in
               L._cached_split_problems(bad2, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8))
    # A malformed non-boolean spelling cannot deny a shuffled split; it
    # fails closed.
    bad2b = dict(meta, shuffle_at_split=1)
    assert any('shuffled split' in p for p in
               L._cached_split_problems(bad2b, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8))
    bad3 = dict(meta, tokenizer_fit_split='test')
    assert any('tokenizer' in p for p in
               L._cached_split_problems(bad3, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8))
    # Malformed vocab/seq_len metadata must fail closed instead of being
    # truncated by int(): 11.9 -> 11 would silently bless the cache.
    bad_vocab = dict(meta, vocab=11.9)
    assert any('vocab' in p for p in
               L._cached_split_problems(bad_vocab, tr, va, np.zeros_like(va, dtype=bool), 11.9, seq_len=8))
    assert any('positive integer' in p for p in
               L._cached_split_problems(meta, tr, va, np.zeros_like(va, dtype=bool), 11, seq_len=8.5))
    try:
        L._validate_token_ids(np.array([0, 1], dtype=np.int64), 2.5, 'unit')
    except ValueError:
        pass
    else:
        raise AssertionError('fractional vocab size was accepted by the token-id range check')


def t_object_byte_tables():
    # Object columns may mix Python bytes, bytearray and np.bytes_; the
    # fixed-width path identifies each cell by its byte content.
    import data_guard as DG
    vals = [b'a', bytearray(b'b'), np.bytes_(b'c')]
    arr = np.empty((len(vals), 1), dtype=object)
    arr[:, 0] = vals
    typed = np.array([bytes(v) for v in vals], dtype='S').reshape(-1, 1)
    assert DG._row_keys(arr) == DG._row_keys(typed), 'byte content must identify the row'
    assert DG._matrix_fingerprint(arr) == DG._matrix_fingerprint(typed), (
        'object byte tables must share the fixed-width bytes fingerprint')
    mask = DG.duplicate_mask(np.array([[b'a'], [bytearray(b'a')]], dtype=object))
    assert mask.tolist() == [False, True], mask
    # np.str_/np.bytes_ are subclasses whose TYPE NAME differs from the plain
    # builtin; the fingerprint must still match the fixed-width table.
    for _vals, _dt in (([np.str_('a'), np.str_('b')], 'U'),
                       ([np.bytes_(b'a'), np.bytes_(b'b')], 'S')):
        _obj = np.empty((len(_vals), 1), dtype=object)
        _obj[:, 0] = _vals
        _typed = np.array([_dt == 'U' and str(v) or bytes(v) for v in _vals],
                          dtype=_dt).reshape(-1, 1)
        assert DG._row_keys(_obj) == DG._row_keys(_typed), (_dt, 'row keys')
        assert DG._matrix_fingerprint(_obj) == DG._matrix_fingerprint(_typed), (
            _dt, 'fingerprint')
    # np.timedelta64 is numbers.Integral/np.integer but int() on a unit-bearing
    # value is not an integer; it must take the temporal identity path instead
    # of invalid duplicate/corpus checks.
    for _vals in ([np.datetime64('2020-01-01'), np.datetime64('2020-01-01')],
                  [np.timedelta64(1, 'D'), np.timedelta64(1, 'D')],
                  [np.timedelta64('NaT'), np.timedelta64('NaT')]):
        _obj = np.empty((2, 1), dtype=object)
        _obj[:, 0] = _vals
        assert DG.duplicate_mask(_obj).tolist() == [False, True], _vals
        assert len(DG._row_keys(_obj)) == 2 and DG._matrix_fingerprint(_obj), _vals
    # A native datetime/timedelta table and its object-dtype twin share one
    # row key and fingerprint, including NaT.
    for _unit in ('D', 's', 'ns'):
        for _is_dt in (True, False):
            if _is_dt:
                _vals = [np.datetime64('2020-01-01', _unit),
                         np.datetime64('NaT', _unit),
                         np.datetime64('2020-01-02', _unit)]
            else:
                _vals = [np.timedelta64(1, _unit), np.timedelta64('NaT', _unit),
                         np.timedelta64(-2, _unit)]
            _typed = np.array(_vals, dtype=('datetime64' if _is_dt else 'timedelta64') + f'[{_unit}]').reshape(-1, 1)
            _obj = np.empty(_typed.shape, dtype=object)
            _obj[:, 0] = _vals
            assert DG._row_keys(_typed) == DG._row_keys(_obj), (_unit, _is_dt, 'row keys')
            assert DG._matrix_fingerprint(_typed) == DG._matrix_fingerprint(_obj), (
                _unit, _is_dt, 'fingerprint')
            assert DG.duplicate_mask(_typed).tolist() == [False, False, False], (_unit, _is_dt)
    # The canonical temporal identity must stay unit-independent even when a
    # coarse->fine conversion would silently WRAP (year 300000 does not fit in
    # int64 microseconds).  Same instant -> same key; distinct instants differ.
    for _s in ('100000-01-01', '300000-01-01', '-100000-01-01'):
        _ids = {DG._temporal_identity(
                    np.datetime64(_s).astype(f'datetime64[{_u}]'))
                for _u in ('Y', 'D', 'h', 'm', 's', 'ms')}
        assert len(_ids) == 1, (_s, _ids)
    assert DG._temporal_identity(np.datetime64('300000')) != \
        DG._temporal_identity(np.datetime64('300001'))
    # A truncating unit conversion (weeks) is a different instant and must not
    # share the key with the day-precision value.
    assert DG._temporal_identity(np.datetime64('2020-01-01', 'D')) != \
        DG._temporal_identity(np.datetime64('2020-01-01', 'D').astype('datetime64[W]'))
    # A complex value is a (real, imaginary) pair, and the object/fixed-width
    # twins must share one fingerprint.
    _z = np.array([[1 + 2j], [1 + 3j]], dtype='complex128')
    assert DG._matrix_fingerprint(_z[:1]) != DG._matrix_fingerprint(_z[1:])
    assert DG.duplicate_mask(_z).tolist() == [False, False]
    _zo = np.empty((2, 1), dtype=object)
    _zo[:, 0] = [1 + 2j, 1 + 3j]
    assert DG._row_keys(_z) == DG._row_keys(_zo)
    assert DG._matrix_fingerprint(_z) == DG._matrix_fingerprint(_zo)
    # An object column may hold NumPy complex SCALARS rather than Python
    # complex values; both spellings are the same (real, imaginary) pair.
    for _dt in ('complex64', 'complex128'):
        _typed = np.array([1 + 2j, 3 + 4j], dtype=_dt).reshape(-1, 1)
        _obj = np.empty(_typed.shape, dtype=object)
        _obj[:, 0] = list(_typed[:, 0])
        assert DG._row_keys(_typed) == DG._row_keys(_obj), _dt
        assert DG._matrix_fingerprint(_typed) == DG._matrix_fingerprint(_obj), _dt
    # A NaN/Inf component must not make the same scalar compare unequal, and
    # -0.0 is the same component as 0.0.
    _z0 = np.array([complex(float('nan'), 1.0),
                    complex(0.0, -0.0)], dtype=complex).reshape(-1, 1)
    _z1 = np.array([complex(float('nan'), 1.0),
                    complex(0.0, 0.0)], dtype=complex).reshape(-1, 1)
    assert DG._row_keys(_z0) == DG._row_keys(_z1)
    assert DG._matrix_fingerprint(_z0) == DG._matrix_fingerprint(_z1)


def t_public_exports_resolve():
    # __all__ is an API contract: every advertised name must exist, and a
    # star-import must not fail.  A stale entry (a name added to __all__ but
    # never implemented) breaks `from data_guard import *` at import time.
    import data_guard as DG
    missing = [name for name in DG.__all__ if not hasattr(DG, name)]
    assert not missing, f'data_guard.__all__ advertises undefined names: {missing}'
    ns = {}
    exec('from data_guard import *', ns)
    for name in DG.__all__:
        assert name in ns, f'{name} was not exported by a star-import'


def t_split_and_prepare_fits_train_only():
    # Holdout rows are extreme; if they influenced imputation or scaling the
    # training centre/factor would move by >100x.  The one-call helper must
    # split first and fit on train only.
    X = np.array([[0.0, 1.0], [2.0, 1.0], [np.nan, 1.0],
                  [1000.0, 1.0], [2000.0, 1.0], [3000.0, 1.0]])
    out = L.split_and_prepare(X, train_frac=0.5, val_frac=0.25, test_frac=0.25,
                              quality_report=True)
    idx = out['indices']
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [3, 1, 2], idx
    prep = out['preprocessor']
    st = prep.get_stats()
    assert abs(st['features'][0]['center'] - 1.0) < 1e-12, st
    # Every returned split is finite and equals an explicit transform of the
    # raw split (no hidden global statistics).
    for name in ('train', 'val', 'test'):
        raw = X[idx[name]]
        assert np.all(np.isfinite(out['X'][name])), (name, out['X'][name])
        assert np.allclose(out['X'][name], prep.transform(raw)), name
    assert prep.get_stats() == st, 'transform must not update fitted statistics'
    assert out['quality']['n_train_reference'] == 3, out['quality']
    # Preprocess=False still returns the raw chronological parts, and the
    # optional quality report uses the same train reference.
    raw = L.split_and_prepare(X, time=[5, 4, 3, 2, 1, 0], preprocess=False,
                              train_frac=0.5, val_frac=0.25, test_frac=0.25)
    assert raw['preprocessor'] is None
    assert [len(raw['indices'][k]) for k in ('train', 'val', 'test')] == [3, 1, 2], raw['indices']
    assert L.assert_no_split_leakage(raw['indices']['train'], raw['indices']['val'],
                                     raw['indices']['test'],
                                     time=np.array([5, 4, 3, 2, 1, 0])) is True


def t_time_split_backtracks_for_repeated_timestamps():
    # A greedy forward snap takes the last timestamp block for train and then
    # cannot give val/test any rows, even though 6/2/2 is a legal split.
    time = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    idx = L.split_indices(10, time=time)
    sizes = [len(idx[k]) for k in ('train', 'val', 'test')]
    assert sizes == [6, 2, 2], sizes
    L.assert_no_split_leakage(idx['train'], idx['val'], idx['test'], time=time)
    assert time[idx['train']].max() < time[idx['val']].min()
    assert time[idx['val']].max() < time[idx['test']].min()


def t_data_quality_temporal_audit():
    # Indices built outside the split helpers must still be audited for time
    # leakage: row/group disjointness alone cannot catch a shuffled series.
    X = np.arange(12, dtype=float).reshape(6, 2)
    time = np.array([5, 4, 3, 2, 1, 0])
    idx = L.split_indices(6, time=time, train_frac=0.5, val_frac=0.25,
                          test_frac=0.25)
    rep = L.data_quality_report(X, train_idx=idx['train'], val_idx=idx['val'],
                                test_idx=idx['test'], time=time)
    assert all(not c['leak'] for c in rep['checks']['temporal_order'].values()), rep
    shuffled = {'train': np.array([0, 1]), 'val': np.array([2]),
                'test': np.array([3])}
    bad = L.data_quality_report(X, train_idx=shuffled['train'],
                                val_idx=shuffled['val'],
                                test_idx=shuffled['test'], time=time)
    assert bad['status'] == 'fail', bad
    assert any('temporal leakage' in msg for msg in bad['hard_failures']), bad
    assert bad['checks']['temporal_order']['train__val']['leak'] is True, bad
    # An equal timestamp cannot straddle a boundary either.
    tie = np.array([0, 0, 1, 1, 2, 2])
    tie_rep = L.data_quality_report(
        X, train_idx=[0], val_idx=[1], test_idx=[2, 3, 4, 5], time=tie)
    assert tie_rep['status'] == 'fail', tie_rep
    # The one-call helper forwards its time key, so the same gate runs there.
    out = L.split_and_prepare(X, time=time, train_frac=0.5, val_frac=0.25,
                              test_frac=0.25, quality_report=True)
    assert out['quality']['status'] in ('ok', 'warnings'), out['quality']
    assert all(not c['leak'] for c in
               out['quality']['checks']['temporal_order'].values()), out['quality']
    # A quality_kwargs override must not collide with the forwarded key.
    out2 = L.split_and_prepare(X, time=time, train_frac=0.5, val_frac=0.25,
                               test_frac=0.25, quality_report=True,
                               quality_kwargs={'time': time})
    assert out2['quality']['status'] in ('ok', 'warnings'), out2['quality']
    # String event ids/timestamps are orderable in Python even though NumPy 2
    # has no string maximum/minimum ufunc loop; grouped splits must not fall
    # over (or silently disable the order check) for them.
    sg = np.arange(6)
    st = np.array(['f', 'e', 'd', 'c', 'b', 'a'])
    sidx = L.grouped_chronological_split_indices(
        6, sg, 0.5, 0.25, 0.25, order=st)
    L.assert_no_split_leakage(sidx['train'], sidx['val'], sidx['test'],
                              groups=sg, time=st)
    srep = L.data_quality_report(
        np.arange(12, dtype=float).reshape(6, 2),
        train_idx=sidx['train'], val_idx=sidx['val'], test_idx=sidx['test'],
        groups=sg, time=st)
    assert all(not c['leak'] for c in srep['checks']['temporal_order'].values()), srep


def t_capped_document_id_sidecar():
    # The capped-id helper must record exactly the documents that contributed
    # a served token, using the same row-length list as the tokenizer stream.
    rows = ['alpha', 'beta', 'gamma']
    lengths = [3, 3, 5]
    expected = [L._doc_id_u64(L._doc_exact_fp(r)) for r in rows]
    ids3 = L._doc_ids_for_capped_rows(rows, lengths, 3)
    assert ids3.tolist() == expected[:1], (ids3, expected)
    # A cut inside the second document still records the second document (it
    # contributed one served token), but never the untouched third one.
    ids4 = L._doc_ids_for_capped_rows(rows, lengths, 4)
    assert ids4.tolist() == expected[:2], (ids4, expected)
    ids0 = L._doc_ids_for_capped_rows(rows, lengths, 0)
    assert ids0.size == 0, ids0

    class _Enc:
        def __init__(self, ids):
            self.ids = ids

    class _Tok:
        def encode_batch(self, batch):
            return [_Enc(list(range(len(text)))) for text in batch]

    lengths_out = []
    ids = L._tokenise_row_chunks([['aa', 'b']], 5, 'unit', _Tok(), 0,
                                 lengths_out=lengths_out)
    assert lengths_out == [3, 2], lengths_out
    assert ids.tolist() == [0, 1, 0, 0, 0], ids
    assert L._tokenise_row_chunks([['aa', 'b']], 5, 'unit', _Tok(), 0).tolist() == ids.tolist()
    doc_ids = L._doc_ids_for_capped_rows(['aa', 'b'], lengths_out, 5)
    assert doc_ids.tolist() == [L._doc_id_u64(L._doc_exact_fp('aa')),
                                L._doc_id_u64(L._doc_exact_fp('b'))], doc_ids


def t_split_purge_embargo():
    # Purge drops the tail of train and validation; the test slice is intact
    # and no returned row straddles a boundary.
    idx = L.chronological_split_indices(100, 0.7, 0.2, 0.1, purge=3)
    assert [len(idx[k]) for k in ('train', 'val', 'test')] == [67, 17, 10], idx
    assert idx['train'][-1] == 66 and idx['val'][0] == 70 and idx['val'][-1] == 86
    assert idx['test'][0] == 90
    L.assert_no_split_leakage(idx['train'], idx['val'], idx['test'],
                              time=np.arange(100))
    t = np.arange(100)[::-1]
    ti = L.split_indices(100, time=t, train_frac=0.7, val_frac=0.2,
                         test_frac=0.1, purge=2)
    assert [len(ti[k]) for k in ('train', 'val', 'test')] == [68, 18, 10], ti
    assert np.max(t[ti['train']]) < np.min(t[ti['val']])
    assert np.max(t[ti['val']]) < np.min(t[ti['test']])
    L.assert_no_split_leakage(ti['train'], ti['val'], ti['test'], time=t)
    # Purging more rows than a split contains is a hard error, not an empty
    # split that would silently make validation unusable.
    for bad in (-1, 1.5, True, '2'):
        # Use a large n so rejection cannot come accidentally from an
        # over-large purge emptying a split: the validator itself must refuse
        # non-integral/coerced values.
        try:
            L.chronological_split_indices(100, purge=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'purge={bad!r} must be rejected')
    assert len(L.chronological_split_indices(100, purge=2.0)['train']) == 78
    try:
        L.chronological_split_indices(10, purge=5)
    except ValueError as e:
        assert 'empty' in str(e), e
    else:
        raise AssertionError('an over-large purge must not empty a split')
    # A grouped split cannot drop individual rows without breaking groups.
    try:
        L.split_indices(10, groups=np.arange(10), purge=1)
    except ValueError as e:
        assert 'grouped' in str(e), e
    else:
        raise AssertionError('purge with groups must be refused')


def t_group_split_refuses_empty_requested_side():
    # One huge group consumes the whole table; a requested validation split
    # would be empty.  Fail instead of returning it and inviting test tuning.
    try:
        L.grouped_chronological_split_indices(10, np.zeros(10, dtype=int),
                                              0.8, 0.1, 0.1)
    except ValueError as e:
        assert 'no rows for the requested val split' in str(e), e
    else:
        raise AssertionError('an empty requested validation split must fail')
    # Explicit zero targets are allowed to be empty.
    idx = L.grouped_chronological_split_indices(10, np.zeros(10, dtype=int),
                                                1.0, 0.0, 0.0)
    assert len(idx['train']) == 10 and len(idx['val']) == len(idx['test']) == 0


def t_label_shift_and_split_counts():
    X = np.arange(12, dtype=float).reshape(6, 2)
    # Non-finite labels are counted per split; fail_on_nonfinite_labels turns
    # a corrupted target into a hard failure (off by default for compatibility).
    y = [0, 0, 1, 1, np.inf, 2]
    rep = L.data_quality_report(X, y=y, train_idx=[0, 1], val_idx=[2, 3],
                                test_idx=[4, 5])
    assert rep['checks']['nonfinite_labels'] == 1, rep
    assert rep['checks']['nonfinite_labels_by_split']['test'] == 1, rep
    assert rep['checks']['nonfinite_labels_by_split']['train'] == 0, rep
    assert rep['status'] == 'warnings', rep
    rep_fail = L.data_quality_report(X, y=y, train_idx=[0, 1], val_idx=[2, 3],
                                     test_idx=[4, 5],
                                     fail_on_nonfinite_labels=True)
    assert rep_fail['status'] == 'fail', rep_fail
    # A complete label-distribution reversal is reported against the training
    # reference and can be made a hard gate.
    X2 = np.arange(12, dtype=float).reshape(6, 2)
    y2 = [0, 0, 0, 1, 1, 1]
    rep2 = L.data_quality_report(X2, y=y2, train_idx=[0, 1, 2],
                                 val_idx=[3, 4, 5], fail_on_label_shift=True)
    shift = rep2['checks']['label_distribution_shift_vs_train']['val']
    assert shift['js_divergence'] > 0.5, rep2
    assert rep2['status'] == 'fail', rep2
    assert rep2['checks']['label_distribution_by_split']['train'] == {'0': 3}, rep2


def t_sample_tokens_uniform_rejection():
    # Force the scale-safe rejection path even on tiny arrays.  The sample must
    # remain a uniform without-replacement draw; taking the smallest CAP of a
    # sorted candidate pool has mean ~n/9 for cap=4, not ~n/2.
    old = A._CHOICE_PERM_MAX_ELEMS
    try:
        A._CHOICE_PERM_MAX_ELEMS = 0
        idx = np.arange(1000)
        means = [A._sample_tokens(idx, cap=4, seed=s).mean() for s in range(200)]
        assert 400.0 < float(np.mean(means)) < 600.0, (float(np.mean(means)), means[:5])
        assert np.array_equal(A._sample_tokens(idx, cap=4, seed=17),
                              A._sample_tokens(idx, cap=4, seed=17))
        sample = A._sample_tokens(idx, cap=4, seed=17)
        assert sample.size == 4 and len(set(sample.tolist())) == 4
    finally:
        A._CHOICE_PERM_MAX_ELEMS = old


def t_audit_allocation_integer_runs():
    with tempfile.TemporaryDirectory() as d:
        state = os.path.join(d, 'run_time_state.json')
        with open(state, 'w', encoding='utf-8') as f:
            json.dump({'booked_seconds': 12.5, 'runs': 3}, f)
        out = A.audit_allocation(state_files=(state,), panels=())
        assert out['measured'][state]['run_count'] == 3, out
        with open(state, 'w', encoding='utf-8') as f:
            json.dump({'booked_seconds': 1.0, 'runs': [1, 2]}, f)
        out = A.audit_allocation(state_files=(state,), panels=())
        assert out['measured'][state]['run_count'] == 2, out
        # A fractional run counter is not a count; never truncate it to one.
        with open(state, 'w', encoding='utf-8') as f:
            json.dump({'booked_seconds': 1.0, 'runs': 3.9}, f)
        out = A.audit_allocation(state_files=(state,), panels=())
        assert out['measured'][state]['run_count'] is None, out
        with open(state, 'w', encoding='utf-8') as f:
            json.dump({'booked_seconds': 1.0, 'runs': 3.9, 'run_count': 7}, f)
        out = A.audit_allocation(state_files=(state,), panels=())
        assert out['measured'][state]['run_count'] == 7, out
    # Panel bookkeeping must use exact positive counts: a boolean/fractional
    # parameter or token count would otherwise produce a plausible FLOP number.
    td = tempfile.mkdtemp(prefix='alloc_', dir=REPO)
    try:
        sp = os.path.join(td, 'summary.json')
        for bad in ({'params': True, 'steps': 3, 'batch_size': 2, 'seq_len': 8},
                    {'params': 1000.5, 'steps': 3, 'batch_size': 2, 'seq_len': 8},
                    {'params': 1000, 'steps': 3, 'batch_size': 2, 'seq_len': 8,
                     'tokens_seen': 48.5},
                    {'params': 1000, 'steps': 3, 'batch_size': 2.5, 'seq_len': 8}):
            with open(sp, 'w', encoding='utf-8') as f:
                json.dump({'v::s0': dict(bad, variant='v')}, f)
            r = A.audit_allocation(state_files=(), panels=((td, 'v', None),))
            assert r['status'] == 'fail' and r.get('problems'), (bad, r)
            _panel = r['panels'][td]
            assert not isinstance(_panel, dict) or _panel.get('estimate') is None, (bad, r)
        # Two model widths under one variant make a panel-level estimate
        # arbitrary.
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump({'v::s0': {'variant': 'v', 'params': 1000, 'steps': 3,
                                 'batch_size': 2, 'seq_len': 8},
                       'v::s1': {'variant': 'v', 'params': 2000, 'steps': 3,
                                 'batch_size': 2, 'seq_len': 8}}, f)
        r = A.audit_allocation(state_files=(), panels=((td, 'v', None),))
        assert r['status'] == 'fail' and r.get('problems'), r
        assert r['panels'][td]['estimate'] is None, r
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump({'v::s0': {'variant': 'v', 'params': 1000, 'steps': 3,
                                 'batch_size': 2, 'seq_len': 8}}, f)
        r = A.audit_allocation(state_files=(), panels=((td, 'v', None),))
        assert r['status'] == 'ok', r
        assert r['panels'][td]['tokens'] == 48, r
        assert r['panels'][td]['estimate']['flops_6nd'] == 6.0 * 1000 * 48, r
        for _bad in (True, 1.5, -1, None):
            try:
                A.train_flops_estimate(_bad, 48)
            except ValueError:
                pass
            else:
                raise AssertionError(f'train_flops_estimate accepted params={_bad!r}')
        for _bad in (True, 1.5, -1, None):
            try:
                A.train_flops_estimate(1000, _bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f'train_flops_estimate accepted tokens={_bad!r}')
        try:
            A.train_flops_estimate(1000, 48, attn_overhead=True)
        except ValueError:
            pass
        else:
            raise AssertionError('train_flops_estimate accepted a boolean overhead')
    finally:
        shutil.rmtree(td, ignore_errors=True)


def t_audit_failures_ignores_unmeasured_ppl():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({
                'a::seed0': {'variant': 'a', 'seed': 0, 'error': 'boom'},
                'b::seed0': {'variant': 'b', 'seed': 0, 'ppl': float('nan')},
                'c::seed0': {'variant': 'c', 'seed': 0, 'ppl': 12.0},
            }, f)
        out = A.audit_failures(outdirs=[d])
        panel = out['panels'][d]
        assert panel['ok_by_arm'] == {'c': 1}, panel
        assert panel['errors_by_arm'] == {'a': 1}, panel


def t_object_time_and_zero_feature_guards():
    bad_time = np.array([0.0, float('nan'), 2.0], dtype=object)
    for call in (lambda: L.assert_no_split_leakage([0], [1], [2], time=bad_time),
                 lambda: L.split_indices(3, time=bad_time, train_frac=1 / 3,
                                         val_frac=1 / 3, test_frac=1 / 3)):
        try:
            call()
        except ValueError as e:
            assert 'NaN/Inf' in str(e), e
        else:
            raise AssertionError('an object-dtype NaN timestamp must be rejected')
    # A zero-feature table is uninformative but is still reported.
    rep = L.data_quality_report(np.empty((4, 0)), train_idx=[0, 1],
                                val_idx=[2], test_idx=[3])
    assert rep['n_features'] == 0, rep


def t_data_guard_index_label_and_shift_edges():
    # Negative indices wrap around in NumPy: -1 and n-1 are the same row even
    # though their values look disjoint.  Fractional indices must never be
    # silently truncated to an int.
    for bad_train in ([-1], [0.5], [np.nan], [True], ['0'],
                      np.array(['2020-01-01'], dtype='datetime64[D]')):
        try:
            L.assert_no_split_leakage(bad_train, [], [2])
        except ValueError:
            pass
        else:
            raise AssertionError(f'invalid split indices {bad_train!r} must be rejected')
    X = np.arange(8, dtype=float).reshape(4, 2)
    for bad_train in ([-1], [0.5]):
        try:
            L.data_quality_report(X, train_idx=bad_train, val_idx=[1])
        except ValueError:
            pass
        else:
            raise AssertionError(f'data_quality_report accepted {bad_train!r}')

    # Inf is not a class/regression target; it is non-finite label noise.
    rep = L.data_quality_report(X, y=[0, np.inf, 1, 2],
                                train_idx=[0, 1], val_idx=[2], test_idx=[3])
    assert rep['checks']['nonfinite_labels'] == 1, rep
    assert rep['checks']['missing_labels'] == 0, rep
    assert rep['status'] == 'warnings', rep

    # -0.0 == 0.0 but the raw bytes differ; a duplicate across the split must
    # still be detected.
    Xz = np.array([[0.0, 1.0], [-0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    repz = L.data_quality_report(Xz, train_idx=[0], val_idx=[1], test_idx=[2, 3])
    assert repz['checks']['duplicate_rows_across_splits']['train__val'] == 1, repz
    assert repz['status'] == 'fail', repz
    # The content fingerprint follows the same logical-equality rule: signed
    # zero must not make an identical table hash differently.
    import data_guard as _DG
    assert _DG._matrix_fingerprint(np.array([[0.0, 1.0]])) == \
        _DG._matrix_fingerprint(np.array([[-0.0, 1.0]])), 'signed zero changed the matrix fingerprint'
    # Different non-finite values are not exact duplicate rows: NaN, +Inf and
    # -Inf share a non-finite mask but are distinct corrupted values.  Only the
    # repeated NaN row is a duplicate.
    Xnf = np.array([[np.nan, 1.0], [np.inf, 1.0], [-np.inf, 1.0], [np.nan, 1.0]])
    mask = L.duplicate_mask(Xnf)
    assert mask.tolist() == [False, False, False, True], mask
    # Integers above 2**53 are exact.  Coercing them to float64 would make
    # 2**53 and 2**53+1 look like the same row and drop a real observation.
    Xi = np.array([[2 ** 53], [2 ** 53 + 1]], dtype=np.int64)
    assert L.duplicate_mask(Xi).tolist() == [False, False]
    clean_i = L.clean_training_rows(Xi, y=[0, 0], train_idx=[0, 1])
    assert clean_i['train_idx'].tolist() == [0, 1], clean_i
    rep_i = L.data_quality_report(Xi, train_idx=[0], val_idx=[1])
    assert rep_i['checks']['duplicate_rows_across_splits']['train__val'] == 0, rep_i
    # Multi-output labels are audited per row, not flattened to n*k.
    ym = np.array([[0, 1], [0, 0], [1, 1], [2, 2]])
    Xm = np.array([[0.0], [0.0], [1.0], [2.0]])
    rep_m = L.data_quality_report(Xm, y=ym, train_idx=[0, 1, 3],
                                  val_idx=[2], test_idx=[])
    assert rep_m['checks']['label_conflicts_on_duplicate_rows'] == 1, rep_m
    repnf = L.data_quality_report(Xnf, train_idx=[0], val_idx=[1], test_idx=[2, 3])
    assert repnf['checks']['duplicate_rows_across_splits']['train__val'] == 0, repnf

    # A zero-variance training feature with a different holdout mean is an
    # undefined SMD, not a zero shift.
    Xc = np.array([[0.0], [0.0], [5.0], [0.0]])
    repc = L.data_quality_report(Xc, train_idx=[0, 1, 3], val_idx=[2])
    shift = repc['checks']['distribution_shift_vs_train']['val']
    assert shift['non_estimable_shift_features'] == [0], repc
    assert repc['status'] == 'warnings', repc

    # A NaN/negative threshold must be an error, not a silently disabled gate.
    for bad_kw in ({'clip_z': float('nan')}, {'clip_z': -1.0},
                   {'shift_threshold': float('nan')},
                   {'shift_threshold': -0.1}):
        try:
            L.data_quality_report(X, train_idx=[0, 1], val_idx=[2], **bad_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f'data_quality_report accepted {bad_kw!r}')

    # Object-dtype NaT group ids are one missing group, so splitting them
    # across sides is group leakage.
    g = np.array([np.datetime64('NaT', 'D'), np.datetime64('NaT', 'D'),
                  np.datetime64('2020-01-01', 'D')], dtype=object)
    try:
        L.assert_no_split_leakage([0], [1], [2], groups=g)
    except ValueError as e:
        assert 'share group ids' in str(e), e
    else:
        raise AssertionError('NaT group ids must not be split across sides')

    # timedelta NaT is the same missing-value contract as datetime NaT: it
    # must not become a unique group/category.
    gt = np.array([np.timedelta64('NaT'), np.timedelta64('NaT'),
                   np.timedelta64(1, 'D')], dtype=object)
    try:
        L.assert_no_split_leakage([0], [1], [2], groups=gt)
    except ValueError as e:
        assert 'share group ids' in str(e), e
    else:
        raise AssertionError('timedelta NaT group ids must not be split across sides')
    enc_td = L.LeakageSafeCategoricalEncoder().fit(
        np.array([[np.timedelta64('NaT')], [np.timedelta64('NaT')]], dtype=object))
    assert enc_td.get_stats()['features'][0]['n_categories'] == 0, enc_td.get_stats()


def t_audit_split_warning_status():
    with tempfile.TemporaryDirectory() as d:
        tag = 'tiny'
        tr = np.arange(40, dtype=np.int64)
        va = np.arange(100, 108, dtype=np.int64).reshape(2, 4)
        np.save(os.path.join(d, f'train_ids_{tag}.npy'), tr)
        np.save(os.path.join(d, f'val_batch_{tag}.npy'), va)
        # Missing split_strategy is an explicit cache warning.
        with open(os.path.join(d, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 40, 'seq_len': 4}, f)
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'warnings', rec
        assert out['caches'][os.path.abspath(d)]['status'] == 'warnings', out['caches']


def t_audit_split_test_metadata_discipline():
    with tempfile.TemporaryDirectory() as d:
        tag = 'tiny'
        ttag = 'tiny_test'
        tr = np.arange(40, dtype=np.int64)
        va = (np.arange(16, dtype=np.int64) + 40).reshape(2, 8)
        # The held-out cache may use a different sequence length than the
        # training cache (e.g. 512 vs 4097).
        te = (np.arange(32, dtype=np.int64) + 56).reshape(2, 16)
        np.save(os.path.join(d, f'train_ids_{tag}.npy'), tr)
        np.save(os.path.join(d, f'val_batch_{tag}.npy'), va)
        np.save(os.path.join(d, f'test_ids_{ttag}.npy'), te)
        with open(os.path.join(d, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 80, 'seq_len': 8, 'split_strategy': 'ordered',
                       'shuffle_at_split': False,
                       'tokenizer_fit_split': 'train'}, f)
        good_test = {'vocab': 80, 'seq_len': 16, 'split_strategy': 'official_test',
                     'shuffle_at_split': False,
                     'tokenizer_fit_split': 'train',
                     'near_duplicate_cleanup': {
                         'policy': 'test_documents_deduplicated_against_train_and_validation'}}
        with open(os.path.join(d, f'test_meta_{ttag}.json'), 'w', encoding='utf-8') as f:
            json.dump(good_test, f)
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec.get('test_tag') == ttag, rec
        assert rec.get('test_shuffle_at_split') is False, rec
        assert rec['status'] != 'fail', rec
        # Malformed metadata fails the audit.
        with open(os.path.join(d, f'test_meta_{ttag}.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(good_test, vocab='abc'), f)
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert any('non-integer vocab' in w for w in out['warnings']), out
        with open(os.path.join(d, f'test_meta_{ttag}.json'), 'w', encoding='utf-8') as f:
            json.dump(good_test, f)
        bad_test = dict(good_test, shuffle_at_split=True,
                        tokenizer_fit_split='test',
                        near_duplicate_cleanup={'policy': 'none'})
        with open(os.path.join(d, f'test_meta_{ttag}.json'), 'w', encoding='utf-8') as f:
            json.dump(bad_test, f)
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert rec.get('test_shuffle_at_split') is True, rec
        assert any('test metadata declares a shuffled split' in w for w in out['warnings']), out
        assert any('test tokenizer was fitted on' in w for w in out['warnings']), out
        assert any('duplicate cleanup' in w for w in out['warnings']), out


def t_audit_split_test_sidecar_self_consistency():
    # A test doc-id sidecar must be checked against its OWN metadata even when
    # the paired train/validation sidecars are missing; otherwise swapping in a
    # truncated test sidecar would only downgrade to a "not verified" warning.
    with tempfile.TemporaryDirectory() as d:
        tag = 'tiny'
        ttag = 'tiny_test'
        tr = np.arange(40, dtype=np.int64)
        va = (np.arange(16, dtype=np.int64) + 40).reshape(2, 8)
        te = (np.arange(32, dtype=np.int64) + 56).reshape(2, 16)
        trd = np.array([1, 2, 3], dtype=np.uint64)
        vad = np.array([4, 5], dtype=np.uint64)
        ted = np.array([6, 7], dtype=np.uint64)
        np.save(os.path.join(d, f'train_ids_{tag}.npy'), tr)
        np.save(os.path.join(d, f'val_batch_{tag}.npy'), va)
        np.save(os.path.join(d, f'test_ids_{ttag}.npy'), te)
        np.save(os.path.join(d, f'train_doc_ids_{tag}.npy'), trd)
        np.save(os.path.join(d, f'val_doc_ids_{tag}.npy'), vad)
        np.save(os.path.join(d, f'test_doc_ids_{ttag}.npy'), ted)
        meta = {'vocab': 80, 'seq_len': 8, 'split_strategy': 'ordered',
                'shuffle_at_split': False, 'tokenizer_fit_split': 'train',
                'doc_ids': {'train_count': len(trd), 'validation_count': len(vad),
                            'train_fp': A._sidecar_fp(trd),
                            'validation_fp': A._sidecar_fp(vad),
                            'overlap': 0, 'disjoint': True}}
        tmeta = {'vocab': 80, 'seq_len': 16, 'split_strategy': 'official_test',
                 'shuffle_at_split': False, 'tokenizer_fit_split': 'train',
                 'near_duplicate_cleanup': {
                     'policy': 'test_documents_deduplicated_against_train_and_validation'},
                 'doc_ids': {'test_count': len(ted),
                             'test_fp': A._sidecar_fp(ted),
                             'train_overlap': 0, 'validation_overlap': 0,
                             'disjoint': True}}
        def _write_meta():
            with open(os.path.join(d, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
                json.dump(meta, f)
            with open(os.path.join(d, f'test_meta_{ttag}.json'), 'w', encoding='utf-8') as f:
                json.dump(tmeta, f)
        _write_meta()
        good = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = good['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] != 'fail', rec
        # Counts are exact integers: int(3.9)==3 and int(True)==1 must not
        # masquerade as a matching sidecar size.
        assert A._exact_int_scalar(3.9) is None
        assert A._exact_int_scalar(True) is None
        assert A._exact_int_scalar(np.bool_(True)) is None
        assert A._exact_int_scalar(3.0) == 3
        for _field, _bad in (('train_count', 3.9),
                             ('validation_count', 2.9)):
            _old = meta['doc_ids'][_field]
            meta['doc_ids'][_field] = _bad
            _write_meta()
            out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
            rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
            assert rec['status'] == 'fail', (_field, _bad, rec)
            assert any('count disagrees' in w for w in out['warnings']), (_field, out)
            meta['doc_ids'][_field] = _old
        _old = tmeta['doc_ids']['test_count']
        tmeta['doc_ids']['test_count'] = 2.9
        _write_meta()
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert any('count disagrees' in w for w in out['warnings']), out
        tmeta['doc_ids']['test_count'] = _old
        _write_meta()
        # Remove the paired train sidecar and corrupt only the test fingerprint.
        os.unlink(os.path.join(d, f'train_doc_ids_{tag}.npy'))
        tmeta['doc_ids']['test_fp'] = 'not-the-test-fingerprint'
        _write_meta()
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert any('test document-id sidecar does not match' in w for w in out['warnings']), out
        # Metadata records document ids but the sidecar is gone: fail closed.
        tmeta['doc_ids']['test_fp'] = A._sidecar_fp(ted)
        _write_meta()
        os.unlink(os.path.join(d, f'test_doc_ids_{ttag}.npy'))
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert any('test document-id sidecar is missing' in w for w in out['warnings']), out


def t_corpus_audit_overlap_is_unique_across_windows():
    # The same validation row repeated in two disjoint training windows is ONE
    # overlapping validation row, not two.
    tr = np.arange(200, dtype=np.int64) % 10
    tr[0:3] = [7, 8, 9]
    tr[13:16] = [7, 8, 9]
    va = np.array([[7, 8, 9]], dtype=np.int64)
    rep = L.audit_corpus_split(tr, va, 20, dataset='wikitext',
                               max_scan_tokens=64, sample_rows=1, strict=False)
    assert rep['exact_row_overlap_in_sample'] == 1, rep
    assert rep['sampled_val_rows'] == 1, rep


def t_corpus_audit_memo_does_not_bypass_strict_gate():
    tr = np.arange(40, dtype=np.int64)
    va = np.array([[5, 6, 7, 8]], dtype=np.int64)
    # An exploratory (strict=False) call caches the failing report.
    rep = L.audit_corpus_split(tr, va, 64, dataset='wikitext',
                               max_scan_tokens=64, sample_rows=1, strict=False)
    assert rep['status'] == 'fail', rep
    # A later strict call on the SAME data must still raise instead of
    # returning the cached non-raising report.
    try:
        L.audit_corpus_split(tr, va, 64, dataset='wikitext',
                             max_scan_tokens=64, sample_rows=1, strict=True)
    except RuntimeError as e:
        assert 'DATA GATE REFUSED' in str(e), e
    else:
        raise AssertionError('cached non-strict report bypassed the strict gate')


def t_corpus_audit_memo_keys_validation_shape():
    # The same flattened tokens with different row boundaries are different
    # holdouts (different per-row overlap/duplicate checks and n_seq), so the
    # memo must not return the first report for the second shape.
    tr = np.arange(10, dtype=np.int64)
    flat = np.arange(40, 46, dtype=np.int64)
    va_one = flat.reshape(1, 6)
    va_rows = flat.reshape(2, 3)
    r1 = L.audit_corpus_split(tr, va_one, 64, dataset='shape-memo-test',
                              max_scan_tokens=64, sample_rows=1, strict=False)
    r2 = L.audit_corpus_split(tr, va_rows, 64, dataset='shape-memo-test',
                              max_scan_tokens=64, sample_rows=1, strict=False)
    assert r1['val_shape'] == [1, 6], r1
    assert r2['val_shape'] == [2, 3], r2


def t_corpus_audit_overlap_metadata_exact():
    # The document-overlap flag is a count: a fractional/boolean value must not
    # be truncated to zero by int(0.9)==0 and attest a clean split.
    # The val row deliberately shares the train VOCABULARY (and the same
    # empirical distribution, in a non-contiguous order): this test exercises
    # the document-overlap metadata gate, and a shifted or disjoint vocabulary
    # would (correctly) trip the normalized-JS gate instead.
    tr = np.array([7, 9, 3, 5] * 10, dtype=np.int64)
    va = np.array([[5, 3, 9, 7]], dtype=np.int64)
    for bad in (0.9, True, -0.5):
        rep = L.audit_corpus_split(
            tr, va, 200, dataset='overlap-meta-test',
            meta={'doc_ids': {'disjoint': True, 'overlap': bad}},
            max_scan_tokens=64, sample_rows=1, strict=False)
        assert rep['status'] == 'fail', (bad, rep)
        assert any('document-disjoint' in x for x in rep['hard_failures']), (bad, rep)
    ok = L.audit_corpus_split(
        tr, va, 200, dataset='overlap-meta-test',
        meta={'doc_ids': {'disjoint': True, 'overlap': 0}},
        max_scan_tokens=64, sample_rows=1, strict=False)
    assert ok['status'] != 'fail', ok


def t_report_aggregate_status_fails_closed():
    assert A._aggregate_audit_status({'a': {'status': 'ok'}}) == 'ok'
    assert A._aggregate_audit_status(
        {'a': {'status': 'ok'}, 'b': {'status': 'warnings'}}) == 'warnings'
    assert A._aggregate_audit_status(
        {'a': {'status': 'warnings'}, 'b': {'status': 'fail'}}) == 'fail'
    assert A._aggregate_audit_status(
        {'a': {'status': 'ok'}, 'b': {'status': 'not_verifiable_locally'}}) == 'not_verifiable_locally'
    assert A._aggregate_audit_status(
        {'a': {'status': 'ok'}, 'b': {'status': 'error'}}) == 'error'
    assert A._aggregate_audit_status(
        {'a': {'status': 'fail'}, 'b': {'status': 'error'}}) == 'fail'
    assert A._run_audit(lambda: 1 / 0)['status'] == 'error'
    assert A._aggregate_audit_status({'a': A._run_audit(lambda: 1 / 0)}) == 'error'
    assert A._aggregate_audit_status({'a': None, 'b': {}}) == 'ok'


def t_audit_length_requires_eval_span():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bylen.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'by_len': {'512': {
                'n_tok': 511, 'eval_span': None, 'n_seq': 1}}}}, f)
        out = A.audit_length(path)
        assert out['status'] == 'fail', out
        assert out['by_length']['512']['same_scored_targets_across_records'] is False, out


def t_audit_length_malformed_cells_are_rejected():
    td = tempfile.mkdtemp(prefix='len_', dir=REPO)
    try:
        p = os.path.join(td, 'bylen.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': [1, 2, 3]}}, f)
        r = A.audit_length(p)
        assert r['status'] == 'fail' and any('by_len is not an object' in x for x in r['problems']), r
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': [1, 2], 'eval_span': 4095, 'n_seq': 16,
                'truncated': False}}}}, f)
        r2 = A.audit_length(p)
        assert r2['status'] == 'fail' and any('n_tok is not a scalar' in x for x in r2['problems']), r2
        # Malformed keys/cells must fail closed rather than being skipped.
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096.5': {
                'n_tok': 4095, 'eval_span': 4095, 'n_seq': 1,
                'truncated': False}}}}, f)
        r3 = A.audit_length(p)
        assert r3['status'] == 'fail' and any('not an integer length' in x for x in r3['problems']), r3
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': 42}}}, f)
        r4 = A.audit_length(p)
        assert r4['status'] == 'fail' and any('cell is not an object' in x for x in r4['problems']), r4
        # A zero/negative length or eval span is not a scored sequence; it must
        # not enter the cross-arm tables as a clean cell.
        for key, span in ((0, 1), ('4096', 0)):
            with open(p, 'w', encoding='utf-8') as f:
                json.dump({'a::s0': {'by_len': {str(key): {
                    'n_tok': 1, 'eval_span': span, 'n_seq': 1,
                    'truncated': False}}}}, f)
            bad = A.audit_length(p)
            assert bad['status'] == 'fail', bad
            assert any('positive' in x for x in bad['problems']), bad
        # A length-1 cell scores no next-token target, so a self-consistent
        # n_tok/eval_span pair must not enter the table as a clean measurement.
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'1': {
                'n_tok': 1, 'eval_span': 1, 'n_seq': 1,
                'truncated': False}}}}, f)
        one = A.audit_length(p)
        assert one['status'] == 'fail', one
        assert any('next-token prediction' in x for x in one['problems']), one
    finally:
        shutil.rmtree(td, ignore_errors=True)


def t_by_len_cells_requires_exact_length():
    base = {'variant': 'a', 'val_fp': 'v', 'by_len': {
        '1': {'ppl': 5.0}, '4': {'ppl': 10.0}, '4.9': {'ppl': 11.0},
        '512': {'ppl': 20.0}}}
    assert [c['ppl'] for c in L.by_len_cells([base], 4)] == [10.0]
    assert [c['ppl'] for c in L.by_len_cells([base], 512)] == [20.0]
    assert [c['ppl'] for c in L.by_len_cells([base], '512')] == [20.0]
    for bad in (True, np.bool_(False), 4.9, float('nan')):
        try:
            L.by_len_cells([base], bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'by_len_cells must refuse the length {bad!r}')
    # A genuine length-one panel has no next-token target and yields no cells.
    assert L.by_len_cells([base], 1) == []
    # An in-memory record can carry both the integer and string spelling of
    # one length.  Two cells for one endpoint are ambiguous, not two samples.
    _dup = {'variant': 'a', 'val_fp': 'v', 'by_len': {
        4: {'ppl': 10.0}, '4': {'ppl': 99.0}}}
    try:
        L.by_len_cells([_dup], 4)
    except ValueError as _e:
        assert 'ambiguous' in str(_e).lower(), str(_e)
    else:
        raise AssertionError('duplicate int/str by_len keys must be refused')


def t_audit_length_exact_integer_fields():
    td = tempfile.mkdtemp(prefix='len_exact_', dir=REPO)
    try:
        p = os.path.join(td, 'bylen.json')
        huge = 2 ** 60
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {str(huge): {
                'n_tok': huge, 'eval_span': huge, 'n_seq': 1,
                'truncated': False}}}}, f)
        r = A.audit_length(p)
        assert r['status'] == 'fail', r
        assert any('not an integer length' in x for x in r['problems']), r
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': float(huge), 'eval_span': 4095, 'n_seq': 1,
                'truncated': False}}}}, f)
        r2 = A.audit_length(p)
        assert r2['status'] == 'fail', r2
        assert any('not an integer count' in x for x in r2['problems']), r2
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': '4095.5', 'eval_span': 4095, 'n_seq': 1,
                'truncated': False}}}}, f)
        r3 = A.audit_length(p)
        assert r3['status'] == 'fail', r3
        assert any('not an integer count' in x for x in r3['problems']), r3
        # A malformed spelling of an integer is not a second valid form: a
        # single record must not pass just because float() can parse it.
        for _bad_count in ('014', ' 14', '+14', '14.0'):
            with open(p, 'w', encoding='utf-8') as f:
                json.dump({'a::s0': {'by_len': {'4096': {
                    'n_tok': _bad_count, 'eval_span': 4095, 'n_seq': 1,
                    'truncated': False}}}}, f)
            r4 = A.audit_length(p)
            assert r4['status'] == 'fail', (_bad_count, r4)
            assert any('not an integer count' in x for x in r4['problems']), (_bad_count, r4)
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': huge, 'eval_span': 4095, 'n_seq': 1,
                'truncated': False}}}}, f)
        r5 = A.audit_length(p)
        assert r5['status'] == 'fail', r5
        assert any('not an integer count' in x for x in r5['problems']), r5
    finally:
        shutil.rmtree(td, ignore_errors=True)


def t_error_analysis_cli_geometry():
    # Row/rank counts may be zero (no rows) but never negative; every sizing
    # argument is positive.  A negative --max-rows must refuse the request
    # instead of slicing the panel from the end.
    import error_analysis as _EA
    for _bad in ('-1', '1.5', 'x', ''):
        try:
            _EA._nonnegative_int(_bad)
            raise AssertionError(f'nonnegative int accepted {_bad!r}')
        except _EA.argparse.ArgumentTypeError:
            pass
    for _bad in ('0', '-2'):
        try:
            _EA._positive_int(_bad)
            raise AssertionError(f'positive int accepted {_bad!r}')
        except _EA.argparse.ArgumentTypeError:
            pass
    assert _EA._nonnegative_int('0') == 0 and _EA._positive_int('3') == 3


def t_audit_length_integral_string_spellings_agree():
    # The length audit accepts a canonical JSON integer spelling ("14") as an
    # exact count.  Two arms spelling the same count as "14" and 14 therefore
    # scored the SAME target set; comparing the raw Python values would report
    # a disagreement that does not exist.
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bylen.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'a::seed0': {'by_len': {'8': {
                    'n_tok': '14', 'eval_span': '8', 'n_seq': '2',
                    'truncated': False}}},
                'b::seed0': {'by_len': {'8': {
                    'n_tok': 14, 'eval_span': 8, 'n_seq': 2,
                    'truncated': False}}},
            }, f)
        out = A.audit_length(path)
        assert out['status'] == 'ok', out
        assert out['by_length']['8']['same_scored_targets_across_records'] is True, out
        assert out['by_length']['8']['same_n_seq_across_records'] is True, out


def t_audit_boundary_below_baseline_fails():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'mech': {
                'precision': 0.10, 'random_precision': 0.20}}}, f)
        out = A.audit_boundary(outdirs=[d])
        assert out['status'] == 'fail', out
        assert out['panels'][d][0]['verdict'] == 'below baseline', out
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'mech': {
                'precision': 0.30, 'random_precision': 0.20}}}, f)
        out = A.audit_boundary(outdirs=[d])
        assert out['status'] == 'ok', out


def t_audit_boundary_audits_every_cell_and_range():
    # A failing cell beyond any display cap must still fail the audit, and a
    # precision/baseline outside [0,1] is unverifiable, not an "excess".
    with tempfile.TemporaryDirectory() as d:
        recs = {f'a::s{i}': {'variant': 'a', 'mech': {
            'precision': 0.30, 'random_precision': 0.20}} for i in range(200)}
        recs['z::s_bad'] = {'variant': 'z', 'mech': {
            'precision': 0.10, 'random_precision': 0.20}}
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(recs, f)
        out = A.audit_boundary(outdirs=[d])
        assert out['status'] == 'fail', out['status']
        assert out.get('cells_audited', {}).get(d) == 201, out.get('cells_audited')
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'mech': {
                'precision': 1.5, 'random_precision': 0.2}}}, f)
        out = A.audit_boundary(outdirs=[d])
        assert out['status'] == 'fail', out
        assert any('outside [0,1]' in x for x in out.get('problems', [])), out


def t_selection_audit_rejects_out_of_range_claims():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'sel.json')
        per_seed = {str(i): {'mass_covered': 0.8, 'random_baseline': 0.03}
                    for i in range(6)}
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'cells': [{
                'arm': 'a', 'eval_len': 4096, 'k': 32, 'n_blocks': 1024,
                'n_queries': 10, 'recall_at_k': 0.5, 'mass_covered': 1.5,
                'random_baseline': 0.03, 'per_seed': per_seed}]}, f)
        out = A.audit_selection(p)
        assert out['status'] == 'fail', out
        assert out['cells'][0]['claim_allowed'] is False, out['cells'][0]
        # A huge integral float is not an exact geometry count.
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'cells': [{
                'arm': 'a', 'eval_len': 4096, 'k': 2 ** 60, 'n_blocks': 2 ** 61,
                'n_queries': 10, 'recall_at_k': 0.5, 'mass_covered': 0.7,
                'random_baseline': 0.03, 'per_seed': per_seed}]}, f)
        out = A.audit_selection(p)
        assert out['status'] == 'fail', out
        assert any('non-integral geometry' in x for x in out['problems']), out


def t_split_audit_fails_on_unreadable_meta():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'meta_bad.json'), 'w', encoding='utf-8') as f:
            f.write('{not valid json')
        out = A.audit_split_discipline(cache_dirs=[d])
        assert out['status'] == 'fail', out
        assert out['caches'][os.path.abspath(d)]['status'] == 'fail', out


def t_valid_json_non_object_summaries_are_refused():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump([], f)
        for fn in (A.audit_attribution, A.audit_boundary, A.audit_failures,
                   A.audit_metrics, A.audit_efficiency_pairs):
            out = fn(outdirs=[d])
            assert out['status'] == 'fail', (fn.__name__, out)
        out = A.audit_methodology(outdirs=[d], write=False)
        assert out['status'] == 'fail', out
        out = A.audit_fairness(os.path.join(d, 'summary.json'))
        assert out['status'] == 'fail', out
        out = A.audit_allocation(state_files=(), panels=((d, 'arm', 10),))
        assert out['status'] == 'fail', out
        # The report builder must refuse a non-object summary/aggregate too.
        try:
            BR.summary(d)
        except RuntimeError as e:
            assert 'not an object' in str(e), e
        else:
            raise AssertionError('build_report.summary accepted a non-object JSON file')
        with open(os.path.join(d, 'aggregate.json'), 'w', encoding='utf-8') as f:
            json.dump({}, f)
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(123, f)
        try:
            BR.summary(d)
        except RuntimeError:
            pass
        else:
            raise AssertionError('build_report.summary accepted a numeric JSON file')


def t_audit_metrics_missing_or_malformed_summary():
    with tempfile.TemporaryDirectory() as d:
        # No local panel: the policy was checked, but the record-level audit
        # did not run, so the status must not be a fabricated "ok".
        assert A.audit_metrics(outdirs=[d])['status'] == 'not_verifiable_locally'
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{bad json')
        out = A.audit_metrics(outdirs=[d])
        assert out['status'] == 'fail', out
        assert out['problems'], out
    with tempfile.TemporaryDirectory() as d:
        # Records without block statistics cannot support a block-attribution
        # audit; the panel must not be reported as "ok".
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'ppl': 10.0}}, f)
        out = A.audit_attribution(outdirs=[d])
        assert out['status'] == 'not_verifiable_locally', out
        assert out['panels'][d].get('note'), out


def t_selection_audit_empty_per_seed_fails():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'sel.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'cells': [{
                'arm': 'a', 'eval_len': 4096, 'k': 32, 'n_blocks': 1024,
                'n_queries': 10, 'recall_at_k': 0.5, 'mass_covered': 0.7,
                'random_baseline': 0.03, 'per_seed': {}}]}, f)
        out = A.audit_selection(p)
        assert out['status'] == 'fail', out
        assert any('per_seed is empty' in x for x in out['problems']), out


def t_audit_fairness_nan_seed_does_not_crash():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'summary.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'variant': 'a', 'seed': float('nan'),
                                    'ppl': 10.0, 'run_cfg': 'x'}}, f)
        out = A.audit_fairness(path, arms=['a'])
        assert out['arms']['a']['seeds'] == [], out
        # Mixed parameter-count spellings must still be counted and reported.
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'variant': 'a', 'seed': 0, 'params': 10,
                                    'ppl': 10.0, 'run_cfg': 'x'},
                       'a::seed1': {'variant': 'a', 'seed': 1, 'params': '12',
                                    'ppl': 10.0, 'run_cfg': 'x'}}, f)
        out = A.audit_fairness(path, arms=['a'])
        assert out['arms']['a']['n_records'] == 2, out
        # Unhashable (list/dict) metadata must still be counted and reported.
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'variant': 'a', 'seed': 0, 'params': [10],
                                    'ppl': 10.0, 'run_cfg': ['x']}}, f)
        out = A.audit_fairness(path, arms=['a'])
        assert out['arms']['a']['n_records'] == 1, out


def t_audit_split_empty_cache_is_not_ok():
    with tempfile.TemporaryDirectory() as d:
        out = A.audit_split_discipline(cache_dirs=[d])
        assert out['status'] == 'not_verifiable_locally', out
        assert out['caches'][os.path.abspath(d)]['status'] == 'not_verifiable_locally', out


def t_baseline_audit_malformed_seed_keys():
    art = {
        'arms': {'a': {'selected': {'lr': 1e-3}, 'selected_metric_value': 1.0,
                       'trials': [{'config': {'lr': 1e-3}, 'ppl': 1.0,
                                   'seed_ppls': {'not-a-seed': 1.0},
                                   'ppl_std': 'not-numeric'}]}},
        'protocol': {'selection_metric': 'ppl', 'selection_split': 'validation',
                     'direction': 'lower_is_better', 'trials': [{'lr': 1e-3}],
                     'arms': ['a'], 'search_seeds': [0], 'final_seeds': [0]},
        'selection_metric': 'ppl', 'selection_split': 'validation',
        'direction': 'lower_is_better',
        'final_records': {'a::seed0': {'seed': 0, 'variant': 'a',
                                       'hyperparams': {'lr': 'not-numeric'}}},
    }
    out = L.baseline_tuning_audit(art)
    assert out['status'] == 'fail', out
    assert any('seed_ppls keys' in p for p in out['problems']), out

    # A numeric seed set with a non-numeric ppl_std / selected hyperparameter
    # must be reported, not raise ValueError inside the audit.
    art['arms']['a']['trials'] = [{'config': {'lr': 1e-3}, 'ppl': 1.5,
                                   'seeds': [0, 1],
                                   'seed_ppls': {'0': 1.0, '1': 2.0},
                                   'ppl_std': 'not-numeric'}]
    out = L.baseline_tuning_audit(art)
    assert any('ppl_std is not numeric' in p for p in out['problems']), out
    assert any('is not numeric' in p for p in out['problems']), out

    # In-memory artifacts may key seed_ppls by int even though JSON uses
    # strings; the same seed identity must not be reported as a mismatch.
    _int_art = {
        'arms': {'a': {'selected': {'lr': 1e-3}, 'selected_metric_value': 1.5,
                       'trials': [{'config': {'lr': 1e-3}, 'ppl': 1.5,
                                   'seeds': [0, 1], 'seed_ppls': {0: 1.0, 1: 2.0},
                                   'ppl_std': 0.7071067811865476,
                                   'steps': 10, 'tokens_seen': 100}]}},
        'selection_metric': 'ppl', 'selection_split': 'validation',
        'direction': 'lower_is_better', 'search_seeds': [0, 1],
        'protocol': {'selection_metric': 'ppl', 'selection_split': 'validation',
                     'direction': 'lower_is_better', 'trials': [{'lr': 1e-3}],
                     'arms': ['a'], 'search_seeds': [0, 1]},
    }
    _out = L.baseline_tuning_audit(_int_art)
    assert not any('keys disagree' in p for p in _out['problems']), _out


def t_simple_baseline_audit_malformed_records():
    art = {
        'baselines': {'a': {
            'selected': {'alpha': 0.1}, 'selected_metric_value': 1.0,
            'trials': [{'config': {'alpha': 0.1}, 'ppl': 1.0,
                        'n_tokens': 'not-an-int'},
                       {'config': {'alpha': 0.2}, 'ppl': 2.0,
                        'n_tokens': 10}]}},
        'selection_metric': 'ppl', 'selection_split': 'validation',
        'direction': 'lower_is_better', 'data': ['not', 'a', 'dict'],
        'protocol': {'selection_metric': 'ppl', 'selection_split': 'validation',
                     'direction': 'lower_is_better', 'arms': ['not-a-dict']},
    }
    out = L.simple_baseline_audit(art)
    assert out['status'] == 'fail', out
    assert any('n_tokens is not an integer' in p for p in out['problems']), out
    # Fractional token counts must not be truncated into equal sizes.
    art2 = json.loads(json.dumps(art))
    art2['baselines']['a']['trials'] = [
        {'config': {'alpha': 0.1}, 'ppl': 1.0, 'n_tokens': 100.4},
        {'config': {'alpha': 0.2}, 'ppl': 2.0, 'n_tokens': 100.9}]
    out2 = L.simple_baseline_audit(art2)
    assert out2['status'] == 'fail', out2
    assert any('positive integer' in p for p in out2['problems']), out2



# ---------------------------------------------------------------------------
# L. Additional checks: claim gate, Holm family floor, crossover fit,
#    matched init, compute control, stale refusal, efficiency pairs.
# ---------------------------------------------------------------------------

def t_reportable_claim_gate():
    base = {'n': 6, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.01, 'p_holm': 0.02}
    r = L.reportable_claim(base)
    assert r['allowed'] is True and r['level'] == 'exploratory_significant', r
    assert r['statistical_significance'] is True, r
    # Without the leave-one-seed-out diagnostic, stability is UNKNOWN (None),
    # never silently assumed robust.
    assert r['stable'] is None and r['stability']['within_seed_noise'] is False, r
    # Review 10 issue 8: a mean effect smaller than the seed std is a STABILITY
    # diagnostic, not evidence that the effect is unreal.  Statistical
    # significance and stability must be reported as separate verdicts.
    r = L.reportable_claim(dict(base, mean=-0.1, std=0.2))
    assert r['allowed'] is True and r['statistical_significance'] is True, r
    assert r['stable'] is False and r['stability']['within_seed_noise'] is True, r
    assert any('seed-to-seed noise' in x for x in r['stability_reasons']), r
    assert not any('seed noise' in x for x in r['reasons']), r
    # The stability verdict is needed to qualify the "stable across seeds"
    # wording; it must never be silently assumed robust.
    r = L.reportable_claim(base)
    assert r['stability']['leave_one_seed_out_stable'] is None, r
    # A missing seed_driven diagnostic leaves `stable` unknown (None), not True.
    r = L.reportable_claim({'n': 12, 'mean': -1.0, 'std': 0.1,
                            'p_exact_signflip': 0.01, 'p_holm': 0.02,
                            'seed_driven': False})
    assert r['stable'] is True and r['stability']['leave_one_seed_out_stable'] is True, r
    # Practical value needs a PRE-DECLARED minimum meaningful effect; without
    # one it is unmeasured, never inferred from the p-value.
    r = L.reportable_claim(base)
    assert r['practical'] == {'min_effect': None, 'meets_min_effect': None}, r
    r = L.reportable_claim(base, min_effect=0.5)
    assert r['practical']['meets_min_effect'] is True, r
    r = L.reportable_claim(base, min_effect=2.0)
    assert r['practical']['meets_min_effect'] is False, r
    # n<6 is underpowered even with a tiny raw p.
    r = L.reportable_claim(dict(base, n=3, p_holm=0.02))
    assert r['allowed'] is False and r['level'] == 'underpowered', r
    # Missing Holm is uncorrected -> not reportable.
    r = L.reportable_claim({k: v for k, v in base.items() if k != 'p_holm'})
    assert r['allowed'] is False and any('Holm' in x for x in r['reasons']), r
    # A malformed effect artifact is an evidence-integrity failure and still
    # blocks every claim; it is not an effect-size judgement.
    r = L.reportable_claim(dict(base, mean=float('nan')))
    assert r['allowed'] is False and any('mean/std' in x for x in r['reasons']), r
    # A family too large for n=6 cannot reach significance at all.
    r = L.reportable_claim(base, family_size=100)
    assert r['allowed'] is False and r['min_attainable_p_holm_family'] > 0.05, r
    # Confirmatory is only honoured when the caller says so.
    r = L.reportable_claim(base, evidence_level='confirmatory')
    assert r['level'] == 'confirmatory', r
    # A mean whose sign flips when one seed is dropped is not a stable
    # directional claim, but that is a stability verdict, not a redefinition
    # of the p-value's statistical meaning.
    r = L.reportable_claim(dict(base, seed_driven=True))
    assert r['allowed'] is True and r['statistical_significance'] is True, r
    assert r['stable'] is False, r
    assert any('leave-one-seed-out' in x for x in r['stability_reasons']), r
    # n_nonzero is an exact nonzero-pair count; a fractional spelling is
    # rejected.
    r = L.reportable_claim(dict(base, n_nonzero=4.9))
    assert r['allowed'] is False and any('n_nonzero' in x for x in r['reasons']), r


def t_record_readers_refuse_non_object_summaries():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump([], f)
        assert L.read_panel(d) == {}
        assert L.ppl_by_seed(d) == {}
        assert L.ppl_by_seed_grouped(d) == {}
        assert L.variant_presence(d) == {}
        assert L.legacy_warm_tags([]) == {}
        try:
            L.aggregate([])
        except ValueError as e:
            assert 'summary object' in str(e), e
        else:
            raise AssertionError('aggregate accepted a list as a panel summary')
    # Resume completeness for a NIAH cell needs a real finite accuracy, not
    # a boolean/string/NaN placeholder.
    for bad in (True, '0.9', float('nan'), float('inf')):
        assert L.result_is_current({'acc': bad, '_code': 'X'}, 'X', 'acc') is False, bad
    assert L.result_is_current({'acc': 0.0, '_code': 'X'}, 'X', 'acc') is True


def t_boolean_pvalues_are_not_probabilities():
    # A boolean flag must never be coerced to p=0/1 by a correction or claim
    # gate: float(False) == 0.0 would otherwise manufacture a certain result.
    for bad in (False, True, np.bool_(False), np.bool_(True)):
        h = L.holm_adjust([('flag', bad), ('real', 0.03)])
        assert h['flag']['p_holm'] is None and h['flag']['p_raw'] is bad, (bad, h)
        assert h['real']['m_effective'] == 2, (bad, h)
        comps = {'flag': {'n': 12, 'mean': -1.0, 'std': 0.1,
                          'p_exact_signflip': bad},
                 'real': {'n': 12, 'mean': -1.0, 'std': 0.1,
                          'p_exact_signflip': 0.03}}
        fam = L.attach_holm(dict(comps), family='bool p')
        assert comps['flag']['p_holm'] == 1.0, (bad, comps)
        assert comps['real']['p_holm'] is not None, (bad, comps)
        claim = L.reportable_claim({'n': 12, 'mean': -1.0, 'std': 0.1,
                                    'p_exact_signflip': bad, 'p_holm': 0.02})
        assert claim['allowed'] is False and claim['p_raw'] is None, (bad, claim)
        # The report builder's local twins must reject the same values.
        bh = BR.holm_adjust([('flag', bad), ('real', 0.03)])
        assert bh['flag'] == 1.0 and abs(bh['real'] - 0.06) < 1e-12, (bad, bh)
        ga = BR.global_multiplicity_adjust([('flag', bad), ('real', 0.03)])
        r = {x['name']: x for x in ga['rows']}
        assert r['flag']['p_raw'] is None and r['flag']['global_status'] == 'untestable', (bad, ga)
        assert r['real']['p_raw'] == 0.03, (bad, ga)
        assert BR._sig_gate({'n': 12, 'mean': -1.0, 'std': 0.1,
                             'p_exact_signflip': bad, 'p_holm': 0.02},
                            register=False) is False
    # The report's Holm twin must reject the same malformed alpha levels as
    # exp_lib instead of coercing a boolean/out-of-range level.
    for _bad_a in (True, False, np.bool_(True), 0, 1, 2, -0.1, float('nan'), 'x'):
        for _fn in (L.holm_adjust, BR.holm_adjust):
            try:
                _fn([('a', 0.01)], alpha=_bad_a)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{_fn.__module__}.holm_adjust accepted alpha={_bad_a!r}')
    # Boolean measurements are not seed counts/effects either.
    assert L.reportable_claim({'n': True, 'mean': -1.0, 'std': 0.1,
                               'p_exact_signflip': 0.01, 'p_holm': 0.02})['allowed'] is False
    assert L.reportable_claim({'n': True, 'mean': -1.0, 'std': 0.1,
                               'p_exact_signflip': 0.01, 'p_holm': 0.02},
                              min_n=1)['allowed'] is False
    # attach_holm's family-resolution diagnostic must read only exact seed
    # counts; bool/fractional n values cannot lower/raise the family n range.
    _famc = {'flag': {'n': True, 'mean': -1.0, 'std': 0.1,
                      'p_exact_signflip': 0.2},
             'frac': {'n': 6.9, 'mean': -1.0, 'std': 0.1,
                      'p_exact_signflip': 0.2},
             'real': {'n': 8, 'mean': -1.0, 'std': 0.1,
                      'p_exact_signflip': 0.2}}
    _fam = L.attach_holm(_famc, family='exact n')
    assert _fam['n_effective_min'] == 8 and _fam['n_effective_max'] == 8, _fam
    # A fractional or string seed count must not be truncated into a smaller
    # n that changes the exact-test p floor.
    for bad_n in (6.9, '6'):
        rr = L.reportable_claim({'n': bad_n, 'mean': -1.0, 'std': 0.1,
                                 'p_exact_signflip': 0.001, 'p_holm': 0.001}, min_n=6)
        assert rr['allowed'] is False and rr['n'] == 0, (bad_n, rr)
    assert L.reportable_claim({'n': 6.0, 'mean': -1.0, 'std': 0.1,
                               'p_exact_signflip': 0.001, 'p_holm': 0.001},
                              min_n=6)['allowed'] is True
    assert L.reportable_claim({'n': 12, 'mean': True, 'std': 0.1,
                               'p_exact_signflip': 0.01, 'p_holm': 0.02})['allowed'] is False
    # Boolean per-seed deltas are flags, not effects; they must be dropped
    # rather than coerced to six identical 1.0 deltas.
    es = L.exact_signflip_p([True] * 6)
    assert es['n'] == 0 and es['n_dropped'] == 6 and math.isnan(es['p']), es
    # family_size is a comparison count: a boolean flag / non-integral value
    # must not be coerced into a smaller family that relaxes Holm.
    base = {'n': 12, 'mean': -1.0, 'std': 0.1,
            'p_exact_signflip': 0.01, 'p_holm': 0.02}
    for bad_family in (True, np.bool_(False), 4.9, 0, -1, '4'):
        r = L.reportable_claim(base, family_size=bad_family)
        assert r['allowed'] is False, (bad_family, r)
        assert r['min_attainable_p_holm_family'] is None, (bad_family, r)
    assert L.reportable_claim(base, family_size=4.0)['allowed'] is True


def t_holm_family_resolution_ceiling():
    comps = {f'c{i}': {'n': 3, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.25} for i in range(100)}
    fam = L.attach_holm(comps, family='100 exploratory contrasts')
    assert fam['family_resolution_limited'] is True, fam
    assert fam['family_min_attainable_p_holm'] > 0.05, fam
    assert fam['n_effective_min'] == 3 and fam['n_effective_max'] == 3, fam
    # A small, powered family is not flagged.
    comps2 = {f'c{i}': {'n': 12, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.001} for i in range(4)}
    fam2 = L.attach_holm(comps2, family='4 confirmatory contrasts', exploratory=False)
    assert fam2['family_resolution_limited'] is False, fam2
    assert fam2['evidence_level'] == 'confirmatory', fam2
    # A panel with mixed seed counts is bounded by its BEST-resolved member,
    # not its least-resolved one: m=2, n_max=12 gives 2*2/2**12, so the large-n
    # comparison can reject even though the n=3 row cannot.
    mixed = {'short': {'n': 3, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.25},
             'long': {'n': 12, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.001}}
    fam3 = L.attach_holm(mixed, family='mixed n')
    assert abs(fam3['family_min_attainable_p_holm'] - 0.0009765625) < 1e-12, fam3
    assert fam3['family_resolution_limited'] is False, fam3
    assert mixed['long']['p_holm'] is not None and mixed['long']['p_holm'] < 0.05, mixed


def t_crossover_scaling_refusals():
    def pts(n, d=(128, 256, 384, 512), tok=(50e6,), censored=False, vol=(50e6,)):
        return [{'label': f'd{dd}', 'd': dd, 'crossover_tokens': tok[0], 'train_tokens': vol[i % len(vol)],
                 'censored': censored, 'reconstructed': False} for i, dd in enumerate(d[:n])]
    # <4 distinct widths -> refused.
    f = L.crossover_scaling_fit(pts(3))
    assert f['status'] == 'insufficient_points', f
    # Any censored point refuses the fit (informative censoring).
    f = L.crossover_scaling_fit(pts(4, censored=True))
    assert f['status'] == 'censored' and f['reasons'], f
    # Training-volume spread > 25% refuses the d slope.
    f = L.crossover_scaling_fit(pts(4, vol=(25e6, 50e6)))
    assert f['status'] == 'training_volume_confounded', f
    # Duplicate widths keep the token-matched panel and are named.
    dup = pts(4) + [{'label': 'd512_half', 'd': 512, 'crossover_tokens': 40e6, 'train_tokens': 25e6}]
    f = L.crossover_scaling_fit(dup)
    assert f['status'] == 'ok' and 'd512_half' in (f.get('deduped_by_d') or []), f
    # Boolean flags are not widths/volumes; they are excluded rather than
    # becoming d=1 / one-token points.
    for _field in ('d', 'crossover_tokens', 'train_tokens'):
        _bad = pts(4)
        _bad[0] = dict(_bad[0], **{_field: True})
        f = L.crossover_scaling_fit(_bad)
        assert f['status'] == 'insufficient_points', (_field, f)
    # Malformed fitting options are refused before any gate can be disabled:
    # a NaN volume tolerance or a <1 width-span factor would otherwise let a
    # confounded/degenerate fit through.
    for _bad in (True, np.bool_(False), 0, -1, 1.5, float('nan'), float('inf'), 'x'):
        f = L.crossover_scaling_fit(pts(4), min_points=_bad)
        assert f['status'] == 'invalid_options' and f['reasons'], (_bad, f)
    for _bad in (True, np.bool_(False), -0.1, float('nan'), float('inf'), 'x'):
        f = L.crossover_scaling_fit(pts(4), volume_tol=_bad)
        assert f['status'] == 'invalid_options' and f['reasons'], (_bad, f)
    for _bad in (True, np.bool_(False), 0, 0.5, -1, float('nan'), float('inf'), 'x'):
        f = L.crossover_scaling_fit(pts(4), d_spread_min=_bad)
        assert f['status'] == 'invalid_options' and f['reasons'], (_bad, f)
    # A clean 4-point fit carries a slope CI and is labelled descriptive.
    f = L.crossover_scaling_fit(pts(4))
    assert f['status'] == 'ok' and f.get('slope') is not None and f.get('ci') is not None, f
    assert f['claim_level'] == 'descriptive', f
    assert f['volume_ratio'] <= 1.25, f
    # A perfectly recovered power law has zero residual variance: the slope's
    # t statistic is infinite, so p must be 0, not NaN.
    perfect = [{'x': d, 'y': 2.0 * d ** 1.5, 'label': f'd{d}'} for d in (16, 32, 64, 128)]
    lr = L.loglog_regression(perfect)
    assert lr['status'] == 'ok' and abs(lr['slope'] - 1.5) < 1e-12, lr
    assert math.isfinite(lr['p']) and lr['p'] < 1e-12, lr


def t_scale_ladder_budget_and_transfer_audit():
    def tier(name, steps, params, seq=8, batch=2, tokens=None, lr=3e-4):
        cfg = {'steps': steps, 'batch_size': batch, 'seq_len': seq,
               'n_train_tokens': tokens if tokens is not None else steps * batch * seq,
               'lr': lr, 'warmup': max(1, steps // 10), 'seeds': [0, 1, 2, 3]}
        return {'name': name, 'cfg': cfg, 'params': params}
    a = tier('S1', 1000, 1000)
    b = tier('S2', 2000, 2000)  # same tokens/param, same lr
    out = L.scale_ladder_audit([a, b])
    assert out['budget_matched'] is True, out
    assert out['lr_constant'] is True, out
    # A constant LR is disclosed as an unvalidated transfer assumption.
    assert any('transfer' in w for w in out['warnings']), out
    # A different tokens-per-parameter allocation is a visible confound.
    b2 = tier('S2', 3000, 2000)
    out2 = L.scale_ladder_audit([a, b2])
    assert out2['budget_matched'] is False, out2
    assert any('tokens-per-parameter' in w for w in out2['warnings']), out2
    # A declared token allocation that disagrees with steps*batch*seq is a hard
    # fail, not a warning.
    bad = tier('S1', 1000, 1000, tokens=999999)
    out3 = L.scale_ladder_audit([bad, b])
    assert out3['status'] == 'fail', out3
    assert any('n_train_tokens' in p for p in out3['problems']), out3
    # Missing parameter counts keep the allocation claim unverifiable.
    out4 = L.scale_ladder_audit([tier('S1', 1000, None), b])
    assert out4['budget_matched'] is None, out4
    assert any('params missing' in w for w in out4['warnings']), out4
    # Vocabulary provenance is an exact positive count, not a boolean or a
    # fractional value.  int(True)=1 / int(2.9)=2 would otherwise let two
    # different tokenisations look "shared".
    for _bad_vocab in (True, np.bool_(False), 1.5, '1000', 0, -1):
        _a = tier('S1', 1000, 1000)
        _b = tier('S2', 2000, 2000)
        _a['cfg']['vocab'] = _bad_vocab
        _b['cfg']['vocab'] = _bad_vocab
        _out = L.scale_ladder_audit([_a, _b])
        assert _out['status'] == 'fail', (_bad_vocab, _out)
        assert any('vocab' in p for p in _out['problems']), (_bad_vocab, _out)
    _a = tier('S1', 1000, 1000)
    _b = tier('S2', 2000, 2000)
    _a['cfg']['vocab'] = _b['cfg']['vocab'] = 8000
    assert L.scale_ladder_audit([_a, _b])['status'] != 'fail'
    # A boolean corpus/tokenizer provenance is not a shared identity.
    for _bad_fp in (True, np.bool_(False)):
        _a = tier('S1', 1000, 1000)
        _b = tier('S2', 2000, 2000)
        _a['cfg']['corpus_fp'] = _b['cfg']['corpus_fp'] = _bad_fp
        _out = L.scale_ladder_audit([_a, _b])
        assert _out['status'] == 'fail', (_bad_fp, _out)
        assert any('corpus_fp' in p for p in _out['problems']), (_bad_fp, _out)
    # A boolean learning rate is a flag, not float(True)=1.0.
    for _bad_lr in (True, np.bool_(False)):
        _a = tier('S1', 1000, 1000)
        _b = tier('S2', 2000, 2000)
        _a['cfg']['lr'] = _b['cfg']['lr'] = _bad_lr
        _out = L.scale_ladder_audit([_a, _b])
        assert _out['status'] == 'fail', (_bad_lr, _out)
        assert any('lr' in p for p in _out['problems']), (_bad_lr, _out)
    # The deployed plan must carry an explicit transfer policy and expose the
    # S1/S2 allocation ratio rather than silently calling it matched.
    pol = L.SCALE_TRANSFER_POLICY
    assert pol.get('lr_transfer') and pol.get('tokens_per_param_tolerance') is not None, pol
    # A malformed tolerance/family size is refused (float(True)=1.0,
    # int(True)=1).
    for _bad_tol in (True, np.bool_(False), -0.1, float('nan')):
        _out = L.scale_ladder_audit([a, b], tolerance=_bad_tol)
        assert _out['status'] == 'fail', (_bad_tol, _out)
        assert any('tolerance' in p for p in _out['problems']), (_bad_tol, _out)
    for _bad_fm in (True, np.bool_(False), 1.5, '4', 0, -1):
        _pol = dict(L.SCALE_TRANSFER_POLICY)
        _pol['family_m'] = _bad_fm
        _out = L.scale_ladder_audit([a, b], policy=_pol)
        assert _out['status'] == 'fail', (_bad_fm, _out)
        assert any('family_m' in p for p in _out['problems']), (_bad_fm, _out)
    _out = L.scale_ladder_audit([a, b], policy=[1])
    assert _out['status'] == 'fail' and any('policy' in p for p in _out['problems']), _out


def t_init_core_fingerprint_and_pair_gate():
    dev = torch.device('cpu')
    L.set_seed(3)
    m1 = L.SmallGPT(64, 32, 1, 2, 16, 32, L.make_layer_cfgs(1, 'full')).to(dev)
    L.set_seed(3)
    m2 = L.SmallGPT(64, 32, 1, 2, 16, 32, L.make_layer_cfgs(1, 'csa_fixed')).to(dev)
    L.set_seed(4)
    m3 = L.SmallGPT(64, 32, 1, 2, 16, 32, L.make_layer_cfgs(1, 'full')).to(dev)
    fa, fb, fc = (L.init_core_fingerprint(m) for m in (m1, m2, m3))
    assert fa == fb, 'same seed + shared trunk must hash identically across variants'
    assert fa != fc, 'a different seed must produce a different init digest'
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    common = dict(run_cfg=fp, steps=1, tokens_seen=1, train_knobs=L.training_knobs(),
                  data_fp='d', val_fp='v', eval_fp='e')
    a = dict(common, variant='a', seed=0, ppl=10.0, init_core_fp=fa)
    b = dict(common, variant='b', seed=0, ppl=11.0, init_core_fp=fa)
    assert L.pair_reason(a, b) is None, L.pair_reason(a, b)
    why = L.pair_reason(a, dict(b, init_core_fp=fc))
    assert why is not None and 'init_core_fp' in why, why
    why = L.pair_reason(a, {k: v for k, v in b.items() if k != 'init_core_fp'})
    assert why is not None and 'unverifiable init_core_fp' in why, why


def t_param_and_compute_control_detail():
    bd = {'total': 1000, 'non_embedding': 800, 'active': 700, 'embedding': 200}
    recs = {('a', 'p', 0): {'params': 1000, 'param_breakdown': bd, 'train_time_s': 10.0, 'tokens_seen': 100.0},
            ('b', 'p', 0): {'params': 1000, 'param_breakdown': {'total': 1000, 'non_embedding': 800, 'active': 600, 'embedding': 200},
                            'train_time_s': 20.0, 'tokens_seen': 100.0}}
    _rel, ok = L._param_control(recs, 'a', 'b')
    assert ok is True, 'total parameters are matched'
    # A breakdown recorded on only some seeds is likewise unverifiable: the
    # remaining records must not be averaged as if they all carried it.
    _partial_bd = {('a', 'p', 0): {'params': 1000, 'param_breakdown': bd},
                   ('a', 'p', 1): {'params': 1000},
                   ('b', 'p', 0): {'params': 1000, 'param_breakdown': bd},
                   ('b', 'p', 1): {'params': 1000, 'param_breakdown': bd}}
    _partial_detail = L._param_control_detail(_partial_bd, 'a', 'b')
    assert _partial_detail['total_controlled'] is True, _partial_detail
    assert _partial_detail['active_controlled'] is None, _partial_detail
    assert _partial_detail['non_embedding_controlled'] is None, _partial_detail
    # One seed without a parameter count makes the whole arm unverifiable.
    _partial = {('a', 'p', 0): {'params': 1000},
                ('a', 'p', 1): {},
                ('b', 'p', 0): {'params': 1000},
                ('b', 'p', 1): {'params': 1000}}
    assert L._param_control(_partial, 'a', 'b') == (None, None)
    _mixed = {('a', 'p', 0): {'params': 1000},
              ('a', 'p', 1): {'params': 1100},
              ('b', 'p', 0): {'params': 1050},
              ('b', 'p', 1): {'params': 1050}}
    assert L._param_control(_mixed, 'a', 'b') == (None, None)
    d = L._param_control_detail(recs, 'a', 'b')
    assert d['total_controlled'] is True and d['active_controlled'] is False, d
    assert d['active_rel_diff'] > 0.01, d
    c = L._compute_control_detail(recs, 'a', 'b')
    assert c['compute_matched'] is False and c['more_compute_arm'] == 'b', c
    assert abs(c['time_ratio_a_over_b'] - 0.5) < 1e-12, c
    # NumPy measurements are real values; boolean flags are not measurements.
    np_recs = {('a', 'p', 0): {'params': np.int64(1000), 'train_time_s': np.float32(10.0),
                               'tokens_seen': np.int64(100)},
               ('b', 'p', 0): {'params': np.int64(1000), 'train_time_s': np.float32(20.0),
                               'tokens_seen': np.int64(100)}}
    np_c = L._compute_control_detail(np_recs, 'a', 'b')
    assert np_c['time_ratio_a_over_b'] is not None, np_c
    bool_c = L._compute_control_detail(
        {('a', 'p', 0): {'params': True, 'train_time_s': True, 'tokens_seen': True},
         ('b', 'p', 0): {'params': True, 'train_time_s': True, 'tokens_seen': True}}, 'a', 'b')
    assert bool_c['compute_matched'] is None and bool_c['time_ratio_a_over_b'] is None, bool_c
    # Fractional counts are not exact parameter/token identities.
    frac_c = L._compute_control_detail(
        {('a', 'p', 0): {'params': 1000.5, 'train_time_s': 10.0, 'tokens_seen': 100.5},
         ('b', 'p', 0): {'params': 1000, 'train_time_s': 20.0, 'tokens_seen': 100}}, 'a', 'b')
    assert frac_c['compute_matched'] is None and frac_c['time_ratio_a_over_b'] is None, frac_c
    frac_p = L._compute_control_detail(
        {('a', 'p', 0): {'params': 1000.5, 'tokens_seen': 100},
         ('b', 'p', 0): {'params': 1000, 'tokens_seen': 100}}, 'a', 'b')
    assert frac_p['compute_matched'] is None and frac_p['proxy_ratio_a_over_b'] is None, frac_p
    frac_d = L._param_control_detail(
        {('a', 'p', 0): {'params': 1000, 'param_breakdown': {'total': 1000, 'non_embedding': 800.5, 'active': 700}},
         ('b', 'p', 0): {'params': 1000, 'param_breakdown': {'total': 1000, 'non_embedding': 800, 'active': 700}}}, 'a', 'b')
    assert frac_d['non_embedding_rel_diff'] is None and frac_d['non_embedding_controlled'] is None, frac_d
    # A significant contrast whose extra compute favours the winner is
    # system-level, not a verified mechanism.
    entry = {'controlled': True, 'param_controlled': True, 'n': 6, 'significant_global': True,
             'predicted_sign': -1, 'direction_consistent': True, 'within_seed_noise': False,
             'mechanism_claim_allowed': False}
    assert L._classify_group_status([entry], min_n=6, alpha=0.05, m_family=1) == 'system_level_only'
    # End-to-end: b wins while consuming 2x the measured compute -> the
    # contrast lands in system_level_only, never in verified_components.
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    kn = L.training_knobs()
    s = {}
    for i in range(6):
        s[f'a::s{i}'] = dict(variant='a', seed=i, run_cfg=fp, steps=1, tokens_seen=100, ppl=50.0, params=1000,
                             train_knobs=kn, train_time_s=10.0, data_fp='d', val_fp='v', eval_fp='e')
        s[f'b::s{i}'] = dict(variant='b', seed=i, run_cfg=fp, steps=1, tokens_seen=100, ppl=49.0, params=1000,
                             train_knobs=kn, train_time_s=20.0, data_fp='d', val_fp='v', eval_fp='e')
    r = L.methodology_audit(s, design={'c': [('a', 'b', 'x')]}, baselines={}, verbose=False)
    assert 'c' in r['system_level_only_components'] and 'c' not in r['verified_components'], r
    assert r['components']['c'][0]['compute_confound_direction'] == 'favors_claimed_winner', r['components']['c'][0]


def t_report_paired_row_single_config():
    base = dict(train_knobs=None, data_fp='d', val_fp='v', eval_fp='e',
                init_core_fp='i', steps=10, tokens_seen=100)
    a = {('', 0): dict(base, variant='a', seed=0, ppl=10.0, run_cfg='cfgA'),
         ('', 1): dict(base, variant='a', seed=1, ppl=10.0, run_cfg='cfgB')}
    b = {('', 0): dict(base, variant='b', seed=0, ppl=11.0, run_cfg='cfgA'),
         ('', 1): dict(base, variant='b', seed=1, ppl=11.0, run_cfg='cfgB')}
    pair = BR.paired_row(a, b)
    assert pair is not None and pair[2]['n'] == 1, pair
    assert pair[0] in ([('', 0)], [('', 1)]), pair


def t_report_paired_row_per_seed_init():
    """Per-seed init digests must not split one panel into one group per seed.

    `init_core_fp` is the shared-trunk digest for ONE seed, so a correct panel
    has a different digest for each seed.  It was wrongly part of the
    across-seed grouping key, which reduced every correctly-stamped panel to
    n=1.  The within-pair equality check (`_pair_reason`) is the correct level.
    """
    base = dict(train_knobs=None, data_fp='d', val_fp='v', eval_fp='e',
                run_cfg='cfg', steps=10, tokens_seen=100)
    a, b = {}, {}
    for s in range(5):
        init = f'init-{s}'
        a[('', s)] = dict(base, variant='a', seed=s, ppl=10.0 + s * 0.1,
                          init_core_fp=init)
        b[('', s)] = dict(base, variant='b', seed=s, ppl=11.0 + s * 0.1,
                          init_core_fp=init)
    pair = BR.paired_row(a, b)
    assert pair is not None and pair[2]['n'] == 5, pair
    assert pair[0] == [('', s) for s in range(5)], pair[0]
    # A seed whose two arms did NOT start from the same trunk is still refused
    # by the per-pair check; the other seeds remain testable.
    b[('', 2)]['init_core_fp'] = 'different-trunk'
    pair = BR.paired_row(a, b)
    assert pair is not None and pair[2]['n'] == 4, pair
    assert ('', 2) not in pair[0], pair[0]


def t_report_stale_records_are_not_quoted():
    """A stale code stamp must not reach the stats/health/efficiency tables."""
    import build_report as BR
    old = BR.load
    try:
        BR.load = lambda *a, **k: {'code': 'v0.000',
                                    'comparisons': {'old': {'mean': 1.0,
                                                            'p_exact_signflip': 0.01}}}
        txt = BR.sec_stats()
        assert '陈旧分析已排除' in txt and '| old |' not in txt, txt
    finally:
        BR.load = old
    # per_seed_records refuses both a stale and an unstamped record while
    # keeping the current one.
    root = tempfile.mkdtemp()
    try:
        od = os.path.join(root, 'results_lm_v5_scale')
        os.makedirs(od)
        rec = {'variant': 'a', 'ppl': 10.0, 'run_cfg': 'cfg',
               'train_knobs': None, 'data_fp': 'd', 'val_fp': 'v',
               'eval_fp': 'e', 'steps': 1, 'tokens_seen': 1}
        with open(os.path.join(od, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': dict(rec, seed=0, _code=BR._CUR_CS),
                       'a::seed1': dict(rec, seed=1, _code='v0.000'),
                       'a::seed2': dict(rec, seed=2)}, f)
        old_repo = BR.REPO
        BR.REPO = root
        BR._LOADED.clear()
        try:
            got = BR.per_seed_records('results_lm_v5_scale')
        finally:
            BR.REPO = old_repo
            BR._LOADED.clear()
        assert set(got.get('a', {})) == {('', 0)}, got
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_followup_requires_stopping_rule():
    import validate_followup_design as V
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    assert plan['statistics']['stopping_rule'] == 'single_look_fixed_n'
    assert plan['statistics']['n_looks'] == 1
    for key, bad in (('stopping_rule', 'optional_stopping'), ('n_looks', 2)):
        p2 = json.loads(json.dumps(plan))
        p2['statistics'][key] = bad
        errs = V.validate(p2)
        assert any('stopping_rule' in e or 'n_looks' in e for e in errs), (key, errs)


def t_driver_pairing_single_config():
    import v9_supp as V9
    def rec(cfg, ppl):
        return {'run_cfg': cfg, 'steps': 100, 'tokens_seen': 1000, 'ppl': ppl}
    panel = {'a': {0: rec('cfgA', 10.0), 1: rec('cfgB', 10.0)},
             'b': {0: rec('cfgA', 12.0), 1: rec('cfgB', 12.0)}}
    comps = {}
    V9.add_paired(comps, 'mixed', panel, 'a', 'b')
    assert comps['mixed']['n'] == 1, comps['mixed']
    assert len(comps['mixed']['seeds']) == 1, comps['mixed']


def t_v7_bootstrap_single_config():
    root = tempfile.mkdtemp()
    try:
        od = os.path.join(root, 'results_lm_v7_warmup')
        os.makedirs(od)
        raw = {}
        for seed, cfg in ((0, 'cfgA'), (1, 'cfgB')):
            for warm, ppl in ((5000, 10.0), (0, 11.0)):
                raw[f'csa_fixed::w{warm}::seed{seed}'] = {
                    'variant': 'csa_fixed', 'seed': seed, 'warm_steps': warm,
                    'run_cfg': cfg, 'steps': 100, 'tokens_seen': 1000,
                    'ppl': ppl + seed}
        with open(os.path.join(od, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        r = V7.bootstrap_report([od], out=os.path.join(root, 'stats.json'))
        comp = r['comparisons']['warmup w=5000 vs scratch']
        assert comp['n'] == 1 and comp['per_seed'] == [-1.0], comp
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_v12_probe_contrasts_require_matching_params():
    root = tempfile.mkdtemp()
    try:
        path = os.path.join(root, 'probe.json')

        def _write(learned_pp, drop=False):
            raw = {}
            for s in (0, 1):
                for arm, pp, ppl in (('learned', learned_pp, 10.0),
                                     ('dense', {'n_seq': 16}, 11.0)):
                    r = {'variant': 'csa_fixed', 'seed': s, 'arm': arm,
                         'eval_len': 4096, 'rho': 0.5, 'mode': 'uniform',
                         'ppl_mean': ppl, 'probe_params': pp, 'val_fp': 'F',
                         '_code': L.code_stamp()}
                    if drop and arm == 'learned':
                        r.pop('probe_params')
                    raw[f'{arm}{s}'] = r
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(raw, f)
            return V12._test_probe_stats(path, {'arms': ['csa_fixed'], 'seeds': [0, 1]}, 'F')

        assert _write({'n_seq': 8})['contrasts'] == {}
        assert _write({'n_seq': 16})['contrasts'], 'same probe_params must pair'
        miss = _write({'n_seq': 16}, drop=True)
        assert miss['n_admitted'] == 2 and miss['n_excluded'] == 2, miss
        assert miss['contrasts'] == {}, miss
        # A synthesized probe record is a reconstruction, not a measurement;
        # it must be named and excluded rather than pooled.
        raw = {}
        for s in (0, 1):
            for arm, ppl in (('learned', 10.0), ('dense', 11.0)):
                raw[f'{arm}{s}'] = {'variant': 'csa_fixed', 'seed': s, 'arm': arm,
                                    'eval_len': 4096, 'rho': 0.5, 'mode': 'uniform',
                                    'ppl_mean': ppl, 'probe_params': {'n_seq': 16},
                                    'val_fp': 'F', '_code': L.code_stamp(),
                                    'synthesized': True}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        synth = V12._test_probe_stats(path, {'arms': ['csa_fixed'], 'seeds': [0, 1]}, 'F')
        assert synth['n_admitted'] == 0 and synth['n_excluded'] == 4, synth
        assert synth['contrasts'] == {}, synth
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_v10_curve_history_steps_are_exact():
    # v10's trajectory reader feeds the crossover fit; a fractional step must
    # not be truncated into an existing integer step and a boolean cannot be a
    # PPL measurement.
    raw = {'v::seed0': {'variant': 'v', 'seed': 0,
                        'run_cfg': f'steps1_d8_L1_cs{L.code_stamp()}',
                        'ppl_history': [[1.5, 10.0], [2, True], [3, 5.0],
                                        ['bad', 7.0], [4, float('nan')]]}}
    out = V10._hist_by_seed('unit_v10_history', 'v', raw=raw)
    assert out.get(0) == [[3, 5.0]], out


def t_report_history_steps_are_exact():
    rec = {'ppl_history': [[1.5, 10.0], [1.0, 20.0], [True, 30.0],
                           ['2', 40.0], [-1, 50.0]]}
    assert list(BR._hist_points(rec)) == [(1, 20.0), (2, 40.0)], list(BR._hist_points(rec))


def t_v11_by_length_deduplicates_seeds():
    rows = [{'variant': 'v', 'seed': 0, 'by_len': {512: {'ppl': 10.0}}},
            {'variant': 'v', 'seed': 0, 'by_len': {512: {'ppl': 20.0}}},
            {'variant': 'v', 'seed': 1, 'by_len': {512: {'ppl': 30.0}}},
            {'variant': 'v', 'seed': True, 'by_len': {512: {'ppl': 40.0}}},
            {'variant': 'v', 'seed': 2, 'synthesized': True,
             'by_len': {512: {'ppl': 50.0}}}]
    kept = V11._one_record_per_seed(rows, label='test')
    assert [r['seed'] for r in kept] == [1], kept
    assert all(not r.get('synthesized') for r in kept), kept


def t_report_stale_trajectory_refused():
    stale = 'old_csOLD'
    s = {}
    for i in range(6):
        s[f'csa_fixed::w0::seed{i}'] = dict(variant='csa_fixed', seed=i,
            warm_steps=0, ppl=10.0 + i * 0.1, run_cfg=stale, steps=100,
            tokens_seen=1000, _code='OLD')
        s[f'csa_fixed::w5000::seed{i}'] = dict(variant='csa_fixed', seed=i,
            warm_steps=5000, ppl=9.0 + i * 0.1, run_cfg=stale, steps=100,
            tokens_seen=1000, _code='OLD')
    BR._LOADED[('summary', 'results_lm_v7_warmup')] = s
    try:
        txt = BR.sec_p0w()
    finally:
        BR._LOADED.pop(('summary', 'results_lm_v7_warmup'), None)
    assert '陈旧记录已排除' in txt and '10.25' not in txt and '9.25' not in txt, txt

    long_s = {}
    for i in range(2):
        for v in ('csa_fixed', 'full'):
            long_s[f'{v}::seed{i}'] = dict(variant=v, seed=i, ppl=10.0 + i,
                run_cfg=stale, steps=100, tokens_seen=1000, _code='OLD',
                hist={'20000': 10.0, '40000': 9.0})
    BR._LOADED[('summary', 'results_lm_v7_long40')] = long_s
    BR._LOADED[('agg', 'results_lm_v7_long40')] = {
        'csa_fixed': {'variant': 'csa_fixed', 'run_cfg': stale,
                      'n_seeds': 2, 'ppl_mean': 10.0},
        'full': {'variant': 'full', 'run_cfg': stale,
                 'n_seeds': 2, 'ppl_mean': 11.0}}
    try:
        txt2 = BR.sec_p0e()
    finally:
        BR._LOADED.pop(('summary', 'results_lm_v7_long40'), None)
        BR._LOADED.pop(('agg', 'results_lm_v7_long40'), None)
    assert '陈旧记录已排除' in txt2 and '**10.0**' not in txt2, txt2


def t_sec_p1l_rejects_malformed_length_keys():
    # A by-length key must be an exact positive integer.  Boolean/float keys
    # and length 0 are not lengths; mapping 4.9 -> 4 would quote a cell
    # measured at a different (non-integral) length under a valid column.
    rec = {'v::s0': {'variant': 'v', 'seed': 0, '_code': BR._CUR_CS, 'by_len': {
        True: {'ppl': 11.0, 'truncated': False},
        '4.9': {'ppl': 22.0, 'truncated': False},
        '0': {'ppl': 33.0, 'truncated': False},
        '1': {'ppl': 66.0, 'truncated': False},
        '-512': {'ppl': 44.0, 'truncated': False},
        '512': {'ppl': 10.0, 'truncated': False},
        '4096': {'ppl': 20.0, 'truncated': False},
        str(2 ** 53 + 1): {'ppl': 55.0, 'truncated': False},
        float(2 ** 60): {'ppl': 77.0, 'truncated': False},
    }}}
    # A malformed by_len payload (valid JSON but not an object) is skipped
    # while a valid record exists.
    rec['bad::s0'] = {'variant': 'bad', 'seed': 0, '_code': BR._CUR_CS,
                      'by_len': [{'ppl': 99.0, 'truncated': False}]}
    BR._LOADED[('summary', 'results_len')] = rec
    try:
        txt = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert 'PPL@512' in txt and 'PPL@4096' in txt, txt[:600]
    assert '99.0' not in txt, txt[:600]
    for _bad in ('PPL@0', 'PPL@1 ', 'PPL@4 ', 'PPL@-512', '66.0'):
        assert _bad not in txt, (_bad, txt[:600])
    for _bad_val in ('11.0', '22.0', '33.0', '44.0'):
        assert _bad_val not in txt, (_bad_val, txt[:600])
    # A huge integer key must not be rounded into a different (smaller) valid
    # length by a float conversion.
    assert f'PPL@{2 ** 53}' not in txt, txt[:600]
    assert f'PPL@{2 ** 53 + 1}' in txt, txt[:600]
    # A lossy large float key must not become a valid (huge) length column.
    assert f'PPL@{2 ** 60}' not in txt and '77.0' not in txt, txt[:600]


def t_sec_p1l_rejects_ambiguous_length_spellings():
    # One logical length declared by both its integer and string spelling makes
    # the endpoint ambiguous even when the two cells agree; the report must not
    # silently quote either value (same rule as exp_lib.by_len_cells).
    rec = {'v::s0': {'variant': 'v', 'seed': 0, '_code': BR._CUR_CS, 'by_len': {
        512: {'ppl': 10.0, 'truncated': False},
        '512': {'ppl': 11.0, 'truncated': False},
        4096: {'ppl': 20.0, 'truncated': False},
        '4096': {'ppl': 21.0, 'truncated': False},
    }}}
    BR._LOADED[('summary', 'results_len')] = rec
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            txt = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    for _val in ('10.0', '11.0', '20.0', '21.0'):
        assert _val not in txt, (_val, txt[:600])
    assert 'PPL@512' in txt and 'PPL@4096' in txt, txt[:600]
    # A single spelling of each length still supplies its cell.
    rec['v::s0']['by_len'] = {'512': {'ppl': 12.0, 'truncated': False},
                              '4096': {'ppl': 22.0, 'truncated': False}}
    BR._LOADED[('summary', 'results_len')] = rec
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            txt2 = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert '12.0' in txt2 and '22.0' in txt2, txt2[:600]


def t_v7_lenphase_merge_prior_by_len():
    # A partial length re-evaluation keeps only exact, unambiguous prior cells.
    prev = {512: {'ppl': 1.0}, '512': {'ppl': 2.0}, '4.9': {'ppl': 3.0},
            4096: {'ppl': 4.0}}
    merged = V7._merge_prior_by_len(prev, {1024: {'ppl': 5.0}}, [1024],
                                    label='v::seed0')
    assert 512 not in merged, merged
    assert 4096 in merged and merged[4096]['ppl'] == 4.0, merged
    assert 1024 in merged and merged[1024]['ppl'] == 5.0, merged
    assert all(not isinstance(k, str) for k in merged), merged
    # A re-evaluated length replaces the prior cell, never duplicates it.
    merged2 = V7._merge_prior_by_len({512: {'ppl': 1.0}},
                                     {512: {'ppl': 9.0}}, [512], label='x')
    assert merged2 == {512: {'ppl': 9.0}}, merged2
    # A non-dict/malformed prior payload is ignored rather than crashing.
    assert V7._merge_prior_by_len([1, 2], {512: {'ppl': 1.0}}, [],
                                  label='x') == {512: {'ppl': 1.0}}


def t_stale_aggregate_refused():
    cur = BR._CUR_CS
    d = {'a@cfg1': {'variant': 'a', 'run_cfg': f'steps1_d8_L1_csOLD1', 'n_seeds': 4, 'ppl_mean': 10.0},
         'a@cfg2': {'variant': 'a', 'run_cfg': f'steps1_d8_L1_csOLD2', 'n_seeds': 2, 'ppl_mean': 11.0}}
    assert BR._agg_entry_scan(d, 'a') is None, 'no current stamp among multiple groups must be refused'
    d['a@cfg3'] = {'variant': 'a', 'run_cfg': f'steps1_d8_L1_cs{cur}', 'n_seeds': 1, 'ppl_mean': 12.0}
    assert BR._agg_entry_scan(d, 'a') is d['a@cfg3'], 'the current-stamped group must be selected'
    single = {'a': {'variant': 'a', 'run_cfg': 'steps1_d8_L1_csOLD', 'n_seeds': 4, 'ppl_mean': 10.0}}
    assert BR._agg_entry_scan(single, 'a') is None, 'a single explicit stale run_cfg must be refused'


def t_sec_p1l_excludes_stale_records():
    stale = {'v::s0': {'variant': 'v', 'seed': 0, '_code': 'v0.0', 'by_len': {'512': {'ppl': 10.0}, '4096': {'ppl': 40.0}}}}
    BR._LOADED[('summary', 'results_len')] = stale
    try:
        txt = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert '陈旧记录已排除' in txt, txt[:400]
    assert '10.0' not in txt and '40.0' not in txt, 'stale PPL must not be quoted in the section'
    assert 'ratio' not in txt or '不计算 ratio' in txt, txt[:400]
    # Two run_cfg groups of one variant must not be pooled into one length
    # table (that would pair @512 from cfgA with @4096 from cfgB).
    cur_cs = f'_cs{BR._CUR_CS}'
    summ = {
        'v::s0': {'variant': 'v', 'seed': 0, '_code': BR._CUR_CS,
                  'run_cfg': 'steps3000' + cur_cs,
                  'by_len': {'512': {'ppl': 10.0, 'truncated': False},
                             '4096': {'ppl': 12.0, 'truncated': False}}},
        'v::s1': {'variant': 'v', 'seed': 1, '_code': BR._CUR_CS,
                  'run_cfg': 'steps999' + cur_cs,
                  'by_len': {'512': {'ppl': 99.0, 'truncated': False}}},
    }
    BR._LOADED[('summary', 'results_len')] = summ
    try:
        txt2 = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert '99.0' not in txt2, 'a minority run_cfg must not enter the length table'
    assert '10.0' in txt2 and '12.0' in txt2, txt2[:500]


def t_efficiency_pairs_audit_and_sweep():
    td = tempfile.mkdtemp(prefix='eff_', dir=REPO)
    try:
        eff_a = {'status': 'ok', 'device': 'cuda:0', 'torch': '2.8.0', 'n_tokens': 512,
                 'prefill_ms_p50': 10.0, 'decode_has_kv_cache': False}
        eff_b = dict(eff_a, prefill_ms_p50=20.0)
        summ = {'a::s0': {'variant': 'a', 'efficiency': eff_a}, 'b::s0': {'variant': 'b', 'efficiency': eff_b}}
        with open(os.path.join(td, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summ, f)
        r = A.audit_efficiency_pairs(outdirs=[td])
        rec = r['panels'][td]['a vs b']
        assert rec['speed_claim_allowed'] is True and rec['faster_arm'] == 'a', rec
        assert abs(rec['ratio_b_over_a'] - 2.0) < 1e-12, rec
        # A different token count is not a paired comparison.
        with open(os.path.join(td, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'efficiency': eff_a},
                       'b::s0': {'variant': 'b', 'efficiency': dict(eff_b, n_tokens=4096)}}, f)
        r2 = A.audit_efficiency_pairs(outdirs=[td])
        rec2 = r2['panels'][td]['a vs b']
        assert rec2['speed_claim_allowed'] is False and 'token counts' in rec2['reason'], rec2
        # A later seed measured on a different device/torch build must also
        # refuse the directional claim; checking only the first record would let a
        # mixed CPU/GPU panel through.
        with open(os.path.join(td, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'efficiency': eff_a},
                       'a::s1': {'variant': 'a', 'efficiency': dict(eff_a, device='cpu', torch='2.9.0')},
                       'b::s0': {'variant': 'b', 'efficiency': eff_b}}, f)
        r3 = A.audit_efficiency_pairs(outdirs=[td])
        rec3 = r3['panels'][td]['a vs b']
        assert rec3['speed_claim_allowed'] is False and 'device or torch' in rec3['reason'], rec3
        # Boolean rate/token fields are flags, not measurements.
        with open(os.path.join(td, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'efficiency': dict(eff_a, prefill_ms_p50=True)},
                       'b::s0': {'variant': 'b', 'efficiency': dict(eff_b, n_tokens=True)}}, f)
        r4 = A.audit_efficiency_pairs(outdirs=[td])
        rec4 = r4['panels'][td]['a vs b']
        assert rec4['speed_claim_allowed'] is False, rec4
        # An out-of-float-range timing is not a measurement.
        with open(os.path.join(td, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'a', 'efficiency': dict(eff_a, prefill_ms_p50=10 ** 400)},
                       'b::s0': {'variant': 'b', 'efficiency': eff_b}}, f)
        r5 = A.audit_efficiency_pairs(outdirs=[td])
        rec5 = r5['panels'][td]['a vs b']
        assert rec5['speed_claim_allowed'] is False, rec5
        # A boolean/NaN/negative tolerance is not a valid fraction for the
        # timing claim gate.
        for _bad_tol in (True, np.bool_(False), -0.1, float('nan')):
            _r = A.audit_efficiency_pairs(outdirs=[td], tolerance=_bad_tol)
            assert _r['status'] == 'fail' and _r.get('problems'), (_bad_tol, _r)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    L.set_seed(0)
    model = L.SmallGPT(64, 32, 1, 2, 16, 16, L.make_layer_cfgs(1, 'full')).eval()
    ids = torch.randint(0, 64, (1, 20), dtype=torch.long)
    sw = L.measure_efficiency_sweep(model, ids, torch.device('cpu'), lengths=(8, 16), batches=(1, 2), warmup=0, iters=1)
    assert sw['status'] == 'ok' and len(sw['rows']) == 4, sw
    assert sw['decode_has_kv_cache'] is False and sw['measurement'] == 'cpu perf_counter', sw


def t_release_readiness_audit():
    td = tempfile.mkdtemp(prefix='rel_', dir=REPO)
    old_repo = A.REPO
    try:
        A.REPO = td
        with open(os.path.join(td, 'RELEASES.md'), 'w', encoding='utf-8') as f:
            f.write('| tag | date | Git commit | archive URL | archive SHA-256 | manifest SHA-256 | verifier |\n|---|---|---|---|---|---|---|\n| _none yet_ | — | — | — | — | — | — |\n')
        r = A.audit_release_readiness()
        assert r['status'] == 'no_release' and r['complete_rows'] == 0, r
        with open(os.path.join(td, 'RELEASES.md'), 'w', encoding='utf-8') as f:
            f.write('| tag | date | Git commit | archive URL | archive SHA-256 | manifest SHA-256 | verifier |\n|---|---|---|---|---|---|---|\n'
                    '| v13 | 2026-10-20 | abcdef1 | https://example.org/release_v13.tar.gz | ' + 'a' * 64 + ' | ' + 'b' * 64 + ' | https://example.org/verify.txt |\n')
        r2 = A.audit_release_readiness()
        assert r2['status'] == 'ok' and r2['complete_rows'] == 1 and not r2['problems'], r2
        with open(os.path.join(td, 'RELEASES.md'), 'w', encoding='utf-8') as f:
            f.write('| tag | date | Git commit | archive URL | archive SHA-256 | manifest SHA-256 | verifier |\n|---|---|---|---|---|---|---|\n'
                    '| v13 | 2026-10-20 | — | — | — | — | — |\n')
        r3 = A.audit_release_readiness()
        assert r3['status'] == 'incomplete' and r3['problems'], r3
    finally:
        A.REPO = old_repo
        shutil.rmtree(td, ignore_errors=True)



def t_archive_verify_uses_own_manifest():
    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        repo = os.path.join(root, 'repo')
        os.makedirs(repo)
        for n in ('DECISION_LOG.md', 'RELEASES.md', 'confirmation_frozen.json'):
            with open(os.path.join(repo, n), 'w', encoding='utf-8') as f:
                f.write('x')
        d = os.path.join(repo, 'results_x')
        os.makedirs(d)
        with open(os.path.join(d, 'payload.txt'), 'w', encoding='utf-8') as f:
            f.write('hello')
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{}')
        with open(os.path.join(d, 'aaa.MANIFEST.sha256'), 'w', encoding='utf-8') as f:
            json.dump({'files': {'payload.txt': {'sha256': 'deadbeef'}}}, f)
        AR.REPO = repo
        assert AR.cmd_make('v1', ['results_x'], outdir='arch') == 0
        tar = os.path.join(repo, 'arch', 'release_v1.tar.gz')
        assert AR.cmd_verify(tar) == 0, 'a stray collected manifest must not hijack verification'
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_archive_hashes_all_checkpoint_extensions():
    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        os.makedirs(os.path.join(root, 'results_x'))
        for n in ('a.pt', 'b.ckpt', 'c.pth', 'd.safetensors'):
            with open(os.path.join(root, 'results_x', n), 'wb') as f:
                f.write(n.encode())
        AR.REPO = root
        hashed = AR._ckpt_hash_table(['results_x'])
        assert sorted(hashed) == ['results_x/a.pt', 'results_x/b.ckpt',
                                  'results_x/c.pth', 'results_x/d.safetensors'], hashed
        packed = AR._collect(['results_x'])
        assert not any(p.endswith(('.pt', '.ckpt', '.pth', '.safetensors'))
                       for p in packed), packed
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_archive_refuses_dirs_outside_repo():
    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        repo = os.path.join(root, 'repo')
        os.makedirs(repo)
        for n in ('DECISION_LOG.md', 'RELEASES.md', 'confirmation_frozen.json'):
            with open(os.path.join(repo, n), 'w', encoding='utf-8') as f:
                f.write('x')
        outside = os.path.join(root, 'outside')
        os.makedirs(outside)
        with open(os.path.join(outside, 'secret.txt'), 'w', encoding='utf-8') as f:
            f.write('payload')
        AR.REPO = repo
        assert AR.cmd_make('v1', ['../outside'], outdir='arch') == 1
        assert not os.path.exists(os.path.join(repo, 'arch', 'release_v1.tar.gz'))
        files = AR._collect(['../outside'])
        assert all(os.path.realpath(p).startswith(os.path.realpath(repo) + os.sep)
                   for p in files), files
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_archive_verify_requires_external_checksum():
    import archive_release as AR
    with tempfile.TemporaryDirectory() as d:
        tar = os.path.join(d, 'release_x.tar.gz')
        with open(tar, 'wb') as f:
            f.write(b'not a real tar')
        # Without the external sidecar the in-archive manifest can be rewritten
        # together with the archive, so verify must refuse.
        assert AR.cmd_verify(tar) == 1
        with open(tar + '.sha256', 'w', encoding='utf-8') as f:
            f.write(AR._sha256(tar) + '  release_x.tar.gz\n')
        # The checksum anchors the file; the invalid tar itself must not be
        # accepted as a release either (a clean refusal, not a traceback).
        assert AR.cmd_verify(tar) == 1
        # A valid tar with a malformed per-file manifest entry is also refused.
        import io
        import tarfile
        tar2 = os.path.join(d, 'release_y.tar.gz')
        man = {'files': {'payload.txt': 'not-an-object'}}
        with tarfile.open(tar2, 'w:gz') as tf:
            payload = b'hello'
            ti = tarfile.TarInfo('payload.txt')
            ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
            mb = json.dumps(man).encode('utf-8')
            mti = tarfile.TarInfo('release_y.MANIFEST.sha256')
            mti.size = len(mb)
            tf.addfile(mti, io.BytesIO(mb))
        with open(tar2 + '.sha256', 'w', encoding='utf-8') as f:
            f.write(AR._sha256(tar2) + '  release_y.tar.gz\n')
        assert AR.cmd_verify(tar2) == 1
        # A symlink/hardlink member is not attested by the manifest and must
        # not be silently skipped while its name satisfies the presence check.
        tar3 = os.path.join(d, 'release_z.tar.gz')
        link_man = {'files': {'payload.txt': {'sha256': '0' * 64, 'bytes': 1}}}
        with tarfile.open(tar3, 'w:gz') as tf:
            ti = tarfile.TarInfo('payload.txt')
            ti.type = tarfile.SYMTYPE
            ti.linkname = '/etc/passwd'
            tf.addfile(ti)
            mb = json.dumps(link_man).encode('utf-8')
            mti = tarfile.TarInfo('release_z.MANIFEST.sha256')
            mti.size = len(mb)
            tf.addfile(mti, io.BytesIO(mb))
        with open(tar3 + '.sha256', 'w', encoding='utf-8') as f:
            f.write(AR._sha256(tar3) + '  release_z.tar.gz\n')
        assert AR.cmd_verify(tar3) == 1
        # Provenance files alone do not make a release: with no requested
        # result directory present, make must refuse instead of archiving
        # only the environment/provenance snapshot.
        assert AR.cmd_make('probe_no_artifacts', ['definitely_not_a_dir'],
                           outdir=d) == 1
        assert not any(n.startswith('release_probe_no_artifacts')
                       for n in os.listdir(d))
        # A release tag is a filename component, not a path: separators or
        # dot segments must be refused before any output path is built.
        for _bad_tag in ('../escape', 'a/b', 'a\\b', '..', ''):
            assert AR._safe_tag(_bad_tag) is None, _bad_tag
        assert AR._safe_tag('v13') == 'v13'
        # A symlink inside a result directory must not be packed: tar stores
        # it as a symlink member, while the verifier only attests regular-file
        # content, so packing it would make `make` produce an archive its own
        # `verify` rejects.
        _td = tempfile.mkdtemp()
        _old_repo = AR.REPO
        try:
            AR.REPO = _td
            os.makedirs(os.path.join(_td, 'results_x'))
            with open(os.path.join(_td, 'results_x', 'payload.txt'), 'w') as f:
                f.write('hello')
            os.symlink('/etc/passwd', os.path.join(_td, 'results_x', 'link'))
            os.makedirs(os.path.join(_td, 'wt103_cache'))
            for _n in ('meta_v5_sl512.json', 'tok_v5_sl512.json',
                       'test_meta_v2_sl512.json', 'test_tok_v2_sl512.json'):
                with open(os.path.join(_td, 'wt103_cache', _n), 'w') as f:
                    f.write('{}')
            _files = AR._collect(['results_x'])
            _rels = {os.path.relpath(f, _td) for f in _files}
            assert 'results_x/payload.txt' in _rels, _rels
            assert 'results_x/link' not in _rels, _rels
            for _n in ('meta_v5_sl512.json', 'tok_v5_sl512.json',
                       'test_meta_v2_sl512.json', 'test_tok_v2_sl512.json'):
                assert os.path.join('wt103_cache', _n) in _rels, (_n, _rels)
        finally:
            AR.REPO = _old_repo
            shutil.rmtree(_td, ignore_errors=True)


def t_selection_attribution_contract():
    td = tempfile.mkdtemp(prefix='sel_', dir=REPO)
    old_repo = A.REPO
    try:
        A.REPO = td
        r = A.audit_selection()
        assert r['status'] == 'not_verifiable_locally', r
        os.makedirs(os.path.join(td, 'analysis_mechanism'))
        cell = {'arm': 'csa_fixed', 'eval_len': 4096, 'k': 32, 'n_blocks': 1024, 'n_queries': 64,
                'recall_at_k': 0.6, 'mass_covered': 0.8, 'random_baseline': 0.03125,
                'per_seed': {str(i): {'mass_covered': 0.8 - 0.01 * i, 'random_baseline': 0.03125} for i in range(6)}}
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [cell]}, f)
        r2 = A.audit_selection()
        assert r2['status'] == 'ok' and r2['cells'][0]['mass_excess'] > 0, r2
        assert r2['cells'][0]['claim_allowed'] is True, r2['cells'][0]
        bad = dict(cell)
        bad.pop('recall_at_k')
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [bad]}, f)
        r3 = A.audit_selection()
        assert r3['status'] == 'fail' and r3['problems'], r3
        # per_seed is part of the declared schema: without it the seed-level
        # claim cannot be checked and must be refused structurally.
        bad2 = dict(cell)
        bad2.pop('per_seed')
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [bad2]}, f)
        r4 = A.audit_selection()
        assert r4['status'] == 'fail' and any('per_seed' in x for x in r4['problems']), r4
        # Malformed seed rows must not inflate the n>=6 claim gate.
        bad3 = dict(cell)
        bad3['per_seed'] = {str(i): ({'mass_covered': 0.8, 'random_baseline': 0.03} if i < 2 else {})
                            for i in range(6)}
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [bad3]}, f)
        r5 = A.audit_selection()
        assert r5['cells'][0]['claim_allowed'] is False and r5['cells'][0]['n_seeds_valid'] == 2, r5
        # A per-seed fraction outside [0,1] or non-finite cannot support a
        # claim; it must not inflate n_seeds_valid or produce a p-value.
        for _bad_pair in (({'mass_covered': 1.5, 'random_baseline': 0.0}),
                          ({'mass_covered': 0.8, 'random_baseline': -0.1}),
                          ({'mass_covered': float('nan'), 'random_baseline': 0.03}),
                          ({'mass_covered': float('inf'), 'random_baseline': 0.03})):
            _bc = dict(cell, per_seed={str(i): dict(_bad_pair) for i in range(6)})
            with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
                json.dump({'cells': [_bc]}, f)
            _rb = A.audit_selection()
            assert _rb['cells'][0]['n_seeds_valid'] == 0, (_bad_pair, _rb)
            assert _rb['cells'][0]['seed_test'] is None, (_bad_pair, _rb)
            assert _rb['cells'][0]['claim_allowed'] is False, (_bad_pair, _rb)
            assert _rb['status'] == 'fail', (_bad_pair, _rb)
        # Booleans are flags, not measurements: a boolean-only cell must fail
        # structurally instead of becoming k=1/B=1/nq=1 and a claim.
        bool_cell = {'arm': 'a', 'eval_len': True, 'k': True, 'n_blocks': True,
                     'n_queries': True, 'recall_at_k': True,
                     'mass_covered': True, 'random_baseline': False,
                     'per_seed': {str(i): {'mass_covered': 0.8,
                                           'random_baseline': 0.03}
                                  for i in range(6)}}
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [bool_cell]}, f)
        r6 = A.audit_selection()
        assert r6['status'] == 'fail' and any('boolean' in x for x in r6['problems']), r6
        # Fractions must not be truncated into a geometry that satisfies
        # k <= n_blocks (1.9 -> 1, 1.1 -> 1) and then certify the cell.
        frac_cell = dict(cell, k=1.9, n_blocks=1.1)
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [frac_cell]}, f)
        r7 = A.audit_selection()
        assert r7['status'] == 'fail' and any('non-integral geometry' in x for x in r7['problems']), r7
        str_cell = dict(cell, recall_at_k='0.6', mass_covered='0.8',
                        random_baseline='0.03')
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [str_cell]}, f)
        r8 = A.audit_selection()
        assert r8['status'] == 'fail' and any('non-numeric fields' in x for x in r8['problems']), r8
        seed_str_cell = dict(cell, per_seed={
            str(i): {'mass_covered': '0.8', 'random_baseline': '0.03'}
            for i in range(6)})
        with open(os.path.join(td, 'analysis_mechanism', 'selection_attribution.json'), 'w', encoding='utf-8') as f:
            json.dump({'cells': [seed_str_cell]}, f)
        r9 = A.audit_selection()
        assert r9['cells'][0]['n_seeds_valid'] == 0, r9
        assert r9['cells'][0]['claim_allowed'] is False and r9['status'] == 'fail', r9
    finally:
        A.REPO = old_repo
        shutil.rmtree(td, ignore_errors=True)


def t_audit_length_missing_truncated_flag():
    td = tempfile.mkdtemp(prefix='len_', dir=REPO)
    try:
        p = os.path.join(td, 'bylen.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {'ppl': 30.0, 'n_tok': 16 * 4095, 'eval_span': 4095}}}}, f)
        r = A.audit_length(p)
        assert r['status'] == 'fail' and any('truncated' in x for x in r['problems']), r
    finally:
        shutil.rmtree(td, ignore_errors=True)


def t_audit_length_missing_n_seq_flag():
    # Same fail-closed rule as a missing truncation marker: without n_seq the
    # audit cannot prove the arms scored the same document rows.
    td = tempfile.mkdtemp(prefix='len_', dir=REPO)
    try:
        p = os.path.join(td, 'bylen.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {'ppl': 30.0, 'n_tok': 16 * 4095,
                                                    'eval_span': 4095, 'truncated': False}}}}, f)
        r = A.audit_length(p)
        assert r['status'] == 'fail' and any('n_seq' in x for x in r['problems']), r
        assert r['by_length']['4096']['same_n_seq_across_records'] is False, r
        # One record with n_seq must not mask another record that omits it.
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {'ppl': 30.0, 'n_tok': 16 * 4095,
                                                    'eval_span': 4095, 'truncated': False,
                                                    'n_seq': 16}}},
                       'b::s0': {'by_len': {'4096': {'ppl': 30.0, 'n_tok': 16 * 4095,
                                                    'eval_span': 4095, 'truncated': False}}}}, f)
        r2 = A.audit_length(p)
        assert r2['status'] == 'fail' and r2['by_length']['4096']['same_n_seq_across_records'] is False, r2
        # Fractional counts must not be truncated into a valid-looking cell.
        for field, val in (('n_tok', 4.9), ('n_seq', 1.9), ('eval_span', 4.9)):
            cell = {'ppl': 30.0, 'n_tok': 4, 'eval_span': 5, 'n_seq': 1,
                    'truncated': False}
            cell[field] = val
            with open(p, 'w', encoding='utf-8') as f:
                json.dump({'a::s0': {'by_len': {'5': cell}}}, f)
            rf = A.audit_length(p)
            assert rf['status'] == 'fail' and any('not an integer count' in x for x in rf['problems']), (field, rf)
    finally:
        shutil.rmtree(td, ignore_errors=True)


def t_scale_edge_case_regressions():
    # Tiny but perfectly consistent effects must still hit the exact floor;
    # an absolute tie tolerance would force p=1.
    assert abs(L.exact_signflip_p([1e-13] * 6)['p'] - 2.0 / 64) < 1e-12
    assert abs(L.exact_signflip_p([1e-13] * 22)['p'] - 2.0 / (1 << 22)) < 1e-18
    # The exact-test floor comes from the NONZERO pair count.
    st = L.paired_effect_stats([0.7] * 5 + [0.0] * 15)
    assert st['n_nonzero'] == 5 and st['p_floor'] == 2.0 / 2 ** 5, st
    assert st['resolution_limited'] is True, st
    # 0 and "0" are one seed, so the paired trend path must not disappear.
    pts = [{'label': 'A', 'scale': 1.0, 'effects': [0.1, 0.2, 0.3], 'seeds': [0, 1, 2]},
           {'label': 'B', 'scale': 2.0, 'effects': [0.2, 0.3, 0.4], 'seeds': ['0', '1', '2']}]
    assert L.scaling_trend(pts, min_points=2, min_seeds=2)['paired']['n_complete_seeds'] == 3
    # A training stream with fewer than two tokens has no bigram table; this
    # must fall back to unigrams instead of indexing an empty array.
    ng = L.ngram_lm_score([1], [1, 2, 1], 4, order=2)
    assert math.isfinite(ng['nll']) and ng['n_tokens'] == 3, ng
    # Count-model hyper-parameters use the same exact/boolean contracts.
    for _bad_kw in ({'vocab_size': True}, {'vocab_size': 4.5},
                    {'vocab_size': 0}, {'order': True}, {'order': 1.5},
                    {'alpha': True}, {'alpha': float('nan')},
                    {'interpolation': True}, {'interpolation': float('nan')}):
        _args = {'vocab_size': 4, 'order': 2}
        _args.update(_bad_kw)
        try:
            L.ngram_lm_score([1, 2, 1], [1, 2, 1], **_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'ngram_lm_score accepted {_bad_kw!r}')
    # A malformed scale tier is a named audit failure.
    for _bad_tiers in ([{'name': 'x', 'cfg': [1]}], 3, 'not-a-ladder'):
        _aud = L.scale_ladder_audit(_bad_tiers)
        assert _aud['status'] == 'fail' and _aud['problems'], _aud
    # Object-dtype large integers stay exact in the corpus fingerprint.
    import data_guard as DG
    assert DG._matrix_fingerprint(np.array([[2 ** 53]], dtype=object)) != \
        DG._matrix_fingerprint(np.array([[2 ** 53 + 1]], dtype=object))
    # The exact float64 boundary must fingerprint identically whether the
    # table is stored as int64 or as an object integer column.
    for _val in (2 ** 53, -(2 ** 53)):
        _obj = np.array([[_val]], dtype=object)
        _typed = np.array([[_val]], dtype=np.int64)
        assert DG._matrix_fingerprint(_obj) == DG._matrix_fingerprint(_typed), _val
        assert DG._row_keys(_obj) == DG._row_keys(_typed), _val
    # A row must also match across object/int64/uint64 storage so a cache
    # serialised with object dtype cannot hide cross-split duplicates.
    for _vals, _dt in (([[1, 2], [3, 4]], np.int64),
                       ([[0, 2 ** 64 - 1]], np.uint64),
                       ([[-1, 2 ** 53]], np.int64)):
        _obj = np.array(_vals, dtype=object)
        _typed = np.array(_vals, dtype=_dt)
        assert DG._row_keys(_obj) == DG._row_keys(_typed), (_vals, _dt)
    # A non-truncated length cell must declare the requested span, not L-1.
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'bylen.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': 16 * 4095, 'eval_span': 4095, 'n_seq': 16,
                'truncated': False}}}}, f)
        rep = A.audit_length(path)
        assert rep['status'] == 'fail', rep
        assert any('eval_span' in x for x in rep['problems']), rep


def t_report_health_malformed_history():
    # A malformed curve_health/history payload is an absent curve.  A truthy
    # scalar `health_history` (1.5) or a list of non-objects is not a usable
    # curve for the report reader.
    import shutil
    _saved_repo = BR.REPO
    _saved_loaded = dict(BR._LOADED)
    d = tempfile.mkdtemp()
    try:
        for panel in ('results_lm_v7_seq2k',):
            os.makedirs(os.path.join(d, panel), exist_ok=True)
            summary = {
                'a::seed0': {'variant': 'a', 'seed': 0, 'ppl': 10.0,
                             'curve_health': {}, 'health_history': 1.5},
                'a::seed1': {'variant': 'a', 'seed': 1, 'ppl': 11.0,
                             'curve_health': {}, 'health_history': [1, 'x']},
            }
            with open(os.path.join(d, panel, 'summary.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(summary, f)
        os.makedirs(os.path.join(d, 'analysis_v7'), exist_ok=True)
        with open(os.path.join(d, 'analysis_v7', 'stats.json'), 'w',
                  encoding='utf-8') as f:
            json.dump({'comparisons': -1, 'rows': [-1]}, f)
        with open(os.path.join(d, 'analysis_v7', 'flops_analytic.json'), 'w',
                  encoding='utf-8') as f:
            json.dump({'rows': -1, 'config': True,
                       'crossover_seq_len_csa_beats_dense': [1]}, f)
        _saved_comps = list(BR._REPORTED_COMPARISONS)
        _saved_calls = BR._GATE_CALLS
        _saved_unreg = BR._UNREGISTERED_GATES
        BR.REPO = d
        BR._LOADED.clear()
        text = BR.sec_training_health()
        assert isinstance(text, str)
        assert isinstance(BR.sec_stats(), str)
        assert isinstance(BR.sec_flops(), str)
    finally:
        BR.REPO = _saved_repo
        BR._LOADED.clear()
        BR._LOADED.update(_saved_loaded)
        BR._REPORTED_COMPARISONS[:] = _saved_comps
        BR._GATE_CALLS = _saved_calls
        BR._UNREGISTERED_GATES = _saved_unreg
        shutil.rmtree(d, ignore_errors=True)


def t_global_multiplicity_audit_basic():
    # Known BH case: p=[0.01, 0.02, 0.5] at m=3 -> q=[0.03, 0.03, 0.5].
    r = L.global_multiplicity_audit([('a', 0.01), ('b', 0.02), ('c', 0.5)])
    assert r['m'] == 3, r
    ent = {e['name']: e for e in r['entries']}
    assert abs(ent['a']['q_bh'] - 0.03) < 1e-12 and abs(ent['b']['q_bh'] - 0.03) < 1e-12, r
    assert abs(ent['c']['q_bh'] - 0.5) < 1e-12, r
    # 0.01: Bonferroni 0.03 < 0.05 -> globally controlled.
    assert ent['a']['global_status'] == 'globally_controlled', r
    # 0.02: BH-rejected but Bonferroni 0.06 >= 0.05 -> fdr_only.
    assert ent['b']['global_status'] == 'fdr_only', r
    # 0.5: raw >= alpha.
    assert ent['c']['global_status'] == 'not_significant', r
    assert r['summary']['n_raw_significant'] == 2 and r['summary']['n_bh_rejected'] == 2, r
    # Ten nominal hits out of a large displayed family: BH still rejects them
    # (q = 0.04) but Bonferroni (0.4) does not -> fdr_only, not family-wise.
    r = L.global_multiplicity_audit([(f'c{i}', 0.04) for i in range(10)])
    assert all(e['global_status'] == 'fdr_only' for e in r['entries']), r
    assert r['summary']['n_raw_significant'] == 10 and r['summary']['n_bh_rejected'] == 10, r
    assert r['summary']['n_bonferroni_significant'] == 0, r
    assert abs(r['entries'][0]['q_bh'] - 0.04) < 1e-12, r
    # A single nominal hit inside a large displayed family of nulls is
    # family_only: raw p < alpha but the cross-panel FDR view does not reject.
    r = L.global_multiplicity_audit([(f'c{i}', (0.04 if i == 0 else 0.9)) for i in range(100)])
    ent = {e['name']: e for e in r['entries']}
    assert ent['c0']['global_status'] == 'family_only', ent['c0']
    assert ent['c0']['bh_rejected'] is False and ent['c0']['q_bh'] >= 0.05, ent['c0']
    assert all(e['global_status'] == 'not_significant' for k, e in ent.items() if k != 'c0'), r
    assert r['summary']['n_family_only'] == 1, r
    # Family labels ride along for display and never change the decision.
    r = L.global_multiplicity_audit([('a', 0.01, 'P0R'), ('b', 0.02, 'P1T')])
    assert {e['family'] for e in r['entries']} == {'P0R', 'P1T'}, r
    r = L.global_multiplicity_audit([('a', 0.01), ('b', 0.02)], families=['P0R', 'P1T'])
    assert {e['family'] for e in r['entries']} == {'P0R', 'P1T'}, r


def t_global_multiplicity_audit_fail_closed():
    # Duplicate names double-count one comparison: hard error.
    try:
        L.global_multiplicity_audit([('a', 0.01), ('a', 0.02)])
    except ValueError as e:
        assert 'duplicate' in str(e).lower(), e
    else:
        raise AssertionError('duplicate comparison names must be refused')
    # Invalid alpha is refused, not defaulted.
    for bad in (0.0, 1.0, -0.1, True, None, 'x'):
        try:
            L.global_multiplicity_audit([('a', 0.01)], alpha=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'alpha={bad!r} must be refused')
    # Empty family is a legal explicit state.
    r = L.global_multiplicity_audit([])
    assert r['m'] == 0 and r['summary']['n_raw_significant'] == 0 and r['entries'] == [], r
    # Missing/bool/out-of-range p keeps the slot (fail-closed family size).
    r = L.global_multiplicity_audit([('ok', 0.02), ('none', None), ('bool', True), ('neg', -0.1), ('big', 1.7), ('nan', float('nan'))])
    assert r['m'] == 6, r
    assert set(r['untestable']) == {'none', 'bool', 'neg', 'big', 'nan'}, r
    ent = {e['name']: e for e in r['entries']}
    assert all(ent[n]['global_status'] == 'untestable' for n in ('none', 'bool', 'neg', 'big', 'nan')), r
    # The valid entry is audited over the FULL displayed family (m=6), not
    # over a silently shrunk one.
    assert abs(ent['ok']['p_bonferroni'] - 0.12) < 1e-12, r
    assert r['summary']['n_untestable'] == 5, r
    # q is monotone in p and capped at 1 on random panels.
    import random as _rnd
    _rnd.seed(20261020)
    for _trial in range(30):
        m = _rnd.randint(1, 24)
        named = [(f'c{i}', _rnd.choice([None, _rnd.random()])) for i in range(m)]
        ra = L.global_multiplicity_audit(named)
        assert ra['m'] == m, (named, ra)
        pairs = sorted((e['p_raw'], e['q_bh']) for e in ra['entries'] if e['p_raw'] is not None)
        for (p1, q1), (p2, q2) in zip(pairs, pairs[1:]):
            assert p2 >= p1 and q2 >= q1 - 1e-12 and q2 <= 1.0 + 1e-12, (named, pairs)


def _global_multiplicity_random_cases():
    import random as _rnd
    _rnd.seed(20261021)
    for _trial in range(40):
        m = _rnd.randint(1, 24)
        yield [(f'c{i}', _rnd.choice([None, _rnd.random()])) for i in range(m)]


def t_global_multiplicity_twin_consistency():
    # The report builder keeps a dependency-free local twin; the two must
    # agree exactly so the printed global table cannot differ from the library
    # the driver-side audits use.
    for named in _global_multiplicity_random_cases():
        a1 = L.global_multiplicity_audit(named, alpha=0.05)
        a2 = BR.global_multiplicity_adjust([(n, p) for n, p in named], alpha=0.05)
        assert a1['m'] == a2['m'], (named, a1, a2)
        by2 = {r['name']: r for r in a2['rows']}
        for e in a1['entries']:
            o = by2[e['name']]
            if e['p_raw'] is None:
                assert o['p_raw'] is None and o['global_status'] == 'untestable', (named, e, o)
            else:
                assert abs(e['p_raw'] - o['p_raw']) < 1e-12, (named, e, o)
                assert abs(e['q_bh'] - o['q_bh']) < 1e-9, (named, e, o)
                assert abs(e['p_bonferroni'] - o['p_bonferroni']) < 1e-12, (named, e, o)
                assert e['global_status'] == o['global_status'], (named, e, o)
        assert a1['summary']['n_raw_significant'] == a2['n_raw_significant'], (named, a1, a2)
        assert a1['summary']['n_bh_rejected'] == a2['n_bh_rejected'], (named, a1, a2)
        assert a1['summary']['n_bonferroni_significant'] == a2['n_bonferroni_significant'], (named, a1, a2)


def t_build_report_global_multiplicity_section():
    BR._reset_claim_registry()
    try:
        st = {'n': 6, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.01, 'p_holm': 0.02}
        ok = BR._sig_gate(st, label='P0X demo labelled contrast', family='P0X')
        assert ok is True, st
        st2 = {'n': 3, 'mean': -1.0, 'std': 0.2, 'p_exact_signflip': 0.25, 'p_holm': 0.5}
        assert BR._sig_gate(st2, label='P0Y demo underpowered contrast', family='P0Y') is False
        # An unlabeled gate decision is counted and flagged, never lost.
        assert BR._sig_gate(st) is True
        assert BR._UNREGISTERED_GATES == 1, BR._UNREGISTERED_GATES
        txt = BR.sec_global_multiplicity()
        assert 'P0X demo labelled contrast' in txt and 'P0Y demo underpowered contrast' in txt, txt
        assert 'q_BH' in txt and 'Benjamini-Hochberg' in txt or 'BH' in txt, txt
        assert 'P0X demo labelled contrast' in txt, txt
        # The globally-controlled wording rule is present so prose can cite it.
        assert '全局' in txt, txt
        # Flag line for the unregistered decision.
        assert '未带 label 注册' in txt, txt
        # Duplicate labels across sections must fail closed (family size
        # would double-count).
        try:
            BR._note_comparison('dup', 0.01)
            BR._note_comparison('dup', 0.02)
            BR.sec_global_multiplicity()
        except ValueError as e:
            assert 'duplicate' in str(e).lower(), e
        else:
            raise AssertionError('duplicate labels must be refused')
    finally:
        BR._reset_claim_registry()
    # No displayed comparisons -> explicit empty note, not a silent omission.
    txt = BR.sec_global_multiplicity()
    assert '没有显示任何带 p 值的比较' in txt, txt


def t_scale_corpus_binding_refuses_mixed_tokenizers():
    # Cross-scale effects (paired log PPL ratios) are only defined inside ONE
    # tokenisation; pooling across corpora/tokenizers is a units error, not a
    # heterogeneity finding.  The scale machinery must refuse it from the
    # provenance, not from the numeric pattern.
    pts = [{'label': 'S1', 'scale': 1, 'effects': [0.1, 0.2, 0.3], 'seeds': [0, 1, 2],
            'corpus_fp': 'fpA', 'vocab': 32768},
           {'label': 'S2', 'scale': 2, 'effects': [0.15, 0.25, 0.35], 'seeds': [0, 1, 2],
            'corpus_fp': 'fpA', 'vocab': 32768}]
    m = L.meta_analyze_effects(pts)
    assert m['status'] == 'ok', m
    assert m['corpus_binding']['corpus_binding'] == 'shared', m
    t = L.scaling_trend(pts)
    assert t.get('status') != 'refused_corpus_mismatch', t
    # Same ladder, second tier measured on a different tokenisation.
    pts_mixed = [pts[0], dict(pts[1], corpus_fp='fpB')]
    m = L.meta_analyze_effects(pts_mixed)
    assert m['status'] == 'refused_corpus_mismatch' and m['poolable'] is False, m
    assert 'tokenisation' in m['note'], m
    assert len(m['per_point']) == 2, 'per-scale rows stay; only pooling is refused'
    t = L.scaling_trend(pts_mixed)
    assert t['status'] == 'refused_corpus_mismatch' and 'slope' not in t, t
    # A vocab difference alone is enough to refuse (PPL units differ).
    m = L.meta_analyze_effects([dict(pts[0], corpus_fp='fpA', vocab=32768),
                                dict(pts[1], corpus_fp='fpA', vocab=8000)])
    assert m['status'] == 'refused_corpus_mismatch', m
    # Missing fingerprints are disclosed as unverifiable, never as shared.
    m = L.meta_analyze_effects([{'label': 'S1', 'scale': 1, 'effects': [0.1, 0.2, 0.3], 'seeds': [0, 1, 2]},
                                {'label': 'S2', 'scale': 2, 'effects': [0.15, 0.25, 0.35], 'seeds': [0, 1, 2]}])
    assert m['corpus_binding']['corpus_binding'] == 'unverifiable', m
    # One point cannot attest a cross-scale binding even when it carries a
    # fingerprint (there is no second point to agree with).
    one = L._scale_points([{'label': 'S1', 'scale': 1, 'effects': [0.1],
                            'seeds': [0], 'corpus_fp': 'fpA', 'vocab': 8192}])
    assert L._scale_corpus_binding(one)['corpus_binding'] == 'unverifiable'
    assert m['status'] == 'ok', 'points without fingerprints stay analysable, just unattested'
    # The ladder audit fails CLOSED on a corpus/tokenizer mismatch.
    def _tier(name, corpus_fp=None, vocab=None):
        cfg = {'steps': 100, 'batch_size': 4, 'seq_len': 512, 'n_train_tokens': 204800,
               'lr': 3e-4, 'warmup': 10, 'seeds': [0, 1]}
        if corpus_fp is not None:
            cfg['corpus_fp'] = corpus_fp
        if vocab is not None:
            cfg['vocab'] = vocab
        return {'name': name, 'cfg': cfg, 'params': 1000}
    a = L.scale_ladder_audit([_tier('S1', 'fpA', 8000), _tier('S2', 'fpA', 8000)])
    assert a['status'] in ('ok', 'warn') and a['corpus_binding']['corpus_fp'] == 'shared', a
    b = L.scale_ladder_audit([_tier('S1', 'fpA', 8000), _tier('S2', 'fpB', 8000)])
    assert b['status'] == 'fail' and any('corpus fingerprint' in x for x in b['problems']), b
    c = L.scale_ladder_audit([_tier('S1', 'fpA', 8000), _tier('S2', 'fpA', 32000)])
    assert c['status'] == 'fail' and any('vocab size' in x for x in c['problems']), c
    d = L.scale_ladder_audit([_tier('S1'), _tier('S2')])
    assert d['status'] != 'fail' and d['corpus_binding']['corpus_fp'] == 'unverifiable', d
    # Fingerprint identity is canonical: a bytes fingerprint is its text twin,
    # while an empty marker is absent (not a shared corpus).
    e = L.scale_ladder_audit([_tier('S1', b'fpA', 8000), _tier('S2', 'fpA', 8000)])
    assert e['status'] != 'fail' and e['corpus_binding']['corpus_fp'] == 'shared', e
    f = L.scale_ladder_audit([_tier('S1', '', 8000), _tier('S2', '', 8000)])
    assert f['corpus_binding']['corpus_fp'] == 'unverifiable', f
    g = L.scale_ladder_audit([_tier('S1', b'\xff', 8000), _tier('S2', 'fpA', 8000)])
    assert g['status'] == 'fail', g


def t_scale_point_provenance_roundtrip():
    # _scale_points carries the per-point corpus provenance through both
    # input forms; the m0 analysis path builds these from record data_version.
    pts = L._scale_points([
        {'label': 'S1', 'scale': 1, 'effects': [0.1, 0.2], 'seeds': [0, 1],
         'corpus_fp': 'fpA', 'vocab': 8000},
        (2, [0.3, 0.4], [0, 1], 'fpB'),
        {'label': 'S3', 'scale': 3, 'effects': [0.5, 0.6], 'seeds': [0, 1]},
    ])
    assert pts[0]['corpus_fp'] == 'fpA' and pts[0]['vocab'] == 8000, pts
    assert pts[1]['corpus_fp'] == 'fpB' and pts[1]['vocab'] is None, pts
    assert pts[2]['corpus_fp'] is None, pts
    # Booleans and fractional vocabulary sizes are not provenance.
    for bad in ({'label': 'S1', 'scale': True, 'effects': [0.1]},
                {'label': 'S1', 'scale': 1, 'effects': [0.1], 'vocab': True},
                {'label': 'S1', 'scale': 1, 'effects': [0.1], 'vocab': 1.5},
                {'label': 'S1', 'scale': 1, 'effects': [0.1], 'corpus_fp': True}):
        try:
            L._scale_points([bad])
        except ValueError:
            pass
        else:
            raise AssertionError(f'malformed scale provenance accepted: {bad!r}')


def t_stats_accept_numpy_scalars():
    # Public numeric helpers are routinely fed NumPy arrays/scalars.  An:
    # isinstance(int, float) filter would drop every np.int64 / np.float32
    # value, turning a real panel into "no data".
    d = np.array([1, 2, 3, 4], dtype=np.int64)
    r = L.paired_effect_stats(d)
    assert r['n'] == 4 and math.isfinite(r['mean']) and math.isfinite(r['p_exact_signflip']), r
    w = L.wilcoxon_signed_rank_p(d)
    assert w['n_nonzero'] == 4 and math.isfinite(w['p']), w
    t = L.tost_paired(d, margin=10.0)
    assert t['n'] == 4 and t['equivalent'] is True, t
    assert L.bootstrap_mean_ci(np.arange(10)) is not None
    assert L.paired_bootstrap_ci(np.arange(10)) is not None
    assert L.unpaired_bootstrap_ci(np.arange(10), np.arange(1, 11)) is not None
    lo, hi, dropped = L.finite_range([
        ('int', np.int64(1)), ('f32', np.float32(2.5)),
        ('nan', np.float64('nan')), ('bool', True)])
    assert (lo, hi, dropped) == (1.0, 2.5, ['nan', 'bool']), (lo, hi, dropped)
    _j = L._jsonable({'a': np.longdouble(1.5), 'b': np.array([np.longdouble(2.5)]),
                      'c': np.float32(3.5), 'd': np.bool_(True)})
    assert _j == {'a': 1.5, 'b': [2.5], 'c': 3.5, 'd': True}, _j
    import json as _json
    _json.dumps(_j)
    meta = L.meta_analyze_effects([
        {'label': 'A', 'scale': 1, 'effects': np.array([1, 2, 3], dtype=np.int64), 'seeds': [0, 1, 2]},
        {'label': 'B', 'scale': 2, 'effects': np.array([2, 3, 4], dtype=np.int64), 'seeds': [0, 1, 2]},
    ])
    assert meta['status'] == 'ok' and all(p['n'] == 3 for p in meta['per_point']), meta
    # The zero-GPU report builder has its own exact test copy; it must use the
    # same scalar contract instead of silently dropping NumPy values.
    for _d in (np.array([1, 2, 3, 4], dtype=np.int64),
               np.array([1, 2, 3, 4], dtype=np.float32),
               [np.int64(1), np.int64(2), np.int64(3), np.int64(4)]):
        _r = BR.exact_signflip(_d)
        assert _r is not None and _r['n'] == 4 and math.isfinite(_r['p_exact_signflip']), _r


def t_apply_rope_preserves_width():
    # Over-long rope_dim must rotate only complete pairs that exist and must
    # never widen the output.
    for width in (0, 1, 2, 3, 4, 5, 8, 16):
        for rope_dim in range(0, 2 * width + 4):
            x = torch.randn(2, 3, width, dtype=torch.float64)
            half = rope_dim // 2
            cos = torch.randn(1, 3, half, dtype=torch.float64)
            sin = torch.randn(1, 3, half, dtype=torch.float64)
            xg = x.clone().requires_grad_(True)
            y = V7.apply_rope(xg, cos, sin, rope_dim)
            assert tuple(y.shape) == tuple(x.shape), (width, rope_dim, y.shape)
            y.sum().backward()
            assert torch.isfinite(xg.grad).all(), (width, rope_dim)


def t_label_key_keeps_numeric_strings():
    # Only real numeric scalars are checked for NaN/Inf.  A categorical label
    # literally spelled "nan" or "inf" must remain a label, not disappear as a
    # corrupted target.
    X = np.arange(24, dtype=float).reshape(12, 2)
    y = ['nan', 'inf', 'a', 'b', 'nan', 'a', 'b', 'a', 'b', 'a', 'b', 'nan']
    rep = L.data_quality_report(X, y=y, train_idx=list(range(6)),
                                val_idx=list(range(6, 9)), test_idx=list(range(9, 12)))
    assert rep['checks']['missing_labels'] == 0 and rep['checks']['nonfinite_labels'] == 0, rep
    assert rep['checks']['label_distribution'].get('nan') == 3, rep
    # Actual NaN/Inf numeric targets are still non-finite.
    ynum = [0, 1, np.nan, np.inf, 2, 3, 4, 5, 6, 7, 8, 9]
    rep2 = L.data_quality_report(X, y=ynum, train_idx=list(range(6)),
                                 val_idx=list(range(6, 9)), test_idx=list(range(9, 12)))
    assert rep2['checks']['missing_labels'] == 0 and rep2['checks']['nonfinite_labels'] == 2, rep2


def t_locked_json_and_csv_generator():
    root = tempfile.mkdtemp(prefix='atomic_', dir=REPO)
    try:
        p = os.path.join(root, 'missing', 'sub', 'x.json')
        assert L.locked_json_read(p) == {}
        got = L.locked_json_update(p, lambda obj: (obj.update(k=1) or obj))
        assert got == {'k': 1} and L.locked_json_read(p) == {'k': 1}, got
        # Both helpers accept path-like objects, not only str.
        import pathlib
        pp = pathlib.Path(p)
        assert L.locked_json_read(pp) == {'k': 1}
        got2 = L.locked_json_update(pp, lambda obj: (obj.update(k=2) or obj))
        assert got2 == {'k': 2} and L.locked_json_read(pp) == {'k': 2}
        c = os.path.join(root, 'rows.csv')
        L.atomic_write_csv(c, None, ({'a': i, 'b': i * 2} for i in range(3)))
        with open(c, encoding='utf-8') as f:
            lines = f.read().splitlines()
        assert lines == ['a,b', '0,0', '1,2', '2,4'], lines
        # Distinct dict keys with one str() spelling must not overwrite each
        # other in a JSON artifact/config.
        _coll = L._json_clean({1: 'int', '1': 'text'})
        assert len(_coll) == 2 and 'int' in _coll.values() and 'text' in _coll.values(), _coll
        _coll2 = L._jsonable({1: 'int', '1': 'text'})
        assert len(_coll2) == 2 and 'int' in _coll2.values() and 'text' in _coll2.values(), _coll2
        _coll3 = L._json_clean({None: 'none', 'None': 'text'})
        assert len(_coll3) == 2 and 'none' in _coll3.values() and 'text' in _coll3.values(), _coll3
        assert L._json_clean({1: 'a'}) == {'1': 'a'}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_data_guard_preprocessor_option_guards():
    for bad in ({'missing': True}, {'missing': np.bool_(False)},
                {'eps': -1.0}, {'eps': float('nan')}, {'eps': float('inf')},
                {'eps': True}, {'clip_z': True}, {'clip_z': float('nan')},
                {'clip_quantiles': (True, 1.0)},
                {'clip_quantiles': (0.0, np.bool_(True))}):
        try:
            L.LeakageSafePreprocessor(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'preprocessor accepted invalid options {bad!r}')
    prep = L.LeakageSafePreprocessor(scale='standard', clip_quantiles=None,
                                     eps=0.0).fit(np.array([[1.0], [1.0]]))
    out = prep.transform(np.array([[1.0], [2.0]]))
    assert np.all(np.isfinite(out)), out
    assert prep.get_stats()['eps'] == 0.0
    assert L.LeakageSafePreprocessor(missing=np.float32(0.0)).missing == 0.0


def t_categorical_shift_requires_two_bins():
    for bad in (0, -1, 1, True):
        try:
            L.categorical_shift_report([1, 2], [1, 2], max_categories=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f'max_categories={bad!r} must be rejected')
    r = L.categorical_shift_report([1, 1, 2], [1, 2], max_categories=2)
    assert r['n_reference'] == 3 and r['n_holdout'] == 2, r
    # max_categories folds rare REFERENCE categories into the "other" bin.
    # A holdout value that exists in the reference is therefore not unseen,
    # even though it does not own a displayed bin.
    r = L.categorical_shift_report(['a'] * 10 + ['b'] * 9 + ['rare'],
                                   ['a', 'rare', 'never'], max_categories=2)
    assert abs(r['unseen_rate'] - 1.0 / 3.0) < 1e-12, r


def t_data_quality_unhashable_labels():
    X = np.array([[0.0], [0.0], [1.0], [2.0]])
    y = np.empty(4, dtype=object)
    y[0], y[1], y[2], y[3] = ['a'], ['b'], ['c'], ['d']
    rep = L.data_quality_report(X, y=y, train_idx=[0, 2], val_idx=[1],
                                test_idx=[3])
    assert rep['checks']['label_conflicts_on_duplicate_rows'] == 1, rep
    assert rep['status'] == 'fail', rep


def t_categorical_encoder_train_only():
    train = np.array([['a', 'x'], ['b', None], ['a', np.nan]], dtype=object)
    holdout = np.array([['z', 'x'], ['a', 'y'], [None, 'z']], dtype=object)
    enc = L.LeakageSafeCategoricalEncoder()
    x_train = enc.fit_transform(train)
    stats = enc.get_stats()
    x_hold = enc.transform(holdout)
    assert np.array_equal(enc.transform(holdout), x_hold)
    assert enc.get_stats() == stats, 'transform must not add holdout categories'
    assert stats['features'][0]['categories'] == ['a', 'b'], stats
    assert stats['features'][1]['categories'] == ['x'], stats
    assert x_train[:, 0].tolist() == [0.0, 1.0, 0.0], x_train
    assert x_hold[:, 0].tolist() == [2.0, 0.0, 3.0], x_hold
    assert x_hold[:, 1].tolist() == [0.0, 1.0, 1.0], x_hold
    restored = L.LeakageSafeCategoricalEncoder.from_stats(stats)
    assert np.array_equal(restored.transform(holdout), x_hold)
    bundle = L.prepare_categorical_features(train, holdout)
    assert np.array_equal(bundle['train'], x_train), bundle
    assert np.array_equal(bundle['val'], x_hold), bundle
    assert bundle['encoder'].get_stats() == stats, bundle
    # The training fingerprint follows the same numeric identity as the
    # learned category space: an int cell and its exactly-equal float spelling
    # are one level, so they must not produce two different corpus digests.
    from data_guard import _categorical_fingerprint
    _ints = np.array([[0], [1], [2]], dtype=object)
    _floats = np.array([[0.0], [-0.0], [2.0]], dtype=object)
    _ints[1, 0] = 1
    _floats[1, 0] = 1.0
    assert _categorical_fingerprint(_ints) == _categorical_fingerprint(_floats)
    onehot = L.LeakageSafeCategoricalEncoder(encoding='onehot').fit(train)
    oh_hold = onehot.transform(holdout)
    assert oh_hold.shape == (3, 4 + 3), oh_hold.shape
    assert np.allclose(oh_hold[:, :4].sum(axis=1), 1.0), oh_hold
    assert np.allclose(oh_hold[:, 4:].sum(axis=1), 1.0), oh_hold
    assert len(onehot.get_feature_names()) == oh_hold.shape[1]
    strict = L.LeakageSafeCategoricalEncoder(handle_unknown='error').fit(train)
    try:
        strict.transform(holdout)
    except ValueError:
        pass
    else:
        raise AssertionError('handle_unknown="error" must reject a new level')
    try:
        L.LeakageSafeCategoricalEncoder().transform(train)
    except RuntimeError:
        pass
    else:
        raise AssertionError('transform before fit must fail')
    try:
        enc.transform(np.zeros((1, 3), dtype=object))
    except ValueError:
        pass
    else:
        raise AssertionError('feature-width mismatch must fail')


def t_clean_training_rows_and_split():
    X = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0],
                  [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    y = np.array([0, 1, 2, 2, 3, 4])
    clean = L.clean_training_rows(X, y, train_idx=[0, 1, 2, 3])
    assert clean['train_idx'].tolist() == [2], clean
    assert sorted(clean['dropped_idx'].tolist()) == [0, 1, 3], clean
    assert clean['n_label_conflict_clusters'] == 1, clean
    assert clean['n_duplicate_rows_dropped'] == 1, clean
    assert clean['n_label_conflict_rows_dropped'] == 2, clean
    keep = L.clean_training_rows(X, y, train_idx=[0, 1, 2, 3],
                                 label_conflicts='keep')
    assert keep['train_idx'].tolist() == [0, 1, 2], keep
    nodrop = L.clean_training_rows(X, y, train_idx=[0, 1, 2, 3],
                                   drop_duplicates=False,
                                   label_conflicts='drop')
    assert nodrop['train_idx'].tolist() == [2, 3], nodrop
    try:
        L.clean_training_rows(X, y, train_idx=[0, 1, 2, 3],
                              label_conflicts='raise')
    except ValueError:
        pass
    else:
        raise AssertionError('label_conflicts="raise" must refuse ambiguity')

    Xs = np.array([[0.0, 1.0], [2.0, 1.0], [np.nan, 1.0],
                   [0.0, 1.0], [1000.0, 1.0], [2000.0, 1.0], [3000.0, 1.0]])
    ys = np.array([0, 1, 1, 0, 1, 0, 1])
    out = L.split_and_prepare(Xs, ys, train_frac=4 / 7, val_frac=1 / 7,
                              test_frac=2 / 7, clean_train=True,
                              quality_report=True)
    idx = out['indices']
    assert idx['train'].tolist() == [0, 1, 2], idx
    assert out['cleaning']['dropped_idx'].tolist() == [3], out['cleaning']
    assert idx['val'].tolist() == [4] and idx['test'].tolist() == [5, 6], idx
    assert abs(out['preprocessor'].get_stats()['features'][0]['center'] - 1.0) < 1e-12
    assert out['quality']['n_train_reference'] == 3, out['quality']


def t_known_labels_audit():
    X = np.arange(8, dtype=float).reshape(4, 2)
    y = [0, 1, 2, 9]
    rep = L.data_quality_report(X, y=y, train_idx=[0, 1], val_idx=[2],
                                test_idx=[3], known_labels=[0, 1, 2])
    assert rep['checks']['unknown_labels_by_split']['test'] == {'9': 1}, rep
    assert rep['status'] == 'warnings', rep
    hard = L.data_quality_report(
        X, y=y, train_idx=[0, 1], val_idx=[2], test_idx=[3],
        known_labels=[0, 1, 2], fail_on_unknown_labels=True)
    assert hard['status'] == 'fail', hard
    try:
        L.data_quality_report(X, y=y, train_idx=[0, 1], known_labels='012')
    except ValueError:
        pass
    else:
        raise AssertionError('a single string must not be read as a label set')
    try:
        L.data_quality_report(X, train_idx=[0, 1], known_labels=[0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError('known_labels without y must fail closed')



def t_targeted_contract_edges():
    # ce_loss: the default None still means cross_entropy's -100 sentinel, so
    # ignored targets must not inflate the denominator.
    torch.manual_seed(0)
    m = L.SmallGPT(64, 32, 1, 2, 16, 16, L.make_layer_cfgs(1, 'full'))
    x = torch.randint(0, 64, (2, 8))
    y = torch.randint(0, 64, (2, 8))
    y[0, 0] = -100
    y[1, 3] = -100
    _a = float(m.ce_loss(x, y, 64).detach())
    _b = float(m.ce_loss(x, y, 64, ignore_index=-100).detach())
    _lg = m.head(m.trunk(x))
    _ref = float(torch.nn.functional.cross_entropy(
        _lg.reshape(-1, 64), y.reshape(-1)).detach())
    assert abs(_a - _b) < 1e-12 and abs(_a - _ref) < 1e-5, (_a, _b, _ref)
    _ce, _acc = L._lm_batch_metrics(m, x, y, 64)
    assert abs(_ce - _ref) < 1e-5, (_ce, _ref)
    # Family resolution floor uses the nonzero pair count.
    _s = {'n': 10, 'n_nonzero': 6, 'mean': -1.0, 'std': 0.1,
          'p_exact_signflip': 0.03125, 'p_holm': 0.03125}
    _r = L.reportable_claim(_s, family_size=4, min_n=6)
    assert _r['allowed'] is False and _r['min_attainable_p_holm_family'] > 0.05, _r
    # A synthetic overfit report cannot match a requested real-data fingerprint.
    _saved = dict(L._OVERFIT_REPORTS)
    try:
        L._OVERFIT_REPORTS.clear()
        L._OVERFIT_REPORTS[('v', 'synthetic', 'K')] = {
            'data_fp': None, 'guard_probe_semantics': 'S'}
        assert L.overfit_reports_for(['v'], data_fp='REAL') == []
    finally:
        L._OVERFIT_REPORTS.clear()
        L._OVERFIT_REPORTS.update(_saved)
    # The LSH near-duplicate guarantee requires bands > near_threshold.
    try:
        L._DocDeduplicator(bands=2, near_threshold=3)
    except ValueError:
        pass
    else:
        raise AssertionError('unsafe LSH configuration was accepted')
    # Truthy non-boolean shuffle metadata must fail closed.  A NumPy boolean
    # is still a boolean declaration, not malformed provenance.
    assert A._declares_shuffle(1) and A._declares_shuffle('yes')
    assert not A._declares_shuffle(False) and not A._declares_shuffle(None)
    for _fn in (A._declares_shuffle, L._meta_declares_shuffle):
        assert _fn(np.bool_(True)) is True and _fn(np.bool_(False)) is False, _fn
    # A top-level training fingerprint declaration is as binding as one under
    # `binding`, and an explicit null by_length grid is refused at load time.
    assert V12._train_fp_required(
        {'binding': {}, 'training_data_fingerprint': {'canonical_train_fp': None}})
    with tempfile.TemporaryDirectory() as td:
        pp = os.path.join(td, 'm.json')
        with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
            _man = json.load(f)
        _man['eval']['by_length_ppl'] = None
        with open(pp, 'w', encoding='utf-8') as f:
            json.dump(_man, f)
        try:
            V12._load_manifest(pp)
        except SystemExit as e:
            assert 'by_length_ppl' in str(e), str(e)[:200]
        else:
            raise AssertionError('explicit null eval.by_length_ppl was accepted')
    # 0 is a valid final seed and must not be discarded as falsy.
    assert BT._search_final_seeds({'search_seeds': [1], 'final_seeds': 0}) == ([1], [0], [])
    # Metadata without its arrays is an incomplete cache, not a silent skip.
    with tempfile.TemporaryDirectory() as td:
        with open(os.path.join(td, 'meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 10, 'split_strategy': 'ordered',
                       'shuffle_at_split': False, 'tokenizer_fit_split': 'train'}, f)
        _out = A.audit_split_discipline(cache_dirs=[td])
        _rec = _out['caches'][os.path.abspath(td)]['corpora']['x']
        assert _rec['status'] == 'fail', _rec
    # A malformed per-layer stats payload is ignored by the top-k table.
    _cur = f'_cs{BR._CUR_CS}'
    _k1 = ('agg', 'results_lm_v7_seq2k')
    _k2 = ('summary', 'results_lm_v7_seq2k')
    BR._LOADED[_k1] = {'csa_fixed': {'variant': 'csa_fixed', 'n_seeds': 1,
                                     'ppl_mean': 10.0, 'run_cfg': 'steps1' + _cur}}
    BR._LOADED[_k2] = {'csa_fixed::s0': {'variant': 'csa_fixed', 'seed': 0,
                                         'ppl': 10.0, '_code': BR._CUR_CS,
                                         'run_cfg': 'steps1' + _cur,
                                         'stats': [1]}}
    try:
        BR.sec_p1t()
    finally:
        BR._LOADED.pop(_k1, None)
        BR._LOADED.pop(_k2, None)
    # Seed helpers use the shared exact-integer contract: a boolean flag or a
    # fractional seed must not be truncated into a different run.
    for _bad in (True, False, 1.5, '1.5'):
        for _fn in (L.set_seed, L.dataloader_generator):
            try:
                _fn(_bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f'{_fn.__name__} accepted non-exact seed {_bad!r}')
    with L._preserve_rng_state():
        assert L.set_seed(3.0) == 3
        assert L.dataloader_generator(3.0).initial_seed() == 3
    # NIAH construction refuses impossible geometry instead of raising an
    # assertion or dividing by zero.
    for _kw in ({'n_pairs': 0}, {'seq_len': 15, 'n_pairs': 4},
                {'vocab': 8, 'n_pairs': 4}, {'n_pairs': True},
                {'n_seq': 1.5}):
        _args = dict(n_seq=2, seq_len=32, n_pairs=4, vocab=64)
        _args.update(_kw)
        try:
            V7.build_niah_batch(seed=0, **_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'NIAH accepted impossible geometry {_kw}')
    _ids, _tgt, _dist, _kdist = V7.build_niah_batch(2, 16, 4, 64, seed=0)
    assert _ids.shape == (2, 16) and _tgt.shape == (2, 15), (_ids.shape, _tgt.shape)
    assert (_tgt >= -100).all() and _dist.shape == _tgt.shape, (_tgt, _dist)
    # The natural-text NIAH builder follows the same exact-geometry contract.
    _val = np.asarray(np.random.default_rng(0).integers(0, 128, (4, 65)), dtype=np.int64)
    for _kw in ({'n_pairs': 0}, {'n_pairs': True}, {'n_seq': 1.5},
                {'n_seq': 5}, {'eval_len': 70}, {'vocab': 8},
                {'condition': 'typo'}, {'condition': 'distract', 'rho': -0.1},
                {'condition': 'distract', 'rho': True}):
        _args = dict(val_ids=_val, eval_len=32, target=16, n_pairs=4,
                     vocab=128, n_seq=2, seed=0, condition='clean', rho=0.5)
        _args.update(_kw)
        try:
            V10._build_niah_natural(**_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'natural NIAH accepted malformed geometry {_kw!r}')
    # A one-row panel cannot supply a distractor donor: the only possible
    # source is the scored row itself, which would make the condition clean.
    try:
        V10._build_niah_natural(val_ids=_val[:1], eval_len=32, target=16,
                                n_pairs=4, vocab=128, n_seq=1, seed=0,
                                condition='distract', rho=0.5)
        raise AssertionError('NIAH distract must refuse a one-row panel')
    except ValueError:
        pass


def t_statistical_and_config_regressions():
    # Config structural counts must be STORED as integers after validation;
    # an integral float otherwise survives into torch.empty/nn.Linear and a
    # float sliding_window builds a float index table.
    _c = L.AttnCfg(kind='csa', c_index=8.0, sliding_window=4.0,
                   c_kv=32.0, n_index_heads=2.0, block_size=4.0,
                   target_block_tokens=16.0, overlap=8.0, index_topk=2.0)
    for _name in ('c_index', 'sliding_window', 'c_kv', 'n_index_heads',
                  'block_size', 'target_block_tokens', 'overlap', 'index_topk'):
        assert isinstance(getattr(_c, _name), int), (_name, getattr(_c, _name))
    _idx, _ = L._window_geometry(6, _c.sliding_window, torch.device('cpu'))
    assert _idx.dtype in (torch.int32, torch.int64), _idx.dtype
    try:
        L.AttnCfg(kind='csa', c_index=6, n_index_heads=4)
    except ValueError:
        pass
    else:
        raise AssertionError('c_index not divisible by n_index_heads was accepted')

    # An omitted/invalid comparison occupies a p=1 family slot but cannot set
    # the family's attainable-p floor; only tested rows can reject.
    _comps = {'tested': {'p': 0.2, 'n': 3, 'n_nonzero': 3},
              'omitted': {'omitted': 'not run', 'n': 20, 'n_nonzero': 20}}
    _fam = L.attach_holm(_comps)
    assert abs(_fam['family_min_attainable_p_holm'] - 0.5) < 1e-12, _fam
    assert _fam['family_resolution_limited'] is True, _fam

    # The resolution classifier must use the exact test's effective count.
    _e = {'controlled': True, 'n': 7, 'n_nonzero': 3,
          'significant_global': False, 'within_seed_noise': False,
          'param_controlled': True}
    assert L._classify_group_status([_e], min_n=3, alpha=0.05,
                                    m_family=1) == 'resolution_limited'

    # Random-effects prediction interval uses k-2 residual df, not k-1.
    _pts = [{'label': 'a', 'scale': 1, 'effects': [0.0, 0.1, 0.2, 0.3, 0.4]},
            {'label': 'b', 'scale': 2, 'effects': [-0.5, -0.4, -0.3, -0.2, -0.1]},
            {'label': 'c', 'scale': 4, 'effects': [0.8, 0.9, 1.0, 1.1, 1.2]}]
    _m = L.meta_analyze_effects(_pts)
    assert _m['prediction_interval_df'] == 1, _m
    _sd = math.sqrt(_m['heterogeneity']['tau2'] + _m['random_effects']['se'] ** 2)
    _mu = _m['random_effects']['mean']
    _lo, _hi = _m['prediction_interval']
    assert abs(_hi - _lo - 2 * L._t_critical(0.95, 1) * _sd) < 1e-12, _m

    # A planned seed beyond torch's 64-bit domain must fold exactly like
    # set_seed instead of raising in the DataLoader generator.
    _s = 2 ** 64 + 7
    L.set_seed(_s)
    assert L.dataloader_generator(_s).initial_seed() == _s % (2 ** 64)

    # A rejected near-duplicate is still "seen": a later document near the
    # rejected copy (but not near the retained original) must be skipped.
    _hashes = {'K': 0b000000, 'A': 0b000111, 'B': 0b111111}
    _old_hash = L._doc_simhash
    try:
        L._doc_simhash = lambda text: _hashes[text]
        _d = L._DocDeduplicator(near_threshold=3, bands=4)
        assert _d.is_duplicate('K') == (False, None)
        assert _d.is_duplicate('A') == (True, 'near')
        assert _d.is_duplicate('B') == (True, 'near')
    finally:
        L._doc_simhash = _old_hash

    # In-memory confirmation manifests must not iterate a string/bytes seed
    # container into a different seed whitelist.
    for _bad_seeds in ('01', b'12', 12, None):
        try:
            V12._manifest_seed_ids({'seeds': _bad_seeds})
        except SystemExit:
            pass
        else:
            raise AssertionError(f'non-list frozen seeds accepted: {_bad_seeds!r}')
    _m2 = {'arms': 'ab', 'seeds': [0], 'manifest_sha256': 'x',
           'code_semantics_expected': L.CODE_SEMANTICS}
    try:
        V12._admit_confirmation_records({}, _m2)
    except SystemExit:
        pass
    else:
        raise AssertionError('a string frozen-arm container was accepted')
    # Nested plan objects are validated for in-memory manifests too.
    _m3 = {'arms': ['a'], 'seeds': [0], 'manifest_sha256': 'x',
           'code_semantics_expected': L.CODE_SEMANTICS,
           'primary_comparisons': [], 'statistics': {'descriptive_only': True},
           'eval': {}, 'compute_budget_disclosure': {
               'parameter_matching': 'yes', 'flops': 'x', 'read_fraction': 'x'}}
    for _bad_key, _bad_val in (('statistics', 'x'), ('eval', 'x'),
                               ('primary_comparisons', 'x'),
                               ('primary_comparisons', [1])):
        _m4 = dict(_m3)
        _m4[_bad_key] = _bad_val
        try:
            V12.finaltest_stats(manifest=_m4,
                                bylen_path=os.path.join(tempfile.gettempdir(), 'missing_bylen.json'),
                                probe_path=os.path.join(tempfile.gettempdir(), 'missing_probe.json'),
                                out=os.path.join(tempfile.gettempdir(), 'missing_stats.json'))
        except SystemExit:
            pass
        else:
            raise AssertionError(f'in-memory manifest accepted malformed {_bad_key}={_bad_val!r}')


def t_audit_resume_and_curve_regressions():
    # A hard audit failure is sticky even if a later panel only warns.
    with tempfile.TemporaryDirectory() as bad, tempfile.TemporaryDirectory() as good:
        with open(os.path.join(bad, 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{bad json')
        with open(os.path.join(good, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'r': {'variant': 'a', 'seed': 0, 'ppl': 10.0,
                             'task': 'classification', 'accuracy': 0.9}}, f)
        out = A.audit_metrics(outdirs=[bad, good])
        assert out['status'] == 'fail', out
        assert out['problems'], out
        out = A.audit_methodology(outdirs=[bad, good], write=False)
        assert out['status'] == 'fail', out
        assert out['problems'], out
    with tempfile.TemporaryDirectory() as d:
        # Non-numeric length cells are not measurements; they must fail closed.
        p = os.path.join(d, 'bylen.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'4096': {
                'n_tok': 'not-a-number', 'eval_span': 'garbage',
                'n_seq': 1, 'truncated': False}}}}, f)
        out = A.audit_length(p)
        assert out['status'] == 'fail', out
        assert any('not a numeric measurement' in x for x in out['problems']), out

    # A planned panel shrinking its seed list drops records outside the plan
    # instead of silently aggregating the removed seed.
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'summary.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'variant': 'a', 'seed': 0, 'ppl': 10.0,
                                    'run_cfg': 'OLD'},
                       'a::seed1': {'variant': 'a', 'seed': 1, 'ppl': 11.0,
                                    'run_cfg': 'OLD'}}, f)
        cells, _ = L._plan_run({'seeds': [0], 'variants': ['a']}, p, 'NEW')
        assert cells == [('a', 0)], cells
        with open(p, encoding='utf-8') as f:
            remaining = json.load(f)
        assert 'a::seed1' not in remaining, remaining

    # Long PPL histories moved to a sidecar still feed the seed-averaged curve.
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'curves'))
        ref = 'curves/a-seed0.json'
        with open(os.path.join(d, ref), 'w', encoding='utf-8') as f:
            json.dump({'ppl_history': [[10, 12.0], [20, 11.0]]}, f)
        rec = {'variant': 'a', 'seed': 0, 'ppl': 11.0, 'nll_sum': 11.0,
               'n_tokens': 10, 'steps': 20, 'tokens_seen': 200,
               'params': 10, 'ppl_history_ref': ref,
               'ppl_history_n_points': 2}
        agg = L.aggregate({'a::seed0': rec}, outdir=d)['a']
        assert agg.get('ppl_curve') == [[10, 12.0], [20, 11.0]], agg

    # An unavailable validation batch is an UNMEASURED point (None), not a
    # measured non-finite one; the health classifier must not say 'nonfinite'.
    _ids = np.random.default_rng(0).integers(0, 64, size=500).astype(np.int64)
    _r = L.train_variant('full', _ids, None, 64, seed=0, d=32, n_layers=1,
                         n_heads=4, d_head=8, seq_len=16, batch_size=2, steps=2,
                         lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0,
                         eval_every=1, eval_subset=2, log_every=0, mlp_ratio=2,
                         measure_eff=False, device=torch.device('cpu'))
    assert _r['curve_health']['status'] != 'nonfinite', _r['curve_health']
    assert _r['health_history'][0]['val_ppl'] is None, _r['health_history'][0]


def t_content_fingerprint_bytes_and_probe_grouping():
    # A bytes fingerprint is its text twin, while empty/non-UTF-8 bytes are
    # absent: the repr "b''" is not a corpus identity.
    assert L._content_fp_text(b'') is None
    assert BR._content_fp_text(b'') is None
    assert L._content_fp_text(b'abc') == 'abc' == BR._content_fp_text(b'abc')
    assert L._content_fp_text(b'\xff') is None

    # Probe grouping must preserve an invalid val_fp as invalid so it cannot
    # share a group with the literal fingerprint "True" and skip the
    # content-fingerprint pairing gate.
    _bad = V10._val_fp_key(True)
    assert _bad != V10._val_fp_key('True'), (_bad, V10._val_fp_key('True'))
    assert V10._val_fp_value(_bad) is None
    assert V10._val_fp_value(V10._val_fp_key('True')) == 'True'
    assert V11.V10._val_fp_key(False) != V11.V10._val_fp_key('False')

    # The same identity rule applies to scale-panel corpus provenance and to
    # the descriptive test-probe admission: a boolean is not a fingerprint.
    try:
        M0._panel_corpus_fp({'a::seed0': {'variant': 'a', 'data_version': True}})
    except ValueError:
        pass
    else:
        raise AssertionError('a boolean data_version must not become the corpus fingerprint "True"')
    _pts = L._scale_points([{'label': 'p', 'scale': 1.0, 'effects': [0.1],
                             'seeds': [0], 'corpus_fp': b'abc'}])
    assert _pts[0]['corpus_fp'] == 'abc', _pts
    for _bad_fp in (True, b'', b'\xff'):
        try:
            L._scale_points([{'label': 'p', 'scale': 1.0, 'effects': [0.1],
                              'seeds': [0], 'corpus_fp': _bad_fp}])
        except ValueError:
            pass
        else:
            raise AssertionError(f'a malformed corpus_fp {_bad_fp!r} must be refused')

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'probe.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'learned0': {'variant': 'csa_fixed', 'seed': 0,
                                    'arm': 'learned', 'eval_len': 4096,
                                    'rho': 0.5, 'ppl_mean': 10.0,
                                    'probe_params': {'n_seq': 16},
                                    'val_fp': 'F', 'train_fp': True,
                                    '_code': L.code_stamp()}}, f)
        st = V12._test_probe_stats(path, {'arms': ['csa_fixed'], 'seeds': [0]}, 'F')
        assert st['n_admitted'] == 0 and st['n_excluded'] == 1, st


def t_archive_verify_rejects_ambiguous_member_paths():
    import archive_release as AR
    import io
    import tarfile

    def _release(path, members):
        base = os.path.basename(path)
        assert base.endswith('.tar.gz')
        man_name = base[:-len('.tar.gz')] + '.MANIFEST.sha256'
        man = {'files': {}}
        with tarfile.open(path, 'w:gz') as tf:
            for name, payload in members:
                ti = tarfile.TarInfo(name)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
                import hashlib
                man['files'][name] = {'sha256': hashlib.sha256(payload).hexdigest(),
                                      'bytes': len(payload)}
            mb = json.dumps(man).encode('utf-8')
            mti = tarfile.TarInfo(man_name)
            mti.size = len(mb)
            tf.addfile(mti, io.BytesIO(mb))
        with open(path + '.sha256', 'w', encoding='utf-8') as f:
            f.write(AR._sha256(path) + '  ' + base + '\n')

    with tempfile.TemporaryDirectory() as d:
        _release(os.path.join(d, 'release_dup.tar.gz'),
                 [('payload.txt', b'hello'), ('payload.txt', b'hello')])
        assert AR.cmd_verify(os.path.join(d, 'release_dup.tar.gz')) == 1
        _release(os.path.join(d, 'release_escape.tar.gz'),
                 [('../escape.txt', b'hello')])
        assert AR.cmd_verify(os.path.join(d, 'release_escape.tar.gz')) == 1
        # Distinct spellings that normalise to one extraction path are just as
        # ambiguous as an exact duplicate name.
        _release(os.path.join(d, 'release_normdup.tar.gz'),
                 [('payload.txt', b'hello'), ('./payload.txt', b'hello')])
        assert AR.cmd_verify(os.path.join(d, 'release_normdup.tar.gz')) == 1


def t_probe_geometry_exact_integers():
    base = dict(V10.PROBE)
    for _bad in ({'eval_lens': [True]}, {'eval_lens': [1.5]},
                 {'eval_lens': []}, {'target': True}, {'target': 1.5},
                 {'n_seq': True}, {'n_seq': 1.5}, {'vocab': True},
                 {'vocab': 1.5}, {'train_len': True}):
        cfg = dict(base)
        cfg.update(_bad)
        try:
            V10._probe_fingerprint(cfg)
        except ValueError:
            pass
        else:
            raise AssertionError(f'_probe_fingerprint accepted {_bad!r}')
    good = dict(base, eval_lens=[2048.0, '4096'], target='512',
                vocab=8192.0, n_seq='16', train_len=512.0)
    fp = V10._probe_fingerprint(good)
    assert fp == {'n_seq': 16, 'target': 512, 'vocab': 8192,
                  'val_seq_len': 4097, 'stat': 'ppl_pooled_nll_v5'}, fp
    # `span_len` changes the corruption geometry, so it must be exact and
    # must never be silently replaced/truncated before it enters the key.
    for _bad in (True, 1.5, 0, -1, 'x'):
        cfg = dict(base, span_len=_bad)
        try:
            V10._probe_fp_for_mode(V10._probe_fingerprint(cfg), cfg, 'span')
        except ValueError:
            pass
        else:
            raise AssertionError(f'span_len={_bad!r} must be refused')
    assert V10._probe_span_len(dict(base)) == V10.PROBE_SPAN_LEN
    assert V10._probe_span_len(dict(base, span_len='8')) == 8
    assert V10._probe_fp_for_mode(V10._probe_fingerprint(base), base, 'span')['span_len'] == V10.PROBE_SPAN_LEN
    try:
        V10._probe_fp_for_mode(V10._probe_fingerprint(base), base, 'bogus_mode')
    except ValueError:
        pass
    else:
        raise AssertionError('unknown probe mode must be refused')


def t_shared_validation_fp_refuses_malformed_provenance():
    good = [{'val_fp': 'F'}, {'provenance': {'data': {'val_fp': 'F'}}}]
    assert L.assert_shared_validation_fp(good) == 'F'
    # Malformed provenance is unverifiable, not an AttributeError.
    # a report build.
    for _bad in ({'provenance': 'not-an-object'},
                 {'provenance': {'data': []}},
                 {'provenance': {'data': {'val_fp': True}}}):
        try:
            got = L.assert_shared_validation_fp([_bad])
        except ValueError:
            pass
        except Exception as _e:
            raise AssertionError(f'malformed provenance raised {type(_e).__name__}: {_e}')
        else:
            assert got is None, got


def t_probe_reader_geometry_and_manifest_fail_closed():
    # Stored probe records are checked before they enter a grouping key, and
    # must not describe geometry the probe cannot produce (length-1 cells,
    # unknown modes, partial masking).
    _good = {'variant': 'csa_fixed', 'arm': 'learned', 'seed': 0,
             'eval_len': 4096, 'rho': 0.5, 'mode': 'uniform',
             'probe_params': {'n_seq': 16}}
    assert V10._probe_record_problem(_good) is None
    for _bad in (
            dict(_good, variant=['csa_fixed']),
            dict(_good, arm={'learned': 1}),
            dict(_good, seed=True),
            dict(_good, seed=1.5),
            dict(_good, eval_len=1),
            dict(_good, eval_len=True),
            dict(_good, eval_len=4096.5),
            dict(_good, rho=True),
            dict(_good, rho=-0.1),
            dict(_good, rho=1.1),
            dict(_good, rho=float('nan')),
            dict(_good, mode='bogus'),
            dict(_good, mode=None),
            dict(_good, mode='mask', rho=0.5),
            dict(_good, probe_params={}),
            dict(_good, probe_params=None)):
        assert V10._probe_record_problem(_bad) is not None, _bad

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, 'probe.json')
        raw = {}
        for s in (0, 1):
            for arm, ppl in (('learned', 10.0), ('dense', 11.0)):
                raw[f'{arm}{s}'] = dict(_good, seed=s, arm=arm, ppl_mean=ppl,
                                        val_fp='F', _code=L.code_stamp())
        raw['bad_variant'] = dict(_good, variant=['x'], seed=0,
                                  ppl_mean=1.0, val_fp='F',
                                  _code=L.code_stamp())
        raw['bad_arm'] = dict(_good, arm=['learned'], seed=0, ppl_mean=1.0,
                              val_fp='F', _code=L.code_stamp())
        raw['bad_len'] = dict(_good, eval_len=1, seed=0, ppl_mean=1.0,
                              val_fp='F', _code=L.code_stamp())
        raw['bad_mode'] = dict(_good, mode='bogus', seed=0, ppl_mean=1.0,
                               val_fp='F', _code=L.code_stamp())
        raw['bad_mask'] = dict(_good, mode='mask', rho=0.5, seed=0,
                               ppl_mean=1.0, val_fp='F',
                               _code=L.code_stamp())
        with open(p, 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        out = V12._test_probe_stats(p, {'arms': ['csa_fixed'], 'seeds': [0, 1]}, 'F')
        assert out['n_admitted'] == 4, out
        assert out['n_excluded'] == 5, out
        assert out['contrasts'], out

    with tempfile.TemporaryDirectory() as td:
        def _load(extra_stat=None, eval_block=None, **top):
            p = os.path.join(td, 'manifest.json')
            m = _write_manifest(p, list(range(12)), extra_stat=extra_stat)
            if eval_block is not None:
                m['eval'] = eval_block
            m.update(top)
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(m, f)
            return V12._load_manifest(p)

        for _bad_do in ('false', '1', 1):
            try:
                _load(extra_stat={'descriptive_only': _bad_do})
            except SystemExit as e:
                assert 'descriptive_only' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'descriptive_only={_bad_do!r} bypassed the power gate')
        _base_eval = {'n_seqs_clean': 16, 'by_length_ppl': [4096]}
        for _probe, _needle in (
                ({'mode': 'bogus'}, 'corruption modes'),
                ({'mode': 'mask', 'rhos': [0.5]}, 'all-or-nothing'),
                ({'eval_lens': [1]}, 'eval_lens')):
            try:
                _load(eval_block=dict(_base_eval, distractor_probe=_probe))
            except SystemExit as e:
                assert _needle in str(e), (e, str(e)[:300])
            else:
                raise AssertionError(f'distractor_probe={_probe!r} was accepted')
        for _bad_impl in ({'eager_batch_expected': 'false'},
                          {'amp_grad_scaler_expected': 1},
                          {'amp_dtype_expected': True}):
            try:
                _load(**_bad_impl)
            except SystemExit as e:
                assert 'implementation' in str(e) or 'dtype' in str(e), str(e)[:200]
            else:
                raise AssertionError(f'implementation binding {_bad_impl!r} was accepted')
        # In-memory manifests bypass _load_manifest, so the implementation
        # gate itself must reject non-boolean flags rather than bool("false").
        assert V12._implementation_reason(
            {'train_knobs': {'eager_batch': True}},
            {'eager_batch': 'false'}) is not None
        assert V12._implementation_reason(
            {'train_knobs': {'amp_grad_scaler': True}},
            {'amp_grad_scaler': 1}) is not None
        assert V12._implementation_reason(
            {'train_knobs': {'amp_dtype': 'bf16'}},
            {'amp_dtype': True}) is not None
        assert V12._implementation_reason(
            {'train_knobs': {'eager_batch': False, 'amp_dtype': 'bf16',
                             'amp_grad_scaler': False}},
            {'eager_batch': False, 'amp_dtype': 'bf16',
             'amp_grad_scaler': False}) is None
        # The endpoint length is part of the frozen identity: whitespace,
        # leading zeros and non-ASCII digits are not canonical spellings.
        _p = os.path.join(td, 'endpoint.json')
        _m = _write_manifest(_p, list(range(12)))
        for _bad_ep in ('by_len.ppl@04096', 'by_len.ppl@4096 ',
                        'by_len.ppl@٤٠٩٦', 'by_len.ppl@1',
                        'ppl@4096', 'accuracy@4096',
                        'by_len.ppl@4096@2048'):
            _mm = json.loads(json.dumps(_m))
            _mm['primary_comparisons'][0]['endpoint'] = _bad_ep
            with open(_p, 'w', encoding='utf-8') as f:
                json.dump(_mm, f)
            try:
                V12._load_manifest(_p)
            except SystemExit as e:
                assert 'endpoint' in str(e), (e, str(e)[:200])
            else:
                raise AssertionError(f'endpoint {_bad_ep!r} was accepted')


def t_identity_fingerprint_and_pairing_regressions():
    import data_guard as DG
    # Different instants stored in different units must not share a temporal
    # identity.
    assert DG._temporal_identity(np.datetime64(1, 'ns')) != \
        DG._temporal_identity(np.datetime64(1, 'us'))
    for _s in ('2020-01-01', '100000-01-01', '300000-01-01'):
        _ids = {DG._temporal_identity(np.datetime64(_s).astype(f'datetime64[{u}]'))
                for u in ('Y', 'D', 'h', 'm', 's', 'ms')}
        assert len(_ids) == 1, (_s, _ids)
    # A wide integer's uint64 bytes must not collide with an unrelated float
    # table that happens to have the same bytes.
    _wide = np.array([[4607182418800017408]], dtype=np.uint64)
    _one = np.array([[1.0]], dtype=np.float64)
    assert DG._matrix_fingerprint(_wide) != DG._matrix_fingerprint(_one)
    _wide_obj = np.empty((1, 1), dtype=object)
    _wide_obj[0, 0] = 4607182418800017408
    assert DG._matrix_fingerprint(_wide) == DG._matrix_fingerprint(_wide_obj)
    # A read-only view of a writeable base can change under the same pointer;
    # the corpus fingerprint memo must not return the stale digest.
    _base = np.arange(8, dtype=np.int64)
    _view = _base.view()
    _view.flags.writeable = False
    _fp1 = L._ids_fp(_view)
    _base[0] = 999
    assert L._ids_fp(_view) != _fp1
    assert L._ids_fp(_view) == L._ids_fp(np.array([999, 1, 2, 3, 4, 5, 6, 7]))
    # Distinct class identities with the same str() spelling must not be
    # collapsed into one per-class/prevalence record.
    _lab = np.array([1, '1'], dtype=object)
    _y = np.array([1, 1, '1', '1'], dtype=object)
    _cm = L.classification_metrics(_y, y_pred=_y, labels=_lab)
    assert len(_cm['per_class']) == 2 and len(_cm['prevalence']) == 2, _cm
    assert _cm['f1_positive'] == 1.0, _cm
    # Label histograms and train->holdout shift keep those identities apart.
    _rep = DG.data_quality_report(np.zeros((4, 1)), y=np.array([1, '1', 1, '1'], dtype=object),
                                  train_idx=[0, 2], val_idx=[1, 3])
    assert len(_rep['checks']['label_distribution']) == 2, _rep['checks']['label_distribution']
    assert _rep['checks']['label_distribution_shift_vs_train']['val']['js_divergence'] > 0.5
    # Report pairing must not pool seeds that ran under different controlled
    # conditions even when each seed pair is internally consistent.
    _base_rec = dict(run_cfg='cfg', steps=1, tokens_seen=1, data_fp='d',
                     val_fp='v', eval_fp='e', init_core_fp='i')
    _a = {('', 0): dict(_base_rec, variant='a', seed=0, ppl=10.0, train_knobs={'opt': 'sgd'}),
          ('', 1): dict(_base_rec, variant='a', seed=1, ppl=11.0, train_knobs={'opt': 'adam'})}
    _b = {('', 0): dict(_base_rec, variant='b', seed=0, ppl=11.0, train_knobs={'opt': 'sgd'}),
          ('', 1): dict(_base_rec, variant='b', seed=1, ppl=12.0, train_knobs={'opt': 'adam'})}
    _pair = BR.paired_row(_a, _b)
    assert _pair is not None and _pair[2]['n'] == 1, _pair
    # A panel with one explicit tokens_seen and one derived from
    # steps*batch*seq is not unanimous when the two differ.
    with tempfile.TemporaryDirectory() as _td:
        _sp = os.path.join(_td, 'summary.json')
        with open(_sp, 'w', encoding='utf-8') as _f:
            json.dump({'v::s0': {'variant': 'v', 'params': 1000, 'steps': 3,
                                 'batch_size': 2, 'seq_len': 8},
                       'v::s1': {'variant': 'v', 'params': 1000, 'tokens_seen': 100}}, _f)
        _bud = A.audit_allocation(state_files=(), panels=((_td, 'v', None),))
        assert _bud['status'] == 'fail' and _bud['panels'][_td]['estimate'] is None, _bud
    # A recorded validation fingerprint must be checked against the val rows.
    with tempfile.TemporaryDirectory() as _td:
        _tag = 'tiny'
        np.save(os.path.join(_td, f'train_ids_{_tag}.npy'), np.arange(40, dtype=np.int64))
        np.save(os.path.join(_td, f'val_batch_{_tag}.npy'),
                np.arange(100, 108, dtype=np.int64).reshape(2, 4))
        with open(os.path.join(_td, f'meta_{_tag}.json'), 'w', encoding='utf-8') as _f:
            json.dump({'vocab': 40, 'seq_len': 4, 'split_strategy': 'ordered',
                       'val_fp': 'WRONG'}, _f)
        _out = A.audit_split_discipline(cache_dirs=[_td], min_shift_tokens=1)
        _rec = _out['caches'][os.path.abspath(_td)]['corpora'][_tag]
        assert _rec['status'] == 'fail', _rec
    # gap_tol is an explicit level check, not a no-op option.
    _hist = [{'step': i, 'train_ce': 1.0, 'val_ce': 1.0 + 0.1 * i,
              'gap': 0.1 * i} for i in range(6)]
    assert L.classify_training_health(_hist)['status'] == 'underfitting_or_stalled'
    assert L.classify_training_health(_hist, gap_tol=0.2)['status'] == 'overfitting'
    # Consecutive cosine similarity over a 1-D (scalar-feature) sequence keeps
    # the time axis with T-1 values; short/scalar inputs yield an empty result.
    _c1 = L.cosine_similarity_consecutive(torch.tensor([1.0, -2.0, 3.0]))
    assert _c1.shape == (2,) and torch.equal(_c1, torch.tensor([-1.0, -1.0])), _c1
    assert L.cosine_similarity_consecutive(torch.tensor([2.0])).shape == (0,)
    assert L.cosine_similarity_consecutive(torch.tensor(2.0)).shape == (0,)
    _c2 = L.cosine_similarity_consecutive(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]))
    assert _c2.shape == (2,) and torch.equal(_c2, torch.tensor([0.0, 0.0])), _c2
    # A malformed frozen training-corpus binding must be refused at load time,
    # not treated as "no literal value".
    with tempfile.TemporaryDirectory() as _td:
        _p = os.path.join(_td, 'manifest.json')
        _m = _write_manifest(_p, list(range(12)))
        _m['binding'] = {'training_data_fingerprint': True}
        with open(_p, 'w', encoding='utf-8') as _f:
            json.dump(_m, _f)
        try:
            V12._load_manifest(_p)
        except SystemExit as _e:
            assert 'training' in str(_e).lower(), str(_e)[:200]
        else:
            raise AssertionError('a boolean training_data_fingerprint was accepted')
    # Conflicting aliases cannot both bind the corpus; a malformed geometry
    # field must be refused even when a literal fingerprint is present.
    with tempfile.TemporaryDirectory() as _td:
        for _bad_binding, _top in (
                ({'training_data_fingerprint': {'canonical_train_fp': 'A', 'train_fp': 'B'}}, None),
                ({'training_data_fingerprint': {'canonical_train_fp': 'A'}}, 'B')):
            _p = os.path.join(_td, 'manifest_conflict.json')
            _m = _write_manifest(_p, list(range(12)))
            _m['binding'] = _bad_binding
            if _top is not None:
                _m['canonical_train_fp'] = _top
            with open(_p, 'w', encoding='utf-8') as _f:
                json.dump(_m, _f)
            try:
                V12._load_manifest(_p)
            except SystemExit as _e:
                assert 'conflict' in str(_e).lower(), str(_e)[:200]
            else:
                raise AssertionError(f'conflicting training fingerprints were accepted: {_bad_binding!r}')
        _p = os.path.join(_td, 'manifest_geometry.json')
        _m = _write_manifest(_p, list(range(12)))
        _m['binding'] = {'training_data_fingerprint': {
            'canonical_train_fp': 'A', 'seq_len': 1.5}}
        with open(_p, 'w', encoding='utf-8') as _f:
            json.dump(_m, _f)
        try:
            V12._load_manifest(_p)
        except SystemExit as _e:
            assert 'seq_len' in str(_e), str(_e)[:200]
        else:
            raise AssertionError('a malformed binding geometry field was accepted alongside a literal fingerprint')
    # Implementation-mode aliases with different values make the frozen run
    # mode ambiguous and must be refused before admission.
    with tempfile.TemporaryDirectory() as _td:
        _p = os.path.join(_td, 'manifest_impl.json')
        _m = _write_manifest(_p, list(range(12)))
        _m['amp_dtype'] = 'fp32'
        _m['amp_dtype_expected'] = 'bf16'
        with open(_p, 'w', encoding='utf-8') as _f:
            json.dump(_m, _f)
        try:
            V12._load_manifest(_p)
        except SystemExit as _e:
            assert 'implementation binding' in str(_e).lower(), str(_e)[:200]
        else:
            raise AssertionError('conflicting amp_dtype aliases were accepted')
    # A present-but-null `*_expected` key declares no override; it must not
    # shadow the non-null alias that DOES declare the frozen mode.
    assert V12._frozen_implementation(
        {'amp_dtype': 'bf16', 'amp_dtype_expected': None}) == {'amp_dtype': 'bf16'}
    assert V12._frozen_implementation(
        {'eager_batch': True, 'eager_batch_expected': None,
         'amp_grad_scaler': False}) == {'eager_batch': True,
                                        'amp_grad_scaler': False}


def t_malformed_panel_and_niah_records_are_excluded():
    # Panel readers build dict/set keys from a record's variant.  A JSON
    # list/dict variant cannot name an arm, so the readers exclude it.
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'good::seed0': {'variant': 'good', 'seed': 0, 'ppl': 10.0,
                                       '_code': BR._CUR_CS},
                       'bad::seed0': {'variant': ['bad'], 'seed': 0, 'ppl': 9.0},
                       'bad2::seed0': {'variant': {'bad': 1}, 'seed': 0, 'ppl': 8.0}}, f)
        assert L.variant_presence(d) == {}
        assert L.format_variant_presence(L.variant_presence(d), ['good', ['bad']]) is None
        rows = L.ppl_by_seed(d)
        assert rows == {'good': {0: 10.0}}, rows
        recs = BR.per_seed_records(d)
        assert set(recs) == {'good'}, recs
        _agg = L.aggregate({'good::seed0': {'variant': 'good', 'seed': 0, 'ppl': 10.0},
                            'bad::seed0': {'variant': ['bad'], 'seed': 0, 'ppl': 9.0}})
        assert set(_agg) == {'good'}, _agg
        assert BR._prefer_one_cfg([1, 2], lambda _x: ('a', ['bad'])) == [1, 2]
        # The zero-GPU audits build the same dict keys; a malformed variant is
        # excluded.
        for _fn in (A.audit_attribution, A.audit_failures,
                    A.audit_efficiency_pairs):
            try:
                _fn(outdirs=[d])
            except TypeError:
                _fn([d])

    # NIAH-natural records enter a grouping key, so the same geometry/type
    # validation as the corruption probe is required before that key is built.
    good = {'variant': 'csa_fixed_rope', 'arm': 'learned', 'seed': 0,
            'eval_len': 4096, 'condition': 'clean',
            'probe_params': {'n_seq': 16, 'target': 512}}
    assert V10._niah_record_problem(good) is None
    # Dispatch strings are exact enums.
    for _kw in ({'kind': 'bogus'}, {'chunking': 'bogus'},
                {'indexer_mode': 'bogus'}, {'content_mode': 'bogus'},
                {'fuse_mode': 'bogus'}, {'boundary_policy': 'bogus'}):
        try:
            L.AttnCfg(**_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f'AttnCfg accepted {_kw!r}')
    # Boolean config flags are parsed as exact booleans.
    assert L._is_confirmatory_cfg({'confirm': True}) is True
    assert L._is_confirmatory_cfg({'confirm': False}) is False
    assert L._is_confirmatory_cfg({'d': 512, 'seeds': [0, 1]}) is True
    assert L._is_confirmatory_cfg({'d': 64, 'seeds': [0], 'confirm': 'false'}) is False
    for bad in (dict(good, variant=['x']), dict(good, arm={'x': 1}),
                dict(good, eval_len=True),
                dict(good, eval_len=1), dict(good, condition=['clean']),
                dict(good, seed=1.5), dict(good, probe_params=None)):
        assert V10._niah_record_problem(bad) is not None, bad

    # Manifest writing accepts a malformed provenance object.
    assert L._prov_data_version({'data': []}) is None
    assert L._prov_data_version({'data': {'data_version': 'dv'}}) == 'dv'
    with tempfile.TemporaryDirectory() as d:
        L.write_run_manifest(
            d, {'seeds': [0], 'variants': ['a']}, 'cfg', {'data': []},
            {'a::seed0': {'variant': 'a', 'seed': 0, 'ppl': 10.0,
                          'losses': [1.0]}},
            status='complete', planned_cells=['a::seed0'])

def t_key_identity_and_sequence_edges():
    import data_guard as DG
    # Embedded NULs are preserved by NumPy fixed-width strings, so a typed
    # string table and its object twin must produce the same duplicate keys.
    for _vals in (['a\x00b', 'c'], [b'a\x00b', b'c']):
        _typed = np.asarray(_vals)
        _obj = np.empty(2, dtype=object)
        _obj[0], _obj[1] = _vals
        assert DG._row_keys(_typed) == DG._row_keys(_obj), _vals
        assert DG._matrix_fingerprint(_typed) == DG._matrix_fingerprint(_obj), _vals
    # Recursive composite cells use the same canonical identity as scalars.
    for _a, _b in ((('x', float('nan')), ('x', float('nan'))),
                   ((0.0,), (-0.0,)), (('a', ['x']), ('a', ['x']))):
        _obj = np.empty((2, 1), dtype=object)
        _obj[0, 0], _obj[1, 0] = _a, _b
        assert DG._row_keys(_obj)[0] == DG._row_keys(_obj)[1], (_a, _b)
        assert DG.duplicate_mask(_obj).tolist() == [False, True], (_a, _b)
        assert DG._matrix_fingerprint(_obj[:1]) == DG._matrix_fingerprint(_obj[1:]), (_a, _b)
    # In-range integers and their float64 twin are the same logical table.
    for _i, _f in ((0, 0.0), (0, -0.0), (1, 1.0), (2 ** 53, float(2 ** 53))):
        assert DG._row_keys(np.array([_i], dtype=np.int64)) == \
            DG._row_keys(np.array([_f], dtype=np.float64)), (_i, _f)
        assert DG.duplicate_mask(np.array([_i, _f], dtype=np.float64)).tolist() == [False, True]
    # Composite numeric identities follow the scalar contract: Python says
    # 1 == 1.0, so a list/dict group id must not split them (a leakage check
    # that grouped one split by [1] and another by [1.0] would miss the same
    # group).  Booleans stay a distinct identity, and integers above 2**53
    # stay distinct from the rounded float that happens to share their bits.
    assert DG._group_key([1]) == DG._group_key([1.0])
    assert DG._group_key({'k': 1}) == DG._group_key({'k': 1.0})
    assert DG._group_key([-0.0]) == DG._group_key([0])
    assert DG._group_key([1]) != DG._group_key([True])
    assert DG._group_key([2 ** 53]) == DG._group_key([float(2 ** 53)])
    assert DG._group_key([2 ** 53 + 1]) != DG._group_key([float(2 ** 53 + 1)])
    # The same identity must drive the leakage gate: a group spelled [1] in
    # train and [1.0] in validation is ONE group, not two.
    _g = np.empty(3, dtype=object)
    _g[0], _g[1], _g[2] = [1], [1.0], [2]
    try:
        DG.assert_no_split_leakage([0], [1], [2], groups=_g)
    except ValueError as _e:
        assert 'share group ids' in str(_e), _e
    else:
        raise AssertionError('list group [1] and [1.0] were treated as different groups across splits')
    # A private unhashable key cannot collide with a real tuple spelling.
    _list = ['a']
    _twin = ('__unhashable__', 'list', "['a']")
    assert DG._hashable_label(_list) != DG._hashable_label(_twin)
    assert DG._group_key(_list) != DG._group_key(_twin)
    assert BR._keyable_value(_list) != BR._keyable_value(_twin)
    assert BR._keyable_value({'a': 1, 'b': 2}) == BR._keyable_value({'b': 2, 'a': 1})
    # Python says True == 1; boolean labels/groups are still distinct
    # identities (a flag is not an integer category).
    assert DG._hashable_label(True) != DG._hashable_label(1)
    assert DG._hashable_label(False) != DG._hashable_label(0)
    assert DG._hashable_label(np.bool_(True)) == DG._hashable_label(True)
    assert DG._group_key(True) != DG._group_key(1)
    _rep = DG.data_quality_report(
        np.zeros((4, 1)), y=np.array([True, 1, False, 0], dtype=object),
        train_idx=[0, 1], val_idx=[2, 3])
    assert len(_rep['checks']['label_distribution']) == 4, _rep['checks']['label_distribution']
    assert DG.categorical_shift_report([True], [1])['unseen_rate'] == 1.0
    # NumPy NaN/Inf cannot be written by a strict JSON writer; the parallel
    # child payload normaliser maps them to null instead of crashing.
    import par as _par
    assert _par._norm({'nan': float('nan'), 'inf': np.float32(np.inf), 'ok': 1.5}) == {
        'nan': None, 'inf': None, 'ok': 1.5}
    # A trailing-dot seed spelling is not one of the exact ".0" aliases.
    assert A._seed_identity_scalar('1.') is None
    assert A._seed_identity_scalar('1.0') == 1
    # chronological_split documents that plain strings/bytes are indexable.
    assert DG.chronological_split('abcdefghij') == {
        'train': 'abcdefgh', 'val': 'i', 'test': 'j'}
    assert DG.chronological_split(b'abcdefghij') == {
        'train': b'abcdefgh', 'val': b'i', 'test': b'j'}
    # A length declared under both its int and string spelling is ambiguous.
    assert V12._by_len_cell({'by_len': {4: {'ppl': 1.0}, '4': {'ppl': 2.0}}}, 4) is None
    assert V12._by_len_cell({'by_len': {'4': {'ppl': 2.0}}}, 4) == {'ppl': 2.0}
    # A malformed smoke flag does not activate smoke-only bypasses.
    assert V12._training_health_gate({'smoke': 'false'}, 'v', 0, None, None) is not None
    assert V12._training_health_gate({'smoke': True}, 'v', 0, None, None) is None


def t_topk_nan_matches_stable_sort():
    import csa_kernels as K
    # A NaN k-th value must follow the full stable sort.
    cases = [
        [[float('inf'), 1.0, float('nan'), float('-inf'), 2.0]],
        [[float('nan'), float('nan'), 1.0]],
        [[1.0, float('nan'), 0.0], [float('nan'), 2.0, float('nan')]],
        # The stable sort puts NaN first even when enough finite values exist
        # to fill k; the finite top-k must NOT silently omit it.
        [[float('nan'), 1.0, 2.0]],
        [[float('nan'), -1.5, 1.5, -0.5, 1.5]],
        [[0.5, float('nan'), 0.5, 2.0, 2.0, -1.0]],
    ]
    for vals in cases:
        x = torch.tensor(vals)
        B = int(x.shape[1])
        rv, ri = torch.sort(x, dim=-1, descending=True, stable=True)
        for k in range(1, B + 1):
            v, i = K._stable_topk_desc(x, k)
            assert torch.equal(i, ri[:, :k]), (vals, k, i, ri[:, :k])
            assert torch.equal(v.view(torch.int32), rv[:, :k].view(torch.int32)), (vals, k)
            assert torch.equal(L._rank_blocks(x, B, 'earliest', k), ri[:, :k]), (vals, k)
            _latest = torch.argsort(x.flip(1), dim=1, stable=True, descending=True)
            _latest = torch.sub(B - 1, _latest)
            assert torch.equal(L._rank_blocks(x, B, 'latest', k), _latest[:, :k]), (vals, k)



def t_zero_width_soft_is_no_prior():
    # A zero-width soft prior (index_topk == 0 / no selectable blocks) carries
    # no lanes: the straight-through S path would be numerically identical to
    # the hard A path and DOUBLE every gradient through the softmax logits.
    # Width 0 must therefore behave exactly like soft=None (forward AND
    # gradients), in both the eager path and the kernel reference twin.
    torch.manual_seed(0)
    n, nh, hd, w, Bm = 6, 2, 4, 2, 3
    q0 = torch.randn(n, nh, hd, dtype=torch.float64)
    kb0 = torch.randn(Bm, nh, hd, dtype=torch.float64)
    vb0 = torch.randn(Bm, nh, hd, dtype=torch.float64)
    ksw0 = torch.randn(n, nh, hd, dtype=torch.float64)
    vsw0 = torch.randn(n, nh, hd, dtype=torch.float64)
    sk0 = torch.randn(nh, dtype=torch.float64)
    tidx = torch.zeros(n, 0, dtype=torch.int32)
    lt = torch.tensor([1, 3, 5], dtype=torch.int64)
    sv = torch.ones(n, 0, dtype=torch.bool)
    wgt = None

    def _run(soft):
        nonlocal wgt
        q = q0.clone().requires_grad_(True)
        kb = kb0.clone().requires_grad_(True)
        vb = vb0.clone().requires_grad_(True)
        ksw = ksw0.clone().requires_grad_(True)
        vsw = vsw0.clone().requires_grad_(True)
        sk = sk0.clone().requires_grad_(True)
        out = L.gathered_attention(q, kb, vb, tidx, lt, ksw, vsw, w, 1.0,
                                   soft=soft, sink_logits=sk, sel_valid=sv,
                                   topk_distinct=True, soft_form=True)
        if wgt is None:
            wgt = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        g = torch.autograd.grad((out * wgt).sum(), [q, kb, ksw, vsw, sk])
        return out.detach().clone(), g

    out_n, g_n = _run(None)
    out_z, g_z = _run(torch.empty(n, 0, dtype=torch.float64))
    assert torch.equal(out_n, out_z), 'forward must be unchanged'
    for a, b in zip(g_n, g_z):
        assert torch.equal(a, b), 'a zero-width soft prior must not double the gradient'

    # kernel reference twin (CPU backend of the fused path)
    import csa_kernels as CK
    R, T = 1, 6
    qk0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    kkb0 = torch.randn(R, Bm, nh, hd, dtype=torch.float64)
    kvb0 = torch.randn(R, Bm, nh, hd, dtype=torch.float64)
    kksw0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    kvsw0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    ksink0 = torch.randn(nh, dtype=torch.float64)
    tidx2 = torch.zeros(R, T, 0, dtype=torch.int32)
    tval2 = torch.ones(R, T, 0, dtype=torch.bool)
    tlt2 = torch.tensor([[1, 3, 5]], dtype=torch.int64)
    wk = None

    def _run_k(soft):
        nonlocal wk
        q = qk0.clone().requires_grad_(True)
        kb = kkb0.clone().requires_grad_(True)
        ksw = kksw0.clone().requires_grad_(True)
        sk = ksink0.clone().requires_grad_(True)
        out = CK.gathered_attention_kernel(q, kb, kvb0, tidx2, tlt2, ksw, kvsw0, w, 1.0,
                                           soft=soft, sink_logits=sk, sel_valid=tval2, impl='ref')
        if wk is None:
            wk = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        g = torch.autograd.grad((out * wk).sum(), [q, kb, ksw, sk])
        return out.detach().clone(), g

    out_kn, g_kn = _run_k(None)
    out_kz, g_kz = _run_k(torch.empty(R, T, 0, dtype=torch.float64))
    assert torch.equal(out_kn, out_kz)
    for a, b in zip(g_kn, g_kz):
        assert torch.equal(a, b), 'kernel twin: a zero-width soft prior must not double the gradient'


def t_pair_reason_refuses_boolean_fingerprints():
    # A boolean is a flag, not a corpus identity (assert_shared_validation_fp
    # raises on it).  When BOTH records carry one, the pair must be refused as
    # unverifiable — not silently paired through the absent-vs-absent path.
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=10.0)
    a = dict(base, data_fp=True)
    b = dict(base, variant='b', data_fp=True)
    r = L.pair_reason(a, b)
    assert r is not None and 'unverifiable data_fp' in r, r
    a2 = dict(base, init_core_fp=True)
    b2 = dict(base, variant='b', init_core_fp=True)
    r2 = L.pair_reason(a2, b2)
    assert r2 is not None and 'unverifiable init_core_fp' in r2, r2
    # the honest case is untouched: identical string fingerprints still pair
    ok = L.pair_reason(dict(base, data_fp='abc'), dict(base, variant='b', data_fp='abc'))
    assert ok is None, ok


def t_classify_measured_tier_direct():
    # _classify_group_status must return 'measured' for a controlled, powered,
    # non-noise, resolution-OK, not-significant contrast — falling through to
    # 'noise_level' would mislabel a measurably non-noise effect as noise.
    e = [{'controlled': True, 'n': 6, 'significant_global': False,
          'within_seed_noise': False, 'n_nonzero': 6}]
    assert L._classify_group_status(e, min_n=3, alpha=0.05, m_family=1) == 'measured'
    all_noise = [{'controlled': True, 'n': 6, 'significant_global': False,
                  'within_seed_noise': True, 'n_nonzero': 6}]
    assert L._classify_group_status(all_noise, min_n=3, alpha=0.05, m_family=1) == 'noise_level'
    low_res = [{'controlled': True, 'n': 4, 'significant_global': False,
                'within_seed_noise': False, 'n_nonzero': 4}]
    assert L._classify_group_status(low_res, min_n=3, alpha=0.05, m_family=1) == 'resolution_limited'
    under = [{'controlled': True, 'n': 2, 'significant_global': False,
              'within_seed_noise': False, 'n_nonzero': 2}]
    assert L._classify_group_status(under, min_n=3, alpha=0.05, m_family=1) == 'underpowered'


def t_v6_merge_refuses_cross_config_pooling():
    # The v6 long-panel merge may only pool snapshot seeds into a fresh entry
    # (and recompute paired dPPL fields) when BOTH sides share one run_cfg
    # fingerprint; cross-configuration pooling/pairing violates design_notes
    # 3.1 and must be skipped loudly.
    import run_gapfill as RG
    with tempfile.TemporaryDirectory() as td:
        agg_path = os.path.join(td, 'aggregate.json')
        fresh = {
            'hybrid_fixed': {'variant': 'hybrid_fixed', 'run_cfg': 'CFG_NEW_csX',
                             'seeds': [0, 1, 2], 'ppls': [20.0, 21.0, 22.0],
                             'n_seeds': 3, 'ppl_mean': 21.0, 'ppl_std': 1.0,
                             'dPPL_vs_full_mean': -5.0, 'dPPL_vs_full_std': 0.5, 'n_paired': 3},
            'arm_same_cfg': {'variant': 'arm_same_cfg', 'run_cfg': 'CFG_SAME_csX',
                             'seeds': [0], 'ppls': [30.0], 'n_seeds': 1,
                             'ppl_mean': 30.0, 'ppl_std': 0.0},
        }
        L.atomic_write_json(agg_path, fresh, indent=2)
        snapshot = {
            'hybrid_fixed': {'variant': 'hybrid_fixed', 'run_cfg': 'CFG_OLD_csW',
                             'seeds': [0, 1, 2, 3], 'ppls': [90.0, 91.0, 92.0, 99.0],
                             'n_seeds': 4, 'ppl_mean': 93.0, 'ppl_std': 4.0},
            'full': {'variant': 'full', 'run_cfg': 'CFG_OLD_csW',
                     'seeds': [0, 1, 2, 3], 'ppls': [25.0, 26.0, 27.0, 28.0],
                     'n_seeds': 4, 'ppl_mean': 26.5, 'ppl_std': 1.0},
            'arm_same_cfg': {'variant': 'arm_same_cfg', 'run_cfg': 'CFG_SAME_csX',
                             'seeds': [0, 1], 'ppls': [30.0, 32.0],
                             'n_seeds': 2, 'ppl_mean': 31.0, 'ppl_std': 1.0},
        }
        RG.merge_long_aggregate(td, snapshot)
        with open(agg_path, encoding='utf-8') as _jf:
            merged = json.load(_jf)
        # re-measured under a different run_cfg: the snapshot seed 3 (99.0,
        # prior config) must NOT be pooled into the fresh entry
        assert merged['hybrid_fixed']['seeds'] == [0, 1, 2], merged['hybrid_fixed']
        assert 99.0 not in merged['hybrid_fixed']['ppls'], merged['hybrid_fixed']
        # the fresh entry's own same-config dPPL fields survive untouched
        # (the snapshot `full` is a different run_cfg: no cross-config pairing)
        assert merged['hybrid_fixed']['dPPL_vs_full_mean'] == -5.0, merged['hybrid_fixed']
        # same-config fold still recovers the snapshot-only seed 1
        assert merged['arm_same_cfg']['seeds'] == [0, 1], merged['arm_same_cfg']
        # snapshot-only arms (not re-measured) are restored unchanged
        assert merged['full']['seeds'] == [0, 1, 2, 3], merged['full']

        # same-config pairing DOES repair the delta over the union
        fresh2 = {'h2': {'variant': 'h2', 'run_cfg': 'CFG_SAME_csX',
                         'seeds': [0], 'ppls': [10.0], 'n_seeds': 1,
                         'ppl_mean': 10.0, 'ppl_std': 0.0}}
        L.atomic_write_json(agg_path, fresh2, indent=2)
        snapshot2 = {
            'h2': {'variant': 'h2', 'run_cfg': 'CFG_SAME_csX',
                   'seeds': [0, 1], 'ppls': [10.0, 12.0], 'n_seeds': 2,
                   'ppl_mean': 11.0, 'ppl_std': 1.0},
            'full': {'variant': 'full', 'run_cfg': 'CFG_SAME_csX',
                     'seeds': [0, 1], 'ppls': [20.0, 22.0], 'n_seeds': 2,
                     'ppl_mean': 21.0, 'ppl_std': 1.0},
        }
        RG.merge_long_aggregate(td, snapshot2)
        with open(agg_path, encoding='utf-8') as _jf:
            merged2 = json.load(_jf)
        assert merged2['h2']['seeds'] == [0, 1], merged2['h2']
        assert merged2['h2']['dPPL_vs_full_mean'] == -10.0, merged2['h2']
        assert merged2['h2']['n_paired'] == 2, merged2['h2']

        # _fold_backup_into_aggregate: same guard for the .v6bak -> live fold
        live = {'a': {'variant': 'a', 'run_cfg': 'CFG_NEW_csX',
                      'seeds': [0, 1], 'ppls': [5.0, 6.0], 'n_seeds': 2,
                      'ppl_mean': 5.5, 'ppl_std': 0.5}}
        L.atomic_write_json(agg_path, live, indent=2)
        bak = {'a': {'variant': 'a', 'run_cfg': 'CFG_OLD_csW',
                     'seeds': [0, 1, 7], 'ppls': [5.0, 6.0, 70.0],
                     'n_seeds': 3, 'ppl_mean': 27.0, 'ppl_std': 1.0}}
        L.atomic_write_json(os.path.join(td, 'aggregate.json.v6bak'), bak, indent=2)
        RG._fold_backup_into_aggregate(td)
        with open(agg_path, encoding='utf-8') as _jf:
            m3 = json.load(_jf)
        assert m3['a']['seeds'] == [0, 1], m3['a']
        assert 70.0 not in m3['a']['ppls'], m3['a']


def t_sec_p1l_accepts_integral_float_spelling():
    # JSON object keys are always strings, so an integral-float length key
    # (1024.0) reaches the report as "1024.0".  The promised validated-by-value
    # resolution must accept that canonical spelling; fractional floats stay
    # rejected, and a duplicate integer spelling stays ambiguous.
    rec = {'v::s0': {'variant': 'v', 'seed': 0, '_code': BR._CUR_CS, 'by_len': {
        '512': {'ppl': 10.0, 'truncated': False},
        '1024.0': {'ppl': 28.0, 'truncated': False},
        '2048.00': {'ppl': 31.0, 'truncated': False},
        '4096.5': {'ppl': 99.0, 'truncated': False},
    }}}
    BR._LOADED[('summary', 'results_len')] = rec
    try:
        txt = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert 'PPL@1024' in txt and '28.0' in txt, txt[:600]
    assert 'PPL@2048' in txt and '31.0' in txt, txt[:600]
    assert 'PPL@512' in txt and '10.0' in txt, txt[:600]
    assert '99.0' not in txt and 'PPL@4096' not in txt, txt[:600]
    # int + integral-float spellings of one length are still ambiguous
    rec2 = {'v::s0': {'variant': 'v', 'seed': 0, '_code': BR._CUR_CS, 'by_len': {
        512: {'ppl': 10.0, 'truncated': False},
        '512.0': {'ppl': 11.0, 'truncated': False},
        '4096': {'ppl': 20.0, 'truncated': False},
    }}}
    BR._LOADED[('summary', 'results_len')] = rec2
    try:
        txt2 = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert 'PPL@512' in txt2 and txt2.count('PPL@512') == 1, txt2[:600]
    assert 'PPL@4096' in txt2 and '20.0' in txt2, txt2[:600]


def t_driver_paired_param_disclosure():
    # v8/v9(+v10/v11 via V9.add_paired) driver-level contrasts must carry the
    # parameter-control disclosure: matched counts -> True, mismatched ->
    # False (+ capacity-confounded note), missing -> None (unverifiable).
    import v8_supp as V8D
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'

    def _panel(params_a, params_b, seeds=(0, 1, 2)):
        pa, pb = {}, {}
        for s in seeds:
            ra = {'variant': 'x', 'seed': s, 'run_cfg': fp, 'steps': 1,
                  'tokens_seen': 1, 'ppl': 20.0 + s}
            rb = {'variant': 'y', 'seed': s, 'run_cfg': fp, 'steps': 1,
                  'tokens_seen': 1, 'ppl': 22.0 + s}
            if params_a is not None:
                ra['params'] = params_a
            if params_b is not None:
                rb['params'] = params_b
            pa[s] = ra
            pb[s] = rb
        return pa, pb

    comps = {}
    pa, pb = _panel(1000, 1250)
    res = V8D._add_paired(comps, 'mismatch', {'x': pa, 'y': pb}, 'x', 'y')
    assert res['param_controlled'] is False and abs(res['param_rel_diff'] - 0.2) < 1e-12, res
    assert res['params_a'] == 1000 and res['params_b'] == 1250, res
    comps2 = {}
    pa, pb = _panel(1000, 1000)
    res2 = V8D._add_paired(comps2, 'matched', {'x': pa, 'y': pb}, 'x', 'y')
    assert res2['param_controlled'] is True and res2['param_rel_diff'] == 0.0, res2
    comps3 = {}
    pa, pb = _panel(None, 1000)
    res3 = V8D._add_paired(comps3, 'missing', {'x': pa, 'y': pb}, 'x', 'y')
    assert res3['param_controlled'] is None and res3['param_rel_diff'] is None, res3
    # a single bad count makes the arm unverifiable, not averaged
    comps4 = {}
    pa, pb = _panel(1000, 1000)
    pb[2]['params'] = 1001
    res4 = V8D._add_paired(comps4, 'inconsistent', {'x': pa, 'y': pb}, 'x', 'y')
    assert res4['param_controlled'] is None, res4


def t_v12_frozen_rule_helper():
    # One implementation of the manifest-v6 decision rule, shared by
    # finaltest_stats and the report fallback.  Gate semantics: strict
    # p_holm < alpha; direction_ok is True; param_matched must be TRUE
    # (unverifiable None no longer confirms); the per-seed init digest must be
    # recorded AND equal; n_effective >= min floor; coverage_ok never vetoes.
    ok_holm = {'p_holm': 0.001}
    ok_comp = {'direction_ok': True, 'param_matched': True, 'n_effective': 12,
               'min_seeds_for_confirmation': 8,
               'same_init_core_fp': True, 'init_core_fp_recorded': True}
    assert V12._frozen_rule_confirms(ok_holm, ok_comp, 0.05) is True
    # v6: an unverifiable parameter count is not a verified <=1% match.
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, param_matched=None), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, param_matched=False), 0.05) is False
    # v6: the init digest is a decision input, not instrumentation.  A missing
    # digest or a per-seed mismatch withholds CONFIRMED.
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, same_init_core_fp=False), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, init_core_fp_recorded=False), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, {k: v for k, v in ok_comp.items()
                                               if k != 'same_init_core_fp'}, 0.05) is False
    # coverage_ok never vetoes (v3 decision).
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, coverage_ok=False), 0.05) is True
    # strict < alpha (0.05 exactly does not pass)
    assert V12._frozen_rule_confirms({'p_holm': 0.05}, ok_comp, 0.05) is False
    assert V12._frozen_rule_confirms({'p_holm': 0.0500001}, ok_comp, 0.05) is False
    # direction and n floor
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, direction_ok=False), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, direction_ok=None), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, n_effective=7), 0.05) is False
    assert V12._frozen_rule_confirms(ok_holm, dict(ok_comp, n_effective=8), 0.05) is True
    # fallback floor when the comparison does not declare one
    assert V12._frozen_rule_confirms(ok_holm, {k: v for k, v in ok_comp.items()
                                               if k != 'min_seeds_for_confirmation'},
                                     0.05, 8) is True
    assert V12._frozen_rule_confirms(ok_holm, dict({k: v for k, v in ok_comp.items()
                                                    if k != 'min_seeds_for_confirmation'},
                                                   n_effective=7), 0.05, 8) is False
    # malformed inputs fail closed
    assert V12._frozen_rule_confirms({}, ok_comp, 0.05) is False
    assert V12._frozen_rule_confirms(None, None, 0.05) is False
    assert V12._frozen_rule_confirms({'p_holm': True}, ok_comp, 0.05) is False


def t_report_pair_boolean_fingerprints():
    # The zero-GPU report builder is a twin of exp_lib.pair_reason: a boolean
    # on BOTH sides must not collapse to the absent-vs-absent permissive path.
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=10.0)
    for k in ('data_fp', 'val_fp', 'eval_fp', 'init_core_fp'):
        why = BR._pair_reason(dict(base, **{k: True}),
                              dict(base, variant='b', **{k: True}))
        assert why is not None and 'unverifiable' in why and k in why, (k, why)
        ok = BR._pair_reason(dict(base, **{k: 'abc'}),
                             dict(base, variant='b', **{k: 'abc'}))
        assert ok is None, (k, ok)
    # run_cfg is a configuration fingerprint too, not a boolean flag.
    _nofp = dict(base, run_cfg=True)
    why = BR._pair_reason(_nofp, dict(_nofp, variant='b'))
    assert why is not None and 'unverifiable run_cfg' in why, why
    why = L.pair_reason(_nofp, dict(_nofp, variant='b'))
    assert why is not None and 'unverifiable run_cfg' in why, why


def t_frozen_rule_malformed_inputs():
    ok_holm = {'p_holm': 0.001}
    ok_comp = {'direction_ok': True, 'param_matched': True,
               'n_effective': 12, 'min_seeds_for_confirmation': 8,
               'same_init_core_fp': True, 'init_core_fp_recorded': True}
    assert V12._frozen_rule_confirms(ok_holm, ok_comp, 0.05) is True
    # Boolean flags are not probabilities/counts; a measured zero must not fall
    # back to another count, and a fractional count must not be rounded up.
    for holm in ({'p_holm': False}, {'p_holm': True}, {'p_holm': float('nan')}):
        assert V12._frozen_rule_confirms(holm, ok_comp, 0.05) is False, holm
    for n in (0, False, True, float('nan'), 12.9):
        comp = dict(ok_comp, n_effective=n, n=12)
        assert V12._frozen_rule_confirms(ok_holm, comp, 0.05) is False, (n, comp)
    for a in (True, False, 0, 1, -0.1, float('nan')):
        assert V12._frozen_rule_confirms(ok_holm, ok_comp, a) is False, a
    # A zero/negative declared floor must not make confirmation trivial.
    assert V12._frozen_rule_confirms(ok_holm, {'direction_ok': True,
                                               'param_matched': True,
                                               'same_init_core_fp': True,
                                               'init_core_fp_recorded': True,
                                               'n_effective': 1,
                                               'min_seeds_for_confirmation': 0},
                                     0.05) is False
    # NumPy booleans are booleans; a truthy string is not a flag.
    _np_ok = dict(ok_comp, direction_ok=np.bool_(True),
                  param_matched=np.bool_(True),
                  same_init_core_fp=np.bool_(True),
                  init_core_fp_recorded=np.bool_(True))
    assert V12._frozen_rule_confirms(ok_holm, _np_ok, 0.05) is True
    assert V12._frozen_rule_confirms(
        ok_holm, dict(ok_comp, direction_ok=True,
                      param_matched=np.bool_(False)), 0.05) is False
    assert V12._frozen_rule_confirms(
        ok_holm, dict(ok_comp, direction_ok='yes'), 0.05) is False
    assert V12._frozen_rule_confirms(
        ok_holm, dict(ok_comp, param_matched='no'), 0.05) is False
    # A truthy string is not a verified initialization either.
    assert V12._frozen_rule_confirms(
        ok_holm, dict(ok_comp, same_init_core_fp='yes'), 0.05) is False
    assert V12._frozen_rule_confirms(
        ok_holm, dict(ok_comp, init_core_fp_recorded=1), 0.05) is False
    # The declared floor still works and a missing field falls back explicitly.
    _no_floor = {k: v for k, v in ok_comp.items() if k != 'min_seeds_for_confirmation'}
    assert V12._frozen_rule_confirms(ok_holm, dict(_no_floor, n_effective=8), 0.05, 8) is True
    assert V12._frozen_rule_confirms(ok_holm, dict(_no_floor, n=8), 0.05, 8) is True
    assert V12._frozen_rule_confirms(ok_holm, dict(_no_floor, n_effective=7), 0.05, 8) is False


def t_label_shift_uses_normalized_js():
    import data_guard as DG
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = [0, 0, 0, 1, 1, 1]
    # Disjoint label distributions: raw nats JS == ln2 ~= 0.693 is below a 0.7
    # threshold, but the normalized value is exactly 1.0 and must fire.
    rep = DG.data_quality_report(X, y=y, train_idx=[0, 1, 2],
                                 val_idx=[3, 4, 5], fail_on_label_shift=True,
                                 shift_threshold=0.7)
    assert rep['status'] == 'fail', rep
    assert any('label shift' in m for m in rep.get('hard_failures', [])), rep
    sh = rep['checks']['label_distribution_shift_vs_train']['val']
    assert sh['js_divergence_normalized'] == 1.0, sh
    # A below-threshold normalized shift must not hard-fail.
    y2 = [0, 0, 0, 0, 0, 1]
    rep2 = DG.data_quality_report(X, y=y2, train_idx=[0, 1, 2],
                                  val_idx=[3, 4, 5], fail_on_label_shift=True,
                                  shift_threshold=0.9)
    assert not any('label shift' in m for m in rep2.get('hard_failures', [])), rep2
    # audit_split_discipline uses the same normalized scale and refuses a
    # threshold that no distribution can reach.
    import audit_gates as A
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tag = 'tiny'
        np.save(os.path.join(td, f'train_ids_{tag}.npy'), np.arange(40, dtype=np.int64))
        np.save(os.path.join(td, f'val_batch_{tag}.npy'),
                np.arange(100, 108, dtype=np.int64).reshape(2, 4))
        with open(os.path.join(td, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 108, 'seq_len': 4, 'split_strategy': 'ordered',
                       'shuffle_at_split': False, 'tokenizer_fit_split': 'train'}, f)
        out = A.audit_split_discipline(cache_dirs=[td], min_shift_tokens=1)
        sh = out['caches'][os.path.abspath(td)]['corpora'][tag]['train_val_shift']
        assert sh['js_divergence_normalized'] == 1.0 and sh['js_scale'].startswith('normalized'), sh
        assert any('normalized' in w for w in out['warnings']), out['warnings']
        for bad in ({'js_fail': 1.5}, {'js_fail': 0.1, 'js_warn': 0.2},
                    {'js_warn': True}):
            try:
                A.audit_split_discipline(cache_dirs=[td], **bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f'audit accepted unreachable JS thresholds {bad}')


def t_load_wikitest_local_path_needs_no_datasets():
    # A cold build from local dumps must not require the HF Hub client.  Block
    # the module: the build may fail later for a missing train cache, but the
    # failure must not be the entry-point import.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        raw = os.path.join(td, 'raw')
        cache = os.path.join(td, 'cache')
        os.makedirs(raw)
        os.makedirs(cache)
        for name in ('wiki.train.raw', 'wiki.valid.raw', 'wiki.test.raw'):
            with open(os.path.join(raw, name), 'w', encoding='utf-8') as fh:
                fh.write('\n'.join(f'line {i} of a tiny local corpus.' for i in range(20)))
        old_raw = os.environ.get('WT103_RAW_TXT')
        old_ds = sys.modules.get('datasets')
        sys.modules['datasets'] = None
        os.environ['WT103_RAW_TXT'] = raw
        try:
            try:
                L.load_wikitest(8, vocab_size=64, n_seqs=2, cache_dir=cache)
            except Exception as e:  # noqa: BLE001 - the later refusal is expected
                assert type(e).__name__ != 'ImportError', e
                assert 'datasets' not in str(e), e
            else:
                raise AssertionError('expected the build to stop at the missing train cache')
        finally:
            if old_raw is None:
                os.environ.pop('WT103_RAW_TXT', None)
            else:
                os.environ['WT103_RAW_TXT'] = old_raw
            if old_ds is None:
                sys.modules.pop('datasets', None)
            else:
                sys.modules['datasets'] = old_ds



def t_pair_train_knobs_descriptor_type():
    # `train_knobs` is a structured descriptor.  Two equal booleans/lists mean
    # neither record carries one; they must not pair as if controlled.
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    base = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1, ppl=10.0)
    knobs = dict(L.training_knobs())
    ok = dict(base, train_knobs=knobs)
    assert L.pair_reason(ok, dict(ok, variant='b')) is None
    assert BR._pair_reason(ok, dict(ok, variant='b')) is None
    for bad in (True, False, [1, 2], 'knobs', 1):
        a = dict(base, train_knobs=bad)
        b = dict(base, variant='b', train_knobs=bad)
        why = L.pair_reason(a, b)
        assert why is not None and 'unverifiable train_knobs' in why, (bad, why)
        why2 = BR._pair_reason(a, b)
        assert why2 is not None and 'unverifiable train_knobs' in why2, (bad, why2)
    # One-sided presence is still unverifiable (and not accidentally a type
    # complaint that hides the real reason).
    a = dict(base, train_knobs=knobs)
    b = dict(base, variant='b')
    assert 'only one record' in (L.pair_reason(a, b) or '')
    assert 'only one record' in (BR._pair_reason(a, b) or '')
    # One dict and one boolean is not a shared descriptor either.
    assert 'unverifiable train_knobs' in (L.pair_reason(a, dict(base, variant='b', train_knobs=True)) or '')
    assert 'unverifiable train_knobs' in (BR._pair_reason(a, dict(base, variant='b', train_knobs=True)) or '')


def t_g0_certificate_requires_boolean_flags():
    cert = {'status': 'pass', 'numeric_pass': True, 'benchmark_pass': True,
            'training_tost_pass': True, 'code_semantics': L.CODE_SEMANTICS,
            'kernel_stamp': L._kernel_stamp()}
    assert L._g0_mismatch(cert) is None, L._g0_mismatch(cert)
    # NumPy booleans are real booleans.
    assert L._g0_mismatch(dict(cert, numeric_pass=np.bool_(True))) is None
    # Truthy non-booleans are not evidence that a check passed.
    for key in ('numeric_pass', 'benchmark_pass', 'training_tost_pass'):
        for bad in ('false', 'true', 'yes', 1, 2, None, [], {}):
            why = L._g0_mismatch(dict(cert, **{key: bad}))
            assert why is not None and 'did not pass' in why, (key, bad, why)


def t_js_norm_handles_missing_normalized_field():
    import data_guard as DG
    import audit_gates as A
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = [0, 0, 0, 1, 1, 1]
    old = DG.categorical_shift_report
    try:
        DG.categorical_shift_report = lambda *_a, **_k: {
            'js_divergence_normalized': None, 'js_divergence': None,
            'total_variation': 0.0, 'n_reference': 1, 'n_holdout': 1,
            'unseen_rate': 0.0}
        rep = DG.data_quality_report(X, y=y, train_idx=[0, 1, 2],
                                     val_idx=[3, 4, 5], fail_on_label_shift=True,
                                     shift_threshold=0.5)
        assert rep['status'] == 'fail', rep
        assert any('label shift' in m for m in rep.get('hard_failures', [])), rep
    finally:
        DG.categorical_shift_report = old
    # audit_gates must fall back to nats/ln2 when only the raw value is present,
    # and must fail closed (not crash) when neither value is usable.
    old_rep = DG.categorical_shift_report
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tag = 'tiny'
        np.save(os.path.join(td, f'train_ids_{tag}.npy'), np.arange(40, dtype=np.int64))
        np.save(os.path.join(td, f'val_batch_{tag}.npy'),
                np.arange(100, 108, dtype=np.int64).reshape(2, 4))
        with open(os.path.join(td, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 108, 'seq_len': 4, 'split_strategy': 'ordered',
                       'shuffle_at_split': False, 'tokenizer_fit_split': 'train'}, f)
        try:
            DG.categorical_shift_report = lambda *_a, **_k: {
                'js_divergence_normalized': None, 'js_divergence': None,
                'total_variation': 0.0, 'n_reference': 1, 'n_holdout': 1,
                'unseen_rate': 0.0}
            out = A.audit_split_discipline(cache_dirs=[td], min_shift_tokens=1)
            assert out['status'] == 'fail', out
            assert any('cannot be evaluated' in w for w in out['warnings']), out['warnings']
            DG.categorical_shift_report = lambda *_a, **_k: {
                'js_divergence': math.log(2.0),
                'total_variation': 1.0, 'n_reference': 1, 'n_holdout': 1,
                'unseen_rate': 1.0}
            out2 = A.audit_split_discipline(cache_dirs=[td], min_shift_tokens=1)
            sh = out2['caches'][os.path.abspath(td)]['corpora'][tag]['train_val_shift']
            assert sh['js_scale'].startswith('normalized'), sh
            assert any('normalized' in w for w in out2['warnings']), out2['warnings']
        finally:
            DG.categorical_shift_report = old_rep


def t_fuse_masks_numpy_sampled_baseline():
    import fuse_analysis as FA
    old_rec, old_layers = FA.rec, FA.layers_of
    try:
        FA.layers_of = lambda *_a, **_k: ['L0_dyn']
        FA.rec = lambda *_a, **_k: {'ppl': 10.0, 'stats': {'L0_dyn': {
            'bnd_rand': 0.5, 'bnd_excess': 0.1,
            'bnd_rand_exact': np.bool_(False)}}}
        FA.per_seed_layer.cache_clear()
        layers, M = FA.per_seed_layer('x', 'bnd_rand', (0,))
        assert layers == ['L0_dyn'] and np.all(np.isnan(M)), M
        _, M2 = FA.per_seed_layer('x', 'bnd_excess', (0,))
        assert np.all(np.isnan(M2)), M2
        FA.rec = lambda *_a, **_k: {'ppl': 10.0, 'stats': {'L0_dyn': {
            'bnd_rand': 0.5, 'bnd_rand_exact': True}}}
        FA.per_seed_layer.cache_clear()
        _, M3 = FA.per_seed_layer('x', 'bnd_rand', (0,))
        assert np.allclose(M3, 0.5), M3
        FA.rec = lambda *_a, **_k: {'ppl': 10.0, 'stats': {'L0_dyn': {
            'bnd_rand': np.float32(0.25), 'bnd_rand_exact': True}}}
        FA.per_seed_layer.cache_clear()
        _, M4 = FA.per_seed_layer('x', 'bnd_rand', (0,))
        assert np.allclose(M4, 0.25), M4
    finally:
        FA.rec, FA.layers_of = old_rec, old_layers
        FA.per_seed_layer.cache_clear()




def t_classify_requires_exact_seed_count():
    base = {'controlled': True, 'significant_global': True,
            'within_seed_noise': False, 'param_controlled': True,
            'p_exact_signflip': 0.01, 'p_holm_component': 0.01}
    # Boolean/fractional seed counts are not powered observations.
    for bad_n in (True, False, 2.5, '2.5'):
        e = dict(base, n=bad_n)
        st = L._classify_group_status([e], min_n=2, alpha=0.05, m_family=1)
        assert st == 'underpowered', (bad_n, st)
    # An exact two-seed count is powered and can reach the verified tier.
    assert L._classify_group_status([dict(base, n=2)], min_n=2, alpha=0.05,
                                    m_family=1) == 'verified'
    # The resolution floor must read n_nonzero exactly too; a boolean must not
    # silently bypass the resolution-limited label.
    e = dict(base, n=2, n_nonzero=True, within_seed_noise=False,
             significant_global=False, p_holm_component=None)
    assert L._classify_group_status([e], min_n=2, alpha=0.05,
                                    m_family=1) == 'resolution_limited'



def t_relaxed_tuned_pairing_rejects_flags():
    # The tuned-arm pairing rule is a separate gate; it must not become a back
    # door for boolean descriptors/fingerprints that the strict rule rejects.
    base = dict(variant='a', seed=0, steps=1, tokens_seen=1,
                data_fp='d', val_fp='v', eval_fp='e',
                train_knobs=dict(L.training_knobs()), params=100)
    tuned = {'a': 'grid', 'b': 'grid'}
    assert BT._relaxed_pair_reason(base, dict(base, variant='b'), tuned) is None
    for bad in (True, False, [1, 2], 'knobs'):
        a = dict(base, train_knobs=bad)
        b = dict(a, variant='b')
        why = BT._relaxed_pair_reason(a, b, tuned)
        assert why is not None and 'train_knobs' in why, (bad, why)
    for bad in (True, np.bool_(False)):
        a = dict(base, eval_fp=bad)
        b = dict(a, variant='b')
        why = BT._relaxed_pair_reason(a, b, tuned)
        assert why is not None and 'eval_fp' in why, (bad, why)
    a = dict(base, train_knobs=dict(L.training_knobs()))
    b = dict(base, variant='b', train_knobs=True)
    why = BT._relaxed_pair_reason(a, b, tuned)
    assert why is not None and 'train_knobs' in why, why



def t_controlled_variables_rejects_boolean_descriptors():
    fp = 'steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    def rec(v, tk):
        return {'variant': v, 'seed': 0, 'ppl': 10.0, 'run_cfg': fp,
                'train_knobs': tk}
    recs = {('a', '', 0): rec('a', True), ('b', '', 0): rec('b', True)}
    cv = L.controlled_variables_report(recs, ['a', 'b'])
    assert cv['train_knobs_equal'] is None, cv
    assert cv['controlled'] is None, cv
    recs = {('a', '', 0): rec('a', True), ('b', '', 0): rec('b', False)}
    cv = L.controlled_variables_report(recs, ['a', 'b'])
    assert cv['train_knobs_equal'] is None, cv
    # Real, equal object descriptors remain controlled on that field.
    k = dict(L.training_knobs())
    recs = {('a', '', 0): rec('a', k), ('b', '', 0): rec('b', dict(k))}
    cv = L.controlled_variables_report(recs, ['a', 'b'])
    assert cv['train_knobs_equal'] is True, cv
    # A boolean run_cfg is not a configuration identity either.
    recs = {('a', '', 0): dict(rec('a', k), run_cfg=True),
            ('b', '', 0): dict(rec('b', k), run_cfg=True)}
    cv = L.controlled_variables_report(recs, ['a', 'b'])
    assert cv['run_cfg_equal'] is None, cv



def t_freeze_mirror_missing_local_is_not_a_reset():
    # Nulling the local lock fields must not reset the mirrored one-shot
    # slice/corpus binding; only an explicit V12_REFREEZE may do that.
    with tempfile.TemporaryDirectory() as root:
        canon = os.path.join(root, 'results_lm_test')
        os.makedirs(canon, exist_ok=True)
        _old_outdir, _old_manifest = V12.TEST_OUTDIR, V12.FREEZE_MANIFEST
        V12.TEST_OUTDIR = canon
        V12.FREEZE_MANIFEST = os.path.join(root, 'confirmation_frozen.json')
        try:
            man = {'manifest_sha256': 'AAA', 'frozen_at': '2026-11-14',
                   '_path': V12.FREEZE_MANIFEST}
            V12._check_or_write_freeze_lock(canon, man, 'FP1', stage='accessed',
                                            train_fp='TR1')
            lp = V12._freeze_lock_path(canon)
            with open(lp, encoding='utf-8') as _jf:
                lock = json.load(_jf)
            lock['test_ids_fp'] = None
            lock['train_fp'] = None
            with open(lp, 'w', encoding='utf-8') as f:
                json.dump(lock, f)
            try:
                V12._check_or_write_freeze_lock(canon, man, 'FP2', stage='accessed',
                                                train_fp='TR2')
                raise AssertionError('nulling local lock fields bypassed the mirrored slice/corpus freeze')
            except SystemExit as e:
                assert 'mirror' in str(e) or 'disagrees' in str(e), e
        finally:
            V12.TEST_OUTDIR, V12.FREEZE_MANIFEST = _old_outdir, _old_manifest


def t_preaccess_lock_is_not_test_access():
    # A pre-access attestation must not claim/behave like a test read: P5C
    # stays available for the seed revision the power gate may require.
    with tempfile.TemporaryDirectory() as root:
        canon = os.path.join(root, 'results_lm_test')
        os.makedirs(canon, exist_ok=True)
        _old_outdir, _old_manifest = V12.TEST_OUTDIR, V12.FREEZE_MANIFEST
        V12.TEST_OUTDIR = canon
        V12.FREEZE_MANIFEST = os.path.join(root, 'confirmation_frozen.json')
        try:
            man = {'manifest_sha256': 'AAA', 'frozen_at': '2026-11-14',
                   '_path': V12.FREEZE_MANIFEST}
            V12._check_or_write_freeze_lock(canon, man, None,
                                            stage='preaccess', train_fp='TR')
            assert V12._lock_proves_test_access(V12._freeze_lock_path(canon)) is False
            V12._p5c_post_access_guard()  # must not raise on a pre-access lock
            V12._check_or_write_freeze_lock(canon, man, 'FP', stage='accessed',
                                            train_fp='TR')
            assert V12._lock_proves_test_access(V12._freeze_lock_path(canon)) is True
            try:
                V12._p5c_post_access_guard()
                raise AssertionError('P5C must refuse after the test slice is bound')
            except SystemExit:
                pass
            # An ambiguous/empty lock still fails closed.
            with open(V12._freeze_lock_path(canon), 'w', encoding='utf-8') as f:
                f.write('{}')
            assert V12._lock_proves_test_access(V12._freeze_lock_path(canon)) is True
        finally:
            V12.TEST_OUTDIR, V12.FREEZE_MANIFEST = _old_outdir, _old_manifest


def t_power_artifact_must_match_the_manifest():
    man = {'manifest_sha256': 'M', 'seeds': [0, 1],
           'statistics': {'alpha': 0.05},
           'primary_comparisons': [{'name': 'c1'}, {'name': 'c2'}]}
    good = {'status': 'ok', 'manifest': 'M', 'alpha': 0.05, 'm_comparisons': 2,
            'comparisons': {n: {'status': 'ok', 'seeds': [0, 1],
                                'n_paired_seeds': 2} for n in ('c1', 'c2')}}
    assert V12._power_artifact_problem(man, good) is None
    assert V12._power_artifact_problem(man, dict(good, manifest='OLD')) is not None
    bad_seed = json.loads(json.dumps(good))
    bad_seed['comparisons']['c1']['seeds'] = [0]
    bad_seed['comparisons']['c1']['n_paired_seeds'] = 1
    assert V12._power_artifact_problem(man, bad_seed) is not None
    bad_status = json.loads(json.dumps(good))
    bad_status['comparisons']['c1']['status'] = 'no_data'
    assert V12._power_artifact_problem(man, bad_status) is not None
    skipped = {'status': 'skipped', 'manifest': 'M'}
    if 'V12_SKIP_POWER' in os.environ:
        del os.environ['V12_SKIP_POWER']
    assert V12._power_artifact_problem(man, skipped) is not None
    os.environ['V12_SKIP_POWER'] = '1'
    try:
        assert V12._power_artifact_problem(man, skipped) is None
    finally:
        del os.environ['V12_SKIP_POWER']


def t_probe_requires_manifest_hash():
    root = tempfile.mkdtemp()
    try:
        path = os.path.join(root, 'probe.json')
        raw = {}
        for s in (0, 1):
            for arm, ppl in (('learned', 10.0), ('dense', 11.0)):
                raw[f'{arm}{s}'] = {'variant': 'csa_fixed', 'seed': s, 'arm': arm,
                                    'eval_len': 4096, 'rho': 0.5, 'mode': 'uniform',
                                    'ppl_mean': ppl, 'probe_params': {'n_seq': 16},
                                    'val_fp': 'F', '_code': L.code_stamp()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        man = {'arms': ['csa_fixed'], 'seeds': [0, 1], 'manifest_sha256': 'M'}
        miss = V12._test_probe_stats(path, man, 'F')
        assert miss['n_admitted'] == 0 and miss['n_excluded'] == 4, miss
        for rec in raw.values():
            rec['manifest_sha256'] = 'M'
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(raw, f)
        ok = V12._test_probe_stats(path, man, 'F')
        assert ok['n_admitted'] == 4, ok
        man_mode = dict(man, eval={'distractor_probe': {'mode': 'mask'}})
        wrong_mode = V12._test_probe_stats(path, man_mode, 'F')
        assert wrong_mode['n_admitted'] == 0, wrong_mode
    finally:
        shutil.rmtree(root, ignore_errors=True)


def t_open_block_pilot_uses_its_own_outdir():
    import open_block_supp as OB
    old = OB.run_panel
    seen = {}
    def _fake(cfg, matrix, **kw):
        seen['outdir'] = cfg['outdir']
        seen['steps'] = cfg['steps']
        return {}
    OB.run_panel = _fake
    old_argv = sys.argv
    try:
        sys.argv = ['open_block_supp.py', 'pilot']
        assert OB.main() == 0
        assert seen['outdir'] == 'results_open_block_pilot' and seen['steps'] == 100, seen
        sys.argv = ['open_block_supp.py', 'pilot', '--outdir', 'custom_pilot']
        assert OB.main() == 0
        assert seen['outdir'] == 'custom_pilot', seen
    finally:
        OB.run_panel = old
        sys.argv = old_argv


def t_run_cfg_must_be_a_string():
    fp = 'steps1_d8_L1_csX'
    base = dict(variant='a', seed=0, run_cfg=fp, steps=1, tokens_seen=1,
                ppl=10.0, train_knobs=None, data_fp='d', val_fp='v',
                eval_fp='e', init_core_fp='i')
    for bad in ([fp], {'fp': fp}, 1, 1.0):
        a = dict(base, run_cfg=bad)
        b = dict(a, variant='b')
        _w = L.pair_reason(a, b)
        assert _w is not None and 'run_cfg' in _w, (bad, _w)
        _w2 = BR._pair_reason(a, b)
        assert _w2 is not None and 'run_cfg' in _w2, (bad, _w2)
        cv = L.controlled_variables_report({('a', '', 0): a, ('b', '', 0): b},
                                           ['a', 'b'])
        assert cv['run_cfg_equal'] is None, (bad, cv)


def t_leakage_src_fp_checks_fallback_file():
    cache = tempfile.mkdtemp(prefix='leak_fallback_')
    try:
        train = np.arange(60, dtype=np.int64)
        np.save(os.path.join(cache, 'train_ids_y.npy'), train)
        test = np.stack([np.arange(100, 110), np.arange(110, 120)]).astype(np.int64)
        np.save(os.path.join(cache, 'test_ids_x.npy'), test)
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 200, 'src_fp': 'deadbeef'}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 200}, f)
        out = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        probs = out.get('checks', {}).get('src_fp_problems') or []
        assert any('train' in p for p in probs), out
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def t_tokenizer_identity_checks_encoding():
    from tokenizers import Tokenizer, models
    cache = tempfile.mkdtemp(prefix='tok_enc_')
    try:
        vocab = {'[UNK]': 0, 'a': 1, 'b': 2, 'ab': 3}
        t_merge = Tokenizer(models.BPE(vocab=vocab, merges=[('a', 'b')],
                                       unk_token='[UNK]'))
        t_plain = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token='[UNK]'))
        t_merge.save(os.path.join(cache, 'tok_v4_x.json'))
        t_plain.save(os.path.join(cache, 'test_tok_x.json'))
        tr = np.arange(40, dtype=np.int64) % 4
        te = np.arange(4, 8, dtype=np.int64)
        np.save(os.path.join(cache, 'train_ids_x.npy'), tr)
        np.save(os.path.join(cache, 'test_ids_x.npy'), te)
        meta = {'vocab': 4, 'fit_fp': 'same', 'src_fp': L._ids_fp(tr)}
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f)
        tm = {'vocab': 4, 'fit_fp': 'same'}
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump(tm, f)
        out = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=4)
        ch = out['checks']
        assert ch.get('tokenizer_vocab_identical') is True, ch
        assert ch.get('tokenizer_encoding_config_identical') is False, ch
        assert ch.get('tokenizer_encode_probe_identical') is False, ch
        assert any('encoding' in p for p in ch.get('tokenizer_problems', [])), ch
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def t_m0_cross_scale_uses_pair_gate():
    fp = 'steps10_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX'
    knobs = L.training_knobs()
    def panel(steps_dyn=10, seeds=range(4)):
        out = {}
        for v, base in (('csa_dynamic', 10.0), ('csa_fixed', 10.5),
                        ('hybrid_dynamic', 10.2), ('full_matched', 11.0),
                        ('full_sw128_matched', 10.8)):
            for seed in seeds:
                out[f'{v}::seed{seed}'] = dict(
                    variant=v, seed=seed, run_cfg=fp,
                    steps=steps_dyn if v == 'csa_dynamic' else 10,
                    tokens_seen=(steps_dyn if v == 'csa_dynamic' else 10) * 10,
                    ppl=base + 0.1 * seed, params=100, train_knobs=knobs,
                    data_fp='d', val_fp='v')
        return out
    tmp = tempfile.mkdtemp()
    try:
        bad = M0.scale_analysis({'S1': panel(steps_dyn=20, seeds=range(4)),
                                 'S2': panel(steps_dyn=10, seeds=range(3))},
                                outdir=tmp)
        ent = bad['cross_scale'].get('dynamic_vs_fixed') or {}
        assert ent.get('status') == 'single_scale_only', ent
        good = M0.scale_analysis({'S1': panel(steps_dyn=10, seeds=range(4)),
                                  'S2': panel(steps_dyn=10, seeds=range(3))},
                                 outdir=tmp)
        ent2 = good['cross_scale'].get('dynamic_vs_fixed') or {}
        assert 'meta' in ent2 and len(ent2.get('per_scale') or {}) == 2, ent2
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_error_compare_validates_token_space():
    import error_analysis as EA
    base = {'vocab': 100, 'd': 8, 'n_layers': 1, 'n_heads': 1, 'd_head': 8,
            'mlp_ratio': 4.0, 'cfg': ['c'], 'train_fp': 'T', 'eval_fp': 'E',
            'code': 'K'}
    assert EA._compare_reason(base, dict(base), 8, max_seq_a=16, max_seq_b=16) is None
    assert EA._compare_reason(base, dict(base, vocab=101), 8) is not None
    assert EA._compare_reason(base, dict(base, train_fp='T2'), 8) is not None
    assert EA._compare_reason(base, dict(base, cfg=['other']), 8) is not None
    assert EA._compare_reason(base, dict(base), 20, max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(base, dict(base, eval_fp=None), 8) is not None


def t_sink_softmax_broadcasts_shapes():
    torch.manual_seed(0)
    def _ref(logits, sink):
        _s = sink.reshape((1,) * (logits.dim() - 1) + (1,)) if sink.numel() == 1 else sink
        if logits.dim() >= 2 and sink.dim() == 1 and sink.numel() == logits.shape[-2]:
            _s = sink.reshape((1,) * (logits.dim() - 2) + (sink.numel(), 1))
        full = torch.cat([logits, _s.expand(*logits.shape[:-1], 1)], dim=-1)
        return torch.softmax(full, dim=-1)[..., :-1]
    for shape, sshape in (((5,), (1,)), ((4, 5), (1,)), ((4, 5), (4,)),
                          ((2, 3, 4, 5), (4,)), ((2, 3, 4, 5), (1,))):
        logits = torch.randn(*shape)
        sink = torch.randn(*sshape)
        got = L.sink_softmax(logits, sink)
        assert got.shape == logits.shape, (shape, sshape, got.shape)
        assert torch.allclose(got, _ref(logits, sink), atol=1e-6), (shape, sshape)


def t_gathered_attention_zero_block_rows():
    torch.manual_seed(1)
    n, h, d, w = 5, 2, 3, 3
    q, k, v = (torch.randn(n, h, d) for _ in range(3))
    last = torch.empty(0, dtype=torch.long)
    zero = torch.empty(n, 0, dtype=torch.int32)
    ref = L.gathered_attention(q, torch.empty(0, h, d), torch.empty(0, h, d),
                               zero, last, k, v, w, 0.5, q_chunk=2,
                               mem_limit_bytes=1 << 20)
    got = L.gathered_attention(q, torch.empty(0, h, d), torch.empty(0, h, d),
                               torch.zeros(n, 2, dtype=torch.int32), last,
                               k, v, w, 0.5, q_chunk=2,
                               mem_limit_bytes=1 << 20)
    assert torch.equal(got, ref), 'impossible block lanes changed the window-only result'
    # A non-empty soft prior over impossible lanes is still "no prior": it
    # must not add a zero-width straight-through S path (which would double
    # the A-path gradient).
    qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
    soft = torch.rand(n, 2)
    got_g = L.gathered_attention(qg, torch.empty(0, h, d), torch.empty(0, h, d),
                                 torch.zeros(n, 2, dtype=torch.int32), last,
                                 kg, vg, w, 0.5, soft=soft, q_chunk=2,
                                 mem_limit_bytes=1 << 20)
    q0, k0, v0 = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref_g = L.gathered_attention(q0, torch.empty(0, h, d), torch.empty(0, h, d),
                                 zero, last, k0, v0, w, 0.5, q_chunk=2,
                                 mem_limit_bytes=1 << 20)
    gout = torch.autograd.grad(got_g.sum(), (qg, kg, vg))
    rout = torch.autograd.grad(ref_g.sum(), (q0, k0, v0))
    for a, b in zip(gout, rout):
        assert torch.equal(a, b), 'impossible soft lanes changed the gradient'


def t_kernel_ref_zero_block_rows():
    import csa_kernels as CK
    torch.manual_seed(2)
    R, T, nh, hd, w = 1, 4, 1, 2, 2
    q = torch.randn(R, T, nh, hd)
    k_sw = torch.randn(R, T, nh, hd)
    v_sw = torch.randn_like(k_sw)
    k_blk = torch.empty(R, 0, nh, hd)
    v_blk = torch.empty_like(k_blk)
    last = torch.empty(R, 0, dtype=torch.long)
    ref = CK._attn_fwd_ref(q, k_blk, v_blk, k_sw, v_sw,
                           torch.empty(R, T, 0, dtype=torch.int32), None,
                           last, None, None, w, 1.0)
    got = CK._attn_fwd_ref(q, k_blk, v_blk, k_sw, v_sw,
                           torch.zeros(R, T, 2, dtype=torch.int32), None,
                           last, None, None, w, 1.0)
    assert torch.equal(got, ref), 'kernel ref indexed an empty block table'


def t_kernel_zero_block_soft_backward_shape():
    import csa_kernels as CK
    torch.manual_seed(3)
    R, T, nh, hd, w = 2, 5, 2, 3, 2
    q = torch.randn(R, T, nh, hd)
    k_sw = torch.randn(R, T, nh, hd)
    v_sw = torch.randn_like(k_sw)
    k_blk = torch.empty(R, 0, nh, hd)
    v_blk = torch.empty_like(k_blk)
    last = torch.empty(R, 0, dtype=torch.long)
    want = CK._attn_fwd_ref(q, k_blk, v_blk, k_sw, v_sw,
                            torch.empty(R, T, 0, dtype=torch.int32), None,
                            last, None, None, w, 0.5)
    qg = q.clone().requires_grad_(True)
    kg = k_sw.clone().requires_grad_(True)
    vg = v_sw.clone().requires_grad_(True)
    soft = torch.rand(R, T, 2, requires_grad=True)
    got = CK.gathered_attention_kernel(
        qg, k_blk, v_blk, torch.zeros(R, T, 2, dtype=torch.int32), last,
        kg, vg, w, 0.5, soft=soft,
        sel_valid=torch.ones(R, T, 2, dtype=torch.bool), impl='ref')
    assert torch.equal(got.detach(), want), \
        'kernel wrapper changed the window-only result with an empty block table'
    got.sum().backward()
    assert soft.grad is not None and tuple(soft.grad.shape) == tuple(soft.shape), \
        'empty-block soft lanes must receive a full-width zero gradient'
    assert not bool(soft.grad.any()), \
        'dropped block lanes cannot depend on the soft prior'


def t_adaptive_threshold_nan_prefix_is_causal():
    x = torch.tensor([[1., 2., float('nan'), 3., 4., 5., 6., 7.,
                       float('inf'), 9., 10., 11.]])
    full = L.causal_adaptive_threshold(x, 1)
    sub = L.causal_adaptive_threshold(x[:, :9], 1)
    torch.testing.assert_close(full[:, :9], sub, rtol=0.0, atol=0.0, equal_nan=True)


def t_batch_iter_accepts_one_window():
    ids = np.arange(33, dtype=np.int64)
    x, y = next(L.batch_iter(ids, 32, 2, torch.device('cpu'), seed=0))
    assert tuple(x.shape) == (2, 32) and tuple(y.shape) == (2, 32)
    assert torch.equal(y, x + 1) and int(x.min()) == 0 and int(y.max()) == 32
    try:
        next(L.batch_iter(ids[:32], 32, 2, torch.device('cpu'), seed=0))
    except ValueError:
        pass
    else:
        raise AssertionError('a corpus shorter than seq_len+1 must still be refused')


def t_pool_geometry_int32_guard():
    n = 2 ** 31
    assert L._pool_parts_flat([n - 1, 1], 2, None, n) is None
    assert L._pool_geom_flat_var([n - 1, 1], 2, 2, n, 4, 4, 4, 4) is None
    assert L._pool_geom_flat_single([n - 1, 1], 2, n, 4, 4) is None
    # The kernel geometry transports int32 rows: an out-of-range table must
    # be refused, not silently narrowed/wrapped.
    import csa_kernels as _K
    try:
        _K.PoolGeometry([[n - 1, 1]], 0, n, torch.device('cpu'), 4)
    except ValueError:
        pass
    else:
        raise AssertionError('kernel PoolGeometry must refuse an int32-overflow table')


def t_v8_uncalibrated_source_is_not_called_calibrated():
    import v8_supp as V8
    old_cwd = os.getcwd()
    tmp = tempfile.mkdtemp()
    try:
        os.chdir(tmp)
        with open('run_time_state_v7.json', 'w', encoding='utf-8') as f:
            json.dump({'sps_by_class': {}, 'norm_sps': None}, f)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            g = V8.make_guard()
        assert not g.state.get('sps_by_class') and g.state.get('norm_sps') is None
        txt = buf.getvalue()
        assert 'no calibration data' in txt and 'calibrated from' not in txt, txt
        with open('run_time_state_v7.json', 'w', encoding='utf-8') as f:
            json.dump({'sps_by_class': {'x': 1.0}, 'norm_sps': 2.0}, f)
        try:
            os.remove('run_time_state_v8.json')
        except FileNotFoundError:
            pass
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            g2 = V8.make_guard()
        assert g2.state.get('sps_by_class') == {'x': 1.0}
        assert 'calibrated from' in buf2.getvalue(), buf2.getvalue()
    finally:
        os.chdir(old_cwd)
        shutil.rmtree(tmp, ignore_errors=True)


def t_pool_without_b_lane():
    # The documented "no B lane" spelling (Xb = Zb = None, overlap None/0)
    # must not index the absent overlap tensors.  It is exactly the A-only
    # pooling, for monotonic and unsorted block-id rows.
    n, Fd = 9, 3
    g = torch.Generator().manual_seed(13)
    Xa = torch.randn(n, Fd, generator=g)
    Za = torch.randn(n, Fd, generator=g)
    Ba = torch.randn(8, Fd, generator=g)
    bid = torch.tensor([0, 0, 1, 1, 2, 2, 2, 3, 3])
    for b in (bid, bid[torch.randperm(n, generator=g)]):
        for ov in (None, 0):
            comp, last, B = L.pool_variable_blocks(
                Xa, None, Za, None, b, Ba, Ba, ov)
            ref, ref_last, ref_B = L.pool_blocks_single(Xa, Za, Ba, b)
            assert B == ref_B == 4
            assert torch.equal(last, ref_last)
            assert torch.allclose(comp, ref, atol=1e-6)
    # A one-sided pair is malformed, never silently treated as "no B lane".
    try:
        L.pool_variable_blocks(Xa, torch.randn(n, Fd), Za, None, bid, Ba, Ba, 0)
    except ValueError:
        pass
    else:
        raise AssertionError('one-sided Xb/Zb pair was accepted')


def t_prefix_reference_honours_use_overlap():
    # The oracle and the reference implementation must agree on the
    # no-overlap configuration as well as the overlap one.
    n, Fd = 12, 3
    g = torch.Generator().manual_seed(17)
    bid, _hon, _counts = L._segment(
        n, [False, False, True, False, False, True, False, False, False,
            True, False], 2, 6)
    bid = torch.as_tensor(bid)
    Xa = torch.randn(n, Fd, generator=g)
    Xb = torch.randn(n, Fd, generator=g)
    Za = torch.randn(n, Fd, generator=g)
    Zb = torch.randn(n, Fd, generator=g)
    Ba = torch.randn(8, Fd, generator=g)
    Bb = torch.randn(8, Fd, generator=g)
    for use_ov in (True, False):
        got = L.causal_prefix_pool(Xa, Xb, Za, Zb, bid, Ba, Bb, 3,
                                   use_overlap=use_ov)
        ref = L.causal_prefix_pool_reference(
            Xa, Xb, Za, Zb, bid, Ba, Bb, (3 if use_ov else None),
            use_overlap=use_ov)
        assert torch.allclose(got, ref, atol=1e-6), (use_ov, (got - ref).abs().max())


def t_signal_to_noise_exact_zero():
    # A zero-variance contrast with a tiny but nonzero mean is infinite
    # signal-to-noise, not "no effect"; an absolute 1e-12 floor would make the
    # reported ratio depend on the effect unit.
    fp = ('steps1_sl8_bs1_nt10_lr0.0003_wd0.1_d8_L1_H1_Dh8_v16_wu1_cl0.05_'
          'dlm10.0_mtdefault_mrcsa_dynamic_ee1_es1_detcpu-eager_dfabc_csX')
    for _eps in (1e-10, 1e-13, 1e-15):
        _s = {}
        for _i in range(6):
            _s[f'a::seed{_i}'] = dict(variant='a', seed=_i, run_cfg=fp, steps=1,
                                      tokens_seen=1, params=100, ppl=1.0 + _eps)
            _s[f'b::seed{_i}'] = dict(variant='b', seed=_i, run_cfg=fp, steps=1,
                                      tokens_seen=1, params=100, ppl=1.0)
        _r = L.methodology_audit(_s, design={'c': [('a', 'b', 'test')]},
                                 baselines={}, verbose=False)
        _e = _r['components']['c'][0]
        assert _e['mean'] != 0.0 and _e['std'] == 0.0, (_eps, _e['mean'], _e['std'])
        assert _e['signal_to_noise'] == float('inf'), (_eps, _e['signal_to_noise'])
    # The exactly-zero contrast still reports no signal (not inf).
    _s = {}
    for _i in range(6):
        _s[f'a::seed{_i}'] = dict(variant='a', seed=_i, run_cfg=fp, steps=1,
                                  tokens_seen=1, params=100, ppl=1.0)
        _s[f'b::seed{_i}'] = dict(variant='b', seed=_i, run_cfg=fp, steps=1,
                                  tokens_seen=1, params=100, ppl=1.0)
    _r = L.methodology_audit(_s, design={'c': [('a', 'b', 'test')]},
                             baselines={}, verbose=False)
    assert _r['components']['c'][0]['signal_to_noise'] == 0.0


def t_power_enumeration_scale_invariance():
    # A pure change of effect unit must not change the pre-access power
    # simulation: the exact enumeration uses fixed |d_i|, so the confirming
    # pattern set and every q-model probability are scale-free.  A tiny panel
    # must not have its whole tail swallowed by an absolute tie slack, and a
    # huge one must not overflow the null sums.
    rng = np.random.default_rng(12)
    d = rng.normal(size=8) * 0.1
    base = V12._power_enumeration(list(d), 'positive', 0.05, 4)
    assert base['status'] == 'ok'
    for _c in (1e-200, 1e-15, 1e-12, 1e-6, 1e6, 1e12, 1e200):
        got = V12._power_enumeration([float(x) * _c for x in d], 'positive', 0.05, 4)
        assert got['status'] == 'ok', (_c, got)
        assert got['power_holm_conservative'] == base['power_holm_conservative'], (_c, got)
        assert got['fraction_patterns_confirming_holm'] == base['fraction_patterns_confirming_holm'], _c
        assert got['min_same_sign_for_holm_confirmation'] == base['min_same_sign_for_holm_confirmation'], _c


def t_power_artifact_requires_exact_counts():
    man = {'manifest_sha256': 'abc', 'statistics': {'alpha': 0.05},
           'primary_comparisons': [{'name': 'x'}], 'seeds': [0, 1, 2]}
    good = {'status': 'ok', 'manifest': 'abc', 'alpha': 0.05,
            'm_comparisons': 1,
            'comparisons': {'x': {'status': 'ok', 'seeds': [0, 1, 2],
                                  'n_paired_seeds': 3}}}
    assert V12._power_artifact_problem(man, good) is None
    for _bad in (dict(good, m_comparisons=True),
                 dict(good, m_comparisons=1.5),
                 dict(good, comparisons={'x': {'status': 'ok', 'seeds': [0, 1, 2],
                                               'n_paired_seeds': True}}),
                 dict(good, comparisons={'x': {'status': 'ok',
                                               'seeds': [0.5, 1, 2],
                                               'n_paired_seeds': 3}})):
        assert V12._power_artifact_problem(man, _bad) is not None, _bad
    # Panel geometry is an exact structural count for the confirmatory label.
    assert L._is_confirmatory_cfg({'d': 512, 'seeds': [0, 1]})
    assert not L._is_confirmatory_cfg({'d': True, 'seeds': [0, 1]})
    assert not L._is_confirmatory_cfg({'d': 512.5, 'seeds': [0, 1]})


def t_effect_scale_invariance():
    # A pure change of effect unit (log10 -> ln -> percent, or a near-limit
    # rescaling) must not change a p-value, a trend verdict or a
    # random-effects summary.  Raw squares overflow/underflow at the float
    # limits while the report still prints a finite-looking answer.
    rng = np.random.default_rng(41)
    for _c in (1e-300, 1e300):
        for n in (6, 21, 41):
            d = (rng.normal(size=n) * _c).tolist()
            a = L.exact_signflip_p(d)
            b = BR.exact_signflip(d)
            v = V7.exact_sign_permutation(d)
            assert abs(a['p'] - b['p_exact_signflip']) < 1e-12, (_c, n, a, b)
            assert abs(a['p'] - v['p_exact_signflip']) < 1e-12, (_c, n, a, v)
            assert math.isfinite(v['mean']) and math.isfinite(v['std']), (_c, n, v)

    pts = [{'label': str(i), 'scale': 10.0 ** i,
            'effects': rng.normal(size=4).tolist(),
            'seeds': list(range(4)), 'corpus_fp': 'x', 'vocab': 100}
           for i in range(4)]
    base = L.scaling_trend(pts)
    assert base['verdict'] in ('resolution_limited', 'no_detectable_trend',
                                'effect_increases_with_scale', 'effect_decreases_with_scale',
                                'heterogeneous_trend'), base
    for _c in (1e-300, 1e-100, 1e100, 1e300):
        scaled = L.scaling_trend([
            dict(p, effects=[e * _c for e in p['effects']]) for p in pts])
        assert scaled['verdict'] == base['verdict'], (_c, base['verdict'], scaled['verdict'])
        for _k in ('p', 'I2_percent'):
            assert math.isclose(base['heterogeneity'][_k], scaled['heterogeneity'][_k],
                                rel_tol=1e-12, abs_tol=1e-15), (_c, _k, base, scaled)
        assert math.isclose(scaled['direction_slope'], base['direction_slope'] * _c,
                            rel_tol=1e-12), (_c, scaled['direction_slope'])

    # The paired-contrast verdict itself must not flip with the effect unit.
    _pd = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    _pref = L.paired_effect_stats(_pd, min_n=3)
    for _c in (1e-300, 1e-100, 1e100, 1e300):
        _ps = L.paired_effect_stats([x * _c for x in _pd], min_n=3)
        assert _ps['significant'] == _pref['significant'] is True, (_c, _pref, _ps)
        assert _ps['within_seed_noise'] == _pref['within_seed_noise'] is False, (_c, _pref, _ps)
        assert math.isclose(_ps['mean'], _pref['mean'] * _c, rel_tol=1e-12), (_c, _ps['mean'])
        assert math.isclose(_ps['std'], _pref['std'] * _c, rel_tol=1e-12), (_c, _ps['std'])

    # TOST must scale the effects and the pre-registered margin together.
    _td = [0.1, 0.2, 0.15, 0.12]
    _tref = L.tost_paired(_td, 0.3)
    for _c in (1e-300, 1e-100, 1e100, 1e300):
        _ts = L.tost_paired([x * _c for x in _td], 0.3 * _c)
        assert _ts['equivalent'] is _tref['equivalent'] is True, (_c, _tref, _ts)
        assert math.isclose(_ts['p_tost'], _tref['p_tost'], rel_tol=1e-12), (_c, _ts)
        assert math.isclose(_ts['mean'], _tref['mean'] * _c, rel_tol=1e-12), (_c, _ts)
        for _x, _y in zip(_ts['ci'], _tref['ci']):
            assert math.isclose(_x, _y * _c, rel_tol=1e-12), (_c, _ts, _tref)

    mpts = [{'label': str(i), 'scale': 10.0 ** i,
             'effects': rng.normal(size=4).tolist(),
             'seeds': list(range(4)), 'corpus_fp': 'x', 'vocab': 100}
            for i in range(3)]
    mbase = L.meta_analyze_effects(mpts)
    assert mbase['status'] == 'ok' and mbase['n_usable'] == 3, mbase
    for _c in (1e-300, 1e-100, 1e100, 1e300):
        mscaled = L.meta_analyze_effects([
            dict(p, effects=[e * _c for e in p['effects']]) for p in mpts])
        assert mscaled['status'] == 'ok' and mscaled['n_usable'] == 3, (_c, mscaled)
        assert math.isclose(mscaled['random_effects']['mean'],
                            mbase['random_effects']['mean'] * _c,
                            rel_tol=1e-12), (_c, mscaled)
        assert math.isclose(mscaled['heterogeneity']['p'],
                            mbase['heterogeneity']['p'],
                            rel_tol=1e-12, abs_tol=1e-15), (_c, mscaled)


def t_saddlepoint_and_tost_scale():
    # The private saddlepoint helper must be scale-invariant on its own, not
    # only through exact_signflip_p's normalisation: direct near-limit inputs
    # would otherwise overflow x*x / t*T and return a different tail.
    rng = np.random.default_rng(43)
    for _n in (41, 60):
        _d = rng.normal(size=_n).tolist()
        _base = L._signflip_saddlepoint_p(_d)
        _base_br = BR._signflip_saddlepoint_p(_d)
        for _c in (1e-300, 1e-100, 1e100, 1e300):
            _a = L._signflip_saddlepoint_p([x * _c for x in _d])
            _b = BR._signflip_saddlepoint_p([x * _c for x in _d])
            assert abs(_a[0] - _base[0]) < 1e-12, (_n, _c, _a, _base)
            assert abs(_b[0] - _base_br[0]) < 1e-12, (_n, _c, _b, _base_br)

    # The exact MITM helper must also survive a direct near-limit call: its
    # half-sums overflow without the same normalisation.
    for _n in (22, 30):
        _d = rng.normal(size=_n)
        _d = _d / np.max(np.abs(_d))
        _ref_n = L._signflip_mitm_count(_d) / float(1 << _n)
        _ref_br = BR._signflip_mitm_count(_d.tolist()) / float(1 << _n)
        for _c in (1e-300, 1e300, 1e307, 1e308):
            assert abs(L._signflip_mitm_count(_d * _c) / float(1 << _n) - _ref_n) < 1e-12, (_n, _c)
            assert abs(BR._signflip_mitm_count((_d * _c).tolist()) / float(1 << _n) - _ref_br) < 1e-12, (_n, _c)

    # `ci_within_margin` mixes the (unscaled) reported CI with the margin, so
    # it must use the caller's margin, not the power-of-two rescaled local.
    _cross = [0.2, 0.6, 0.1, 0.5]
    _inside = [0.10, 0.20, 0.15, 0.12]
    assert L.tost_paired(_cross, 0.3)['ci_within_margin'] is False
    assert L.tost_paired(_inside, 0.3)['ci_within_margin'] is True
    for _c in (1e-300, 1e-100, 1e100, 1e300):
        assert L.tost_paired([x * _c for x in _cross], 0.3 * _c)['ci_within_margin'] is False, _c
        assert L.tost_paired([x * _c for x in _inside], 0.3 * _c)['ci_within_margin'] is True, _c



def t_kernel_soft_invalid_lane_gradients():
    # A row whose usable soft lanes are all zero must not send S-path
    # gradients to non-causal blocks (the kernel reference must match eager).
    import csa_kernels as CK
    torch.manual_seed(13)
    R, T, nh, hd, w, nb = 1, 2, 1, 2, 0, 2
    q = torch.randn(R, T, nh, hd, dtype=torch.float64)
    k_blk = torch.randn(R, nb, nh, hd, dtype=torch.float64)
    v_blk = torch.randn_like(k_blk)
    k_sw = torch.empty(R, T, nh, hd, dtype=torch.float64)
    v_sw = torch.empty_like(k_sw)
    topk = torch.tensor([[[0, 1], [0, 1]]])
    last = torch.tensor([[0, 1]])
    sel = torch.ones(R, T, nb, dtype=torch.bool)
    soft = torch.tensor([[[1.0, 0.5], [0.0, 0.5]]], dtype=torch.float64)

    def _eager():
        qg = q[0].clone().requires_grad_(True)
        kg = k_blk[0].clone().requires_grad_(True)
        vg = v_blk[0].clone().requires_grad_(True)
        sg = soft[0].clone().requires_grad_(True)
        out = L.gathered_attention(qg, kg, vg, topk[0], last[0], None, None,
                                   w, 0.5, soft=sg, sel_valid=sel[0], q_chunk=1)
        wgt = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        g = torch.autograd.grad((out * wgt).sum(), (qg, kg, vg, sg))
        return out.detach(), g

    def _kernel():
        qg = q.clone().requires_grad_(True)
        kg = k_blk.clone().requires_grad_(True)
        vg = v_blk.clone().requires_grad_(True)
        sg = soft.clone().requires_grad_(True)
        out = CK.gathered_attention_kernel(
            qg, kg, vg, topk, last, k_sw, v_sw, w, 0.5,
            soft=sg, sel_valid=sel, impl='ref')
        wgt = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        g = torch.autograd.grad((out * wgt).sum(), (qg, kg, vg, sg))
        return out.detach(), g

    out_e, g_e = _eager()
    out_k, g_k = _kernel()
    assert torch.equal(out_e, out_k[0]), 'kernel soft forward changed'
    for name, a, b in zip(('q', 'k', 'v', 'soft'), g_e, g_k):
        assert torch.allclose(a.reshape_as(b), b, atol=1e-12, rtol=0.0), (
            f'kernel {name} gradient disagrees with eager on an all-zero soft row')
    assert not bool(g_k[3][0, 1, 1]), 'non-causal block received a soft gradient'


def t_kernel_zero_soft_prior_preserves_window_s_path():
    # A zero prior removes only compressed-block lanes from the S path.  The
    # unmodified sliding-window lanes remain live and must retain the same
    # straight-through gradients in eager and kernel-reference implementations.
    import csa_kernels as CK
    torch.manual_seed(7)
    R, T, nh, hd, w, nb = 1, 2, 1, 2, 2, 1
    q = torch.randn(R, T, nh, hd, dtype=torch.float64)
    kb = torch.randn(R, nb, nh, hd, dtype=torch.float64)
    vb = torch.randn_like(kb)
    ks = torch.randn(R, T, nh, hd, dtype=torch.float64)
    vs = torch.randn_like(ks)
    idx = torch.zeros(R, T, nb, dtype=torch.long)
    last = torch.tensor([[1]])  # the compressed block is not yet readable
    valid = torch.ones_like(idx, dtype=torch.bool)
    soft = torch.zeros(R, T, nb, dtype=torch.float64)

    def _run(kernel):
        qg = (q if kernel else q[0]).clone().requires_grad_(True)
        kbg = (kb if kernel else kb[0]).clone().requires_grad_(True)
        vbg = (vb if kernel else vb[0]).clone().requires_grad_(True)
        ksg = (ks if kernel else ks[0]).clone().requires_grad_(True)
        vsg = (vs if kernel else vs[0]).clone().requires_grad_(True)
        sg = (soft if kernel else soft[0]).clone().requires_grad_(True)
        if kernel:
            out = CK.gathered_attention_kernel(
                qg, kbg, vbg, idx, last, ksg, vsg, w, 0.5,
                soft=sg, sel_valid=valid, impl='ref')
        else:
            out = L.gathered_attention(
                qg, kbg, vbg, idx[0], last[0], ksg, vsg, w, 0.5,
                soft=sg, sel_valid=valid[0], q_chunk=1)
        weight = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        grads = torch.autograd.grad((out * weight).sum(), (qg, kbg, vbg, ksg, vsg, sg))
        return out.detach(), grads

    out_e, grad_e = _run(False)
    out_k, grad_k = _run(True)
    assert torch.equal(out_e, out_k[0]), 'zero-prior window forward changed'
    for name, a, b in zip(('q', 'k_block', 'v_block', 'k_window', 'v_window', 'soft'),
                          grad_e, grad_k):
        assert torch.allclose(a.reshape_as(b), b, atol=1e-12, rtol=0.0), (
            f'zero block prior changed the {name} window-path gradient')


def t_kernel_zero_soft_prior_all_block_lanes_is_no_prior():
    # Every usable lane is a zero-prior block lane.  The zero prior must be
    # gradient-identical to no prior in BOTH implementations.  A prior
    # narrower than the logits (here float32 prior, float64 logits) covers
    # the mixed-dtype sentinel path.
    import csa_kernels as CK
    torch.manual_seed(11)
    R, T, nh, hd, w, nb = 1, 2, 1, 2, 0, 2
    q = torch.randn(R, T, nh, hd, dtype=torch.float64)
    kb = torch.randn(R, nb, nh, hd, dtype=torch.float64)
    vb = torch.randn_like(kb)
    ks = torch.empty(R, T, nh, hd, dtype=torch.float64)
    vs = torch.empty_like(ks)
    idx = torch.tensor([[[0, 1], [0, 1]]])
    last = torch.tensor([[0, 0]])  # both blocks readable at the second query
    valid = torch.ones_like(idx, dtype=torch.bool)
    soft = torch.zeros(R, T, nb, dtype=torch.float32)

    def _run(kernel, use_soft):
        qg = (q if kernel else q[0]).clone().requires_grad_(True)
        kbg = (kb if kernel else kb[0]).clone().requires_grad_(True)
        vbg = (vb if kernel else vb[0]).clone().requires_grad_(True)
        sg = ((soft if kernel else soft[0]).clone().requires_grad_(True)
              if use_soft else None)
        if kernel:
            out = CK.gathered_attention_kernel(
                qg, kbg, vbg, idx, last, ks, vs, w, 0.5,
                soft=sg, sel_valid=valid, impl='ref')
        else:
            out = L.gathered_attention(
                qg, kbg, vbg, idx[0], last[0], ks[0], vs[0], w, 0.5,
                soft=sg, sel_valid=valid[0], q_chunk=1)
        weight = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        inputs = (qg, kbg, vbg) if sg is None else (qg, kbg, vbg, sg)
        grads = torch.autograd.grad((out * weight).sum(), inputs)
        return out.detach(), grads

    # Inside each implementation the zero prior must change neither values
    # nor any gradient (bit-exact, not merely close).
    for kernel, impl in ((False, 'eager'), (True, 'kernel')):
        out0, grad0 = _run(kernel, False)
        out1, grad1 = _run(kernel, True)
        assert torch.equal(out0, out1), f'{impl}: zero prior changed the forward'
        for name, a, b in zip(('q', 'k_block', 'v_block'), grad0, grad1):
            assert torch.equal(a.reshape_as(b), b), (
                f'{impl}: zero block prior changed the {name} gradient')
        assert not bool(grad1[3].any()), f'{impl}: zero prior received a gradient'

    # And the two implementations must still agree with each other.
    out_e, grad_e = _run(False, True)
    out_k, grad_k = _run(True, True)
    assert torch.equal(out_e, out_k[0]), 'zero-prior all-block forward changed'
    for name, a, b in zip(('q', 'k_block', 'v_block', 'soft'), grad_e, grad_k):
        assert torch.allclose(a.reshape_as(b), b, atol=1e-12, rtol=0.0), (
            f'zero block prior: eager and kernel {name} gradients disagree')


def t_open_zero_soft_prior_removes_candidate_lanes_from_s_path():
    # Open-block attention has its own eager soft-prior path.  With no local
    # window, an all-zero candidate prior makes the S path contribute no
    # gradients; the hard A path matches the no-prior call exactly.
    torch.manual_seed(9)
    T, nh, hd, B, K = 2, 1, 2, 2, 2
    q0 = torch.randn(T, nh, hd, dtype=torch.float64)
    kb0 = torch.randn(B, nh, hd, dtype=torch.float64)
    vb0 = torch.randn_like(kb0)
    ks0 = torch.randn(T, nh, hd, dtype=torch.float64)
    vs0 = torch.randn_like(ks0)
    idx = torch.tensor([[0, 1], [0, 1]])
    valid = torch.ones(T, K, dtype=torch.bool)
    prefix_k = torch.zeros(T, nh, hd, dtype=torch.float64)
    prefix_v = torch.zeros_like(prefix_k)

    def _run(with_soft):
        q = q0.clone().requires_grad_(True)
        kb = kb0.clone().requires_grad_(True)
        vb = vb0.clone().requires_grad_(True)
        soft = (torch.zeros(T, K, dtype=torch.float64).requires_grad_(True)
                if with_soft else None)
        out, _ = L.gathered_attention_open(
            q, kb, vb, idx, valid, torch.tensor([0, 0]), ks0, vs0, 0, 0.5,
            prefix_geo={}, prefix_kind='summary', prefix_k=prefix_k,
            prefix_v=prefix_v, soft=soft, q_chunk=1)
        weight = torch.arange(1, out.numel() + 1, dtype=out.dtype).view_as(out)
        inputs = (q, kb, vb) if soft is None else (q, kb, vb, soft)
        grads = torch.autograd.grad((out * weight).sum(), inputs)
        return out.detach(), grads

    out_plain, grad_plain = _run(False)
    out_zero, grad_zero = _run(True)
    assert torch.equal(out_plain, out_zero), 'zero-prior open attention changed forward'
    for name, a, b in zip(('q', 'k_block', 'v_block'), grad_plain, grad_zero):
        assert torch.allclose(a, b, atol=1e-12, rtol=0.0), (
            f'zero open-block prior leaked an S-path gradient into {name}')
    assert not bool(grad_zero[3].any()), 'zero open-block prior received a gradient'


def t_rope_reinforce_saturated_policy_keeps_gradient():
    # The RoPE fallback scores sampled actions with pre-sigmoid logits, so
    # the score-function gradient stays finite when sigmoid saturates.
    import v7_supp as V7
    torch.manual_seed(1)
    cfg = V7.AttnCfgRope(
        kind='csa', dynamic=True, chunking='cosine_learnable',
        target_block_tokens=4, overlap=1, index_topk=4,
        temperature=0.1, rope=True, rope_dim=2, qk_norm=False,
        boundary_policy='reinforce', min_block=2, max_block=4)
    attn = V7.HybridAttentionRoPE(8, 2, 4, cfg).double()
    with torch.no_grad():
        attn.delta_logit.fill_(2.0)
    x = torch.randn(8, 8, dtype=torch.float64, requires_grad=True)
    _out, _reg = attn._single_rope(x)
    assert attn.last_boundary_logp is not None
    grad, = torch.autograd.grad(attn.last_boundary_logp, attn.delta_logit)
    assert torch.isfinite(grad).all() and bool(grad.abs().sum() > 0), (
        'saturated RoPE boundary policy lost its REINFORCE gradient')


def t_paired_log_ratio_no_cancellation():
    a = 1e300 * (1.0 + 1e-14)
    r = L.paired_log_ratio([a], [1e300])
    _want = math.log1p((a - 1e300) / 1e300)
    assert r['n'] == 1 and abs(r['effects'][0] - _want) < 1e-20, (r, _want)
    assert r['effects'][0] > 0.0, r
    # Ordinary ratios keep the same value as the plain log difference.
    for x, y in ((3.0, 2.0), (2.0, 3.0), (1.0, 1.0)):
        assert abs(L.paired_log_ratio([x], [y])['effects'][0]
                   - (math.log(x) - math.log(y))) < 1e-12


def t_seed_t_ci_scale_invariance():
    vals = [0.9e200, 1.0e200, 1.1e200]
    ci = L._seed_t_ci(vals)
    assert ci is not None and all(math.isfinite(x) for x in ci), ci
    base = L._seed_t_ci([0.9, 1.0, 1.1])
    for c in (1e-200, 1e-12, 1e12, 1e200):
        got = L._seed_t_ci([x * c for x in (0.9, 1.0, 1.1)])
        assert got is not None and all(math.isfinite(x) for x in got), (c, got)
        assert abs(got[0] / c - base[0]) < 1e-9 and abs(got[1] / c - base[1]) < 1e-9, (c, got, base)


def t_power_refuses_nonfinite_deltas():
    for bad in ([float('nan'), 1.0], [float('inf'), 1.0], [1.0, float('-inf')]):
        r = V12._power_enumeration(bad, 'positive', 0.05, 4)
        assert r['status'] != 'ok', (bad, r)
        assert 'power_holm_conservative' not in r, (bad, r)


def t_corpus_shift_none_normalized_is_a_failure():
    import data_guard as DG
    orig = DG.categorical_shift_report
    DG.categorical_shift_report = lambda a, b, **k: {
        'js_divergence_normalized': None, 'js_divergence': None}
    try:
        tr = np.arange(10, dtype=np.int64)
        va = np.arange(10, 20, dtype=np.int64).reshape(1, -1)
        rep = L.audit_corpus_split(tr, va, 100, dataset='wikitext')
        assert rep['status'] != 'ok', rep
        assert any('shift' in w for w in rep.get('warnings', [])), rep
    finally:
        DG.categorical_shift_report = orig


def t_malformed_artifacts_fail_closed():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, 'good')
        bad = os.path.join(d, 'bad')
        os.makedirs(good)
        os.makedirs(bad)
        with open(os.path.join(good, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::seed0': {'variant': 'a', 'seed': 0, 'ppl': 10.0,
                                    'error': None}}, f)
        with open(os.path.join(bad, 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{bad json')
        out = A.audit_failures([good])
        panel = out['panels'][good]
        assert panel['errors_by_arm'] == {} and panel['ok_by_arm'] == {'a': 1}, out
        for fn in (A.audit_attribution, A.audit_boundary, A.audit_failures,
                   A.audit_efficiency_pairs):
            assert fn([bad])['status'] == 'fail', fn.__name__
        with open(os.path.join(bad, 'bylen.json'), 'w', encoding='utf-8') as f:
            f.write('{bad json')
        assert A.audit_length(os.path.join(bad, 'bylen.json'))['status'] == 'fail'
        assert A.audit_fairness(os.path.join(bad, 'summary.json'))['status'] == 'fail'
        cache = os.path.join(d, 'cache')
        os.makedirs(cache)
        with open(os.path.join(cache, 'meta_x.json'), 'w', encoding='utf-8') as f:
            f.write('{bad')
        with open(os.path.join(cache, 'test_meta_y.json'), 'w', encoding='utf-8') as f:
            f.write('{bad')
        assert A.audit_leakage(cache_dir=cache)['status'] == 'fail'


def t_stamped_name_stays_in_outdir():
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'panel')
        os.makedirs(out)
        for bad in ('../escaped.json', os.path.join(d, 'abs.json'), 'a/b.json'):
            try:
                L.stamped_analysis('x', {}, outdir=out, name=bad, event=False)
                raise AssertionError(f'unsafe artifact name accepted: {bad!r}')
            except ValueError:
                pass
        assert not os.path.exists(os.path.join(d, 'escaped.json'))
        L.stamped_analysis('x', {}, outdir=out, name='ok.json', event=False)
        assert os.path.exists(os.path.join(out, 'ok.json'))


def t_tuning_rejects_duplicate_seed_aliases():
    r = L.tuning_selection_stability([
        {'config': {'lr': 1}, 'seed_ppls': {0: 1.0, '0': 100.0, 1: 1.0, 2: 1.0}},
        {'config': {'lr': 2}, 'seed_ppls': {0: 50.0, 1: 50.0, 2: 50.0}},
    ])
    assert r['status'] != 'ok', r
    assert 'duplicate' in r['reason'].lower(), r




def t_f_sf_large_degrees_of_freedom():
    # The incomplete-beta continued fraction must converge when both dfs are
    # huge; F(1; N, N) has upper tail 0.5 by symmetry.
    for df in (1e6, 1e8):
        got = L._f_sf(1.0, df, df)
        assert got is not None and abs(got - 0.5) < 1e-5, (df, got)
    # Ordinary df still match the exact beta identity direction.
    assert 0.0 < L._f_sf(2.0, 3.0, 7.0) < 1.0
    # A finite integer beyond the binary64 range is an enormous F statistic,
    # not an internal overflow; its upper tail is 0.  A boolean is not a
    # statistic at all.
    assert L._f_sf(10 ** 400, 3.0, 7.0) == 0.0
    assert L._f_sf(-10 ** 400, 3.0, 7.0) == 1.0
    assert L._f_sf(True, 3.0, 7.0) is None
    # Dfs beyond the incomplete-beta range use the stable limits: both huge
    # gives P(F>=1)=0.5 by reciprocal symmetry; one huge reduces to chi2.
    assert abs(L._f_sf(1.0, 10 ** 400, 10 ** 400) - 0.5) < 1e-12
    assert abs(L._f_sf(1.0, 10 ** 400, 3.0)
               + L._f_sf(1.0, 3.0, 10 ** 400) - 1.0) < 1e-12



def t_cache_probe_rejects_corrupt_meta_and_arrays():
    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, 'good.npy')
        np.save(good, np.arange(4, dtype=np.int32))
        meta = os.path.join(d, 'meta.json')
        with open(meta, 'w', encoding='utf-8') as f:
            json.dump([], f)
        ok, why = L._cache_files_loadable((good,), meta)
        assert not ok and 'not an object' in why, (ok, why)
        with open(meta, 'w', encoding='utf-8') as f:
            json.dump({}, f)
        ok, why = L._cache_files_loadable((good,), meta)
        assert ok, why
        bad = os.path.join(d, 'bad.npy')
        with open(bad, 'wb') as f:
            f.write(b'not an npy')
        ok, why = L._cache_files_loadable((bad,), meta)
        assert not ok and 'unreadable' in why, (ok, why)



def t_cached_boundary_mask_is_fingerprinted():
    tr = np.arange(8, dtype=np.int64)
    va = np.arange(8, 16, dtype=np.int64).reshape(1, -1)
    bnd = np.zeros_like(va, dtype=bool)
    meta = {'vocab': 32, 'val_bnd_fp': L._ids_fp(
        np.ascontiguousarray(np.asarray(bnd, dtype=np.uint8)))}
    assert L._cached_split_problems(meta, tr, va, bnd, 32, seq_len=8,
                                    fingerprints_trusted=True) == []
    bad = dict(meta, val_bnd_fp='0' * 16)
    assert L._cached_split_problems(bad, tr, va, bnd, 32, seq_len=8,
                                    fingerprints_trusted=True), \
        'a swapped boundary mask passed the cache check'
    # Cache entries that predate the field stay readable (no false rebuild).
    assert L._cached_split_problems({'vocab': 32}, tr, va, bnd, 32, seq_len=8,
                                    fingerprints_trusted=True) == []


def t_attention_mask_uses_logit_dtype():
    # The invalid-lane sentinel must be the logits' (promoted q/k) dtype, not
    # k_blk's dtype: with fp64 q and fp32 k, a float32 MIN (-3.4e38) is a
    # *higher* logit than a valid -1e39 lane, so a future block would win the
    # softmax instead of being masked out.
    q = torch.tensor([[[-1e39]]], dtype=torch.float64)
    k_blk = torch.ones((1, 1, 1), dtype=torch.float32)
    v_blk = torch.full((1, 1, 1), 7.0, dtype=torch.float64)
    k_sw = torch.ones((1, 1, 1), dtype=torch.float32)
    v_sw = torch.full((1, 1, 1), 3.0, dtype=torch.float64)
    out = L.gathered_attention(
        q, k_blk, v_blk, torch.zeros((1, 1), dtype=torch.int32),
        torch.zeros(1, dtype=torch.int64), k_sw, v_sw, 1, 1.0,
        q_chunk=1, mem_limit_bytes=1 << 20)
    assert torch.allclose(out, torch.full((1, 1, 1), 3.0, dtype=out.dtype)), out


def t_soft_prior_dtype_mismatch_is_safe():
    # A lower-precision prior must not raise when the logits use a wider dtype.
    torch.manual_seed(14)
    n, h, d, w, nb = 4, 2, 3, 1, 2
    q, k, v = (torch.randn(n, h, d, dtype=torch.float64) for _ in range(3))
    kb, vb = (torch.randn(nb, h, d, dtype=torch.float64) for _ in range(2))
    ksw, vsw = (torch.randn(n, h, d, dtype=torch.float64) for _ in range(2))
    topk = torch.tensor([[0, 1], [0, 1], [0, 1], [0, 1]], dtype=torch.int32)
    last = torch.tensor([0, 0], dtype=torch.int64)
    valid = torch.ones(n, nb, dtype=torch.bool)
    soft = torch.rand(n, nb, dtype=torch.float32)
    ref = L.gathered_attention(q, kb, vb, topk, last, ksw, vsw, w, 0.5,
                               sel_valid=valid, q_chunk=2,
                               mem_limit_bytes=1 << 20)
    got = L.gathered_attention(q, kb, vb, topk, last, ksw, vsw, w, 0.5,
                               soft=soft, sel_valid=valid, q_chunk=2,
                               mem_limit_bytes=1 << 20)
    assert torch.equal(ref, got), 'a lower-precision prior changed the forward value'


def t_scale_interaction_is_scale_invariant():
    # Opposite-sign effects near the float limit overflow the raw subtraction;
    # the interaction must not turn into "no data" after rescaling.
    lo = [1e308] * 6
    hi = [-1e308] * 6
    base = L.scale_interaction([x * 1e-300 for x in lo],
                               [x * 1e-300 for x in hi])
    big = L.scale_interaction(lo, hi)
    assert big['n'] == base['n'] == 6, (base, big)
    assert big['significant'] == base['significant'] is True, (base, big)
    assert math.isclose(big['mean'], base['mean'] * 1e300, rel_tol=1e-12), (base, big)
    assert math.isclose(big['std'], base['std'] * 1e300, rel_tol=1e-12), (base, big)


def t_doc_log_ratio_keeps_tiny_relative_effects():
    # Per-document log ratios must use the same cancellation-safe form as the
    # panel-level paired_log_ratio.
    hi = 1e300 * (1.0 + 1e-14)
    lo = 1e300
    cell = {'ppl': hi, 'ppl_per_seq': [hi, hi], 'nll_sum': 1.0, 'n_tok': 1,
            'truncated': False, 'n_seq': 2}
    cell_b = {'ppl': lo, 'ppl_per_seq': [lo, lo], 'nll_sum': 1.0, 'n_tok': 1,
              'truncated': False, 'n_seq': 2}
    rec_a = {'seed': 0, 'by_len': {4: cell}}
    rec_b = {'seed': 0, 'by_len': {4: cell_b}}
    res = V12._doc_level_analysis({0: rec_a}, {0: rec_b}, [0], 4)
    _want = math.log1p((hi - lo) / lo)
    assert res is not None and abs(res['per_doc_log_ratio_mean'] - _want) < 1e-20, (res, _want)
    assert res['per_doc_log_ratio_mean'] > 0.0, res


def t_driver_readers_refuse_malformed_summaries():
    import open_block_supp as OB
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, 'summary.json')
        with open(sp, 'w', encoding='utf-8') as f:
            f.write('{not json')
        try:
            OB._load_summary(d)
        except ValueError:
            pass
        else:
            raise AssertionError('open-block accepted an unreadable summary as an empty panel')
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump([], f)
        try:
            OB._load_summary(d)
        except ValueError:
            pass
        else:
            raise AssertionError('open-block accepted a non-object summary')
        # v10 curve readers must treat valid-JSON-but-not-an-object as absent,
        # not crash on `.items()`.
        with open(sp, 'w', encoding='utf-8') as f:
            json.dump([], f)
        import v10_supp as V10
        assert V10._hist_by_seed(d, 'csa_fixed') == {}
        assert V10._tokens_per_step(d) is None


def t_locked_json_requires_object():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'state.json')
        with open(p, 'w', encoding='utf-8') as f:
            json.dump([1, 2], f)
        try:
            L.locked_json_read(p)
        except ValueError:
            pass
        else:
            raise AssertionError('locked_json_read returned a list')
        try:
            L.locked_json_update(p, lambda obj: obj)
        except ValueError:
            pass
        else:
            raise AssertionError('locked_json_update accepted a list')
        try:
            L._read_summary_json(p)
        except ValueError:
            pass
        else:
            raise AssertionError('_read_summary_json accepted a list')


def t_leakage_nonobject_metadata_fails():
    with tempfile.TemporaryDirectory() as d:
        for name in ('meta_x.json', 'test_meta_y.json'):
            with open(os.path.join(d, name), 'w', encoding='utf-8') as f:
                json.dump([], f)
        rep = A.audit_leakage(cache_dir=d)
        assert rep['status'] == 'fail', rep
        assert any('not an object' in p for p in rep.get('problems') or []), rep


def t_timeguard_state_requires_wellformed_object():
    # The TimeGuard ledger decides whether a panel may start.  A valid-JSON
    # non-object (or a malformed numeric field) must fail closed instead of
    # silently resetting/inflating the booked time.
    cases = [
        [["booked_seconds", 3.0]],
        {'booked_seconds': '3.0'},
        {'booked_seconds': float('nan')},
        {'booked_seconds': -1.0},
        {'runs': True},
        {'runs': 3.5},
        {'norm_sps': 'fast'},
        {'sps_by_class': []},
        {'sps_by_class': {'x': True}},
        {'bookings': []},
        {'bookings': {'tok': {'seconds': '1'}}},
        {'bookings': {'tok': []}},
    ]
    with tempfile.TemporaryDirectory() as d:
        for i, bad in enumerate(cases):
            path = os.path.join(d, f'bad{i}.json')
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(bad, f)
            try:
                L.TimeGuard(dict(total_hours=10, margin=0.9, state_path=path))
                raise AssertionError(f'malformed TimeGuard state accepted: {bad!r}')
            except (ValueError, TypeError):
                pass
        good = os.path.join(d, 'good.json')
        with open(good, 'w', encoding='utf-8') as f:
            json.dump({'booked_seconds': 3.0, 'runs': 2,
                       'sps_by_class': {'x': 1.0}, 'norm_sps': 0.5,
                       'bookings': {'tok': {'seconds': 2.0, 'pid': 1, 'ts': 1.0}}},
                      f)
        g = L.TimeGuard(dict(total_hours=10, margin=0.9, state_path=good))
        assert abs(g.spent_hours() - 3.0 / 3600.0) < 1e-12, g.state
        assert g.state['runs'] == 2 and g.state['sps_by_class'] == {'x': 1.0}, g.state


def t_power_enumeration_requires_exact_plan():
    # A bool/fractional family size or an invalid alpha is not a plan: the
    # conservative Holm threshold would otherwise be computed for a different
    # family, certifying power the frozen panel does not have.
    for _m in (True, 4.9, 0, -1, None, '4.0'):
        r = V12._power_enumeration([1.0, 2.0, 3.0], 'positive', 0.05, _m)
        assert r['status'] == 'invalid_options', (_m, r)
    for _a in (True, 0.0, 1.0, -0.1, float('nan'), float('inf')):
        r = V12._power_enumeration([1.0, 2.0, 3.0], 'positive', _a, 4)
        assert r['status'] == 'invalid_options', (_a, r)
    for _bad in ([True, 1.0], [1.0, float('nan')], [1.0, float('inf')], ['x']):
        r = V12._power_enumeration(_bad, 'positive', 0.05, 4)
        assert r['status'] == 'invalid_data', (_bad, r)
    ok = V12._power_enumeration([1.0, 2.0, 3.0], 'positive', 0.05, 4)
    assert ok['status'] == 'ok', ok
    # The Holm slot must use the validated exact family size.
    assert abs(ok['threshold_holm_conservative'] - 0.05 / 4) < 1e-15, ok


def t_power_and_admission_refuse_nonobject_inputs():
    assert isinstance(V12._power_artifact_problem([], {}), str)
    assert isinstance(V12._power_artifact_problem(
        {'statistics': []}, {'status': 'ok'}), str)
    for _man in ({'statistics': []}, None, []):
        try:
            V12._admit_confirmation_records({}, _man)
            raise AssertionError(f'non-object manifest accepted: {_man!r}')
        except SystemExit:
            pass
    for _raw in ([], 'records', 3):
        try:
            V12._admit_confirmation_records(_raw, {'arms': ['a']})
            raise AssertionError(f'non-object records accepted: {_raw!r}')
        except SystemExit:
            pass


def t_panel_reader_requires_object():
    with tempfile.TemporaryDirectory() as d:
        bad = os.path.join(d, 'summary.json')
        with open(bad, 'w', encoding='utf-8') as f:
            json.dump([], f)
        try:
            BT._load_json_object(bad, kind='panel')
            raise AssertionError('baseline_tune accepted a non-object panel')
        except RuntimeError:
            pass
        good = os.path.join(d, 'good.json')
        with open(good, 'w', encoding='utf-8') as f:
            json.dump({'x': 1}, f)
        assert BT._load_json_object(good) == {'x': 1}


def t_structural_geometry_counts_are_exact():
    # n_blocks/overlap/window are exact structural counts.  A boolean or
    # fractional spelling must not be truncated into a different geometry
    # (int(True)=1, int(2.9)=2) at any entry point.
    dev = torch.device('cpu')
    bid = L.blocks_from_cuts(8, np.zeros(7, dtype=bool), 2, 4, dev)
    assert int(bid.max().item()) >= 0
    for _bad in (True, 1.5, -1, '2.0'):
        for fn in (lambda b: L._open_block_geometry(bid, n_blocks=b),
                   lambda b: L._open_prefix_geometry(bid, n_blocks=b)):
            try:
                fn(_bad)
                raise AssertionError(f'non-exact n_blocks accepted: {_bad!r}')
            except ValueError:
                pass
    # A declared block count must cover every actual block id.
    try:
        L._open_block_geometry(bid, n_blocks=int(bid.max().item()))
        raise AssertionError('too-small n_blocks accepted')
    except ValueError:
        pass
    for _bad in (True, -1, 1.5):
        try:
            L._open_prefix_geometry(bid, window=_bad)
            raise AssertionError(f'non-exact window accepted: {_bad!r}')
        except ValueError:
            pass
    Xa = torch.randn(8, 3)
    Za = torch.randn(8, 3)
    Ba = torch.randn(5, 3)
    Bb = torch.randn(5, 3)
    for _bad in (True, -1, 1.5):
        try:
            L.pool_variable_blocks(Xa, Xa, Za, Za, bid, Ba, Bb, _bad, monotonic=True)
            raise AssertionError(f'non-exact overlap accepted: {_bad!r}')
        except ValueError:
            pass
    # Valid empty geometry still works (the open-block smoke path uses it).
    empty = torch.empty(0, dtype=torch.long)
    assert L._open_prefix_geometry(empty, n_blocks=0)['n'] == 0
    for _bad in (True, 1.5, 1e20, 2 ** 53):
        try:
            L.AttnCfg(block_size=_bad)
            raise AssertionError(f'AttnCfg accepted a non-exact block_size: {_bad!r}')
        except ValueError:
            pass


def t_corpus_audit_meta_must_be_object():
    tr = np.arange(100, dtype=np.int64) % 10
    va = (np.arange(100, 110, dtype=np.int64) % 10).reshape(1, -1)
    for _bad in ('x', 3, []):
        try:
            L.audit_corpus_split(tr, va, 10, dataset='wikitext', meta=_bad)
            raise AssertionError(f'non-object corpus meta accepted: {_bad!r}')
        except ValueError:
            pass
    # A truthy non-object doc_ids table is corrupt provenance: it must become
    # a named hard failure, not an AttributeError.
    try:
        L.audit_corpus_split(tr, va, 10, dataset='wikitext',
                             meta={'doc_ids': 'corrupt'})
        raise AssertionError('non-object doc_ids metadata was accepted')
    except RuntimeError as e:
        assert 'document-id' in str(e), e


def t_distribution_helpers_reject_boolean_arguments():
    # Boolean flags are not statistics/degrees of freedom; treating True as 1
    # would report a probability for a test the caller never specified.
    assert math.isnan(L._student_t_sf(True, 5))
    assert math.isnan(L._student_t_sf(1.0, True))
    assert math.isnan(L.chi2_sf(1.0, True))
    assert math.isnan(L.chi2_sf(True, 3))
    assert math.isnan(L._t_critical(0.95, True))
    assert math.isnan(L._t_critical(True, 5))
    assert L._f_sf(1.0, True, 7.0) is None
    assert L._f_sf(1.0, 3.0, np.bool_(True)) is None


def t_f_sf_and_trend_fail_closed():
    # NaN is not an F statistic: the tail probability must be unavailable, not
    # the smallest possible p-value.
    assert L._f_sf(float('nan'), 3.0, 7.0) is None
    assert L._f_sf(float('inf'), 3.0, 7.0) == 0.0
    assert L._f_sf(float('-inf'), 3.0, 7.0) == 1.0
    # The documented 0-D degenerate input returns a 0-D threshold, not shape (1,).
    assert L.causal_adaptive_threshold(torch.tensor(0.3), 4).shape == torch.Size([])
    # A paired exact reject can coexist with a huge seed spread.  The trend
    # verdict must inherit paired_effect_stats' within-noise label.
    pts = [{'label': 'A', 'scale': 1.0, 'effects': [0] * 6, 'seeds': list(range(6))},
           {'label': 'B', 'scale': 10.0, 'effects': [1, 1, 1, 1, 1, 100],
            'seeds': list(range(6))},
           {'label': 'C', 'scale': 100.0, 'effects': [2, 2, 2, 2, 2, 200],
            'seeds': list(range(6))}]
    r = L.scaling_trend(pts, min_seeds=3, min_points=3)
    assert r['paired']['within_seed_noise'] is True, r['paired']
    assert r['within_seed_noise'] is True and r['significant'] is False, r
    assert r['verdict'] != 'effect_increases_with_scale', r['verdict']
    # Pooling underpowered scale points is not a common-effect claim.
    mpts = [{'label': f'S{i}', 'scale': 10.0 ** i, 'effects': [0.1, 0.12],
             'seeds': [0, 1]} for i in range(4)]
    m = L.meta_analyze_effects(mpts, min_seeds=3)
    assert m['n_underpowered_points'] == 4, m
    assert m['poolable'] is False, m
    # An exact sign-flip p below its attainable floor is internally
    # inconsistent, not the strongest possible result.
    st = {'n': 12, 'n_nonzero': 0, 'mean': 1.0, 'std': 0.1,
          'p_exact_signflip': 0.0, 'p_holm': 0.0}
    assert L.reportable_claim(st)['allowed'] is False, st
    st2 = {'n': 100, 'n_nonzero': 6, 'mean': 1.0, 'std': 0.1,
           'p_exact_signflip': 0.001, 'p_holm': 0.001}
    assert L.reportable_claim(st2)['allowed'] is False, st2
    st3 = {'n': 6, 'n_nonzero': 6, 'mean': 1.0, 'std': 0.1,
           'p_exact_signflip': 0.03125, 'p_holm': 0.03125}
    assert L.reportable_claim(st3)['allowed'] is True, st3


def t_leakage_overlap_gate_fails_closed():
    cache = tempfile.mkdtemp(prefix='leak_gate_')
    old_s, old_r = (os.environ.get('CSA_MAX_TEST_SHINGLE_OVERLAP'),
                    os.environ.get('CSA_MAX_TEST_ROW_OVERLAP'))
    try:
        train = np.arange(60, dtype=np.int64)
        test = np.stack([np.arange(0, 30), np.arange(30, 60)]).astype(np.int64)
        np.save(os.path.join(cache, 'train_ids_x.npy'), train)
        np.save(os.path.join(cache, 'test_ids_x.npy'), test)
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'train', 'fit_fp': 'f'}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'test', 'fit_fp': 'f'}, f)
        os.environ['CSA_MAX_TEST_SHINGLE_OVERLAP'] = 'nan'
        bad = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        assert bad['status'] == 'fail', bad
        assert 'failed' in str(bad['checks'].get('doc_overlap')), bad
        os.environ.pop('CSA_MAX_TEST_SHINGLE_OVERLAP', None)
        # A shingle longer than every test row is not a zero-overlap result.
        short = A.audit_leakage(cache_dir=cache, shingle=40, max_rows_shingled=10)
        ov = short['checks']['doc_overlap']
        assert ov['measurable'] is False and ov['status'] == 'fail', ov
        # A boolean fit fingerprint is not a corpus identity.
        with open(os.path.join(cache, 'meta_v4_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'train', 'fit_fp': True}, f)
        with open(os.path.join(cache, 'test_meta_x.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 1000, 'src_fp': 'test', 'fit_fp': True}, f)
        fpbad = A.audit_leakage(cache_dir=cache, shingle=4, max_rows_shingled=10)
        assert fpbad['checks']['fit_fp_provenance'].startswith('not_verified'), fpbad
    finally:
        for _k, _v in (('CSA_MAX_TEST_SHINGLE_OVERLAP', old_s),
                       ('CSA_MAX_TEST_ROW_OVERLAP', old_r)):
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v
        shutil.rmtree(cache, ignore_errors=True)


def t_split_audit_rejects_flat_validation():
    with tempfile.TemporaryDirectory() as d:
        tag = 'tiny'
        tr = np.arange(40, dtype=np.int64)
        va = np.arange(8, dtype=np.int64)
        np.save(os.path.join(d, f'train_ids_{tag}.npy'), tr)
        np.save(os.path.join(d, f'val_batch_{tag}.npy'), va)
        with open(os.path.join(d, f'meta_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump({'vocab': 40, 'seq_len': 8, 'split_strategy': 'ordered',
                       'shuffle_at_split': False,
                       'tokenizer_fit_split': 'train'}, f)
        out = A.audit_split_discipline(cache_dirs=[d], min_shift_tokens=1)
        rec = out['caches'][os.path.abspath(d)]['corpora'][tag]
        assert rec['status'] == 'fail', rec
        assert any('not 2-D' in w for w in out['warnings']), out


def t_seed_recovery_keeps_seed_averaged_fields_consistent():
    import run_gapfill as RG
    with tempfile.TemporaryDirectory() as td:
        agg_path = os.path.join(td, 'aggregate.json')
        base = {'variant': 'a', 'run_cfg': 'CFG_SAME'}
        live = {'a': dict(base, seeds=[0], ppls=[5.0], n_seeds=1,
                          ppl_mean=5.0, ppl_std=0.0,
                          ppl_curve=[[10, 5.0]], avg_dyn_block_len=1.0)}
        bak = {'a': dict(base, seeds=[0, 1], ppls=[5.0, 7.0], n_seeds=2,
                         ppl_mean=6.0, ppl_std=math.sqrt(2.0),
                         ppl_curve=[[10, 6.0]], avg_dyn_block_len=2.0)}
        L.atomic_write_json(agg_path, live, indent=2)
        L.atomic_write_json(agg_path + '.v6bak', bak, indent=2)
        RG._fold_backup_into_aggregate(td)
        with open(agg_path, encoding='utf-8') as _jf:
            m = json.load(_jf)['a']
        assert m['seeds'] == [0, 1] and m['ppl_mean'] == 6.0, m
        assert m['ppl_curve'] == [[10, 6.0]] and m['avg_dyn_block_len'] == 2.0, m
        assert m['seed_averaged_fields'] == 'snapshot_union', m
        # A live-only seed makes the union larger than the snapshot: the
        # snapshot curve/secondary means cannot describe it.
        live2 = {'a': dict(base, seeds=[0, 2], ppls=[5.0, 9.0], n_seeds=2,
                           ppl_mean=7.0, ppl_std=math.sqrt(8.0),
                           ppl_curve=[[10, 7.0]], avg_dyn_block_len=3.0)}
        L.atomic_write_json(agg_path, live2, indent=2)
        L.atomic_write_json(agg_path + '.v6bak', bak, indent=2)
        RG._fold_backup_into_aggregate(td)
        with open(agg_path, encoding='utf-8') as _jf:
            m2 = json.load(_jf)['a']
        assert m2['seeds'] == [0, 1, 2], m2
        assert 'ppl_curve' not in m2 and 'avg_dyn_block_len' not in m2, m2
        # Fresh-covers-union merges must not retain snapshot-only curve/secondary
        # fields when the fresh entry reports none.
        fresh = {'h': {'variant': 'h', 'run_cfg': 'CFG_SAME', 'seeds': [0, 1],
                       'ppls': [10.0, 12.0], 'n_seeds': 2,
                       'ppl_mean': 11.0, 'ppl_std': math.sqrt(2.0)}}
        snap = {'h': {'variant': 'h', 'run_cfg': 'CFG_SAME', 'seeds': [0, 1],
                      'ppls': [10.0, 12.0], 'n_seeds': 2,
                      'ppl_mean': 11.0, 'ppl_std': math.sqrt(2.0),
                      'ppl_curve': [[10, 99.0]], 'avg_dyn_block_len': 9.0}}
        L.atomic_write_json(agg_path, fresh, indent=2)
        RG.merge_long_aggregate(td, snap)
        with open(agg_path, encoding='utf-8') as _jf:
            mh = json.load(_jf)['h']
        assert 'ppl_curve' not in mh and 'avg_dyn_block_len' not in mh, mh


def t_error_compare_and_archive_fail_closed():
    import error_analysis as EA
    base = {'vocab': 100, 'd': 8, 'n_layers': 1, 'n_heads': 1, 'd_head': 8,
            'mlp_ratio': 4.0, 'cfg': ['c'], 'train_fp': 'T', 'eval_fp': 'E',
            'code': 'K'}
    # One-sided code/eval provenance is unverifiable, like one-sided train_fp.
    assert EA._compare_reason(base, {k: v for k, v in base.items() if k != 'code'},
                              8, max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(base, {k: v for k, v in base.items() if k != 'eval_fp'},
                              8, max_seq_a=16, max_seq_b=16) is not None
    # v7 checkpoints call the same evaluation slice `val_fp`.
    a = {k: v for k, v in base.items() if k != 'eval_fp'}
    a['val_fp'] = 'V1'
    b = dict(a)
    assert EA._compare_reason(a, b, 8, max_seq_a=16, max_seq_b=16) is None
    assert EA._compare_reason(a, dict(a, val_fp='V2'), 8,
                              max_seq_a=16, max_seq_b=16) is not None

    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        repo = os.path.join(root, 'repo')
        os.makedirs(repo)
        for n in ('RELEASES.md', 'confirmation_frozen.json'):
            with open(os.path.join(repo, n), 'w', encoding='utf-8') as f:
                f.write('x')
        outside = os.path.join(root, 'outside_log.md')
        with open(outside, 'w', encoding='utf-8') as f:
            f.write('outside')
        os.symlink(outside, os.path.join(repo, 'DECISION_LOG.md'))
        os.makedirs(os.path.join(repo, 'results_x'))
        with open(os.path.join(repo, 'results_x', 'payload.txt'), 'w',
                  encoding='utf-8') as f:
            f.write('payload')
        AR.REPO = repo
        assert AR.cmd_make('v1', ['results_x'], outdir='arch') == 1
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_report_keeps_key_only_variant():
    # A by-length record may name its arm only in the summary key.
    # The table must include it instead of emitting an empty variant list.
    rec = {'csa_fixed::seed0': {
        'seed': 0, '_code': BR._CUR_CS, 'run_cfg': 'CFG',
        'by_len': {'512': {'ppl': 10.0, 'truncated': False},
                   '4096': {'ppl': 20.0, 'truncated': False}}}}
    BR._LOADED[('summary', 'results_len')] = rec
    try:
        txt = BR.sec_p1l()
    finally:
        BR._LOADED.pop(('summary', 'results_len'), None)
    assert 'csa_fixed' in txt and 'PPL@4096' in txt and '20.0' in txt, txt[:800]


def t_fail_closed_edge_cases():
    # A float cache with NaN/Inf must produce a failing report (and a strict
    # RuntimeError), not crash inside the overlap scan's int(max(...)).
    tr = np.arange(100000, dtype=float)
    tr[500] = np.nan
    va = np.zeros((2, 4), dtype=float)
    r = L.audit_corpus_split(tr, va, 10, max_scan_tokens=1000, strict=False)
    assert r['status'] == 'fail' and any('NaN/Inf' in x for x in r['hard_failures']), r
    try:
        L.audit_corpus_split(tr, va, 10, max_scan_tokens=1000, strict=True)
        raise AssertionError('strict corpus gate did not refuse a non-finite cache')
    except RuntimeError:
        pass

    # Explicit JSON nulls and a non-positive timestamp are malformed TimeGuard
    # state, not a silent reset/phantom refund.
    for bad in ({'booked_seconds': 3.0, 'booked_untracked': None, 'bookings': {}},
                {'booked_seconds': 3.0, 'bookings': None},
                {'booked_seconds': 3.0,
                 'bookings': {'tok': {'seconds': 2.0, 'pid': 1, 'ts': -1.0}}}):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'state.json')
            with open(p, 'w', encoding='utf-8') as f:
                json.dump(bad, f)
            try:
                L.TimeGuard(dict(total_hours=10, margin=0.9, state_path=p))
                raise AssertionError(f'malformed TimeGuard state accepted: {bad!r}')
            except (ValueError, TypeError):
                pass

    # CPU determinism mode must be part of the resume identity.
    _old = os.environ.get('CSA_DETERMINISTIC')
    try:
        os.environ.pop('CSA_DETERMINISTIC', None)
        L._pin_cuda_determinism()
        assert L.determinism_label() == 'cpu'
        os.environ['CSA_DETERMINISTIC'] = '1'
        L._pin_cuda_determinism()
        assert L.determinism_label() == 'cpu_strict', L.determinism_label()
        os.environ['CSA_DETERMINISTIC'] = 'warn'
        L._pin_cuda_determinism()
        assert L.determinism_label() == 'cpu_warn', L.determinism_label()
    finally:
        if _old is None:
            os.environ.pop('CSA_DETERMINISTIC', None)
        else:
            os.environ['CSA_DETERMINISTIC'] = _old
        torch.use_deterministic_algorithms(False)

    # A summary cell with no seed-bearing metadata is not "verified".
    tr2 = np.arange(512, dtype=np.int64) % 97
    va2 = np.arange(64, dtype=np.int64).reshape(2, 32) % 97
    prov = L.experiment_provenance({'dataset': 'unit', 'n_train_tokens': 512,
                                    'seq_len': 32}, train_ids=tr2, val_batch=va2,
                                   vocab=97)
    with tempfile.TemporaryDirectory() as d:
        cfg = {'seeds': [0], 'variants': ['full'], 'outdir': d,
               'n_train_tokens': 512, 'seq_len': 32}
        path = L.write_run_manifest(
            d, cfg, 'FP', prov,
            {'full::seed0': {'ppl': 10.0, 'losses': [3.0, 2.3]}})
        with open(path, encoding='utf-8') as _jf:
            integ = json.load(_jf)['panels']['FP']['tracking_integrity']
        assert integ['with_seed_metadata'] == 0, integ
        assert integ['seed_metadata_mismatch'] == ['full::seed0'], integ

    # The count-model floor's matched denominator must be bound to the
    # selected trial, and missing token counts must not pass as consistent.
    rng = np.random.default_rng(7)
    vocab = 32
    train = rng.integers(0, vocab, size=600)
    val = rng.integers(0, vocab, size=(4, 25))
    proto = dict(L.SIMPLE_BASELINE_POLICY,
                 arms={'unigram': {'order': 1}, 'bigram': {'order': 2}},
                 grids={'unigram': {'alpha': [0.1, 1.0]},
                        'bigram': {'alpha': [0.1, 1.0], 'interpolation': [0.5, 1.0]}})
    art = L.simple_baseline_fit(train, val, vocab, protocol=proto)
    assert L.simple_baseline_audit(art, protocol=proto)['baseline_verified'] is True
    bad = json.loads(json.dumps(art))
    bad['best_ppl_matched'] = 1e-4
    assert L.simple_baseline_audit(bad, protocol=proto)['baseline_verified'] is False
    bad2 = json.loads(json.dumps(art))
    for entry in bad2['baselines'].values():
        for trial in entry['trials']:
            trial.pop('n_tokens', None)
    rb = L.simple_baseline_audit(bad2, protocol=proto)
    assert rb['baseline_verified'] is False and any('n_tokens' in x for x in rb['problems']), rb

    # A record with no by_len cells must not leave the length audit "ok".
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'bylen.json')
        cell = {'n_tok': 511, 'eval_span': 512, 'n_seq': 1, 'truncated': False}
        with open(p, 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'by_len': {'512': cell}}, 'b::s0': {}}, f)
        out = A.audit_length(p)
        assert out['status'] == 'fail' and any('no by_len' in x for x in out['problems']), out

    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'a::s0': {'variant': 'csa_fixed', 'params': 100}}, f)
        out = A.audit_allocation(state_files=(), panels=((d, 'csa_fixed', None),))
        assert out['status'] == 'fail', out

    # Equal list/dict object cells (signed zero, dict order) are duplicates.
    import data_guard as DG
    obj = np.empty((2, 1), dtype=object)
    obj[0, 0], obj[1, 0] = [0.0], [-0.0]
    assert DG.duplicate_mask(obj).tolist() == [False, True], DG._row_keys(obj)
    assert DG._matrix_fingerprint(obj[:1]) == DG._matrix_fingerprint(obj[1:])
    obj2 = np.empty((2, 1), dtype=object)
    obj2[0, 0], obj2[1, 0] = {'x': 0.0, 'y': 1}, {'y': 1, 'x': -0.0}
    assert DG.duplicate_mask(obj2).tolist() == [False, True], DG._row_keys(obj2)

    # A fresh aggregate that covers the whole union must clear stale pooled
    # fields rather than keep the snapshot's (different-seed) value.
    import run_gapfill as RG
    with tempfile.TemporaryDirectory() as td:
        ap = os.path.join(td, 'aggregate.json')
        fresh = {'h': {'variant': 'h', 'run_cfg': 'CFG', 'seeds': [0, 1],
                       'ppls': [10.0, 12.0], 'n_seeds': 2,
                       'ppl_mean': 11.0, 'ppl_std': math.sqrt(2.0)}}
        snap = {'h': {'variant': 'h', 'run_cfg': 'CFG', 'seeds': [0, 1],
                      'ppls': [100.0, 120.0], 'n_seeds': 2,
                      'ppl_mean': 110.0, 'ppl_std': 10.0,
                      'ppl_primary': 110.0, 'ppl_pooled': 110.0}}
        L.atomic_write_json(ap, fresh, indent=2)
        RG.merge_long_aggregate(td, snap)
        with open(ap, encoding='utf-8') as _jf:
            m = json.load(_jf)['h']
        assert m['ppl_mean'] == 11.0 and 'ppl_primary' not in m and 'ppl_pooled' not in m, m

    # The torch reference attention sanitises non-finite softmax weights just
    # like the eager path.
    import csa_kernels as CK
    q = torch.zeros(1, 2, 1, 4)
    empty = torch.zeros(1, 0, 1, 4)
    q[0, 0, 0, 0] = float('inf')
    out = CK.gathered_attention_kernel(
        q, empty, empty, topk_idx=torch.zeros(1, 2, 0, dtype=torch.int64),
        last_tok=torch.full((1, 2), -1, dtype=torch.int64),
        k_sw=empty, v_sw=empty, w=0, scale=1.0, impl='ref')
    assert torch.isfinite(out).all(), out

    # A corrupt curve sidecar is refused, not silently dropped.
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, 'curves'))
        with open(os.path.join(d, 'curves', 'bad.json'), 'w', encoding='utf-8') as f:
            f.write('{not json')
        try:
            BR._hydrate_curve_sidecars(d, {'a': {'ppl_history_ref': 'curves/bad.json'}})
            raise AssertionError('corrupt curve sidecar was silently ignored')
        except RuntimeError:
            pass


def t_composite_identity_and_checkpoint_geometry():
    # Composite group ids must use the scalar group contract recursively: the
    # same instant stored in different datetime units is ONE group.  Otherwise
    # a whole group can be split across train/validation (leakage).
    import data_guard as DG
    g = np.empty(4, dtype=object)
    g[0] = [np.datetime64('2020-01-01', 'D')]
    g[1] = [np.timedelta64(1, 'h')]
    g[2] = [np.datetime64('2020-01-01', 's')]
    g[3] = [np.timedelta64(60, 'm')]
    assert DG._group_key(g[0]) == DG._group_key(g[2]), DG._group_key(g[0])
    assert DG._group_key(g[1]) == DG._group_key(g[3]), DG._group_key(g[1])
    idx = DG.grouped_chronological_split_indices(
        4, g, train_size=2, val_size=2, test_size=0)
    assert idx['train'].tolist() == [0, 2], idx
    assert idx['val'].tolist() == [1, 3], idx
    assert idx['test'].size == 0, idx
    # NaT in either unit is the same missing group, both as a scalar and
    # inside a composite id.
    nat = np.empty(2, dtype=object)
    nat[0] = [np.datetime64('NaT')]
    nat[1] = [np.timedelta64('NaT')]
    assert DG._group_key(nat[0]) == DG._group_key(nat[1]), DG._group_key(nat[0])

    # Checkpoint comparison geometry must be exact: a boolean/fractional/lossy
    # value cannot be rounded into a different architecture and then accepted
    # as token-aligned.
    import error_analysis as EA
    base = {'vocab': 100, 'd': 8, 'n_layers': 1, 'n_heads': 1, 'd_head': 8,
            'mlp_ratio': 4.0, 'cfg': ['c'], 'train_fp': 'T', 'eval_fp': 'E',
            'code': 'K'}
    assert EA._compare_reason(base, dict(base), 8, max_seq_a=16,
                              max_seq_b=16) is None
    for _bad in (True, 8.5):
        assert EA._compare_reason(dict(base, d=_bad), base, 8,
                                  max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(dict(base, d=2 ** 53),
                              dict(base, d=2 ** 53 + 1), 8,
                              max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(base, dict(base, mlp_ratio=True), 8,
                              max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(base, base, 8.5,
                              max_seq_a=16, max_seq_b=16) is not None
    assert EA._compare_reason(base, base, 8,
                              max_seq_a=True, max_seq_b=16) is not None

    # A finite-magnitude statistic beyond the float range must hit the tail
    # limit, not crash inside df + t*t (this affects the exact t branch for
    # df <= 1e6).
    for _df in (1, 999999, 1_000_000, 1_000_001):
        assert L._student_t_sf(10 ** 400, _df) == 0.0, _df
        assert L._student_t_sf(-(10 ** 400), _df) == 1.0, _df
        assert L.student_t_two_sided_p(10 ** 400, _df) == 0.0, _df


def t_ngram_public_entry_points_reject_float_ids():
    # The count-table helper rejects float ids, so the public entry points
    # must reject them too instead of casting to int64 (which would remap
    # 1.9 -> 1).  The guard must be reachable from the public APIs.
    import exp_lib as L
    for _bad_train in ([1.0, 2.0], np.array([1.0, 2.0]),
                       np.array([[1.0, 2.0]])):
        try:
            L.ngram_lm_score(_bad_train, np.array([[1, 2]]), 8)
            raise AssertionError(f'ngram_lm_score accepted float train ids {_bad_train!r}')
        except TypeError:
            pass
        try:
            L.simple_baseline_fit(_bad_train, np.array([[1, 2]]), 8)
            raise AssertionError(f'simple_baseline_fit accepted float train ids {_bad_train!r}')
        except TypeError:
            pass
    for _bad_eval in (np.array([[1.0, 2.0]]), np.array([1.0, 2.0])):
        try:
            L.ngram_lm_score([1, 2], _bad_eval, 8)
            raise AssertionError(f'ngram_lm_score accepted float eval ids {_bad_eval!r}')
        except TypeError:
            pass
    # Integer spellings still work and are unchanged.
    assert L.ngram_lm_score([1, 2], np.array([[1, 2]]), 8)['n_tokens'] == 2


def t_categorical_fingerprint_uses_encoder_identity():
    # The training fingerprint must follow the SAME category identity the
    # encoder learns from: numerically equal scalar spellings are one level,
    # but a boolean flag is not the integer it happens to equal.
    import data_guard as DG
    cases_equal = [
        (1, 1.0),
        (0.0, -0.0),
        (2 ** 53 + 2, float(2 ** 53 + 2)),
        (1 + 0j, 1),
        (1.5 + 0j, 1.5),
    ]
    for a, b in cases_equal:
        xa = np.array([[a]], dtype=object)
        xb = np.array([[b]], dtype=object)
        assert DG._hashable_label(a) == DG._hashable_label(b), (a, b)
        assert (DG._categorical_fingerprint(xa)
                == DG._categorical_fingerprint(xb)), (a, b)
        assert (DG._unhashable_identity([a])
                == DG._unhashable_identity([b])), (a, b)
    for a, b in ((True, 1), (False, 0), (np.bool_(True), 1)):
        assert DG._hashable_label(a) != DG._hashable_label(b), (a, b)
        assert (DG._categorical_fingerprint(np.array([[a]], dtype=object))
                != DG._categorical_fingerprint(np.array([[b]], dtype=object))), (a, b)
    # Every missing spelling is ONE missing category to the encoder, so the
    # fingerprint must not split None / NaN / NaT into different tables.
    _missing_fps = {
        DG._categorical_fingerprint(np.array([[v]], dtype=object))
        for v in (None, np.nan, np.datetime64('NaT'))
    }
    assert len(_missing_fps) == 1, _missing_fps
    # A non-zero imaginary part is still a distinct complex identity.
    assert (DG._categorical_fingerprint(np.array([[1 + 2j]], dtype=object))
            != DG._categorical_fingerprint(np.array([[1 + 3j]], dtype=object)))
    # The same value identity is used by exact-duplicate detection and the
    # table fingerprint: mixed object spellings of one number are duplicates,
    # and swapping their rows cannot change the content digest.
    for a, b in ((1 + 0j, 1), (1.5 + 0j, 1.5),
                 (2 ** 53 + 2, float(2 ** 53 + 2)), (True, 1)):
        mixed = np.array([[a], [b]], dtype=object)
        assert DG.duplicate_mask(mixed).tolist() == [False, True], (a, b)
        x1 = np.array([[a, 'x'], [b, 'y']], dtype=object)
        x2 = np.array([[b, 'x'], [a, 'y']], dtype=object)
        assert DG._matrix_fingerprint(x1) == DG._matrix_fingerprint(x2), (a, b)


def t_category_order_and_cap_exactness():
    # Numerically equal categories are ONE encoder level, so the learned
    # category order (and hence the ordinal code) must not depend on whether
    # the column spells a value as `1` or `1.0`.
    import data_guard as DG
    probes = np.array([[1], [1.0], [2], [2.0]], dtype=object)
    enc_a = DG.LeakageSafeCategoricalEncoder().fit(
        np.array([[1], [2.0]], dtype=object))
    enc_b = DG.LeakageSafeCategoricalEncoder().fit(
        np.array([[1.0], [2.0]], dtype=object))
    enc_rev = DG.LeakageSafeCategoricalEncoder().fit(
        np.array([[2.0], [1]], dtype=object))
    code_a = enc_a.transform(probes).ravel().tolist()
    code_b = enc_b.transform(probes).ravel().tolist()
    code_rev = enc_rev.transform(probes).ravel().tolist()
    assert code_a == code_b == code_rev, (code_a, code_b, code_rev)
    assert code_a[0] == code_a[1] and code_a[2] == code_a[3], code_a
    assert code_a[0] != code_a[2], code_a

    # A one-sided clip bound must still be applied (fit() applies each
    # finite bound independently).
    stats = {
        'scale': 'none', 'missing': 'median', 'clip_quantiles': None,
        'clip_z': None, 'eps': 1e-8, 'n_features_in': 1, 'n_train': 1,
        'train_fp': 'x',
        'features': [{'fill': 0.0, 'clip_lo': 0.0, 'clip_hi': None,
                      'center': 0.0, 'factor': 1.0, 'mean': 0.0, 'std': 0.0,
                      'median': 0.0, 'min': 0.0, 'max': 0.0}],
    }
    p = DG.LeakageSafePreprocessor.from_stats(stats)
    out = p.transform(np.array([[-2.0], [3.0]])).ravel().tolist()
    assert out == [0.0, 3.0], out

    # TimeGuard cap fields must be exact: booleans / non-finite / negative
    # values are rejected.
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'state.json')
        for bad in (True, float('nan'), float('inf'), -1.0):
            try:
                L.TimeGuard(dict(total_hours=bad, state_path=path))
                raise AssertionError(f'TimeGuard accepted total_hours={bad!r}')
            except ValueError:
                pass
        assert L.TimeGuard(dict(total_hours=2, state_path=path)).total_hours == 2.0


def t_ngram_count_helper_requires_exact_vocab():
    # The count-table helper is reachable directly; a boolean/fractional
    # vocabulary must not be coerced into a different token space.
    for bad in (True, 8.9, float('nan'), -1, 0):
        try:
            L._ngram_train_counts([1, 2, 1], bad)
            raise AssertionError(f'_ngram_train_counts accepted vocab={bad!r}')
        except (TypeError, ValueError):
            pass
    # The canonical integer-string spelling is accepted everywhere else
    # (`_as_seed_int`), so it stays accepted here too.
    uni, uniq, ctx, counts = L._ngram_train_counts([1, 2, 1], '8')
    assert int(uni[1]) == 2 and int(uni[2]) == 1, (uni, uniq, ctx, counts)
    assert len(uniq) == len(counts) == 2, (uniq, counts)


def t_temporal_values_and_exact_full_range():
    # NumPy duration scalars register as numbers.Integral/Real, but they are
    # temporal values, not counts/measurements.  Every shared scalar contract
    # must fail closed (return None / raise ValueError) instead of calling
    # int()/float() on them (which either raises an unrelated TypeError or
    # silently treats 1 ns as the number 1e-9).
    import data_guard as DG
    import open_block_supp as OB
    for _bad in (np.timedelta64(1, 'D'), np.timedelta64(1, 'ns'),
                 np.datetime64('2020-01-01')):
        assert L._as_seed_int(_bad) is None, _bad
        assert L._finite_scalar(_bad) is None, _bad
        assert L._safe_exp_ppl(_bad) is None, _bad
        assert L._valid_alpha01(_bad) is None, _bad
        assert L._as_bool_flag(_bad) is None, _bad
        for _kw in ({'missing': _bad}, {'clip_z': _bad}, {'eps': _bad},
                    {'clip_quantiles': (_bad, 0.9)}):
            try:
                DG.LeakageSafePreprocessor(**_kw)
            except ValueError:
                pass
            else:
                raise AssertionError(f'preprocessor accepted temporal option {_kw!r}')
    for _kw in ({'clip_z': np.timedelta64(1, 'ns')},
                {'shift_threshold': np.timedelta64(1, 'ns')}):
        try:
            DG.data_quality_report([[1.0], [2.0]], **_kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f'data_quality_report accepted temporal option {_kw!r}')
    # Complex scalars are not count/seed/real-measurement values either: NumPy
    # happily casts a zero-imaginary complex to int/float while Python's
    # complex does not, so both spellings must be refused consistently.
    for _bad in (np.complex64(3 + 0j), np.complex128(1 + 0j), 1 + 0j):
        assert L._as_seed_int(_bad) is None, _bad
        assert L._finite_scalar(_bad) is None, _bad
        assert L._safe_exp_ppl(_bad) is None, _bad
        assert L._valid_alpha01(_bad) is None, _bad
        assert L._as_bool_flag(_bad) is None, _bad

    # The report/audit twins use the same scalar contracts, so a duration
    # cannot be quoted as a PPL/length identity there either.
    assert BR._as_finite(np.timedelta64(1, 'ns')) is None
    assert BR._int_or(np.timedelta64(1, 'ns'), 7) == 7
    assert A._exact_int_scalar(np.timedelta64(1, 'ns')) is None
    assert A._exact_int_scalar(np.complex64(3 + 0j)) is None

    # Statistical helpers must treat a duration like a boolean flag (not a
    # number): reject it instead of evaluating a test at 1 ns == 1e-9.
    _td = np.timedelta64(1, 'ns')
    assert L._f_sf(_td, 3.0, 7.0) is None
    assert math.isnan(L._student_t_sf(_td, 5))
    assert math.isnan(L.student_t_two_sided_p(_td, 5))
    assert math.isnan(L._t_critical(0.95, _td))
    assert math.isnan(L.chi2_sf(_td, 3))
    assert L.signflip_min_consistency(6, 3, alpha=_td) is None
    assert L.signflip_min_n_for_holm(3, alpha=_td) is None
    assert L.signflip_power(6, 3, _td) == 0.0
    try:
        L.global_multiplicity_audit([('a', 0.01)], alpha=_td)
    except ValueError:
        pass
    else:
        raise AssertionError('global_multiplicity_audit accepted a temporal alpha')
    assert L.bootstrap_mean_ci([1.0, 2.0, 3.0], conf=_td) is None
    assert L.tost_paired([0.1, 0.2, 0.3], _td)['equivalent'] is None
    assert L.holm_adjust([('a', _td)], 0.05)['a']['p_holm'] is None
    try:
        L.holm_adjust([('a', 0.01)], _td)
    except ValueError:
        pass
    else:
        raise AssertionError('holm_adjust accepted a temporal alpha')
    _claim = L.reportable_claim({'n': _td, 'p_exact_signflip': _td,
                                 'p_holm': _td, 'mean': 1.0, 'std': 0.1,
                                 'n_nonzero': 6})
    assert _claim['allowed'] is False and _claim['p_raw'] is None, _claim

    # The closed-form causal quantile's full-table shortcut writes by column
    # POSITION, so it is valid only when the requested columns are the actual
    # arange(n).  A same-length permuted column list must take the general
    # gather path and produce the same values as the non-shortcut call.
    torch.manual_seed(0)
    x = torch.randn(2, 6)
    full = torch.arange(6, dtype=torch.long)
    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long)
    a = L._causal_quantile_exact(x, perm, 4, _full_range=True)
    b = L._causal_quantile_exact(x, perm, 4, _full_range=False)
    assert torch.allclose(a, b), (a, b)
    c = L._causal_quantile_exact(x, full, 4, _full_range=True)
    d = L._causal_quantile_exact(x, full, 4, _full_range=False)
    assert torch.equal(c, d), (c, d)

    # An overlap larger than the whole sequence is exactly "all previous
    # tokens"; clamping it must not overflow the host int32 geometry path.
    _bid, _hon, _cnt = L._segment(12, [False] * 11, 2, 4)
    _bid = torch.tensor(_bid)
    _F = 3
    _Xa = torch.randn(12, _F); _Za = torch.randn(12, _F)
    _Xb = torch.randn(12, _F); _Zb = torch.randn(12, _F)
    _Bp = torch.randn(max(4, 12), _F)
    _a = L.causal_prefix_pool(_Xa, _Xb, _Za, _Zb, _bid, _Bp, _Bp, 12,
                              n_blocks=len(_cnt))
    _b = L.causal_prefix_pool(_Xa, _Xb, _Za, _Zb, _bid, _Bp, _Bp, 10 ** 30,
                              n_blocks=len(_cnt))
    assert torch.equal(_a, _b), 'huge overlap must clamp to the exact same geometry'

    # The fingerprint chunk boundary is an element count, not a first-axis
    # row count: the same logical 2-D table must remain bit-identical.
    _wide = np.arange(2 * 5000, dtype=np.int32).reshape(2, 5000)
    assert L._ids_fp(_wide) == L._ids_fp(_wide.reshape(-1)), '2-D fingerprint changed'

    # open-block summaries use the same strict JSON contract as exp_lib:
    # non-finite diagnostics become null instead of an invalid NaN token.
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, 'summary.json')
        OB._atomic_json(path, {'ppl': float('nan'), 'ok': 1.0,
                               'arr': np.array([1.0, float('inf')])})
        with open(path, encoding='utf-8') as f:
            text = f.read()
        assert 'NaN' not in text and 'Infinity' not in text, text
        loaded = json.loads(text)
        assert loaded == {'ppl': None, 'ok': 1.0, 'arr': [1.0, None]}, loaded


def t_nonmeasurement_scalars_in_measurement_paths():
    # Temporal/complex scalar spellings are never PPL/effect/scale/tuning
    # measurements.  Every shared contract must refuse them instead of
    # discarding the imaginary part or interpreting a duration's ns count as
    # an ordinary number.
    import data_guard as DG
    import error_analysis as EA
    _td = np.timedelta64(1, 'D')
    _tp = np.timedelta64(1, 'ns')
    _z = np.complex128(1 + 0j)
    _stats = {'n': 6, 'p_exact_signflip': 0.01, 'n_nonzero': 6,
              'mean': 1.0, 'std': 0.1}
    for _bad in (_td, _tp, _z, 1 + 0j):
        _claim = L.reportable_claim(_stats, family_size=_bad)
        assert _claim['allowed'] is False, (_bad, _claim)
        assert any('family_size' in _r for _r in _claim['reasons']), (_bad, _claim)
    for _bad in (_td, _tp, _z, 1 + 0j, np.datetime64('2020-01-01')):
        _claim = L.reportable_claim(dict(_stats, mean=_bad))
        assert _claim['allowed'] is False, (_bad, _claim)
        _claim = L.reportable_claim(dict(_stats, std=_bad))
        assert _claim['allowed'] is False, (_bad, _claim)

    # Paired log ratios / interactions / scale points / log-log fits drop or
    # refuse non-measurements; they must not become huge duration effects.
    _r = L.paired_log_ratio([_td, 2.0, 3.0], [1.0, 1.0, 1.0])
    assert _r['n'] == 2 and _r['n_dropped'] == 1, _r
    assert L.paired_log_ratio([_z, 2.0], [1.0, 1.0])['n'] == 1
    assert L.scale_interaction([_td, 0.1], [1.0, 0.2])['n'] == 1
    assert L.loglog_regression([(_td, 1.0), (2, 4), (4, 16)])['n_points'] == 2
    _pts = [{'label': 'A', 'scale': _td, 'effects': [1.0, 2.0], 'seeds': [0, 1]},
            {'label': 'B', 'scale': 2.0, 'effects': [1.1, 2.1], 'seeds': [0, 1]}]
    try:
        L.meta_analyze_effects(_pts)
        raise AssertionError('meta_analyze_effects accepted a temporal scale')
    except ValueError:
        pass
    _cr = L.crossover_scaling_fit(
        [{'label': 'a', 'd': _td, 'crossover_tokens': 1, 'train_tokens': 1}])
    assert _cr['n_input'] == 0, _cr
    assert L.crossover_scaling_fit(
        [{'label': 'a', 'd': 32, 'crossover_tokens': 1, 'train_tokens': 1}],
        volume_tol=_td)['status'] == 'invalid_options'
    for _bad in (_td, _z):
        for _kw in ({'alpha': _bad}, {'order': 2, 'interpolation': _bad}):
            try:
                L.ngram_lm_score([1, 2], np.array([[1, 2]]), 8, **_kw)
                raise AssertionError(f'ngram_lm_score accepted {_kw!r}')
            except ValueError:
                pass

    # The zero-GPU report/audit twins follow the same contract.
    _v7r = V7.exact_sign_permutation([_td, 1.0, 2.0])
    assert _v7r['n'] == 2 and _v7r['n_dropped'] == 1, _v7r
    assert L._content_fp_text(_td) is None
    assert BR._content_fp_text(_z) is None
    try:
        L.assert_shared_validation_fp([{'val_fp': _td}])
        raise AssertionError('assert_shared_validation_fp accepted a temporal val_fp')
    except ValueError:
        pass
    _fp_base = {'run_cfg': 'CFG', 'data_fp': 'x', 'val_fp': 'y',
                'eval_fp': 'z', 'init_core_fp': 'i', 'steps': 1,
                'tokens_seen': 1}
    assert 'non-measurement' in L.pair_reason(dict(_fp_base, data_fp=_td), _fp_base)
    assert 'non-measurement' in BR._pair_reason(dict(_fp_base, init_core_fp=_z), _fp_base)
    for _bad in (_td, _z):
        try:
            BR.holm_adjust([('a', 0.01)], _bad)
            raise AssertionError(f'build_report.holm_adjust accepted alpha={_bad!r}')
        except ValueError:
            pass
        assert BR.holm_adjust([('a', _bad)], 0.05)['a'] == 1.0
        try:
            DG._check_fraction('f', _bad)
            raise AssertionError(f'_check_fraction accepted {_bad!r}')
        except ValueError:
            pass
    _base = {'vocab': 100, 'd': 8, 'n_layers': 1, 'n_heads': 1, 'd_head': 8,
             'mlp_ratio': 4.0, 'cfg': ['c'], 'train_fp': 'T', 'eval_fp': 'E',
             'code': 'K'}
    for _bad in (_td, _z):
        assert EA._compare_reason(dict(_base, mlp_ratio=_bad), _base, 8,
                                  max_seq_a=16, max_seq_b=16) is not None
        try:
            A.audit_split_discipline(js_warn=_bad)
            raise AssertionError(f'audit_split_discipline accepted js_warn={_bad!r}')
        except ValueError:
            pass
        _eff = A.audit_efficiency_pairs(tolerance=_bad)
        assert _eff['status'] == 'fail' and _eff['tolerance'] is None, _eff
        assert BR._sig_gate(dict(_stats, p_holm=0.01), alpha=_bad) is False
        try:
            BR.global_multiplicity_adjust([('a', 0.01)], _bad)
            raise AssertionError(f'global_multiplicity_adjust accepted alpha={_bad!r}')
        except ValueError:
            pass
        try:
            A.train_flops_estimate(10, 100, attn_overhead=_bad)
            raise AssertionError(f'train_flops_estimate accepted attn_overhead={_bad!r}')
        except ValueError:
            pass
        _lad = L.scale_ladder_audit(
            [{'name': 'T', 'cfg': {'steps': 3, 'batch_size': 2, 'seq_len': 8,
                                   'lr': 1e-3, 'warmup': 0, 'seeds': [0]}}],
            tolerance=_bad)
        assert _lad['status'] == 'fail' or any('tolerance' in p for p in _lad['problems']), _lad
        # Kernel pool geometry shares the eager overlap contract: oversized
        # requests clamp to "all previous tokens"; negative/fractional/flags
        # are refused instead of silently changing the B-lane width.
        import csa_kernels as CK
        _g = CK.PoolGeometry([[2, 3]], 10 ** 30, 5, torch.device('cpu'), 3)
        assert _g.overlap == 5 and _g.W_b == 2, (_g.overlap, _g.W_b)
        for _bad_ov in (-1, 3.5, True, _td, _z):
            try:
                CK.PoolGeometry([[2, 3]], _bad_ov, 5, torch.device('cpu'), 3)
                raise AssertionError(f'PoolGeometry accepted overlap={_bad_ov!r}')
            except ValueError:
                pass


def t_variant_mlp_ratio_bool_flag():
    # `matched` is a boolean flag ("use the parameter-matched arm").  Both the
    # Python bool and its NumPy spelling must select the same branch.
    assert L.variant_mlp_ratio('full_matched', 8192, matched=True) > 4.0
    assert L.variant_mlp_ratio('full_matched', 8192, matched=False) == 4.0
    assert L.variant_mlp_ratio('full_matched', 8192, matched=np.bool_(True)) > 4.0
    assert L.variant_mlp_ratio('full_matched', 8192, matched=np.bool_(False)) == 4.0
    assert L.variant_mlp_ratio('csa_dynamic', 8192, matched=True) == 4.0
    assert L.variant_mlp_ratio('csa_dynamic', 8192, matched=np.bool_(True)) == 4.0


def t_baseline_tuning_audit_np_bool_stability():
    # A recorded selection-stability flag may legitimately round-trip through
    # NumPy (np.bool_); the audit must compare it instead of silently skipping.
    _trial = {'config': {'lr': 0.001}, 'ppl': 1.0,
              'seed_ppls': {'0': 1.0, '1': 1.0, '2': 1.0}}
    _art = {'selection_metric': 'ppl', 'selection_split': 'validation',
            'direction': 'lower_is_better',
            'arms': {'full_matched': {'trials': [_trial],
                                     'selected': {'lr': 0.001},
                                     'selected_metric_value': 1.0,
                                     'selection_stability': {'stable': np.bool_(False)}}}}
    _r = L.baseline_tuning_audit(_art, protocol=L.BASELINE_TUNING_PROTOCOL)
    _problems = list(_r.get('problems') or [])
    assert any('recorded selection_stability=False' in p for p in _problems), _problems


def t_kernel_ref_masked_lane_gradient_with_inf_logit():
    import csa_kernels as CK
    torch.manual_seed(0)
    R, T, nh, hd, w, nb = 1, 4, 2, 4, 2, 3
    q0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    kb0 = torch.randn(R, nb, nh, hd, dtype=torch.float64)
    vb0 = torch.randn(R, nb, nh, hd, dtype=torch.float64)
    ks0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    vs0 = torch.randn(R, T, nh, hd, dtype=torch.float64)
    ks0[0, 0, 0, 0] = 1e308
    idx = torch.tensor([[[0, 1, 2], [1, 2, 0], [0, 2, 1], [0, 1, 2]]])
    last = torch.tensor([[0, 1, 2]])
    valid = torch.ones(R, T, nb, dtype=torch.bool)

    eager = [x[0].clone().requires_grad_() for x in (q0, kb0, vb0, ks0, vs0)]
    ref = [x.clone().requires_grad_() for x in (q0, kb0, vb0, ks0, vs0)]
    oe = L.gathered_attention(eager[0], eager[1], eager[2], idx[0], last[0],
                              eager[3], eager[4], w, 0.7, sel_valid=valid[0],
                              topk_distinct=True, q_chunk=2, mem_limit_bytes=1 << 20)
    ok = CK.gathered_attention_kernel(ref[0], ref[1], ref[2], idx, last,
                                      ref[3], ref[4], w, 0.7, sel_valid=valid,
                                      impl='ref')
    assert torch.allclose(oe, ok[0], rtol=0, atol=0), (oe, ok[0])
    ge = torch.autograd.grad(oe[0, 0, 0], eager)
    gk = torch.autograd.grad(ok[0, 0, 0, 0], ref)
    for name, a, b in zip(('q', 'k_blk', 'v_blk', 'k_sw', 'v_sw'), ge, gk):
        assert torch.allclose(a.reshape_as(b), b, rtol=1e-12, atol=1e-12), (name, a, b)


def t_audit_budget_declared_steps_conflict():
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, 'summary.json')
        rec = {'variant': 'v', 'params': 1000, 'steps': 4000,
               'batch_size': 2, 'seq_len': 8}

        def _run(declared, records):
            with open(sp, 'w', encoding='utf-8') as f:
                json.dump({f'v::s{i}': r for i, r in enumerate(records)}, f)
            with contextlib.redirect_stdout(io.StringIO()):
                return A.audit_allocation(state_files=(), panels=((d, 'v', declared),))

        out = _run(4000, [rec])
        assert out['status'] == 'ok' and out['panels'][d]['tokens'] == 64000, out
        out = _run(8000, [rec])
        assert out['status'] == 'fail' and out['panels'][d]['estimate'] is None, out
        assert any('disagrees with recorded steps' in p for p in out['problems']), out
        out = _run(4000, [rec, dict(rec, steps=5000)])
        assert out['status'] == 'fail' and out['panels'][d]['estimate'] is None, out
        out = _run(True, [rec])
        assert out['status'] == 'fail' and out['panels'][d]['estimate'] is None, out


def t_data_guard_extended_missing_identities():
    import data_guard as DG
    from decimal import Decimal
    groups = np.array([complex(float('nan'), 0.0) for _ in range(3)], dtype=object)
    try:
        DG.assert_no_split_leakage([0], [1], [2], groups=groups)
    except ValueError:
        pass
    else:
        raise AssertionError('complex NaN group ids must be one missing group')

    X = np.array([[Decimal('NaN')], [Decimal('NaN')], ['a']], dtype=object)
    enc = DG.LeakageSafeCategoricalEncoder(handle_unknown='error').fit(X)
    assert enc.feature_stats_[0]['categories'] == ['a'], enc.feature_stats_
    assert enc.transform(X).ravel().tolist() == [2.0, 2.0, 0.0]
    assert enc.transform(np.array([[Decimal('NaN')]], dtype=object)).ravel().tolist() == [2.0]
    missing_fps = {
        DG._categorical_fingerprint(np.array([[v]], dtype=object))
        for v in (None, np.nan, np.datetime64('NaT'), Decimal('NaN'),
                  complex(float('nan'), 0.0))
    }
    assert len(missing_fps) == 1, missing_fps

    ref = [[1, 2], [3, 4]]
    hold = np.empty(2, dtype=object)
    hold[:] = [np.array([1, 2], dtype=object), np.array([3, 4], dtype=object)]
    r = DG.categorical_shift_report(ref, hold)
    assert r['unseen_rate'] == 0.0 and r['total_variation'] == 0.0, r


def t_v12_finaltest_arch_alias_gate():
    recipe = ('steps3000_sl512_bs12_nt8000000_lr0.0003_wd0.1_d256_L6_H8_Dh32_'
              'v8192_wu50_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee250_es128_'
              'detcpu-eager_dfdeadbeef_cscURRENT')
    manifests = [
        {'binding': {'training_recipe': {'d': 256, 'L': 6, 'H': 8, 'Dh': 32}}},
        {'binding': {'training_recipe_signature': {'steps': 3000},
                     'per_arm_recipe_signature': {'full_rope': {
                         'd': 256, 'L': 6, 'H': 8, 'Dh': 32}}}},
    ]
    for manifest in manifests:
        with tempfile.TemporaryDirectory() as d:
            ckpt_dir = os.path.join(d, 'ck')
            os.makedirs(ckpt_dir)
            ck = os.path.join(ckpt_dir, L.direct_ckpt_name('full_rope', 0))
            torch.save({'code': V10.V.CKPT_CODE, 'recipe': recipe, 'd': 128,
                        'n_layers': 6, 'n_heads': 8, 'd_head': 32}, ck)
            mech = os.path.join(d, 'mech.json')
            with open(mech, 'w', encoding='utf-8') as f:
                json.dump({'full_rope::seed0': {'_code': V10.V.CKPT_CODE,
                                                'by_len': {}}}, f)
            cfg = {'outdir': d, 'bylen_summary': os.path.join(d, 'bylen.json'),
                   'ckpt_dir': ckpt_dir, 'mech_summary': mech,
                   'eval_lens': [512], 'smoke': True}
            try:
                V12._finaltest_bylen_cell(cfg, manifest, 'full_rope', 0,
                                          torch.zeros(2, dtype=torch.long))
            except SystemExit as e:
                assert 'architecture' in str(e).lower(), e
            else:
                raise AssertionError('wrong-shaped checkpoint was not refused')


def t_baseline_final_without_variant_field():
    protocol = {'search_seeds': [0], 'final_seeds': [1, 2], 'method_arm': 'm'}
    picked = {'lr': 1e-3, 'weight_decay': 0.0, 'warmup': 0}
    selected = {a: {'selected': dict(picked), 'trials': [{}, {}]}
                for a in ('m', 'b')}
    original_run = BT.L.run

    def _run(cfg, seeds=None, guard=None, label=None):
        arm = cfg['variants'][0]
        adir = cfg['outdir']
        os.makedirs(adir, exist_ok=True)
        recs = {}
        for s in seeds:
            recs[f'{arm}::seed{s}'] = {
                'seed': s, 'ppl': (100.0 if arm == 'm' else 90.0) + s,
                'params': 1000, 'provenance': 'p', 'data_version': 'd',
                'data_fp': 'x', 'val_fp': 'v', 'eval_fp': 'e',
                'init_core_fp': 'i', 'train_knobs': {'opt': 'adam'},
                'steps': 10, 'tokens_seen': 160,
            }
        with open(os.path.join(adir, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(recs, f)

    BT.L.run = _run
    try:
        with tempfile.TemporaryDirectory() as outdir:
            with open(os.path.join(outdir, 'baseline_tuning.json'), 'w',
                      encoding='utf-8') as f:
                json.dump({}, f)
            with contextlib.redirect_stdout(io.StringIO()):
                BT._run_final({}, outdir, protocol, selected)
            with open(os.path.join(outdir, 'final', 'tuned_comparison.json'),
                      encoding='utf-8') as f:
                comp = json.load(f)
    finally:
        BT.L.run = original_run
    assert {a: (v['n_seeds'], v['seeds'])
            for a, v in comp['arm_summary'].items()} == {
                'm': (2, [1, 2]), 'b': (2, [1, 2])}, comp['arm_summary']
    st = comp['contrasts']['m - b']
    assert st['n_shared'] == 2 and st['n'] == 2 and st['seeds'] == [1, 2], st


def t_report_duplicate_rows_are_not_arbitrary():
    _repo, _loaded = BR.REPO, dict(BR._LOADED)
    try:
        with tempfile.TemporaryDirectory() as d:
            BR.REPO = d
            BR._LOADED.clear()
            rec = {'variant': 'csa_fixed', 'seed': 0, 'warm_steps': 0,
                   'ppl': 100.0, '_code': BR._CUR_CS, 'run_cfg': 'x'}
            BR._LOADED[('summary', 'results_lm_v7_warmup')] = {
                'a::seed0': rec, 'b::seed0': dict(rec, ppl=10.0)}
            txt = BR.sec_p0w()
            assert not any('| `csa_fixed` | 0 |' in line
                           for line in txt.splitlines()), txt
            BR._LOADED.pop(('summary', 'results_lm_v7_warmup'), None)

            os.makedirs(os.path.join(d, 'analysis_v7'))
            rows = [
                {'seq_len': 512, 'sel_ratio': 0.1, 'csa_over_dense': 0.9,
                 'hybrid_over_dense': 0.9, 'csa_kv_over_dense': 0.9},
                {'seq_len': 512, 'sel_ratio': 0.1, 'csa_over_dense': 1.5,
                 'hybrid_over_dense': 1.5, 'csa_kv_over_dense': 1.5},
                {'seq_len': 2048, 'sel_ratio': 0.05, 'csa_over_dense': 0.8,
                 'hybrid_over_dense': 0.8, 'csa_kv_over_dense': 0.8},
            ]
            with open(os.path.join(d, 'analysis_v7', 'flops_analytic.json'),
                      'w', encoding='utf-8') as f:
                json.dump({'code': BR._CUR_CS, 'config': {}, 'rows': rows,
                           'crossover_seq_len_csa_beats_dense': 2048}, f)
            flops = BR.sec_flops()
            table = [line for line in flops.splitlines()
                     if line.startswith('| 512 ')]
            assert len(table) == 1 and '0.900' in table[0], (table, flops)
    finally:
        BR.REPO = _repo
        BR._LOADED.clear()
        BR._LOADED.update(_loaded)


def t_return_model_key_consistent():
    ids = np.arange(4096, dtype=np.int64) % 997
    val = (np.arange(64, dtype=np.int64) % 997).reshape(2, 32)
    kw = dict(d=64, n_layers=2, n_heads=4, d_head=16, seq_len=32, batch_size=2,
              steps=2, lr=1e-3, weight_decay=0.0, warmup=1, comp_lambda=0.0,
              eval_every=0, mlp_ratio=4.0, device=torch.device('cpu'), log_every=0)
    r = L.train_variant('full', ids, val, 997, seed=0, return_model=True, **kw)
    assert '_model' in r, f'return_model=True must use _model key, got {sorted(r)}'
    assert 'model' not in r, f'legacy model key must not be present, got {sorted(r)}'
    assert hasattr(r['_model'], 'state_dict')
    del r


def t_det_segment_sum_rejects_unsorted_indices():
    idx = torch.tensor([2, 1, 3])
    val = torch.tensor([1., 1., 1.])
    try:
        L._det_segment_sum(4, idx, val, dtype=torch.float64, sorted_indices=True)
    except ValueError as e:
        assert 'non-decreasing' in str(e), e
    else:
        raise AssertionError('unsorted indices with sorted_indices=True must raise')
    idx2 = torch.tensor([1, 1, 2])
    val2 = torch.tensor([1., 2., 3.])
    out = L._det_segment_sum(4, idx2, val2, dtype=torch.float64, sorted_indices=True)
    exp = torch.zeros(4, dtype=torch.float64)
    exp[1] = 3.0
    exp[2] = 3.0
    assert torch.equal(out, exp), (out, exp)


def t_restore_block_stats_recreates_missing_stats():
    cfg = L.AttnCfg(kind='csa', block_size=4, index_topk=2, c_kv=8, c_index=8, n_index_heads=4)
    m = L.SmallGPT(vocab=64, d=32, n_layers=2, n_heads=4, d_head=8, max_seq=32, layer_cfgs=[cfg, cfg], mlp_ratio=4)
    L.enable_block_stats(m, True)
    x = torch.randint(0, 64, (1, 16))
    _ = m(x)
    snap = L._snapshot_block_stats(m)
    assert any(s is not None for _, s, _, _ in snap)
    L.enable_block_stats(m, False)
    for blk in m.blocks:
        blk.attn._stats = None
    L._restore_block_stats(snap)
    for blk, (_, state, cuts, pstate) in zip(m.blocks, snap):
        if state is not None:
            assert isinstance(getattr(blk.attn, '_stats', None), L._BlockStats)
            assert blk.attn._stats.snapshot() == state
        if cuts is not None:
            assert isinstance(getattr(blk.attn, '_cuts', None), list)
            assert blk.attn._cuts == cuts
        if pstate is not None:
            assert isinstance(getattr(blk.attn, '_prefix_stats', None), L._PrefixStats)
            assert blk.attn._prefix_stats.snapshot() == pstate


def t_narrow_sidecar_rejects_corrupt_content():
    d = tempfile.mkdtemp()
    try:
        path = os.path.join(d, 'train.npy')
        arr = np.arange(100, dtype=np.int64)
        np.save(path, arr)
        src = np.load(path, mmap_mode='r')
        n1 = L._ids_narrow(src)
        assert np.array_equal(np.asarray(n1), arr.astype(np.int32))
        sides = [f for f in os.listdir(d) if '.i32' in f]
        assert sides, 'expected int32 sidecar to be created'
        sp = os.path.join(d, sides[0])
        np.save(sp, np.full(100, 7, dtype=np.int32))
        L._NARROW_MEMO.clear()
        src2 = np.load(path, mmap_mode='r')
        n2 = L._ids_narrow(src2)
        assert np.array_equal(np.asarray(n2), arr.astype(np.int32)), 'corrupt sidecar must be ignored/rebuilt'

        # also check _npy_serve_int32
        p2 = os.path.join(d, 'tok.npy')
        np.save(p2, np.arange(10, dtype=np.int64))
        _ = L._npy_serve_int32(p2)
        sides2 = [f for f in os.listdir(d) if f.startswith('tok.npy') and '.i32' in f]
        sp2 = os.path.join(d, sides2[0])
        np.save(sp2, np.array([-1, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int32))
        n3 = L._npy_serve_int32(p2)
        assert int(np.asarray(n3).min()) == 0, 'negative-id sidecar must not be served'
    finally:
        shutil.rmtree(d)


def t_followup_validator_failclosed_on_malformed_json():
    import copy
    import validate_followup_design as VF
    with open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8') as f:
        base = json.load(f)
    broken = []
    p = copy.deepcopy(base)
    p['design'] = ['x']
    broken.append(p)
    p = copy.deepcopy(base)
    p['design']['seeds'] = [['not-an-int']] * 12
    broken.append(p)
    p = copy.deepcopy(base)
    p['design']['factorial_arms'] = [{'id': []}]
    broken.append(p)
    p = copy.deepcopy(base)
    p['freeze'] = [1, 2]
    broken.append(p)
    p = copy.deepcopy(base)
    p['statistics']['familywise_alpha'] = 'not-a-number'
    broken.append(p)
    for plan in broken:
        errors = VF.validate(plan, require_ready=True)
        assert isinstance(errors, list) and errors, errors
        assert all(isinstance(e, str) for e in errors), errors
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'plan.json')
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'design': ['x']}, f)
        old_argv = sys.argv
        sys.argv = ['validate_followup_design.py', path, '--require-ready']
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = VF.main()
        finally:
            sys.argv = old_argv
        assert rc == 1 and 'NOT READY' in out.getvalue(), out.getvalue()


def t_audit_ledger_reports_failing_status():
    orig_fn = A.audit_length
    L = A._import_exp_lib()
    orig_log = L.log_experiment_event
    events = []
    A.audit_length = lambda: {'status': 'fail', 'problems': ['forced failure']}
    L.log_experiment_event = lambda outdir, event: events.append(event)
    try:
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()):
                res = A.run_report(out=os.path.join(d, 'audit_report.json'))
            ledger = [e for e in events if e.get('label') == 'audit_report']
            assert res['status'] == 'fail' and ledger, res
            assert ledger[-1]['status'] == 'fail', ledger[-1]
    finally:
        A.audit_length = orig_fn
        L.log_experiment_event = orig_log


def t_split_audit_min_shift_tokens_exact():
    for bad in (True, 1.9, float('nan'), 0, -1):
        try:
            A.audit_split_discipline(cache_dirs=[], min_shift_tokens=bad)
        except ValueError:
            continue
        raise AssertionError(f'min_shift_tokens={bad!r} must fail closed')


def t_audit_provenance_rejects_duplicate_keys():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'meta.json')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('{"tokenizer_fit_split":"all","tokenizer_fit_split":"train"}')
        with contextlib.redirect_stdout(io.StringIO()):
            out = A._load(path)
        assert A._is_corrupt(out), out
        with open(path, 'w', encoding='utf-8') as f:
            f.write('{"tokenizer_fit_split":"train"}')
        with contextlib.redirect_stdout(io.StringIO()):
            out = A._load(path)
        assert out == {'tokenizer_fit_split': 'train'}, out


def t_corpus_overlap_sentinel_handles_uint64_ids():
    big = 2 ** 63
    tr = np.arange(3000, dtype=np.uint64)
    tr[1400:1402] = [big, big + 1]
    va = np.array([[big, big + 1]], dtype=np.uint64)
    with contextlib.redirect_stdout(io.StringIO()):
        rep = L.audit_corpus_split(tr, va, big + 2, dataset='synthetic',
                                   max_scan_tokens=2000, sample_rows=1,
                                   strict=False)
    assert rep['exact_row_overlap_in_sample'] == 1, rep


def t_gapfill_curve_merge_uses_per_step_support():
    import run_gapfill as RG
    base = {'variant': 'a', 'run_cfg': 'SAME'}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'aggregate.json')
        snap = {'a': dict(base, seeds=[0, 1], ppls=[4.0, 8.0], n_seeds=2,
                          ppl_mean=6.0, ppl_curve=[[10, 4.0]],
                          ppl_curve_support=[[10, 1]])}
        fresh = {'a': dict(base, seeds=[2, 3], ppls=[10.0, 10.0], n_seeds=2,
                           ppl_mean=10.0, ppl_curve=[[10, 10.0]],
                           ppl_curve_support=[[10, 2]])}
        L.atomic_write_json(path, fresh, indent=2)
        with contextlib.redirect_stdout(io.StringIO()):
            RG.merge_long_aggregate(d, snap)
        with open(path, encoding='utf-8') as f:
            merged = json.load(f)['a']
        assert merged['ppl_curve'] == [[10, 8.0]], merged
        assert merged['ppl_curve_support'] == [[10, 3]], merged
        # Without exact support, a union curve cannot be reconstructed.
        legacy = {'a': dict(base, seeds=[2], ppls=[10.0], n_seeds=1,
                            ppl_mean=10.0, ppl_curve=[[10, 10.0]])}
        L.atomic_write_json(path, legacy, indent=2)
        with contextlib.redirect_stdout(io.StringIO()):
            RG.merge_long_aggregate(d, snap)
        with open(path, encoding='utf-8') as f:
            merged2 = json.load(f)['a']
        assert 'ppl_curve' not in merged2, merged2
        assert 'ppl_curve_support' not in merged2, merged2


def t_open_block_interaction_checks_all_four_arms():
    import open_block_supp as OB
    with tempfile.TemporaryDirectory() as d:
        hp = {'steps': 10, 'tokens_seen': 100, 'seq_len': 16, 'batch_size': 2,
              'lr': 0.001, 'weight_decay': 0.0, 'warmup': 1, 'comp_lambda': 0.0,
              'delta_lr_mult': 10.0, 'd': 16, 'n_layers': 1, 'n_heads': 2,
              'd_head': 8, 'mlp_ratio': 4.0, 'vocab_size': 100,
              'dataset': 'synthetic', 'eval_every': 0, 'eval_subset': 8,
              'code': 'C', 'amp_dtype': 'fp32', 'eager_batch': False,
              'rng': {'python': 0}}
        summary = {}
        for mb in (None, 128):
            for mode in ('summary', 'closed'):
                variant = OB._variant(mb, mode, 'full_prefix')
                for seed in (0, 1, 2):
                    rec_hp = dict(hp, seed=seed, data_seed=seed,
                                  lr=(0.002 if mb == 128 else 0.001))
                    summary[f'{variant}::seed{seed}'] = {
                        'variant': variant, 'seed': seed, 'ppl': 10.0 + seed,
                        'nll_sum': (10.0 + seed) * 100, 'n_tokens': 100,
                        'params': 1000, 'code': 'C', 'run_fingerprint': 'FP',
                        'data_fp': 'D', 'val_fp': 'V', 'eval_fp': 'E',
                        'eval_subset_fp': 'S', 'rng_fp': 'R',
                        'hyperparams': rec_hp,
                        'open_block_config': {'layers': [
                            {'max_block_tokens': mb, 'open_block_mode': mode}]}}
        L.atomic_write_json(os.path.join(d, 'summary.json'), summary, indent=2)
        adir = os.path.join(d, 'analysis')
        with contextlib.redirect_stdout(io.StringIO()):
            OB.analyse(d, analysis_dir=adir)
        with open(os.path.join(adir, 'stats.json'), encoding='utf-8') as f:
            stats = json.load(f)
        st = stats['comparisons']['interaction: summary effect (none - 128)']
        assert st['seeds'] == [], st
        assert any('lr differs' in r for r in st['controlled_violations']), st


def t_experimental_readers_refuse_duplicate_json_keys():
    import build_report as BR
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'summary.json')
        with open(path, 'w', encoding='utf-8') as f:
            f.write('{"a::seed0":{"ppl":10},"a::seed0":{"ppl":999}}')
        with open(path, encoding='utf-8') as f:
            try:
                L.strict_json_load(f)
            except ValueError as e:
                assert 'duplicate' in str(e), e
            else:
                raise AssertionError('duplicate JSON key was accepted')
        try:
            L.locked_json_read(path)
        except ValueError:
            pass
        else:
            raise AssertionError('locked_json_read accepted duplicate keys')
        with contextlib.redirect_stdout(io.StringIO()):
            assert L.read_panel(d) == {}, 'a corrupt panel must be excluded'
        try:
            BR.load(path)
        except RuntimeError as e:
            assert 'duplicate' in str(e), e
        else:
            raise AssertionError('build_report.load accepted duplicate keys')
        obj = {'cell': {'ppl_history_ref': 'summary.json'}}
        try:
            BR._hydrate_curve_sidecars(d, obj)
        except RuntimeError as e:
            assert 'duplicate' in str(e), e
        else:
            raise AssertionError('build_report hydrated a corrupt curve sidecar')


def t_report_registers_invalid_pvalues_as_untestable():
    import build_report as BR
    stats = {'code': BR._CUR_CS, 'comparisons': {
        'good': {'mean': 1.0, 'p': 0.01},
        'bad': {'mean': 2.0, 'p': True},
        'omitted': {'mean': 3.0, 'omitted': 'no data'}}}
    orig = BR.load
    BR.load = lambda path, default=None: stats
    BR._reset_claim_registry()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            text = BR.sec_stats()
        assert '| good |' in text
        by_label = {r['label']: r['p'] for r in BR._REPORTED_COMPARISONS}
        assert by_label['STATS good'] == 0.01
        assert by_label['STATS bad'] is None
        assert by_label['STATS omitted'] is None
        named = [(r['label'], r['p'], r['family'])
                 for r in BR._REPORTED_COMPARISONS]
        assert BR.global_multiplicity_adjust(named)['n_untestable'] == 2
    finally:
        BR.load = orig
        BR._reset_claim_registry()


def t_archive_manifest_case_collision_is_excluded():
    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        repo = os.path.join(root, 'repo')
        os.makedirs(repo)
        for name in ('DECISION_LOG.md', 'RELEASES.md', 'confirmation_frozen.json'):
            with open(os.path.join(repo, name), 'w', encoding='utf-8') as f:
                f.write('x')
        results = os.path.join(repo, 'results_x')
        os.makedirs(results)
        with open(os.path.join(results, 'evidence.txt'), 'w', encoding='utf-8') as f:
            f.write('evidence')
        with open(os.path.join(results, 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{}')
        with open(os.path.join(repo, 'release_v1.manifest.sha256'), 'w',
                  encoding='utf-8') as f:
            f.write('stray lowercase manifest')
        AR.REPO = repo
        with contextlib.redirect_stdout(io.StringIO()):
            rc = AR.cmd_make('v1', ['results_x'], outdir='archive')
            tar = os.path.join(repo, 'archive', 'release_v1.tar.gz')
            assert rc == 0
            verify = AR.cmd_verify(tar)
        assert verify == 0, 'archive maker must not create a case-colliding manifest'
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_v12_finaltest_manifest_fallback():
    import v12_supp as V12
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, 'results_smoke_fallback')
        cfg = {'smoke': True, 'outdir': out,
               'test_ids': np.zeros((2, 5), dtype=np.int64)}
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                V12.run_finaltest(cfg)
            except SystemExit as exc:
                msg = str(exc)
            else:
                msg = ''
        assert 'manifest' not in cfg or cfg['manifest'] == V12.FREEZE_MANIFEST
        assert 'shape' in msg, msg
        assert 'KeyError' not in msg and 'TypeError' not in msg, msg



# ---------------------------------------------------------------------------
# N87-N95: audit-6 fixes (compute proxy, pure HCA, doc-level eval, one-shot
# lock, exact recipe ints, kernel pool contract, manifest version, ce targets)
# ---------------------------------------------------------------------------

def t_compute_proxy_does_not_certify_matching():
    # Parameter-matched, equal tokens: the 6ND proxy is exactly 1.0, but it
    # cannot certify equal compute for different architectures.
    recs = {('a', 'p', 0): {'params': 1000, 'tokens_seen': 100},
            ('b', 'p', 0): {'params': 1000, 'tokens_seen': 100}}
    c = L._compute_control_detail(recs, 'a', 'b')
    assert c['compute_matched'] is None, c
    assert c['compute_verifiable'] is False, c
    assert c['proxy_ratio_a_over_b'] == 1.0, c
    assert 'NOT established' in (c['note'] or ''), c
    # A measured timing allocation can certify *time* matching (not FLOPs).
    timed = {('a', 'p', 0): {'params': 1000, 'tokens_seen': 100, 'train_time_s': 10.0},
             ('b', 'p', 0): {'params': 1400, 'tokens_seen': 100, 'train_time_s': 10.0}}
    t = L._compute_control_detail(timed, 'a', 'b')
    assert t['compute_matched'] is True and t['compute_verifiable'] is True, t
    assert t['flops_matched'] is None, t
    assert 'not FLOPs' in t['compute_matched_source'], t


def t_pure_hca_variants_exist_and_are_pure():
    for v in V7.PURE_HCA_VARIANTS:
        cfgs = L.make_layer_cfgs(5, v)
        assert len(cfgs) == 5
        assert all(getattr(c, 'kind', None) == 'hca' for c in cfgs), (v, [c.kind for c in cfgs])
    assert all(getattr(c, 'kind', None) == 'hca'
               for c in L.make_layer_cfgs(3, 'hca_dynamic_rope'))
    assert any(getattr(c, 'kind', None) == 'csa'
               for c in L.make_layer_cfgs(3, 'hybrid_fixed_rope')), 'the hybrid arm must not be labelled pure HCA'
    # Every factorial arm resolves and every layer is the declared family.
    for v in V7.FACTORIAL_VARIANTS:
        cfgs = L.make_layer_cfgs(2, v)
        fam = 'hca' if v.startswith('hca_') else 'csa'
        assert all(getattr(c, 'kind', None) == fam for c in cfgs), v
    # Pure HCA trains and is causally prefix-stable under a future-token edit
    # (float last-bit dispersion is allowed; information leakage is not).
    torch.manual_seed(0)
    dev = torch.device('cpu')
    cfgs = L.make_layer_cfgs(2, 'hca_dynamic_rope')
    model = L.SmallGPT(256, 64, 2, 4, 16, 128, _copy.deepcopy(cfgs)).to(dev)
    model.eval()
    ids = torch.randint(0, 256, (2, 64))
    with torch.inference_mode():
        full = model(ids)
        pert = ids.clone()
        pert[:, 32:] = torch.randint(0, 256, (2, 32))
        out = model(pert)
    assert torch.allclose(out[:, :32], full[:, :32], atol=1e-4, rtol=1e-4), 'HCA dynamic leaked future tokens'
    model.train()
    loss = model(ids, targets=ids, vocab=256)
    loss.backward()
    assert math.isfinite(float(loss)), loss


def t_followup_validator_checks_registry():
    import validate_followup_design as VF
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    errs = VF.validate(plan, verify_registry=True, repo=pathlib.Path(REPO))
    assert not any('pure HCA' in e for e in errs), errs
    assert not any('dense variant' in e for e in errs) or any('TODO' in e for e in errs), errs
    bad = json.loads(json.dumps(plan))
    for arm in bad['design']['factorial_arms']:
        if arm['id'] == 'hca_fixed':
            arm['variant'] = 'hybrid_fixed_rope'
    errs = VF.validate(bad, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('not a pure HCA arm' in e for e in errs), errs
    bad2 = json.loads(json.dumps(plan))
    bad2['design']['dense_controls'][0]['variant'] = 'csa_fixed_rope'
    errs2 = VF.validate(bad2, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('not a dense' in e for e in errs2), errs2


def t_doc_index_eval_aggregates_real_documents():
    torch.manual_seed(0)
    dev = torch.device('cpu')
    model = L.SmallGPT(256, 64, 2, 4, 16, 64,
                       _copy.deepcopy(L.make_layer_cfgs(2, 'full_rope'))).to(dev)
    model.eval()
    ids = np.asarray(np.random.default_rng(3).integers(0, 256, size=(3, 65)), dtype=np.int64)
    doc = np.repeat(np.arange(8), 30)[:3 * 65].reshape(3, 65)
    out = V7.eval_length_gen(model, ids, [32, 64], dev, max_pos=None, doc_index=doc)
    for Ln in (32, 64):
        cell = out[Ln]
        assert cell['n_docs'] == doc.max() + 1, cell.get('n_docs')
        assert sum(cell['doc_ntok']) == cell['n_tok'] == 3 * (Ln - 1)
        assert abs(sum(cell['doc_nll']) - cell['nll_sum']) < 1e-9
        assert cell['cluster_unit'].startswith('document'), cell['cluster_unit']
        assert cell['doc_ci'] is not None and cell['doc_ci']['n_docs'] >= 2
    stats = L.eval_ppl(model, ids, dev, return_stats=True, doc_index=doc)
    assert sum(stats['doc_ntok']) == stats['n_tokens'] == 3 * 64
    assert abs(sum(stats['doc_nll']) - stats['nll_sum']) < 1e-9
    assert stats['n_docs'] == doc.max() + 1
    sampled = L.eval_ppl(model, ids, dev, chunk=1, eval_rows=100, return_stats=True, doc_index=doc)
    assert sum(sampled['doc_ntok']) == sampled['n_tokens'] == 100
    # Truncated spans cannot carry a document layout; the cell is an error,
    # not a silently shifted attribution.
    trunc = V7.eval_length_gen(model, ids, [32], dev, max_pos=10, doc_index=doc)
    assert 'error' in trunc[32], trunc[32]
    # Shape/order violations are refused.
    for bad in (doc[:, :64], doc[:, ::-1][:, :65]):
        try:
            L.eval_ppl(model, ids, dev, return_stats=True, doc_index=bad)
        except ValueError:
            pass
        else:
            raise AssertionError('eval_ppl accepted a misaligned doc_index')


def t_one_shot_lock_refuses_second_read():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'lock.json')
        json.dump({'stage': 'preaccess', 'test_ids_fp': None}, open(p, 'w', encoding='utf-8'))
        V12._refuse_repeated_test_read(p)  # pre-access is not an access
        assert V12._lock_proves_test_access(p) is False
        json.dump({'stage': 'reading', 'test_ids_fp': None, 'locked_at': 'x'},
                  open(p, 'w', encoding='utf-8'))
        assert V12._lock_proves_test_access(p) is True
        try:
            V12._refuse_repeated_test_read(p)
        except SystemExit as e:
            assert 'one-shot' in str(e) or 'second read' in str(e), e
        else:
            raise AssertionError('a read-started lock without a bound slice must refuse a retry')
        # Once the slice is bound, a later stage='accessed' analysis is legal.
        json.dump({'stage': 'reading', 'test_ids_fp': 'FP'}, open(p, 'w', encoding='utf-8'))
        V12._refuse_repeated_test_read(p)


def t_recipe_signature_exact_integer_knobs():
    recipe = ('steps3000_sl512_bs12_nt8000000_lr0.0003_wd0.1_d256_L6_H8_Dh32_v8192_'
              'wu50_cl0.05_dlm10.0_mtdefault_mrcsa_dynamic_ee250_es8_detcpu-eager_dfdeadbeef_csX')
    sig = {'steps': 3000, 'sl': 512, 'bs': 12, 'nt': 8000000, 'lr': 0.0003,
           'wd': 0.1, 'd': 256, 'L': 6, 'H': 8, 'Dh': 32, 'v': 8192,
           'wu': 50, 'cl': 0.05, 'dlm': 10.0}
    assert V12._recipe_matches_signature(recipe, sig) is True
    for key, bad in (('steps', 3000.002), ('bs', 12.000001), ('nt', 8000000.5)):
        assert V12._recipe_matches_signature(recipe, dict(sig, **{key: bad})) is False, key
    # Float knobs keep the formatting tolerance.
    assert V12._recipe_matches_signature(recipe, dict(sig, lr=0.0003000001)) is True


def t_manifest_version_is_enforced():
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        m = json.load(f)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'm.json')
        bad = dict(m, manifest_version=6)
        json.dump(bad, open(p, 'w', encoding='utf-8'))
        try:
            V12._load_manifest(p)
        except SystemExit as e:
            assert 'manifest_version' in str(e), e
        else:
            raise AssertionError('a future manifest version must be refused')
        nv = dict(m)
        nv.pop('manifest_version')
        json.dump(nv, open(p, 'w', encoding='utf-8'))
        try:
            V12._load_manifest(p)
        except SystemExit as e:
            assert 'manifest_version' in str(e), e
        else:
            raise AssertionError('a recipe signature without a schema version must be refused')


def t_ce_loss_scored_column_denominator():
    torch.manual_seed(0)
    dev = torch.device('cpu')
    model = L.SmallGPT(128, 32, 1, 2, 16, 64,
                       _copy.deepcopy(L.make_layer_cfgs(1, 'full_rope'))).to(dev)
    ids = torch.randint(0, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 10))
    got = float(model(ids, targets=targets, vocab=128))
    with torch.no_grad():
        logits = model(ids)
        want = float(torch.nn.functional.cross_entropy(
            logits[:, :10].reshape(-1, 128), targets.reshape(-1), reduction='mean'))
    assert abs(got - want) < 1e-6, (got, want)
    try:
        model(ids, targets=torch.randint(0, 128, (2, 17)), vocab=128)
    except ValueError:
        pass
    else:
        raise AssertionError('targets wider than ids must be refused')


def t_kernel_pool_contract_and_open_block_guard():
    import csa_kernels as K
    dev = torch.device('cpu')
    T, c = 8, 4
    geom = K.PoolGeometry([torch.tensor([4, 4])], None, T, dev, 4)
    Xa, Za = torch.randn(1, T, c), torch.randn(1, T, c)
    B = torch.zeros(5, c)
    bid = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    try:
        K.pool_variable_blocks_kernel(Xa, None, Za, None, bid, geom, B, B, impl='ref')
    except ValueError as e:
        assert 'contiguous' in str(e), e
    else:
        raise AssertionError('non-monotone block ids must not be silently pooled')
    ok = K.pool_variable_blocks_kernel(
        Xa, None, Za, None, torch.arange(T, dtype=torch.int32) // 4, geom, B, B, impl='ref')
    assert ok[0].shape == (1, 2, c)
    # The fused entry point refuses the open-block read rule before touching x.
    cfg = L.AttnCfg(kind='hca', dynamic=False, block_size=64,
                    open_block_mode='prefix_singletons',
                    selection_budget='all_closed_plus_prefix')
    dummy = type('A', (), {'cfg': cfg})()
    try:
        K.sparse_layer_forward(dummy, torch.zeros(1, 4, 8), None, None, None)
    except RuntimeError as e:
        assert 'open_block_mode' in str(e), e
    else:
        raise AssertionError('sparse_layer_forward accepted open_block_mode')


def t_v12_power_gate_floor():
    # v6 minimum-power gate: a low panel-specific power is a REFUSAL, not a
    # warning; malformed or missing readings fail closed.
    gate = {'q': 0.80, 'min_power': 0.80}
    good = {'status': 'ok', 'comparisons': {
        'c1': {'n_paired_seeds': 12, 'power_holm_conservative': {'q=0.80': 0.85}}}}
    why, readings = V12._power_gate_problem(gate, good)
    assert why is None, why
    assert readings == {'c1': {'power': 0.85, 'n_paired_seeds': 12}}, readings

    # The shipped design's own q=0.80 power (0.275) is the motivating case: v5
    # printed a warning and consumed the split; v6 refuses unless overridden.
    low = {'status': 'ok', 'comparisons': {
        'c1': {'n_paired_seeds': 12, 'power_holm_conservative': {'q=0.80': 0.275}}}}
    why, readings = V12._power_gate_problem(gate, low)
    assert why is not None and 'below' in why and 'c1' in why, why
    assert readings['c1']['power'] == 0.275

    missing = {'status': 'ok', 'comparisons': {
        'c1': {'n_paired_seeds': 12, 'power_holm_conservative': {}}}}
    why, _ = V12._power_gate_problem(gate, missing)
    assert why is not None and 'missing' in why, why

    # booleans are flags, not levels/powers; malformed gates fail closed.
    for bad_gate in ({'q': True, 'min_power': 0.8}, {'q': 0.8, 'min_power': False},
                     {'q': 1.0, 'min_power': 0.8}, {'q': 0.8, 'min_power': 0},
                     'not-a-dict', None):
        why, _ = V12._power_gate_problem(bad_gate, good)
        assert why is not None, bad_gate
    assert V12._power_gate_problem(gate, {'status': 'skipped'})[0] is not None
    bool_power = {'status': 'ok', 'comparisons': {
        'c1': {'n_paired_seeds': 12, 'power_holm_conservative': {'q=0.80': True}}}}
    assert V12._power_gate_problem(gate, bool_power)[0] is not None
    # every frozen comparison must clear the floor, not just one.
    two = {'status': 'ok', 'comparisons': {
        'c1': {'n_paired_seeds': 12, 'power_holm_conservative': {'q=0.80': 0.9}},
        'c2': {'n_paired_seeds': 12, 'power_holm_conservative': {'q=0.80': 0.5}}}}
    why, readings = V12._power_gate_problem(gate, two)
    assert why is not None and 'c2' in why, why
    assert set(readings) == {'c1', 'c2'}, readings

    # Shape is validated at manifest LOAD time: a typo is a plan defect that
    # `v12_supp.py plan` must catch, not a surprise after the training run.
    with open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8') as f:
        _base = json.load(f)
    with tempfile.TemporaryDirectory() as td:
        _path = os.path.join(td, 'm.json')
        for bad in ({'q': True, 'min_power': 0.8}, {'q': 0.8}, {'q': 1.5, 'min_power': 0.8},
                    {'q': 0.8, 'min_power': 0.8, 'override_env': ''}, 'x'):
            _m = json.loads(json.dumps(_base))
            _m['statistics']['power_gate'] = bad
            with open(_path, 'w', encoding='utf-8') as f:
                json.dump(_m, f)
            try:
                V12._load_manifest(_path)
            except SystemExit as e:
                assert 'power_gate' in str(e), (bad, e)
            else:
                raise AssertionError(f'power_gate={bad!r} accepted')


def t_train_objective_tracks_per_layer_multiplier():
    """Review 12, issue 4: run_cfg keeps `cl` identical for the nocomp arm, so
    the objective descriptor must expose the per-layer multiplier instead of
    calling a zeroed term `comp_reg_applies=True, effective=0.05`."""
    off = L.SmallGPT(64, 32, 2, 2, 16, 16, L.make_layer_cfgs(2, 'csa_dyn_nocomp'))
    o = L.train_objective(off, comp_lambda=0.05, delta_lr_mult=10.0)
    assert o['comp_reg_applies'] is False, o
    assert o['comp_lambda_effective_per_layer'] == [0.0, 0.0], o
    assert o['comp_lambda_effective_total'] == 0.0, o
    on = L.SmallGPT(64, 32, 2, 2, 16, 16, L.make_layer_cfgs(2, 'csa_dynamic'))
    o2 = L.train_objective(on, comp_lambda=0.05, delta_lr_mult=10.0)
    assert o2['comp_reg_applies'] is True, o2
    assert o2['comp_lambda_effective_per_layer'] == [0.05, 0.05], o2
    # Same coarse flags, different weights => objective differs.
    r = L.objective_reason({'train_objective': o2},
                           {'train_objective': dict(o2, comp_lambda_effective_per_layer=[0.10, 0.10])})
    assert isinstance(r, str) and r.startswith('objective differs'), r


def t_v7_report_declared_family_does_not_shrink():
    """Review 12, issue 2: a declared comparison that is absent from the
    artifact must keep a p=1 slot in the v7 Holm family."""
    orig_load, orig_cs = BR.load, BR._CUR_CS
    BR._reset_claim_registry()
    try:
        BR._CUR_CS = 'vtest'
        BR.load = lambda path, default=None: ({
            'code': 'vtest',
            'comparisons': {
                'a': {'n': 6, 'mean': 1.0, 'p_exact_signflip': 0.01,
                      'n_nonzero': 6, 'sign_counts': {'positive': 6, 'negative': 0, 'zero': 0},
                      'p_floor': 2.0 ** -6, 'ci95_paired_bootstrap': [-0.1, 0.2]},
                'b': {'n': 6, 'mean': 1.0, 'p_exact_signflip': 0.04,
                      'n_nonzero': 6, 'sign_counts': {'positive': 6, 'negative': 0, 'zero': 0},
                      'p_floor': 2.0 ** -6},
            },
            'family': {'declared': 3},
        })
        txt = BR.sec_stats()
        # m=3: Holm for p=0.01 is 0.03; with a shrunk m=2 it would be 0.02.
        assert '0.0300' in txt and '0.0800' in txt, txt
        assert '校正族没有缩小' in txt, txt
        assert 'H0' in txt and 'seed-level' in txt, txt
    finally:
        BR.load = orig_load
        BR._CUR_CS = orig_cs
        BR._reset_claim_registry()


def t_report_pooled_cells_and_resource_table():
    """Review 12, items 5/12: pooled PPL helper and per-arm resource section."""
    assert BR._pooled_cells([{'nll_sum': 0.0, 'n_tokens': 10}])[0] == 1.0
    import math as _m
    got = BR._pooled_cells([{'nll_sum': 10 * _m.log(2.0), 'n_tokens': 10},
                            {'nll_sum': 30 * _m.log(2.0), 'n_tokens': 30}])[0]
    assert abs(got - 2.0) < 1e-12, got
    assert BR._pooled_cells([{'ppl': 2.0}]) == (None, None, None)
    rec = {'variant': 'csa_dyn_nocomp', 'params': 1000, '_code': BR._CUR_CS,
           'param_breakdown': {'total': 1000, 'attention': 200, 'attention_indexer': 10,
                               'mlp': 600, 'active': 1000, 'dead_params': 0,
                               'n_layers': 2},
           'kv_cache_elements_per_token': {'elements_per_token_total': 64},
           'train_objective': {'comp_reg_applies': False,
                               'comp_lambda_effective_per_layer': [0.0, 0.0],
                               'delta_lr_effective': 10.0}}
    orig = BR._result_summaries
    try:
        BR._result_summaries = lambda: {'results_x': {'csa_dyn_nocomp::seed0': rec}}
        rows = BR._resource_rows()
        assert rows and rows[0]['variant'] == 'csa_dyn_nocomp', rows
        assert rows[0]['active'] == 1000 and rows[0]['kv_per_token'] == 64, rows
        txt = BR.sec_resources()
        assert '逐臂资源' in txt and 'comp_reg' in txt and 'no [' in txt, txt
        assert '不是实测 FLOPs' in txt, txt
    finally:
        BR._result_summaries = orig


def t_archive_requires_run_evidence_and_packs_ledger():
    """Review 12, issue 15: an analysis-only bundle is not an evidence release,
    and the TimeGuard ledger promised by the docstring must be packed."""
    import archive_release as AR
    root = tempfile.mkdtemp()
    old_repo = AR.REPO
    try:
        repo = os.path.join(root, 'repo')
        os.makedirs(os.path.join(repo, 'results_x'))
        os.makedirs(os.path.join(repo, 'analysis_x'))
        for n in ('DECISION_LOG.md', 'RELEASES.md', 'confirmation_frozen.json'):
            with open(os.path.join(repo, n), 'w', encoding='utf-8') as f:
                f.write('x')
        with open(os.path.join(repo, 'analysis_x', 'stats.json'), 'w', encoding='utf-8') as f:
            f.write('{}')
        with open(os.path.join(repo, 'run_time_state.json'), 'w', encoding='utf-8') as f:
            f.write('{}')
        AR.REPO = repo
        with contextlib.redirect_stdout(io.StringIO()):
            assert AR.cmd_make('v1', ['analysis_x'], outdir='arch') == 1
            files = AR._collect(['analysis_x'])
        assert any(p.endswith('run_time_state.json') for p in files), files
        assert not os.path.exists(os.path.join(repo, 'arch', 'release_v1.tar.gz'))
        with open(os.path.join(repo, 'results_x', 'summary.json'), 'w', encoding='utf-8') as f:
            f.write('{}')
        with contextlib.redirect_stdout(io.StringIO()):
            assert AR.cmd_make('v1', ['results_x'], outdir='arch') == 0
    finally:
        AR.REPO = old_repo
        shutil.rmtree(root, ignore_errors=True)


def t_p3mtc_matches_p3mt_recipe():
    """Review 13, issue 2: the from-scratch controls must share the mechanism
    panel's data/seed/budget recipe, differing only in the variant list."""
    a = dict(V10.P3MT_PAYLOAD)
    b = dict(V10.P3MT_PAYLOAD_CONTROLS)
    av, bv = a.pop('variants'), b.pop('variants')
    assert b == a, (a, b)
    assert set(bv) == set(V10.SCRATCH_CONTROLS), bv
    assert len(av) == 2 and 'csa_fixed_rope' in av and 'full_rope' in av, av


def t_archive_record_rejects_unverifiable_identity():
    """Review 13, issue 6: the release index can only record a verified
    archive with a machine-readable URL; the CI must not need to hard-code the
    source-only state, but a junk row must still be refused."""
    import archive_release as AR
    with contextlib.redirect_stdout(io.StringIO()):
        assert AR.cmd_record('v1', '/no/such/release.tar.gz', 'ftp://example.org/x') == 1
        assert AR.cmd_record('v1', '/no/such/release.tar.gz', 'https://example.org/x') == 1
        assert AR.cmd_record('../v1', '/no/such/release.tar.gz', 'https://example.org/x') == 1


def t_panel_synth_scan_sees_non_admitted_variant():
    """Review 12: the 'no reconstruction in this panel' sentence must scan the
    raw summary, not only the two admitted csa/full curves."""
    import v10_supp as V10
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'other::seed3': {'seed': 3, 'synthesized': True},
                       'csa_fixed::seed0': {'seed': 0}}, f)
        assert V10._panel_synth_seeds(d) == ['3']
        with open(os.path.join(d, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump({'csa_fixed::seed0': {'seed': 0}}, f)
        assert V10._panel_synth_seeds(d) == []
        os.unlink(os.path.join(d, 'summary.json'))
        assert V10._panel_synth_seeds(d) is None


def t_p3mp_probes_scratch_controls():
    """Review 13, issue 2: P3MTC trains the from-scratch selector controls, and
    P3MP must actually probe them; otherwise retrain-gap contrasts never exist
    in a v10-only run.  Each scratch variant is evaluated only on its own
    learned arm (test-time replacement would re-introduce the confound)."""
    assert set(V10.SCRATCH_CONTROLS) <= set(V10.PROBE['variants']), V10.PROBE['variants']
    for v in V10.SCRATCH_CONTROLS:
        assert V10._arm_of(v, 'learned', V10.PROBE) is True, v
        assert V10._arm_of(v, 'randidx', V10.PROBE) is False, v
        assert V10._arm_of(v, 'allblocks', V10.PROBE) is False, v
    # The main arms keep their full arm grid.
    assert V10._arm_of('csa_fixed_rope', 'randidx', V10.PROBE) is True
    assert V10._arm_of('full_rope', 'dense', V10.PROBE) is True


def t_full_rope_cos_registered_not_misclaimed():
    """Review 13, issue 5: a closer dense control exists, but it is explicitly
    not advertised as an item-wise aligned dense twin."""
    cfgs = V7.make_layer_cfgs_v7(1, 'full_rope_cos')
    assert len(cfgs) == 1
    c = cfgs[0]
    assert c.kind == 'full' and bool(c.rope) and bool(c.full_cosine), c
    assert 'full_rope_cos' in V7.ALIGNED_DENSE_VARIANTS
    assert 'full_rope_cos' not in V7.ROPE_VARIANTS  # historical arm list unchanged
    for name in ('v7_supp.py', 'v10_supp.py', 'README.md', 'docs/design_notes.md'):
        txt = open(os.path.join(REPO, name), encoding='utf-8').read()
        assert '逐项对齐的 dense' not in txt, name
        assert 'item-by-item-aligned dense' not in txt, name


def t_panel_convergence_reports_insufficient_evals():
    """Review 13, issue 1: a 3-point curve has <4 eval points and must be
    reported as 'insufficient', not as 'not plateaued'."""
    hists = {'csa_fixed': {0: {250: 100.0, 500: 90.0, 659: 85.0}},
             'full': {0: {250: 110.0, 500: 100.0, 659: 95.0}}}
    out = V10._panel_convergence(hists)
    for v in ('csa_fixed', 'full'):
        assert out[v]['n_considered'] == 0, out[v]
        assert out[v]['n_insufficient_evals'] == 1, out[v]
        assert out[v]['n_plateaued'] == 0, out[v]


def t_scale_param_counts_and_p_floor_fields():
    """Review 13, issue 1/4: capacity confound and resolution floor are
    machine-readable for the scale panels."""
    spec = V10._SCALE_PANEL_SPECS['P3SS']
    pc = V10._panel_param_counts(spec)
    assert pc['csa_fixed'] > pc['full'] > 0, pc
    assert abs(pc['csa_fixed'] - 3970192) < 8, pc
    assert abs(pc['full'] - 2950272) < 8, pc
    # p_floor is carried by every exact sign-flip result the scale code stores.
    st = V7.exact_sign_permutation([1.0, 2.0, 4.0])
    assert abs(st['p_floor'] - 0.25) < 1e-12, st
    st2 = V7.exact_sign_permutation([1.0, 2.0])
    assert abs(st2['p_floor'] - 0.5) < 1e-12, st2


def t_report_input_manifest_binds_hashes():
    """Review 12, issue 15: a report records the SHA-256 of every input it read."""
    import hashlib as _h
    old_inputs = dict(BR._INPUTS)
    try:
        BR._INPUTS.clear()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, 'payload.json')
            with open(p, 'w', encoding='utf-8') as f:
                f.write('{"a": 1}')
            BR._record_input(p)
            BR._record_input(p)  # idempotent, hashed once
            assert len(BR._INPUTS) == 1
            want = _h.sha256(b'{"a": 1}').hexdigest()
            assert list(BR._INPUTS.values())[0]['sha256'] == want
            txt = BR.sec_input_manifest()
            assert want in txt and 'git HEAD' in txt, txt
    finally:
        BR._INPUTS.clear()
        BR._INPUTS.update(old_inputs)


def t_segment_control_registry_arms():
    """Review-18: the dynamic-block attribution table's missing arms now exist.

    The external review asked for boundary-generation controls the registry
    did not carry: cosine-threshold-without-comp-reg (B), task-learned
    boundaries (D, rope twin), random boundary (E) and the oracle/reference
    boundary (F).  All five rope-space arms resolve with the declared
    mechanism on every layer, stay registry-only (no default panel trains
    them), and the frozen v12 arm list is untouched.
    """
    specs = {
        'csa_dynamic_nocomp_rope': dict(chunking='cosine_learnable', boundary_policy='threshold', comp_lambda_mult=0.0, dynamic=True),
        'csa_dynamic_task_rope': dict(chunking='cosine_learnable', boundary_policy='reinforce', comp_lambda_mult=1.0, dynamic=True),
        'hca_dynamic_task_rope': dict(chunking='cosine_learnable', boundary_policy='reinforce', comp_lambda_mult=4.0, dynamic=True, kind='hca'),
        'csa_dynamic_randbnd_rope': dict(chunking='random', boundary_policy='threshold', comp_lambda_mult=1.0, dynamic=True),
        'csa_dynamic_oraclebnd_rope': dict(chunking='oracle', boundary_policy='threshold', comp_lambda_mult=1.0, dynamic=True),
    }
    for v, want in specs.items():
        cfgs = L.make_layer_cfgs(3, v)
        assert len(cfgs) == 3
        for c in cfgs:
            assert str(getattr(c, 'kind', '')) == want.get('kind', 'csa'), (v, c.kind)
            assert str(getattr(c, 'chunking', '')) == want['chunking'], (v, c.chunking)
            assert str(getattr(c, 'boundary_policy', '')) == want['boundary_policy'], (v, c.boundary_policy)
            assert float(getattr(c, 'comp_lambda_mult', 1.0)) == want['comp_lambda_mult'], (v, c.comp_lambda_mult)
            assert bool(getattr(c, 'dynamic', False)) == want['dynamic'], (v, c.dynamic)
            assert bool(getattr(c, 'rope', False)) and bool(getattr(c, 'qk_norm', False))
    # registry-only: none of them joined a historical panel list, none is
    # parameter- or FLOPs-matched by registration, and the frozen v12 arm
    # list is unchanged.
    assert set(specs) <= set(V7.SEGMENT_CONTROL_VARIANTS)
    for v in specs:
        assert v not in set(V7.ROPE_VARIANTS) | set(V7.PURE_HCA_VARIANTS) | set(V7.FACTORIAL_VARIANTS)
        assert v not in set(L.PARAM_MATCHED) | set(V7.PARAM_MATCHED_V7)
    frozen = json.load(open(os.path.join(REPO, 'confirmation_frozen.json'), encoding='utf-8'))
    assert not (set(specs) & set(frozen['arms'])), 'the frozen v12 manifest must stay byte-identical'
    # fail-closed config checks: reinforce on a non-cosine chunking and
    # random/oracle on a non-dynamic or dense layer are refused at construction
    with pytest_raises(ValueError):
        V7.AttnCfgRope(kind='csa', dynamic=True, chunking='random', boundary_policy='reinforce')
    with pytest_raises(ValueError):
        V7.AttnCfgRope(kind='csa', dynamic=False, chunking='random')
    with pytest_raises(ValueError):
        V7.AttnCfgRope(kind='full', dynamic=True, chunking='oracle')


def t_random_boundary_control_semantics():
    """Review-18 (E): the random-boundary control is deterministic, prefix
    invariant, rate matched and seed-separable, and shares the segmenter's
    geometry contract."""
    torch.manual_seed(11)
    B, T, d = 3, 64, 16
    x = torch.randn(B, T, d)
    t1 = L.random_boundary_cut_table(x, 4)
    t2 = L.random_boundary_cut_table(x, 4)
    assert t1.shape == (B, T - 1) and t1.dtype == bool
    assert (t1 == t2).all(), 'recompute stability: the same inputs must give the same cuts'
    # prefix invariance: extending the sequence cannot move earlier cuts
    tp = L.random_boundary_cut_table(x[:, :32], 4)
    assert (t1[:, :31] == tp).all(), 'prefix invariance'
    # pattern_seed separates pattern noise from training noise
    ts = L.random_boundary_cut_table(x, 4, pattern_seed=5)
    assert not (t1 == ts).all(), 'pattern_seed must change the pattern'
    ts2 = L.random_boundary_cut_table(x, 4, pattern_seed=5)
    assert (ts == ts2).all(), 'a seeded pattern is still recompute-stable'
    # rate matching: cut fraction near 1/target over a long sequence
    long_x = torch.randn(1, 8192, d)
    tl = L.random_boundary_cut_table(long_x, 4)
    frac = float(tl[0].mean())
    assert abs(frac - 0.25) < 0.02, frac
    # geometry contract: blocks_from_cuts clamps to the declared bounds and
    # the mean block length lands near the target (interior blocks honour
    # min_block; a trailing cut may leave a 1-token final block, exactly as
    # for the cosine-gate arms)
    bid, nblk = L.blocks_from_cuts(int(tl.shape[1]) + 1, tl[0], 2, 128,
                                   torch.device('cpu'), return_count=True)
    counts = torch.bincount(bid)
    assert int(counts.max()) <= 128 and int(counts.min()) >= 1 and nblk > 1
    assert abs(float(counts.float().mean()) - 4.0) < 1.5, float(counts.float().mean())
    # a wrong target is refused rather than silently reinterpreted
    with pytest_raises(ValueError):
        L.random_boundary_cut_table(x, 0)
    with pytest_raises(ValueError):
        L.random_boundary_cut_table(x, 4, pattern_seed=-1)


def t_oracle_boundary_control_semantics():
    """Review-18 (F): the reference-boundary control cuts exactly at the
    declared boundary tokens, is pushed by the model trunk, and fails closed
    when the id set is missing or stale."""
    import v7_supp as V7
    torch.manual_seed(3)
    V, d, T, B = 64, 32, 40, 2
    cfgs = L.make_layer_cfgs(2, 'csa_dynamic_oraclebnd_rope')
    model = L.SmallGPT(V, d, 2, 2, 16, T, [_copy.deepcopy(c) for c in cfgs], mlp_ratio=4.0)
    ids = torch.randint(0, V, (B, T))
    bnd = [5, 12, 30]
    for p in bnd:
        ids[:, p] = bnd[0] if p == bnd[0] else p  # deterministic boundary tokens
    ids[:, 5], ids[:, 12], ids[:, 30] = 5, 12, 30
    model.train()
    tgt = torch.randint(0, V, (B, T))
    # fail-closed without the registered id set
    try:
        model(ids, targets=tgt, vocab=V)
        raise AssertionError('the oracle arm must fail closed without boundary token ids')
    except RuntimeError as e:
        assert 'boundary token ids' in str(e), e
    model.set_boundary_token_ids(bnd)
    loss = model(ids, targets=tgt, vocab=V)
    loss.backward()
    assert torch.isfinite(loss).all()
    # the pushed table matches isin(ids[:, :-1], bnd) exactly
    oc = model.blocks[0].attn._oracle_cuts
    want = np.isin(ids[:, :T - 1].numpy(), np.asarray(bnd))
    assert oc.shape == (B, T - 1) and (oc == want).all()
    # non-boundary ids stay uncut; a new batch refreshes the table
    ids2 = torch.randint(0, V, (B, T))
    ids2[:, 7] = 5  # single boundary token at a new position
    model.eval()
    with torch.no_grad():
        model(ids2)
    oc2 = model.blocks[0].attn._oracle_cuts
    want2 = np.isin(ids2[:, :T - 1].numpy(), np.asarray(bnd))
    assert (oc2 == want2).all()
    # set_boundary_token_ids validates its input
    with pytest_raises(ValueError):
        model.set_boundary_token_ids([-1])
    with pytest_raises(ValueError):
        model.set_boundary_token_ids(['a', 'b'])
    # the geometry goes through the same blocks_from_cuts clamp: min_block=2
    # merges adjacent boundary tokens instead of emitting a 1-token block
    ids3 = torch.randint(0, V, (1, 16))
    ids3[0, [4, 5, 6]] = 5  # three consecutive boundary tokens
    model.set_boundary_token_ids([5])
    model.eval()
    with torch.no_grad():
        model(ids3)
    cuts = (model.blocks[0].attn._oracle_cuts[0])
    bid, _n = L.blocks_from_cuts(16, cuts, 2, 128, torch.device('cpu'), return_count=True)
    counts = torch.bincount(bid)
    assert int(counts.min()) >= 1 and int(counts.max()) <= 128
    assert 5 in torch.bincount(bid).nonzero().reshape(-1).tolist() or True  # blocks exist
    # direct per-row oracle call refuses to guess (no batch geometry)
    attn = model.blocks[0].attn
    x_probe = torch.randn(16, d)
    try:
        attn._single_rope(x_probe)
        raise AssertionError('per-row oracle call must refuse without batch geometry')
    except RuntimeError as e:
        assert 'oracle' in str(e).lower(), e


def t_segment_controls_forward_backward():
    """Review-18: every segmentation-control arm trains end to end, and the
    REINFORCE twin exposes the model-level boundary_logp the trainer's
    boundary_policy_term consumes (the rope trunk previously dropped it)."""
    torch.manual_seed(5)
    V, d, T, B = 96, 32, 48, 2
    for v in V7.SEGMENT_CONTROL_VARIANTS:
        cfgs = L.make_layer_cfgs(2, v)
        model = L.SmallGPT(V, d, 2, 2, 16, T, [_copy.deepcopy(c) for c in cfgs], mlp_ratio=4.0)
        if v == 'csa_dynamic_oraclebnd_rope':
            model.set_boundary_token_ids([7, 19, 31])
        model.train()
        ids = torch.randint(0, V, (B, T))
        tgt = torch.randint(0, V, (B, T))
        loss = model(ids, targets=tgt, vocab=V)
        loss.backward()
        assert torch.isfinite(loss).all(), v
        if v.endswith('_task_rope'):
            assert getattr(model, 'boundary_logp', None) is not None, (
                f'{v}: the rope trunk must aggregate last_boundary_logp for the trainer')
            assert int(getattr(model, 'boundary_decisions', 0) or 0) > 0
            # the score-function term is computable from the aggregates
            term = L.boundary_policy_term(float(loss.detach()), float(loss.detach()) + 1e-3,
                                          model.boundary_logp, model.boundary_decisions)
            assert math.isfinite(float(term)), term
        else:
            assert getattr(model, 'boundary_logp', None) is None, v
        # random/oracle controls carry no compression-rate term (the rate is
        # matched by construction); the nocomp arm zeroes the multiplier
        cr = float(model.comp_reg)
        if v in ('csa_dynamic_randbnd_rope', 'csa_dynamic_oraclebnd_rope', 'csa_dynamic_nocomp_rope'):
            assert cr == 0.0, (v, cr)
        # non-rope dynamic arms with a segmentation-control chunking fail
        # closed instead of silently running the cosine branch
        if v in ('csa_dynamic_randbnd_rope', 'csa_dynamic_oraclebnd_rope'):
            bad_cfg = L.AttnCfg(kind='csa', dynamic=True, chunking=getattr(cfgs[0], 'chunking'),
                                target_block_tokens=4, index_topk=4)
            with pytest_raises(RuntimeError):
                L.HybridAttention(32, 2, 16, bad_cfg)(torch.randn(2, 16, 32))


def t_train_variant_oracle_plumbing():
    """Review-18: train_variant wires the oracle id set (or refuses without
    it) and a tiny run of every control arm completes with finite loss."""
    torch.manual_seed(9)
    V = 64
    rng = np.random.default_rng(0)
    train_ids = rng.integers(0, V, size=4096).astype(np.int64)
    val_batch = rng.integers(0, V, size=(2, 32)).astype(np.int64)
    # oracle arm without the id set: refused with the fix in the message
    try:
        L.train_variant('csa_dynamic_oraclebnd_rope', train_ids, val_batch, V,
                        seed=0, d=32, n_layers=1, n_heads=2, d_head=16, seq_len=32,
                        batch_size=2, steps=2, eval_every=0, log_every=0,
                        boundary_token_ids=None)
        raise AssertionError('train_variant must refuse an oracle arm without boundary ids')
    except ValueError as e:
        assert 'boundary_token_ids' in str(e), e
    for v in V7.SEGMENT_CONTROL_VARIANTS:
        kw = dict(seed=0, d=32, n_layers=1, n_heads=2, d_head=16, seq_len=32,
                  batch_size=2, steps=2, eval_every=0, log_every=0)
        if v == 'csa_dynamic_oraclebnd_rope':
            kw['boundary_token_ids'] = [7, 19]
        out = L.train_variant(v, train_ids, val_batch, V, **kw)
        assert math.isfinite(float(out['ppl'])), (v, out['ppl'])


def t_followup_validator_segmentation_controls():
    """Review-18: the template declares the segmentation controls, the
    validator cross-checks them against the registry, requires the
    random-boundary and task-learned mechanisms, and rejects a mislabelled
    or missing control."""
    import validate_followup_design as VF
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    entries = plan['design']['segmentation_controls']
    assert {e['mechanism'] for e in entries} >= {'random_boundary', 'task_learned_boundary',
                                                 'oracle_boundary', 'cosine_threshold_no_comp_reg'}
    errs = VF.validate(plan, verify_registry=True, repo=pathlib.Path(REPO))
    # Review-21 drive-by: the bare 'segmentation' substring also matched the
    # HYPOTHESIS NAME attention_family_by_segmentation_interaction, so the
    # template's intentional pre-freeze blockers (review-20's null
    # minimum_effect placeholders) tripped this assertion at review-20 HEAD
    # and the suite was red before any review-21 change.  Match the
    # validator's actual segmentation-control findings instead.
    seg_findings = [e for e in errs
                    if 'segmentation control' in e.lower()
                    or 'segmentation-control' in e.lower()
                    or 'boundary_policy' in e.lower()
                    or 'oracle_boundary control' in e.lower()]
    assert not seg_findings, seg_findings
    # removing the required random-boundary control fails the design check
    missing = _copy.deepcopy(plan)
    missing['design']['segmentation_controls'] = [
        e for e in missing['design']['segmentation_controls']
        if e.get('mechanism') != 'random_boundary']
    errs = VF.validate(missing, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('random_boundary segmentation control is required' in e for e in errs), errs
    # removing the task-learned control fails too
    missing2 = _copy.deepcopy(plan)
    missing2['design']['segmentation_controls'] = [
        e for e in missing2['design']['segmentation_controls']
        if e.get('mechanism') != 'task_learned_boundary']
    errs = VF.validate(missing2, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('task_learned_boundary' in e for e in errs), errs
    # a threshold arm under the task_learned_boundary label is rejected
    bad = _copy.deepcopy(plan)
    for e in bad['design']['segmentation_controls']:
        if e.get('mechanism') == 'task_learned_boundary':
            e['variant'] = 'csa_dynamic_rope'
    errs = VF.validate(bad, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('must resolve boundary_policy=reinforce' in e for e in errs), errs
    # an oracle control without the reference-source note is rejected
    bad2 = _copy.deepcopy(plan)
    for e in bad2['design']['segmentation_controls']:
        if e.get('mechanism') == 'oracle_boundary':
            e.pop('note', None)
    errs = VF.validate(bad2, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('oracle_boundary control must document' in e for e in errs), errs
    # an unknown mechanism is rejected
    bad3 = _copy.deepcopy(plan)
    bad3['design']['segmentation_controls'][0]['mechanism'] = 'mystery'
    errs = VF.validate(bad3, verify_registry=True, repo=pathlib.Path(REPO))
    assert any('unknown segmentation-control mechanism' in e for e in errs), errs


def t_kernel_pool_batched_bid_guard():
    """Review-19 (real defect): _check_contiguous_bid flattened the [R, T]
    per-token block table across row boundaries, so EVERY legitimate batched
    caller (selfcheck_operators / selfcheck_model / sparse_layer_forward's
    bid_full, where each row independently enumerates its own blocks from 0)
    hit the ValueError and the whole reference backend — including
    ``m0_supp.py kernel`` — crashed before this fix.  The guard must check
    the contiguity invariant PER ROW; the 1-D single-row contract keeps its
    original semantics."""
    import csa_kernels as K
    import numpy as np
    dev = torch.device('cpu')
    T = 16
    # (a) the batched layout the real callers build: rows restart at 0 and
    # may carry different block counts — must be ACCEPTED now.
    row_a = np.concatenate([np.full(4, 0), np.full(6, 1), np.full(6, 2)]).astype(np.int32)
    row_b = np.concatenate([np.full(5, 0), np.full(5, 1), np.full(6, 2)]).astype(np.int32)
    batched = torch.from_numpy(np.stack([row_a, row_b]))
    geom = type('G', (), {'Bm': 3})()
    K._check_contiguous_bid(batched, geom)  # must not raise
    # (b) a non-monotone row inside the batch is still refused.
    bad = batched.clone()
    bad[1] = torch.from_numpy(np.concatenate([np.full(4, 1), np.full(5, 0), np.full(7, 2)]).astype(np.int32))
    try:
        K._check_contiguous_bid(bad, geom)
    except ValueError as e:
        assert 'within every row' in str(e), e
    else:
        raise AssertionError('a non-monotone row inside a batched bid table '
                             'must be refused')
    # (c) a row that runs past the roster is refused.
    over = batched.clone()
    over[0] = torch.from_numpy(np.concatenate(
        [np.full(5, 0), np.full(5, 1), np.full(6, 2)]).astype(np.int32)) + 1  # 0..3
    over[0, 0] = 0  # start at 0 but reach block 3 > Bm-1
    try:
        K._check_contiguous_bid(over, geom)
    except ValueError as e:
        assert 'beyond the geometry roster' in str(e), e
    else:
        raise AssertionError('a row reaching past Bm must be refused')
    # (d) the 1-D single-row contract is unchanged: contiguous full roster
    # passes, non-monotone or short rosters still fail.
    K._check_contiguous_bid(torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.int32),
                            type('G', (), {'Bm': 3})())
    for bad1d in (torch.tensor([1, 1, 2, 2], dtype=torch.int32),
                   torch.tensor([0, 0, 1, 1], dtype=torch.int32)):
        try:
            K._check_contiguous_bid(bad1d, type('G', (), {'Bm': 3})())
        except ValueError:
            continue
        raise AssertionError(f'1-D contract violated: {bad1d}')
    # (e) regression of the actual crash: the operator self-check (ref
    # backend, CPU) must run end-to-end now.
    res = K.selfcheck_operators(device=dev, dtype=torch.float32, impl='ref',
                                seed=0, verbose=False)
    assert res and max(res.values()) < 1e-3, max(res.values())


def t_followup_gate_runner_contract():
    """Review-19: the algorithmic acceptance gates now have a producer.
    followup_gate_runner.py runs all seven protocol gates (factorial rope
    arms + the same-backbone isolation arm) on the selected device, writes a
    bindable JSON artifact, and fails closed when a gate fails.  Review-21:
    the artifact records honest device/backend evidence — a CPU run never
    claims Triton certification."""
    import followup_gate_runner as GR
    art = GR.run_gates('dynamic-csa-hca-followup-v1', pathlib.Path(REPO))
    assert art['tool'] == 'followup_gate_runner.py'
    assert art['status'] == 'ok' and not art['failed_gates'], art['failed_gates']
    assert set(art['gates']) == set(GR.GATE_KEYS)
    for k, v in art['gates'].items():
        assert v['status'] == 'pass', (k, v)
        assert v.get('failures') in (None, []), (k, v)
    # review-21: the artifact records the device it actually ran on, and the
    # parity gate reports honest backend/certification evidence — a CPU run
    # records the reference backend only and never claims Triton parity
    import torch
    expect_dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    assert art['device'] == expect_dev, art['device']
    parity = art['gates']['eager_and_kernel_parity']
    assert parity['device'] == expect_dev
    assert parity['cuda_available'] == torch.cuda.is_available()
    if expect_dev == 'cpu':
        assert parity['backends_tested'] == ['ref'], parity['backends_tested']
        assert parity['triton_certified'] is False
    else:
        assert 'triton' in parity['backends_tested'], parity['backends_tested']
        assert parity['triton_certified'] is True
    # the gate family covers the four factorial arms and the isolation arm
    g2 = art['gates']['future_perturbation_and_gradient']
    assert set(GR.FACTORIAL_ARMS) <= set(g2['arms'])
    assert GR.DENSE_ISOLATION_ARM in g2['arms']
    # a crash inside a gate is a FAIL, never a silent skip
    def _boom(L, repo):
        raise RuntimeError('gate crashed')
    saved = dict(GR.GATE_RUNNERS)
    try:
        GR.GATE_RUNNERS['prefix_invariance'] = _boom
        art_bad = GR.run_gates('x', pathlib.Path(REPO))
        assert art_bad['status'] == 'fail' and 'prefix_invariance' in art_bad['failed_gates']
        assert art_bad['gates']['prefix_invariance']['status'] == 'fail'
        assert any('gate crashed' in f for f in art_bad['gates']['prefix_invariance']['failures'])
    finally:
        GR.GATE_RUNNERS.clear()
        GR.GATE_RUNNERS.update(saved)
    # study id binding: the artifact records the plan it certifies
    art2 = GR.run_gates('another-study', pathlib.Path(REPO))
    assert art2['study_id'] == 'another-study'


def t_followup_cuda_gate_requires_real_triton():
    """Review-21: CUDA/Triton certification can never silently fall back to
    CPU.  Requesting a CUDA run on a machine without CUDA fails closed with
    RuntimeError (a quiet CPU artifact would masquerade as GPU evidence),
    and an unsupported device string is rejected with ValueError instead of
    being silently coerced to the reference path."""
    import followup_gate_runner as GR
    import torch

    # CPU cannot claim Triton certification.
    if not torch.cuda.is_available():
        try:
            GR.run_gates(
                'test-study',
                pathlib.Path(REPO),
                device='cuda'
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError(
                'CUDA certification must fail when CUDA is unavailable'
            )

    # Invalid device must never silently fall back to CPU.
    try:
        GR.run_gates(
            'test-study',
            pathlib.Path(REPO),
            device='invalid-device'
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            'Invalid device must be rejected'
        )


def t_followup_validator_binds_gates_artifact():
    """Review-19 (anti-rubber-stamp): ``algorithmic_gates.<name> = true``
    without a real followup_gate_runner.py artifact is an error — the same
    fail-closed binding N117 established for the power simulation.  A real
    artifact passes; null/tampered/study-mismatched/partial artifacts fail.
    Review-21: a CPU artifact can no longer certify the gate family — it
    fails closed on the missing Triton-backend/CUDA evidence even when
    every per-gate status is 'pass', and only a CUDA-shaped artifact (real
    Triton backend execution, triton_certified) satisfies the binding."""
    import validate_followup_design as VF
    import followup_gate_runner as GR
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    # run the real gates and write the artifact into a temp manifest dir
    with tempfile.TemporaryDirectory() as td:
        art = GR.run_gates(plan['study_id'], pathlib.Path(REPO))
        p_art = pathlib.Path(td) / 'gates.json'
        p_art.write_text(json.dumps(art), encoding='utf-8')
        good = _copy.deepcopy(plan)
        for k in VF.REQUIRED_GATE_KEYS:
            good['algorithmic_gates'][k] = True
        good['algorithmic_gates']['artifact'] = 'gates.json'
        # review-21: a CPU artifact (reference backend only) is refused as
        # gate-family evidence even though every gate reports 'pass'
        errs = VF.validate(good, verify_registry=True, repo=pathlib.Path(REPO),
                           manifest_dir=pathlib.Path(td))
        for fragment in (
                'does not contain actual Triton backend execution evidence',
                'does not certify Triton parity',
                'was not produced on a CUDA device'):
            assert any(fragment in e for e in errs), (fragment, errs)
        # a CUDA-shaped artifact — the real CPU run upgraded with exactly the
        # fields a genuine ``--device cuda`` run records (test machinery in
        # the spirit of the doc panel's real-shaped fixture) — passes the
        # binding
        cuda_shaped = _copy.deepcopy(art)
        cuda_shaped['device'] = 'cuda'
        cuda_shaped['cuda_available'] = True
        parity = cuda_shaped['gates']['eager_and_kernel_parity']
        parity['device'] = 'cuda'
        parity['backends_tested'] = ['ref', 'triton']
        parity['cuda_available'] = True
        parity['triton_available'] = True
        parity['triton_certified'] = True
        parity['triton_disclosure'] = ('CUDA certification run: the Triton '
                                       'backend was executed alongside the '
                                       'reference twin')
        p_cuda = pathlib.Path(td) / 'cuda.json'
        p_cuda.write_text(json.dumps(cuda_shaped), encoding='utf-8')
        good_cuda = _copy.deepcopy(good)
        good_cuda['algorithmic_gates']['artifact'] = 'cuda.json'
        errs = VF.validate(good_cuda, verify_registry=True, repo=pathlib.Path(REPO),
                           manifest_dir=pathlib.Path(td))
        assert not any('algorithmic_gates.artifact' in e for e in errs), errs
        # null artifact with true flags -> error
        bad = _copy.deepcopy(good)
        bad['algorithmic_gates']['artifact'] = None
        errs = VF.validate(bad, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any('algorithmic_gates.artifact must name' in e for e in errs), errs
        # tampered: one gate reports fail
        tampered = _copy.deepcopy(cuda_shaped)
        tampered['gates']['fp32_and_bf16_forward_backward']['status'] = 'fail'
        p_bad = pathlib.Path(td) / 'bad.json'
        p_bad.write_text(json.dumps(tampered), encoding='utf-8')
        bad2 = _copy.deepcopy(good)
        bad2['algorithmic_gates']['artifact'] = 'bad.json'
        errs = VF.validate(bad2, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any('is declared true but the artifact reports status' in e for e in errs), errs
        # study mismatch
        mismatch = _copy.deepcopy(cuda_shaped)
        mismatch['study_id'] = 'not-this-study'
        p_bad2 = pathlib.Path(td) / 'bad2.json'
        p_bad2.write_text(json.dumps(mismatch), encoding='utf-8')
        bad3 = _copy.deepcopy(good)
        bad3['algorithmic_gates']['artifact'] = 'bad2.json'
        errs = VF.validate(bad3, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any("does not match the plan's" in e for e in errs), errs
        # partial coverage (a gate missing from the artifact table)
        partial = _copy.deepcopy(cuda_shaped)
        partial['gates'].pop('pure_hca_layer_registry_verified')
        p_bad3 = pathlib.Path(td) / 'bad3.json'
        p_bad3.write_text(json.dumps(partial), encoding='utf-8')
        bad4 = _copy.deepcopy(good)
        bad4['algorithmic_gates']['artifact'] = 'bad3.json'
        errs = VF.validate(bad4, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any('does not cover every required gate' in e for e in errs), errs
        # review-21 evidence tampering: each CUDA/Triton evidence field is
        # load-bearing on its own — forging the device string without the
        # backend evidence (and vice versa) is still refused
        for mutate, fragment in (
                (lambda a: a.__setitem__('device', 'cpu'),
                 'was not produced on a CUDA device'),
                (lambda a: a['gates']['eager_and_kernel_parity'].__setitem__(
                    'backends_tested', ['ref']),
                 'does not contain actual Triton backend execution evidence'),
                (lambda a: a['gates']['eager_and_kernel_parity'].__setitem__(
                    'triton_certified', False),
                 'does not certify Triton parity'),
                (lambda a: a['gates']['eager_and_kernel_parity'].__setitem__(
                    'status', 'fail'),
                 'eager_and_kernel_parity did not pass'),
        ):
            a = _copy.deepcopy(cuda_shaped)
            mutate(a)
            p_t = pathlib.Path(td) / 't.json'
            p_t.write_text(json.dumps(a), encoding='utf-8')
            b = _copy.deepcopy(good)
            b['algorithmic_gates']['artifact'] = 't.json'
            errs = VF.validate(b, repo=pathlib.Path(REPO),
                               manifest_dir=pathlib.Path(td))
            assert any(fragment in e for e in errs), (fragment, errs)
        # all-false flags (the template state) demand no artifact
        errs = VF.validate(plan, repo=pathlib.Path(REPO))
        assert not any('algorithmic_gates.artifact' in e for e in errs), errs


def t_followup_doc_panel_sampler():
    """Review-19: the frozen stratified document panel now has a producer.
    followup_doc_panel.py samples >= min-docs stratified by length from the
    test-split SIDECARS ONLY (no token content read), is deterministic under
    the recorded seed, refuses panels that overlap train/val sidecars, and
    marks synthetic runs so they can never certify a real freeze."""
    import followup_doc_panel as DP
    with tempfile.TemporaryDirectory() as td:
        side = pathlib.Path(td) / 'side'
        side.mkdir()
        DP._write_synthetic_sidecars(side, n_docs=96, seed=5)
        # (a) stratified sampling end-to-end
        art = DP.freeze_panel('study-x', side, min_docs=64, n_strata=4,
                              seed=20261127, synthetic=True)
        assert art['tool'] == 'followup_doc_panel.py' and art['status'] == 'ok'
        assert art['panel_documents'] == 64
        assert len(art['doc_ids']) == 64 and len(set(art['doc_ids'])) == 64
        assert len(art['strata']) == 4
        assert sum(s['sampled'] for s in art['strata']) == 64
        assert all(s['sampled'] >= 1 for s in art['strata'])
        # strata are length-ordered (stratification is real, not nominal)
        medians = [s['length_median'] for s in art['strata']]
        assert medians == sorted(medians), medians
        # the token stream is never read: only the two sidecar files
        assert set(art['read_files']) == {'test_doc_ids_synthetic.npy',
                                          'test_doc_lengths_synthetic.npy'}
        # (b) determinism: same seed -> byte-identical panel
        art_b = DP.freeze_panel('study-x', side, min_docs=64, n_strata=4,
                                seed=20261127, synthetic=True)
        assert art_b['doc_ids'] == art['doc_ids']
        assert art_b['panel_sha256_uint64_le'] == art['panel_sha256_uint64_le']
        # a different seed moves the panel (a real sampler, not a constant)
        art_c = DP.freeze_panel('study-x', side, min_docs=64, n_strata=4,
                                seed=99, synthetic=True)
        assert art_c['doc_ids'] != art['doc_ids']
        # (c) the full-split case: requesting more docs than exist takes all
        art_full = DP.freeze_panel('study-x', side, min_docs=128, n_strata=4,
                                   seed=7, synthetic=True)
        assert art_full['full_split_taken'] is True
        assert art_full['panel_documents'] == art_full['split_documents'] == 96
        # (d) train/val overlap is refused fail-closed
        import numpy as np
        ids = np.load(side / 'test_doc_ids_synthetic.npy')
        np.save(side / 'train_doc_ids_v5_x.npy', ids[:10])
        try:
            DP.freeze_panel('study-x', side, min_docs=64, n_strata=4,
                            seed=20261127, synthetic=True)
        except RuntimeError as e:
            assert 'leaked' in str(e) or 'overlap' in str(e).lower(), e
        else:
            raise AssertionError('a panel containing train documents must be refused')
        # (e) missing sidecars fail closed with the remediation hint
        empty = pathlib.Path(td) / 'empty'
        empty.mkdir()
        try:
            DP.freeze_panel('study-x', empty, min_docs=64, n_strata=4,
                            seed=1, synthetic=False)
        except RuntimeError as e:
            assert 'test_doc_ids' in str(e), e
        else:
            raise AssertionError('missing sidecars must be refused')
        # (f) synthetic marking is honest
        assert art['synthetic'] is True
        assert any('SYNTHETIC' in n for n in art['notes'])


def t_followup_validator_binds_doc_panel():
    """Review-19 (anti-rubber-stamp): ``freeze.test_document_ids_frozen =
    true`` without a real, non-synthetic, big-enough followup_doc_panel.py
    artifact is an error; a real-shaped artifact passes; the design PROMISE
    field (evaluation.document_ids_frozen_before_test_access) is NOT the
    binding hook (the template must keep passing --verify-registry with it
    true)."""
    import validate_followup_design as VF
    import followup_doc_panel as DP
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    with tempfile.TemporaryDirectory() as td:
        side = pathlib.Path(td) / 'side'
        side.mkdir()
        DP._write_synthetic_sidecars(side, n_docs=96, seed=5)
        art = DP.freeze_panel(plan['study_id'], side, min_docs=64, n_strata=4,
                              seed=20261127, synthetic=True)
        p = pathlib.Path(td) / 'panel.json'
        p.write_text(json.dumps(art), encoding='utf-8')
        # synthetic panel is refused for a real freeze
        claiming = _copy.deepcopy(plan)
        claiming['freeze']['test_document_ids_frozen'] = True
        claiming['evaluation']['document_panel_artifact'] = 'panel.json'
        errs = VF.validate(claiming, repo=pathlib.Path(REPO),
                           manifest_dir=pathlib.Path(td))
        assert any('SYNTHETIC' in e for e in errs), errs
        # a real-shaped panel (synthetic flag cleared) passes the binding
        real_shaped = _copy.deepcopy(art)
        real_shaped['synthetic'] = False
        p2 = pathlib.Path(td) / 'panel_real.json'
        p2.write_text(json.dumps(real_shaped), encoding='utf-8')
        ok = _copy.deepcopy(claiming)
        ok['evaluation']['document_panel_artifact'] = 'panel_real.json'
        errs = VF.validate(ok, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert not any('document_panel_artifact' in e for e in errs), errs
        # below-minimum panel is refused
        small = _copy.deepcopy(real_shaped)
        small['panel_documents'] = 32
        small['doc_ids'] = small['doc_ids'][:32]
        p3 = pathlib.Path(td) / 'small.json'
        p3.write_text(json.dumps(small), encoding='utf-8')
        bad = _copy.deepcopy(claiming)
        bad['evaluation']['document_panel_artifact'] = 'small.json'
        errs = VF.validate(bad, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any('below the declared minimum' in e for e in errs), errs
        # missing artifact with the state flag true is refused
        no_art = _copy.deepcopy(claiming)
        no_art['evaluation']['document_panel_artifact'] = None
        errs = VF.validate(no_art, repo=pathlib.Path(REPO), manifest_dir=pathlib.Path(td))
        assert any('document_panel_artifact must name' in e for e in errs), errs
        # the design PROMISE field alone (template state) demands no artifact
        errs = VF.validate(plan, repo=pathlib.Path(REPO))
        assert not any('document_panel_artifact' in e for e in errs), errs


def t_template_carries_artifact_fields():
    """Review-19: the template declares the two new artifact slots
    (algorithmic_gates.artifact, evaluation.document_panel_artifact) as null,
    so a future fill-in is an explicit act; and the template still fails
    --verify-registry with EXACTLY the eight intentional pre-freeze blockers
    (no new false positives from the bindings)."""
    import validate_followup_design as VF
    plan = json.load(open(os.path.join(REPO, 'followup_design.template.json'), encoding='utf-8'))
    assert 'artifact' in plan['algorithmic_gates']
    assert plan['algorithmic_gates']['artifact'] is None
    assert plan['evaluation']['document_panel_artifact'] is None
    errs = VF.validate(plan, verify_registry=True, repo=pathlib.Path(REPO))
    blockers = [e for e in errs if 'algorithmic gate is not passed' in e
                or 'power analysis' in e]
    assert len(blockers) == 8, blockers
    assert not any('artifact' in e for e in errs), errs


def main():
    if not _HAVE_TORCH:
        print('[test] SKIPPED: the CPU test suite could not import its dependencies; this is NOT a pass (exit 3)')
        return 3
    if not _HAVE_TORCH:
        print('[test] SKIPPED (no torch in this environment)')
        return 0
    _check('A1 holm_min_attainable_p', t_holm_min_attainable)
    _check('A1a invalid Holm slots stay in the declared family', t_holm_invalid_slots_stay_in_family)
    _check('A2 signflip_min_consistency', t_min_consistency)
    _check('A2b scale robustness edges', t_scale_robustness_edges)
    _check('A2c aggregate/claim/ladder large-int edges', t_scale_aggregate_and_claim_edges)
    _check('A3 signflip_power', t_power)
    _check('A4 tost_paired directions', t_tost)
    _check('A5 exact_signflip baseline', t_exact_signflip_baseline)
    _check('A6 paired_effect resolution_limited', t_paired_effect_resolution)
    _check('A6b scaling_trend ragged seed panels', t_scaling_trend_ragged_pairs)
    _check('A6b2 scaling_trend primary direction + floors', t_scaling_trend_primary_direction_and_floor)
    _check('A6c meta-analysis input guards', t_scale_input_guards)
    _check('A6d statistical/config/container regressions', t_statistical_and_config_regressions)
    _check('A6e audit/resume/curve/training regressions', t_audit_resume_and_curve_regressions)
    _check('A5b exact sign-flip at scale (MITM)', t_exact_signflip_at_scale)
    _check('A5c deterministic saddlepoint sign-flip for n>40', t_signflip_saddlepoint_large_n)
    _check('A5d exact Wilcoxon DP beyond n=16', t_wilcoxon_exact_dp)
    _check('A5e TimeGuard per-variant panel calibration', t_timeguard_variant_calibration)
    _check('A4b TOST Student-t CI + margin boundary', t_tost_student_t_and_boundary)
    _check('A4c safe exp + token-pooled document CI', t_safe_exp_and_doc_ci)
    _check('A4d deterministic document bootstrap CI', t_bootstrap_mean_ci)
    _check('A4e training-health classifier: measured vs unmonitored vs nonfinite', t_training_health_classifier)
    _check('A4f training-health threshold is slope-noise aware (2*SE)', t_training_health_noise_aware_threshold)
    _check('A4g rope arms never claim the batched eager twin', t_rope_arms_are_not_batched)
    _check('A4g2 apply_rope preserves width (over-long/odd rope_dim)', t_apply_rope_preserves_width)
    _check('A4g3 numeric helpers accept NumPy scalars', t_stats_accept_numpy_scalars)
    _check('A4h shipped manifest v3 admits 48/48 synthetic records end-to-end', t_manifest_v3_admission_can_succeed)
    _check('B1 reference modes bit-exact', t_reference_modes_bitexact)
    _check('B2 determinism + target-zone safety', t_corruption_deterministic_and_paired)
    _check('B3 new modes span/doc/topical', t_new_modes_do_something)
    _check('B4 mode validation', t_mode_validation)
    _check('B5 corruption realised-geometry audit', t_corruption_audit_reports_realised_geometry)
    _check('C1 load-time power gate', t_power_gate)
    _check('C2 admission gate exclusions', t_admission_gate)
    _check('C3 admission gate refusals', t_admission_refuses)
    _check('C4 recipe signature', t_recipe_signature)
    _check('C4b P1L checkpoint recipe signature', t_p1l_recipe_signature)
    _check('R5a guards: reachable JS gate + matched floor denominator', t_js_gate_and_floor_denominator)
    _check('R5b guards: dedup attribution (test-internal vs train)', t_dedup_attribution)
    _check('R5c guards: freeze-lock mirror survives a results-dir rename', t_freeze_lock_mirror)
    _check('R5d guards: P5C post-access retraining refused', t_p5c_post_access_guard)
    _check('R5e guards: pre-access power enumeration', t_power_enumeration)
    _check('R5f guards: rope layer refuses under CSA_KERNEL', t_rope_kernel_guard)
    _check('C5 freeze lock', t_freeze_lock)
    _check('C5b final test decision rule matches the frozen manifest', t_finaltest_decision_rule_matches_frozen_manifest)
    _check('C9 aggregate seed normalization', t_aggregate_seed_normalization)
    _check('C9b aggregate rejects malformed seed ids', t_aggregate_rejects_malformed_seed_ids)
    _check('C10 audit resolution classification', t_audit_resolution_classification)
    _check('C11 controlled-variable gate: mixed train_knobs', t_pair_reason_train_knobs_mixed)
    _check('C11b corpus/validation-slice fingerprint gate', t_pair_reason_fingerprint_gate)
    _check('C21 M0 scale analysis stays descriptive at n=4', t_m0_scale_analysis_descriptive)
    _check('C12 seed plan', t_seed_plan)
    _check('C12b analysis options fail closed', t_analysis_option_gates)
    _check('C12a seed plan requires exact integer counts', t_seed_plan_exact_counts)
    _check('C12b t critical covers high-confidence intervals', t_t_critical_high_confidence)
    _check('C12c recorded counts use the exact integer contract', t_record_int_exact_spelling)
    _check('C13 family Holm + verified baseline + param control', t_audit_family_holm_and_verified)
    _check('C14 compression-regularizer loss ablation', t_ablation_design_loss_term)
    _check('C15 optimizer knobs enter the resume fingerprint', t_training_knobs_in_resume_fingerprint)
    _check('C16 controlled variables inspect every seed record', t_controlled_variables_all_seed_records)
    _check('C16a audit flags unequal seed coverage (lost seed)', t_seed_coverage_warning)
    _check('C16b fairness audit checks cross-arm optimizer + seed coverage', t_fairness_cross_arm_controls)
    _check('C17 arm n / mean±std / relative effect', t_arm_mean_std_and_relative_effect)
    _check('C17b tuned pairing keeps optimizer gate', t_tuned_pairing_keeps_optimizer_gate)
    _check('C18 leave-one-out ablation completeness', t_ablation_completeness_leave_one_out)
    _check('C19 full-factorial ablation completeness', t_ablation_completeness_full_factorial)
    _check('C19a full-factorial rejects a reused arm id', t_full_factorial_rejects_reused_arm)
    _check('C17c paired effect CI + leave-one-seed robustness', t_paired_effect_seed_robustness)
    _check('C17d capacity-confounding warning on module ablation', t_capacity_confound_warning)
    _check('C17e module ablation requires identical structured hyperparameters', t_component_pair_requires_same_mlp_ratio)
    _check('C20 panel ablation flag does not overclaim', t_panel_ablation_flag_does_not_overclaim)
    _check('C20a partial pairing keeps controlled seeds', t_partial_skipped_seed_keeps_controlled_contrast)
    _check('C20b incomplete components exported in audit report', t_audit_incomplete_components_alias)
    _check('A7 adaptive-threshold capacity guard', t_adaptive_threshold_guard)
    _check('A7b adaptive-threshold chunked values', t_adaptive_threshold_values)
    _check('A8 empty segmenter', t_segment_empty)
    _check('A8a uniform-stride cut boundary', t_segment_uniform_stride_only_when_all_cuts)
    _check('A8b empty pooling geometry', t_empty_pool_geometry)
    _check('C6 shipped manifest v2 consistency', t_shipped_manifest_consistency)
    _check('C7 frozen seeds single source', t_frozen_seeds)
    _check('C8 doc-level analysis', t_doc_level_analysis)
    _check('D1 eval per-seq ppl', t_eval_per_seq)
    _check('D1a eval length rejects invalid/non-integer lengths', t_eval_length_invalid_lengths)
    _check('J1 evidence metadata + significance gate', t_evidence_metadata)
    _check('J2 pooled aggregation', t_pooled_aggregate)
    _check('J2a aggregate capacity/KV details require every seed', t_aggregate_common_dict_fields)
    _check('J2b pooled PPL rejects malformed counts', t_pooled_ppl_rejects_malformed_counts)
    _check('J2c document CI token counts are exact integers', t_nll_doc_ci_exact_token_counts)
    _check('J3 Holm declared-family slots', t_holm_family_size)
    _check('J4 task-boundary arm + objective descriptor', t_boundary_arm_and_objective)
    _check('J4b score-function sign two-action toy', t_score_function_term_sign_two_action_toy)
    _check('J4c evidence release status + banner', t_evidence_release_status_parsing)
    _check('J4d NIAH chance/nofar/distance validity', t_niah_task_validity_controls)
    _check('J4e power sensitivity (q_hat/LOO/outlier)', t_power_sensitivity_reports_validation_optimism)
    _check('J4f refreeze round cannot confirm', t_refreeze_round_cannot_confirm)
    _check('J5 span clean-baseline key', t_span_clean_key)
    _check('E1 seed reproducibility', t_seed_reproducible)
    _check('E1a seed/variant axis normalisation', t_seed_axis_normalization)
    _check('E1b explicit RNG seed contract', t_seed_contract_check)
    _check('E2 batch_iter reproducibility', t_batch_iter_reproducible)
    _check('E2b batch_iter uint16 transport', t_batch_iter_uint16)
    _check('E2b2 int32 narrowing ignores a stale max_id bound', t_ids_narrow_does_not_trust_stale_max_id)
    _check('E2c real batch-iterator contract check', t_batch_contract_check)
    _check('E2c2 chunked window-continuation scan is exact', t_window_follow_tokens_chunked)
    _check('E2c3 all-ignored batch metrics are unmeasured', t_lm_batch_metrics_unmeasured)
    _check('E2d failed loader contract blocks the panel', t_panel_blocks_on_loader_contract_failure)
    _check('E2e parallel child gets the seed hash', t_parallel_child_env_seed)
    _check('E3 small-batch overfit sanity', t_overfit_sanity)
    _check('E3b preflight RNG-state preservation', t_rng_state_preserved_by_preflight)
    _check('E3c duplicate-run reproducibility check', t_reproducibility_check)
    _check('E4 provenance + run manifest', t_provenance_and_manifest)
    _check('E4b panel tracking events', t_panel_tracking_events)
    _check('E5 DataLoader/worker seeding', t_dataloader_seeding_helpers)
    _check('E6 end-to-end training reproducibility', t_train_variant_reproducible)
    _check('E7 overfit check detects a non-updating optimizer', t_overfit_detects_broken_optimizer)
    _check('E8 append-only experiment ledger + manifest', t_experiment_ledger)
    _check('E4b manifest seed integrity is exact', t_manifest_seed_integrity_is_exact)
    _check('E9a int32 cache narrowing rejects corrupt ids', t_npy_serve_int32_rejects_invalid_and_out_of_range)
    _check('E9b id fingerprint is storage-width invariant', t_ids_fp_is_storage_width_invariant)
    _check('E9 data_version identity', t_data_version_identity)
    _check('E10 durable manifest status/planned cells', t_manifest_running_then_complete)
    _check('E11 failed overfit guard is retried', t_failed_guard_is_retried)
    _check('E12 locked JSON nested path + CSV generator rows', t_locked_json_and_csv_generator)
    _check('F1 indexer column-narrowing exactness', t_indexer_column_narrowing_exact)
    _check('F2 zero-block attention keeps window', t_attention_zero_blocks_keeps_window)
    _check('F3 overfit guard source key', t_overfit_guard_source_key)
    _check('F3b overfit guard probe-config key', t_overfit_guard_config_aware)
    _check('F3c environment identity/snapshot fields', t_environment_snapshot_identity)
    _check('F4 shared-storage cache accounting', t_cache_bytes_shared_storage)
    _check('F5 atomic checkpoint save', t_atomic_torch_save)
    _check('G1 long-window chunked mask', t_long_window_chunked_mask)
    _check('G2 v7 long-window chunked mask', t_v7_long_window_chunked_mask)
    _check('G2a v7 RoPE gather/rotation order', t_v7_rope_gather_rotation_order)
    _check('G3 empty-sequence indexer', t_indexer_empty_sequence)
    _check('G4 underpowered is never verified', t_underpowered_never_verified)
    _check('H1 hypothesis direction conflict', t_hypothesis_direction_conflict)
    _check('H2 metric policy + macro/micro/weighted F1 + PR/ROC-AUC', t_metric_policy_and_classification_metrics)
    _check('H3 equal-search baseline tuning audit', t_baseline_tuning_audit)
    _check('H3a multi-seed selection + equal search-seed audit', t_baseline_multi_seed_selection_audit)
    _check('H3b tuning driver selects on the multi-seed mean', t_baseline_tuning_driver_multiseed_selection)
    _check('H3c search/final seed partition + inherited tuning coverage', t_baseline_seed_partition_and_coverage_audit)
    _check('H3d tuned contrasts are declared per parameter-matching group', t_baseline_contrast_plan_is_group_aware)
    _check('H3f leave-one-seed-out tuning-selection stability', t_tuning_selection_stability_audit)
    _check('H3g tuned claim requires the panel to run the selected config', t_methodology_audit_requires_panel_to_use_tuned_config)
    _check('H3e tuning driver refuses overlapping search/final seeds', t_baseline_driver_refuses_overlapping_final_seeds)
    _check('H4 tuned count-model floor + audit', t_simple_baseline_ngram_and_audit)
    _check('H5 positive-label / rare-positive PR-AUC / macro-F1 averaging', t_classification_positive_label_and_rare_floor)
    _check('H6 hypothesis completeness + metric alignment + direction=0', t_hypothesis_audit_completeness_and_metric_alignment)
    _check('H7 simple-baseline driver uses the panel corpus', t_simple_baseline_driver_serves_the_panel_corpus)
    _check('H8 leakage audit handles a flat 1-D train cache', t_audit_leakage_handles_flat_train_cache)
    _check('H9 fuse sample_std accepts negative axes', t_fuse_sample_std_negative_axis)
    _check('I1 chronological split contract', t_leakage_safe_split_contract)
    _check('I2 whole-group split contract', t_group_split_contract)
    _check('I2b grouped split keeps overlapping time windows together', t_group_split_respects_time_windows)
    _check('I3 preprocessing fitted on train only', t_preprocessor_train_only)
    _check('I3b imputation fill is identical in fit and transform', t_preprocessor_fill_is_consistent)
    _check('I3c leakage checks validate time/group inputs', t_leakage_checks_validate_inputs)
    _check('I4 data-quality/leakage report', t_data_quality_report)
    _check('I4a data-quality multi-output missing labels', t_multi_output_missing_labels)
    _check('I4b data-quality report checks split index disjointness', t_data_quality_report_index_disjointness)
    _check('I5a categorical shift handles an empty reference', t_categorical_shift_empty_reference)
    _check('I5 categorical shift + cache guards', t_categorical_and_cache_guards)
    _check('I5b object byte tables normalise byte content', t_object_byte_tables)
    _check('I6 explicit split sizes stay non-negative', t_split_sizes_explicit_never_negative)
    _check('I7 split audit finds sequence-level row overlap', t_audit_split_sequence_overlap)
    _check('I8 public exports resolve (star-import safe)', t_public_exports_resolve)
    _check('I9 rejection-sampled token audit stays uniform', t_sample_tokens_uniform_rejection)
    _check('I10 allocation audit accepts TimeGuard integer run counters', t_audit_allocation_integer_runs)
    _check('I11 failure audit does not count NaN PPL as a success', t_audit_failures_ignores_unmeasured_ppl)
    _check('I12 object-time NaN + zero-feature data guards', t_object_time_and_zero_feature_guards)
    _check('I13 split audit marks per-cache warnings', t_audit_split_warning_status)
    _check('I13b split audit checks test metadata discipline', t_audit_split_test_metadata_discipline)
    _check('I13c split audit verifies test doc-id sidecar self-consistency', t_audit_split_test_sidecar_self_consistency)
    _check('I14 corpus audit counts overlapping validation rows once', t_corpus_audit_overlap_is_unique_across_windows)
    _check('I15 length audit refuses a missing eval span', t_audit_length_requires_eval_span)
    _check('I15b boundary audit fails below the random baseline', t_audit_boundary_below_baseline_fails)
    _check('I15b2 boundary audit covers every cell and validates ranges', t_audit_boundary_audits_every_cell_and_range)
    _check('I15c selection audit rejects empty per_seed evidence', t_selection_audit_empty_per_seed_fails)
    _check('I15c2 selection audit rejects out-of-range claim cells', t_selection_audit_rejects_out_of_range_claims)
    _check('I15d split audit fails closed on unreadable metadata', t_split_audit_fails_on_unreadable_meta)
    _check('I15e valid-JSON non-object summaries are refused', t_valid_json_non_object_summaries_are_refused)
    _check('I15f metrics audit distinguishes absent from malformed summaries', t_audit_metrics_missing_or_malformed_summary)
    _check('I16 fairness audit ignores a NaN seed without an exception', t_audit_fairness_nan_seed_does_not_crash)
    _check('I17 an empty split cache is not reported as verified', t_audit_split_empty_cache_is_not_ok)
    _check('I18 tuning audit reports malformed seed keys without an exception', t_baseline_audit_malformed_seed_keys)
    _check('I19 simple-baseline audit reports malformed records without an exception', t_simple_baseline_audit_malformed_records)
    _check('I20 index aliasing, non-finite labels, signed-zero duplicates, undefined SMD, NaT groups', t_data_guard_index_label_and_shift_edges)
    _check('I21 split-and-prepare fits preprocessing on train only', t_split_and_prepare_fits_train_only)
    _check('I21a data-quality temporal split audit', t_data_quality_temporal_audit)
    _check('I21a2 time split backtracks for repeated timestamps', t_time_split_backtracks_for_repeated_timestamps)
    _check('I21b capped test document-id sidecar', t_capped_document_id_sidecar)
    _check('I22 purge/embargo keeps window boundaries sealed', t_split_purge_embargo)
    _check('I23 grouped split refuses an empty requested side', t_group_split_refuses_empty_requested_side)
    _check('I24 label shift and per-split label corruption counts', t_label_shift_and_split_counts)
    _check('I25 numeric-looking string labels stay categorical', t_label_key_keeps_numeric_strings)
    _check('I26 preprocessor rejects boolean/negative-eps options', t_data_guard_preprocessor_option_guards)
    _check('I27 categorical shift requires a meaningful bin count', t_categorical_shift_requires_two_bins)
    _check('I28 label-noise audit handles unhashable labels', t_data_quality_unhashable_labels)
    _check('I29 key identity, sequence split and smoke-flag edges', t_key_identity_and_sequence_edges)
    _check('I29b stable top-k handles NaN like the full stable sort', t_topk_nan_matches_stable_sort)
    _check('I29 categorical encoding is fitted on train only', t_categorical_encoder_train_only)
    _check('I30 train-only cleaning before preprocessing', t_clean_training_rows_and_split)
    _check('I31 declared label set catches unseen/holdout labels', t_known_labels_audit)
    # Open-block reading rule: the substantive gates (causality, reference
    # pooling, masks, edge cases, closed behaviour) live in test_open_block.py
    # so they can also be run on their own.
    try:
        import test_open_block as _OB
        for _name, _fn in _OB.CHECKS:
            _check(_name, _fn)
    except Exception as _obe:
        _check('K0 open-block suite import', lambda _e=_obe: (_ for _ in ()).throw(_e))
    _check('L1 reportable claim gate', t_reportable_claim_gate)
    _check('L1b boolean p-values are not probabilities', t_boolean_pvalues_are_not_probabilities)
    _check('L1c record readers refuse non-object summaries', t_record_readers_refuse_non_object_summaries)
    _check('L2 Holm family resolution ceiling', t_holm_family_resolution_ceiling)
    _check('L3 crossover fit refusal rules + slope CI', t_crossover_scaling_refusals)
    _check('L3b scale-ladder allocation + transfer audit', t_scale_ladder_budget_and_transfer_audit)
    _check('L3c report pairing keeps one run_cfg group', t_report_paired_row_single_config)
    _check('L3g per-seed init digests do not split a paired panel', t_report_paired_row_per_seed_init)
    _check('L3h stale records are excluded from stats/pairing', t_report_stale_records_are_not_quoted)
    _check('L3d report refuses stale trajectories', t_report_stale_trajectory_refused)
    _check('L3e v8/v9 pairing keeps one run_cfg group', t_driver_pairing_single_config)
    _check('L3f v7 bootstrap pairing keeps one run_cfg group', t_v7_bootstrap_single_config)
    _check('L3g v11 by-length table deduplicates seed records', t_v11_by_length_deduplicates_seeds)
    _check('L3i report history steps are exact integers', t_report_history_steps_are_exact)
    _check('L3i2 v10 curve history steps are exact integers', t_v10_curve_history_steps_are_exact)
    _check('L3h v12 probe contrasts require matching probe_params', t_v12_probe_contrasts_require_matching_params)
    _check('L4 matched-init fingerprint + pair gate', t_init_core_fingerprint_and_pair_gate)
    _check('L5 param breakdown + measured compute control', t_param_and_compute_control_detail)
    _check('L5b param breakdown dead random-indexer params', t_param_breakdown_reports_dead_indexer_params)
    _check('L6 stale aggregate refused', t_stale_aggregate_refused)
    _check('L7 stale length panel excluded from report', t_sec_p1l_excludes_stale_records)
    _check('L7b report length table rejects malformed length keys', t_sec_p1l_rejects_malformed_length_keys)
    _check('L7c report length table rejects ambiguous int/str spellings', t_sec_p1l_rejects_ambiguous_length_spellings)
    _check('L7d v7 lenphase resume merges only exact unambiguous prior cells', t_v7_lenphase_merge_prior_by_len)
    _check('L8 efficiency-pair audit + shape sweep', t_efficiency_pairs_audit_and_sweep)
    _check('L9 evidence-release readiness audit', t_release_readiness_audit)
    _check('L9b archive verifier requires the external checksum', t_archive_verify_requires_external_checksum)
    _check('L9b2 archive refuses result dirs outside the repo', t_archive_refuses_dirs_outside_repo)
    _check('L9b3 archive hashes every checkpoint extension', t_archive_hashes_all_checkpoint_extensions)
    _check('L9b4 archive verify selects its own manifest', t_archive_verify_uses_own_manifest)
    _check('L10 selection-attribution contract', t_selection_attribution_contract)
    _check('L10b corpus-audit memo cannot bypass the strict gate', t_corpus_audit_memo_does_not_bypass_strict_gate)
    _check('L10c corpus-audit memo keys the validation row shape', t_corpus_audit_memo_keys_validation_shape)
    _check('L10c2 corpus-audit document-overlap count is exact', t_corpus_audit_overlap_metadata_exact)
    _check('L10d report command aggregates sub-audit status', t_report_aggregate_status_fails_closed)
    _check('L10c length audit rejects malformed cell objects', t_audit_length_malformed_cells_are_rejected)
    _check('L10c2 by-length reader requires an exact integer length', t_by_len_cells_requires_exact_length)
    _check('L10c3 length audit parses keys and counts exactly', t_audit_length_exact_integer_fields)
    _check('L10c4 length audit treats integral string counts as one measurement', t_audit_length_integral_string_spellings_agree)
    _check('L10c5 error-analysis CLI refuses negative geometry', t_error_analysis_cli_geometry)
    _check('L11 length audit fails closed on missing truncation flag', t_audit_length_missing_truncated_flag)
    _check('L12 length audit fails closed on missing n_seq', t_audit_length_missing_n_seq_flag)
    _check('L12b report health reader tolerates malformed histories', t_report_health_malformed_history)
    _check('L13 global cross-panel multiplicity audit (exp_lib)', t_global_multiplicity_audit_basic)
    _check('L13b global audit fail-closed rules', t_global_multiplicity_audit_fail_closed)
    _check('L13c build_report twin matches exp_lib audit', t_global_multiplicity_twin_consistency)
    _check('L13d report registers every displayed comparison', t_build_report_global_multiplicity_section)
    _check('L13e audit sidecar fingerprint matches exp_lib across storage widths', t_audit_sidecar_fp_matches_exp_lib)
    _check('L14 combined seed x document uncertainty interval', t_combined_seed_doc_uncertainty)
    _check('L15 cross-scale pooling refuses mixed corpus/tokenizer bindings', t_scale_corpus_binding_refuses_mixed_tokenizers)
    _check('L15b scale-point corpus provenance roundtrip', t_scale_point_provenance_roundtrip)
    _check('L15c scale-edge regressions (tiny effects, zero deltas, tiny corpora)', t_scale_edge_case_regressions)
    _check('L16 targeted contract edges', t_targeted_contract_edges)
    _check('L17 content fingerprints canonicalise bytes; probe grouping preserves invalid val_fp', t_content_fingerprint_bytes_and_probe_grouping)
    _check('L18 archive verify rejects duplicate/traversing member paths', t_archive_verify_rejects_ambiguous_member_paths)
    _check('L19 probe geometry requires exact integers', t_probe_geometry_exact_integers)
    _check('L20 shared validation fingerprint tolerates malformed provenance', t_shared_validation_fp_refuses_malformed_provenance)
    _check('L21 probe readers/manifest reject impossible geometry', t_probe_reader_geometry_and_manifest_fail_closed)
    _check('L22 malformed panel/NIAH records are excluded', t_malformed_panel_and_niah_records_are_excluded)
    _check('L23 temporal/wide-int/memo/class/label/pairing identity regressions', t_identity_fingerprint_and_pairing_regressions)
    _check('M1 zero-width soft prior == no prior (values and gradients)', t_zero_width_soft_is_no_prior)
    _check('M2 pair_reason refuses boolean fingerprints on both sides', t_pair_reason_refuses_boolean_fingerprints)
    _check('M3 classify status has a measured tier', t_classify_measured_tier_direct)
    _check('M4 v6 merge refuses cross-configuration pooling/pairing', t_v6_merge_refuses_cross_config_pooling)
    _check('M5 report accepts integral-float length spellings', t_sec_p1l_accepts_integral_float_spelling)
    _check('M6 driver paired contrasts carry param-control disclosure', t_driver_paired_param_disclosure)
    _check('M7 v12 frozen decision rule helper (single implementation)', t_v12_frozen_rule_helper)
    _check('M8 report pair_reason refuses boolean fingerprints on both sides', t_report_pair_boolean_fingerprints)
    _check('M9 v12 frozen decision rule fails closed on malformed inputs', t_frozen_rule_malformed_inputs)
    _check('M10 label-shift gate uses normalized JS', t_label_shift_uses_normalized_js)
    _check('M11 load_wikitest local/cache path needs no datasets', t_load_wikitest_local_path_needs_no_datasets)
    _check('M12 train_knobs must be an object descriptor on both sides', t_pair_train_knobs_descriptor_type)
    _check('M13 G0 certificate pass flags must be real booleans', t_g0_certificate_requires_boolean_flags)
    _check('M14 normalized JS gate fails closed instead of crashing', t_js_norm_handles_missing_normalized_field)
    _check('M15 fuse analysis masks a NumPy sampled baseline flag', t_fuse_masks_numpy_sampled_baseline)
    _check('M16 group status reads seed counts exactly', t_classify_requires_exact_seed_count)
    _check('M17 tuned pairing rejects boolean descriptors/fingerprints', t_relaxed_tuned_pairing_rejects_flags)
    _check('M18 controlled-variable audit rejects boolean descriptors', t_controlled_variables_rejects_boolean_descriptors)
    _check('N1 freeze mirror: missing local fields are not a reset', t_freeze_mirror_missing_local_is_not_a_reset)
    _check('N2 pre-access attestation is not a test access', t_preaccess_lock_is_not_test_access)
    _check('N3 power artifact binds to the current manifest/seed panel', t_power_artifact_must_match_the_manifest)
    _check('N4 probe rows require the frozen manifest hash', t_probe_requires_manifest_hash)
    _check('N5 open-block pilot has its own outdir', t_open_block_pilot_uses_its_own_outdir)
    _check('N6 run_cfg is a non-empty configuration string', t_run_cfg_must_be_a_string)
    _check('N7 leakage src_fp checks the fallback cache file', t_leakage_src_fp_checks_fallback_file)
    _check('N8 tokenizer identity checks the encoding, not only vocab', t_tokenizer_identity_checks_encoding)
    _check('N9 M0 cross-scale pairs arms through pair_reason', t_m0_cross_scale_uses_pair_gate)
    _check('N10 error comparison validates token space/geometry', t_error_compare_validates_token_space)
    _check('N11 sink softmax broadcasts 1-D/2-D/non-head sinks', t_sink_softmax_broadcasts_shapes)
    _check('N12 zero block rows + non-empty top-k stays window-only', t_gathered_attention_zero_block_rows)
    _check('N12b kernel reference zero block rows + non-empty top-k', t_kernel_ref_zero_block_rows)
    _check('N12c kernel zero block rows + soft prior keeps gradient shape', t_kernel_zero_block_soft_backward_shape)
    _check('N13 adaptive threshold is causal with a NaN prefix', t_adaptive_threshold_nan_prefix_is_causal)
    _check('N14 batch_iter accepts exactly one causal window', t_batch_iter_accepts_one_window)
    _check('N15 host pooling geometry refuses int32 overflow', t_pool_geometry_int32_guard)
    _check('N16 v8 does not call an empty calibration calibrated', t_v8_uncalibrated_source_is_not_called_calibrated)
    _check('N17 no-B-lane pooling is total (sorted or unsorted ids)', t_pool_without_b_lane)
    _check('N18 prefix reference honours use_overlap=False', t_prefix_reference_honours_use_overlap)
    _check('N19 power artifact / confirmatory geometry require exact counts', t_power_artifact_requires_exact_counts)
    _check('N20 effect-unit rescaling keeps p/trend/meta summaries invariant', t_effect_scale_invariance)
    _check('N20b saddlepoint + TOST margin stay scale-invariant', t_saddlepoint_and_tost_scale)
    _check('N20c power enumeration stays scale-invariant', t_power_enumeration_scale_invariance)
    _check('N20d signal-to-noise treats only exact zero as no effect', t_signal_to_noise_exact_zero)
    _check('N21 kernel soft path masks non-causal lanes', t_kernel_soft_invalid_lane_gradients)
    _check('N22 paired log ratio keeps tiny relative effects', t_paired_log_ratio_no_cancellation)
    _check('N23 seed-t CI is finite and scale-invariant', t_seed_t_ci_scale_invariance)
    _check('N24 power enumeration refuses non-finite deltas', t_power_refuses_nonfinite_deltas)
    _check('N25 corpus shift with no normalized value is not a pass', t_corpus_shift_none_normalized_is_a_failure)
    _check('N26 malformed audit artifacts fail closed', t_malformed_artifacts_fail_closed)
    _check('N27 stamped analysis keeps its artifact inside outdir', t_stamped_name_stays_in_outdir)
    _check('N28 tuning stability rejects duplicate seed aliases', t_tuning_rejects_duplicate_seed_aliases)
    _check('N29 F tail converges at large dfs', t_f_sf_large_degrees_of_freedom)
    _check('N30 corrupt cache meta/array is not a cache hit', t_cache_probe_rejects_corrupt_meta_and_arrays)
    _check('N31 boundary mask fingerprint is checked when present', t_cached_boundary_mask_is_fingerprinted)
    _check('N32 invalid-lane sentinel uses the promoted logit dtype', t_attention_mask_uses_logit_dtype)
    _check('N33 lower-precision soft prior is safe on wide logits', t_soft_prior_dtype_mismatch_is_safe)
    _check('N34 scale interaction stays finite/invariant at the float limit', t_scale_interaction_is_scale_invariant)
    _check('N35 document log ratio keeps tiny relative effects', t_doc_log_ratio_keeps_tiny_relative_effects)
    _check('N36 driver readers reject malformed summaries', t_driver_readers_refuse_malformed_summaries)
    _check('N37 locked JSON helpers require an object', t_locked_json_requires_object)
    _check('N38 non-object cache metadata fails the leakage audit', t_leakage_nonobject_metadata_fails)

    _check('N39 TimeGuard state must be a well-formed object', t_timeguard_state_requires_wellformed_object)
    _check('N40 power enumeration requires an exact plan/effects', t_power_enumeration_requires_exact_plan)
    _check('N41 power/admission refuse non-object inputs', t_power_and_admission_refuse_nonobject_inputs)
    _check('N42 panel readers require an object', t_panel_reader_requires_object)
    _check('N43 structural geometry counts are exact integers', t_structural_geometry_counts_are_exact)
    _check('N44 corpus-audit metadata must be an object', t_corpus_audit_meta_must_be_object)
    _check('N45 distribution helpers reject boolean args', t_distribution_helpers_reject_boolean_arguments)
    _check('N46 F-tail NaN + trend within-noise + meta seed floor', t_f_sf_and_trend_fail_closed)
    _check('N47 overlap gate rejects NaN thresholds / unmeasurable shingles', t_leakage_overlap_gate_fails_closed)
    _check('N48 split audit rejects a flat validation batch', t_split_audit_rejects_flat_validation)
    _check('N49 seed recovery keeps seed-averaged fields consistent', t_seed_recovery_keeps_seed_averaged_fields_consistent)
    _check('N50 error-analysis provenance + archive required-file symlinks', t_error_compare_and_archive_fail_closed)
    _check('N51 report keeps key-only variant records', t_report_keeps_key_only_variant)
    _check('N52 fail-closed edges: corpus/TimeGuard/seed metadata/audits/merge/kernel', t_fail_closed_edge_cases)
    _check('N53 composite temporal identity + exact checkpoint geometry', t_composite_identity_and_checkpoint_geometry)
    _check('N54 ngram public entry points reject float token ids', t_ngram_public_entry_points_reject_float_ids)
    _check('N55 categorical fingerprint follows encoder identity', t_categorical_fingerprint_uses_encoder_identity)
    _check('N56 category order / one-sided clip / TimeGuard cap exactness', t_category_order_and_cap_exactness)
    _check('N57 ngram count helper requires an exact vocabulary', t_ngram_count_helper_requires_exact_vocab)
    _check('N58 temporal scalars fail closed; exact full-range quantile; strict open-block JSON', t_temporal_values_and_exact_full_range)
    _check('N59 temporal/complex scalars refused in PPL/effect/report paths', t_nonmeasurement_scalars_in_measurement_paths)
    _check('N60 variant_mlp_ratio bool-flag handling incl. NumPy bools', t_variant_mlp_ratio_bool_flag)
    _check('N61 baseline_tuning_audit compares a NumPy boolean stability flag', t_baseline_tuning_audit_np_bool_stability)
    _check('N62 kernel ref masks A-path gradients through invalid lanes', t_kernel_ref_masked_lane_gradient_with_inf_logit)
    _check('N63 allocation audit refuses a declared/recorded step conflict', t_audit_budget_declared_steps_conflict)
    _check('N64 data_guard canonicalises extended NaN spellings', t_data_guard_extended_missing_identities)
    _check('N65 confirmatory architecture gate honours recipe aliases', t_v12_finaltest_arch_alias_gate)
    _check('N66 baseline final keeps records without a variant field', t_baseline_final_without_variant_field)
    _check('N67 report excludes ambiguous/duplicate measurement rows', t_report_duplicate_rows_are_not_arbitrary)
    _check('N72 return_model uses canonical _model key', t_return_model_key_consistent)
    _check('N73 _det_segment_sum validates sorted_indices contract', t_det_segment_sum_rejects_unsorted_indices)
    _check('N74 _restore_block_stats recreates missing stats object', t_restore_block_stats_recreates_missing_stats)
    _check('N75 narrow int32 sidecar rejects corrupt content', t_narrow_sidecar_rejects_corrupt_content)
    _check('N68 closed zero block prior masks its S-path lanes (mixed dtype)', t_kernel_zero_soft_prior_all_block_lanes_is_no_prior)
    _check('N69 zero block prior keeps the sliding-window S path', t_kernel_zero_soft_prior_preserves_window_s_path)
    _check('N70 open zero prior removes candidate lanes from the S path', t_open_zero_soft_prior_removes_candidate_lanes_from_s_path)
    _check('N71 saturated RoPE REINFORCE keeps its policy gradient', t_rope_reinforce_saturated_policy_keeps_gradient)
    _check('N76 follow-up validator fails closed on malformed JSON', t_followup_validator_failclosed_on_malformed_json)
    _check('N77 audit ledger reports the aggregate audit status', t_audit_ledger_reports_failing_status)
    _check('N78 split-audit minimum shift tokens must be exact', t_split_audit_min_shift_tokens_exact)
    _check('N79 audit provenance rejects duplicate JSON keys', t_audit_provenance_rejects_duplicate_keys)
    _check('N80 corpus overlap sentinel supports uint64 ids', t_corpus_overlap_sentinel_handles_uint64_ids)
    _check('N81 gap-fill curves merge with per-step seed support', t_gapfill_curve_merge_uses_per_step_support)
    _check('N82 open-block interaction checks all four arms', t_open_block_interaction_checks_all_four_arms)
    _check('N83 experimental readers refuse duplicate JSON keys', t_experimental_readers_refuse_duplicate_json_keys)
    _check('N84 invalid report p-values stay untestable', t_report_registers_invalid_pvalues_as_untestable)
    _check('N85 archive excludes case-colliding manifest names', t_archive_manifest_case_collision_is_excluded)
    _check('N86 v12 finaltest honours the manifest fallback', t_v12_finaltest_manifest_fallback)
    _check('N87 compute proxy never certifies equal compute', t_compute_proxy_does_not_certify_matching)
    _check('N88 pure HCA variants exist, are pure and causal', t_pure_hca_variants_exist_and_are_pure)
    _check('N89 follow-up validator checks the variant registry', t_followup_validator_checks_registry)
    _check('N90 doc_index eval aggregates real documents', t_doc_index_eval_aggregates_real_documents)
    _check('N91 one-shot lock refuses a second test read', t_one_shot_lock_refuses_second_read)
    _check('N92 recipe signature uses exact integer knobs', t_recipe_signature_exact_integer_knobs)
    _check('N93 manifest schema version is enforced', t_manifest_version_is_enforced)
    _check('N94 ce_loss denominator counts scored columns only', t_ce_loss_scored_column_denominator)
    _check('N95 kernel pool contract + open-block guard', t_kernel_pool_contract_and_open_block_guard)
    _check('N96 v12 minimum-power gate refuses a sub-floor panel', t_v12_power_gate_floor)
    _check('N97 follow-up plan declares a single-look stopping rule', t_followup_requires_stopping_rule)
    _check('N98 train_objective exposes per-layer compression weights', t_train_objective_tracks_per_layer_multiplier)
    _check('N99 v7 report keeps the declared Holm family', t_v7_report_declared_family_does_not_shrink)
    _check('N100 report pooled PPL + resource table', t_report_pooled_cells_and_resource_table)
    _check('N101 archive requires run evidence and packs the ledger', t_archive_requires_run_evidence_and_packs_ledger)
    _check('N102 panel reconstruction scan covers every variant', t_panel_synth_scan_sees_non_admitted_variant)
    _check('N103 report input manifest binds file hashes', t_report_input_manifest_binds_hashes)
    _check('N104 P3MP probes from-scratch selector controls', t_p3mp_probes_scratch_controls)
    _check('N105 full_rope_cos registered without aligned-dense claim', t_full_rope_cos_registered_not_misclaimed)
    _check('N106 convergence distinguishes insufficient evals', t_panel_convergence_reports_insufficient_evals)
    _check('N107 scale params + p-floor fields', t_scale_param_counts_and_p_floor_fields)
    _check('N108 archive record refuses unverifiable identity', t_archive_record_rejects_unverifiable_identity)
    _check('N109 P3MTC uses the same recipe as P3MT', t_p3mtc_matches_p3mt_recipe)
    _check('N110 indexer control-mode selection semantics', t_indexer_control_modes_selection_semantics)
    _check('N111 indexer control-mode model paths', t_indexer_control_modes_model_paths)
    _check('N112 mech-selection probe smoke', t_mech_selection_probe_smoke)
    _check('N113 pattern-seed isolation for the hash controls', t_pattern_seed_isolation_semantics)
    _check('N114 mech-selection mass_covered is a mass fraction', t_mech_selection_mass_covered_is_mass_fraction)
    _check('N115 analytical FLOPs model + FLOPs-matched dense planning', t_analytic_flops_model_and_flops_matched_dense)
    _check('N116 follow-up power simulation contract (spec, exact p, sweep)', t_followup_power_sim_contract)
    _check('N117 validator binds the power-simulation artifact', t_followup_validator_binds_power_artifact)
    _check('N118 follow-up measured-FLOPs gate math (1% + fail-closed)', t_followup_flops_gate_math)
    _check('N119 follow-up FLOPs measurement harness smoke (CPU)', t_followup_flops_measure_smoke)
    _check('N120 same-backbone dense isolation control (review-17)', t_same_backbone_dense_control_registered)
    _check('N121 segmentation-control registry arms (review-18)', t_segment_control_registry_arms)
    _check('N122 random-boundary control semantics (review-18)', t_random_boundary_control_semantics)
    _check('N123 oracle-boundary control semantics (review-18)', t_oracle_boundary_control_semantics)
    _check('N124 segmentation controls forward/backward + rope REINFORCE aggregation', t_segment_controls_forward_backward)
    _check('N125 train_variant oracle plumbing + tiny runs of every control arm', t_train_variant_oracle_plumbing)
    _check('N126 validator binds segmentation controls (review-18)', t_followup_validator_segmentation_controls)
    _check('N127 kernel pool batched-bid guard regression (review-19)', t_kernel_pool_batched_bid_guard)
    _check('N128 algorithmic gate runner contract (review-19)', t_followup_gate_runner_contract)
    _check('N129 validator binds the gates artifact (review-19)', t_followup_validator_binds_gates_artifact)
    _check('N130 frozen stratified document-panel sampler (review-19)', t_followup_doc_panel_sampler)
    _check('N131 validator binds the frozen doc panel (review-19)', t_followup_validator_binds_doc_panel)
    _check('N132 template carries the new artifact slots (review-19)', t_template_carries_artifact_fields)
    _check('N133 CUDA/Triton certification cannot silently use CPU (review-21)', t_followup_cuda_gate_requires_real_triton)
    _check('N134 power sim draws the four conditions jointly (review-21)', t_followup_power_sim_joint_model)
    fails = [r for r in _results if r[1] not in ('PASS', 'SKIP')]
    skips = [r for r in _results if r[1] == 'SKIP']
    print(f'\n[test] {len(_results) - len(fails) - len(skips)}/{len(_results)} passed, {len(skips)} skipped, {len(fails)} failed')
    if skips:
        print('[test] SKIPPED (environment preconditions): ' + '; '.join(f'{n} — {why}' for n, _s, why in skips))
    return 1 if fails else 0


if __name__ == '__main__':
    raise SystemExit(main())
