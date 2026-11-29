#!/usr/bin/env python3
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, 'reconfigure'):
        try:
            _stream.reconfigure(encoding='utf-8', errors='replace')
        except (ValueError, OSError):
            pass
import numpy as np
import torch
import v10_supp as V10
import report_provenance as RP
V9 = V10.V9
V8 = V10.V8
V = V10.V
L = V10.L
REPO = V10.REPO
DEVICE = L.DEVICE
RUN_CAP_V11 = dict(L.RUN_CAP)


def _floor_n(v):
    """Nonzero paired count that sets the exact sign-flip p floor.

    Zero deltas multiply the null space without moving the statistic, so the
    attainable floor is 2/2**n_nonzero (same rule as attach_holm), not 2/2**n.
    """
    n = L._as_seed_int(v.get('n'))
    nn = L._as_seed_int(v.get('n_nonzero'))
    if nn is not None and (n is None or 0 <= nn <= n):
        return nn
    return n or 0


def _cap_hours(_name, _default):
    try:
        _v = float(os.environ.get(_name, _default))
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(f'[driver] {_name}={os.environ.get(_name)!r} is not a number — set it to finite hours (or unset it for the default)') from None
    if not (_v == _v) or _v in (float('inf'), float('-inf')) or _v <= 0:
        raise SystemExit(f'[driver] {_name}={os.environ.get(_name)!r} must be a positive finite number of hours')
    return _v

RUN_CAP_V11.update(total_hours=_cap_hours('V11_CAP_HOURS', 12.5), state_path='run_time_state_v11.json', already_hours=0.0)

def make_guard():
    g = L.TimeGuard(RUN_CAP_V11)
    if not g.state.get('sps_by_class'):
        for src in ('run_time_state_v10.json', 'run_time_state_v9.json', 'run_time_state_v8.json', 'run_time_state_v7.json'):
            if os.path.exists(src):
                try:
                    with open(src, encoding='utf-8') as _jf:
                        st = json.load(_jf)
                    if not isinstance(st, dict):
                        print(f'[v11] NOTE: {src} is not a JSON object — leaving calibration unread')
                        continue
                    sbc = st.get('sps_by_class') or {}
                    norm = st.get('norm_sps')
                    if not sbc and norm is None:
                        print(f'[v11] NOTE: {src} holds no calibration data — leaving the guard uncalibrated rather than recording an empty calibration')
                        continue
                    g.state['sps_by_class'] = sbc
                    g.state['norm_sps'] = norm
                    g._save()
                    print(f'[v11] TimeGuard calibrated from {src}')
                    break
                except Exception as e:
                    print(f'[v11] WARNING: cannot read {src} ({type(e).__name__}: {e}) — this run starts UNCALIBRATED (the first admission uses the conservative default)')
    return g

def P4MT_CFG(seeds=(0, 1, 2, 3, 4, 5)):
    # P4MT 的语义是「既有 RoPE 双臂的种子补齐」——显式钉死这两臂，
    # 不受 P3MT_PAYLOAD 扩展的影响。
    return dict(V10.P3MT_PAYLOAD, seeds=list(seeds), variants=['csa_fixed_rope', 'full_rope'])

def run_p4mt(payload=None, guard=None, label='v11 P4MT', par=None):
    if payload is None:
        payload = P4MT_CFG()
    return V.run_lenphase(payload, guard=guard, label=label, par=par)

def P4MP_CFG(seeds=(0, 1, 2, 3, 4, 5)):
    # 同 P4MT：P4MP 只补既有 uniform 协议的探针 cell；新腐坏模式/NIAH/scratch
    # 控制由 v12 的 P5MP 负责（避免把 v11 的收官语义静默改掉）。
    return dict(V10.PROBE, seeds=list(seeds), variants=['csa_fixed_rope', 'full_rope'], modes={'uniform': list(V10.PROBE['rhos'])}, niah=None)
P4SS_CFG = dict(V10.P3SS_CFG)
P4SL_CFG = dict(V10.P3SL_CFG)
P4F_CFG = dict(L.RUN_SCALE, outdir='results_lm_v5_scale', variants=['csa_fixed', 'full'])
PHASES = [('P4MT', 'p4mt', P4MT_CFG, None), ('P4MP', 'probe', P4MP_CFG, None), ('P4SS', 'run', P4SS_CFG, [0, 1, 2, 3]), ('P4F', 'run', P4F_CFG, [0, 1, 2, 3]), ('P4SL', 'run', P4SL_CFG, [0, 1, 2, 3])]

def run_phase(name, guard, par=None):
    import par as _par
    _ctx = _par.resolve_ctx(par, label=f'v11 {name}')
    for pname, kind, payload, seeds in PHASES:
        if pname != name:
            continue
        cfg = payload() if callable(payload) else payload
        if isinstance(_ctx, dict):
            _ctx = dict(_ctx, module='v11_supp')
        if kind == 'p4mt':
            return run_p4mt(cfg, guard=guard, label=f'v11 {pname}', par=_ctx)
        if kind == 'probe':
            return V10.run_probe(cfg, guard=guard, label=f'v11 {pname}', par=_ctx)
        s, _a = L.run(cfg, seeds=seeds, guard=guard, label=f'v11 {pname}', par=_ctx)
        return s
    raise SystemExit(f'unknown phase {name}')

def v11_analysis(out='analysis_v11/stats.json'):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    probe = {'cells': [], 'contrasts': {}}
    sp = V10.PROBE['summary']
    if os.path.exists(sp):
        try:
            with open(sp, encoding='utf-8') as _jf:
                raw = json.load(_jf)
        except Exception as _e:
            print(f'[stats] FATAL: {sp} exists but cannot be parsed ({type(_e).__name__}: {_e}) — refusing to compute probe statistics from a truncated file; move it aside to re-probe.')
            raise
        if not isinstance(raw, dict):
            print(f'[v11 stats] WARNING: {sp} is valid JSON but not an object ({type(raw).__name__}) — the probe panel is EXCLUDED')
            raw = {}
        cells, _dup_cells, _bad_cells, _dup_keys = ({}, [], [], set())
        for _k, r in raw.items():
            if not isinstance(r, dict):
                _bad_cells.append((_k, 'not a dict'))
                continue
            if r.get('synthesized'):
                _bad_cells.append((_k, 'synthesized reconstruction'))
                continue
            _why = V10._probe_record_problem(r)
            if _why is not None:
                _bad_cells.append((_k, _why))
                continue
            _seed = L._as_seed_int(r.get('seed'))
            if not L.ppl_is_usable(r.get('ppl_mean')):
                _bad_cells.append((_k, 'ppl_mean is not a usable measurement'))
                continue
            _r_norm = dict(
                r, seed=_seed,
                eval_len=L._as_seed_int(r.get('eval_len')),
                rho=L._finite_scalar(r.get('rho')),
                mode=r.get('mode', 'uniform'))
            pk = (_r_norm['variant'], _r_norm['arm'], _r_norm['eval_len'],
                  _r_norm['rho'], _r_norm['mode'],
                  json.dumps(V10._fp_norm(r.get('probe_params')), sort_keys=True),
                  str(r.get('_code')), str(r.get('recipe')),
                  V10._val_fp_key(r.get('val_fp')))
            grp = cells.setdefault(pk, {})
            if _seed in grp:
                _dup_cells.append((_k, pk[:4], _seed))
                _dup_keys.add(pk)
                continue
            grp[_seed] = _r_norm
        for _dk in _dup_keys:
            cells.pop(_dk, None)
        if _bad_cells:
            print(f'[v11 stats] {len(_bad_cells)} record(s) in {sp} carry no variant/seed/ppl_mean and are skipped (they are error or truncation stubs, not measurements): ' + ', '.join((f'{k}({why})' for k, why in _bad_cells[:4])))
        if _dup_cells:
            print(f'[v11 stats] {len(_dup_cells)} probe record(s) share a (cell, probe_params, seed) identity — the whole ambiguous cell is dropped from the pooling: ' + ', '.join((f'{k}' for k, _c, _s in _dup_cells[:4])))
        probe_cells = []
        for (v, arm, Ln, rho, mode, _pp, _cd, _recipe, _vfp), by_seed in sorted(cells.items(), key=lambda kv: kv[0]):
            means = {s: r['ppl_mean'] for s, r in by_seed.items()}
            if not means:
                raise RuntimeError(f'v11 probe aggregation: empty seed set for {(v, arm, Ln, rho, mode)}')
            probe_cells.append({'variant': v, 'arm': arm, 'eval_len': Ln, 'rho': rho, 'mode': mode, 'seeds': sorted(means), 'ppl_by_seed': means, 'probe_params': json.loads(_pp), '_code': _cd, 'recipe': _recipe, 'val_fp': V10._val_fp_value(_vfp), 'mean': float(np.mean(list(means.values()))), 'std': float(np.std(list(means.values()), ddof=1)) if len(means) > 1 else 0.0, 'n': len(means)})
        contrasts = {}

        # The grouped lists are exactly what a scan of probe_cells would have
        # collected, so the ambiguity/unambiguous outcomes (and the picked
        # cell) are unchanged.
        _cell_idx = {}
        for c in probe_cells:
            _cell_idx.setdefault((c['variant'], c['arm'], c['eval_len'], c['rho'], c['mode']), []).append(c)

        def cell_mean(v, arm, Ln, rho):
            # v11 的收官语义只覆盖 uniform 协议的既有臂；v12 引入的新腐坏
            # 模式/NIAH cell 不进入 v11 的任何统计（它们属于 v12 的分析）。
            hits = _cell_idx.get((v, arm, Ln, rho, 'uniform'), [])
            if not hits:
                return {}
            if len(hits) > 1:
                print(f'[v11 stats] ({v}/{arm}/L{Ln}/r{rho}) holds {len(hits)} probe parameterisations — no unambiguous cell, so the contrast is omitted rather than pooled across them')
                return {}
            return hits[0]
        for Ln in V10.PROBE['eval_lens']:
            for rho in V10.PROBE['rhos']:
                learned = cell_mean('csa_fixed_rope', 'learned', Ln, rho)
                for arm, tag in (('dense', 'full_rope(dense)'), ('randidx', 'csa+randidx'), ('allblocks', 'csa+allblocks')):
                    other = cell_mean('full_rope', 'dense', Ln, rho) if arm == 'dense' else cell_mean('csa_fixed_rope', arm, Ln, rho)
                    if not learned or not other:
                        continue
                    _lv = L._content_fp_text(learned.get('val_fp'))
                    _ov = L._content_fp_text(other.get('val_fp'))
                    if _lv is None or _ov is None:
                        print(f'[v11 stats] L{Ln} r{rho} {tag}: at least one arm has no valid validation-slice fingerprint (val_fp {learned.get("val_fp")!r} vs {other.get("val_fp")!r}) — the slices cannot be shown to match, so the contrast is omitted')
                        continue
                    if _lv != _ov:
                        print(f'[v11 stats] L{Ln} r{rho} {tag}: the two arms were scored on DIFFERENT validation slices (val_fp {_lv[:12]}… vs {_ov[:12]}…) — pairing them would difference two different measurements, so the contrast is omitted')
                        continue
                    if V10._fp_norm(learned.get('probe_params')) != V10._fp_norm(other.get('probe_params')):
                        print(f'[v11 stats] L{Ln} r{rho} {tag}: the two arms were probed under DIFFERENT probe_params — pairing them would difference two different measurements, so the contrast is omitted')
                        continue
                    if learned.get('_code') != other.get('_code') or V10._recipe_norm(learned.get('recipe')) != V10._recipe_norm(other.get('recipe')):
                        print(f"[v11 stats] L{Ln} r{rho} {tag}: the two arms carry DIFFERENT code/recipe stamps (learned {learned.get('_code')}/{learned.get('recipe')} vs {other.get('_code')}/{other.get('recipe')}) — pairing them would mix two measurement semantics, so the contrast is omitted; re-run the stale arm's phase to refresh it")
                        continue
                    _cur_code = L.code_stamp()
                    if learned.get('_code') != _cur_code or other.get('_code') != _cur_code:
                        print(f"[v11 stats] L{Ln} r{rho} {tag}: probe stamp {learned.get('_code')}/{other.get('_code')} is not the current code semantics {_cur_code!r} — both arms are stale, so the contrast is omitted (re-run P4MP to refresh)")
                        continue
                    common = sorted(set(learned['ppl_by_seed']) & set(other['ppl_by_seed']))
                    if len(common) >= 2:
                        dl = [other['ppl_by_seed'][s] - learned['ppl_by_seed'][s] for s in common]
                        contrasts[f'L{Ln} r{rho}: {tag} - csa+learned'] = V.exact_sign_permutation(dl)
                        contrasts[f'L{Ln} r{rho}: {tag} - csa+learned']['seeds'] = common
        # Every declared (L, rho, arm) contrast keeps a family slot even when
        # its cell is unmeasurable; dropping it from m would make the
        # surviving p_holm depend on which arms happened to finish.
        _declared = [f'L{Ln} r{rho}: {tag} - csa+learned'
                     for Ln in V10.PROBE['eval_lens']
                     for rho in V10.PROBE['rhos']
                     for tag in ('full_rope(dense)', 'csa+randidx', 'csa+allblocks')]
        _slots = {_n: {'omitted': 'no measurable paired cell'}
                  for _n in dict.fromkeys(_declared)}
        _slots.update(contrasts)
        probe = {'cells': probe_cells, 'contrasts': contrasts,
                 'holm_exploratory': L.attach_holm(
                     _slots, family='v11 distractor probe contrasts')}
        _n_cell_max = max((c['n'] for c in probe_cells), default=0)
        _n_pair_max = max((_floor_n(v) for v in contrasts.values()), default=0)
        _n_pair_min = min((_floor_n(v) for v in contrasts.values()), default=0)
        _n_pair_cells = bool(contrasts)
        probe['n_seeds'] = {'cell_max': _n_cell_max, 'contrast_paired_max': _n_pair_max, 'contrast_paired_min': _n_pair_min}
        if _n_pair_cells and _n_pair_min < _n_cell_max:
            lowered = sorted((k for k, v in contrasts.items() if _floor_n(v) < _n_cell_max))
            # The canonical floor helper evaluates 2/2**n via ldexp.
            _fp_pair_min = L.signflip_p_floor(_n_pair_min)
            _fp_cell_max = L.signflip_p_floor(_n_cell_max)
            print(f'[v11 stats] NOTE: the fullest probe cell reaches n={_n_cell_max} but the WEAKEST contrast pairs only {_n_pair_min} seeds — the arms are not seed-complete with each other, so every p value below is computed at its own PAIRED count, i.e. the worst floor for this panel is {_fp_pair_min:.3f}, not {_fp_cell_max:.3f}. {len(lowered)}/{len(contrasts)} contrast(s) are limited by this: {lowered[:3]}')
    xo = V10._scale_crossovers()

    def _is_recon_v11(v):
        flags = v.get('per_seed_synth', {})
        return any((flags.get(str(s)) for s in v.get('seeds', [])))
    _fit_entries = {}
    for _lab, _v in xo.items():
        if not isinstance(_v, dict):
            continue
        _fit_entries[_lab] = {'label': _lab, 'd': _v.get('d'),
                              'crossover_tokens': _v.get('mean_crossover_tokens'),
                              'train_tokens': _v.get('train_tokens'),
                              'censored': bool(_v.get('censored') or (_v.get('mean_crossed') is False or (isinstance(_v.get('mean_crossed'), np.bool_) and bool(_v.get('mean_crossed')) == False))),
                              'reconstructed': bool(_is_recon_v11(_v))}
    # Same refusal rules as v10: one point per width,
    # uncensored, comparable training volume, >=4 widths, slope with CI.
    fit = L.crossover_scaling_fit(_fit_entries, min_points=4)
    for _why in (fit.get('reasons') or []):
        print(f'[v11 stats] crossover fit refused: {_why}')
    if fit.get('deduped_by_d'):
        print(f'[v11 stats] crossover fit: duplicate widths dropped (token-matched panel kept): {fit["deduped_by_d"]}')
    scale384 = V10._ppl_by_seed('results_lm_v5_scale', full=True)
    panel = V8._panel_block
    comparisons = {}

    def add(name, panel_d, a, b, outdir):
        V9.add_paired(comparisons, name, panel_d, a, b, who='v11 ', outdir=outdir)
    add('scale384: csa_fixed - full', scale384, 'csa_fixed', 'full', 'results_lm_v5_scale')
    add('scale384: csa_fixed - full_sw128_matched', scale384, 'csa_fixed', 'full_sw128_matched', 'results_lm_v5_scale')
    _gm_named = []
    for _k, _v in (probe.get('contrasts') or {}).items():
        _gm_named.append((f'probe|{_k}', (_v or {}).get('p_exact_signflip'), 'v11 probe'))
    for _k, _v in comparisons.items():
        _gm_named.append((f'scale384|{_k}', (_v or {}).get('p_exact_signflip'), 'v11 scale384'))
    _gm = L.global_multiplicity_audit(_gm_named) if _gm_named else {'m': 0, 'rows': [], 'n_raw_significant': 0, 'n_bh_rejected': 0, 'n_bonferroni_significant': 0, 'n_untestable': 0}
    out_d = {'probe': probe, 'crossover_panels': xo, 'crossover_fit': fit, 'scale384_panel': panel(scale384), 'comparisons': comparisons, 'holm': L.attach_holm(comparisons, family='v11 scale384 + seq2k comparisons'), 'global_multiplicity': _gm}
    out_d = L.stamped_analysis('v11_analysis', out_d, outdir=(os.path.dirname(out) or '.'), name=os.path.basename(out))
    print(f'[v11 stats] wrote {out}')
    for k, v in contrasts_headline(probe).items():
        print(f'  {k:44s} Δ={v['mean']:+7.2f}  p(sign-flip)={v['p_exact_signflip']:.3f}  n={v['n']}')
    for label, v in xo.items():
        if v.get('status') == 'ok':
            n = len(v['seeds'])
            if not v['mean_crossed']:
                _stps = v['mean_traj']['steps']
                if _stps:
                    print(f'  crossover {label:10s} n={n} mean-traj: CENSORED (> {_stps[-1]:g} steps)')
                else:
                    print(f'  crossover {label:10s} n={n} mean-traj: no eval step shared by every seed — no censored bound')
            elif 'mean_crossover_tokens' in v:
                print(f'  crossover {label:10s} n={n} mean-traj: step {v['mean_crossover_step']:g} ({v['mean_crossover_tokens']:g} tokens)')
            else:
                print(f'  crossover {label:10s} n={n} mean-traj: step {v['mean_crossover_step']:g} (tokens/step unknown)')
    return out_d

def contrasts_headline(probe):
    return {k: v for k, v in probe.get('contrasts', {}).items() if k.startswith('L4096') and ('r0.25' in k or 'r0.5' in k)}

def _fmt_pm(cell, std=None):
    if isinstance(cell, dict):
        if cell.get('mean') is None:
            return '—'
        mean, std = (cell['mean'], cell.get('std', 0.0))
    else:
        mean = cell
    return f'{mean:.2f} ±{std or 0.0:.2f}'

def _one_record_per_seed(rows, label=''):
    """Drop invalid/synthesized records and exclude ambiguous duplicate seeds.

    The by-length table means each seed once; averaging two records for one
    seed would bias the column while the reported n (a set) still counts one.
    A synthesized reconstruction has no weights and is not an independent
    measurement, so it must never enter the by-length columns.
    """
    by_seed = {}
    dup = set()
    for r in rows:
        if not isinstance(r, dict) or r.get('synthesized'):
            continue
        s = L._as_seed_int(r.get('seed'))
        if s is None:
            continue
        if s in by_seed:
            dup.add(s)
        else:
            # Canonicalise the seed so 0 and "0" cannot count as two
            # independent seeds in the displayed n/paired maps.
            by_seed[s] = dict(r, seed=s)
    if dup:
        print(f'[v11 report] {label}: seed(s) {sorted(dup)} hold more than one by-length record — '
              'the duplicate seed(s) are EXCLUDED rather than averaged into the column')
        for s in dup:
            by_seed.pop(s, None)
    return list(by_seed.values())


def build_report(out='REPORT_v11.md', stats_p='analysis_v11/stats.json'):
    v11_analysis(out=stats_p)
    try:
        with open(stats_p, encoding='utf-8') as _jf:
            st = json.load(_jf)
    except Exception as _pe:
        raise RuntimeError(f'{stats_p} cannot be parsed ({type(_pe).__name__}: {_pe}); refusing to build a report over it') from _pe
    if not isinstance(st, dict):
        raise RuntimeError(f'{stats_p} is valid JSON but not an object ({type(st).__name__}); refusing to build a report over it')
    probe = st['probe']
    xo = st['crossover_panels']
    fit = st['crossover_fit']
    scale384 = st['scale384_panel']
    comp = st['comparisons']
    mech_sum = {}
    mp = os.path.join(V10.P3MT_PAYLOAD['outdir'], 'summary.json')
    if os.path.exists(mp):
        try:
            with open(mp, encoding='utf-8') as _jf:
                mech_sum = json.load(_jf)
        except Exception as _pe:
            print(f'[report] WARNING: {mp} cannot be parsed ({type(_pe).__name__}: {_pe}) — the mechanism records are omitted')
            mech_sum = {}
        if not isinstance(mech_sum, dict):
            print(f'[report] WARNING: {mp} is valid JSON but not an object ({type(mech_sum).__name__}) — the mechanism records are omitted')
            mech_sum = {}
    probe_cells_ = probe.get('cells', [])
    contr_ = probe.get('contrasts', {})
    n_contr_max = max((_floor_n(v) for v in contr_.values()), default=0)
    _n_seeds = probe.get('n_seeds') or {}
    n_cells_max = max(_n_seeds.get('cell_max', 0), max((c['n'] for c in probe_cells_), default=0))
    _n_pair = sorted({_floor_n(v) for v in contr_.values()})
    n_pair_min = _n_pair[0] if _n_pair else n_contr_max
    _pair_ragged = bool(contr_) and n_pair_min < n_contr_max
    _xo_ok = {k: len(v['seeds']) for k, v in xo.items() if v.get('status') == 'ok'}
    _xo_recon = [k for k in _xo_ok if any((xo[k].get('per_seed_synth', {}).get(str(s)) for s in xo[k].get('seeds', [])))]
    _xo_real = {k: n for k, n in _xo_ok.items() if k not in _xo_recon}
    n_xo = max(_xo_real.values(), default=0)
    n_xo_min = min(_xo_real.values(), default=0)
    _xo_all_max = all((n == n_xo for n in _xo_real.values())) if _xo_real else False
    _n384_arms = {v: (scale384.get(v) or {}).get('n') for v in ('csa_fixed', 'full')}
    n384 = min((_n384_arms.get(v) or 0) for v in ('csa_fixed', 'full'))
    _n384_set = sorted({n for n in _n384_arms.values() if n is not None})
    _n384_full = _n384_arms.get('full')
    n384_ok = _n384_full is not None and _n384_arms.get('csa_fixed') == _n384_full and (len(_n384_set) == 1)
    _xo_hit = sum((1 for n in _xo_real.values() if n == n_xo))
    n_tree_min = n_pair_min
    # `2.0 / 2**n` overflows int->float conversion at n >= 1024; the
    # canonical floor helper evaluates the same 2/2**n via ldexp.
    floor_p = L.signflip_p_floor(n_contr_max)
    floor_p_tree = L.signflip_p_floor(n_tree_min)
    floor_p_cells = L.signflip_p_floor(n_cells_max)
    probe_ok = n_contr_max >= 6
    probe_tag = f'@ n={n_contr_max}' if n_contr_max else '@ n/a'
    _floor_fmt = lambda _p: f'{_p:.3f}' if isinstance(_p, float) and math.isfinite(_p) else 'n/a'
    _floor_txt = _floor_fmt(floor_p) if n_tree_min == n_contr_max else f'{_floor_fmt(floor_p_tree)}（最弱对比 n={n_tree_min}；最全对比 n={n_contr_max} 为 {_floor_fmt(floor_p)}）'
    _prov_total = 0
    _prov_stamped = 0
    _prov_synth = 0
    _prov_measured = 0
    _prov_panels = []
    _prov_unreadable = []
    for _p in sorted(glob.glob('results_*/summary.json')):
        try:
            with open(_p, encoding='utf-8') as _jf:
                _d = json.load(_jf)
        except Exception as _pe:
            _prov_unreadable.append((_p.split('/')[0], f'{type(_pe).__name__}: {_pe}'))
            print(f'[provenance] WARNING: {_p} cannot be parsed ({type(_pe).__name__}: {_pe}) — reported as unreadable, NOT silently omitted')
            continue
        if not isinstance(_d, dict):
            _prov_unreadable.append((_p.split('/')[0],
                                     f'valid JSON but not an object ({type(_d).__name__})'))
            print(f'[provenance] WARNING: {_p} is valid JSON but not an object ({type(_d).__name__}) — reported as unreadable, NOT silently omitted')
            continue
        _tot = _st = _sy = _me = 0
        for _k, _v in _d.items():
            if not isinstance(_v, dict):
                continue
            _tot += 1
            if _v.get('synthesized'):
                _sy += 1
                continue
            _bl = _v.get('by_len')
            _acc = _v.get('acc')
            _meas = L.ppl_is_usable(_v.get('ppl')) or (isinstance(_bl, dict) and any((isinstance(c, dict) and L.ppl_is_usable(c.get('ppl')) for c in _bl.values()))) or (isinstance(_acc, (int, float)) and (not isinstance(_acc, (bool, np.bool_))) and (0.0 <= float(_acc) <= 1.0))
            if not _meas:
                continue
            _me += 1
            _rc = _v.get('run_cfg')
            if (isinstance(_rc, str) and _rc.endswith(f'_cs{L.code_stamp()}')) or (_v.get('_code') == L.code_stamp()):
                _st += 1
        if _tot:
            _prov_panels.append((_p.split('/')[0], _tot, _me, _st, _sy))
            _prov_total += _tot
            _prov_stamped += _st
            _prov_synth += _sy
            _prov_measured += _me
    _prov_unstamped = _prov_measured - _prov_stamped
    _prov_pct = 100.0 * _prov_stamped / _prov_measured if _prov_measured else 0.0
    lines = []
    A = lines.append
    _xo_txt = (f'n={n_xo}' if _xo_all_max else f'n={n_xo_min}–{n_xo}（{_xo_hit}/{len(_xo_real)} 个已测量面板达 {n_xo}）') if _xo_real else 'n=0'
    _n384_txt = f'n={n384}' if n384_ok else f'n={_n384_set}（`full` 臂 n={_n384_full}）'
    _head_n = f'n={n_contr_max}' if n_tree_min == n_contr_max else f'n={n_tree_min}–{n_contr_max}'
    A(f'# CSA / HCA 受控机制研究 — v11 补实验报告（统计分辨率收尾：主结果 {_head_n}、规模面板 {_xo_txt}）')
    A('> **证据等级：探索性（exploratory）**。本面板的比较/种子是观察 validation 结果后选择的；Holm 校正只限制过度宣称，不等于预注册确认。')
    A(L.evidence_status_banner())
    A('')
    A('')
    A(f'> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}')
    A('> 参考论文：arXiv:2606.19348。**范围声明**：小规模 WikiText-103 上的受控研究，不是 DeepSeek-V4 的全量复现；结论不外推到其规模、语料、长上下文训练或生产系统。')
    A('> 说明：本报告全部数字由 `v11_supp.py report` 从 `results_*/`、`analysis_v11/` 的落盘产物计算得到，无手填数值。')
    A('')
    if probe_ok:
        _probe_note = f'最弱对比停在 n={n_tree_min}、下限 {floor_p_tree:.3f}，跨不过 0.05，因此凡引用它的结论不作显著性主张' if floor_p_tree >= 0.05 else f'最弱对比也达 n={n_tree_min}、下限 {floor_p_tree:.3f}，已跨过 0.05'
        A(f'v11 不提出新科学问题，只做 v10 留下的三处统计收尾：(1) 主正面结果（远距干扰注入探针）从 n=3 补到 **n={n_contr_max}**——全仓库唯一一个只需少量补样即可让精确符号翻转 p 值下限跨过 0.05 的地方（0.250 → {_floor_txt}）；(**注意**：补满的是该面板的**最强**对比。各臂独立续训，配对取两臂交集，{_probe_note}。)；(2) v10 新建的两个交叉定位面板（d=128/4L、d=512/10L）从 n=2 补到 {_xo_txt}——各面板的完成度不同，标题给的是分布而不是上限；(3) d=384 面板的 `csa_fixed`/`full` 两臂在同一配置下补到 {_n384_txt if not n384_ok else f'n={n384}'}{'' if n384_ok else '——两臂未配满，配对不平衡仍在，该面板只作方向性表述'}，消除 4 点标度读数中唯一离群点的配对不平衡。')
    else:
        A('v11 计划做三处统计收尾：主正面结果（远距干扰注入探针）补到 n=6、两个交叉定位面板补到 n=4、d=384 面板 `csa_fixed`/`full` 两臂补到 n=4。')
        A('')
        _cell_seeds = sorted({s for c in probe_cells_ for s in c['seeds']})
        _cell_seeds_txt = '/'.join((str(s) for s in _cell_seeds)) or '无'
        if probe_cells_ and not contr_:
            A(f'> **⚠ 实际落盘状态（本报告从 disk 实时计算）**：探针 cell 已覆盖 seeds {_cell_seeds_txt}，但**全部配对对比都被门禁略去**（同一 cell 存在多种探针参数化或代码戳、或两臂没有可配对的公共 seed），可算对比数为 0。这不是「无差异」，而是**对比暂不可配对**；在 cell 重新收敛到单一参数化之前不作任何显著性主张。')
        else:
            A(f'> **⚠ 实际落盘状态（本报告从 disk 实时计算）**：探针对比的最大种子数为 **n={n_contr_max}**（精确符号翻转 p 值下限 {_floor_txt}，**未**跨过 0.05），最小配对 n={n_pair_min}；交叉面板 {_xo_txt}；d=384 面板 {_n384_txt}。**P4MT/P4MP 的新种子尚未全部产出**（已产出的 cell 覆盖 seeds {_cell_seeds_txt}），**「n=6」的统计升级未发生**；相关结论须待补跑后方可作显著性主张。')
    if _pair_ragged:
        A('')
        A(f'> **⚠ 探针各臂的种子数不一致**：最全的 cell 达 n={n_cells_max}，但最强的对比也只配上 n={n_contr_max} 对，最弱的只有 n={n_tree_min} 对——`full_rope` 与 `csa_fixed_rope` 是分别续训的，任一臂未补满，跨臂对比就只能用两臂的交集。因此表中每个 p 值的实际下限是 {_floor_txt}，**不是**按 cell 数算出的 {floor_p_cells:.3f}；未配满的对比在下面按「未配满」标注，其 Δ 仅作方向性表述。')
    A('')
    A('---')
    A('')
    A(f'## P4M 干扰注入探针 {probe_tag}（主结果统计升级）')
    A('')
    if not probe_ok:
        A(f'> 计划 n=6；**实际 n={n_contr_max}**（`distractor.json` 仅含 seeds ' + '/'.join((str(s) for s in sorted({s for c in probe_cells_ for s in c['seeds']}))) + '）。下表的 Δ 与 p 值均基于该实际种子数。')
        A('')
    A('**做法**：P4MT 按 v7 P1L / v10 P3MT 原配方（seq 512、AdamW lr 3e-4、bs 12）把 seeds 0–5 全部置于当前代码语义下（续跑逻辑自动跳过语义仍新的 checkpoint，只有语义陈旧的种子才真正重训）；P4MP 对同一组种子续跑探针（纯 eval，逐 cell 断点续跑，陈旧 cell 自动重测）。种子间训练/评测代码路径与 v10 完全一致。')
    A('')
    if mech_sum:
        _rows_by_v = {}
        for v in V10.P3MT_PAYLOAD['variants']:
            _rv = [r for r in mech_sum.values() if isinstance(r, dict) and r.get('variant') == v and (r.get('seed') is not None) and ('by_len' in r)]
            _cur = [r for r in _rv if r.get('_code') == L.code_stamp()]
            if _cur:
                if len(_cur) < len(_rv):
                    print(f'[v11 report] {v}: {len(_rv) - len(_cur)} by-length record(s) predate the current code semantics — the table uses only the {len(_cur)} current one(s)')
                _rv = _cur
            elif _rv:
                # Fail closed, matching v10: a panel with no record under the
                # current code stamp is excluded from the table and from every
                # conclusion instead of being quoted with a warning marker.
                print(f'[v11 report] {v}: no by-length record carries the current code semantics ({L.code_stamp()}) — EXCLUDED from the table and conclusions ({len(_rv)} stale record(s) left on disk)')
                _rv = []
            _rows_by_v[v] = _one_record_per_seed(_rv, label=v)
        n_by_v = {v: {r['seed'] for r in _rv} for v, _rv in _rows_by_v.items() if _rv}
        if len(n_by_v) > 1:
            _common_seeds = set.intersection(*n_by_v.values())
            if len({frozenset(s) for s in n_by_v.values()}) > 1:
                if _common_seeds:
                    print(f'[v11 report] by-length panel is ragged ({ {v: sorted(s) for v, s in n_by_v.items()} }) — restricting the table to the {len(_common_seeds)}-seed intersection {sorted(_common_seeds)} so every column shares one seed set')
                    for _v in list(_rows_by_v):
                        _rows_by_v[_v] = [r for r in _rows_by_v[_v] if r['seed'] in _common_seeds]
                    n_by_v = {v: {r['seed'] for r in _rv} for v, _rv in _rows_by_v.items() if _rv}
                else:
                    print(f'[v11 report] WARNING: by-length arms share NO seed ({ {v: sorted(s) for v, s in n_by_v.items()} }) — the table below quotes per-arm means over DIFFERENT seed sets and is not a paired comparison')
        A(f'**双臂 by-length 面板**（n={(min((len(s) for s in n_by_v.values())) if n_by_v else 0)}，ratio = PPL@L / PPL@512，seed 平均）：')
        A('')
        A('| variant | PPL@512 | PPL@2048 | PPL@4096 | ratio@4096 |')
        A('|---|---|---|---|---|')
        for v in V10.P3MT_PAYLOAD['variants']:
            rows = _rows_by_v.get(v, [])
            if not rows:
                continue

            def _at(Ln, rows=rows, _v=v):
                cells = L.by_len_cells(rows, Ln)
                ok = [c for c in cells if isinstance(c.get('truncated'), (bool, np.bool_)) and not bool(c.get('truncated'))]
                if (ok if ok else cells) and len(ok if ok else cells) < len(rows):
                    print(f'[v11 report] {_v} L{Ln}: the column mean covers {len(ok if ok else cells)}/{len(rows)} seeds — the rest hold no usable cell at this length (error/truncated cell), so the column is a sub-seed mean')
                if ok:
                    # A mean over a strict subset is not a complete column:
                    # mark it partial so the rendered cell carries `~` too.
                    return (float(np.mean([c['ppl'] for c in ok])), len(ok) != len(rows))
                return (float(np.mean([c['ppl'] for c in cells])), True) if cells else (float('nan'), False)

            def _paired_ratio(rows=rows, _v=v):
                m512, m4096 = ({}, {})
                for r in rows:
                    bl = r.get('by_len')
                    if not isinstance(bl, dict):
                        continue
                    for Ln, mp in ((512, m512), (4096, m4096)):
                        # by_len_cells refuses the ambiguous int/str twin of
                        # one length; a single ambiguous record cannot supply
                        # a defensible paired cell.
                        try:
                            _cells = L.by_len_cells([r], Ln)
                        except ValueError:
                            continue
                        c = _cells[0] if _cells else None
                        if isinstance(c, dict) and isinstance(c.get('truncated'), (bool, np.bool_)) and not bool(c.get('truncated')):
                            mp[r.get('seed')] = float(c['ppl'])
                both = sorted(set(m512) & set(m4096))
                if both and len(both) < len(rows):
                    print(f'[v11 report] {_v} ratio@4096: computed over {len(both)}/{len(rows)} seeds — the rest lack a usable cell at 512 or 4096')
                if not both:
                    return None
                return float(np.mean([m4096[s] / m512[s] for s in both]))

            def _fmt_cell(Ln):
                val, tr = _at(Ln)
                return f'{val:.1f}~' if tr else f'{val:.1f}'
            _p512, _512tr = _at(512)
            _p4096, _4096tr = _at(4096)
            if _512tr or _4096tr:
                ratio = '—（含截断 cell，不可比）'
            else:
                _pr = _paired_ratio()
                ratio = f'×{_pr:.2f}' if _pr is not None and np.isfinite(_pr) else '—'
            A(f'| `{v}` | {_fmt_cell(512)} | {_fmt_cell(2048)} | {_fmt_cell(4096)} | {ratio} |')
        A('')
        A('> 后缀 `~` 表示该列**不是完整的非截断测量**：它可能只含位置受限（abs-PE）的截断 cell（在比列名更短的 span 上评出的分数），也可能只有部分 seed 在该长度有可用 cell；都**不是**完整的长上下文测量值。任何 `~` 行不可用于「外推是否稳健」的结论；RoPE 臂（无位置上限）在同一表里是未被截断的真实长上下文分数，两类不可直接相比。')
    cells = probe.get('cells', [])
    if cells:
        lens = sorted({c['eval_len'] for c in cells})
        rhos = V10.PROBE['rhos']
        arm_order = [('full_rope', 'dense'), ('csa_fixed_rope', 'learned'), ('csa_fixed_rope', 'randidx'), ('csa_fixed_rope', 'allblocks')]
        for Ln in lens:
            n_max = max((c['n'] for c in cells if c['eval_len'] == Ln), default=0)
            A(f'**目标区 PPL（eval_len={Ln}，至多 {n_max} seeds 平均）**：')
            A('')
            A('| 臂 | ' + ' | '.join((f'ρ={r:g}' for r in rhos)) + ' |')
            A('|---|' + '---|' * len(rhos))
            for v, arm in arm_order:
                row = []
                for rho in rhos:
                    m = [c for c in cells if (c['variant'], c['arm'], c['eval_len'], c['rho'], c.get('mode', 'uniform')) == (v, arm, Ln, rho, 'uniform')]
                    row.append(f'{m[0]['mean']:.2f}' if len(m) == 1 else '—')
                    if len(m) > 1:
                        print(f'[report] {v}+{arm} L={Ln} rho={rho}: {len(m)} parameterisations of the cell exist — the table omits the cell (the paired test refuses it too)')
                A(f'| `{v}`+{arm} | ' + ' | '.join(row) + ' |')
            A('')
    contr = probe.get('contrasts', {})
    if contr:
        A('**配对检验（exact sign-flip，Δ = 对照臂 − 学习选择臂）：**')
        A('')
        A('| 比较 | n | Δ mean±std | p (exact) | p_Holm |')
        A('|---|---|---|---|---|')
        for k, v in contr.items():
            _tag_n = f'{v['n']}' if v['n'] >= n_cells_max else f'{v['n']}（未配满，cell n={n_cells_max}）'
            A(f'| {k} | {_tag_n} | {v['mean']:+.2f} ± {v.get('std', 0):.2f} | {v['p_exact_signflip']:.3f} | {v.get('p_holm') if v.get('p_holm') is not None else '—'} |')
        A('')
        _hm = probe.get('holm_exploratory') or {}
        if isinstance(_hm, dict) and _hm.get('family_min_attainable_p_holm') is not None:
            _floor = _hm.get('family_min_attainable_p_holm')
            A(f'**族级分辨率**：声明槽位 m={_hm.get("declared_slots")}，n_nonzero_max={_hm.get("n_effective_max")}；该族最小可达 Holm p = {_floor:.4g}。'
              + ('⚠ 该值 > α=0.05：**整个族在当前种子数下不可能拒绝任何比较**——p_Holm=1.0 是分辨率上限，不是零效应。' if _hm.get('family_resolution_limited') else '该值 ≤ α，族内至少有一个比较在分辨率上可达显著。'))
            A('')
        A('> **检验假设边界**：精确符号翻转的尖锐零假设是「每个种子的配对差符号关于 0 对称」；同 seed/数据顺序/评测行/腐坏网格只是控制，不提供随机分配意义上的交换性。p 是 seed-level，不是 token/window-level；|mean|>std 只作稳定性诊断，不是显著性判据。')
        A('')
        _gm = st.get('global_multiplicity') or {}
        if isinstance(_gm, dict) and _gm.get('m'):
            A(f'**跨面板多重性**：本报告显示的全部 p 值 m={_gm.get("m")}；原始 p<0.05 {_gm.get("n_raw_significant", 0)} 个；BH-FDR q<0.05 {_gm.get("n_bh_rejected", 0)} 个；Bonferroni p<0.05 {_gm.get("n_bonferroni_significant", 0)} 个；无有效 p {_gm.get("n_untestable", 0)} 个（计入族大小，p 槽位=1）。跨面板引用必须按该全局视图措辞；族内 Holm 不能替代它。')
            A('')
        n6 = [v for v in contr.values() if _floor_n(v) >= 6]
        if n6:
            sig = [v for v in n6 if v.get('p_holm') is not None and v.get('p_holm') < 0.05]
            _weakest = min((_floor_n(v) for v in n6))
            floor_p_weakest = L.signflip_p_floor(_weakest)
            if floor_p_tree >= 0.05:
                _tree_txt = f'本面板最弱的对比仍有 n={n_tree_min}，其下限为 {floor_p_tree:.3f}，跨不过 0.05——因此本报告的一切显著性主张只对上面的 n>={_weakest} 行成立，凡引用最弱对比（n={n_tree_min}）的段落一律按效应量 + 方向同向性表述。'
            else:
                _tree_txt = f'本面板最弱的对比也有 n={n_tree_min}，其下限为 {floor_p_tree:.3f}，已可跨过 0.05——显著性主张按各对比自身的配对 n 成立。'
            A(f'**统计读法**：n>={_weakest} 的格子共 {len(n6)} 个，其中 p<0.05 的 {len(sig)} 个（精确符号翻转在 n={_weakest} 的下限为 {floor_p_weakest:.3f}）——注意这是**这些格子自己**的分辨率，不是整个面板的：{_tree_txt}p≥0.05 的格子同样不作显著性主张。')
            A('')
        else:
            A(f'**统计读法**：本面板实际最大 n={n_contr_max}，精确符号翻转的 p 值下限为 {_floor_txt}，**无法**在该种子数下跨过 0.05。因此下文所有 Δ 一律按效应量 + 方向同向性表述，不作显著性主张；p 值仅作分辨率下限的记录。')
            A('')

    def _rng(tag):
        _lo, _hi, _nonf = L.finite_range(((k, v.get('mean')) for k, v in contr.items() if tag in k))
        if _nonf:
            print(f'[v11 report] WARNING: {len(_nonf)} contrast(s) in {tag!r} carry a non-finite mean and are excluded from the reported range: {sorted(_nonf)[:3]}')
        return None if _lo is None else (_lo, _hi)

    def _fmt(r, nd=1):
        return 'n/a' if not r else f'{r[0]:+.{nd}f}~{r[1]:+.{nd}f}'

    def _all_sig(tag, alpha=0.05):
        _vs = [(k, v) for k, v in contr.items() if tag in k]
        if not _vs:
            return False
        return all((v.get('mean', 0) > 0 and L.reportable_claim(v, family_size=len(contr), alpha=alpha, min_n=6, require_holm=True)['allowed'] for _k, v in _vs))
    dn, ab, ri = (_rng('dense'), _rng('allblocks'), _rng('randidx'))
    ri_sig = _all_sig('randidx')
    ri_all_pos = bool(ri) and ri[0] > 0.0
    if ri_sig:
        _ri_txt = ('randidx 全线更差且各对照格均达 p<0.05：learned 与控制臂存在**系统级**差异（统计显著——n≥6、原始 p、Holm 通过；稳定性见 mean/std 列，|mean|>std 只作稳定性诊断）。'
                   '但 randidx 是固定确定性哈希、allblocks 改变读取范围/STE 先验、dense 改变表示与容量，因此该差异**不能归因于「学习检索质量」这一单一机制**。')
    elif ri_all_pos:
        _ri_txt = ('randidx 全线更差但并非各对照格都达 p<0.05：方向一致，但按当前分辨率只能作方向性表述；不能写成「学习检索有独立贡献」。')
    else:
        _ri_txt = ('randidx 至少在一格与 learned 相当或更优：**不能**用这组对照支持「学习检索滤噪」的机制主张；'
                   '同时也不能反推「抗噪性来自稀疏归纳偏置」——两者都不是单变量隔离。')
    if contr:
        A(f'**系统级对比读数（区间实时算自上方配对检验，n={n_contr_max}，Δ = 对照臂 − 学习选择臂；不是单因素机制归因）：**dense−learned Δ {_fmt(dn)} PPL，allblocks−learned Δ {_fmt(ab)} PPL，randidx−learned Δ {_fmt(ri)} PPL——' + _ri_txt + (f'（统计分辨率：本段引用的对比中，最全的为 n={n_contr_max}、最弱的仅 n={n_tree_min}，精确符号翻转 p 值下限因此是 {_floor_txt}，**未**跨过 0.05——上述读法只作方向性表述。）' if not probe_ok else '') + (f'（统计分辨率：本段引用的是 n={n_tree_min}–{n_contr_max} 的对比，最弱者下限 {floor_p_tree:.3f}；最弱一格仅 n={n_tree_min}，其分辨率仍不足以支撑显著性主张。）' if probe_ok and _pair_ragged else ''))
        A('')
        A('> **归因边界**：直接机制证据需要 `audit_gates.py selection` 的 selection-attribution 工件（recall/mass vs 依赖 oracle）；当前仓库没有该工件，因此本节只能读作系统级臂间差异。另注：本节的 `randidx` 对比是**测试时干预**（把已训练模型的选择器换成固定哈希）；从头训练的随机/全块选择器对照由 v10 P3MTC（`csa_fixed_rope_randidx` / `_allblocks`）提供，本节不把它当作「学习检索有独立贡献」的证据。')
        A('')
    else:
        A('**系统级对比读数**：`analysis_v11/stats.json` 的 `probe.contrasts` 为空，因此 dense/allblocks/randidx 相对 learned 的 Δ 区间**无数据**，本轮不给出读法。这不是「无差异」——是**未测量**。')
        A('')
    A('---')
    A('')
    A(f'## P4S/P4F 交叉点标度读数 {_xo_txt}（d=384 full 臂对齐）')
    A('')
    A('**判据**（与 v10 的预声明分析判据一致；该判据不是冻结预注册）：seed 均值差距轨迹 ±1 点平滑后首次转正且不再回穿的 eval 步；窗内未交叉记删失。')
    A('')
    A('| 规模 | 面板 | seeds | 交叉步（seed 均值轨迹） | 交叉 token | 状态 |')
    A('|---|---|---|---|---|---|')
    for label, v in xo.items():
        if v.get('status') != 'ok':
            A(f'| {label} | `{v['outdir']}` | — | — | — | 数据缺失 |')
            continue
        n = len(v['seeds'])
        _ntag = f'{n}（重构，非独立种子）' if label in _xo_recon else f'{n}'
        if v['mean_crossed']:
            _tok = f'{v['mean_crossover_tokens'] / 1000000.0:.1f}M' if 'mean_crossover_tokens' in v else 'n/a'
            A(f'| d={v['d']}/{v['n_layers']}L | `{v['outdir']}` | {_ntag} | {v['mean_crossover_step']:g} | {_tok} | 已交叉 |')
        else:
            _stps = v['mean_traj']['steps']
            if not _stps:
                A(f'| d={v['d']}/{v['n_layers']}L | `{v['outdir']}` | {_ntag} | — | — | 无公共 eval 步 |')
                continue
            last = _stps[-1]
            _cbeg = f'> {last * v['tokens_per_step'] / 1000000.0:.1f}M' if v.get('tokens_per_step') else '(tokens/step unknown)'
            A(f'| d={v['d']}/{v['n_layers']}L | `{v['outdir']}` | {_ntag} | > {last:g} | {_cbeg} | 删失 |')
    A('')
    ok = [v for v in xo.values() if v.get('status') == 'ok']
    if ok:
        A('逐种子交叉步：')
        A('')
        for label, v in xo.items():
            if v.get('status') != 'ok':
                continue
            parts = []
            for s, ps in sorted(v['per_seed'].items()):
                parts.append(f's{s}: {ps['crossover_step']:g}{('' if ps['crossed'] else '（删失）')}')
            A(f'- d={v['d']}: ' + '；'.join(parts))
        A('')
    _xo256 = xo.get('d256_L6') or next((v for v in xo.values() if v.get('d') == 256), {})
    _xo256_recon = bool(_xo256.get('excluded_reconstructed')) or any(((_xo256.get('per_seed_synth') or {}).get(str(s)) for s in _xo256.get('seeds', [])))
    _synth_all = V10._panel_synth_seeds('results_lm_v3_long')
    if _xo256_recon or _synth_all:
        _ss_txt = (f'（存在 reconstructed seed(s): {', '.join(_synth_all[:6])}{'…' if len(_synth_all) > 6 else ''}）' if _synth_all else '')
        A('**注意**：d=256 面板含 `synthesized` 重构记录' + _ss_txt + '；凡依赖这些 seed 的逐种子轨迹、seed 均值轨迹与交叉点拟合均已剔除（拟合状态为 `reconstruction_only`），因此该规模没有可独立复核的交叉点，本节不引用重构数值。')
    elif _synth_all is None:
        A('**注意**：无法读取 d=256 面板的 `summary.json` 来确认是否存在重构记录——该面板的重构状态是「未知」，不得写成「不含重构记录」。')
    elif _xo256.get('status') == 'ok':
        A('**注意**：d=256 面板（`results_lm_v3_long`）的 summary.json 不含 `synthesized` 记录，逐种子交叉步与 seed 均值轨迹同为有效读数。')
    A('')
    if fit:
        if fit.get('status') != 'ok' or 'slope' not in fit:
            _why = '; '.join(fit.get('reasons') or [fit.get('note', 'no slope')])
            A(f'**趋势拟合：被拒绝**（status={fit.get("status")}）。{_why}。因此本版**不报告** log-log 斜率或幂律。')
            A('')
        else:
            _ci = fit.get('ci')
            _citxt = f'，95% CI [{_ci[0]:.2f}, {_ci[1]:.2f}]' if isinstance(_ci, (list, tuple)) and len(_ci) == 2 else ''
            _ptxt = f'，p={fit["p"]:.3f}' if isinstance(fit.get('p'), (int, float)) else ''
            _vol = fit.get('volume_ratio')
            A(f'**趋势拟合（描述性，非幂律主张）**：{fit.get("n_points")} 个去重后的规模点，'
              f'log10(交叉 token) ~ log10(d) 斜率 {fit["slope"]:.2f}{_citxt}{_ptxt}；训练量比 {_vol:.2f}（要求 ≤1.25）。')
            A('')
    if scale384:
        A(f'**d=384 面板（P4F 后，实际 {_n384_txt}）：**')
        A('')
        A('| variant | PPL pooled (`exp(ΣNLL/Σtok)`) | PPL seed mean±std | median [IQR] | n |')
        A('|---|---|---|---|---|')
        for v, p in scale384.items():
            _pool = p.get('ppl_pooled')
            _pool_txt = f'{_pool:.2f}' if isinstance(_pool, (int, float)) and np.isfinite(_pool) else '—（缺 NLL/token）'
            _med = p.get('ppl_median')
            _iqr = p.get('ppl_iqr')
            _med_txt = (f'{_med:.2f} [{_iqr[0]:.2f}, {_iqr[1]:.2f}]'
                        if isinstance(_med, (int, float)) and isinstance(_iqr, (list, tuple)) and len(_iqr) == 2 else '—')
            A(f'| `{v}` | {_pool_txt} | {_fmt_pm(p)} | {_med_txt} | {p['n']} |')
        A('')
        A('| 比较 | n | Δ mean±std | p (exact) | p_Holm |')
        A('|---|---|---|---|---|')
        for k, v in comp.items():
            if 'omitted' in v:
                A(f'| {k} | 0 | —（{v['omitted']}） | — | — |')
                continue
            A(f'| {k} | {v['n']} | {v['mean']:+.2f} ± {v.get('std', 0):.2f} | {v['p_exact_signflip']:.3f} | {v.get('p_holm') if v.get('p_holm') is not None else '—'} |')
        A('')
    A('---')
    A('')
    A('## 落盘产物的代码语义溯源')
    A('')
    A('上表每一个 PPL 都是**测量值**，但它们不是在同一天由同一版代码测出来的。训练记录把代码语义连同超参写进 `run_cfg` 指纹（尾部 `_cs{CODE_SEMANTICS}`）；`result_is_current` 只认指纹与当前戳一致的记录，缺戳的记录一律按**陈旧**处理并重算——这是保守方向，宁可重跑也不静默复用。')
    A('')
    A(f'**当前戳：`{L.code_stamp()}`。** 全仓库 `results_*/summary.json` 共 {_prov_total} 条记录，其中 {_prov_synth} 条是 `synthesized`（从旧 `aggregate.json` 重建，无权重、无 PPL 之外的信息）；{_prov_measured} 条实测记录（`ppl` 可用）中带代码戳的为 **{_prov_stamped}** （{_prov_pct:.1f}%），无戳 {_prov_unstamped} 条。')
    A('')
    if _prov_stamped == 0 and _prov_measured:
        A('> **⚠ 本仓库全部实测记录均无代码戳。** 这些面板产生于戳建立之前，因此**无法仅凭落盘产物证明**它们由与当前代码语义一致的代码测得。这不等于数字有误——各面板与其 `analysis_*/`、`REPORT_*.md` 内部自洽，且本报告是由 `results_*/` 实时重算得到——但任何「结果由当前代码复现」的主张都**没有工件层面的依据**。要让某个面板获得这一保证，必须让它重跑一次（续跑逻辑会自动重跑缺戳的 cell）。')
    else:
        A(f'> **⚠ {_prov_unstamped} 条实测记录无代码戳**，续跑逻辑会把它们判为陈旧并重算。下表逐面板列出覆盖率；未达 100% 的面板在重跑完成前不能主张「与当前代码语义一致」。')
    A('')
    A('| 面板 | 记录数 | 实测 | 带戳 | 重建 | 溯源状态 |')
    A('|---|---|---|---|---|---|')
    for _name, _t, _m, _s, _sy in _prov_panels:
        _st_txt = '已认证' if _m and _s == _m else '全部无戳' if _s == 0 else f'{_s}/{_m}'
        A(f'| `{_name}/` | {_t} | {_m} | {_s} | {_sy} | {_st_txt} |')
    for _name, _err in _prov_unreadable:
        A(f'| `{_name}/` | — | — | — | — | **无法解析**（{_err}） |')
    A('')
    if _prov_unreadable:
        A(f'> **⚠ 上表有 {len(_prov_unreadable)} 个面板无法解析**，其记录数未计入下方汇总。这些面板的溯源状态**未知**（不是「无戳」），在重新解析成功前不能假定它们与任何代码语义一致。')
        A('')
    A('重建记录（`synthesized`）的 PPL 是从更早的表里抄来的，没有权重支撑，本报告的配对与聚合都已在读取时把它们剔出——它们不会进入任何Δ、n 或 p 值。上面把它们单独计一列，是为了让「这条记录存在」与「这条记录是一次测量」不再被混为一谈。')
    A('')
    A('---')
    A('')
    A('> **效率口径（review 12, issue 14）**：本报告不给出效率结论；解析 FLOPs 只含 attention 项，dense/CSA 的实现路径不同。端到端 prefill/prefix-prefill/峰值显存仅在 v7 报告的 `Measured efficiency` 节实测（真实 checkpoint、同实现），energy 未测；任何吞吐/延迟主张须另做同 kernel 测量。')
    A('')
    A('## 产物清单')
    A('')
    A('| 路径 | 内容 |')
    A('|---|---|')

    def _n_seeds_of(_outdir, _variants=None):
        try:
            with open(os.path.join(REPO, _outdir, 'summary.json'), encoding='utf-8') as _jf:
                _s = json.load(_jf)
        except Exception:
            return None
        if not isinstance(_s, dict):
            return None
        _sd = {}
        for _rk, _r in _s.items():
            if isinstance(_r, dict) and 'seed' in _r and _r.get('variant') and L.ppl_is_usable(_r.get('ppl')) and (not _r.get('synthesized')):
                _rv = L._record_variant_name(_r, _rk)
                if _rv is None:
                    continue
                if _variants is not None and _rv not in _variants:
                    continue
                # Normalise the seed identity so 0 and "0" do not count as two
                # independent seeds in the displayed n.
                _si = L._as_seed_int(_r['seed'])
                if _si is not None:
                    _sd.setdefault(_rv, set()).add(_si)
        _ns = [len(x) for x in _sd.values()]
        return (min(_ns), max(_ns)) if _ns else None

    def _n_txt(_outdir, _target, _variants=None):
        _n = _n_seeds_of(_outdir, _variants)
        if _n is None:
            return f'n=?→{_target}'
        if _n[0] == _n[1]:
            return f'n={_n[0]}' if _n[0] == _target else f'n={_n[0]}（目标 {_target}，未完成）'
        return f'n={_n[0]}–{_n[1]}（目标 {_target}）'
    A(f'| `results_v10_mech/` | P4MT 追加 seeds 3–5 权重与 by-length 行 + P4MP 探针 cell（`distractor.json`，实际 n={n_contr_max}） |')
    A(f'| `results_lm_v10_scale_s/` | P4S：d=128/4L 面板 {_n_txt('results_lm_v10_scale_s', 4)} |')
    A(f'| `results_lm_v10_scale_l/` | P4S：d=512/10L 面板 {_n_txt('results_lm_v10_scale_l', 4)} |')
    A(f'| `results_lm_v5_scale/` | P4F：d=384 `csa_fixed`/`full` 臂 {_n_txt('results_lm_v5_scale', 4, ('csa_fixed', 'full'))} |')
    A(f'| `analysis_v11/stats.json` | n={n_contr_max} 探针对比、交叉定位（{_xo_txt}）、配对检验 |')
    A('| `v11_supp.py` | 本阶段驱动（smoke/phase/analysis/report，可断点续跑） |')
    A('')
    L.atomic_write_text(out, '\n'.join(lines) + '\n')
    RP.finalize_report(out, study="v11", stats_path=stats_p, repo_root=REPO)
    print(f'[v11 report] wrote {out}')
    return out

def git_push(msg):
    if os.environ.get('V11_NO_PUSH'):
        print(f'[git] push skipped (V11_NO_PUSH): {msg}')
        return True
    return V.git_push(msg)

def schedule_shutdown(delay_s=120):
    if os.environ.get('V11_NO_SHUTDOWN'):
        print('[v11] shutdown suppressed (V11_NO_SHUTDOWN)')
        return
    subprocess.Popen(['bash', '-c', f'sleep {delay_s}; shutdown -h now'], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'[v11] instance shuts down in {delay_s}s.')

def run_full():
    import atexit
    atexit.register(lambda: sys.stdout.flush())
    guard = make_guard()
    guard.report()
    print(f'[v11] headroom {max(guard.headroom_hours(), 0.0):.2f} h left (booked {guard.state['booked_seconds'] / 3600:.2f} h)')
    git_push('v11: supplementary driver (probe n=6 + crossover panels n=4 + d384 full-arm seed completion)')
    import par
    _ctx = par.resolve_ctx(label='v11')
    all_ok = True
    for pname, _kind, _payload, _seeds in PHASES:
        rem = guard.headroom_hours()
        if rem < 0.4166666666666667:
            print(f'[v11] stopping before {pname}: headroom exhausted ({rem:.2f} h usable under the run cap) — earlier phases did not complete; re-run to resume')
            all_ok = False
            break
        if not V.cuda_healthy():
            print(f'[v11] CUDA context poisoned before {pname} — aborting (re-run resumes).')
            all_ok = False
            break
        print(f'\n===== v11 phase {pname} =====')
        try:
            run_phase(pname, guard, par=_ctx)
        except Exception:
            traceback.print_exc()
            all_ok = False
        all_ok &= git_push(f'v11: phase {pname} results')
    try:
        build_report()
    except Exception:
        traceback.print_exc()
        all_ok = False
    all_ok &= git_push('v11: stats + REPORT_v11.md (analysis_v11)')
    guard.report()
    if all_ok:
        print('\n[v11] ALL PHASES DONE.')
    else:
        print('\n[v11] INCOMPLETE — not every planned phase ran cleanly; re-run to resume (checkpoints allow resume).')
    schedule_shutdown(120 if all_ok else 2400)
    if not all_ok:
        sys.exit(1)

def run_smoke():
    print('[smoke] 1) tiny P4MT train + probe roundtrip (seed 9, 30 steps)')
    import shutil
    shutil.rmtree('results_smoke_v11', ignore_errors=True)
    payload = dict(P4MT_CFG(), outdir='results_smoke_v11', variants=['csa_fixed_rope'], seeds=[9], steps=30, eval_lens=[512, 1024])
    run_p4mt(payload, guard=None, label='v11 smoke', par=False)
    pcfg = dict(V10.PROBE, outdir='results_smoke_v11', ckpt_dir='results_smoke_v11/ckpt', summary='results_smoke_v11/distractor.json', variants=['csa_fixed_rope'], seeds=[9], eval_lens=[1024], rhos=[0.0, 0.5], n_seq=4, chunk=2)
    s = V10.run_probe(pcfg, guard=None, label='v11 smoke', par=False)
    got = {(r['arm'], r['rho']) for r in s.values()}
    want = {('learned', 0.0), ('learned', 0.5), ('randidx', 0.0), ('randidx', 0.5), ('allblocks', 0.0), ('allblocks', 0.5)}
    if not (want <= got):
        raise AssertionError(f'probe cells missing: {want - got}')
    print(f'  probe roundtrip OK ({len(s)} cells)')
    shutil.rmtree('results_smoke_v11', ignore_errors=True)
    print('[smoke] 2) zero-GPU analysis/report on current artifacts (scratch outputs, real artifacts untouched)')
    build_report(out='results_smoke_v11/REPORT_v11.md', stats_p='results_smoke_v11/stats.json')
    shutil.rmtree('results_smoke_v11', ignore_errors=True)
    print('\n[smoke] PASSED')
if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    _MODES = ('full', 'smoke', 'analysis', 'report', 'phase')
    if mode in ('-h', '--help', 'help'):
        print(__doc__ or f"[v11] modes: {_MODES} (no argument means 'full')")
        raise SystemExit(0)
    if mode not in _MODES:
        print(f"[v11] unknown mode {mode!r}; expected one of {_MODES} (no argument means 'full').  Refusing to start a run.")
        raise SystemExit(2)
    if mode == 'phase' and len(sys.argv) < 3:
        print(f"[v11] mode 'phase' needs a phase name, e.g. `python v11_supp.py phase P4MT`.  Available: {[p[0] for p in PHASES]}")
        raise SystemExit(2)
    print(f'[v11] mode={mode} repo={REPO} device={DEVICE} ({(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')})')
    try:
        if mode == 'smoke':
            run_smoke()
        elif mode == 'analysis':
            v11_analysis()
        elif mode == 'report':
            build_report()
        elif mode == 'phase':
            run_phase(sys.argv[2], make_guard())
            git_push(f'v11: phase {sys.argv[2]} results')
        else:
            run_full()
    except Exception:
        traceback.print_exc()
        try:
            git_push('v11: PARTIAL — interrupted, see log (re-run resumes)')
        except Exception:
            traceback.print_exc()
        if mode == 'full':
            schedule_shutdown(2400)
        sys.exit(1)
