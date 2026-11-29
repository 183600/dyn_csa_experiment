#!/usr/bin/env python3
import gc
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
import v8_supp as V8
import report_provenance as RP
V = V8.V
L = V8.L
REPO = V8.REPO
DEVICE = L.DEVICE
import torch.utils.checkpoint as _ckpt
_V9_CKPT = {'on': False}
_CKPT_PATCHED = False
_orig_block_forward = None
_orig_blockrope_forward = None

def _v9_block_forward(self, x):
    if _V9_CKPT['on'] and self.training and torch.is_grad_enabled() and x.requires_grad:
        _acfg = self.attn.cfg
        if getattr(_acfg, 'dynamic', False) or getattr(_acfg, 'chunking', 'fixed') != 'fixed':
            raise RuntimeError(f'gradient checkpointing under _V9_CKPT is only enabled for fixed-chunking, non-dynamic arms (got chunking={getattr(_acfg, 'chunking', None)!r}, dynamic={getattr(_acfg, 'dynamic', None)!r}); dynamic arms would recompute a different gate state in backward')
        return _ckpt.checkpoint(_orig_block_forward, self, x, use_reentrant=False, preserve_rng_state=True)
    return _orig_block_forward(self, x)

def _v9_blockrope_forward(self, x):
    if _V9_CKPT['on'] and self.training and torch.is_grad_enabled() and x.requires_grad:
        _acfg = self.attn.cfg
        if getattr(_acfg, 'dynamic', False) or getattr(_acfg, 'chunking', 'fixed') != 'fixed':
            raise RuntimeError(f'gradient checkpointing under _V9_CKPT is only enabled for fixed-chunking, non-dynamic arms (got chunking={getattr(_acfg, 'chunking', None)!r}, dynamic={getattr(_acfg, 'dynamic', None)!r}); dynamic arms would recompute a different gate state in backward')
        return _ckpt.checkpoint(_orig_blockrope_forward, self, x, use_reentrant=False, preserve_rng_state=True)
    return _orig_blockrope_forward(self, x)

def _install_ckpt_patch():
    global _CKPT_PATCHED, _orig_block_forward, _orig_blockrope_forward
    if _CKPT_PATCHED:
        return
    _orig_block_forward = L.Block.forward
    _orig_blockrope_forward = V.BlockRoPE.forward
    L.Block.forward = _v9_block_forward
    V.BlockRoPE.forward = _v9_blockrope_forward
    _CKPT_PATCHED = True
RUN_CAP_V9 = dict(L.RUN_CAP)


def _cap_hours(_name, _default):
    try:
        _v = float(os.environ.get(_name, _default))
    except (TypeError, ValueError, OverflowError):
        raise SystemExit(f'[driver] {_name}={os.environ.get(_name)!r} is not a number — set it to finite hours (or unset it for the default)') from None
    if not (_v == _v) or _v in (float('inf'), float('-inf')) or _v <= 0:
        raise SystemExit(f'[driver] {_name}={os.environ.get(_name)!r} must be a positive finite number of hours')
    return _v

RUN_CAP_V9.update(total_hours=_cap_hours('V9_CAP_HOURS', 10.416666666666668), state_path='run_time_state_v9.json', already_hours=0.0)

def make_guard():
    g = L.TimeGuard(RUN_CAP_V9)
    if not g.state.get('sps_by_class'):
        for src in ('run_time_state_v8.json', 'run_time_state_v7.json'):
            if os.path.exists(src):
                try:
                    with open(src, encoding='utf-8') as _jf:
                        st = json.load(_jf)
                    if not isinstance(st, dict):
                        print(f'[v9] NOTE: {src} is not a JSON object — leaving calibration unread')
                        continue
                    sbc = st.get('sps_by_class') or {}
                    norm = st.get('norm_sps')
                    if not sbc and norm is None:
                        print(f'[v9] NOTE: {src} holds no calibration data — leaving the guard uncalibrated rather than recording an empty calibration')
                        continue
                    g.state['sps_by_class'] = sbc
                    g.state['norm_sps'] = norm
                    g._save()
                    print(f'[v9] TimeGuard calibrated from {src}')
                    break
                except Exception as e:
                    print(f'[v9] WARNING: cannot read {src} ({type(e).__name__}: {e}) — this run starts UNCALIBRATED (the first admission uses the conservative default)')
    return g
P2T_CFG = dict(L.RUN, outdir='results_lm_v9_seq2k', seq_len=2048, batch_size=1, steps=1500, variants=['csa_fixed_topk8', 'csa_fixed_topk32', 'csa_fixed_topk128', 'csa_fixed_topk512', 'csa_fix_m1'])
P2S3_CFG = dict(V8.P2R_CFG)
PHASES = [('P2T', P2T_CFG, [0, 1]), ('P2S3', P2S3_CFG, [2])]

def run_phase(name, guard, par=None):
    _install_ckpt_patch()
    import par as _par
    _ctx = _par.resolve_ctx(par, label=f'v9 {name}')
    for pname, cfg, seeds in PHASES:
        if pname != name:
            continue
        if isinstance(_ctx, dict):
            _ctx = dict(_ctx, module='v9_supp', ckpt_install=True, ckpt_flag=bool(_ctx.get('ckpt_flag')) or pname == 'P2T')
        _V9_CKPT['on'] = pname == 'P2T'
        try:
            s, _a = L.run(cfg, seeds=seeds, guard=guard, label=f'v9 {pname}', par=_ctx)
        finally:
            _V9_CKPT['on'] = False
        return s
    raise SystemExit(f'unknown phase {name}')

def _ppl_by_seed(outdir, full=False):
    return L.ppl_by_seed(outdir, full=full, require_code=True)

def _paired_records(outdir):
    return L.ppl_by_seed(outdir, full=True, require_code=True)

def _seed_counts(panel, a, b, missing=()):

    def _one(v):
        if v in panel and panel[v]:
            return f'`{v}`: seeds {sorted(panel[v])}'
        if v in panel or v in missing:
            return f'`{v}`: no usable seed'
        return f'`{v}`: not in panel'
    return _one(a) + ' vs ' + _one(b)

def add_paired(comparisons, name, panel, a, b, *, who='', outdir=None):

    def _omit(reason):
        print(f'[stats] {who}{name}: comparison OMITTED — {reason}')
        comparisons[name] = {'omitted': reason, 'n': 0}
        return None
    if not panel and outdir is None:
        return _omit('no measurable record in the panel — every record was unmeasured (error / no ppl) or a `synthesized` reconstruction, so none is an independent observation')
    empty = [v for v in (a, b) if v in panel and (not panel[v])]
    if empty:
        return _omit('no measurable seed for ' + ', '.join((f'`{v}`' for v in empty)) + ' (every record was unmeasured or a `synthesized` reconstruction, so none is an independent observation)')
    missing = [v for v in (a, b) if v not in panel]
    if missing:
        _other = [v for v in (a, b) if v in panel and panel[v]]
        _pairtxt = _seed_counts(panel, a, b, missing) if _other else None
        if outdir is not None:
            pres = L.format_variant_presence(L.variant_presence(outdir), missing)
            if pres is not None:
                if not panel:
                    return _omit('no measurable record in the panel — none is an independent observation; ' + pres)
                return _omit(pres if _pairtxt is None else f'{pres}; no seed is shared — {_pairtxt}')
        if _pairtxt is not None:
            return _omit(f'variant(s) {missing} have no measurable record, and no seed is shared — {_pairtxt}')
        return _omit(f'variant(s) {missing} absent from the panel')
    common = sorted(set(panel[a]) & set(panel[b]))
    if not common:
        return _omit(f'`{a}` and `{b}` share no seed ({len(panel[a])} vs {len(panel[b])} seeds)')
    # Pairing is per seed, but a family must not span run configurations:
    # seed 0 from cfgA and seed 1 from cfgB are not two independent observations
    # of one controlled contrast.  Keep the largest/current config group.
    _cfg_groups = {}
    for _s in common:
        _cfg_groups.setdefault((V8._cfg_key(panel[a][_s].get('run_cfg')),
                                V8._cfg_key(panel[b][_s].get('run_cfg'))), []).append(_s)
    if len(_cfg_groups) > 1:
        _cur_sfx = f'_cs{V.CKPT_CODE}' if V.CKPT_CODE else None

        def _cfg_rank(kv):
            _ca, _cb = kv[0]
            _pairable = (isinstance(_ca, str) and isinstance(_cb, str)
                         and bool(_ca) and bool(_cb) and _ca == _cb)
            _current = (_pairable and _cur_sfx is not None
                        and _ca.endswith(_cur_sfx) and _cb.endswith(_cur_sfx))
            return (not _pairable, not _current, -len(kv[1]), str(kv[0]))

        _ranked = sorted(_cfg_groups.items(), key=_cfg_rank)
        common = _ranked[0][1]
        print(f'[stats] {who}{name}: paired seeds span {len(_cfg_groups)} run_cfg groups — keeping only the largest/current group ({len(common)} seed(s)) instead of pooling configurations')
    dl, skipped, unstamped, why = ([], [], 0, set())
    _a_vals, _b_vals = [], []
    _cur_code = L.code_stamp()
    _n_stale = 0
    for s in common:
        ra, rb = (panel[a][s], panel[b][s])
        unstamped += (ra.get('run_cfg') is None) + (rb.get('run_cfg') is None)
        # A record whose measurement semantics predate the current code must
        # not enter a paired statistic merely because both arms are equally
        # old: the comparison would be internally paired but externally stale.
        if ((ra.get('_code') is not None and ra['_code'] != _cur_code)
                or (rb.get('_code') is not None and rb['_code'] != _cur_code)):
            _n_stale += 1
            why.add('stale code semantics')
            skipped.append(s)
            continue
        reason = L.pair_reason(ra, rb)
        if reason:
            why.add(reason)
            skipped.append(s)
            continue
        dl.append(ra['ppl'] - rb['ppl'])
        _a_vals.append(ra['ppl'])
        _b_vals.append(rb['ppl'])
    if skipped:
        print(f'[stats] {who}{name}: {len(skipped)}/{len(common)} seed(s) NOT paired — {sorted(why)}; excluded from the test')
    if not dl:
        return _omit(f'no seed survived the run_cfg/steps checks ({len(common)} shared, {len(skipped)} rejected: {sorted(why)})')
    res = V.exact_sign_permutation(dl)
    # Review 12: carry the sign-test assumption boundary and the sensitivity
    # readouts (sign split, paired/unpaired bootstrap, Wilcoxon) with the
    # published contrast; they were computed by exp_lib but never serialized.
    _rob = L.paired_effect_stats(dl, with_values=_a_vals, without_values=_b_vals)
    res.update({_k: _rob.get(_k) for _k in (
        'n_nonzero', 'p_floor', 'sign_counts', 'p_wilcoxon',
        'p_wilcoxon_method', 'ci95_paired_bootstrap',
        'ci95_unpaired_bootstrap', 'unit', 'assumption', 'effect_vs_noise',
        'resolution_limited', 'underpowered', 'within_seed_noise',
        'significant', 'cohens_dz', 'ci95_low', 'ci95_high')})
    res['seeds'] = [s for s in common if s not in set(skipped)]
    res['n_skipped_config_mismatch'] = len(skipped)
    res['n_unstamped'] = unstamped
    res['n_stale_code_excluded'] = _n_stale
    # Training-objective disclosure (review 12, issue 4): same run_cfg does
    # not imply same loss/optimizer objective.  This is a disclosure, not a
    # pairing rejection: dense-vs-sparse remains a valid system-level
    # comparison, just not an isolated-mechanism one.
    _objs = sorted({L.objective_reason(panel[a][s], panel[b][s]) for s in res['seeds']})
    _obj_bad = [x for x in _objs if x and x.startswith('objective differs')]
    _obj_unknown = [x for x in _objs if x and x.startswith('unverifiable')]
    res['objective_matched'] = (False if _obj_bad else (None if _obj_unknown else True))
    res['objective_differences'] = _obj_bad or _obj_unknown
    if _obj_bad:
        print(f'[stats] {who}{name}: objective differs ({'; '.join(_obj_bad)}) — system-level contrast only, not an isolated mechanism claim')
    # Parameter-control disclosure (the same 1% gate `methodology_audit`
    # applies to the declared design tables): a paired contrast whose arms
    # differ in total parameter count is capacity-confounded and may only be
    # quoted as a system-level difference, never as an isolated mechanism
    # claim.  The fields travel with the stats record so reports can label it.
    _pc = L.paired_param_control([panel[a][s] for s in res['seeds']],
                                 [panel[b][s] for s in res['seeds']])
    res.update(_pc)
    if (_pc.get('param_controlled') is False or (isinstance(_pc.get('param_controlled'), np.bool_) and bool(_pc.get('param_controlled')) == False)):
        print(f'[stats] {who}{name}: arms differ in total parameters by {100.0 * _pc["param_rel_diff"]:.1f}% '
              f'({_pc["params_a"]:,} vs {_pc["params_b"]:,}) — capacity-confounded: system-level difference only, '
              'not an isolated mechanism claim')
    elif _pc.get('param_controlled') is None:
        print(f'[stats] {who}{name}: parameter counts unverifiable on the paired records — param control not established (label as system-level unless a matched arm exists)')
    comparisons[name] = res
    return res

def v9_analysis(out='analysis_v9/stats.json'):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    seq2k = _ppl_by_seed('results_lm_v9_seq2k', full=True)
    seq2k_v7 = _ppl_by_seed('results_lm_v7_seq2k', full=True)
    rope20k = _ppl_by_seed('results_lm_v8_rope20k', full=True)
    abs_long_f = _paired_records('results_lm_v3_long')
    comparisons = {}

    def add(name, panel, a, b, outdir):
        add_paired(comparisons, name, panel, a, b, who='v9 ', outdir=outdir)
    add('seq2k(bs1): topk8 - m1', seq2k, 'csa_fixed_topk8', 'csa_fix_m1', 'results_lm_v9_seq2k')
    add('seq2k(bs1): topk512 - m1', seq2k, 'csa_fixed_topk512', 'csa_fix_m1', 'results_lm_v9_seq2k')
    add('seq2k(bs1): topk8 - topk512', seq2k, 'csa_fixed_topk8', 'csa_fixed_topk512', 'results_lm_v9_seq2k')
    add('rope20k: csa_fixed_rope - full_rope', rope20k, 'csa_fixed_rope', 'full_rope', 'results_lm_v8_rope20k')
    add('long20k(abs): csa_fixed - full', abs_long_f, 'csa_fixed', 'full', 'results_lm_v3_long')
    panel = V8._panel_block
    # Cross-panel multiplicity: v9 displays seq2k and rope20k p-values side
    # by side.  Within-family Holm (below) does not cover quoting "significant
    # in seq2k and in rope20k", so record the union view too (review 12).
    _gm_named = [(f'v9|{_k}', (_v or {}).get('p_exact_signflip'), 'v9 displayed')
                 for _k, _v in comparisons.items()]
    _gm = L.global_multiplicity_audit(_gm_named) if _gm_named else {
        'm': 0, 'rows': [], 'n_raw_significant': 0, 'n_bh_rejected': 0,
        'n_bonferroni_significant': 0, 'n_untestable': 0}
    out_d = {'seq2k_bs1_panel': panel(seq2k), 'seq2k_bs3_panel_historical': panel(seq2k_v7), 'rope20k_panel': panel(rope20k), 'comparisons': comparisons, 'holm': L.attach_holm(comparisons, family='v9 seq2k + rope20k + long20k'), 'global_multiplicity': _gm}
    out_d = L.stamped_analysis('v9_analysis', out_d, outdir=(os.path.dirname(out) or '.'), name=os.path.basename(out))
    print(f'[v9 stats] wrote {out}')
    for k, v in comparisons.items():
        if 'omitted' in v:
            print(f'  {k:38s} omitted — {v['omitted']}')
            continue
        _ptxt = ('' if (v.get('param_controlled') is True or (isinstance(v.get('param_controlled'), np.bool_) and bool(v.get('param_controlled')) == True)) else
                 (f'  params {100.0 * v['param_rel_diff']:+.1f}% [capacity-confounded: system-level]' if (v.get('param_controlled') is False or (isinstance(v.get('param_controlled'), np.bool_) and bool(v.get('param_controlled')) == False)) else '  params unverifiable [system-level]'))
        print(f'  {k:38s} Δ={v['mean']:+7.2f} ± {v.get('std', 0):5.2f}  p(sign-flip)={v['p_exact_signflip']:.3f}  n={v['n']}{_ptxt}')
    return out_d

def _fmt_pm(cell, std=None):
    if isinstance(cell, dict):
        if cell.get('mean') is None:
            return '—'
        mean, std = (cell['mean'], cell.get('std', 0.0))
    else:
        mean = cell
    return f'{mean:.2f} ±{std or 0.0:.2f}'

def _holm_txt(v):
    _p = v.get('p_holm') if isinstance(v, dict) else None
    return f'{_p:.3f}' if isinstance(_p, (int, float)) and math.isfinite(float(_p)) else 'n/a'

def _panel_pooled_txt(p):
    _v = p.get('ppl_pooled') if isinstance(p, dict) else None
    _pt = f'{_v:.2f}' if isinstance(_v, (int, float)) and math.isfinite(float(_v)) else '—（缺 NLL/token）'
    _med = p.get('ppl_median') if isinstance(p, dict) else None
    _iqr = p.get('ppl_iqr') if isinstance(p, dict) else None
    _mt = (f'{_med:.2f} [{_iqr[0]:.2f}, {_iqr[1]:.2f}]'
           if isinstance(_med, (int, float)) and isinstance(_iqr, (list, tuple)) and len(_iqr) == 2 else '—')
    return _pt, _mt


def build_report(out='REPORT_v9.md', stats_p='analysis_v9/stats.json'):
    # v9_analysis returns exactly the object it writes to stats_p.
    st = v9_analysis(out=stats_p)
    seq2k = st['seq2k_bs1_panel']
    seq2k_old = st.get('seq2k_bs3_panel_historical', {})
    rope = st['rope20k_panel']
    comp = st['comparisons']
    _gm = st.get('global_multiplicity') or {}
    # Selection ratios are derived from the actual P2T configuration
    # (seq_len, per-variant block_size and index_topk) instead of being
    # hard-coded, so a change of P2T_CFG cannot silently desync the report.
    _SEL_VARIANTS = ['csa_fixed_topk8', 'csa_fixed_topk32', 'csa_fixed_topk128', 'csa_fixed_topk512', 'csa_fix_m1']
    _seq2k_len = int(P2T_CFG.get('seq_len', 2048))
    def _sel_pct_of(v):
        _c = V.make_layer_cfgs_v7(1, v)[0]
        _bs = max(1, int(getattr(_c, 'block_size', 1) or 1))
        # The indexer sees ceil(seq_len/block) blocks, including the
        # trailing partial block; flooring undercounts for non-divisible
        # lengths.
        _nb = max(1, (_seq2k_len + _bs - 1) // _bs)
        return 100.0 * min(int(_c.index_topk), _nb) / _nb, _bs, int(_c.index_topk)
    sel_ratio, _SEL_PCT = ({}, {})
    for _v in _SEL_VARIANTS:
        try:
            _pct, _bs, _tk = _sel_pct_of(_v)
        except Exception:
            sel_ratio[_v] = '—'
            continue
        sel_ratio[_v] = (f'{_pct:g}%' if _bs > 1 else f'{_pct:g}% (m=1, topk={_tk})')
        if _bs > 1:
            _SEL_PCT[_v] = _pct
    lines = []
    A = lines.append
    A('# CSA / HCA 受控机制研究 — v9 补实验报告（topk 扫描补齐 + RoPE 长跑第三种子）')
    A('> **证据等级：探索性（exploratory）**。本面板的比较/种子是观察 validation 结果后选择的；Holm 校正只限制过度宣称，不等于预注册确认。')
    A('> **假设边界**：精确符号翻转的 H0 是「每个 seed 的配对差符号关于 0 对称」；同 seed/同数据/同初始化只是控制，不是随机分配处理。p 是 seed-level，不是 token/window-level；|mean|>std 只作稳定性诊断。')
    A(L.evidence_status_banner())
    A('')
    A('')
    A(f'> 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}')
    A('> 参考论文：arXiv:2606.19348。**范围声明**：小规模 WikiText-103 上的受控研究，不是 DeepSeek-V4 的全量复现；结论不外推到其规模、语料、长上下文训练或生产系统。')
    A('> 说明：本报告全部数字由 `v9_supp.py report` 从 `results_*/`、`analysis_v9/` 的落盘产物计算得到，无手填数值。')
    A('')
    _r_n = sorted({p['n'] for p in rope.values()}) if rope else []
    _r_n_txt = (str(_r_n[0]) if len(_r_n) == 1 else f'{_r_n[0]}–{_r_n[-1]}') if _r_n else '0'
    A(f'v9 覆盖两个面板：(1) P2T 的 seq-2048 topk **完整 5 点扫描**（batch_size=1，新目录、面板内自洽）；(2) RoPE 20k 长跑补第三种子（精确符号翻转检验在 n=2 时 p 值下限 0.500，补种子以增加该面板的种子数）——**实际落盘 n={_r_n_txt}**。')
    A('')
    if isinstance(_gm, dict) and _gm.get('m'):
        A(f'**跨面板多重性**：本报告显示的全部 p 值 m={_gm.get("m")}；原始 p<0.05 {_gm.get("n_raw_significant", 0)} 个；BH-FDR q<0.05 {_gm.get("n_bh_rejected", 0)} 个；Bonferroni p<0.05 {_gm.get("n_bonferroni_significant", 0)} 个；无有效 p {_gm.get("n_untestable", 0)} 个（计入族大小，p 槽位=1）。跨面板引用必须按该全局视图措辞；族内 Holm 不能替代它。')
        A('')
    A('---')
    A('')
    A('## P2T seq-2048 topk 完整扫描（batch_size=1）')
    A('')
    A('**背景**：本面板扫描 `topk ∈ {8,32,128,512}` + `csa_fix_m1`，采用 bs=1。')
    A('')
    _n_seen = sorted({p['n'] for p in seq2k.values()}) if seq2k else []
    _n_txt = (f'{_n_seen[0]} seeds' if len(_n_seen) == 1 else f'{_n_seen[0]}–{_n_seen[-1]} seeds') if _n_seen else '0 seeds'
    A(f'**做法**：seq 2048、bs 1；5 个变体全部重跑于 `results_lm_v9_seq2k`（面板内 batch/步数/token 数/训练配置完全一致）。**实际落盘 {_n_txt}**（下表每点自报 n）。')
    A('')
    A('| variant | PPL pooled | PPL seed mean±std | median [IQR] | n | 等效选择率@2048 |')
    A('|---|---|---|---|---|---|')
    for v in ['csa_fixed_topk8', 'csa_fixed_topk32', 'csa_fixed_topk128', 'csa_fixed_topk512', 'csa_fix_m1']:
        if v in seq2k:
            p = seq2k[v]
            _pt, _mt = _panel_pooled_txt(p)
            A(f'| `{v}` | {_pt} | {_fmt_pm(p)} | {_mt} | {p['n']} | {sel_ratio[v]} |')
        else:
            A(f'| `{v}` | —（未完成） | — | — | 0 | {sel_ratio[v]} |')
    A('')
    A('')
    if seq2k_old:
        _old_ok = {v: p for v, p in seq2k_old.items() if p.get('mean') is not None}
        if _old_ok:
            A(f'历史对照（v7，bs=3，{len(_old_ok)} 个完成点）：' + '；'.join((f'`{v}` {p['mean']:.2f}' for v, p in _old_ok.items())) + '。bs 不同不直接比较，仅作 sanity check。')
        A('')
    done = [v for v in ['csa_fixed_topk8', 'csa_fixed_topk32', 'csa_fixed_topk128', 'csa_fixed_topk512', 'csa_fix_m1'] if v in seq2k and seq2k[v].get('mean') is not None]
    if len(done) >= 3:
        means = [seq2k[v]['mean'] for v in done]
        best = done[int(np.argmin(means))]
        worst = done[int(np.argmax(means))]
        A(f'**完成 {len(done)}/5 点**。最低点：`{best}`（{min(means):.2f}）；最高点：`{worst}`（{max(means):.2f}）。')
        _ord = sorted(((_SEL_PCT[v], v) for v in done if v in _SEL_PCT))
        _skipped = [v for v in done if v not in _SEL_PCT]
        if len(_ord) >= 3:
            ms = [seq2k[v]['mean'] for _r, v in _ord]
            _nondec = all((ms[i] <= ms[i + 1] + 1e-09 for i in range(len(ms) - 1)))
            _noninc = all((ms[i] >= ms[i + 1] - 1e-09 for i in range(len(ms) - 1)))
            _mono_txt = '单调不降' if _nondec else ('单调不增' if _noninc else '非单调（见表）')
            A('按选择率升序（' + ' < '.join((f'{_r:g}%`{v.replace('csa_fixed_', '')}`' for _r, v in _ord)) + f'）PPL：{_mono_txt}。' + (f'（`{'`、`'.join(_skipped)}` 无唯一选择率位置，不参与该排序判断。）' if _skipped else ''))
        else:
            A('按选择率升序的单调性判断：有效排序点不足 3 个，不作判断。')
        A('')
    A('**配对检验（exact sign-flip）**：')
    A('')
    A('| 比较 | n | Δ (a−b) mean±std | p (exact) | p_Holm |')
    A('|---|---|---|---|---|')
    for k, v in comp.items():
        if k.startswith('seq2k'):
            if 'omitted' in v:
                A(f'| {k} | 0 | —（{v['omitted']}） | — | — |')
                continue
            A(f'| {k} | {v['n']} | {v['mean']:+.2f} ± {v.get('std', 0):.2f} | {v['p_exact_signflip']:.3f} | {_holm_txt(v)} |')
    A('')
    A('**结论读法**：若完整扫描证实 m=1（纯 DSA）不差于压缩 CSA，则「压缩不是瓶颈」的方向性结论在完整扫描下成立（按表）；选择率甜点位置由 5 点全貌直接给出。')
    A('')
    A('---')
    A('')
    A('## P2S3 RoPE 20k 长跑补第三种子（n=2 → n=3）')
    A('')
    A('**背景**：`csa_fixed_rope` vs `full_rope` 的长跑对照（abs-PE 长跑的 RoPE 镜像）在此补齐第三个 seed（同一 outdir，resume 跳过已完成的 seed）。')
    A('')
    A('| variant | PPL@20k pooled | PPL@20k seed mean±std | median [IQR] | n |')
    A('|---|---|---|---|---|')
    for v, p in rope.items():
        _pt, _mt = _panel_pooled_txt(p)
        A(f'| `{v}` | {_pt} | {_fmt_pm(p)} | {_mt} | {p['n']} |')
    A('')
    A('| 比较 | n | Δ mean±std | p (exact) | p_Holm |')
    A('|---|---|---|---|---|')
    for k in ['rope20k: csa_fixed_rope - full_rope', 'long20k(abs): csa_fixed - full']:
        if k not in comp:
            continue
        v = comp[k]
        if 'omitted' in v:
            A(f'| {k} | 0 | —（{v['omitted']}） | — | — |')
            continue
        A(f'| {k} | {v['n']} | {v['mean']:+.2f} ± {v.get('std', 0):.2f} | {v['p_exact_signflip']:.3f} | {_holm_txt(v)} |')
    A('')
    _r20 = comp.get('rope20k: csa_fixed_rope - full_rope') or {}
    if _r20 and 'omitted' not in _r20:
        c = _r20
        if c['mean'] > 0:
            _dir20 = '落后'
            _tail20 = '——与 abs-PE 长跑的「渐近线反转」方向同向；但 n<6 时精确检验下限 >0.05，只能作方向性读数，不能写「复现」或「显著」。'
        elif c['mean'] < 0:
            _dir20 = '领先'
            _tail20 = '——方向与 abs-PE 长跑的「渐近线反转」**相反**，「同向复现」的读法在本轮产物上不成立，以该配对数字为准。'
        else:
            _dir20 = '持平'
            _tail20 = '——Δ 恰为 0，无方向可判定，不作「同向 / 相反」的读法。'
        A(f'**结论**：RoPE 面板上 `csa_fixed_rope` {_dir20} `full_rope` **{abs(c['mean']):.2f} PPL**（n={c['n']}，p={c['p_exact_signflip']:.3f}）' + _tail20)
    _a20 = comp.get('long20k(abs): csa_fixed - full') or {}
    if _a20 and 'omitted' in _a20:
        _a20_note = None
        try:
            _a20_panel = L.read_panel(os.path.join(REPO, 'results_lm_v3_long'))
            _a20_real = {(_v, _s) for (_v, _t, _s) in _a20_panel}
            if not any((_v in ('csa_fixed', 'full')) for _v, _s in _a20_real):
                _a20_note = 'panel 内没有通过可计量检查的真实记录（现存记录为重构或不可计量），不构成独立观测'
        except Exception:
            _a20_note = None
        A(f"> **abs-PE 镜像对比不可用**：该对比被省略——{_a20['omitted']}" + (f'（{_a20_note}）' if _a20_note else '') + '。本表的 abs-PE 侧结论只由持有真实记录的 run 支撑。')
    A('')
    A('---')
    A('')
    A('## 产物清单')
    A('')

    def _n_seeds_of(_outdir):
        try:
            with open(os.path.join(REPO, _outdir, 'summary.json'), encoding='utf-8') as _jf:
                _s = json.load(_jf)
        except Exception:
            return None
        if not isinstance(_s, dict):
            return None
        _sd = {}
        for _rk, _r in _s.items():
            if isinstance(_r, dict) and 'seed' in _r and L.ppl_is_usable(_r.get('ppl')) and (not _r.get('synthesized')):
                # Normalise the seed identity so 0 and "0" do not count as two
                # independent seeds in the displayed n.
                _si = L._as_seed_int(_r['seed'])
                _rv = L._record_variant_name(_r, _rk)
                if _si is not None and _rv is not None:
                    _sd.setdefault(_rv, set()).add(_si)
        _ns = [len(x) for x in _sd.values()]
        return (min(_ns), max(_ns)) if _ns else None

    def _seed_txt(_outdir):
        _n = _n_seeds_of(_outdir)
        if _n is None:
            return None
        return f'{_n[0]} seeds' if _n[0] == _n[1] else f'{_n[0]}–{_n[1]} seeds'
    _s2k_seeds = _seed_txt('results_lm_v9_seq2k')
    _r20_seeds = _seed_txt('results_lm_v8_rope20k')
    A('| 路径 | 内容 |')
    A('|---|---|')
    A(f"| `results_lm_v9_seq2k/` | P2T 完整 topk 扫描（bs=1，5 变体{f' × {_s2k_seeds}' if _s2k_seeds else ''}） |")
    A(f'| `results_lm_v8_rope20k/` | P2S3 追加 seed 2 后的 {_r20_seeds + ' ' if _r20_seeds else ''}RoPE 20k 面板 |')
    A('| `analysis_v9/stats.json` | 上述面板的配对符号翻转检验 |')
    A('| `v9_supp.py` | 本阶段驱动（smoke/phase/analysis/report，可断点续跑） |')
    A('')
    L.atomic_write_text(out, '\n'.join(lines) + '\n')
    RP.finalize_report(out, study="v9", stats_path=stats_p, repo_root=REPO)
    print(f'[v9 report] wrote {out}')
    return out

def git_push(msg):
    if os.environ.get('V9_NO_PUSH'):
        print(f'[git] push skipped (V9_NO_PUSH): {msg}')
        return True
    return V.git_push(msg)

def schedule_shutdown(delay_s=120):
    if os.environ.get('V9_NO_SHUTDOWN'):
        print('[v9] shutdown suppressed (V9_NO_SHUTDOWN)')
        return
    subprocess.Popen(['bash', '-c', f'sleep {delay_s}; shutdown -h now'], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f'[v9] instance shuts down in {delay_s}s.')

def run_full():
    guard = make_guard()
    guard.report()
    print(f'[v9] headroom {max(guard.headroom_hours(), 0.0):.2f} h left (booked {guard.state['booked_seconds'] / 3600:.2f} h)')
    git_push('v9: supplementary driver (P2T topk sweep completion @bs1 + P2S3 RoPE-20k third seed)')
    import par
    _ctx = par.resolve_ctx(label='v9')
    all_ok = True
    for pname, _cfg, _seeds in PHASES:
        rem = guard.headroom_hours()
        if rem < 0.4166666666666667:
            print(f'[v9] stopping before {pname}: headroom exhausted ({rem:.2f} h usable under the run cap) — earlier phases did not complete; re-run to resume')
            all_ok = False
            break
        if not V.cuda_healthy():
            print(f'[v9] CUDA context poisoned before {pname} — aborting (re-run resumes).')
            all_ok = False
            break
        print(f'\n===== v9 phase {pname} =====')
        try:
            run_phase(pname, guard, par=_ctx)
        except Exception:
            traceback.print_exc()
            all_ok = False
        all_ok &= git_push(f'v9: phase {pname} results')
    try:
        build_report()
    except Exception:
        traceback.print_exc()
        all_ok = False
    all_ok &= git_push('v9: paired sign-flip stats + REPORT_v9.md (analysis_v9)')
    guard.report()
    if all_ok:
        print('\n[v9] ALL PHASES DONE.')
    else:
        print('\n[v9] INCOMPLETE — not every planned phase ran cleanly; re-run to resume (checkpoints allow resume).')
    schedule_shutdown(120 if all_ok else 2400)
    if not all_ok:
        sys.exit(1)

def run_smoke():
    print('[smoke] 1) topk128/512 forward/backward (seq 2048, bs 1)')
    L.set_seed(0)
    _install_ckpt_patch()
    _V9_CKPT['on'] = True
    try:
        for v in ['csa_fixed_topk128', 'csa_fixed_topk512']:
            cfgs = L.make_layer_cfgs(6, v)
            m = L.SmallGPT(8192, 256, 6, 8, 32, 2048, cfgs).to(DEVICE)
            x = torch.randint(0, 8192, (1, 2048), device=DEVICE)
            import torch.nn.functional as Fn
            out = m(x)
            loss = Fn.cross_entropy(out.reshape(-1, 8192), x.reshape(-1)) + 0.05 * m.comp_reg
            loss.backward()
            print(f'  {v:20s} out={tuple(out.shape)} loss={loss.item():.3f} -> fwd+bwd OK at seq 2048 bs 1')
            del m, out, loss, x
            gc.collect()
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
    finally:
        _V9_CKPT['on'] = False
    print('[smoke] 2) 60-step csa_fixed_topk128 probe (seq 2048, bs 1 — matches the P2T phase setting)')
    guard = make_guard()
    t_data = time.time()
    train_ids, val_batch, vocab, _, vb = L.load_wikitext(2048, 1000000)
    guard.record_run(time.time() - t_data, 0, 0, 0, 0, 0)
    _install_ckpt_patch()
    _V9_CKPT['on'] = True
    t0 = time.time()
    try:
        rec = L.train_variant('csa_fixed_topk128', train_ids, val_batch, vocab, seed=0, steps=60, seq_len=2048, batch_size=1, eval_every=30, eval_subset=16, log_every=30, val_bnd=vb)
    finally:
        _V9_CKPT['on'] = False
    if DEVICE.type == 'cuda':
        torch.cuda.synchronize()
    dt = time.time() - t0
    guard.record_run(dt, 60, 256, 6, 2048, 1, calib_seconds=rec.get('train_time_s'))
    print(f'  60 steps in {dt:.0f}s -> {dt / 60:.3f} s/step (ppl {rec['ppl']:.1f}); booked to the v9 guard for calibration')
    est = guard.estimate_seconds(1500, d=256, n_layers=6, seq_len=2048, batch_size=1)
    print(f'  -> 1500-step bs1 seq2k run estimate: {est / 60:.1f} min; full P2T (10 runs) ~{10 * est / 3600:.2f} h')
    print('[smoke] 3) zero-GPU report rebuild (scratch outputs, real artifacts untouched)')
    build_report(out='results_smoke_v9/REPORT_v9.md', stats_p='results_smoke_v9/stats.json')
    import shutil
    shutil.rmtree('results_smoke_v9', ignore_errors=True)
    print('\n[smoke] PASSED')
if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'full'
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    _MODES = ('full', 'smoke', 'analysis', 'report', 'phase')
    if mode in ('-h', '--help', 'help'):
        print(__doc__ or f"[v9] modes: {_MODES} (no argument means 'full')")
        raise SystemExit(0)
    if mode not in _MODES:
        print(f"[v9] unknown mode {mode!r}; expected one of {_MODES} (no argument means 'full').  Refusing to start a run.")
        raise SystemExit(2)
    if mode == 'phase' and len(sys.argv) < 3:
        print(f"[v9] mode 'phase' needs a phase name, e.g. `python v9_supp.py phase P2T`.  Available: {[p[0] for p in PHASES]}")
        raise SystemExit(2)
    print(f'[v9] mode={mode} repo={REPO} device={DEVICE} ({(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')})')
    try:
        if mode == 'smoke':
            run_smoke()
        elif mode == 'analysis':
            v9_analysis()
        elif mode == 'report':
            build_report()
        elif mode == 'phase':
            run_phase(sys.argv[2], make_guard())
            git_push(f'v9: phase {sys.argv[2]} results')
        else:
            run_full()
    except Exception:
        traceback.print_exc()
        try:
            git_push('v9: PARTIAL — interrupted, see log (re-run resumes)')
        except Exception:
            traceback.print_exc()
        if mode == 'full':
            schedule_shutdown(2400)
        sys.exit(1)
