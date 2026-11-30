# Follow-up confirmatory study: Dynamic CSA / HCA

## Monte-Carlo power certification (hard gate)

The power simulation must use at least 5,000 Monte-Carlo replicates. A
design passes only when the **lower 95% Wilson confidence bound** for the
minimum power across all four primary hypotheses is at least the registered
target power. A point estimate of 0.80 is not sufficient if its Monte-Carlo
lower bound is below 0.80. Increase the seed count and rerun the simulation
until this gate passes; do not reduce the target power or alter the minimum
meaningful effects after looking at held-out test data.

The Wilson intervals are per-hypothesis marginal intervals; taking the
minimum lower bound is a conservative screening rule, not a simultaneous
95% familywise confidence interval. Record the full artifact, RNG seed,
replicate count, per-hypothesis power and intervals in the frozen evidence
bundle.

## Additional statistical safeguards (patch)

### Minimum scientifically meaningful effects

Before running the power simulation or accessing the held-out test split, register
an absolute minimum meaningful effect in pooled NLL per token for each primary
contrast. Justify each threshold using validation-only variability,
measurement resolution, or an independently stated domain criterion. Do not
choose thresholds after inspecting test results. A small p-value alone does not
establish practical importance.

The `followup_power_sim.py` effect model must simulate alternatives at least as
large as these registered thresholds (the validator derives each alternative
through the pre-registered contrast weights over the four conditions). The
validator binds the power artifact to the thresholds. If the required power cannot be reached at the declared seed
count, increase the seed count or narrow the claim before freezing; do not lower
the target effect or power threshold after observing confirmatory outcomes.

### Units of analysis and population scope

The independent resampling unit is the document. Aggregate token NLL within
each document first, then bootstrap documents—not windows, chunks, or tokens.
When one document contributes multiple windows, keep those windows clustered
within that document. Report document, token, and window counts separately.

The existing 64-document value is an operational minimum for the panel builder,
not a statistical proof of population representativeness or adequate precision.
Use the full held-out test set when feasible. Limit population claims to the
sampled test population and report document-level uncertainty; do not infer
general language-population validity merely from reaching 64 documents.

### Separate uncertainty sources

Report paired seed-level differences for training stochasticity separately
from document-cluster bootstrap intervals for evaluation-population
uncertainty. Never multiply seed count by document/window count to claim a
larger independent sample. State the exact sign-flip null (sign symmetry of
paired seed differences), show all per-seed differences, and report effect
sizes and Holm-adjusted p-values.

## Status and scope

This is a **new, independent protocol**. It does not amend `confirmation_frozen.json`,
does not change the v12 confirmatory estimand, and must use a new output directory
and a separately frozen manifest. Until the manifest is signed/frozen and the
new study is run, all results are exploratory.

The repository has `csa_fixed_rope`, `csa_dynamic_rope`, `hybrid_fixed_rope`,
and the pure-HCA arms `hca_fixed_rope` / `hca_dynamic_rope` (every layer is
`kind='hca'`). Do not label `hybrid_fixed_rope` as a pure HCA arm: it
alternates CSA and HCA layers. `validate_followup_design.py --verify-registry`
imports the variant registry and rejects a hybrid arm declared as HCA, a
fixed/dynamic mismatch, a missing variant, or a Dense control that is not a
`full`-attention arm; `--require-ready` implies that check.

## Required arms

| Factor | Level | Meaning |
|---|---|---|
| Attention family | CSA | compressed-block sparse attention |
| Attention family | HCA | hierarchical compressed attention; pure HCA, not hybrid |
| Segmentation | fixed | fixed block boundaries |
| Segmentation | dynamic | online/causal dynamic boundaries |
| Reference | Dense, parameter matched | match trainable parameter count |
| Reference | Dense, FLOPs matched | match measured training FLOPs |
| Reference | Dense, same-backbone | match normalization/scale/sink/kernel; the reading rule is the only structural treatment left |

Required factorial cells:

1. CSA + fixed segmentation
2. CSA + dynamic segmentation
3. HCA + fixed segmentation
4. HCA + dynamic segmentation

Add two distinct Dense capacity references and one same-backbone isolation
reference. Parameter matching and compute matching are different estimands and
must never be conflated; the same-backbone arm is neither — it exists to isolate
the reading-rule mechanism from the normalization/scale/sink/kernel policy
around it. A parameter-matched Dense
arm does not establish equal-compute efficiency; a FLOPs-matched Dense arm
need not have equal parameter count.

## Fairness controls

For all primary sparse factorial cells:

- same tokenizer, train/validation corpus fingerprints, train-token order, seed,
  optimizer, learning-rate schedule, batch size, sequence length, context
  position encoding, normalization, and training-token budget;
- same model width/depth and output head unless the registered comparison
  explicitly requires otherwise;
- identical checkpoint selection and validation cadence;
- report trainable parameter count, measured training FLOPs/token, total
  training FLOPs, measured inference FLOPs/token, peak allocated memory,
  throughput, and wall-clock time;
- profile all arms with the same profiler, hardware, software stack, warm-up
  policy, and measurement repetitions;
- for FLOPs matching, tune only predeclared capacity knobs and require the
  measured total training-FLOPs ratio to be within 1% of the target;
- do not use wall-clock time as a substitute for FLOPs matching.

## Mechanism-isolation controls (review 10, issues 2/3)

The factorial sparse cells above answer *system-level* questions: a significant
dynamic-vs-fixed or HCA-vs-CSA difference does not by itself attribute the
effect to the segmentation or attention mechanism. Run these controls before
any mechanism wording:

- **Same-backbone isolation.** A selector-only contrast must hold backbone,
  width/depth, output head, KV projection, normalization (q/kv norm width and
  placement), position encoding, sink policy, attention kernel (manual eager vs
  SDPA), and dtype identical. A single-factor version of the current frozen
  dense comparison is required; the v12 dense arm differs in MLP width, FLOPs,
  kernel, q/kv normalization and sink, so it is a system-level reference only.
  **The same-backbone dense arm is now registered** (review-17):
  `full_rope_cos_sink` — dense attention carrying the CSA arm's q/k pipeline
  policy (shared qk RMSNorm, cosine-normalized q/k at scale 1.0), the learned
  per-head sink, and RoPE; the sink additionally routes the dense path through
  the manual eager `_sink_attn_loop` kernel family (SDPA is only taken when a
  dense layer has no sink), so the dense-vs-CSA kernel confound is closed too.
  Declare it in `design.dense_controls` with `matching = "same_backbone"`
  (the template entry is `dense_same_backbone`); the validator both REQUIRES
  such a control and checks the resolved cfg really carries
  `full_cosine/full_sink/qk_norm/rope` on every layer, so a plain dense arm
  cannot silently wear the label.  The residual deltas (per-token K/V vs the
  compressed-block KV pipeline, the q/k normalization ORDER, the per-token
  sliding-window branch, the projection structure) ARE the mechanism under
  test and stay disclosed: this arm is a single-factor isolation reference
  between the reading rule and everything around it, not an equal-compute or
  equal-parameter claim; its capacity knob is declared by the study (mr=4, or
  the run-cfg `matched` set for parameter equality with the reference sparse
  arm).  `full_rope_cos` (review-14's cosine-only twin, no sink) remains
  registered for the normalization-only reading.
- **Random-selection variants.** The current random-indexer control is a FIXED
  deterministic hash pattern (identical for every seed/layer/step) and its
  indexer projections are dead parameters (~1.8% capacity), so it supports only
  "learned selection beats this fixed pattern". Add at least: a per-forward
  re-randomized selector, a distance-matched random selector, a nearest-block
  selector, and a uniform-stride selector; repeat with connection-pattern seeds
  independent of the training seed so training noise and pattern noise can be
  separated.  **These four selectors are now implemented** (review-14):
  `lightning_indexer` modes `random_each` / `random_dist` / `nearest` /
  `stride`, registered as the rope variants `csa_fixed_rope_randidx_each`,
  `csa_fixed_rope_randidx_dist`, `csa_fixed_rope_nearidx`,
  `csa_fixed_rope_strideidx` (registry-only; declare them in this design's
  arms before training).  `random_each` re-randomizes every forward via a
  content-keyed hash of the hidden state (recompute-stable, no RNG stream);
  `random_dist` weights the same hash by a causal distance kernel
  (tau = 512 tokens).  **Connection-pattern seeds independent of the
  training seed are wired now** (review-15): `AttnCfg.pattern_seed`
  (default 0 = review-14 bits exactly; fail-closed on every non-hash mode)
  mixes an independent integer into the row key of `random_each` /
  `random_dist`, and the registry exposes the `..._randidx_each_ps<N>` /
  `..._randidx_dist_ps<N>` twins, so one training seed can be rerun under
  many connection patterns.  Declare the controls (and their pattern seeds)
  in `design.selection_controls`; the validator cross-checks each declared
  seed against the resolved registry cfgs.
- **Segmentation (boundary-generation) controls.**  A dynamic-vs-fixed
  factorial difference does not say WHERE the gain lives: boundary placement,
  compression-rate change, or the task signal itself.  Before any
  "dynamic segmentation helps" attribution, declare the boundary-generation
  ablation family in `design.segmentation_controls`
  (**implemented, review-18**): `csa_dynamic_nocomp_rope`
  (cosine threshold with the compression regularizer removed — isolates what
  the comp_reg-trained offset contributes), `csa_dynamic_task_rope` /
  `hca_dynamic_task_rope` (`boundary_policy='reinforce'`, the ONLY arms whose
  sampled discrete cuts receive the LM-loss gradient via
  `exp_lib.boundary_policy_term` — the default `csa_dynamic_rope` stays
  "cosine threshold + comp-reg offset" and must never be described as
  task-learned), `csa_dynamic_randbnd_rope` (content-keyed random cuts via
  `exp_lib.random_boundary_cut_table`, recompute-stable with no RNG stream,
  rate-matched by construction, `AttnCfg.pattern_seed` reruns one training
  seed under different boundary patterns; no trainable segmentation
  parameters and no compression regularizer — the dead `delta_logit` is
  disclosed like the randidx dead indexer projections) and
  `csa_dynamic_oraclebnd_rope` (cuts at the punctuation/eos reference
  boundary from `exp_lib.boundary_token_ids`; the id set must be registered
  on the model with `set_boundary_token_ids(...)` — or passed to
  `train_variant(boundary_token_ids=...)` — before training/evaluation and
  re-registered after every checkpoint load, because it is not part of the
  state dict; a linguistically-motivated upper REFERENCE, not a claimed
  optimum).  The validator cross-checks each declared control against the
  resolved registry cfgs and REQUIRES both a `random_boundary` and a
  `task_learned_boundary` control: without the former a dynamic gain cannot
  be distinguished from a compression-rate change, without the latter the
  design cannot separate task-driven boundaries from the threshold
  heuristic.  All five arms are registry-only: nothing trains them by
  default and registering them creates no claim.
- **Reading-scope controls.** A learned-top-k vs all-block contrast changes
  reading scope and the STE soft prior, not only selection; pair it with a
  same-scope learned-vs-random contrast, and report block/read counts.
- **Three budget questions, answered separately.** (i) equal trainable
  parameters (active, after dead parameters), (ii) equal training tokens
  (same optimizer/LR-schedule shape and data order), (iii) equal profiler-
  measured training FLOPs (within 1%). Never describe one answer as another.
- **Kernel/dtype parity** is an acceptance gate (below); a performance
  difference measured across two different kernels is a system property and
  must be labelled as such.

Record both analytical FLOPs estimates and profiler-measured FLOPs. The measured
value is the primary compute-matching gate; analytical estimates are a
cross-check. If the profiler cannot reliably count an operator (e.g. custom
Triton kernels), disclose the unsupported operators and refuse to call the arm
FLOPs-matched until the count is independently reconciled.

**The measured-FLOPs gate tool is wired** (review-16): `followup_flops_gate.py`.
`measure` counts training-step FLOPs with `torch.utils.flop_counter.FlopCounterMode`
(aten-dispatch level — the ONLY counter family that attributes
`scaled_dot_product_attention`; `torch.profiler(with_flops=True)` covers only
mm/bmm/addmm and silently drops the attention kernels, so the profiler pass runs
alongside purely to DISCLOSE what it missed). A second identical block must
reproduce the count exactly (shape-based counting is deterministic; any drift
means the computation changed and the number certifies nothing). The custom CSA
kernel path refuses to measure at all (custom Triton kernels never dispatch
aten ops and would be undercounted). `gate` compares two artifacts with the 1%
tolerance on the total training FLOPs (`flops_per_step x declared_total_steps`);
CPU runs are recorded as smoke evidence and never certify — only runs on the
declared certifying device (default `cuda`) can produce a `FLOPS_MATCHED`
verdict.

## Evaluation population

Use the complete held-out test split where feasible. If a sampled document panel
is required, sample at least 64 distinct documents, stratified by document
length, and freeze the document IDs before model evaluation. The 64-document
floor is a minimum population gate, not a claim that 64 documents are always
sufficient for every effect size.

**The panel freezer is wired** (review-19): `followup_doc_panel.py` samples the
length-stratified panel from the test-split SIDECARS ONLY (document ids and
document lengths; the held-out token stream is never read — the metadata access
is recorded with per-file SHA-256s so it is auditable, not silent), refuses any
panel that overlaps the train/validation sidecars, and writes the frozen panel
artifact. `validate_followup_design.py` binds `freeze.test_document_ids_frozen`
to that artifact (non-synthetic, at least the declared minimum, unique ids,
zero train/val overlap, content digest present) — declaring the panel frozen
without the artifact is now an error. `--synthetic` exists for tests only and
can never certify a real freeze.

Do not treat multiple windows from one document as independent documents.
Aggregate token NLL within document, then report:

- pooled NLL/token and PPL;
- per-document NLL/PPL distribution;
- document-level bootstrap confidence intervals (at least 10,000 resamples);
- seed-level paired effects;
- truncation/token coverage and the exact denominator.

The test set must not be used for hyperparameter selection, early stopping,
capacity tuning, threshold selection, or code-path selection.

## Primary hypotheses and statistics

Predeclare four primary tests:

1. Dynamic minus Fixed within CSA.
2. Dynamic minus Fixed within HCA.
3. HCA minus CSA under Fixed segmentation.
4. The segmentation × attention-family interaction.

Use paired comparisons by seed. The same seed must use the same data order and
training recipe across paired arms. Use exact two-sided sign-flip tests,
Holm correction across the four primary hypotheses, and report raw and adjusted
p-values, paired effect sizes, per-seed differences, and confidence intervals.

A 12-seed design gives an exact two-sided sign-flip resolution floor of
`2 / 2^12`; the validator checks that the minimum attainable p-value can clear
the first Holm threshold. This is a mathematical resolution check, not a power
guarantee. Before test access, run a simulation-based power analysis using
plausible paired effect sizes and the observed validation-set variance. Increase
the seed count if the target power is not reached.

**The simulation tool is wired** (review-16): `followup_power_sim.py`
projects per-hypothesis Holm power under a declared effect model, using the exact
statistics the confirmatory analysis will use (`exp_lib.exact_signflip_p` +
`exp_lib.holm_adjust`); `--seed-sweep` reports the minimum seed count that
clears the declared target. The artifact JSON binds to the validator:
`statistics.power_simulation_completed = true` now REQUIRES
`statistics.power_simulation_artifact` (a path to the tool's output) whose
study id, hypothesis family, seed panel, alpha, target power and minimum
simulated power all match the plan — a bare boolean no longer passes
`--require-ready`. The declared effect sizes / variance inputs are recorded in
the artifact's `effect_model` block so the projection is auditable.

**The effect model is JOINT (review-21).** The four contrasts are computed
from the SAME paired per-seed panel, so the simulation must preserve their
cross-correlation: `followup_power_sim.py` (schema version 2) declares the
four experimental conditions jointly — `joint_normal` (per-condition means
plus a 4x4 condition covariance) or `paired_bootstrap` (whole paired rows
of the observed validation conditions) — draws ONE paired panel per Monte-
Carlo replicate, and derives the three main contrasts and the interaction
from that single draw with the pre-registered weights before the Holm
replay. The design record declares `statistics.power_simulation_model =
"joint_four_condition_paired"`; the validator refuses artifacts whose
`effect_model.dist` simulates the four hypotheses independently (the
version-1 `normal`/`bootstrap` dists lost the cross-contrast correlation,
so their familywise power readouts were computed under a joint structure
the experiment will never produce), and derives the minimum-effect
alternatives through the contrast weights for both joint dists.

**Stopping rule.** This is a single-look, fixed-n study: exactly one analysis
after all registered seeds complete (`stopping_rule =
"single_look_fixed_n"`, `n_looks = 1`, `interim_analysis_planned = false`).
No interim look, optional stopping, or sample-size re-estimation on the test
split is registered. Adding looks or changing n after seeing test data would
require a new pre-registration with its own alpha-spending plan; it cannot be
folded into this one. The validator refuses a `--require-ready` plan without
these fields.

For document uncertainty, resample documents (not windows) within each seed.
Report seed-level and document-level uncertainty separately; neither substitutes
for the other.

## Algorithmic acceptance gates before training

Before any confirmatory training:

- dynamic segmentation prefix invariance: extending a sequence must not change
  cuts for an already observed prefix;
- future-token perturbation: changing future tokens must not change earlier
  segmentation, attention outputs, or gradients;
- all-block equivalence: when the sparse selector includes every readable block,
  sparse attention must match the independent dense/reference implementation
  within declared dtype-specific tolerances;
- forward and backward comparisons for FP32 and BF16, with explicit tolerance
  tables and finite-gradient assertions;
- no duplicate selected block contributes twice to the normalization;
- block/window overlap semantics are explicitly declared and tested;
- HCA pure-arm tests establish that the model actually uses HCA in every
  intended layer (not a hybrid alternation);
- test both eager and Triton/reference kernel paths where supported.

These are correctness tests, not evidence that one method is better.

**The gate runner is wired** (review-19): `followup_gate_runner.py` runs all
seven gates over the follow-up rope arms (the four factorial cells plus
the same-backbone dense isolation arm) at tiny geometry and writes the JSON
artifact that `validate_followup_design.py` binds field-by-field: setting
`algorithmic_gates.<name> = true` now REQUIRES `algorithmic_gates.artifact` to
name a real artifact whose tool, study id, seven-gate coverage and per-gate
pass status all match — the booleans alone stopped being acceptable evidence,
exactly like the power boolean before review-16's N117. A CPU artifact
discloses its device and the reference backend (it cannot certify the
CUDA/Triton parity layer, which needs the same runner on a GPU box).

**CUDA/Triton evidence is enforced, not disclosed (review-21).** The parity
gate's device was previously hard-wired to CPU, so the Triton backend could
never execute and no artifact could ever carry real kernel-parity evidence.
The runner now takes `--device auto|cpu|cuda`: `auto` (the default) picks
CUDA when available, `cuda` refuses to run without a GPU (RuntimeError
instead of a silent CPU fallback) and refuses to certify without an
importable Triton backend (a failed gate, never a reference-only skip), and
`cpu` records a reference-only artifact. On a CUDA run the parity gate
executes the Triton kernels alongside the reference twin and records
`backends_tested`, `triton_certified`, `cuda_available` and
`triton_available`. `validate_followup_design.py` now REJECTS gate-family
artifacts that lack actual Triton-backend execution evidence or were not
produced on a CUDA device: a passing CPU reference run certifies the
reference path only, never the Triton kernels the confirmatory training
will actually execute.

## Freeze and reporting rules

1. Implement missing pure-HCA variants and tests first.
2. Run CPU correctness gates and GPU/Triton parity gates.
3. Tune capacity only on training/validation data.
4. Complete simulation-based power analysis.
5. Freeze a new manifest, source commit, variant registry, seeds, document IDs,
   metrics, hypotheses, correction family, and FLOPs measurement protocol.
6. Only then access the held-out test split.
7. Write outputs to a new directory, e.g. `results_followup_confirmatory/`.
8. Never rewrite v12 results or silently revise the frozen v12 manifest.
9. A failed or incomplete arm remains missing; do not silently shrink the
   paired sample size or synthesize measurements.
10. Claims about Dynamic CSA, HCA, or equal-compute superiority are permitted
    only if the corresponding preregistered comparison passes its gates.

## Running the design validator

```bash
python validate_followup_design.py followup_design.template.json --verify-registry
python validate_followup_design.py followup_design.json --require-ready --repo .
python followup_power_sim.py power_sim_spec.json --seed-sweep 12,16,20,24,32
# CPU correctness gates + the CUDA/Triton parity certification run — a
# CPU-only artifact cannot certify the gate family (review-21):
python followup_gate_runner.py --study-id dynamic-csa-hca-followup-v1 \
    --device cuda --out analysis_followup/algorithmic_gates.json
python followup_doc_panel.py --study-id dynamic-csa-hca-followup-v1 \
    --min-docs 64 --out analysis_followup/doc_panel.json
python followup_flops_gate.py measure --variant full_rope_flops_matched \
    --mlp-ratio 2.69140625 --device cuda:0 --out measure_dense.json
python followup_flops_gate.py gate measure_csa.json measure_dense.json
```

The template is intentionally a draft.  The pure-HCA entries are real
variants, the four selection controls and their pattern-seeded twins are
registered, the FLOPs-matched Dense arm now has a registry entry plus an
ANALYTICAL capacity plan (`full_rope_flops_matched`; the run cfg routes it
through `exp_lib.flops_matched_mlp_ratio`, whose frozen-config solution is
mr = 689/256 = 2.69140625), the same-backbone dense isolation arm
(`full_rope_cos_sink`, review-17) is registered and declared as the
`dense_same_backbone` control, which the validator now requires, and the
five segmentation (boundary-generation) controls are registered and
declared in `design.segmentation_controls` (review-18), including the
random-boundary and task-learned-boundary controls the validator requires.
The remaining blockers are the
profiler-MEASURED FLOPs verification (now runnable via
`followup_flops_gate.py` on the certifying device; the analytical plan is
never the certificate), the pre-test power simulation (now runnable via
`followup_power_sim.py`, but it must be run on real validation-derived
effect/variance inputs and its artifact bound into
`statistics.power_simulation_artifact`), the algorithmic gates, and the
freeze metadata.  It must therefore still fail `--require-ready` until those
are completed and recorded.
