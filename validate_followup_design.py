#!/usr/bin/env python3
"""Fail-closed validator for the independent Dynamic-CSA/HCA follow-up plan.

This validates the *design record*, not model quality or experimental results.
It deliberately does not read, edit, or supersede confirmation_frozen.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REQUIRED_FACTORIAL = {
    ("CSA", "fixed"),
    ("CSA", "dynamic"),
    ("HCA", "fixed"),
    ("HCA", "dynamic"),
}
REQUIRED_HYPOTHESES = {
    "dynamic_minus_fixed_within_CSA",
    "dynamic_minus_fixed_within_HCA",
    "HCA_minus_CSA_under_fixed_segmentation",
    "attention_family_by_segmentation_interaction",
}
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# The power-simulation artifact must certify the plan it is quoted by: the
# binding below cross-checks study id, hypothesis family, seed count, target
# power, familywise alpha and the minimum simulated power.  A boolean alone
# ("power_simulation_completed": true) stops being acceptable evidence.
POWER_ARTIFACT_TOOL = "followup_power_sim.py"

# Same discipline for the algorithmic acceptance gates (review-19): a
# hand-set ``algorithmic_gates.<name> = true`` is not evidence — it must bind
# to a ``followup_gate_runner.py`` artifact whose tool, study id and every
# gate status match the plan.  Before this binding the seven booleans were
# exactly the rubber stamp N117 removed for the power flag.
GATES_ARTIFACT_TOOL = "followup_gate_runner.py"

# And the same for the frozen document panel (review-19): declaring
# ``document_ids_frozen_before_test_access`` / ``test_document_ids_frozen``
# without a real, non-synthetic, stratified, big-enough panel produced by
# ``followup_doc_panel.py`` is not evidence either.
DOC_PANEL_TOOL = "followup_doc_panel.py"

# The protocol's seven algorithmic acceptance gates (FOLLOWUP_CONFIRMATORY_
# PROTOCOL.md, "Algorithmic acceptance gates before training").  The gate
# flags and the runner's artifact must agree on this exact family.
REQUIRED_GATE_KEYS = (
    "prefix_invariance",
    "future_perturbation_and_gradient",
    "all_block_reference_equivalence",
    "fp32_and_bf16_forward_backward",
    "duplicate_selection_and_overlap_tests",
    "pure_hca_layer_registry_verified",
    "eager_and_kernel_parity",
)

# The four experimental conditions (the 2x2 factorial cells) whose PAIRED
# per-seed observations define the pre-registered contrasts (review-21).
# The four contrasts are linear combinations of the SAME paired panel, so
# they are correlated through the condition-level covariance: an effect
# model that simulates the four hypotheses independently cannot reproduce
# that correlation and cannot certify the familywise power.
REQUIRED_CONDITIONS = (
    "csa_fixed", "csa_dynamic", "hca_fixed", "hca_dynamic",
)
# Pre-registered contrast weights over the four conditions (the exact
# definitions the confirmatory analysis will apply to the paired panel).
CONDITION_CONTRASTS = {
    "dynamic_minus_fixed_within_CSA":      {"csa_dynamic": 1.0, "csa_fixed": -1.0},
    "dynamic_minus_fixed_within_HCA":      {"hca_dynamic": 1.0, "hca_fixed": -1.0},
    "HCA_minus_CSA_under_fixed_segmentation":
                                          {"hca_fixed": 1.0, "csa_fixed": -1.0},
    # (hca_dynamic - hca_fixed) - (csa_dynamic - csa_fixed)
    "attention_family_by_segmentation_interaction":
                                          {"hca_dynamic": 1.0, "csa_fixed": 1.0,
                                           "hca_fixed": -1.0, "csa_dynamic": -1.0},
}
# The only effect-model dists a power artifact may certify with: both
# simulate the four conditions JOINTLY per replicate.
JOINT_EFFECT_DISTS = ("joint_normal", "paired_bootstrap")
# The design-level declaration that the power model is the joint paired
# four-condition model (statistics.power_simulation_model).
POWER_SIMULATION_MODEL = "joint_four_condition_paired"


def _joint_alternative_means(model: dict) -> dict | None:
    """Per-hypothesis alternative means from a JOINT four-condition model.

    ``joint_normal``: the declared condition means combined with the
    pre-registered contrast weights.  ``paired_bootstrap``: the mean paired
    contrast over the observed condition rows.  Anything else — including a
    malformed table — returns None, and the caller fails closed on it.
    """

    def _num(value):
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(float(value)))

    dist = model.get("dist")
    if dist == "joint_normal":
        means = model.get("mean")
        if not isinstance(means, dict) or not all(
                _num(means.get(c)) for c in REQUIRED_CONDITIONS):
            return None
        return {h: sum(float(w) * float(means[c]) for c, w in weights.items())
                for h, weights in CONDITION_CONTRASTS.items()}
    if dist == "paired_bootstrap":
        rows = model.get("observed_conditions")
        if not isinstance(rows, list) or not rows:
            return None
        totals = {h: 0.0 for h in CONDITION_CONTRASTS}
        for row in rows:
            if not isinstance(row, dict) or not all(
                    _num(row.get(c)) for c in REQUIRED_CONDITIONS):
                return None
            for h, weights in CONDITION_CONTRASTS.items():
                totals[h] += sum(float(w) * float(row[c])
                                 for c, w in weights.items())
        return {h: totals[h] / len(rows) for h in totals}
    return None


def _power_artifact_errors(stats: dict, study_id, seeds, alpha, target_power,
                           minimum_effect_by_hypothesis, *,
                            repo: Path | None, manifest_dir: Path | None) -> list[str]:
    """Bind statistics.power_simulation_artifact to the design it certifies.

    Fail-closed: an unreadable artifact, a tool mismatch, or any field that
    does not match the declared plan is an error — the boolean
    ``power_simulation_completed`` alone is not evidence.
    """
    errors: list[str] = []

    def _safe_float(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        try:
            f = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return f if math.isfinite(f) else None

    plan_alpha = _safe_float(alpha)
    plan_target = _safe_float(target_power)
    seed_list = list(seeds) if isinstance(seeds, list) else []
    art = stats.get("power_simulation_artifact")
    if not isinstance(art, str) or not art.strip() or art.startswith("TODO"):
        errors.append("statistics.power_simulation_artifact must name the "
                      "followup_power_sim.py output JSON when "
                      "power_simulation_completed is true")
        return errors
    candidates = []
    for base in (manifest_dir, repo):
        if base is not None:
            p = (Path(base) / art).resolve()
            if p not in candidates:
                candidates.append(p)
    payload = None
    for p in candidates:
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            break
        except Exception:
            continue
    if not isinstance(payload, dict):
        errors.append(f"power_simulation_artifact {art!r} is not a readable "
                      f"JSON object (searched: {[str(c) for c in candidates]})")
        return errors
    if payload.get("tool") != POWER_ARTIFACT_TOOL:
        errors.append(f"power_simulation_artifact {art!r} was not produced by "
                      f"{POWER_ARTIFACT_TOOL} (tool={payload.get('tool')!r})")
    if payload.get("status") != "ok":
        errors.append(f"power_simulation_artifact status is {payload.get('status')!r}, "
                      f"not 'ok'")
    if payload.get("study_id") != study_id:
        errors.append(f"power_simulation_artifact study_id {payload.get('study_id')!r} "
                      f"does not match the plan's {study_id!r}")
    if set(payload.get("hypotheses") or []) != REQUIRED_HYPOTHESES:
        errors.append(f"power_simulation_artifact hypotheses "
                      f"{sorted(payload.get('hypotheses') or [])} do not match the "
                      f"pre-registered family {sorted(REQUIRED_HYPOTHESES)}")
    if payload.get("test") != "exact_two_sided_sign_flip" or payload.get("correction") != "holm":
        errors.append("power_simulation_artifact must record the exact "
                      "two-sided sign-flip test with Holm correction")
    art_seeds = payload.get("n_seeds")
    if not isinstance(art_seeds, int) or isinstance(art_seeds, bool) or art_seeds != len(seed_list):
        errors.append(f"power_simulation_artifact n_seeds {art_seeds!r} does not match "
                      f"the declared seed panel ({len(seed_list)} seeds)")
    art_alpha = _safe_float(payload.get("alpha"))
    if plan_alpha is None or art_alpha is None or abs(art_alpha - plan_alpha) > 1e-12:
        errors.append(f"power_simulation_artifact alpha {payload.get('alpha')!r} differs from "
                      f"the declared familywise alpha {alpha!r}")
    art_target = _safe_float(payload.get("target_power"))
    if plan_target is None or art_target is None or abs(art_target - plan_target) > 1e-12:
        errors.append(f"power_simulation_artifact target_power {payload.get('target_power')!r} "
                      f"differs from the declared target {target_power!r}")
    reps = payload.get("mc_replicates")
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 200:
        errors.append(f"power_simulation_artifact mc_replicates {reps!r} is below the "
                      f"200-replicate floor (fewer certifies nothing)")
    min_power = payload.get("min_power")
    mp = _safe_float(min_power)
    if mp is None or (plan_target is not None and mp < plan_target):
        errors.append(f"power_simulation_artifact min_power {min_power!r} does not clear "
                      f"the declared target power {target_power!r} — increase the seed "
                      f"count or revise the design, do not shrink the target")
    # The simulated power is itself estimated with Monte-Carlo error.  A
    # point estimate at/above 0.80 can still have a lower confidence bound
    # below 0.80, especially with only the minimum 200 replicates.  Require
    # the conservative lower bound over all four primary hypotheses.
    mc_lower = _safe_float(payload.get("min_power_ci95_lower"))
    if (mc_lower is None or
            (plan_target is not None and mc_lower < plan_target)):
        errors.append(
            "power_simulation_artifact min_power_ci95_lower "
            f"{payload.get('min_power_ci95_lower')!r} does not clear the "
            f"declared target power {target_power!r}; increase Monte-Carlo "
            "replicates and/or seed count, then regenerate the artifact")
    if isinstance(reps, int) and not isinstance(reps, bool) and reps < 5000:
        errors.append(
            f"power_simulation_artifact mc_replicates={reps} is below the "
            "recommended confirmatory-planning floor of 5000; use >=5000 "
            "replicates before freezing the design")
    # Bind the simulated alternatives to the pre-registered minimum meaningful
    # effects. Otherwise an optimistic power artifact could certify a design
    # using effects smaller than the claim's declared practical threshold.
    # review-21: the alternatives are read from a JOINT four-condition effect
    # model (the per-contrast means are derived with the pre-registered
    # contrast weights); the independent per-contrast dists can no longer
    # certify anything.
    model = payload.get("effect_model")
    if not isinstance(model, dict):
        errors.append("power_simulation_artifact has no effect_model")
    else:
        dist = model.get("dist")
        if dist not in JOINT_EFFECT_DISTS:
            errors.append(
                f"power_simulation_artifact effect_model.dist {dist!r} cannot "
                f"certify the pre-registered correlated family — the four "
                f"contrasts are computed from the same paired panel and must "
                f"be simulated jointly ({' / '.join(JOINT_EFFECT_DISTS)})")
        if isinstance(minimum_effect_by_hypothesis, dict):
            alternatives = _joint_alternative_means(model)
            for hypothesis, minimum in minimum_effect_by_hypothesis.items():
                if (isinstance(minimum, bool) or not isinstance(minimum, (int, float))
                        or not math.isfinite(float(minimum)) or float(minimum) <= 0):
                    continue  # The structural validator reports the malformed threshold.
                value = (alternatives.get(hypothesis)
                         if isinstance(alternatives, dict) else None)
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))
                        or abs(float(value)) + 1e-12 < float(minimum)):
                    errors.append(
                        f"power_simulation_artifact alternative for {hypothesis} "
                        f"does not reach its pre-registered minimum effect "
                        f"({value!r} vs {minimum!r})")
    return errors


def _read_artifact(rel_path, plan, repo, manifest_dir, *, tool_field, label):
    """Resolve an artifact path against the manifest dir and the repo.

    Returns (payload_or_None, errors).  A non-string/TODO/empty path, or an
    unreadable file, is an error — never a silent skip.
    """
    errors: list[str] = []
    if not isinstance(rel_path, str) or not rel_path.strip() or rel_path.startswith("TODO"):
        errors.append(f"{label} must name the producing tool's output JSON")
        return None, errors
    candidates = []
    for base in (manifest_dir, repo):
        if base is not None:
            p = (Path(base) / rel_path).resolve()
            if p not in candidates:
                candidates.append(p)
    for p in candidates:
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                return payload, []
        except Exception:
            continue
    errors.append(f"{label} {rel_path!r} is not a readable JSON object "
                  f"(searched: {[str(c) for c in candidates]})")
    return None, errors


def _gates_artifact_errors(gates: dict, plan: dict, *, repo: Path | None,
                           manifest_dir: Path | None) -> list[str]:
    """Bind every true algorithmic-gate flag to a real runner artifact.

    Fail-closed: ``algorithmic_gates.<name> = true`` without a matching
    ``algorithmic_gates.artifact`` produced by ``followup_gate_runner.py``
    is an error.  The artifact must cover ALL required gates (a partial run
    certifies nothing), every gate must be ``pass`` (a single failing gate
    fails the plan), and the study id must match.  Device/backend coverage
    is ENFORCED, not merely disclosed (review-21): a CPU artifact records
    the reference backend only and can never certify the gate family —
    the confirmatory training runs the Triton kernels on GPU, so the
    artifact must carry actual Triton-backend execution evidence from a
    CUDA device.
    """
    errors: list[str] = []
    study_id = plan.get("study_id")
    declared_true = [k for k in REQUIRED_GATE_KEYS if gates.get(k) is True]
    if not declared_true:
        return errors
    art = gates.get("artifact")
    payload, read_errors = _read_artifact(
        art, plan, repo, manifest_dir,
        tool_field="tool", label="algorithmic_gates.artifact")
    errors.extend(read_errors)
    if payload is None:
        return errors
    if payload.get("tool") != GATES_ARTIFACT_TOOL:
        errors.append(f"algorithmic_gates.artifact was not produced by "
                      f"{GATES_ARTIFACT_TOOL} (tool={payload.get('tool')!r})")
    if payload.get("status") != "ok":
        errors.append(f"algorithmic_gates.artifact status is {payload.get('status')!r}, "
                      f"not 'ok' (failed_gates={payload.get('failed_gates')!r})")
    if payload.get("study_id") != study_id:
        errors.append(f"algorithmic_gates.artifact study_id "
                      f"{payload.get('study_id')!r} does not match the plan's "
                      f"{study_id!r}")
    art_gates = payload.get("gates")
    if not isinstance(art_gates, dict):
        errors.append("algorithmic_gates.artifact carries no per-gate table")
        return errors
    missing = [k for k in REQUIRED_GATE_KEYS if k not in art_gates]
    if missing:
        errors.append(f"algorithmic_gates.artifact does not cover every required "
                      f"gate (missing: {sorted(missing)}) — a partial gate run "
                      "certifies nothing")
    for k in REQUIRED_GATE_KEYS:
        entry = art_gates.get(k)
        gstatus = entry.get("status") if isinstance(entry, dict) else None
        if k in declared_true and gstatus != "pass":
            errors.append(f"algorithmic_gates.{k} is declared true but the "
                          f"artifact reports status {gstatus!r}")
        elif isinstance(entry, dict) and gstatus != "pass":
            errors.append(f"algorithmic_gates.artifact gate {k} reports "
                          f"{gstatus!r} — the gate family fails as a whole")

    # A CPU reference run cannot certify CUDA/Triton kernel parity.
    parity = art_gates.get("eager_and_kernel_parity")
    if not isinstance(parity, dict):
        errors.append(
            "algorithmic_gates.artifact has no kernel parity evidence"
        )
    else:
        backends = parity.get("backends_tested")
        if not isinstance(backends, list) or "triton" not in backends:
            errors.append(
                "algorithmic_gates.artifact does not contain actual "
                "Triton backend execution evidence"
            )

        if parity.get("triton_certified") is not True:
            errors.append(
                "algorithmic_gates.artifact does not certify Triton parity"
            )

        if parity.get("status") != "pass":
            errors.append(
                "algorithmic_gates.eager_and_kernel_parity did not pass"
            )

    if payload.get("device") not in ("cuda", "cuda:0"):
        errors.append(
            "algorithmic_gates.artifact was not produced on a CUDA device"
        )

    return errors


def _doc_panel_artifact_errors(plan: dict, evaluation: dict, freeze: dict, *,
                               repo: Path | None,
                               manifest_dir: Path | None) -> list[str]:
    """Bind the frozen-document-ID STATE flag to a real frozen panel artifact.

    Fail-closed: ``freeze.test_document_ids_frozen`` set true without a
    ``followup_doc_panel.py`` artifact (non-synthetic, big enough for the
    declared minimum, unique ids, zero train/val overlap) is an error.
    ``evaluation.document_ids_frozen_before_test_access`` is a DESIGN PROMISE
    (the template must declare it true) and is deliberately NOT the binding
    hook — the binding fires on the state claim that the panel is already
    frozen, which is exactly where a rubber stamp would live.  A synthetic
    panel is test machinery and can never certify a real freeze.
    """
    errors: list[str] = []
    study_id = plan.get("study_id")
    claimed = freeze.get("test_document_ids_frozen") is True
    if not claimed:
        return errors
    art = evaluation.get("document_panel_artifact") or freeze.get("document_panel_artifact")
    payload, read_errors = _read_artifact(
        art, plan, repo, manifest_dir,
        tool_field="tool", label="evaluation.document_panel_artifact")
    errors.extend(read_errors)
    if payload is None:
        return errors
    if payload.get("tool") != DOC_PANEL_TOOL:
        errors.append(f"document_panel_artifact was not produced by "
                      f"{DOC_PANEL_TOOL} (tool={payload.get('tool')!r})")
    if payload.get("status") != "ok":
        errors.append(f"document_panel_artifact status is {payload.get('status')!r}")
    if payload.get("study_id") != study_id:
        errors.append(f"document_panel_artifact study_id "
                      f"{payload.get('study_id')!r} does not match the plan's "
                      f"{study_id!r}")
    if payload.get("synthetic") is not False:
        errors.append("document_panel_artifact is SYNTHETIC — synthetic panels "
                      "are test machinery and can never certify a real frozen "
                      "evaluation population")
    min_docs = evaluation.get("minimum_distinct_documents")
    panel_n = payload.get("panel_documents")
    if not isinstance(panel_n, int) or isinstance(panel_n, bool):
        errors.append(f"document_panel_artifact panel_documents {panel_n!r} is "
                      "not an integer")
    elif isinstance(min_docs, int) and not isinstance(min_docs, bool) and panel_n < min_docs:
        errors.append(f"document_panel_artifact panel has {panel_n} documents, "
                      f"below the declared minimum {min_docs}")
    doc_ids = payload.get("doc_ids")
    if not isinstance(doc_ids, list) or not doc_ids:
        errors.append("document_panel_artifact carries no doc_ids list")
    elif isinstance(panel_n, int) and len(doc_ids) != panel_n:
        errors.append(f"document_panel_artifact doc_ids count {len(doc_ids)} does "
                      f"not match panel_documents {panel_n}")
    elif len(set(map(str, doc_ids))) != len(doc_ids):
        errors.append("document_panel_artifact doc_ids contains duplicates")
    overlap = ((payload.get("overlap_check") or {}).get("overlapping_documents")
               if isinstance(payload.get("overlap_check"), dict) else None)
    if overlap is None:
        errors.append("document_panel_artifact lacks the train/val overlap "
                      "check block")
    elif overlap != 0:
        errors.append(f"document_panel_artifact panel overlaps train/validation "
                      f"with {overlap} documents — leaked documents can never "
                      "enter a frozen evaluation panel")
    if not payload.get("panel_sha256_uint64_le"):
        errors.append("document_panel_artifact lacks the panel content digest")
    if not payload.get("read_files") or not isinstance(payload.get("read_files"), dict):
        errors.append("document_panel_artifact lacks the sidecar read manifest")
    return errors


def _registry_errors(plan: dict, repo: Path) -> list[str]:
    """Check that the design's variant IDs exist AND have the declared shape.

    The structural validator alone cannot tell a pure-HCA arm from the hybrid
    alternation: both are just strings.  Importing the repository's variant
    registry (``exp_lib.make_layer_cfgs`` after ``v7_supp`` installs the RoPE
    variants) turns the design record into a machine-checkable claim about the
    code that would actually run.

    This is a *design/code consistency* check, not evidence that the arms
    train well or that the hypotheses are true.
    """
    import sys

    errors: list[str] = []
    repo = Path(repo).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        import exp_lib as L  # noqa: PLC0415 — imported lazily, tests may skip
        import v7_supp  # noqa: F401,PLC0415 — installs the *_rope registry
    except Exception as exc:  # pragma: no cover - environment dependent
        return [f"cannot import the variant registry from {repo}: "
                f"{type(exc).__name__}: {exc}"]

    design = plan.get("design") if isinstance(plan.get("design"), dict) else {}
    for arm in design.get("factorial_arms") or []:
        if not isinstance(arm, dict):
            continue
        variant = arm.get("variant")
        aid = arm.get("id")
        if not isinstance(variant, str) or not variant or variant.startswith("TODO"):
            errors.append(f"{aid}: variant is not an implemented registry entry: {variant!r}")
            continue
        try:
            cfgs = L.make_layer_cfgs(3, variant)
        except Exception as exc:
            errors.append(f"{aid}: make_layer_cfgs({variant!r}) failed: "
                          f"{type(exc).__name__}: {exc}")
            continue
        if not cfgs:
            errors.append(f"{aid}: make_layer_cfgs({variant!r}) returned no layers")
            continue
        family = str(arm.get("family", "")).lower()
        if family in ("csa", "hca"):
            kinds = [str(getattr(c, "kind", "")) for c in cfgs]
            if any(k != family for k in kinds):
                errors.append(
                    f"{aid}: variant {variant!r} is not a pure {family.upper()} arm "
                    f"(layer kinds {kinds}); a hybrid arm cannot answer the "
                    f"{family.upper()} hypothesis")
        seg = str(arm.get("segmentation", ""))
        dynamic = [bool(getattr(c, "dynamic", False)) for c in cfgs]
        if seg == "dynamic" and not all(dynamic):
            errors.append(f"{aid}: declared dynamic but not every layer is dynamic: {dynamic}")
        if seg == "fixed" and any(dynamic):
            errors.append(f"{aid}: declared fixed but at least one layer is dynamic: {dynamic}")
        # pattern_seed (review-15): a control arm may declare the
        # connection-pattern seed explicitly; the registry must resolve the
        # SAME seed on every layer, and only the hash-based re-randomized
        # controls (random_each / random_dist) may carry a nonzero one.
        declared_ps = arm.get("pattern_seed")
        if declared_ps is not None:
            if (not isinstance(declared_ps, int) or isinstance(declared_ps, bool)
                    or declared_ps < 0):
                errors.append(f"{aid}: pattern_seed must be a non-negative integer, "
                              f"got {declared_ps!r}")
            else:
                resolved = {int(getattr(c, "pattern_seed", 0) or 0) for c in cfgs}
                modes = {str(getattr(c, "indexer_mode", "learned")) for c in cfgs}
                if len(resolved) != 1 or resolved != {int(declared_ps)}:
                    errors.append(f"{aid}: declared pattern_seed={declared_ps} but the "
                                  f"variant resolves to {sorted(resolved)}")
                if declared_ps != 0 and not modes <= {"random_each", "random_dist"}:
                    errors.append(f"{aid}: a nonzero pattern_seed requires the hash-based "
                                  f"controls (random_each/random_dist), got modes {sorted(modes)}")

    for entry in design.get("selection_controls") or []:
        # The protocol's mechanism-isolation selection controls (random /
        # re-randomized / distance-matched / nearest / stride selectors, each
        # optionally under connection-pattern seeds independent of the
        # training seed).  Same registry checks as a factorial arm: the
        # declared variant must exist, and a declared pattern_seed must be
        # what the registry actually resolves.
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant")
        sid = entry.get("id")
        if not isinstance(variant, str) or not variant or variant.startswith("TODO"):
            errors.append(f"{sid}: selection-control variant is not an implemented "
                          f"registry entry: {variant!r}")
            continue
        try:
            cfgs = L.make_layer_cfgs(3, variant)
        except Exception as exc:
            errors.append(f"{sid}: make_layer_cfgs({variant!r}) failed: "
                          f"{type(exc).__name__}: {exc}")
            continue
        declared_ps = entry.get("pattern_seed")
        if declared_ps is not None:
            if (not isinstance(declared_ps, int) or isinstance(declared_ps, bool)
                    or declared_ps < 0):
                errors.append(f"{sid}: pattern_seed must be a non-negative integer, "
                              f"got {declared_ps!r}")
            else:
                resolved = {int(getattr(c, "pattern_seed", 0) or 0) for c in cfgs}
                if len(resolved) != 1 or resolved != {int(declared_ps)}:
                    errors.append(f"{sid}: declared pattern_seed={declared_ps} but the "
                                  f"variant resolves to {sorted(resolved)}")

    for entry in design.get("segmentation_controls") or []:
        # review-18: the dynamic-block attribution controls.  Same registry
        # checks as a factorial arm: the declared variant must exist and must
        # resolve the declared boundary-generation mechanism on every layer —
        # a control that silently resolves to another segmentation mechanism
        # answers a different question than the one declared.
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant")
        gid = entry.get("id")
        if not isinstance(variant, str) or not variant or variant.startswith("TODO"):
            errors.append(f"{gid}: segmentation-control variant is not an implemented "
                          f"registry entry: {variant!r}")
            continue
        try:
            cfgs = L.make_layer_cfgs(3, variant)
        except Exception as exc:
            errors.append(f"{gid}: make_layer_cfgs({variant!r}) failed: "
                          f"{type(exc).__name__}: {exc}")
            continue
        mechanism = str(entry.get("mechanism", ""))
        chunkings = {str(getattr(c, "chunking", "")) for c in cfgs}
        policies = {str(getattr(c, "boundary_policy", "threshold")) for c in cfgs}
        clmults = {float(getattr(c, "comp_lambda_mult", 1.0)) for c in cfgs}
        dynamics = {bool(getattr(c, "dynamic", False)) for c in cfgs}
        if not dynamics == {True}:
            errors.append(f"{gid}: a segmentation control must be a dynamic arm "
                          f"(resolved dynamic={sorted(dynamics)})")
        if mechanism == "cosine_threshold_no_comp_reg":
            if not chunkings == {"cosine_learnable"} or not policies == {"threshold"}:
                errors.append(f"{gid}: mechanism cosine_threshold_no_comp_reg must resolve "
                              f"chunking=cosine_learnable with boundary_policy=threshold "
                              f"(got chunkings={sorted(chunkings)}, policies={sorted(policies)})")
            if clmults != {0.0}:
                errors.append(f"{gid}: mechanism cosine_threshold_no_comp_reg must zero the "
                              f"compression regularizer on every layer (comp_lambda_mult="
                              f"{sorted(clmults)})")
        elif mechanism == "task_learned_boundary":
            if not policies == {"reinforce"}:
                errors.append(f"{gid}: mechanism task_learned_boundary must resolve "
                              f"boundary_policy=reinforce on every layer (got {sorted(policies)}); "
                              f"a threshold arm is not task-learned and must not carry this label")
            if not chunkings == {"cosine_learnable"}:
                errors.append(f"{gid}: mechanism task_learned_boundary requires the sampled "
                              f"cosine gate (chunking=cosine_learnable, got {sorted(chunkings)})")
        elif mechanism == "random_boundary":
            if not chunkings == {"random"}:
                errors.append(f"{gid}: mechanism random_boundary must resolve "
                              f"chunking=random (content-keyed hash cuts) on every layer "
                              f"(got {sorted(chunkings)})")
        elif mechanism == "oracle_boundary":
            if not chunkings == {"oracle"}:
                errors.append(f"{gid}: mechanism oracle_boundary must resolve "
                              f"chunking=oracle (token-id reference cuts) on every layer "
                              f"(got {sorted(chunkings)})")
            note = str(entry.get("note", ""))
            if "boundary_token_ids" not in note and "punctuation" not in note:
                errors.append(f"{gid}: an oracle_boundary control must document its reference "
                              f"source (exp_lib.boundary_token_ids punctuation/eos set) and that "
                              f"the id set must be registered via "
                              f"model.set_boundary_token_ids before training/evaluation")
        else:
            errors.append(f"{gid}: unknown segmentation-control mechanism {mechanism!r}; "
                          f"expected cosine_threshold_no_comp_reg / task_learned_boundary / "
                          f"random_boundary / oracle_boundary")

    for entry in design.get("dense_controls") or []:
        if not isinstance(entry, dict):
            continue
        variant = entry.get("variant")
        eid = entry.get("id")
        if not isinstance(variant, str) or not variant or variant.startswith("TODO"):
            errors.append(f"{eid}: dense variant is not an implemented registry entry: {variant!r}")
            continue
        try:
            cfgs = L.make_layer_cfgs(3, variant)
        except Exception as exc:
            errors.append(f"{eid}: make_layer_cfgs({variant!r}) failed: "
                          f"{type(exc).__name__}: {exc}")
            continue
        if any(str(getattr(c, "kind", "")) != "full" for c in cfgs):
            errors.append(f"{eid}: variant {variant!r} is not a dense/full-attention arm")
        # A FLOPs-matched declaration must point at a run cfg that actually
        # routes the arm through the analytical solver (flops_matched set +
        # reference); the registry entry alone only fixes the layer shape.
        if str(entry.get("matching", "")) == "measured_training_flops":
            _note = str(entry.get("note", ""))
            if "analytical" not in _note and "flops_matched_mlp_ratio" not in _note:
                errors.append(
                    f"{eid}: a measured_training_flops control must document its capacity "
                    f"planning source (run-cfg flops_matched set -> flops_matched_mlp_ratio) "
                    f"and that the 1% profiler gate, not the analytical equality, accepts "
                    f"the arm as compute-matched")
        # review-17: a declared same_backbone control must really resolve to
        # the isolation arm — cosine-normalized q/k (scale 1.0), a sink, the
        # shared qk RMSNorm and RoPE.  A plain dense variant under this
        # `matching` label would silently re-create the confound the control
        # exists to remove, so the resolved cfg is checked field by field.
        if str(entry.get("matching", "")) == "same_backbone":
            _bad = [f for f in (
                "full_cosine", "full_sink", "qk_norm", "rope") if not all(bool(getattr(c, f, False)) for c in cfgs)]
            if _bad:
                errors.append(
                    f"{eid}: a same_backbone control must resolve {variant!r} with "
                    f"full_cosine/full_sink/qk_norm/rope all true on every layer; "
                    f"missing {sorted(_bad)} — a plain dense arm cannot carry the "
                    f"same-backbone isolation label")
            _note = str(entry.get("note", ""))
            if "scale" not in _note or "sink" not in _note:
                errors.append(
                    f"{eid}: a same_backbone control must document what it matches "
                    f"(cosine normalization at scale 1.0, the sink, the kernel family) "
                    f"and that the remaining deltas are the mechanism under test")
    return errors


def validate(plan: dict, require_ready: bool = False, *,
             verify_registry: bool = False, repo: Path | None = None,
             manifest_dir: Path | None = None) -> list[str]:
    errors: list[str] = []

    def need(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    def section(name: str) -> dict:
        value = plan.get(name)
        if value is None:
            return {}
        if not isinstance(value, dict):
            need(False, f"{name} must be a JSON object")
            return {}
        return value

    def object_list(name: str, owner: dict) -> list:
        value = owner.get(name)
        if value is None:
            return []
        if not isinstance(value, list):
            need(False, f"{name} must be a JSON array")
            return []
        return value

    def add_unique(values: set, value: object, message: str,
                   duplicate_message: str) -> None:
        try:
            duplicate = value in values
        except TypeError:
            need(False, message)
            return
        need(not duplicate, duplicate_message)
        values.add(value)

    need(isinstance(plan, dict), "root must be a JSON object")
    if not isinstance(plan, dict):
        return errors

    need(plan.get("schema_version") == 1, "schema_version must equal 1")
    need(bool(plan.get("study_id")), "study_id is required")

    freeze = section("freeze")
    design = section("design")
    compute = section("compute_matching")
    evaluation = section("evaluation")
    stats = section("statistics")
    gates = section("algorithmic_gates")

    arms = object_list("factorial_arms", design)
    seen_ids = set()
    seen_cells = set()
    for arm in arms:
        if not isinstance(arm, dict):
            errors.append("each factorial arm must be an object")
            continue
        aid = arm.get("id")
        need(bool(aid), f"factorial arm id missing: {aid!r}")
        if aid is not None:
            add_unique(seen_ids, aid,
                       f"factorial arm id must be hashable: {aid!r}",
                       f"factorial arm id duplicated: {aid!r}")
        cell = (arm.get("family"), arm.get("segmentation"))
        add_unique(seen_cells, cell,
                   f"factorial cell must be hashable: {cell!r}",
                   f"duplicate factorial cell: {cell}")
        need(bool(arm.get("variant")), f"{aid}: variant is required")
    need(seen_cells == REQUIRED_FACTORIAL,
         f"factorial cells must be exactly {sorted(REQUIRED_FACTORIAL)}")

    dense = object_list("dense_controls", design)
    dense_kinds = set()
    for entry in dense:
        if not isinstance(entry, dict):
            need(False, "each dense control must be an object")
            continue
        kind = entry.get("matching")
        try:
            dense_kinds.add(kind)
        except TypeError:
            need(False, "dense control matching must be hashable")
    need({"parameter_count", "measured_training_flops"} <= dense_kinds,
         "separate parameter-matched and measured-FLOPs-matched Dense controls are required")
    # review-17: the protocol's mechanism-isolation section requires a
    # single-factor ("same-backbone") version of the dense comparison before
    # any mechanism wording, so the design record must declare one — a plan
    # that only carries the two capacity-matched references cannot support
    # the selector-only/mechanism contrasts the protocol promises.
    need("same_backbone" in dense_kinds,
         "a same_backbone dense isolation control is required "
         "(FOLLOWUP mechanism-isolation: normalization/scale/sink/kernel-matched dense arm)")

    # review-18: the external review's dynamic-block attribution table — a
    # factorial that only contains dynamic arms cannot attribute a
    # dynamic-vs-fixed gain to boundary placement, compression-rate change or
    # the task signal itself.  A design with any dynamic segmentation arm
    # must therefore also declare (a) a random-boundary control (rate-matched
    # arbitrary placement) and (b) a task-learned boundary control (the
    # REINFORCE arm whose discrete cuts receive the LM-loss gradient); the
    # remaining ablations (cosine-without-comp-reg, oracle boundary) are
    # strongly recommended and checked by the registry pass when declared.
    seg_controls = object_list("segmentation_controls", design)
    seg_mechanisms = set()
    for entry in seg_controls:
        if not isinstance(entry, dict):
            need(False, "each segmentation control must be an object")
            continue
        mech = entry.get("mechanism")
        try:
            seg_mechanisms.add(mech)
        except TypeError:
            need(False, "segmentation control mechanism must be hashable")
    need("random_boundary" in seg_mechanisms,
         "a random_boundary segmentation control is required (rate-matched arbitrary "
         "boundary placement; without it a dynamic-vs-fixed gain cannot be "
         "distinguished from a compression-rate change)")
    need("task_learned_boundary" in seg_mechanisms,
         "a task_learned_boundary segmentation control is required (the REINFORCE "
         "arm whose sampled cuts receive the LM-loss gradient; without it the design "
         "cannot separate task-driven boundaries from the threshold heuristic)")

    seeds = design.get("seeds")
    need(isinstance(seeds, list) and len(seeds) >= 12,
         "at least 12 predeclared seeds are required for the default four-test family")
    if isinstance(seeds, list):
        valid_seeds = all(isinstance(s, int) and not isinstance(s, bool) and s >= 0
                          for s in seeds)
        need(valid_seeds, "seeds must be non-negative integers")
        if valid_seeds:
            need(len(seeds) == len(set(seeds)), "seed list contains duplicates")
    need(design.get("same_seed_data_order") is True, "paired arms must share per-seed data order")
    need(design.get("same_training_token_budget") is True, "paired arms must share the registered token budget")
    need(design.get("same_optimizer_schedule") is True, "paired arms must share optimizer/schedule")

    tol = compute.get("training_flops_tolerance_fraction")
    need(compute.get("profiler_measured") is True, "FLOPs matching must use profiler-measured FLOPs")
    need(isinstance(tol, (int, float)) and not isinstance(tol, bool) and 0 < tol <= 0.01,
         "training FLOPs tolerance must be in (0, 0.01]")
    need(compute.get("inference_flops_reported") is True, "inference FLOPs must be reported")
    need(compute.get("wall_clock_is_not_flops_proxy") is True,
         "wall-clock time cannot be used as a FLOPs proxy")
    need(compute.get("unsupported_operator_policy") == "refuse_flops_matched_claim",
         "unsupported profiler operators must fail closed")

    min_docs = evaluation.get("minimum_distinct_documents")
    need(isinstance(min_docs, int) and not isinstance(min_docs, bool) and min_docs >= 64,
         "evaluation must include at least 64 distinct documents (or the full test set)")
    need(evaluation.get("document_ids_frozen_before_test_access") is True,
         "document IDs must be frozen before test access")
    reps = evaluation.get("document_level_bootstrap_replicates")
    need(isinstance(reps, int) and not isinstance(reps, bool) and reps >= 10000,
         "document-level bootstrap must use at least 10,000 replicates")
    need(evaluation.get("test_data_used_for_tuning") is False,
         "test data must not be used for tuning or model selection")
    need(evaluation.get("document_level_bootstrap_replicates") and
         evaluation.get("document_bootstrap_unit", "document") == "document",
         "bootstrap unit must be document, not window")

    raw_hypotheses = stats.get("primary_hypotheses")
    if raw_hypotheses is None:
        raw_hypotheses = []
    hypotheses = set()
    if not isinstance(raw_hypotheses, list):
        need(False, "primary_hypotheses must be a JSON array")
    else:
        for item in raw_hypotheses:
            try:
                hypotheses.add(item)
            except TypeError:
                need(False, "primary hypotheses must be hashable strings")
    need(hypotheses == REQUIRED_HYPOTHESES,
         f"primary hypotheses must be exactly {sorted(REQUIRED_HYPOTHESES)}")
    need(stats.get("paired_by") == "seed", "primary comparisons must be paired by seed")
    need(stats.get("test") == "exact_two_sided_sign_flip", "exact two-sided sign-flip test required")
    need(stats.get("correction") == "Holm", "Holm correction required")
    # review-21: the power model itself is a design commitment.  The four
    # primary contrasts are computed from the SAME paired per-seed panel, so
    # their cross-correlation is part of the familywise error structure: an
    # independent per-contrast simulation loses it and cannot certify this
    # design.  The template declares the joint four-condition model and the
    # power artifact's effect_model must match that family.
    need(stats.get("power_simulation_model") == POWER_SIMULATION_MODEL,
         "statistics.power_simulation_model must be "
         f"{POWER_SIMULATION_MODEL!r} — the four contrasts share one paired "
         "panel, so the power model must simulate the four conditions "
         "jointly (independent per-contrast simulation loses the "
         "cross-contrast correlation)")
    alpha = stats.get("familywise_alpha")
    try:
        alpha_ok = (isinstance(alpha, (int, float)) and not isinstance(alpha, bool)
                    and math.isfinite(float(alpha)) and 0 < alpha <= 0.05)
    except (TypeError, ValueError, OverflowError):
        alpha_ok = False
    need(alpha_ok, "familywise alpha must be in (0, 0.05]")
    # Statistical significance and practical importance are distinct. Require
    # a pre-registered minimum meaningful effect for every primary contrast.
    min_effect = stats.get("minimum_effect")
    min_effect_by_hypothesis = (
        min_effect.get("absolute_delta_by_hypothesis")
        if isinstance(min_effect, dict) else None)
    need(isinstance(min_effect, dict),
         "statistics.minimum_effect must define pre-registered meaningful effects")
    if isinstance(min_effect, dict):
        need(min_effect.get("metric") == "pooled_nll_per_token",
             "minimum_effect.metric must be pooled_nll_per_token")
        need(isinstance(min_effect.get("rationale"), str)
             and bool(min_effect.get("rationale", "").strip()),
             "minimum_effect.rationale must justify the thresholds")
        need(min_effect.get("source") ==
             "validation-only; freeze before held-out test access",
             "minimum_effect.source must be validation-only and pre-test")
    need(isinstance(min_effect_by_hypothesis, dict)
         and set(min_effect_by_hypothesis) == REQUIRED_HYPOTHESES,
         "minimum_effect.absolute_delta_by_hypothesis must define all four contrasts")
    if isinstance(min_effect_by_hypothesis, dict):
        for hypothesis in REQUIRED_HYPOTHESES:
            value = min_effect_by_hypothesis.get(hypothesis)
            need(isinstance(value, (int, float)) and not isinstance(value, bool)
                 and math.isfinite(float(value)) and float(value) > 0,
                 f"minimum meaningful effect for {hypothesis} must be finite and positive")
    n = len(seeds) if isinstance(seeds, list) else 0
    m = len(REQUIRED_HYPOTHESES)
    p_floor = 2 / (2 ** n) if n else math.inf
    need(alpha_ok and n > 0 and m * p_floor < alpha,
         f"exact sign-flip resolution cannot clear first Holm threshold: m*2/2^n={m*p_floor:g}")
    sim_done = stats.get("power_simulation_completed") is True
    need(sim_done, "simulation-based power analysis must be completed before freeze")
    if sim_done:
        # Fail closed: bind the boolean to the artifact followup_power_sim.py
        # actually produced — study id, family, seed panel, alpha, target and
        # minimum simulated power must all match the declared plan.
        errors.extend(_power_artifact_errors(
            stats, plan.get("study_id"), seeds, alpha, stats.get("target_power"),
            min_effect_by_hypothesis,
            repo=repo, manifest_dir=manifest_dir))
    need(stats.get("report_per_seed_differences") is True, "per-seed differences must be reported")
    need(stats.get("report_effect_sizes_and_confidence_intervals") is True,
         "effect sizes and confidence intervals must be reported")
    # A pre-registered test needs a stopping rule: without one, the number of
    # looks (and therefore the error rate) is chosen after seeing the data.
    # This study is a single fixed-n look; interim looks/sequential stopping
    # would require their own alpha-spending registration.
    need(stats.get("stopping_rule") == "single_look_fixed_n",
         "statistics.stopping_rule must be 'single_look_fixed_n' for this design")
    need(stats.get("n_looks") == 1,
         "statistics.n_looks must be 1 (no interim analysis registered)")
    need(stats.get("interim_analysis_planned") is False,
         "interim_analysis_planned must be false for a single-look design")

    required_gates = REQUIRED_GATE_KEYS
    for key in required_gates:
        need(gates.get(key) is True, f"algorithmic gate is not passed: {key}")
    # review-19: the gate booleans bind to the runner artifact exactly the
    # way the power boolean binds to its simulation artifact (N117) — the
    # flags alone stopped being acceptable evidence.
    errors.extend(_gates_artifact_errors(gates, plan, repo=repo,
                                         manifest_dir=manifest_dir))
    # review-19: the frozen-document-ID flags bind to a real frozen panel
    # artifact; a hand-set "document_ids_frozen" boolean is not evidence.
    errors.extend(_doc_panel_artifact_errors(plan, evaluation, freeze,
                                             repo=repo,
                                             manifest_dir=manifest_dir))

    if require_ready:
        need(plan.get("status") == "preregistered", "status must be preregistered")
        need(bool(freeze.get("registered_at_utc")), "registered_at_utc is required")
        need(bool(SHA_RE.fullmatch(str(freeze.get("source_commit") or ""))),
             "freeze.source_commit must be a 40-character Git SHA")
        need(freeze.get("test_split_accessed") is False,
             "test split must not have been accessed before registration")
        need(freeze.get("test_document_ids_frozen") is True,
             "test document IDs must be frozen")
        need(bool(freeze.get("output_dir")) and
             freeze.get("output_dir") != "results_lm_test",
             "follow-up output_dir must be separate from v12 results")
        for arm in arms:
            if not isinstance(arm, dict):
                continue
            variant = str(arm.get("variant", ""))
            need(bool(variant) and not variant.startswith("TODO"),
                 f"{arm.get('id')}: replace TODO with an implemented pure variant")
        for arm in dense:
            if not isinstance(arm, dict):
                continue
            variant = str(arm.get("variant", ""))
            need(bool(variant) and not variant.startswith("TODO"),
                 f"{arm.get('id')}: replace TODO with an implemented Dense variant")

    if verify_registry or require_ready:
        if repo is None:
            errors.append("registry verification requested without a repository path")
        else:
            errors.extend(_registry_errors(plan, Path(repo)))

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--require-ready", action="store_true",
                        help="require a frozen, test-unaccessed preregistration")
    parser.add_argument("--verify-registry", action="store_true",
                        help="import the repository variant registry and check that "
                             "every declared arm exists and is pure (implied by --require-ready)")
    parser.add_argument("--repo", type=Path, default=None,
                        help="repository root for --verify-registry (default: the manifest's directory)")
    args = parser.parse_args()
    try:
        plan = json.loads(args.manifest.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"INVALID: cannot read JSON: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    errors = validate(plan, require_ready=args.require_ready,
                      verify_registry=args.verify_registry,
                      repo=args.repo or args.manifest.resolve().parent,
                      manifest_dir=args.manifest.resolve().parent)
    if errors:
        print(f"NOT READY ({len(errors)} issue(s))")
        for error in errors:
            print(f"- {error}")
        return 1
    print("STRUCTURE OK")
    if not args.require_ready:
        print("NOTE: structural validity is not preregistration, execution, or scientific validation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
