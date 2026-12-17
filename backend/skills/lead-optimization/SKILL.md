---
name: Lead Optimization
description: Multi-parameter small-molecule lead optimization -- moving target properties while holding others within one-sided or two-sided tolerances, satisfying drug-likeness and similarity floors, tracking candidates in the Candidate Ledger (query_candidates, best_candidate, record_candidates), and submitting verified deliverables (submit_artifact). Use whenever optimising a lead compound, sweeping analogs/R-groups against property bounds, or evaluating multiple candidate molecules across turns.
allowed_tools:
  - molecule_gates
  - admet_predict
  - chembl_search
  - rank_by_labeled_actives
  - query_candidates
  - best_candidate
  - record_candidates
  - submit_artifact
  - python_execute
  - vina_dock
  - boltz2
---

# Lead Optimization & The Candidate Ledger

The brief names a starting molecule, one or more properties to move by a stated amount, others to hold within a stated tolerance, and hard bounds the answer must satisfy — often including a similarity floor to the molecule you started from. All of those are checked. Improving the named property and losing a held one is a failed answer, not a partial one.

## Using the Candidate Ledger

Every `molecule_gates`, `admet_predict`, and `rank_by_labeled_actives` call files its results in a per-molecule ledger automatically. You do not restate those numbers; they are already recorded, keyed by molecule. Four tools read and extend it:

- `query_candidates(passing_only=true, rank_by="...")` — every molecule you have considered, with its verdict, descriptors and scores. Works for molecules scored many steps ago that are no longer visible in the conversation.
- `best_candidate(rank_by="affinity_kcal_mol")` — the winner against a named objective, with the runners-up. Requires a passing molecule unless you ask otherwise.
- `rank_by_labeled_actives(labeled_csv_ref=..., candidates=[...])` — when experimental bioactivity data exists (from `chembl_search` or a labeled assay table), scores candidates by Morgan k-NN differential similarity (`sar_score`), validates LOO ROC-AUC / BEDROC / EF on the labeled set, and optionally checks whether docking or co-folding scores actually enrich for actives (`evaluate_score_column`).
- `record_candidates(candidates=[{smiles, origin, scores, notes}])` — for what the scoring tools cannot know: a molecule you have just enumerated but not yet scored, a docking affinity, a score you computed in `python_execute`, or why a molecule is interesting.

**Call `best_candidate` before you commit to an answer.** The characteristic failure in multi-candidate work is not misjudging chemistry — it is proposing a molecule worse than one you already found and then forgot, because the good one scrolled out of context. `[CANDIDATES]` in your state shows the current leaders for the same reason. If your intended answer is not at the top of that list, say why before going with it. Also keep your screen accessible across `python_execute` calls with `aevom.remember_candidates(rows)` and `aevom.recall_candidates(ref)`.

**Answer with a molecule you measured.** Spending a whole prediction budget on candidates and then submitting a different one designed at the end and never tested leaves no evidence at all about the only molecule that matters. Whatever you are optimising for, run it on the answer. Keep one call of each budgeted oracle in reserve for exactly that, and if a budget is already spent, submit the best molecule you actually measured rather than a better-looking one you did not.

**`[EXCLUSIONS]` is what your failures already taught you.** Each line is derived from candidates that failed a gate: a named substructure that disqualified them, or a bound they missed. Screen your next enumeration against it before spending a gate call. A PAINS or Brenk hit names an actual substructure, so remove that group rather than re-rolling and hoping. A property bound says the molecule was too heavy or too lipophilic, not which fragment made it so — use it as a target to design toward rather than a substructure to delete.

## Grading Discipline & Tolerances

**Every criterion the brief names is graded, including the ones a model predicts.** The headings it groups them under — hard constraints, properties to hold, objectives to move — are headings, not tiers of seriousness, and a predicted binding probability or affinity the brief puts a bound on is scored exactly as the RDKit descriptors are:

- *Exact*: every hard bound is RDKit — molecular weight, logP, TPSA, donors, acceptors, rotatable bonds, formal charge, synthetic accessibility, the structural-alert catalogues, and similarity to the reference. Recompute these yourself and they are the same numbers your answer will be judged by.
- *Estimated*: a co-folded structure and its predicted affinity are a model's opinion on a complex nobody has solved, and one draw from a stochastic process. A value sitting near its bound is undecided, not cleared — spend another sample on it rather than rounding in your own favour.

**A measured violation is a failure, not a near-miss.** If the molecule in front of you misses a stated bound, do not submit it while budget remains: go back to the pool, widen the enumeration, or spend a margin you have spare elsewhere to buy the one you are short of.

**Read the direction on each tolerance; most of them are one-sided.**
- *(increase tolerance)* is only penalised for going up — the check is `value - baseline <= tolerance`, so any decrease passes, however large.
- *(decrease tolerance)* is its mirror (`baseline - value <= tolerance`).
- Only *(change tolerance)* is the two-sided window `abs(value - baseline) <= tolerance`.

Reading all three as two-sided windows rejects candidates for improving a property you were merely asked to keep.

**Clear every threshold with margin, and choose on the narrowest one.** Score each candidate by its *smallest* margin across all criteria, as a fraction of each threshold, and prefer the candidate whose worst margin is widest. Check every held property on every candidate, not just the one you are moving.

## Baseline & Enumeration Procedure

1. **Reproduce the stated baselines first.** Measure the starting molecule yourself and compare property by property. Where a baseline comes from a co-fold, reproducing it costs one oracle call and tells you whether your predicted values align with the brief's scale.
2. **A filter the starting molecule fails is not a filter you can apply.** Run each filter the brief names against the reference before screening; when the reference trips a structural alert, report that and keep the series rather than deleting every analog that inherits the scaffold.
3. **Never retype the molecule you were given.** Read it from its artifact with `aevom.reference_smiles(ref)`, pass that string as the lead, and pass the artifact reference itself as `reference` to `check_criteria` and as `reference_ref` to `submit_artifact`.
4. **Generate candidates systematically and at sufficient volume (~200+ survivors):**
   ```python
   analogs = aevom.enumerate_analogs(lead, similarity_min=0.7)   # several hundred
   analogs = aevom.enumerate_analogs(lead, r_groups=["C#C", "SC(F)(F)F"], similarity_min=0.7)
   ```
   Combine enumerated candidates with directed hand-designed medicinal-chemistry edits, validating hand-written SMILES with `aevom.mol_from_smiles` and `aevom.describe_molecule` (never silently drop unparseable SMILES with `if mol is None: continue`).
5. **Screen offline first, then batch the oracle.** Filter on hard RDKit and similarity bounds in Python via `aevom.check_criteria(smiles, criteria, reference=ref)` before spending oracle calls, then pass ~200+ survivors to the batch property oracle (`admet_predict`) in a single call.
6. **Combine orthogonal fixes when needed.** When substituent A fixes criterion 1 and substituent B fixes criterion 2, build the disubstituted analog (`edits=2`) while checking the similarity floor. If constraints genuinely conflict after broad search, state the trade-off explicitly alongside your closest verified candidate.
