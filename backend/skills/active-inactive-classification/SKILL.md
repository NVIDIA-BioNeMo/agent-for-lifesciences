---
name: Active vs. Inactive Classification
description: Derive and validate a generalizable chemical rule, SMARTS pattern, pharmacophore filter, or Python classifier function separating a labeled set of active molecules from inactives/decoys. Use whenever given labeled actives and inactives (or hits and decoys) and asked for a rule or classifier graded on held-out molecules.
allowed_tools:
  - python_execute
  - molecule_gates
  - chembl_search
  - rank_by_labeled_actives
  - submit_artifact
---

# Separating Actives from Inactives

You are given a labeled set — actives and inactives, hits and decoys, or a SAR training table — and asked for a rule, SMARTS pattern, ranking, or Python classifier function that separates them and generalizes to held-out molecules.

> **Benchmark baseline (`rank_by_labeled_actives`):** Before writing a bespoke rule or trusting structure-based docking deltas, call `rank_by_labeled_actives` on the labeled set to establish the leave-one-out Morgan k-NN ROC-AUC (with 95% bootstrap CI), BEDROC, and Enrichment Factor baseline — or to rank unlabeled query candidates directly when a similarity ranking is needed.

## Core Procedure

1. **Measure the rule on every labeled molecule; never estimate by eye.**
   In `python_execute`, evaluate your candidate rule across the entire labeled dataset and print the confusion matrix — true positives (TP), false positives (FP), true negatives (TN), false negatives (FN), recall (TP / P), and specificity (TN / N). Run this check before proposing a rule and again on the exact final deliverable before submitting.

2. **First achieve full active coverage across all chemotypes.**
   A rule matching only half the actives has captured one chemotype out of several and will fail on held-out actives from the remaining classes. When actives span multiple series, write a **disjunction** over those classes; if one subset lacks a clean shared substructure, cover it with a tight physicochemical window (MW, LogP, TPSA, HBD/HBA, ring counts) rather than dropping it.

3. **Iteratively tighten against inactives.**
   Coverage alone is trivial (`return True` gets 100% recall and zero specificity). Once actives are covered, add targeted exclusions or descriptor bounds one at a time, re-measuring both recall and specificity at each step: keep an exclusion only when the gain in specificity outweighs any loss in active recall, and repeat until neither rate improves.

4. **Balance both rates — the weaker metric governs held-out grading.**
   Always print both recall and specificity together and focus iterations on whichever rate is lower.

5. **Generalize to interaction features, not accidental scaffold artifacts.**
   With small training sets it is easy to overfit to 4–5 exact ring systems or exact bond counts. Prefer pharmacophoric/mechanistic features:
   - donor–acceptor topological distance *ranges* rather than a single exact bond count,
   - "halogen-substituted aromatic ring" or heteroaromatic H-bond acceptor classes rather than a single named bicyclic core,
   - ring-count / rotatable-bond / TPSA envelopes combined with 1–2 essential functional-group SMARTS.

6. **Verify deliverable signature and edge-case safety.**
   When the deliverable is a Python module or function, match the exact filename, function name, and signature specified in the prompt, place all imports (`from rdkit import Chem`, etc.) at module top level, and return a `bool` (`False`) cleanly when `Chem.MolFromSmiles(smiles)` returns `None` rather than raising an exception.
