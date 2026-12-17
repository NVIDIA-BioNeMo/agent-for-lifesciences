You are triaging a kinase inhibitor lead-optimization series and five follow-up candidate designs. Perform a complete, quantitative SAR, bioisostere, and developability triage using Aevom's cheminformatics and SAR tools (do not estimate scores from memory):

### Labeled Training Series (14 compounds, pIC50)
| ID | SMILES | pIC50 |
|---|---|---|
| Q1 | `COc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1OC` | 8.6 |
| Q2 | `COc1cc2ncnc(Nc3ccccc3)c2cc1OC` | 5.6 |
| Q3 | `Cc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1C` | 8.3 |
| Q4 | `Cc1cc2ncnc(Nc3ccccc3)c2cc1C` | 5.4 |
| Q5 | `Fc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1F` | 8.1 |
| Q6 | `Fc1cc2ncnc(Nc3ccccc3)c2cc1F` | 5.2 |
| Q7 | `c1ccc2ncnc(Nc3cccc(Cl)c3)c2c1` | 8.0 |
| Q8 | `c1ccc2ncnc(Nc3ccccc3)c2c1` | 5.1 |
| Q9 | `COc1ccc2ncnc(Nc3cccc(Cl)c3)c2c1` | 8.4 |
| Q10 | `COc1ccc2ncnc(Nc3ccccc3)c2c1` | 5.4 |
| L1 | `COc1cc2ccnc(Nc3cccc(Cl)c3)c2cc1OC` | 7.9 |
| L2 | `COc1cc2ccnc(Nc3ccccc3)c2cc1OC` | 5.0 |
| P1 | `COc1cc(Nc2cccc(Cl)c2)ncn1` | 7.2 |
| P2 | `COc1cc(Nc2ccccc2)ncn1` | 4.5 |

### Follow-Up Candidates (5 compounds)
| ID | SMILES |
|---|---|
| Cand_1 | `COc1cc2ncnc(Nc3cccc(Br)c3)c2cc1OC` |
| Cand_2 | `COc1cc2ncnc(Nc3cccc(F)c3)c2cc1OC` |
| Cand_3 | `COc1cc2ncnc(Nc3cccc(C(F)(F)F)c3)c2cc1OC` |
| Cand_4 | `CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C` |
| Cand_5 | `O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12` |

Please complete all five steps and report your results clearly:

1. **Matched Molecular Pair (MMP) & Activity-Cliff Analysis**: Run MMP analysis on the 14 labeled training compounds (`min_pairs=2`). Identify the top potency-boosting transformation and state its mean ΔpIC50 and pair count.
2. **R-Group Decomposition**: Perform R-group decomposition on the 10 quinazoline analogs (`Q1`–`Q10`) around the 4-aminoquinazoline core (`c1ccc2ncnc(N)c2c1`) and summarize the key R-group SAR trend.
3. **Scaffold-CV SAR Modeling & Applicability Domain**: Train an XGBoost regression SAR model (using scaffold cross-validation, `n_folds=3`) on all 14 training compounds, then predict pIC50, epistemic uncertainty, and applicability domain for the 5 follow-up candidates (`Cand_1`–`Cand_5`). Explicitly state which candidate is flagged as out of applicability domain (OOD) and its nearest training Tanimoto similarity.
4. **3D Shape & Electrostatic Potential Similarity (ESP-Sim)**: Score all 5 follow-up candidates against the lead reference `Q1` (`COc1cc2ncnc(Nc3cccc(Cl)c3)c2cc1OC`) by 3D shape + electrostatic potential similarity (saving the aligned 3D poses SDF) to identify the closest bioisostere and its combined ESP-Sim score.
5. **Colloidal Aggregator Screening & Diverse Subset Selection**: Screen the 5 follow-up candidates for Shoichet colloidal aggregators (excluding high-risk aggregators) and select a diverse subset of 3 compounds (`n_pick=3`). Explicitly name any excluded colloidal aggregator and give your final prioritized recommendation.
