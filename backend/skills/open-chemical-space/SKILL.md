---
name: open-chemical-space
description: >-
  Vectorized 3D Shape + Electrostatic Potential similarity (ESP-Sim) for bioisostere
  discovery & scaffold hopping, federated PubChem PUG-REST (2D/3D/substructure + vendors)
  and ZINC20/ZINC22 open catalog search (strictly excluding Enamine catalogs), and
  self-hosted FPSim2 + RDKit SubstructLibrary + USRCAT/USearch local index querying.
allowed_tools:
  - espsim_score
  - search_zinc_pubchem
  - search_local_chemspace
  - molecule_gates
  - dock_library
  - gnina_rescore
---

# Open Chemical Space Search & 3D Bioisostere Similarity (ESP-Sim)

## Workflow

1. **Discover purchasable open analogs (`search_zinc_pubchem` / `search_local_chemspace`)**:
   - **Federated (`search_zinc_pubchem`)**: queries PubChem PUG-REST (`similarity_2d`, `similarity_3d`, `substructure`, with `vendors_only=True`) and ZINC20/ZINC22 (`zinc22`, `smallworld`, `arthor`), automatically excluding all Enamine products.
   - **Self-hosted (`search_local_chemspace`)**: queries a mounted permissive local catalog built offline via `scripts/build_chemspace_index.py` (FPSim2 2D Morgan Tanimoto, RDKit SubstructLibrary SMARTS, USRCAT+USearch 3D shape/pharmacophore HNSW).

2. **Prioritize true 3D bioisosteres (`espsim_score`)**:
   - Computes analytical steric Gaussian shape Tanimoto + 3-Gaussian electrostatic potential Carbo/Tanimoto similarity using MMFF94 (or Gasteiger) partial charges and Crippen/MMFF O3A 3D alignment (or `align="none"` for poses already in the receptor frame).
   - Use ESP-Sim to rank scaffold hops that preserve key dipole/H-bond/charge complementarity even when 2D Morgan Tanimoto is low (<0.3).
