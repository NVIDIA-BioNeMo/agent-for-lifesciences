# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ligand partial charges: OpenFF NAGL (graph network) vs AM1-BCC (AmberTools sqm)."""

import numpy as np
from openff.toolkit import Molecule
from openff.toolkit.utils.toolkits import AmberToolsToolkitWrapper, NAGLToolkitWrapper

from common import Timer, write_result

NAGL_MODEL = "openff-gnn-am1bcc-1.0.0.pt"
LIGANDS = {
    "benzene": "c1ccccc1",
    "imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "ritonavir": "CC(C)[C@H](NC(=O)N(C)Cc1csc(n1)C(C)C)C(=O)N[C@@H](C[C@@H](O)[C@H](Cc1ccccc1)"
                 "NC(=O)OCc1cncs1)Cc1ccccc1",
}


def main() -> None:
    results = []
    for name, smiles in LIGANDS.items():
        molecule = Molecule.from_smiles(smiles, allow_undefined_stereo=True)
        molecule.generate_conformers(n_conformers=1)

        with Timer() as nagl:
            molecule.assign_partial_charges(NAGL_MODEL, toolkit_registry=NAGLToolkitWrapper())
        nagl_charges = molecule.partial_charges.m.copy()

        with Timer() as am1bcc:
            molecule.assign_partial_charges(
                "am1bcc", use_conformers=molecule.conformers, toolkit_registry=AmberToolsToolkitWrapper()
            )
        am1bcc_charges = molecule.partial_charges.m.copy()

        results.append({
            "ligand": name,
            "heavy_atoms": sum(a.atomic_number > 1 for a in molecule.atoms),
            "atoms": molecule.n_atoms,
            "nagl_seconds": round(nagl.seconds, 3),
            "am1bcc_seconds": round(am1bcc.seconds, 2),
            "rms_charge_difference_e": round(float(np.sqrt(np.mean((nagl_charges - am1bcc_charges) ** 2))), 4),
        })
        print(results[-1], flush=True)

    write_result("charges", {"nagl_model": NAGL_MODEL, "ligands": results})


if __name__ == "__main__":
    main()
