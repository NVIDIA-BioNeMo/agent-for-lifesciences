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

"""cuPotential against stock OpenMM: NPT ns/day, on the md-gpu image.

Two measurements:
  raw         the integration loop alone (no reporters), on OpenMM's DHFR and
              ApoA1 benchmark systems, stock and cuPotential interleaved so that
              clock and thermal drift reach both alike;
  production  the service's own MDsm (app.production.run_mdsm, its default
              reporters: an XTC frame and a CSV row every 10 ps), from one MDeq
              of --structure, once per engine.

Both use PME at 0.9 nm, an Ewald tolerance of 5e-4, HBonds, 1.5 amu hydrogens,
a 4 fs step and mixed precision. Pick the GPU with MD_CUDA_DEVICE_INDEX.
"""

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

import openmm
from openmm import LangevinMiddleIntegrator, MonteCarloBarostat, XmlSerializer, unit
from openmm.app import PME, ForceField, HBonds, PDBFile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import engine as engines
from app.defaults import resolve, resolve_production
from app.platform import platform_properties
from app.production import run_mdsm
from app.runner import OUTPUT_FILES, run_mdeq
from common import write_result

BENCHMARKS = Path(sys.prefix) / "share/openmm/examples/benchmarks"
SYSTEMS = {"dhfr": "5dfr_solv-cube_equil.pdb", "apoa1": "apoa1.pdb"}
STEP = 4.0 * unit.femtoseconds


def benchmark_system(name: str):
    pdb = PDBFile(str(BENCHMARKS / SYSTEMS[name]))
    system = ForceField("amber14-all.xml", "amber14/tip3pfb.xml").createSystem(
        pdb.topology, nonbondedMethod=PME, nonbondedCutoff=0.9 * unit.nanometer, ewaldErrorTolerance=5e-4,
        constraints=HBonds, rigidWater=True, hydrogenMass=1.5 * unit.amu)
    system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, 25))
    return system, pdb.topology.getPeriodicBoxVectors(), pdb.positions


def context(system, integrator, box, positions):
    ctx = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("CUDA"),
                         platform_properties("CUDA", "mixed"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(positions)
    return ctx


def time_engine(xml: str, box, positions, engine: str, steps: int, warmup: int = 500) -> float:
    system = XmlSerializer.deserialize(xml)
    if engine == engines.CUPOTENTIAL:
        system = engines.convert(system)
        integrator = engines.integrator(300 * unit.kelvin, 1 / unit.picosecond, STEP)
    else:
        integrator = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, STEP)
    integrator.setRandomNumberSeed(7)
    ctx = context(system, integrator, box, positions)
    ctx.setVelocitiesToTemperature(300 * unit.kelvin, 7)
    integrator.step(warmup)
    ctx.getState(getEnergy=True)
    start = time.perf_counter()
    integrator.step(steps)
    ctx.getState(getEnergy=True)
    seconds = time.perf_counter() - start
    del ctx
    return steps * STEP.value_in_unit(unit.nanosecond) / seconds * 86400.0


def raw(names: list[str], repeats: int, steps: int) -> list[dict]:
    rows = []
    for name in names:
        system, box, positions = benchmark_system(name)
        xml = XmlSerializer.serialize(system)
        ctx = context(XmlSerializer.deserialize(xml), openmm.VerletIntegrator(0.001), box, positions)
        openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 1000)
        positions = ctx.getState(getPositions=True).getPositions()
        del ctx
        runs = {engines.OPENMM: [], engines.CUPOTENTIAL: []}
        for _ in range(repeats):
            for engine in runs:
                runs[engine].append(time_engine(xml, box, positions, engine, steps))
        stock, cupo = (statistics.median(runs[e]) for e in (engines.OPENMM, engines.CUPOTENTIAL))
        row = {"system": name, "atoms": system.getNumParticles(), "stock_ns_day": round(stock),
               "cupotential_ns_day": round(cupo), "speedup": round(cupo / stock, 2),
               "runs": {e: [round(v) for v in values] for e, values in runs.items()}}
        print(row, flush=True)
        rows.append(row)
    return rows


def production(structure: Path, duration_ns: float) -> list[dict]:
    """One MDeq on cuPotential, then an MDsm of ``duration_ns`` per engine from its outputs."""
    eq = Path(tempfile.mkdtemp(prefix="mdeq-"))
    run_mdeq(structure.read_text(), resolve({"platform": {"preference": ["CUDA"]}}), 11, eq,
             lambda p: None, lambda w: None)
    rows = []
    for engine in (engines.OPENMM, engines.CUPOTENTIAL):
        params = resolve_production({"platform": {"preference": ["CUDA"], "engine": engine},
                                     "production": {"duration_ns": duration_ns, "chunk_ns": duration_ns / 2,
                                                    "checkpoint_interval_ns": duration_ns / 4}})
        progress = []
        start = time.monotonic()
        result = run_mdsm((eq / OUTPUT_FILES["system"]).read_text(), (eq / OUTPUT_FILES["checkpoint"]).read_text(),
                          params, 12, Path(tempfile.mkdtemp(prefix=f"mdsm-{engine}-")), progress.append,
                          lambda w: None)
        row = {"structure": structure.name, "atoms": result["atoms"], "engine": result["engine"],
               "duration_ns": duration_ns, "wall_s": round(time.monotonic() - start, 1),
               "service_ns_day": progress[-1].get("ns_per_day"), "device": result["device"]}
        print(row, flush=True)
        rows.append(row)
    rows[1]["speedup"] = round(rows[1]["service_ns_day"] / rows[0]["service_ns_day"], 2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", default="dhfr,apoa1", help="raw: comma-separated, from " + ",".join(SYSTEMS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--structure", type=Path, help="production: a protein PDB, prepared as the service does")
    parser.add_argument("--production-ns", type=float, default=2.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if not engines.available()["available"]:
        sys.exit(f"cuPotential is not available here: {engines.available()['error']}")
    result = {"cupotential_version": engines.version(), "openmm_version": openmm.__version__,
              "raw": raw([s for s in args.systems.split(",") if s], args.repeats, args.steps)}
    if args.structure:
        result["production"] = production(args.structure, args.production_ns)
    write_result(f"cupotential{args.tag}", result)


if __name__ == "__main__":
    main()
