# MD benchmarks (Stage 0)

Scripts behind the numbers in `internal_docs/docs/md_stage0_findings.md`.
They only call libraries: OpenMM's own `benchmark.py`, PDBFixer, `Modeller`,
openmmforcefields' `SystemGenerator`, the OpenFF toolkit and MDTraj. The
service isn't wired into compose, the Makefile or Helm yet; that's roadmap
Stage 1.

| Script | What it measures |
|---|---|
| `run_all.sh CUDA\|CPU` | Everything below for one platform, plus `openmm.testInstallation` and OpenMM's suite (`gbsa`, `pme`, `apoa1pme`, NVT and NPT) |
| `ubiquitin_implicit.py` | The proposed Stage 1 job: 1UBQ, GBn2 implicit solvent, minimize plus 100 ps NVT, DCD every 1 ps |
| `protein_ligand.py` | 181L + benzene: crystal ligand bond orders (RDKit), OpenFF Sage, dodecahedral box, ions, NPT ns/day |
| `reporter_cost.py` | 1 ns of DHFR NPT per case: no reporter, DCD and XTC for all atoms and for protein only (`atomSubset`) |
| `charges.py` | Ligand charges: OpenFF NAGL vs AM1-BCC (AmberTools `sqm`) |
| `viewer_trajectories.py` | Spike C test data: imaged and superposed DHFR trajectories at 1k, 10k and 100k frames |
| `cupotential.py` | cuPotential against stock OpenMM, NPT at 4 fs: the bare integration loop on DHFR and ApoA1, and with `--structure` the service's own MDsm (default reporters) once per engine. GPU image only |

## Running

Build the images from `services/md/`:

```bash
docker build --target gpu-final -t aevom-md-gpu:stage0 .
docker build --target cpu-final -t aevom-md:stage0 .
```

Run with results written to a host directory. Docker resolves bind-mount paths
on the host, so from inside the devcontainer use the host's path to the
workspace, not `/workspaces/aevom`.

```bash
docker run --rm --gpus device=1 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HOST_WORKSPACE/tmp/md_stage0/cuda:/out" aevom-md-gpu:stage0 bash /app/bench/run_all.sh CUDA

docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HOST_WORKSPACE/tmp/md_stage0/cpu:/out" aevom-md:stage0 bash /app/bench/run_all.sh CPU
```

Pick the GPU with `--gpus device=N`. On a workstation with a small display GPU,
CUDA device 0 may not be the GPU you meant to benchmark; each result file
records the device name.

Scripts run one at a time from `/app/bench` too, for example
`python reporter_cost.py --platform=CUDA --cases=none,xtc_all --tag=_recheck`.

### cuPotential

```bash
docker run --rm --gpus device=1 --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$HOST_WORKSPACE/tmp/md_cupotential:/out" -v "$HOST_WORKSPACE/services/md/tests:/tests:ro" \
  -w /app/bench aevom-md-gpu:latest python cupotential.py --structure /tests/181l.pdb
```

It writes `cupotential.json`: per system the stock and cuPotential medians of
three interleaved runs, and for `--structure` (prepared as the service does,
explicit solvent with Aevom's defaults) one MDeq on cuPotential and a 2 ns MDsm
per engine from it. `--systems`, `--repeats`, `--steps` and `--production-ns`
shorten it. `MD_CUDA_DEVICE_INDEX` picks the GPU when the container sees more
than one. The cuPotential license does not allow publishing these numbers
without NVIDIA's permission; they are for internal use.

## Updating the environment

`environment.yml` holds the top-level pins. `conda-linux-64.lock` is the exact
solve for linux-64. After changing a pin, rebuild and regenerate the lock:

```bash
docker build --target cpu-final -t aevom-md:latest .
docker run --rm aevom-md:latest micromamba env export -n base --explicit --md5 > conda-linux-64.lock
```

The lock covers the shared environment (`md-env`). The GPU image adds the
cuPotential plugin on top of it, pinned by version and checksum in the
Dockerfile, so it is not in the lock.

To check that the environment still resolves on arm64 without building:

```bash
docker run --rm mambaorg/micromamba:2.10.0 micromamba create -n t --dry-run -y \
  --platform linux-aarch64 -c conda-forge python=3.12 openmm=8.4.0 cuda-version=13.4 \
  pdbfixer openmmforcefields=0.15.1 openff-toolkit openff-nagl ambertools=24.8 mdtraj
```

The plugin has no arm64 build, so an arm64 GPU image would run stock OpenMM.
