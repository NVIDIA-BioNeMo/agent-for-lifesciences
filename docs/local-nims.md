# Optional local NIMs

Aevom can launch and automatically attach local RFD4-Proteina, Boltz-2,
OpenFold3 and MSA Search NIMs. This is opt-in; `make up` and `make up-gpu` start their usual
stacks when no NIM flags are set. A CUDA-capable GPU, NVIDIA Container Toolkit,
sufficient GPU memory and disk space are needed for selected NIMs. Check the
image's architecture and GPU requirements before choosing it. Each service
uses GPU 0 by default, so running all three may require assigning different
GPUs or reducing the number launched.

Authenticate Docker to `nvcr.io` with an NGC API key that has access to the
images. For example, with `NGC_API_KEY` set in your shell:

```bash
printf '%s' "$NGC_API_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin
```

Set `NGC_API_KEY` in the shell or the local, gitignored `.env` as well: the
containers use it to download model assets. Docker registry login and the
container's key are separate requirements. Do not commit the key.

Select services individually using `1` to enable and `0` to disable:

```bash
make up-gpu RFD4=1 OPENFOLD3=1 BOLTZ2=1
```

The same flags work with `make up` (the NIMs still require GPUs), or can be
placed in `.env`:

```dotenv
RFD4=1
OPENFOLD3=1
BOLTZ2=1
NGC_API_KEY=your-ngc-api-key
```

Make command-line values take precedence over shell variables, which take
precedence over `.env`. Unset flags default to `0`. For example,
`make up-gpu RFD4=0` overrides `RFD4=1` in `.env`.

## First launch and cache preparation

The first launch must pull each container image and download model artifacts.
These are separate steps, and both the image and model cache are reused on
later launches. Image tags, architecture and model profiles affect the sizes:

- NVIDIA's [OpenFold3 1.6 support matrix](https://docs.nvidia.com/nim/bionemo/openfold3/1.6.0/support-matrix)
  describes an approximately 11 GB image download, about 40 GB unpacked, and
  an additional cache requiring up to 15 GB of space. Its [getting started guide](https://docs.nvidia.com/nim/bionemo/openfold3/1.6.0/getting-started)
  describes an approximately 2.3 GB model download.
- NVIDIA's [Boltz-2 1.10 guide](https://docs.nvidia.com/nim/bionemo/boltz2/1.10.0/getting-started)
  says the initial model localization can require up to 30 GB of disk space;
  this is in addition to the container image.
- [RFD4-Proteina's support matrix](https://docs.nvidia.com/nim/bionemo/rfd4-proteina/support-matrix)
  recommends 60 GB of NVMe storage and says checkpoints download on first run.
  Consult the guide for the selected image version for current requirements.

Allow tens of minutes or longer on a cold cache. For scale, an 11 GB transfer
alone takes at least about 15 minutes at a sustained 100 Mb/s, before protocol
overhead, disk extraction, model initialization and the other images. Actual
times depend on network speed, storage, GPU and NGC availability. Even cached
models can need time to initialize or compile kernels.

Image-pull progress appears in the terminal. Once the containers start, Compose
shows each NIM's readiness alongside the other containers. Aevom's NIM panel
shows model preparation using fixed descriptions derived from startup logs; it
never displays the raw logs. Aevom remains accessible while NIMs initialize, and `make up` waits for
selected NIMs to report ready. `NIM_STARTUP_TIMEOUT` sets the wait limit in
seconds (default 7200, or 21600 when MSA Search is selected); it does not stop
the containers on timeout. The other NIMs allow 60 minutes for startup by default and remain non-ready until the
service explicitly reports readiness.

### Warm the caches before starting Aevom

After setting `NGC_API_KEY` in `.env` or the shell and logging in to `nvcr.io`,
you can pull the selected images, initialize their caches and start just the
NIMs. Run these from the repository root; omit a profile and service if you do
not need that NIM. Use the same image, GPU and cache overrides you plan to use
with `make up`.

```bash
python3 scripts/nim-start.py init -- docker compose -f docker-compose.yml -f docker-compose.nims.yml \
  --profile rfd4 --profile boltz2 --profile openfold3

docker compose -f docker-compose.yml -f docker-compose.nims.yml \
  --profile rfd4 --profile boltz2 --profile openfold3 \
  up -d --no-deps rfd4-proteina boltz2 openfold3

docker compose -f docker-compose.yml -f docker-compose.nims.yml \
  --profile rfd4 --profile boltz2 --profile openfold3 ps
```

Wait for each selected container to show `healthy`. The first command pulls
missing images and prepares predictor-cache ownership; the second starts the
NIMs so they can download model files. Running `docker pull` alone warms only
the image cache. The later `make up-gpu RFD4=1 BOLTZ2=1 OPENFOLD3=1` uses the
same Compose services and cache directories; containers can remain running or
be stopped individually. Avoid running a separate standalone NIM on the same
host ports. Model cache directories remain on disk when containers stop.

The NIMs share Aevom's Compose network. Internally Aevom connects to
`rfd4-proteina:8000`, `boltz2:8000` and `openfold3:8000`; changing host ports
does not change these addresses. The following optional settings are available:

| Service | Image override | Host port (default) | GPU device | Cache directory |
| --- | --- | --- | --- | --- |
| RFD4 | `RFD4_IMAGE` | `RFD4_HOST_PORT` (8808) | `RFD4_GPU_DEVICE` | `LOCAL_NIM_CACHE` (`~/.cache/nim`) |
| Boltz-2 | `BOLTZ2_IMAGE` | `BOLTZ2_HOST_PORT` (8809) | `BOLTZ2_GPU_DEVICE` | `BOLTZ2_CACHE` (`~/.cache/nim/boltz2`) |
| OpenFold3 | `OPENFOLD3_IMAGE` | `OPENFOLD3_HOST_PORT` (8810) | `OPENFOLD3_GPU_DEVICE` | `OPENFOLD3_CACHE` (`~/.cache/nim/openfold3`) |

The default images are `nvcr.io/nim/ipd/rfd4-proteina:latest`,
`nvcr.io/nim/mit/boltz2:1.10.0` and `nvcr.io/nim/openfold/openfold3:1.6.0`.
Overrides `RFD4_SHM_SIZE`, `BOLTZ2_SHM_SIZE`, `OPENFOLD3_SHM_SIZE` and the
corresponding `*_HEALTH_START_PERIOD` control shared memory and startup health
checks. Cache preparation checks writability as the NIM container user on the Docker
host. It only assigns UID/GID 1000 to an empty root-owned cache directory; it
never changes ownership of an existing populated or user-owned cache. Prepare
a writable directory yourself if the check fails.

The app starts while models initialize. Selected NIMs appear in the tools
panel and connect when ready. A selected local predictor that is not
ready returns an error rather than using its hosted endpoint. Remove a NIM in
the panel to dismiss it for that session; this does not stop the service.
`make down` stops Compose-managed NIMs and retains model caches. Turning off a
flag on a subsequent startup does not itself remove a previously running NIM;
use `make down` to stop the stack first.


## MSA Search NIM

Set `MSA_SEARCH=1` to launch and attach a local MSA Search NIM:

```bash
make up-gpu MSA_SEARCH=1
```

The flag can also be set in `.env`. MSA Search serves the existing `msa_search`
tool and automatic OpenFold3 and Boltz-2 searches. By default the NIM uses its
UniRef30-only database profile: approximately **500 GB** of databases before
image space and temporary files. The initial download can take hours. The
selection changes alignment coverage relative to hosted searches, which have
been observed to include UniRef30, the environmental database and PDB70.
It does not enable paired or structural-template searches in Aevom.

| Variable | Default | Purpose |
| --- | --- | --- |
| `MSA_SEARCH_IMAGE` | `nvcr.io/nim/colabfold/msa-search:3.0.0` | NIM image. |
| `MSA_SEARCH_PROFILE` | UniRef30 profile ID for NIM 3.0.0 | Database profile ID passed to `NIM_MODEL_PROFILE`. |
| `MSA_SEARCH_CACHE` | `~/.cache/nim/msa-search` | Persistent database cache; choose a filesystem with ample free space. |
| `MSA_SEARCH_GPU_DEVICE` | `0` | Docker GPU device index. |
| `MSA_SEARCH_HOST_PORT` | `8811` | Host port; Aevom uses the internal Compose network. |
| `MSA_SEARCH_SHM_SIZE` | `16gb` | Container shared memory. |
| `MSA_SEARCH_HEALTH_START_PERIOD` | `4h` | Health-check startup grace period. |
| `MSA_SEARCH_SKIP_DISK_CHECK` | `0` | Set to `1` after checking capacity independently to bypass the disk preflight. |

Profile IDs can change between NIM versions: after changing the image, use
`docker run --rm --entrypoint list-model-profiles <image>` to find its profile
IDs and set `MSA_SEARCH_PROFILE`. NVIDIA lists the protein profile, including
the environmental database, at roughly 1.2 TB. See the
[profile guide](https://docs.nvidia.com/nim/bionemo/msa-search/task-specific-profiles-and-custom-databases)
for current sizes and IDs. Allow additional disk headroom, and preserve the cache
between runs. `NIM_STARTUP_TIMEOUT` controls how long Compose waits; when MSA
Search is selected, its default is six hours.

The preflight checks free space and existing cache size on the Docker host. It
stops when a known profile clearly cannot fit or when the selected image/profile
is unknown. After independently checking disk capacity, set
`MSA_SEARCH_SKIP_DISK_CHECK=1` to bypass that check. Cache size is only an
estimate and may include files from other profiles, so leave extra headroom.
CPU, RAM, GPU memory and shared-GPU checks are advisory; other running workloads
can consume resources. NVIDIA's
[support matrix](https://docs.nvidia.com/nim/bionemo/msa-search/get-started/support-matrix)
lists the general hardware, driver, GPU and NVMe requirements. The cache must
be writable by the NIM container user. Under Docker-outside-of-Docker, set any custom cache path to an absolute path
on the Docker host. The devcontainer provides `HOST_HOME` for all default NIM
cache paths; the disk and writability
checks run inside a container against the same bind mount as the NIM. Authenticate Docker to NGC
and set `NGC_API_KEY` as described above.

To prepare the image and database cache before launching Aevom, use the same
flags and overrides with:

```bash
MSA_SEARCH=1 python3 scripts/nim-start.py init -- docker compose \
  -f docker-compose.yml -f docker-compose.nims.yml --profile msa-search
docker compose -f docker-compose.yml -f docker-compose.nims.yml \
  --profile msa-search up -d --no-deps msa-search
docker compose -f docker-compose.yml -f docker-compose.nims.yml \
  --profile msa-search ps
```

Wait until the service is healthy, then launch Aevom with `MSA_SEARCH=1`.

## Adding another local NIM

Aevom's local NIM integration shares launch, readiness reporting, discovery,
and session-scoped endpoint routing. Adding a NIM currently requires registering
it in several places; a Compose profile alone does not attach a tool:

1. Add an opt-in service and profile in `docker-compose.nims.yml`, including its
   image, GPU, network access, cache, credentials, port and health check. Use
   the NIM's documented readiness response and allow for its startup time.
2. Add the flag to `Makefile` and the service to `scripts/nim-start.py` for
   Compose selection and progress reporting. If its cache needs preparation,
   add it to the shared check in `scripts/prepare-predictors.py` and verify
   that its container user and cache mount follow the same rules.
3. Add the service name, internal URL and expected model ID to `LOCAL_NIMS` in
   `backend/api/nim/autoconnect.py`. The selection flags and entries are
   positional and must stay in the same order as `AEVOM_SELECTED_LOCAL_NIMS`
   in `docker-compose.nims.yml`.
4. Register an adapter in `backend/api/nim/adapters/`. An adapter can route an
   existing built-in tool to the NIM's inference path, contribute new tools,
   or both. Confirm the actual model ID from `/v1/models` and the inference
   path against the running image. Built-in tools declared by adapters are
   included in the shared local-route refresh and readiness guard.
5. Check the tool's request and response handling, authentication and local
   endpoint routing. Add tool or skill support if Aevom does not already have
   it. Account for NIM-specific cache identity, resource requirements, startup
   phases or API differences where relevant.
6. Extend the NIM configuration, discovery and routing tests, then validate a
   real request and document the NIM's requirements and configuration.

The existing MSA Search adapter is an example of re-pointing a built-in tool;
RFD4-Proteina also contributes tools. Its binder tool requests only supported
design and interface metrics; configuring a custom local scoring oracle or
requesting oracle-backed metrics is not currently exposed by that tool. The
NIM registry and launch wiring are
currently explicit rather than a single declarative catalog, so a future NIM
may require additional handling for behavior the common code does not cover.
