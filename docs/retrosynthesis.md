# Retrosynthetic route search

`plan_synthesis` asks whether a molecule can actually be made: is there a path
to purchasable starting materials, how many steps is it, and what would you
buy. It runs [AiZynthFinder](https://github.com/MolecularAI/aizynthfinder)
(MIT, AstraZeneca) in the `retrosynth` service container.

The service is **optional and off by default**. The trained expansion policy
and the stock files are about a gigabyte, published under their own licences,
and are not vendored in this repository. A stack that has not downloaded them
never registers the tool, so the model does not see a capability it cannot use.

## Why this exists alongside the SA score

`molecule_gates` already gates on synthetic accessibility (`sa_score_max`,
default 4.5). That is a different measurement, and knowing the difference
matters when reading either number:

| | SA score | `plan_synthesis` |
| --- | --- | --- |
| What it measures | How unusual the molecule's atom environments are, against a reference set of known compounds | Whether a tree search finds a route to in-stock material |
| Consults a catalog | No | Yes |
| Knows about steps | No | Yes: total and longest-chain |
| Cost | Microseconds | Tens of seconds per molecule |
| Fails by | Rating a routine multi-step synthesis as hard, and a novel-but-easy scaffold as hard | Missing routes its policy network was never trained on |

They are wrong in different places, which is why both are kept. The cheap one
filters, the expensive one is run on survivors and on anything you intend to
report.

## What the verdict means

A molecule is **solved** when every leaf of the best route is in one of the
configured catalogs.

An **unsolved** result is not a claim that the molecule cannot be made. It
means the policy network found no disconnection to in-stock material within the
search budget. The response distinguishes two cases, and so should any summary
of it:

- **Search exhausted its time budget.** Weak evidence. Raise `time_limit_s` and
  look again before concluding anything.
- **Search completed and found nothing.** Stronger, but still a statement about
  the policy and the catalog, not about synthetic chemistry.

This distinction is preserved deliberately, from `services/retrosynth/app/routes.py`
all the way to the text the model reads, because the agent discards candidates
on this signal.

`steps` is the total number of reactions; `linear_steps` is the longest chain
from target to starting material. A convergent route has a total well above its
linear depth and is the better route of the two, which is why route selection
prefers shallower over higher-scoring.

## Installing the models

AiZynthFinder ships a downloader for public data (the USPTO-trained expansion
policy and a ZINC stock file, ~754 MB together). Run it **inside the service
image**, writing to the path the container will see:

```bash
mkdir -p /path/to/aizynth-models
docker run --rm -v /path/to/aizynth-models:/models -w /models \
  aevom-retrosynth:latest download_public_data /models
```

The container path matters. `download_public_data` writes a `config.yml` whose
model paths are **absolute and baked in at download time**:

```yaml
expansion:
  uspto:
    - /models/uspto_model.onnx
    - /models/uspto_templates.csv.gz
stock:
  zinc: /models/zinc_stock.hdf5
```

Running the downloader on the host instead writes host paths, which do not
resolve inside the container, and the service reports itself not ready with a
load error. If you already downloaded to a host path, either re-run as above or
rewrite the paths in `config.yml` to `/models/...`.

Point the stack at the directory and start it with the overlay:

```bash
export AEVOM_RETROSYNTH_MODELS=/path/to/aizynth-models
make up RETROSYNTH=1       # or: make dev RETROSYNTH=1
```

The directory is mounted read-only at `/models`, and `AIZYNTH_CONFIG` defaults
to `/models/config.yml`.

Check that the service came up ready:

```bash
curl -s localhost:8000/ready        # from inside the compose network
docker compose logs retrosynth
```

`/ready` returns 503 with an explanation until a search would actually run, and
the container healthcheck uses it, so a missing or malformed models directory
shows up as an unhealthy container rather than as failing tool calls.

With `RETROSYNTH_EAGER_LOAD=true` (the overlay's default) the policy networks
and the 663 MB ZINC stock file load during application startup, which takes
**45–70 seconds** on a warm host; uvicorn does not accept connections until it
finishes, so `/health` is unreachable rather than degraded during that window.
The compose healthcheck allows 180 s for it. The built image is about 2.2 GB
before the models.

### Licensing

AiZynthFinder is MIT-licensed. The public models and the ZINC stock file it
downloads are distributed by their own publishers under their own terms — they
are not redistributed here, and it is the deployer's responsibility to confirm
the terms apply to their use. The same applies to any commercial building-block
catalog substituted for the public stock file.

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `RETROSYNTH_SERVICE_URL` | unset | Set **only** by `docker-compose.retrosynth.yml`. Its absence is what keeps `plan_synthesis` out of the tool catalog. |
| `AEVOM_RETROSYNTH_MODELS` | `./data/retrosynth` | Host directory holding `config.yml` and the model files. |
| `AIZYNTH_CONFIG` | `/models/config.yml` | Config path inside the container. |
| `RETROSYNTH_MAX_BATCH` | `8` | Molecules per request. A search is tens of seconds each, so this is far below the 256 the property services take. |
| `RETROSYNTH_EAGER_LOAD` | `true` in the overlay, `false` in the image | Load the policy at boot so a bad mount is visible in the container log. |

The per-molecule search budget defaults to 30 seconds and is clamped to 120;
callers may lower or raise it within that range with `time_limit_s`.

## Tests

```bash
make test-retrosynth
```

The suite needs no model download. Route interpretation lives in
`services/retrosynth/app/routes.py` precisely so it can be tested against
hand-built trees — the failures worth catching (a leaf with no `in_stock` flag
read as purchasable, linear depth confused with total steps, an unsolved search
reported as a verdict) are all about reading a tree, not about searching one.
The backend-side tool is covered by
`backend/api/tools/tests/test_retrosynthesis.py` with the service stubbed.
