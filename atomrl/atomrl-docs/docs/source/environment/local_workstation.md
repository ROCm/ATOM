# Run on a Single Node

Every one-node example runs on one machine with 8 AMD Instinct GPUs (the quick start needs one) through the `run.sh` harness, inside the published release image. No site file is needed: on one machine, `DATA_ROOT` is the only setting.

## Prerequisites

- AMD Instinct MI350X / MI355X GPUs (the release image is validated on gfx950), with the ROCm kernel driver installed on the host
- Docker, with access to `/dev/kfd` and `/dev/dri`
- About 134 GB of disk for the image, models and data of the DAPO examples

## Run an example

```bash
git clone https://github.com/ROCm/ATOM.git && cd ATOM/atomrl
export DATA_ROOT=/path/to/data            # holds models/, data_cached/ and logs/
bash examples/run.sh list                 # the catalog: ids, aliases, hardware, status
bash examples/run.sh prepare 1            # download the model and data once
bash examples/run.sh 1                    # run example 1 and judge it against its reference
```

`run.sh` starts the release image with the checkout mounted into it, so code changes take effect on the next run without a rebuild. `bash examples/run.sh show <id>` prints the container commands it would run, for running them by hand.

A GPU with more than 2 GB of memory in use counts as busy, and the harness reports ERROR instead of starting on it.

## Results

Each run writes `summary.md`, `summary.json` (verdicts, every step's metrics, image and code revisions), `junit.xml` and the logs under `atomrl/output/regression/<timestamp>-<label>/`. A run passes when it exits cleanly, reaches its final step, logs no runtime errors, syncs every weight, and keeps each checked metric within tolerance of its reference.

## Without the harness

The example launchers (for example `examples/DAPO/run_dapo.sh`) run in any environment with AtomRL, Lumen, AITER, vLLM and, for the ATOM modes, ATOM. See {doc}`/quickstart/install` to build such an environment and {doc}`/examples/dapo_training` for the launcher variables.

Next: {doc}`clusters` for multi-node runs.
