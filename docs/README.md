# WedgeTomo documentation

Start with the [source installation guide](../README.md) or the [0.6.0 Ubuntu quickstart](../STAGE_6_UBUNTU_QUICKSTART.md) for the last approved archive. The [0.7.0 candidate](../STAGE_7_UBUNTU_QUICKSTART.md) still needs both clean tutorial runs on suitable hardware. See [release status](../SUMMARY.md#release-status). Before saving an STA job, [back up and upgrade a copy](../STAGE_7_UBUNTU_QUICKSTART.md#upgrade-from-060).

## Average subtomograms

- Read the [independent release decision](../evidence/stage-7/7E/round-1/review.md) and [local report with the completed checklist](stages/stage-7/STAGE_7_MORNING_REPORT.md) before resuming the two resource-blocked jobs.
- [Replay the two single-series tutorials](stages/stage-7/replay.md) and check the [scope of validation](stages/stage-7/qualification.md).
- [Recover a reconstruction](stages/stage-7/reconstruction.md), [track particles and manage shared images](stages/stage-7/particles.md) or [check native options](stages/stage-7/backend-inventory.md).
- [Refine and continue in RELION](stages/stage-7/averaging.md) or [transfer into M and return](stages/stage-7/m-refinement.md).

## Discover settings and run a recipe

- [Look up native parameters, coverage and QC fields](stages/stage-6/backends.md) and [choose an operation](stages/stage-7/matrix.md).
- [Run IMOD](stages/stage-6/imod.md), [fit and reuse AreTomo3 geometry](stages/stage-6/aretomo.md), [process movies in Warp](stages/stage-6/warp.md) or [reconstruct in RELION](stages/stage-6/relion.md).
- [Run two independent alignments](stages/stage-6/warp.md#compare-direct-alignments) and [check the qualification limits](stages/stage-6/qualification.md).

## Inspect and reuse existing results

- [Inspect detector files and gain](stages/stage-5/detectors.md) or [choose one of eight entry points](stages/stage-5/entries.md).
- [Look up a field](stages/stage-5/fields.md) and [evaluate a saved model offline](stages/stage-5/models.md).
- [Carry a job into another project](stages/stage-5/transfer.md) or [recover an IMOD fit from the mixed study](stages/stage-5/mixed-entry.md).
- [Check supported operations](stages/stage-5/matrix.md) and [review the measured limits](stages/stage-5/qualification.md).

## Working with data

- [Import tilt series](imports.md) and [interpret measured fields and corrections](measured.md)
- [Manage projects](projects.md), [track scientific revisions](catalog.md) and [recover jobs](jobs.md)
- [Run the measured CPU workflow](adapters.md) and [build the Ubuntu CPU backends](ubuntu-cpu.md)
- [Prepare synthetic inputs](input.md) and [compare reconstructions](science.md)

## Development and research

- [Release status](../SUMMARY.md#release-status) and [contributor guide](../CONTRIBUTING.md)
- [Stage plans, checklists and reports](stages/README.md)
- [Original vision](design/initial_description.md), [architecture decisions](design/ARCHITECTURE_DISCUSSIONS.md) and [implementation readiness](design/IMPLEMENTATION_READINESS.md)
- [Backend research](../reverse_engineer/) and [compatibility assessment](../reverse_engineer/compatibility/README.md)
