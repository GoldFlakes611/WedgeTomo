# Working on WedgeTomo

Start with the [project summary](SUMMARY.md#release-status), [contributor guidance](AGENTS.md) and [development library](docs/stages/README.md). Use a branch for each change. Include the behavior, how you checked it and any missing coverage in the pull request.

## Scientific review

Before assigning or starting a review, read the [Scientific Review Boundaries](docs/stages/SCIENTIFIC_REVIEW_BOUNDARIES.md). The policy covers independent scientific calculations, conventional reliability, permitted test environments and which findings can block release. It applies to reproduction work and replacement candidates. Record each round in the milestone ledger. Five reviews without a valid PASS end the implementation run.

## Local checks

Use the [README environment](README.md#try-it-without-backends). For scientific verification use the following checks from the repository root. Review [the selection and controls](docs/stages/stage-4/qualification.md#repeat-the-checks) first. The historical default regression suite includes procedures outside scientific review.

```bash
python -m pip check
ruff check src scripts tests
ruff format --check src scripts tests
python -m mypy
python -m pytest -q -rs @tests/scientific.txt
D=$(mktemp -d)
WEDGE_HOME="$D/personal" python scripts/demo.py "$D/smoke" --smoke
```

The portable suite skips native integrations. With the appropriate tools on PATH, use `WEDGE_INTEGRATION=imod python -m pytest -q @tests/scientific.txt` for IMOD or `WEDGE_INTEGRATION=1 python -m pytest -q @tests/scientific.txt` for both engines. See the [CPU guide](docs/ubuntu-cpu.md). For the extended Stage 6 CPU tests, provide the [IMOD tools](docs/stages/stage-6/imod.md) and [pinned RELION programs](docs/stages/stage-6/relion.md#set-up-the-pinned-programs). Set `WEDGE_INTEGRATION=1` and `WEDGE_IMOD_STAGE6=1`. Keep GPU groups separate and run one project writer at a time.

Check the [operation table](docs/stages/stage-7/matrix.md) with `wedge science matrix | diff -u docs/stages/stage-7/matrix.md -`. Check the new examples with `python -m mypy --strict --follow-imports=silent scripts/stage6`. A change to the build or scientific interface needs a fresh check of the affected option evidence, saved recipes, QC field paths and hardware claims. Consult [the qualification guide](docs/stages/stage-6/qualification.md) before interpreting coverage. CI does not replace independent milestone review.

Check the Stage 7 drivers with `python -m mypy scripts/stage7`. Review the [qualification scope](docs/stages/stage-7/qualification.md) and [native prerequisites](docs/stages/stage-7/replay.md) before running integration tests. Use independent disposable projects, one GPU workload at a time. Keep measured controls separate from installed recipe execution.

## Research records and releases

Only selected calibration and qualification files are in Git. Entries labeled local in historical documents refer to the research workspace. Full review logs, measured data, processed projects, native dependencies and third-party checkouts stay outside version control. Existing reports describe the tested versions at the time. Never treat a missing local record as a pass.

Keep project data outside this checkout. Check `git status --short` and `git diff --cached --stat` before committing. Never commit private data, credentials or VM images. Do not force-add release files without reviewing their contents.

The Git checkout and the portable source archive serve different purposes. The release script reads [the explicit file list](release-files.txt) and requires the checksum-pinned synthetic example from a verified release. Use a fresh output directory and the extracted example, for example `python scripts/package_release.py --example /path/to/wedgetomo-0.6.0/example --output "$D/rebuilt"`. Preserve published checksums and verify a new candidate separately.
