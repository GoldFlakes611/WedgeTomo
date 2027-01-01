# WedgeTomo development library

[Release status](../../SUMMARY.md#release-status) · [Contribution guide](../../CONTRIBUTING.md) · [Stage 6 Ubuntu quickstart](../../STAGE_6_UBUNTU_QUICKSTART.md) · [Stage 5 Ubuntu quickstart](../../STAGE_5_UBUNTU_QUICKSTART.md) · [Stage 4 Ubuntu quickstart](../../STAGE_4_UBUNTU_QUICKSTART.md) · [Stage 3 Ubuntu quickstart](../../STAGE_3_UBUNTU_QUICKSTART.md) · [Stage 2 quickstart](../../STAGE_2_UBUNTU_QUICKSTART.md)

Start with the [Stages 5–9 roadmap and shared acceptance rules](ROADMAP.md) for planned work. Read the [Scientific Review Boundaries](SCIENTIFIC_REVIEW_BOUNDARIES.md) before each assignment. Use the [release-blocking decisions](SCIENTIFIC_REVIEW_BOUNDARIES.md#release-blocking-decisions) when scoring findings. Five reviews without a valid PASS stop the run.

| Stage | Scope | Plan | Checklist | Overnight prompt | Results |
|---|---|---|---|---|---|
| 9 | Quality control and production readiness | [Plan](stage-9/STAGE_9_DEVELOPMENT_PLAN.md) | [Checklist](stage-9/STAGE_9_DELIVERABLES.md) | [Prompt](stage-9/STAGE_9_OVERNIGHT_PROMPT.md) | Planned · requires 8E |
| 8 | Interoperability and compatibility | [Plan](stage-8/STAGE_8_DEVELOPMENT_PLAN.md) | [Checklist](stage-8/STAGE_8_DELIVERABLES.md) | [Prompt](stage-8/STAGE_8_OVERNIGHT_PROMPT.md) | Planned · requires 7E |
| 7 | Subtomogram averaging | [Plan](stage-7/STAGE_7_DEVELOPMENT_PLAN.md) | [Checklist](stage-7/STAGE_7_DELIVERABLES.md) | [Prompt](stage-7/STAGE_7_OVERNIGHT_PROMPT.md) | Draft · requires 6F |
| 6 | Comprehensive backend integration | [Plan](stage-6/STAGE_6_DEVELOPMENT_PLAN.md) | [Checklist](stage-6/STAGE_6_DELIVERABLES.md) | [Prompt](stage-6/STAGE_6_OVERNIGHT_PROMPT.md) | [0.6.0 passed · review ledger](stage-6/STAGE_6_DEVELOPMENT_PLAN.md#review-ledger) · [Limits](stage-6/qualification.md) |
| 5 | Scientific metadata and data ingestion | [Plan](stage-5/STAGE_5_DEVELOPMENT_PLAN.md) | [Checklist](stage-5/STAGE_5_DELIVERABLES.md) | [Prompt](stage-5/STAGE_5_OVERNIGHT_PROMPT.md) | [0.5.0 passed · review ledger](stage-5/STAGE_5_DEVELOPMENT_PLAN.md#review-ledger) · [Limits](stage-5/qualification.md) |
| 4 | GPU integration and interoperable tomogram construction | [Plan](stage-4/STAGE_4_DEVELOPMENT_PLAN.md) | [Checklist](stage-4/STAGE_4_DELIVERABLES.md) | [Prompt](stage-4/STAGE_4_OVERNIGHT_PROMPT.md) | [0.4.0 passed · review ledger](stage-4/STAGE_4_DEVELOPMENT_PLAN.md#6-review-ledger) |
| 3 | Persistent master and Slurm | [Plan](stage-3/STAGE_3_DEVELOPMENT_PLAN.md) | [Checklist](stage-3/STAGE_3_DELIVERABLES.md) | [Prompt](stage-3/STAGE_3_OVERNIGHT_PROMPT.md) | [Results](../../SUMMARY.md#stage-3) · [Operator guide](stage-3/operator.md) |
| 2 | Measured processing and portable projects | [Plan](stage-2/STAGE_2_DEVELOPMENT_PLAN.md) | [Checklist](stage-2/STAGE_2_DELIVERABLES.md) | [Prompt](stage-2/STAGE_2_OVERNIGHT_PROMPT.md) | [Phase A results](../../SUMMARY.md#stage-2) |
| 1 | Synthetic CPU proof of concept | [Plan](stage-1/DEVELOPMENT_PLAN.md) | [Checklist](stage-1/DELIVERABLES.md) | [Prompt](stage-1/OVERNIGHT_PROMPT.md) | [Results](../../SUMMARY.md#stage-1) |

Open the documents here to review scope. Only explicit invocation starts an overnight run. Resolve a bare planning filename in its stage directory. Commands use the repository root unless indicated. The [project summary](../../SUMMARY.md) summarizes the results by stage. Full handoffs, morning reports and machine-specific research notes stay in the original workspace. The [Stage 1 quickstart](stage-1/UBUNTU_QUICKSTART.md) applies to that release only.

For Stage 3, see [the local CPU queue](stage-3/local-master.md), [resource requests](stage-3/execution-contracts.md) and [private Slurm lab](stage-3/slurm-lab.md).

## Design and research

- [Original vision](../design/initial_description.md)
- [Architecture decisions](../design/ARCHITECTURE_DISCUSSIONS.md)
- [Implementation readiness](../design/IMPLEMENTATION_READINESS.md)
- [Backend compatibility assessment](../../reverse_engineer/compatibility/README.md)
- [Backend research](../../reverse_engineer/)
