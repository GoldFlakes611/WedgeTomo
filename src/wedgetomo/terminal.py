"""Human rendering only. The structured result remains available through --json."""

import argparse
import json

from . import job_cli
from .storage import Record


def _value(value: object) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def _rows(items: Record) -> str:
    return "\n".join(f"{key:<21} {_value(value)}" for key, value in items.items())


def _preview(d: Record) -> str:
    data = d["metadata"]
    rows = {
        "Profile": d["profile"],
        "Input revisions": d["pins"] or d["effective"].get("source", "—"),
        "Destination": d["folder"],
        "Series": d["series_count"],
        "Included views": d["included"],
        "Excluded views": d["excluded"],
        "Ordered IDs": d["ordered_ids"],
    }
    for key, label in (
        ("producer", "Producer"),
        ("producer_version", "Producer version"),
        ("frames", "Frames"),
        ("unknown", "Unknown"),
        ("gain_sha256", "Gain SHA-256"),
        ("mrc_version", "MRC version"),
        ("values", "Value type"),
        ("minimum", "Minimum"),
        ("maximum", "Maximum"),
        ("angpix", "Sampling (Å/px)"),
        ("stack_xy", "Stack XY (px)"),
        ("output_xyz", "Output XYZ (px)"),
        ("ctf_records", "CTF records"),
        ("exposure_dose_records", "Exposure dose records"),
        ("prior_dose_records", "Prior dose records"),
        ("voltage_kv", "Voltage (kV)"),
        ("applied", "Applied corrections"),
        ("ctf_corrected", "CTF corrected"),
        ("dose_weighted", "Dose weighted"),
        ("alignment", "Alignment"),
        ("grid", "Grid"),
        ("override", "Override"),
        ("sampling_source", "Sampling source"),
        ("members", "Members"),
        ("requires_models", "New model schema"),
        ("eligibility", "Output eligibility"),
    ):
        if key in data:
            rows[label] = data[key]

    if "storage" in d:
        rows["Storage (bytes)"] = d["storage"]

    def summarize(settings: Record) -> Record:
        values = dict(settings)
        deps = values.pop("source_files", None)
        values.pop("dependencies", None)
        if deps:
            values["frozen_files"] = len(deps)
        return {key: value for key, value in values.items() if value is not None}

    rows.update(
        {
            "Requested": summarize(d["config"]["parameters"]),
            "Effective": summarize(d["effective"]),
            "CPU resources": d["resources"],
            "Compatibility": d["compatibility"],
            "Runtime": d["runtime"],
            "Restrictions": d["restrictions"],
        }
    )
    return (
        f"WedgeTomo · {d['operation']} · {d['backend']}\n\n"
        + _rows(rows)
        + "\n\nPreview only. No job reserved or processing performed."
    )


def _listing(jobs: list[Record]) -> str:
    lines = [
        f"{'ID':>4}  {'Operation':<20} {'Backend':<8} {'State':<12} {'Folder':<32} Input revisions"
    ]
    for j in jobs:
        pins = ", ".join(f"{k}={v}" for k, v in j.get("pins", {}).items())
        lines.append(
            f"{j['id']:04}  {j['kind']:<20} {j.get('backend', '—'):<8} {j['state']:<12} {j.get('folder') or '—':<32} {pins or j.get('input') or '—'}"
        )
    return "\n".join(lines) if jobs else "No active jobs."


def _science(d: Record) -> str:
    if "log" in d:
        return str(d["log"]).rstrip("\n")
    lines = [str(d["summary"])]
    if "members" in d:
        lines.append(f"Receipt {d['receipt']}")
        lines.append(
            f"Runtime {d['runtime']['installation']} / {d['runtime']['device']}"
        )
        lines.append(f"Settings {_value(d['effective'])}")
        if cost := d.get("storage"):
            lines.append(
                f"Eligible series, estimated bytes on project filesystem  "
                f"shared {cost['shared_bytes']}  new assets {cost['retained_asset_bytes']}  "
                f"editable copies {cost['browsing_asset_bytes']}  scratch {cost['peak_scratch_bytes']}"
            )
            lines.append(
                f"Peak growth {cost['peak_growth_bytes']}  reserve {cost['reserve_bytes']}  "
                f"shortfall {cost['shortfall_bytes']}"
            )
            lines.append(cost["alternative"])
        for m in d["members"]:
            state = "eligible" if m["eligible"] else "blocked"
            lines.append(f"{m['series']}  {m['status']}  {state}")
            for f in m["findings"]:
                if f["status"] != "fully-supported":
                    lines.append(f"  {f['code']}  {f['consequence']} {f['mitigation']}")
            lines.append("  Pending  " + ", ".join(m["pending"]))
    if "tasks" in d:
        lines.append(f"Batch {d['batch']}  {d['state']}")
        for t in d["tasks"]:
            lines.append(
                f"{t['series']}  job {t['job']}  attempt {t['number']}  {t['state']}  {t['revision'] or t['detail']}"
            )
        if d["omitted"]:
            lines.append("Omitted  " + ", ".join(d["omitted"]))
        if d["publication"]:
            lines.append(f"Result revision {d['publication']}")
        elif d["publication_pending"]:
            lines.append("Result publication pending. Use resume to complete it.")
        if d["previous_publication"]:
            lines.append(f"Previous result revision {d['previous_publication']}")
    for metric in d.get("metrics", []):
        lines.append(
            f"{metric['name']} ({metric['method']})  {metric['left']} → {metric['right']} {metric['unit']}"
        )
    lines.extend(d.get("warnings", []))
    lines.extend(d.get("folder_warnings", []))
    return "\n".join(lines)


def render(a: argparse.Namespace, result: object) -> str:
    action = getattr(a, "action", None)
    if a.command == "metadata" and action == "fields" and getattr(a, "markdown", False):
        return str(result).rstrip("\n")
    if a.command == "science":
        if action == "matrix" or (
            action in {"catalog", "coverage", "qc-fields"} and a.human
        ):
            return str(result).rstrip("\n")
        if getattr(a, "human", False):
            assert isinstance(result, dict)
            return _science(result)
    human = not getattr(a, "json", False) and (
        a.command == "compatibility"
        or (
            a.command == "job"
            and action != "config"
            and action in {**job_cli.DIRECT, **job_cli.MANAGEMENT}
        )
    )
    if not human:
        return json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if isinstance(result, list):
        return _listing(result)
    assert isinstance(result, dict)
    if result.get("state") == "preview":
        return _preview(result)
    if action == "logs":
        return str(result["log"]).rstrip("\n")
    if "attempts" in result:
        cfg = result["config"]
        rows = {
            "Job": result["job"],
            "Operation": cfg["kind"],
            "Hidden": result["hidden"],
            "Folder": result.get("folder", "see job info"),
            "Inputs": cfg.get("pins", cfg.get("input")),
            "Requested": cfg["parameters"],
            "Effective": result["effective"],
            "CPU resources": cfg["resources"],
        }
        if result.get("retired_through"):
            rows["Historical attempts through"] = result["retired_through"]
            if not result["attempts"]:
                rows["Current state"] = "building"
        if "queued" in result:
            rows["Queued"] = result["queued"]
        for r in result["attempts"]:
            rows[f"Attempt {r['number']}"] = (
                f"{r['state']}  {r['revision'] or '—'}  {r['detail'] or ''}"
            )
        for rev in result.get("results", []):
            fields = rev["metadata"]
            rows[f"Result {rev['id'][:8]}"] = {
                k: fields[k]
                for k in (
                    "series_id",
                    "angpix",
                    "ordered_ids",
                    "excluded",
                    "applied",
                    "grid",
                    "eligibility",
                )
                if k in fields
            }
            rows[f"Files {rev['id'][:8]}"] = {
                r["role"]: r["status"] for r in rev["artifacts"]
            }
        return _rows(rows) + "\nUse --json for complete records and attempt snapshots."
    # Published jobs and compatibility queries can both report eligibility.
    # Only the latter include the input kind and scope.
    if a.command == "compatibility":
        if "paths" in result:
            return _rows({"Scope": result["scope"], **result["paths"]})
        return _rows(
            {
                "Revision": result["revision"],
                "Kind": result["kind"],
                **result["eligibility"],
                "Scope": result["scope"],
            }
        )
    return _rows({str(k).replace("_", " ").capitalize(): v for k, v in result.items()})
