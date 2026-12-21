"""Argument-only adapter for the isolated Noble 23.11.4 Slurm laboratory."""

import os
import pwd
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .geometry import require
from .lane import Batch
from .placement import Capacity, Pool
from .storage import Record

LIVE = "id owner uid name state reason nodes submit start comment partition account".split()
HISTORY = "id raw owner uid cluster name comment state exit submit start end nodes resources account partition".split()
FORMAT = "JobID%64,JobIDRaw,User,UID,Cluster,JobName%100,Comment%100,State%40,ExitCode,Submit,Start,End,NodeList,AllocTRES,Account,Partition"
TERMINAL = frozenset(
    {
        "COMPLETED",
        "FAILED",
        "CANCELLED",
        "TIMEOUT",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "BOOT_FAIL",
        "PREEMPTED",
        "DEADLINE",
        "REVOKED",
    }
)
# A server-side rejection is different from an RPC or local parsing error.
REJECTIONS = (
    "Invalid account or account/partition combination specified",
    "Requested node configuration is not available",
    "Invalid qos specification",
    "Invalid QOS specification",
    "Invalid feature specification",
    "Invalid partition name specified",
    "More processors requested than permitted",
    "Job violates accounting/QOS policy",
)


class Rejected(ValueError):
    """The controller explicitly refused this exact request."""


def owner() -> str:
    name = pwd.getpwuid(os.geteuid()).pw_name
    require(
        name in {"wta", "wtb"}
        and os.getuid() == os.geteuid() != 0
        and os.uname().nodename == "wtlab"
        and Path("/sys/block/vda/serial").read_text().strip() == "WTLAB",
        "Slurm execution requires a test account in the isolated wtlab guest",
    )
    return name


def eligible() -> bool:
    """Is this account allowed to use this profile? No controller probe is made."""
    try:
        owner()
    except (KeyError, OSError, ValueError):
        return False
    return True


def command(program: str, *args: str, script: str | None = None) -> str:
    # No user sbatch defaults, federation target, preloads or environment export.
    require(
        program in {"sbatch", "squeue", "scontrol", "sacct", "scancel"},
        "unknown scheduler command",
    )
    result = subprocess.run(
        ["/usr/bin/" + program, *args],
        text=True,
        input=script,
        capture_output=True,
        env={
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "TZ": "UTC",
            "SLURM_TIME_FORMAT": "%s",
            "HOME": pwd.getpwuid(os.geteuid()).pw_dir,
        },
        timeout=12 if program == "sbatch" else 6,
    )
    if result.returncode:
        error = result.stderr.strip()[:2048]
        if (
            program == "sbatch"
            and not result.stdout.strip()
            and any(
                "Batch job submission failed: " + reason in error
                for reason in REJECTIONS
            )
        ):
            raise Rejected(error)
        raise ValueError(f"{program} failed ({result.returncode}): {error}")
    return result.stdout.strip()


def cluster() -> None:
    owner()
    config = command("scontrol", "show", "config")
    require(
        re.findall(r"(?m)^ClusterName\s*=\s*(\S+)", config) == ["wtlab"]
        and command("scontrol", "--version") == "slurm-wlm 23.11.4",
        "unsupported cluster or Slurm version",
    )


def field(line: str, key: str) -> str:
    values = re.findall(r"(?:^|\s)" + re.escape(key) + r"=(\S+)", line)
    require(len(values) == 1, f"missing or ambiguous Slurm field {key}")
    return str(values[0])


def capacity() -> Pool:
    cluster()
    nodes: dict[str, Capacity] = {}
    for line in command("scontrol", "-od", "show", "nodes").splitlines():
        name = field(line, "NodeName")
        require(
            name not in nodes
            and field(line, "Partitions") == "lab"
            and field(line, "NodeHostName") == "wtlab",
            "unexpected scheduler topology",
        )
        gres = field(line, "Gres")
        require(re.fullmatch(r"gpu:[24]", gres), "unsupported simulated GRES")
        nodes[name] = Capacity(
            cpus=int(field(line, "CPUTot")),
            memory_mib=int(field(line, "RealMemory")),
            gpus=int(gres[-1]),
        )
    n = len(nodes)
    require(
        set(nodes) == ({"wt1"} if n == 1 else {"wt1", "wt2"})
        and all(
            v == Capacity(cpus=2 // n, memory_mib=1536 // n, gpus=4 // n)
            for v in nodes.values()
        ),
        "unrecognized lab node layout",
    )
    return Pool(nodes=n, per_node=nodes["wt1"])


def submit(options: list[str], script: str) -> tuple[int, str]:
    raw = command("sbatch", *options, script=script)
    match = re.fullmatch(r"([1-9][0-9]{0,9})(?:;wtlab)?", raw)
    if not match:
        raise ValueError("unrecognized sbatch receipt, checking original identity")
    return int(match[1]), raw


def parse(text: str, columns: list[str]) -> list[dict[str, str]]:
    return [
        dict(zip(columns, line.split("|"), strict=True))
        for line in text.splitlines()
        if line
    ]


def valid_step(parent: Record, step: Record) -> bool:
    """Slurm omits user, UID and partition on steps in the qualified lab."""
    return bool(
        re.fullmatch(rf"{parent['id']}\.(0|[1-9][0-9]*)", step["id"])
        and step["raw"] == step["id"]
        and step["cluster"] == parent["cluster"]
        and step["account"] == parent["account"]
        and all(step[k] in ("", parent[k]) for k in ("owner", "uid", "partition"))
        and step["state"].partition(" ")[0] in TERMINAL
        and re.fullmatch(r"[0-9]+:[0-9]+", step["exit"])
    )


@dataclass(frozen=True)
class Submission:
    token: str
    user: str
    uid: int
    sent_ns: int
    request: Batch
    job: int | None

    @property
    def name(self) -> str:
        return "wt-" + self.token

    def check_owner(self) -> None:
        require(self.uid == os.geteuid() and self.user == owner(), "wrong Slurm owner")
        cluster()

    def identify(self, row: dict[str, str], *, accounting: bool) -> tuple[int, int]:
        """Reject duplicate, malformed or recycled IDs, including in history."""
        m = re.fullmatch(r"([1-9][0-9]{0,9})(?:_(0|[1-9][0-9]{0,3}))?", row["id"])
        if not m:
            raise ValueError("unexpanded or invalid scheduler identity")
        root = int(m[1])
        index = int(m[2] or 0)
        require(
            (self.job is None or self.job == root)
            and (m[2] is not None) == self.request.array
            and index < len(self.request.members),
            "wrong submission or array element",
        )
        expected = {
            "owner": self.user,
            "uid": str(self.uid),
            "name": self.name,
            "account": self.request.site.account,
            "partition": self.request.site.partition,
        }
        if accounting or "cluster" in row:
            expected["cluster"] = self.request.site.cluster
        mismatches = [key for key, value in expected.items() if row.get(key) != value]
        if (
            not re.fullmatch("[0-9]{1,12}", row["submit"])
            or abs(int(row["submit"]) - self.sent_ns // 10**9) > 30
        ):
            mismatches.append("submit")
        source = "accounting" if accounting else "live queue"
        require(
            not mismatches,
            f"{source} identity mismatch for {row['id']} in {', '.join(mismatches)}",
        )
        # slurmdbd fills Comment only at completion with job_comment enabled.
        require(
            row["comment"] == self.name
            or (
                accounting
                and not row["comment"]
                and row["state"].split()[0] not in TERMINAL
            ),
            "Slurm comment differs from correlation token",
        )
        return root, index

    def query(self, *, history: bool) -> list[dict[str, str]]:
        if not history:
            result = command(
                "squeue",
                "--me",
                "-r",
                "-h",
                "-o",
                "%i|%u|%U|%j|%T|%r|%N|%V|%S|%k|%P|%a",
            )
            rows = parse(result, LIVE)
        else:
            select = (
                ["-j", str(self.job)]
                if self.job
                else [
                    "--name=" + self.name,
                    "--starttime="
                    + time.strftime(
                        "%Y-%m-%dT%H:%M:%S", time.gmtime(self.sent_ns // 10**9 - 120)
                    ),
                ]
            )
            result = command(
                "sacct", "-nPX", "--duplicates", "--array", *select, "-o", FORMAT
            )
            rows = parse(result, HISTORY)
        return [
            r
            for r in rows
            if r["name"] == self.name
            or r["comment"] == self.name
            or (self.job is not None and r["id"].split("_")[0] == str(self.job))
        ]

    def _live_split(
        self,
        job: int,
        target: Record,
        other: dict[str, str],
        history: list[dict[str, str]],
    ) -> bool:
        """Recognize only Slurm 23.11's expanded, unallocated array placeholder.

        sacct --array may still expand the root over an already split running
        element. Keep both rows. Only the independently observed live element
        is actionable and scontrol must also confirm its split raw ID.
        Never select terminal evidence out of duplicate accounting.
        """
        if not (
            self.request.array
            and "live" in target
            and "history" in target
            and "placeholder" not in target
        ):
            return False
        live = target["live"]
        first = target["history"]
        pending, active = (
            (first, other) if first["state"] == "PENDING" else (other, first)
        )
        if not (
            live["state"] == active["state"] == "RUNNING"
            and pending["state"] == "PENDING"
            and pending["raw"] == str(job)
            and pending["nodes"] in ("None assigned", "")
            and not pending["start"].isdigit()
            and not pending["end"].isdigit()
            and not pending["resources"]
            and active["raw"] != str(job)
            and re.fullmatch("[1-9][0-9]*", active["raw"])
            and active["start"].isdigit()
            and active["start"] == live["start"]
            and active["nodes"] == live["nodes"]
            and pending["submit"] == active["submit"] == live["submit"]
            and any(
                r["raw"] == str(job)
                and r["state"] == "PENDING"
                and r["id"] != live["id"]
                for r in history
            )
        ):
            return False
        target["live"] = {**live, "split_raw": active["raw"]}
        target["placeholder"] = pending
        target["history"] = active
        return True

    def match(
        self, live: list[dict[str, str]], history: list[dict[str, str]]
    ) -> tuple[int, dict[int, Record]]:
        roots = set()
        matches: dict[int, Record] = {}
        for source, rows in (("live", live), ("history", history)):
            for row in rows:
                job, index = self.identify(row, accounting=source == "history")
                roots.add(job)
                target = matches.setdefault(index, {})
                if source in target or "ambiguous" in target:
                    if source == "history" and self._live_split(
                        job, target, row, history
                    ):
                        continue
                    require(
                        self.job is not None,
                        "duplicate scheduler record during receipt recovery",
                    )
                    matches[index] = {"ambiguous": "duplicate scheduler record"}
                    continue
                if target:
                    require(
                        target["live"]["submit"] == row["submit"],
                        "scheduler submission times differ",
                    )
                target[source] = row
        require(len(roots) == 1, "missing or ambiguous scheduler evidence")
        return roots.pop(), matches

    def verify_target(self, row: dict[str, str]) -> str:
        job, index = self.identify(row, accounting=False)
        require(self.job == job, "missing durable scheduler identity")
        target = row["id"]
        detail = command("scontrol", "-o", "show", "job", target)
        require(
            len(detail.splitlines()) == 1
            and field(detail, "JobName") == self.name
            and field(detail, "Comment") == self.name
            and field(detail, "UserId") == f"{self.user}({self.uid})"
            and field(detail, "SubmitTime") == row["submit"]
            and field(detail, "Account") == self.request.site.account
            and field(detail, "Partition") == self.request.site.partition
            and field(detail, "Restarts") == "0",
            "scheduler target identity changed",
        )
        if self.request.array:
            require(
                field(detail, "ArrayJobId") == str(job)
                and field(detail, "ArrayTaskId") == str(index),
                "wrong cancellation element",
            )
            if "split_raw" in row:
                require(
                    field(detail, "JobId") == row["split_raw"]
                    and field(detail, "JobState") == "RUNNING",
                    "split element identity changed",
                )
        else:
            require(
                field(detail, "JobId") == str(job) and "ArrayJobId=" not in detail,
                "wrong cancellation allocation",
            )
        return field(detail, "JobState")

    def cancel_array(self, rows: list[Record]) -> None:
        """The master has durable cancellation intent for every remaining element."""
        self.check_owner()
        require(self.job and self.request.array and rows, "missing array receipt")
        require(
            all(self.identify(row, accounting=False)[0] == self.job for row in rows),
            "mixed array identity",
        )
        # One exact current element binds the whole array to this immutable
        # allocation. A changed/missing element forces a fresh observation.
        self.verify_target(rows[0])
        command("scancel", str(self.job))

    def cancel(self, row: dict[str, str]) -> None:
        # Never combine --user or --name with an array element. Slurm 23.11
        # can then select the entire compressed record of pending siblings.
        self.check_owner()
        state = self.verify_target(row)
        if self.request.array and state == "PENDING":
            command("scontrol", "hold", row["id"])
            state = self.verify_target(row)
        if state in {"RUNNING", "PENDING", "CONFIGURING", "SUSPENDED"}:
            command("scancel", row["id"])

    def steps(self, allocation: Record) -> list[Record]:
        """Read every numbered step under the same terminal allocation."""
        require(self.job is not None, "missing fixed allocation receipt")
        rows = parse(
            command(
                "sacct",
                "-nP",
                "--duplicates",
                "--array",
                "-j",
                str(self.job),
                "-o",
                FORMAT,
            ),
            HISTORY,
        )
        identities = [r for r in rows if "." not in r["id"]]
        require(len(identities) == 1, "ambiguous fixed allocation history")
        self.identify(identities[0], accounting=True)
        # The summary and step-inclusive queries are separate snapshots.
        # Even normal accounting updates (e.g. a late signal) must settle
        # before using the allocation in one to interpret steps in the other.
        changed = [k for k in HISTORY if identities[0][k] != allocation[k]]
        require(not changed, f"allocation changed in {', '.join(changed)}")
        # Keep malformed rows too. Discarding one can hide a duplicate
        # step name or raw ID. The master checks each member separately.
        return [row for row in rows if "." in row["id"]]
