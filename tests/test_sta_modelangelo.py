"""Confirm the exported map bundle from RELION without running an atomic model."""

import json

import mrcfile
import pytest
from test_sta_average import average, project
from test_sta_extraction import native, preview, submit
from test_sta_postprocess import mask_map, options

from wedgetomo import sta_files, sta_jobs, sta_relion, storage
from wedgetomo import sta_modelangelo as m


def protein(path):
    return m.Protein(path=str(path), sha256=storage.digest(path), source="test protein")


def test_fasta(tmp_path):
    path = tmp_path / "example.fasta"
    for raw in ("", "ACDE", ">\nACD\n", ">one\nACD-5", ">a\n>b\nFFE\n"):
        path.write_text(raw)
        with pytest.raises(ValueError, match="FASTA"):
            protein(path).read()
    path.write_bytes(b">one|label\r\nACG\r\nTHL\r\n>two\nHY\n")
    assert protein(path).read() == (path.read_bytes(), [6, 2])
    with pytest.raises(ValueError, match="distinct"):
        m.Handoff(devices=(0, 0))


@native
@pytest.mark.integration
def test_handoff_is_relocatable(tmp_path):
    source, root, origin = project(tmp_path)
    first = submit(root, average(origin))
    _, mask = mask_map(root, source, "unit")
    post = submit(
        root,
        sta_jobs.request(
            "relion-postprocess", "A", dict(halves=first, mask=mask), options()
        ),
    )
    seq = tmp_path / "sequence.fasta"
    seq.write_text(">test\nATGCIHY\n")

    def job(revision, protein=None):
        return sta_jobs.request(
            "modelangelo-input",
            "A",
            dict(post=revision),
            m.Handoff(protein=protein, devices=(1, 0)),
        )

    with pytest.raises(ValueError, match="masked RELION"):
        preview(root, job(first))
    assert preview(root, job(post))["external_argv"][1] == "build_no_seq"
    req = job(post, protein(seq))
    plan = preview(root, req)
    assert not plan["commands"]
    assert not plan["dependencies"]["verified_for_inference"]
    rev = submit(root, req)
    seq.write_text(">test\nAGHY\n")
    with pytest.raises(ValueError, match="changed"):
        preview(root, req)
    root = root.rename(tmp_path / "moved")
    out = sta_jobs.inspect(root, rev).result["handoff"]
    target = tmp_path / "handed off"
    sta_files.export(root, rev, target)
    with pytest.raises(FileExistsError):
        sta_files.export(root, rev, target)
    assert out == json.loads((target / "handoff.json").read_text())
    assert out["external_argv"] == [
        "model_angelo",
        "build",
        "-pf",
        "protein.fasta",
        "-v",
        "postprocess_masked.mrc",
        "-o",
        "ModelAngelo/job001",
        "-d",
        "1,0",
    ]
    assert not out["executed"] and not out["hmmer"]
    assert not (target / out["expected_cif"]).exists() and out["coordinates"] is None
    assert (target / "protein.fasta").read_text() == ">test\nATGCIHY\n"
    data = sta_relion.load(root, post)
    for key, tag in (("masked", "map"), ("reference", "comparison")):
        item = data.maps[data.provenance[key]]
        assert (
            storage.digest(target / out[tag])
            == out[tag + "_sha256"]
            == item.file.sha256
        )
        with mrcfile.open(target / out[tag]) as vol:
            assert vol.data.shape == (32,) * 3 and vol.voxel_size.x == 4
