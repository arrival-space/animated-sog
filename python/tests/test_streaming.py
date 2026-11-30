"""Format v2 (streaming segments): the same splats as v1, split into self-contained segments with an index."""

import io

import numpy as np
import pytest
import synthetic

import asog
from asog import check, container, info

ARRAYS = ("means", "quats", "log_scales", "sh0", "opacity", "shN", "mu", "sigma", "anchor", "static", "clip")


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """The shared-room layout (clip 0 static over the whole timeline, clips 1 and 2 moving) as v1 and v2."""
    d = tmp_path_factory.mktemp("streaming")
    source = d / "shared.trigsbin"
    synthetic.make_trigsbin(source, shared_static=True)
    v1, v2 = d / "shared.asog", d / "shared_v2.asog"
    asog.encode(source, v1, prune=0.2)
    container.to_v2(v1, v2)
    return source, v1, v2


def _perm(a1: asog.Asog, man2: dict) -> np.ndarray:
    """v1 rows in v2 order: segment by segment, each keeping the v1 order."""
    return np.concatenate(container.segment_rows(man2, (a1.clip << 1) | a1.static))


def test_v2_decodes_to_the_v1_splats(shared):
    _, v1, v2 = shared
    a1, a2 = asog.read(v1), asog.read(v2)
    assert a2.manifest["version"] == 2 and a2.count == a1.count
    p = _perm(a1, a2.manifest)
    assert sorted(p) == list(range(a1.count))
    for name in ARRAYS:
        np.testing.assert_array_equal(getattr(a2, name), getattr(a1, name)[p], err_msg=name)
    np.testing.assert_array_equal(a2.omega, a1.omega[:, p])
    np.testing.assert_array_equal(a2.g, a1.g[:, p])
    # evaluate: bit-identical at any time, including the clip boundary at 1 s and the loop end
    for t in (0.0, 0.37, 0.999, 1.0, 1.001, 1.5, 1.9999):
        f1, f2 = a1.evaluate(t), a2.evaluate(t)
        np.testing.assert_array_equal(f2.positions, f1.positions[p])
        np.testing.assert_array_equal(f2.rotations, f1.rotations[p])
        np.testing.assert_array_equal(f2.weights, f1.weights[p])


def test_segment_index(shared):
    _, v1, v2 = shared
    man1, s1, _ = container.read(v1)
    with open(v2, "rb") as f:
        man, header = container.read_manifest(f)
    segs = man["segments"]
    # the plan: the whole-timeline room first, then each window in time order
    assert [s["clips"] for s in segs] == [[0], [1], [2]]
    assert [(s["timeStart"], s["timeEnd"]) for s in segs] == [(0.0, 2.0), (0.0, 1.0), (1.0, 2.0)]
    counts = np.bincount(s1["flags"][:, 0] >> 1).tolist()
    assert [s["count"] for s in segs] == counts and sum(counts) == man["count"]
    # the shared palette, then the segments back to back; every stream inside its segment's byte range
    assert [s["name"] for s in man["streams"]] == ["shpalette"]
    end = man["streams"][0]["byteOffset"] + man["streams"][0]["byteLength"]
    for seg in segs:
        assert seg["byteOffset"] >= end and seg["byteOffset"] % 8 == 0
        names = [s["name"] for s in seg["streams"]]
        assert names == [s["name"] for s in man1["streams"] if s["name"] != "shpalette"]
        for s in seg["streams"]:
            assert s["count"] == seg["count"]
            assert seg["byteOffset"] <= s["byteOffset"] and s["byteOffset"] + s["byteLength"] <= seg["byteOffset"] + seg["byteLength"]
        end = seg["byteOffset"] + seg["byteLength"]
    assert header.payload_offset + end == v2.stat().st_size
    # a segment decodes from its own byte range alone (what an HTTP Range request returns)
    raw = v2.read_bytes()
    seg = segs[2]
    blob = raw[header.payload_offset + seg["byteOffset"]: header.payload_offset + seg["byteOffset"] + seg["byteLength"]]
    flags = next(s for s in seg["streams"] if s["name"] == "flags")
    o = flags["byteOffset"] - seg["byteOffset"]
    got = container.decode_stream(flags, blob[o:o + flags["byteLength"]])[:, 0]
    assert np.all(got >> 1 == 2) and len(got) == seg["count"]


def test_v2_without_a_whole_timeline_clip(tmp_path, synthetic_asog):
    """Two clips back to back, each with its own statics: two segments, no base."""
    v2 = tmp_path / "plain_v2.asog"
    container.to_v2(synthetic_asog, v2)
    a1, a2 = asog.read(synthetic_asog), asog.read(v2)
    assert [s["clips"] for s in a2.manifest["segments"]] == [[0], [1]]
    p = _perm(a1, a2.manifest)
    np.testing.assert_array_equal(a2.means, a1.means[p])
    np.testing.assert_array_equal(a2.evaluate(1.25).positions, a1.evaluate(1.25).positions[p])


def test_audio_and_streaming_encode(tmp_path, shared):
    source, v1, _ = shared
    sound = tmp_path / "loop.mp3"
    sound.write_bytes(b"ID3" + bytes(range(256)) * 10)
    path = tmp_path / "direct_v2.asog"
    stats = asog.encode(source, path, prune=0.2, audio=sound, streaming=True)
    a1, a2 = asog.read(v1), asog.read(path)
    assert a2.audio == sound.read_bytes() and a2.manifest["version"] == 2
    # the soundtrack sits before the segments, so a sequential download has it before the windows
    assert a2.manifest["audio"]["byteOffset"] < a2.manifest["segments"][0]["byteOffset"]
    assert stats.bytes == path.stat().st_size and set(stats.stream_bytes) >= {"means", "flags", "shpalette"}
    p = _perm(a1, a2.manifest)
    # the SH palette's k-means may run on the GPU (not bit-reproducible): everything else is exact
    for name in ARRAYS:
        if name != "shN":
            np.testing.assert_array_equal(getattr(a2, name), getattr(a1, name)[p], err_msg=name)


def test_check_and_info_read_v2(shared, capsys):
    source, v1, v2 = shared
    r1, r2 = check.report(source, v1), check.report(source, v2)
    # every splat (the motion error samples every 7th dynamic splat, a different subset in the v2 order)
    for k in ("position_max", "position_p99", "rotation_deg_p99", "log_scale_mean", "opacity_max", "sh0_colour_mean"):
        assert r2[k] == pytest.approx(r1[k], rel=1e-9), k
    text = info.summary(v2)
    assert "asog v2" in text and "3 segment(s)" in text and "segment 0: clips [0]" in text
    assert info.summary(v1).splitlines()[1] == text.splitlines()[1]   # same splat counts


def test_to_v2_refuses_v2(shared, tmp_path):
    with pytest.raises(ValueError, match="already v2"):
        container.to_v2(shared[2], tmp_path / "again.asog")


def test_reader_rejects_other_versions(tmp_path):
    path = tmp_path / "v3.asog"
    container.write(path, {"format": "asog", "version": 3, "count": 0}, [])
    with pytest.raises(ValueError, match="expected asog v1 or v2"):
        container.read(path)


def test_cli_segment_and_streaming_encode(tmp_path, shared, capsys):
    from asog.cli import main
    source, v1, _ = shared
    out = tmp_path / "cli_v2.asog"
    main(["segment", str(v1), str(out)])
    assert "wrote" in capsys.readouterr().out and container.read(out)[0]["version"] == 2
    enc = tmp_path / "cli_enc_v2.asog"
    main(["-q", "encode", str(source), str(enc), "--streaming", "--prune", "0"])
    assert len(container.read(enc)[0]["segments"]) == 3
