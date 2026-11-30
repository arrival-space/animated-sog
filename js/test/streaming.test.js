// Format v2 (streaming segments): a two-segment file made here from test-data/rubloff-1s.asog (its splats
// split in two halves, the second half a copy of the clip one second later), decoded whole, per segment, and
// from a segment's byte range alone.
import assert from "node:assert/strict";
import { before, test } from "node:test";
import { inflateSync } from "node:zlib";
import {
    HEADER_SIZE, decodeAsog, decodeSegment, decodeShared, decodeStream, evaluateSplatAt, isWholeTimeline,
    openAsog, openRange, parseHeader, parseManifest, timeUntilSegment,
} from "../src/index.js";
import { encodeStream, readRubloff } from "./helpers.js";

const v1 = readRubloff();
/** @type {Uint8Array} */
let v2;
let half = 0;
let v1Data, v2Data;

/**
 * The v2 layout (format spec 8): header, manifest with the segment index, the shared SH palette, then the
 * segments. Rows [0, half) stay clip 0 (0-1 s); rows [half, n) become clip 1, the same clip at 1-2 s.
 */
function makeV2(bytes) {
    const header = parseHeader(bytes.subarray(0, HEADER_SIZE));
    const man = parseManifest(bytes.subarray(header.manifestOffset, header.manifestOffset + header.manifestLength));
    const n = man.count;
    half = n >> 1;
    const blocks = [];
    let size = 0;
    const append = (data) => { // on an 8-byte boundary, like the reference encoder
        const at = Math.ceil(size / 8) * 8;
        blocks.push([at, data]);
        size = at + data.length;
        return at;
    };
    const streams = [];
    const palette = man.streams.find((s) => s.name === "shpalette");
    const pStart = header.payloadOffset + palette.byteOffset;
    streams.push({ ...palette, byteOffset: append(bytes.subarray(pStart, pStart + palette.byteLength)) });
    const clip1 = structuredClone(man.clips[0]);
    for (const k of ["frameStart", "frameEndExclusive"]) clip1.global[k] += man.timeline.frameRate;
    for (const k of ["activeTimeStart", "activeTimeEnd", "coreTimeStart", "coreTimeEnd"]) clip1.global[k] += 1;
    const clips = [man.clips[0], clip1];
    const segments = [[0, half, 0], [half, n, 1]].map(([lo, hi, c]) => {
        size = Math.ceil(size / 8) * 8;
        const start = size;
        const entries = man.streams.filter((s) => s.name !== "shpalette").map((s) => {
            const at = header.payloadOffset + s.byteOffset;
            const values = decodeStream(s, new Uint8Array(inflateSync(bytes.subarray(at, at + s.byteLength))));
            const rows = [];
            for (let i = lo; i < hi; i++) {
                const row = Array.from(values.subarray(i * s.channels, (i + 1) * s.channels));
                if (s.name === "flags") row[0] = (row[0] & 1) | (c << 1);
                rows.push(row);
            }
            const { desc, comp } = encodeStream(rows, s.delta);
            return { ...desc, name: s.name, byteOffset: append(comp) };
        });
        return { clips: [c], count: hi - lo, timeStart: clips[c].global.activeTimeStart, timeEnd: clips[c].global.activeTimeEnd,
            byteOffset: start, byteLength: size - start, streams: entries };
    });
    const manifest = { ...man, version: 2, clips, timeline: { ...man.timeline, durationSeconds: 2, totalFrames: 2 * man.timeline.frameRate },
        streams, segments };
    const mj = new TextEncoder().encode(JSON.stringify(manifest));
    const payloadOffset = Math.ceil((HEADER_SIZE + mj.length) / 64) * 64;
    const out = new Uint8Array(payloadOffset + size);
    out.set(bytes.subarray(0, 16));
    const dv = new DataView(out.buffer);
    [HEADER_SIZE, mj.length, payloadOffset, size].forEach((v, k) => dv.setBigUint64(16 + 8 * k, BigInt(v), true));
    out.set(mj, HEADER_SIZE);
    for (const [at, data] of blocks) out.set(data, payloadOffset + at);
    return out;
}

before(async () => {
    v2 = makeV2(v1);
    v1Data = await decodeAsog(v1);
    v2Data = await decodeAsog(v2);
});

test("v2: the whole-file decode equals v1 (but for the clip bits of the second half)", () => {
    assert.equal(v2Data.manifest.version, 2);
    assert.equal(v2Data.count, v1Data.count);
    for (const name of ["means_l", "means_u", "quats", "scales", "sh0", "sh_labels", "sh_centroids"]) {
        assert.deepEqual(v2Data.sog[name], v1Data.sog[name], name);
    }
    assert.deepEqual(v2Data.motion.B, v1Data.motion.B);
    assert.deepEqual(v2Data.centers, v1Data.centers);
    const A1 = v1Data.motion.A, A2 = v2Data.motion.A;
    for (let i = 0; i < v1Data.count; i++) {
        for (let c = 0; c < 3; c++) assert.equal(A2[i * 4 + c], A1[i * 4 + c]);
        assert.equal(A2[i * 4 + 3], (A1[i * 4 + 3] & 0x1ffff) | ((i < half ? 0 : 1) << 17));
    }
    assert.equal(v2Data.clips.length, 16);
});

test("v2: the second segment plays the first's motion one second later", () => {
    for (const i of [half, half + 1234, v1Data.count - 1]) {
        for (const t of [0.2, 0.5, 0.8]) {
            const a = evaluateSplatAt(v1Data, i, t), b = evaluateSplatAt(v2Data, i, t + 1);
            for (let c = 0; c < 3; c++) assert.ok(Math.abs(b.center[c] - a.center[c]) < 1e-9); // t + 1 - 1 in float
            assert.ok(Math.abs(b.weight - a.weight) < 1e-6);
            assert.equal(evaluateSplatAt(v2Data, i, t).weight, 0);
        }
    }
});

test("v2: decodeShared + decodeSegment, from the file and from a segment's byte range alone", async () => {
    const file = await openAsog(v2);
    const shared = await decodeShared(file);
    assert.equal(shared.count, 0);
    assert.deepEqual(shared.sog.sh_centroids, v1Data.sog.sh_centroids);
    for (const [k, base] of [[0, 0], [1, half]]) {
        const seg = file.manifest.segments[k];
        // what an HTTP Range request returns: only [byteOffset, byteOffset + byteLength) of the payload
        const start = file.header.payloadOffset + seg.byteOffset;
        const only = new Uint8Array(v2.length);
        only.set(v2.subarray(start, start + seg.byteLength), start);
        const reader = await openRange(only, start, seg.byteLength);
        const part = await decodeSegment(file, k, { reader });
        assert.equal(part.count, seg.count);
        assert.equal(part.segment, k);
        assert.equal(part.sog.sh_centroids, undefined);
        assert.deepEqual(part.centers, v2Data.centers.subarray(base * 3, (base + part.count) * 3));
        assert.deepEqual(part.motion.B.subarray(0, part.count * 16), v2Data.motion.B.subarray(base * 16, (base + part.count) * 16));
        assert.deepEqual(part.sog.quats.subarray(0, part.count * 4), v2Data.sog.quats.subarray(base * 4, (base + part.count) * 4));
    }
});

test("v2: a streamed Blob reads by range like a server that answers Range requests", async () => {
    const blob = new Blob([v2]);
    const file = await openAsog(blob);
    assert.equal(file.reader.ranges, true);
    const seg = file.manifest.segments[1];
    const reader = await openRange(blob, file.header.payloadOffset + seg.byteOffset, seg.byteLength);
    const part = await decodeSegment(file, 1, { reader });
    assert.deepEqual(part.centers, v2Data.centers.subarray(half * 3));
});

test("segment timing on the looping timeline", () => {
    const D = 30.5, seg = { timeStart: 1.9, timeEnd: 3.9 };
    assert.equal(timeUntilSegment(seg, 2.5, D), 0);
    assert.equal(timeUntilSegment(seg, 1.9, D), 0);
    assert.ok(Math.abs(timeUntilSegment(seg, 1.5, D) - 0.4) < 1e-12);
    assert.ok(Math.abs(timeUntilSegment(seg, 3.9, D) - (D - 2)) < 1e-12);
    assert.ok(Math.abs(timeUntilSegment(seg, 30, D) - 2.4) < 1e-12); // through the wrap
    assert.equal(isWholeTimeline({ timeStart: 0, timeEnd: D }, D), true);
    assert.equal(isWholeTimeline(seg, D), false);
});
