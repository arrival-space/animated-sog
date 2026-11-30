/**
 * Timing of v2 segments (format spec 8) on the looping timeline, for players that hold only the segments
 * they need.
 */

/**
 * Seconds from loop time t until a segment is active: 0 while it is (timeStart <= t < timeEnd), else the
 * time to its next start, through the loop's wrap.
 * @param {{ timeStart: number, timeEnd: number }} seg
 * @param {number} t - seconds, in [0, duration)
 * @param {number} duration
 * @returns {number}
 */
export function timeUntilSegment(seg, t, duration) {
    if (seg.timeStart <= t && t < seg.timeEnd) return 0;
    return (((seg.timeStart - t) % duration) + duration) % duration;
}

/**
 * Does a segment run over the whole timeline (e.g. a shared static background)?
 * @param {{ timeStart: number, timeEnd: number }} seg
 * @param {number} duration
 */
export function isWholeTimeline(seg, duration) {
    return seg.timeStart <= 0 && seg.timeEnd >= duration;
}
