// strumsync easy view: a JavaScript port of server/strumsync/easy.py, so the app works without a server.
// Turns raw analysis (Harte chord labels, beat times) into the beginner-friendly song the player shows.
(function (root) {
  const PITCHES = {C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11};
  const NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];
  const MINOR_FAMILY = new Set(["min", "min7", "min6", "minmaj7", "min9", "min11", "min13", "dim", "dim7", "hdim7"]);
  const EASY = new Set(["C", "G", "D", "A", "E", "Am", "Em", "Dm"]);
  const OK = new Set(["F", "Bm", "B7", "E7", "A7", "D7", "G7", "C7"]);

  const chordName = c => c ? NAMES[c.root] + (c.minor ? "m" : "") : null;
  const transpose = (c, s) => c ? {root: ((c.root + s) % 12 + 12) % 12, minor: c.minor} : null;
  const same = (a, b) => (!a && !b) || (a && b && a.root === b.root && a.minor === b.minor);
  const key = c => c ? `${c.root}${c.minor ? "m" : ""}` : "N";

  function parseRoot(t) {
    if (!t || !(t[0].toUpperCase() in PITCHES)) return null;
    let v = PITCHES[t[0].toUpperCase()];
    for (const a of t.slice(1)) { if (a === "#") v++; else if (a === "b") v--; else return null; }
    return ((v % 12) + 12) % 12;
  }
  function simplify(label) {
    if (!label) return null;
    label = label.trim();
    if (label === "N" || label === "X") return null;
    label = label.split("/")[0];
    let rootText, quality;
    if (label.includes(":")) { [rootText, quality] = label.split(":"); quality = quality.split("(")[0] || "maj"; }
    else {
      let i = 1; while (i < label.length && "#b".includes(label[i])) i++;
      rootText = label.slice(0, i); const rest = label.slice(i);
      quality = rest.startsWith("m") && !rest.startsWith("maj") ? "min" : (rest.startsWith("dim") ? "dim" : "maj");
    }
    const r = parseRoot(rootText);
    return r === null ? null : {root: r, minor: MINOR_FAMILY.has(quality)};
  }
  function median(xs) { const a = [...xs].sort((x, y) => x - y); const n = a.length; return n ? (n % 2 ? a[n >> 1] : (a[n / 2 - 1] + a[n / 2]) / 2) : null; }
  function beatPeriod(beats) { return beats.length < 2 ? null : median(beats.slice(1).map((b, i) => b - beats[i])); }
  function snap(t, beats, tol) {
    if (!beats.length) return t;
    let best = beats[0]; for (const b of beats) if (Math.abs(b - t) < Math.abs(best - t)) best = b;
    return Math.abs(best - t) <= tol ? best : t;
  }
  function absorb(segs, tooSmall) {
    let changed = true;
    while (changed && segs.length > 1) {
      changed = false;
      for (let i = 0; i < segs.length; i++) {
        if (tooSmall(segs[i])) { if (i > 0) segs[i - 1].end = segs[i].end; else segs[1].start = segs[i].start; segs.splice(i, 1); changed = true; break; }
      }
    }
  }
  function merge(segs, period) {
    const out = [];
    for (const s of segs) {
      if (out.length && same(out[out.length - 1].chord, s.chord)) out[out.length - 1].end = s.end;
      else { if (out.length && s.start - out[out.length - 1].end < period) s.start = out[out.length - 1].end; out.push(s); }
    }
    return out;
  }
  function cleanSegments(raw, beats, bpb = 4, minBeats = 2, rareShare = 0.05) {
    const period = beatPeriod(beats) || 0.5;
    let segs = [];
    for (const r of [...raw].sort((a, b) => a.start - b.start)) {
      const start = snap(+r.start, beats, period / 2), end = snap(+r.end, beats, period / 2);
      if (end > start) segs.push({start, end, label: r.label, chord: simplify(r.label)});
    }
    absorb(segs, s => s.end - s.start < period * minBeats - 1e-6);
    segs = merge(segs, period);
    const total = segs.reduce((a, s) => a + s.end - s.start, 0) || 1, share = {};
    for (const s of segs) share[key(s.chord)] = (share[key(s.chord)] || 0) + (s.end - s.start) / total;
    absorb(segs, s => share[key(s.chord)] < rareShare && s.end - s.start < period * bpb - 1e-6);
    return merge(segs, period);
  }
  const DEG = [[0, false], [2, true], [4, true], [5, false], [7, false], [9, true]];
  // minor keys also get the major V (harmonic minor), e.g. F# in B minor
  const MINOR_DEG = [[0, true], [3, false], [5, true], [7, true], [7, false], [8, false], [10, false]];
  function estimateKey(segs) {
    const w = {};
    for (const s of segs) if (s.chord) w[key(s.chord)] = (w[key(s.chord)] || 0) + s.end - s.start;
    if (!Object.keys(w).length) return null;
    let best = null, bestScore = -1;
    for (let t = 0; t < 12; t++) for (const minor of [false, true]) {
      let sc = 0; for (const [d, m] of (minor ? MINOR_DEG : DEG)) sc += w[key({root: (t + d) % 12, minor: m})] || 0;
      sc += (minor ? 0.29 : 0.3) * (w[key({root: t, minor})] || 0);     // home chord; ties go to major
      if (sc > bestScore + 1e-9) { best = {root: t, minor}; bestScore = sc; }
    }
    return chordName(best);
  }
  const shapeScore = n => EASY.has(n) ? 1 : OK.has(n) ? 0.6 : 0.4;
  function suggestCapo(segs, maxFret = 7) {
    const total = segs.filter(s => s.chord).reduce((a, s) => a + s.end - s.start, 0) || 1;
    let best = null;
    for (let fret = 0; fret <= maxFret; fret++) {
      const names = new Set();
      let score = 0;
      for (const s of segs) if (s.chord) { const n = chordName(transpose(s.chord, -fret)); names.add(n); score += (s.end - s.start) * shapeScore(n); }
      score /= total;
      const adj = score - 0.04 * fret - 0.005 * names.size;
      if (!best || adj > best.adj + 1e-9) best = {adj, fret, score};
    }
    const shapes = [...new Set(segs.filter(s => s.chord).map(s => chordName(transpose(s.chord, -best.fret))))].sort();
    return {fret: best.fret, easy_ratio: +best.score.toFixed(3), shapes};
  }
  function estimateMeter(beats, downbeats) {
    if (downbeats.length < 2 || !beats.length) return 4;
    const counts = [];
    for (let i = 0; i < downbeats.length - 1; i++) { const n = beats.filter(t => downbeats[i] - 1e-3 <= t && t < downbeats[i + 1] - 1e-3).length; if (n) counts.push(n); }
    const m = Math.round(median(counts) || 4);
    return [2, 3, 4, 6].includes(m) ? m : 4;
  }
  function estimateTempo(beats) { const p = beatPeriod(beats); return p ? +(60 / p).toFixed(1) : null; }
  const PATTERNS = {4: "D-DU-UDU", 3: "D-DUDU", 2: "D-DU", 6: "D-UD-UD-UD-U"};
  function suggestStrum(tempo, bpb) {
    const speed = tempo === null ? "mid" : tempo < 80 ? "slow" : tempo <= 135 ? "mid" : "fast";
    const p = [...(PATTERNS[bpb] || PATTERNS[4])];
    return {pattern: p, slots_per_beat: p.length / bpb, speed};
  }
  function fullLabel(seg, raw) {
    if (!seg.chord) return null;
    let best = null, len = 0;
    for (const r of raw) {
      const o = Math.min(seg.end, r.end) - Math.max(seg.start, r.start);
      if (o > 0 && same(simplify(r.label), seg.chord) && o > len) { best = r.label; len = o; }
    }
    return best || seg.label;
  }
  function withEasy(song) {
    const {raw_chords: raw, beats, downbeats} = song;
    const meter = estimateMeter(beats, downbeats);
    const segs = cleanSegments(raw, beats, meter);
    const capo = suggestCapo(segs), tempo = estimateTempo(beats);
    let strum = suggestStrum(tempo, meter);
    if (song.rhythm) strum = {pattern: song.rhythm.main.pattern, slots_per_beat: song.rhythm.slots_per_beat, name: song.rhythm.main.name, detected: true, speed: strum.speed};
    else strum = {...strum, name: "Suggested starter pattern", detected: false};
    return Object.assign(song, {
      tempo, beats_per_bar: meter, key: estimateKey(segs), capo, strum,
      chords: segs.map(s => ({start: +s.start.toFixed(3), end: +s.end.toFixed(3), label: s.label, full: fullLabel(s, raw),
                              simple: chordName(s.chord), shape: s.chord ? chordName(transpose(s.chord, -capo.fret)) : null})),
    });
  }
  const api = {simplify, cleanSegments, suggestCapo, estimateKey, estimateMeter, estimateTempo, withEasy, chordName};
  if (typeof module !== "undefined") module.exports = api; else root.StrumEasy = api;
})(typeof self !== "undefined" ? self : this);
