// strumsync on-device analysis. Runs in a Web Worker: no server, nothing leaves the device.
//
// Input: mono PCM at 22050 Hz. Output: the same "raw" song data the Python pipeline produces
// (beats, downbeats, raw_chords in Harte notation, rhythm), so easy.js can build the player view.
//
// Methods (classic signal processing, fast enough for phones):
// - onsets: log-magnitude spectral flux
// - tempo: autocorrelation of the onset envelope with a tempo prior
// - beats: dynamic-programming beat tracker (Ellis 2007, as in librosa)
// - meter and downbeats: the bar phase where accents and chord changes line up
// - chords: beat-synchronous chroma, chord templates, Viterbi smoothing
// - strum pattern: onsets on a beat grid, Viterbi over a pattern vocabulary (rhythm.py in JS)

const SR = 22050;

// ---------- FFT (radix-2, in place) ----------
function makeFFT(n) {
  const levels = Math.log2(n) | 0;
  const cos = new Float32Array(n / 2), sin = new Float32Array(n / 2);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
  const rev = new Uint32Array(n);
  for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < levels; b++) r = (r << 1) | ((i >>> b) & 1); rev[i] = r; }
  return (re, im) => {
    for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
    for (let size = 2; size <= n; size *= 2) {
      const half = size / 2, step = n / size;
      for (let i = 0; i < n; i += size) {
        for (let j = i, k = 0; j < i + half; j++, k += step) {
          const l = j + half;
          const tre = re[l] * cos[k] + im[l] * sin[k];
          const tim = -re[l] * sin[k] + im[l] * cos[k];
          re[l] = re[j] - tre; im[l] = im[j] - tim; re[j] += tre; im[j] += tim;
        }
      }
    }
  };
}

function hann(n) { const w = new Float32Array(n); for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n); return w; }

// Magnitude spectrogram, calling fn(frameIndex, mag) for each frame.
function stft(y, nfft, hop, fn) {
  const fft = makeFFT(nfft), win = hann(nfft);
  const re = new Float32Array(nfft), im = new Float32Array(nfft), mag = new Float32Array(nfft / 2 + 1);
  // centred frames (frame f is centred on sample f*hop), so frame times line up with the audio
  const frames = Math.max(1, Math.floor(y.length / hop) + 1);
  for (let f = 0; f < frames; f++) {
    const off = f * hop - nfft / 2;
    for (let i = 0; i < nfft; i++) { re[i] = (y[off + i] || 0) * win[i]; im[i] = 0; }
    fft(re, im);
    for (let k = 0; k <= nfft / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
    fn(f, mag);
  }
  return frames;
}

// ---------- onset envelope ----------
const ONSET_HOP = 256, ONSET_FFT = 1024;
function onsetEnvelope(y, loHz = 0, hiHz = SR / 2) {
  const nb = ONSET_FFT / 2 + 1;
  const k0 = Math.floor(loHz * ONSET_FFT / SR), k1 = Math.min(nb - 1, Math.ceil(hiHz * ONSET_FFT / SR));
  let prev = new Float32Array(nb);
  const env = [];
  stft(y, ONSET_FFT, ONSET_HOP, (f, mag) => {
    let flux = 0;
    for (let k = k0; k <= k1; k++) {
      const v = Math.log1p(100 * mag[k]);
      const d = v - prev[k];
      if (d > 0) flux += d;
      prev[k] = v;
    }
    env.push(f === 0 ? 0 : flux);
  });
  // remove slow trend, keep positive part
  const out = new Float32Array(env.length), w = 16;
  for (let i = 0; i < env.length; i++) {
    let s = 0, n = 0;
    for (let j = Math.max(0, i - w); j <= Math.min(env.length - 1, i + w); j++) { s += env[j]; n++; }
    out[i] = Math.max(0, env[i] - s / n);
  }
  const sorted = Array.from(out).sort((a, b) => a - b);
  // scale so that clear onsets are about 1 (most frames are near 0, so use a high percentile)
  const p99 = sorted[Math.floor(0.99 * (sorted.length - 1))] || 1;
  for (let i = 0; i < out.length; i++) out[i] /= p99;
  return out;
}
const frameTime = i => i * ONSET_HOP / SR;

// Strum onsets: spectral flux of the *harmonic* part only. A median filter along time keeps
// sustained tones (guitar chords), a median filter along frequency keeps clicks (kick, snare,
// hi-hat); a soft mask keeps what is more tonal than percussive. Cheap HPSS, no neural network.
function median(arr) { const a = Array.from(arr).sort((x, y) => x - y); return a[a.length >> 1]; }
function harmonicOnsetEnvelope(y, loHz = 150, hiHz = 4000, kt = 5, kf = 17) {
  const k0 = Math.floor(loHz * ONSET_FFT / SR), k1 = Math.ceil(hiHz * ONSET_FFT / SR), nb = k1 - k0 + 1;
  const spec = [];
  stft(y, ONSET_FFT, ONSET_HOP, (f, mag) => { spec.push(Float32Array.from(mag.subarray(k0, k1 + 1))); });
  const n = spec.length, ht = kt >> 1, hf = kf >> 1, win = new Float32Array(Math.max(kt, kf));
  const env = new Float32Array(n);
  let prev = new Float32Array(nb);
  for (let t = 0; t < n; t++) {
    const cur = new Float32Array(nb);
    for (let k = 0; k < nb; k++) {
      let m = 0;
      for (let d = -ht; d <= ht; d++) win[m++] = spec[Math.min(n - 1, Math.max(0, t + d))][k];
      const H = median(win.subarray(0, m));
      m = 0;
      for (let d = -hf; d <= hf; d++) win[m++] = spec[t][Math.min(nb - 1, Math.max(0, k + d))];
      const P = median(win.subarray(0, m));
      const mask = H * H / (H * H + P * P + 1e-12);
      cur[k] = Math.log1p(100 * spec[t][k] * mask);
    }
    let flux = 0;
    if (t > 0) for (let k = 0; k < nb; k++) { const d = cur[k] - prev[k]; if (d > 0) flux += d; }
    env[t] = flux; prev = cur;
  }
  const sorted = Array.from(env).sort((a, b) => a - b);
  const p99 = sorted[Math.floor(0.99 * (n - 1))] || 1;
  for (let i = 0; i < n; i++) env[i] /= p99;
  return env;
}

// ---------- tempo ----------
function estimateTempo(env) {
  const fps = SR / ONSET_HOP;
  let best = 0, bestLag = Math.round(fps * 60 / 110);
  for (let bpm = 55; bpm <= 200; bpm += 0.5) {
    const lag = fps * 60 / bpm;
    const L = Math.floor(lag), frac = lag - L;
    let ac = 0;
    for (let i = L + 1; i < env.length; i++) ac += env[i] * ((1 - frac) * env[i - L] + frac * env[i - L - 1]);
    ac /= (env.length - L);
    // log-normal prior around 110 BPM, like librosa
    const prior = Math.exp(-0.5 * Math.pow(Math.log2(bpm / 110) / 0.9, 2));
    const score = ac * prior;
    if (score > best) { best = score; bestLag = lag; }
  }
  return 60 * fps / bestLag;
}

// ---------- beats: dynamic programming ----------
function trackBeats(env, bpm, tightness = 100) {
  const fps = SR / ONSET_HOP, period = fps * 60 / bpm, n = env.length;
  const score = new Float32Array(n), back = new Int32Array(n).fill(-1);
  for (let t = 0; t < n; t++) {
    let best = -Infinity, arg = -1;
    const lo = Math.max(0, Math.round(t - 2 * period)), hi = Math.round(t - period / 2);
    for (let p = lo; p <= hi; p++) {
      const pen = -tightness * Math.pow(Math.log((t - p) / period), 2);
      const v = score[p] + pen;
      if (v > best) { best = v; arg = p; }
    }
    score[t] = env[t] + (arg >= 0 ? best : 0);
    back[t] = arg;
  }
  // start from the best-scoring frame in the last period
  let t = n - 1, bestEnd = -Infinity;
  for (let i = Math.max(0, n - Math.round(period)); i < n; i++) if (score[i] > bestEnd) { bestEnd = score[i]; t = i; }
  const beats = [];
  while (t >= 0) { beats.push(t); t = back[t]; }
  beats.reverse();
  // trim weak beats at the edges (silence)
  const strong = beats.filter(b => env[b] > 0.05);
  if (!strong.length) return beats.map(frameTime);
  const first = beats.indexOf(strong[0]), last = beats.lastIndexOf(strong[strong.length - 1]);
  return beats.slice(first, last + 1).map(frameTime);
}

// ---------- chroma ----------
const CHROMA_FFT = 4096, CHROMA_HOP = 1024;
function chromagram(y) {
  const nb = CHROMA_FFT / 2 + 1, map = new Int8Array(nb).fill(-1), wt = new Float32Array(nb);
  for (let k = 1; k < nb; k++) {
    const f = k * SR / CHROMA_FFT;
    if (f < 65 || f > 2100) continue;
    const midi = 69 + 12 * Math.log2(f / 440);
    const pc = ((Math.round(midi) % 12) + 12) % 12;
    map[k] = pc;
    wt[k] = 1 - Math.min(1, Math.abs(midi - Math.round(midi)) * 1.6); // favour bins close to a semitone
  }
  const frames = [];
  stft(y, CHROMA_FFT, CHROMA_HOP, (f, mag) => {
    const c = new Float32Array(12);
    for (let k = 1; k < nb; k++) if (map[k] >= 0) c[map[k]] += wt[k] * Math.log1p(10 * mag[k]);
    frames.push(c);
  });
  return frames;
}
const chromaTime = i => (i * CHROMA_HOP + CHROMA_FFT / 2) / SR;

function beatChroma(frames, times) {
  // average chroma between consecutive beat times
  const out = [];
  for (let b = 0; b < times.length - 1; b++) {
    const c = new Float32Array(12); let n = 0;
    const len = times[b + 1] - times[b];
    for (let i = 0; i < frames.length; i++) {
      const t = chromaTime(i);
      if (t >= times[b] && t < times[b + 1]) {
        // later frames of the beat count more: the previous chord's ring dies away by then
        const w = 0.5 + (t - times[b]) / len;
        for (let k = 0; k < 12; k++) c[k] += w * frames[i][k]; n += w;
      }
    }
    if (n) for (let k = 0; k < 12; k++) c[k] /= n;
    out.push(c);
  }
  return out;
}

// ---------- chord recognition ----------
const PCN = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const QUALITIES = [
  {q: "maj", iv: [0, 4, 7], penalty: 0},
  {q: "min", iv: [0, 3, 7], penalty: 0},
  {q: "7", iv: [0, 4, 7, 10], penalty: 0.04},
  {q: "min7", iv: [0, 3, 7, 10], penalty: 0.04},
  {q: "maj7", iv: [0, 4, 7, 11], penalty: 0.05},
  {q: "sus4", iv: [0, 5, 7], penalty: 0.06},
  {q: "sus2", iv: [0, 2, 7], penalty: 0.07},
  {q: "dim", iv: [0, 3, 6], penalty: 0.08},
];
const TEMPLATES = [];
for (let r = 0; r < 12; r++) for (const Q of QUALITIES) {
  const v = new Float32Array(12);
  Q.iv.forEach((d, i) => v[(r + d) % 12] = i === 0 ? 1.15 : 1);   // root a little stronger
  const norm = Math.hypot(...v);
  for (let k = 0; k < 12; k++) v[k] /= norm;
  TEMPLATES.push({label: `${PCN[r]}:${Q.q}`, v, penalty: Q.penalty});
}

function recogniseChords(bchroma, times) {
  const nS = TEMPLATES.length + 1; // + no chord
  const obs = bchroma.map(c => {
    const mean = c.reduce((a, b) => a + b, 0) / 12;
    const x = Array.from(c, v => Math.max(0, v - mean * 0.5));
    const norm = Math.hypot(...x);
    const energy = c.reduce((a, b) => a + b, 0);
    const scores = TEMPLATES.map(T => norm ? T.v.reduce((s, w, k) => s + w * x[k], 0) / norm - T.penalty : 0);
    scores.push(energy < 0.5 ? 1 : 0.35); // "N" wins in silence
    return scores;
  });
  // Viterbi: staying on a chord is cheap, changing costs a bit
  const change = 0.08;
  let prev = obs[0].slice();
  const back = [];
  for (let t = 1; t < obs.length; t++) {
    let bi = 0; for (let s = 1; s < nS; s++) if (prev[s] > prev[bi]) bi = s;
    const cur = new Array(nS), bk = new Int16Array(nS);
    for (let s = 0; s < nS; s++) {
      const stay = prev[s], move = prev[bi] - change;
      if (stay >= move) { cur[s] = stay + obs[t][s]; bk[s] = s; } else { cur[s] = move + obs[t][s]; bk[s] = bi; }
    }
    back.push(bk); prev = cur;
  }
  let s = 0; for (let k = 1; k < nS; k++) if (prev[k] > prev[s]) s = k;
  const path = [s];
  for (let t = back.length - 1; t >= 0; t--) { s = back[t][s]; path.push(s); }
  path.reverse();
  const out = [];
  path.forEach((st, i) => {
    const label = st === TEMPLATES.length ? "N" : TEMPLATES[st].label;
    if (out.length && out[out.length - 1].label === label) out[out.length - 1].end = times[i + 1];
    else out.push({start: times[i], end: times[i + 1], label});
  });
  return out.map(c => ({start: +c.start.toFixed(3), end: +c.end.toFixed(3), label: c.label}));
}

// ---------- meter and downbeats ----------
function downbeatsFor(beats, env, chords) {
  const strength = beats.map(b => { const i = Math.round(b * SR / ONSET_HOP); let m = 0; for (let j = i - 2; j <= i + 2; j++) m = Math.max(m, env[j] || 0); return m; });
  const changes = new Set(chords.map(c => c.start.toFixed(2)));
  const isChange = beats.map(b => changes.has(b.toFixed(2)) ? 1 : 0);
  let best = {score: -Infinity, m: 4, phase: 0};
  for (const m of [4, 3]) for (let ph = 0; ph < m; ph++) {
    let sOn = 0, nOn = 0, sOff = 0, nOff = 0, ch = 0, nCh = 0;
    for (let i = 0; i < beats.length; i++) {
      if ((i - ph) % m === 0) { sOn += strength[i]; nOn++; ch += isChange[i]; nCh++; } else { sOff += strength[i]; nOff++; }
    }
    const score = (nCh ? 2 * ch / nCh : 0) + 0.5 * ((nOn ? sOn / nOn : 0) - (nOff ? sOff / nOff : 0)) + (m === 4 ? 0.15 : 0);
    if (score > best.score) best = {score, m, phase: ph};
  }
  return {beatsPerBar: best.m, downbeats: beats.filter((_, i) => i >= best.phase && (i - best.phase) % best.m === 0)};
}

// ---------- strum pattern (port of rhythm.py) ----------
const VOCAB_8 = {
  4: {"Pop / folk": [1,0,1,1,0,1,1,1], "Straight eighths": [1,1,1,1,1,1,1,1], "Quarter notes": [1,0,1,0,1,0,1,0],
      "Ballad": [1,0,0,0,1,0,1,1], "Rock": [1,0,1,1,1,0,1,1], "Rumba (3-3-2)": [1,0,0,1,0,0,1,0],
      "Rumba full": [1,0,1,1,0,1,1,0], "Reggae offbeat": [0,1,0,1,0,1,0,1], "Half notes": [1,0,0,0,1,0,0,0]},
  3: {"Waltz": [1,0,1,0,1,0], "Waltz with ups": [1,0,1,1,1,1], "Eighths": [1,1,1,1,1,1]},
  2: {"Two-beat": [1,0,1,1], "Eighths": [1,1,1,1]},
};
function gridStrengths(env, beats, downbeats, bpb, spb) {
  const bars = [];
  const starts = downbeats.map(d => beats.findIndex(b => Math.abs(b - d) < 1e-3)).filter(i => i >= 0);
  const fps = SR / ONSET_HOP;
  for (const b0 of starts) {
    const b1 = b0 + bpb;
    if (b1 >= beats.length) break;
    const slots = [];
    for (let i = b0; i < b1; i++) { const step = (beats[i + 1] - beats[i]) / spb; for (let k = 0; k < spb; k++) slots.push(beats[i] + k * step); }
    const half = (beats[b0 + 1] - beats[b0]) / spb / 2;
    // look a little around each slot: strums are rarely exactly on the grid
    const st = slots.map(t => { let m = 0; for (let j = Math.floor((t - 0.45 * half) * fps); j <= (t + 0.45 * half) * fps; j++) m = Math.max(m, env[j] || 0); return Math.min(1.5, m); });
    bars.push({start: beats[b0], end: beats[b1], s: st});
  }
  return bars;
}
// The song's strumming pattern: average where the strums land inside a bar over the whole song.
// Averaging over dozens of bars cancels out vocals, fills and noise, so the strokes the guitarist
// repeats stand out. Grid: sixteenths when the in-between sixteenths are really played, else eighths.
// Strokes follow the guitarist's constant arm motion: down on the beat and the "and", up in between.
const NAMED = {
  4: {"Pop / folk": "D-DU-UDU", "Straight eighths": "DUDUDUDU", "Quarter notes": "D-D-D-D-", "Ballad": "D---D-DU",
      "Rock": "D-DUD-DU", "Rumba (3-3-2)": "D--U--D-", "Rumba full": "D-DU-UD-", "Reggae offbeat": "-U-U-U-U",
      "Half notes": "D---D---", "Folk shuffle": "D-DU-U-U"},
  3: {"Waltz": "D-D-D-", "Waltz with ups": "D-DUDU", "Eighths": "DUDUDU"},
  2: {"Two-beat": "D-DU", "Eighths": "DUDU"},
};
function detectRhythm(env, beats, downbeats, bpb) {
  const spb16 = 4;
  const bars = gridStrengths(env, beats, downbeats, bpb, spb16);
  if (bars.length < 2) return null;
  const n = bpb * spb16;
  // each bar relative to its own loudest strum, then the median over bars for every slot
  const rel = bars.map(b => { const m = Math.max(...b.s) || 1; return b.s.map(v => v / m); });
  const prof = [];
  for (let k = 0; k < n; k++) { const col = rel.map(r => r[k]).sort((a, b) => a - b); prof.push(col[col.length >> 1]); }
  const pm = Math.max(...prof) || 1, p = prof.map(v => v / pm);
  // are the in-between sixteenths played?  (e and a of each beat)
  const odd = p.filter((_, k) => k % 2 === 1), even = p.filter((_, k) => k % 2 === 0);
  const avg = a => a.reduce((x, y) => x + y, 0) / a.length;
  const flat = Math.max(...p) - Math.min(...p) < 0.3;
  const use16 = !flat && avg(odd) > 0.8 * avg(even) && Math.max(...odd) > 0.7;
  const spb = use16 ? 4 : 2, step = use16 ? 1 : 2;
  const slots = []; for (let k = 0; k < n; k += step) slots.push(p[k]);
  // hits: clearly louder than the quietest slots (up-strokes are naturally softer than downs, so the bar is low)
  const sorted = slots.slice().sort((a, b) => a - b);
  const quiet = (sorted[0] + sorted[1]) / 2, top = sorted[sorted.length - 1];
  let pattern, estimated = false;
  if (top - quiet >= 0.3) {
    const thr = quiet + 0.3 * (top - quiet);
    pattern = slots.map((v, k) => (k === 0 || v >= thr) ? (k % 2 === 0 ? "D" : "U") : "-");
  } else {
    // no clear pattern (busy mix, many instruments): pick the common pattern that fits the accents best
    estimated = true;
    const s8 = []; for (let k = 0; k < n; k += 2) s8.push(p[k]);
    const m8 = avg(s8);
    let best = null, bestScore = -Infinity;
    for (const [nm, pat] of Object.entries(NAMED[bpb] || NAMED[4])) {
      if (pat.length !== s8.length) continue;
      let sc = 0; for (let k = 0; k < pat.length; k++) sc += (pat[k] !== "-" ? 1 : -1) * (s8[k] - m8);
      if (sc > bestScore) { bestScore = sc; best = pat; }
    }
    pattern = [...(best || "D-DU-UDU")];
  }
  const str = pattern.join("");
  const name = Object.entries(NAMED[bpb] || {}).find(([, v]) => v === str);
  const spbOut = pattern.length / bpb;
  const main = {pattern, name: (name ? name[0] : "This song's pattern") + (estimated ? " (estimated)" : ""), share: 1, estimated,
                profile: slots.map(v => +v.toFixed(2))};
  return {slots_per_beat: spbOut, main, bars: bars.map(b => ({start: +b.start.toFixed(3), end: +b.end.toFixed(3), pattern, name: main.name}))};
}

// ---------- everything ----------
function analyse(y, progress = () => {}, chordModel = null, beatModel = null, y44 = null) {
  progress("beats");
  // 1. time signature, tempo and beats: the trained beat/downbeat network when available
  let beats, tracked = null;
  if (beatModel && y44 && typeof Beats !== "undefined") {
    tracked = Beats.analyse(beatModel, y44, f => progress("beats", f));
    if (tracked.beats.length < 8) tracked = null;
  }
  const env = onsetEnvelope(y);
  if (tracked) beats = tracked.beats.map(b => +b.toFixed(3));
  else { beats = trackBeats(env, estimateTempo(env)).map(b => +b.toFixed(3)); }
  progress("chords");
  let raw, engine;
  if (chordModel && typeof BTC !== "undefined") {
    // the BTC neural chord model (much more accurate); the template matcher below is the fallback
    raw = BTC.chords(chordModel, y, f => progress("chords", f));
    engine = "btc";
  } else {
    const frames = chromagram(y);
    const times = beats.length > 1 ? beats : [0, y.length / SR];
    raw = recogniseChords(beatChroma(frames, times), times);
    engine = "templates";
  }
  progress("rhythm");
  // Downbeats: chords tend to change on beat 1, and the kick drum (low band) tends to hit 1 and 3,
  // while the snare (2 and 4) would mislead a full-band measure.
  const {beatsPerBar, downbeats} = tracked
    ? {beatsPerBar: tracked.beatsPerBar, downbeats: tracked.downbeats.map(b => +b.toFixed(3))}
    : downbeatsFor(beats, onsetEnvelope(y, 0, 150), raw);
  // strums: onsets in the mid range where guitars live, less kick drum and cymbals
  const guitarEnv = harmonicOnsetEnvelope(y);
  const rhythm = detectRhythm(guitarEnv, beats, downbeats, beatsPerBar);
  return {beats, downbeats, beats_per_bar: beatsPerBar, raw_chords: raw, rhythm, engine, beat_engine: tracked ? "madmom-rnn" : "dsp", duration: +(y.length / SR).toFixed(3)};
}

// Worker entry point (also importable for tests).
if (typeof self !== "undefined" && typeof window === "undefined") {
  let model = null, beatModel = null;
  const V = self.location.search || "";
  async function loadModel(url) {
    if (model) return model;
    try {
      if (typeof BTC === "undefined") importScripts("btc.js" + V);
      const r = await fetch(url);
      if (!r.ok) throw new Error("HTTP " + r.status);
      model = BTC.parseWeights(await r.arrayBuffer());
    } catch (err) { self.postMessage({type: "warn", message: "chord model unavailable, using the simple matcher: " + err}); }
    return model;
  }
  async function loadBeatModel() {
    if (beatModel) return beatModel;
    try {
      if (typeof Beats === "undefined") importScripts("beats.js" + V);
      const r = await fetch("models/beats-4.bin" + V);
      if (!r.ok) throw new Error("HTTP " + r.status);
      beatModel = Beats.parse(await r.arrayBuffer());
    } catch (err) { self.postMessage({type: "warn", message: "beat model unavailable, using the simple tracker: " + err}); }
    return beatModel;
  }
  self.onmessage = async e => {
    try {
      self.postMessage({type: "progress", step: "model"});
      const m = await loadModel(e.data.model || "models/btc-large.bin" + V), bm = await loadBeatModel();
      const result = analyse(e.data.pcm, (step, f) => self.postMessage({type: "progress", step, f}), m, bm, e.data.pcm44);
      self.postMessage({type: "done", result});
    } catch (err) {
      self.postMessage({type: "error", message: String(err && err.stack || err)});
    }
  };
}
if (typeof module !== "undefined") module.exports = {analyse, ENGINE: "btc", estimateTempo, onsetEnvelope, harmonicOnsetEnvelope, trackBeats, recogniseChords, SR};
