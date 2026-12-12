// On-device beat, downbeat, tempo and time-signature tracking: a plain-JavaScript port of
// madmom's joint beat/downbeat model (Böck, Krebs & Widmer, ISMIR 2016) and its bar-pointer HMM
// (Krebs, Böck & Widmer, ISMIR 2015). Weights: github.com/CPJKU/madmom_models, CC BY-NC-SA 4.0.
//   1. spectrogram features at 100 frames/s (three resolutions, log-spaced bands, positive differences)
//   2. bidirectional LSTM networks -> per-frame beat and downbeat probabilities
//   3. a hidden Markov model over bar position and tempo, run for 3/4 and 4/4; the better one wins
(function (root) {
  "use strict";
  const SR = 44100, HOP = 441, FPS = 100;
  const FRAMES = [1024, 2048, 4096], DIFF_FRAMES = [1, 1, 2];

  function makeFFT(n) {
    const levels = Math.log2(n) | 0, rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) { let r = 0, x = i; for (let b = 0; b < levels; b++) { r = (r << 1) | (x & 1); x >>= 1; } rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
    return (re, im) => {
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let s = 0; s < n; s += size) for (let k = 0, w = 0; k < half; k++, w += step) {
          const a = s + k, b = a + half, c = cos[w], d = -sin[w];
          const tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
      }
    };
  }

  // ---------- weights ----------
  function parse(buf) {
    const dv = new DataView(buf), hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
    const raw = new Uint16Array(buf.slice(4 + hl)), lut = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      lut[h] = e === 0 ? s * f * Math.pow(2, -24) : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
    }
    const T = {};
    for (const t of head.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1), a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = lut[raw[t.offset + i]];
      T[t.name] = {data: a, shape: t.shape};
    }
    return {models: head.models, filterbanks: head.filterbanks, T};
  }

  // ---------- features (as madmom's RNNDownBeatProcessor) ----------
  function features(y, fb) {
    const n = Math.ceil(y.length / HOP), parts = [];
    let dim = 0;
    FRAMES.forEach((N, s) => {
      const bands = fb[s].bands, nb = bands.length, fft = makeFFT(N), win = new Float64Array(N);
      for (let i = 0; i < N; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / (N - 1));
      const spec = new Float32Array(n * nb), re = new Float64Array(N), im = new Float64Array(N), mag = new Float64Array(N / 2);
      for (let f = 0; f < n; f++) {
        const start = f * HOP - (N >> 1);
        for (let i = 0; i < N; i++) { const j = start + i; re[i] = (j >= 0 && j < y.length ? y[j] : 0) * win[i]; im[i] = 0; }
        fft(re, im);
        for (let k = 0; k < N / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
        for (let b = 0; b < nb; b++) {
          const [k0, w] = bands[b]; let v = 0;
          for (let j = 0; j < w.length; j++) v += mag[k0 + j] * w[j];
          spec[f * nb + b] = Math.log10(1 + v);
        }
      }
      parts.push({spec, nb, df: DIFF_FRAMES[s]}); dim += 2 * nb;
    });
    const X = new Float32Array(n * dim);
    for (let f = 0; f < n; f++) {
      let o = f * dim;
      for (const {spec, nb, df} of parts) {
        for (let b = 0; b < nb; b++) X[o + b] = spec[f * nb + b];
        for (let b = 0; b < nb; b++) X[o + nb + b] = f >= df ? Math.max(0, spec[f * nb + b] - spec[(f - df) * nb + b]) : 0;
        o += 2 * nb;
      }
    }
    return {X, n, dim};
  }

  // ---------- networks ----------
  const sig = x => 1 / (1 + Math.exp(-x));
  function lstm(X, n, din, P, reverse) {
    const H = 25, G4 = 4 * H, out = new Float32Array(n * H);
    // stack the four gates' input weights so the input part is one tight matrix product for all frames
    const names = ["input_gate.", "forget_gate.", "cell.", "output_gate."];
    const W = new Float32Array(G4 * din), R = new Float32Array(G4 * H), B = new Float32Array(G4);
    names.forEach((g, q) => { W.set(P[g + "W"].data, q * H * din); R.set(P[g + "R"].data, q * H * H); B.set(P[g + "b"].data, q * H); });
    const pI = P["input_gate.p"].data, pF = P["forget_gate.p"].data, pO = P["output_gate.p"].data;
    const Z = new Float32Array(n * G4);
    for (let t = 0; t < n; t++) {
      const xo = t * din, zo = t * G4;
      for (let r = 0; r < G4; r++) {
        let acc = B[r]; const wo = r * din;
        for (let i = 0; i < din; i++) acc += W[wo + i] * X[xo + i];
        Z[zo + r] = acc;
      }
    }
    const prev = new Float32Array(H), state = new Float32Array(H), z = new Float32Array(G4);
    for (let s = 0; s < n; s++) {
      const t = reverse ? n - 1 - s : s, zo = t * G4;
      for (let r = 0; r < G4; r++) { let acc = Z[zo + r]; const ro = r * H; for (let i = 0; i < H; i++) acc += R[ro + i] * prev[i]; z[r] = acc; }
      for (let h = 0; h < H; h++) {
        const ig = sig(z[h] + state[h] * pI[h]), fg = sig(z[H + h] + state[h] * pF[h]), cc = Math.tanh(z[2 * H + h]);
        state[h] = cc * ig + state[h] * fg;
      }
      for (let h = 0; h < H; h++) {
        const og = sig(z[3 * H + h] + state[h] * pO[h]);
        out[t * H + h] = Math.tanh(state[h]) * og;
      }
      for (let h = 0; h < H; h++) prev[h] = out[t * H + h];
    }
    return out;
  }
  function network(W, m, X, n, dim) {
    let x = X, din = dim;
    for (let l = 0; l < 3; l++) {
      const P = {}; for (const k of Object.keys(W.T)) if (k.startsWith(`m${m}.l${l}.f.`)) P[k.slice(`m${m}.l${l}.f.`.length)] = W.T[k];
      const Q = {}; for (const k of Object.keys(W.T)) if (k.startsWith(`m${m}.l${l}.b.`)) Q[k.slice(`m${m}.l${l}.b.`.length)] = W.T[k];
      const f = lstm(x, n, din, P, false), b = lstm(x, n, din, Q, true), y = new Float32Array(n * 50);
      for (let t = 0; t < n; t++) { y.set(f.subarray(t * 25, t * 25 + 25), t * 50); y.set(b.subarray(t * 25, t * 25 + 25), t * 50 + 25); }
      x = y; din = 50;
    }
    const Wo = W.T[`m${m}.out.W`].data, bo = W.T[`m${m}.out.b`].data, act = new Float32Array(n * 2);
    for (let t = 0; t < n; t++) {
      const z = [0, 1, 2].map(c => { let s = bo[c]; for (let i = 0; i < 50; i++) s += Wo[c * 50 + i] * x[t * 50 + i]; return s; });
      const mx = Math.max(...z), e = z.map(v => Math.exp(v - mx)), sum = e[0] + e[1] + e[2];
      act[t * 2] = e[1] / sum; act[t * 2 + 1] = e[2] / sum;       // beat, downbeat
    }
    return act;
  }
  function activations(W, y44, onProgress) {
    const {X, n, dim} = features(y44, W.filterbanks), act = new Float32Array(n * 2);
    W.models.forEach((m, i) => {
      const a = network(W, m, X, n, dim);
      for (let k = 0; k < a.length; k++) act[k] += a[k] / W.models.length;
      if (onProgress) onProgress((i + 1) / W.models.length);
    });
    return {act, n};
  }

  // ---------- bar-pointer HMM (madmom DBNDownBeatTrackingProcessor defaults) ----------
  function intervalsFor(minI, maxI, num) {
    let ints = [];
    for (let k = Math.round(minI); k <= Math.round(maxI); k++) ints.push(k);
    if (num < ints.length) {
      let nl = num; ints = [];
      while (ints.length < num) {
        const set = new Set();
        for (let i = 0; i < nl; i++) set.add(Math.round(Math.pow(2, Math.log2(minI) + (Math.log2(maxI) - Math.log2(minI)) * i / (nl - 1))));
        ints = [...set].sort((a, b) => a - b); nl++;
      }
    }
    return ints;
  }
  function viterbi(act, n, beatsPerBar, opt) {
    const ints = intervalsFor(60 * FPS / opt.maxBpm, 60 * FPS / opt.minBpm, opt.numTempi), NI = ints.length;
    const perBeat = ints.reduce((a, b) => a + b, 0), S = perBeat * beatsPerBar;
    const pos = new Float32Array(S), ptr = new Uint8Array(S), intOf = new Int32Array(S), first = [], last = [];
    let s = 0;
    for (let b = 0; b < beatsPerBar; b++) {
      const fb = [], lb = [];
      ints.forEach((I, j) => { fb.push(s); for (let k = 0; k < I; k++, s++) { pos[s] = b + k / I; intOf[s] = j; } lb.push(s - 1); });
      first.push(fb); last.push(lb);
    }
    const border = 1 / opt.obsLambda;
    for (let i = 0; i < S; i++) ptr[i] = pos[i] < border ? 2 : (pos[i] % 1 < border ? 1 : 0);
    // tempo change probabilities between beats
    const trans = [];
    for (let a = 0; a < NI; a++) {
      const row = ints.map(I => Math.exp(-opt.transLambda * Math.abs(I / ints[a] - 1)));
      const sum = row.reduce((x, y) => x + (y > 2.220446049250313e-16 ? y : 0), 0);
      trans.push(row.map(v => v > 2.220446049250313e-16 ? Math.log(v / sum) : -Infinity));
    }
    const obs = new Float32Array(n * 3);
    for (let t = 0; t < n; t++) {
      const b = act[t * 2], d = act[t * 2 + 1];
      obs[t * 3] = Math.log((1 - b - d) / (opt.obsLambda - 1)); obs[t * 3 + 1] = Math.log(b); obs[t * 3 + 2] = Math.log(d);
    }
    let v = new Float64Array(S).fill(-Math.log(S)), nv = new Float64Array(S);
    // inside a beat the only predecessor is the previous state, so only the first state of each
    // beat needs a stored back-pointer (keeps memory small on phones)
    const NF = beatsPerBar * NI, back = new Int32Array(n * NF), firstIdx = new Int32Array(S).fill(-1);
    first.forEach((fb, b) => fb.forEach((i, j) => firstIdx[i] = b * NI + j));
    for (let i = 0; i < S; i++) v[i] += obs[ptr[i]];
    for (let t = 1; t < n; t++) {
      const bo = t * NF, ob = t * 3;
      for (let i = 1; i < S; i++) nv[i] = v[i - 1];
      for (let b = 0; b < beatsPerBar; b++) {
        const from = last[(b - 1 + beatsPerBar) % beatsPerBar], to = first[b];
        for (let j = 0; j < NI; j++) {
          let best = -Infinity, arg = 0;
          for (let a = 0; a < NI; a++) { const c = v[from[a]] + trans[a][j]; if (c > best) { best = c; arg = from[a]; } }
          nv[to[j]] = best; back[bo + b * NI + j] = arg;
        }
      }
      for (let i = 0; i < S; i++) nv[i] += obs[ob + ptr[i]];
      const tmp = v; v = nv; nv = tmp;
    }
    let end = 0; for (let i = 1; i < S; i++) if (v[i] > v[end]) end = i;
    const path = new Int32Array(n); path[n - 1] = end;
    for (let t = n - 1; t > 0; t--) { const i = path[t]; path[t - 1] = firstIdx[i] >= 0 ? back[t * NF + firstIdx[i]] : i - 1; }
    return {logp: v[end], path, pos, ptr};
  }

  function track(act, n, opt) {
    opt = Object.assign({minBpm: 55, maxBpm: 215, numTempi: 60, transLambda: 100, obsLambda: 16, threshold: 0.05, meters: [3, 4]}, opt || {});
    // keep the part between the first and last frame with any activation above the threshold
    let firstF = 0, lastF = n;
    { let a = -1, z = -1; for (let t = 0; t < n; t++) if (act[t * 2] >= opt.threshold || act[t * 2 + 1] >= opt.threshold) { if (a < 0) a = t; z = t; }
      if (a < 0) return {beats: [], downbeats: [], beatsPerBar: 4, bpm: 0}; firstF = a; lastF = z + 1; }
    const m = lastF - firstF, sub = act.subarray(firstF * 2, lastF * 2);
    let best = null;
    for (const bpb of opt.meters) { const r = viterbi(sub, m, bpb, opt); if (!best || r.logp > best.logp) best = Object.assign(r, {bpb}); }
    // beats: inside each beat range of the path, the frame with the highest activation
    const beats = [], numbers = [];
    for (let t = 0; t < m;) {
      if (best.ptr[best.path[t]] >= 1) {
        let u = t; while (u < m && best.ptr[best.path[u]] >= 1) u++;
        let pk = t, pv = -1;
        for (let k = t; k < u; k++) for (let c = 0; c < 2; c++) if (sub[k * 2 + c] > pv) { pv = sub[k * 2 + c]; pk = k; }
        beats.push((pk + firstF) / FPS); numbers.push(Math.floor(best.pos[best.path[pk]]) + 1);
        t = u;
      } else t++;
    }
    const ibis = beats.slice(1).map((b, i) => b - beats[i]).sort((a, b) => a - b);
    const bpm = ibis.length ? 60 / ibis[ibis.length >> 1] : 0;
    return {beats, numbers, downbeats: beats.filter((_, i) => numbers[i] === 1), beatsPerBar: best.bpb, bpm, logp: best.logp};
  }

  const Beats = {SR, FPS, parse, features, activations, track, trackOneOctave,
    analyse(W, y44, onProgress) { const {act, n} = activations(W, y44, onProgress); return Object.assign(trackOneOctave(act, n), {act}); }};

  // The free tracker may switch tempo octave mid-song (e.g. 79 -> 158 BPM). Re-run the HMM in a
  // narrow tempo band around half, same and double the free tempo and keep the most likely band,
  // so the whole song uses one tempo octave.
  function trackOneOctave(act, n) {
    const free = track(act, n);
    if (!free.bpm) return free;
    let best = null;
    for (const T of [free.bpm / 2, free.bpm, free.bpm * 2]) {
      if (T < 40 || T > 260) continue;
      const r = track(act, n, {minBpm: T / 1.25, maxBpm: T * 1.25, numTempi: 30});
      if (r.beats.length && (!best || r.logp > best.logp)) best = r;
    }
    return best || free;
  }
  if (typeof module !== "undefined") module.exports = Beats; else root.Beats = Beats;
})(typeof self !== "undefined" ? self : this);
