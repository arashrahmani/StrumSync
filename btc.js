// On-device chord recognition with the BTC model (Park et al., ISMIR 2019, MIT licence,
// github.com/jayg996/BTC-ISMIR19), written in plain JavaScript so it runs in any browser,
// phone or PC, with no server and no extra runtime.
//   features: constant-Q transform, 144 bins, 24 per octave from C1, hop 2048 at 22050 Hz (as librosa.cqt)
//   model:    8 bi-directional self-attention layers, 128 wide, 108-frame windows (~10 s)
(function (root) {
  "use strict";
  const SR = 22050, HOP = 2048, NBINS = 144, BPO = 24, FMIN = 32.70319566257483, T = 108, D = 128, HEADS = 4;
  const ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const QUALS = ["min", "maj", "dim", "aug", "min6", "maj6", "min7", "minmaj7", "maj7", "7", "dim7", "hdim7", "sus2", "sus4"];

  function label(i, classes) {
    if (classes === 25) return i === 24 ? "N" : ROOTS[i >> 1] + (i % 2 ? ":min" : "");
    if (i === 169) return "N";
    if (i === 168) return "X";
    const q = i % 14;
    return ROOTS[Math.floor(i / 14)] + (q === 1 ? "" : ":" + QUALS[q]);
  }

  // ---------- FFT (radix-2, in place) ----------
  function makeFFT(n) {
    const levels = Math.log2(n) | 0, rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) { let r = 0, x = i; for (let b = 0; b < levels; b++) { r = (r << 1) | (x & 1); x >>= 1; } rev[i] = r; }
    const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos(2 * Math.PI * i / n); sin[i] = Math.sin(2 * Math.PI * i / n); }
    return function fft(re, im) {          // forward transform, e^{-i...}
      for (let i = 0; i < n; i++) { const j = rev[i]; if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
      for (let size = 2; size <= n; size <<= 1) {
        const half = size >> 1, step = n / size;
        for (let s = 0; s < n; s += size) {
          for (let k = 0, w = 0; k < half; k++, w += step) {
            const a = s + k, b = a + half, c = cos[w], d = -sin[w];
            const tr = re[b] * c - im[b] * d, ti = re[b] * d + im[b] * c;
            re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
          }
        }
      }
    };
  }

  // ---------- constant-Q transform ----------
  let CQK = null;
  function cqtKernels(tuning) {
    tuning = Math.round((tuning || 0) * 100) / 100;
    if (CQK && CQK.tuning === tuning) return CQK;
    const fmin = FMIN * Math.pow(2, tuning / 12);
    const Q = 1 / (Math.pow(2, 1 / BPO) - 1), freqs = [], lens = [];
    for (let k = 0; k < NBINS; k++) { freqs.push(fmin * Math.pow(2, k / BPO)); lens.push(Math.ceil(Q * SR / freqs[k])); }
    const N = 1 << Math.ceil(Math.log2(Math.max(...lens))), fft = makeFFT(N);
    const bins = [];
    for (let k = 0; k < NBINS; k++) {
      const L = lens[k], re = new Float64Array(N), im = new Float64Array(N), start = (N >> 1) - (L >> 1);
      let sum = 0;
      for (let j = 0; j < L; j++) sum += 0.5 - 0.5 * Math.cos(2 * Math.PI * j / (L - 1));
      for (let j = 0; j < L; j++) {
        const w = (0.5 - 0.5 * Math.cos(2 * Math.PI * j / (L - 1))) / sum, ph = 2 * Math.PI * freqs[k] * (j - (L - 1) / 2) / SR;
        re[start + j] = w * Math.cos(ph); im[start + j] = w * Math.sin(ph);
      }
      fft(re, im);
      let mx = 0; for (let i = 0; i < N; i++) mx = Math.max(mx, re[i] * re[i] + im[i] * im[i]);
      const thr = mx * 0.0054 * 0.0054, idx = [], kr = [], ki = [], scale = Math.sqrt(L) / N;
      for (let i = 0; i < N; i++) if (re[i] * re[i] + im[i] * im[i] >= thr) { idx.push(i); kr.push(re[i] * scale); ki.push(-im[i] * scale); }
      bins.push({idx: Int32Array.from(idx), re: Float64Array.from(kr), im: Float64Array.from(ki)});
    }
    return (CQK = {N, fft, bins, tuning});
  }

  // log|CQT| frames x 144, the model's input (same as BTC's log(|librosa.cqt| + 1e-6))
  function features(y, onProgress, tuning) {
    const {N, fft, bins} = cqtKernels(tuning), nfr = 1 + Math.floor(y.length / HOP), half = N >> 1;
    const out = new Float32Array(nfr * NBINS), re = new Float64Array(N), im = new Float64Array(N);
    const sample = i => (i >= 0 && i < y.length ? y[i] : 0);
    for (let t = 0; t < nfr; t += 2) {        // two real frames packed into one complex FFT
      const a0 = t * HOP - half, b0 = (t + 1) * HOP - half, two = t + 1 < nfr;
      for (let i = 0; i < N; i++) { re[i] = sample(a0 + i); im[i] = two ? sample(b0 + i) : 0; }
      fft(re, im);
      for (let k = 0; k < NBINS; k++) {
        const {idx, re: kr, im: ki} = bins[k];
        let ar = 0, ai = 0, br = 0, bi = 0;
        for (let j = 0; j < idx.length; j++) {
          const i = idx[j], m = (N - i) & (N - 1);
          const zr = re[i], zi = im[i], wr = re[m], wi = -im[m];   // conj(Z[N-i])
          const xr = (zr + wr) / 2, xi = (zi + wi) / 2;            // frame a spectrum
          const yr = (zi - wi) / 2, yi = -(zr - wr) / 2;           // frame b spectrum
          ar += xr * kr[j] - xi * ki[j]; ai += xr * ki[j] + xi * kr[j];
          br += yr * kr[j] - yi * ki[j]; bi += yr * ki[j] + yi * kr[j];
        }
        out[t * NBINS + k] = Math.log(Math.hypot(ar, ai) + 1e-6);
        if (two) out[(t + 1) * NBINS + k] = Math.log(Math.hypot(br, bi) + 1e-6);
      }
      if (onProgress && t % 64 === 0) onProgress(t / nfr);
    }
    return {data: out, frames: nfr};
  }

  // tuning offset of the recording in fractions of a semitone (-0.5..0.5), like librosa.estimate_tuning:
  // spectral peaks are compared to the nearest equal-tempered pitch, and the most common deviation wins
  function estimateTuning(y) {
    const n = 4096, fft = makeFFT(n), re = new Float64Array(n), im = new Float64Array(n), hist = new Float64Array(100);
    const win = new Float64Array(n); for (let i = 0; i < n; i++) win[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
    const step = Math.max(n, Math.floor((y.length - n) / 400));   // at most ~400 frames spread over the song
    const lo = Math.floor(80 * n / SR), hi = Math.ceil(2000 * n / SR), mag = new Float64Array(hi + 2);
    for (let s = 0; s + n <= y.length; s += step) {
      for (let i = 0; i < n; i++) { re[i] = y[s + i] * win[i]; im[i] = 0; }
      fft(re, im);
      let mx = 0;
      for (let k = lo - 1; k <= hi + 1; k++) { mag[k] = Math.hypot(re[k], im[k]); if (mag[k] > mx) mx = mag[k]; }
      if (mx < 1e-4) continue;
      for (let k = lo; k <= hi; k++) {
        const a = mag[k - 1], b = mag[k], c = mag[k + 1];
        if (b < 0.1 * mx || b <= a || b < c) continue;
        const d = 0.5 * (a - c) / (a - 2 * b + c), f = (k + d) * SR / n;
        const midi = 69 + 12 * Math.log2(f / 440), dev = midi - Math.round(midi);
        hist[Math.min(99, Math.floor((dev + 0.5) * 100))] += b;
      }
    }
    let best = 0, bv = -1;
    for (let i = 0; i < 100; i++) {           // circular smoothing over +-3 cents
      let v = 0; for (let j = -3; j <= 3; j++) v += hist[(i + j + 100) % 100];
      if (v > bv) { bv = v; best = i; }
    }
    return (best + 0.5) / 100 - 0.5;
  }

  // ---------- weights ----------
  function half2float(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    if (e === 0) return s * f * Math.pow(2, -24);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * (1 + f / 1024) * Math.pow(2, e - 15);
  }
  function parseWeights(buf) {
    const dv = new DataView(buf), hl = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hl)));
    const raw = new Uint16Array(buf.slice(4 + hl)), lut = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) lut[i] = half2float(i);
    const W = {};
    for (const t of head.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1), a = new Float32Array(n);
      for (let i = 0; i < n; i++) a[i] = lut[raw[t.offset + i]];
      W[t.name] = {data: a, shape: t.shape};
    }
    // conv weights [out, in, 3] -> three [out, in] matrices
    for (const name of Object.keys(W)) if (/conv\.weight$/.test(name)) {
      const {data, shape: [o, i]} = W[name], ks = [0, 1, 2].map(() => new Float32Array(o * i));
      for (let a = 0; a < o; a++) for (let b = 0; b < i; b++) for (let k = 0; k < 3; k++) ks[k][a * i + b] = data[(a * i + b) * 3 + k];
      W[name] = {k: ks, shape: [o, i]};
    }
    return {W, mean: head.mean, std: head.std, classes: head.classes};
  }

  // ---------- model ----------
  function linear(x, n, inDim, W, outDim, bias, out) {      // out[n x outDim] = x[n x inDim] * W^T + b
    out = out || new Float32Array(n * outDim);
    for (let t = 0; t < n; t++) {
      const xo = t * inDim, oo = t * outDim;
      for (let o = 0; o < outDim; o++) {
        const wo = o * inDim; let s = bias ? bias[o] : 0;
        for (let i = 0; i < inDim; i++) s += x[xo + i] * W[wo + i];
        out[oo + o] = s;
      }
    }
    return out;
  }
  function layerNorm(x, n, g, b) {
    const out = new Float32Array(n * D);
    for (let t = 0; t < n; t++) {
      const o = t * D; let m = 0;
      for (let i = 0; i < D; i++) m += x[o + i];
      m /= D; let v = 0;
      for (let i = 0; i < D; i++) v += (x[o + i] - m) ** 2;
      const sd = Math.sqrt(v / (D - 1)) + 1e-6;
      for (let i = 0; i < D; i++) out[o + i] = g[i] * (x[o + i] - m) / sd + b[i];
    }
    return out;
  }
  function conv3relu(x, n, conv, bias) {                   // kernel 3, zero padding 1 on both sides, then ReLU
    const out = new Float32Array(n * D), tmp = new Float32Array(D);
    for (let t = 0; t < n; t++) {
      for (let o = 0; o < D; o++) tmp[o] = bias[o];
      for (let k = 0; k < 3; k++) {
        const tt = t + k - 1; if (tt < 0 || tt >= n) continue;
        const W = conv.k[k], xo = tt * D;
        for (let o = 0; o < D; o++) { const wo = o * D; let s = 0; for (let i = 0; i < D; i++) s += x[xo + i] * W[wo + i]; tmp[o] += s; }
      }
      for (let o = 0; o < D; o++) out[t * D + o] = tmp[o] > 0 ? tmp[o] : 0;
    }
    return out;
  }
  function attention(x, n, P, causalForward) {
    const q = linear(x, n, D, P.q, D), k = linear(x, n, D, P.k, D), v = linear(x, n, D, P.v, D);
    const dh = D / HEADS, scale = 1 / Math.sqrt(dh), ctx = new Float32Array(n * D), w = new Float32Array(n);
    for (let h = 0; h < HEADS; h++) {
      const ho = h * dh;
      for (let i = 0; i < n; i++) {
        const lo = causalForward ? 0 : i, hi = causalForward ? i : n - 1;
        let mx = -Infinity;
        for (let j = lo; j <= hi; j++) {
          let s = 0; for (let d = 0; d < dh; d++) s += q[i * D + ho + d] * k[j * D + ho + d];
          w[j] = s * scale; if (w[j] > mx) mx = w[j];
        }
        let z = 0; for (let j = lo; j <= hi; j++) { w[j] = Math.exp(w[j] - mx); z += w[j]; }
        for (let j = lo; j <= hi; j++) { const a = w[j] / z; for (let d = 0; d < dh; d++) ctx[i * D + ho + d] += a * v[j * D + ho + d]; }
      }
    }
    return linear(ctx, n, D, P.o, D);
  }
  function block(x, n, W, pre, forward) {
    const g = s => W[pre + s].data, mha = pre + "multi_head_attention.", ff = pre + "positionwise_convolution.layers.";
    const xn = layerNorm(x, n, g("layer_norm_mha.gamma"), g("layer_norm_mha.beta"));
    const y = attention(xn, n, {q: W[mha + "query_linear.weight"].data, k: W[mha + "key_linear.weight"].data,
                                v: W[mha + "value_linear.weight"].data, o: W[mha + "output_linear.weight"].data}, forward);
    const r = new Float32Array(n * D); for (let i = 0; i < r.length; i++) r[i] = x[i] + y[i];
    const rn = layerNorm(r, n, g("layer_norm_ffn.gamma"), g("layer_norm_ffn.beta"));
    const f1 = conv3relu(rn, n, W[ff + "0.conv.weight"], g("positionwise_convolution.layers.0.conv.bias"));
    const f2 = conv3relu(f1, n, W[ff + "1.conv.weight"], g("positionwise_convolution.layers.1.conv.bias"));
    for (let i = 0; i < r.length; i++) r[i] += f2[i];
    return r;
  }
  let TIMING = null;
  function timing() {
    if (TIMING) return TIMING;
    const s = new Float32Array(T * D), nts = D / 2, inc = Math.log(1e4) / (nts - 1);
    for (let p = 0; p < T; p++) for (let i = 0; i < nts; i++) {
      const a = p * Math.exp(-i * inc); s[p * D + i] = Math.sin(a); s[p * D + nts + i] = Math.cos(a);
    }
    return (TIMING = s);
  }
  function window(model, x, n) {                         // x: n x 144 normalised features, n <= 108
    const {W} = model, tm = timing();
    let h = linear(x, n, NBINS, W["embedding_proj.weight"].data, D);
    for (let i = 0; i < n * D; i++) h[i] += tm[i];
    for (let l = 0; l < 8; l++) {
      const a = block(h, n, W, `L${l}.attn_block.`, true), b = block(h, n, W, `L${l}.backward_attn_block.`, false);
      const cat = new Float32Array(n * 2 * D);
      for (let t = 0; t < n; t++) { cat.set(a.subarray(t * D, t * D + D), t * 2 * D); cat.set(b.subarray(t * D, t * D + D), t * 2 * D + D); }
      h = linear(cat, n, 2 * D, W[`L${l}.linear.weight`].data, D, W[`L${l}.linear.bias`].data);
    }
    h = layerNorm(h, n, W["layer_norm.gamma"].data, W["layer_norm.beta"].data);
    return linear(h, n, D, W["output_layer.output_projection.weight"].data, model.classes, W["output_layer.output_projection.bias"].data);
  }

  // full song: frame-level logits (frames x classes), in 108-frame windows padded with zeros like the original
  function logits(model, feat, onProgress) {
    const {data, frames} = feat, C = model.classes, out = new Float32Array(frames * C);
    const nwin = Math.ceil(frames / T) || 1;
    for (let w = 0; w < nwin; w++) {
      const x = new Float32Array(T * NBINS);
      for (let t = 0; t < T; t++) {
        const f = w * T + t;
        for (let k = 0; k < NBINS; k++) x[t * NBINS + k] = f < frames ? (data[f * NBINS + k] - model.mean) / model.std : 0;
      }
      const lg = window(model, x, T);
      for (let t = 0; t < T && w * T + t < frames; t++) out.set(lg.subarray(t * C, t * C + C), (w * T + t) * C);
      if (onProgress) onProgress((w + 1) / nwin);
    }
    return out;
  }

  // segments with Harte-style labels, smoothed with a light Viterbi so single-frame flickers disappear
  function decode(model, lg, frames, changePenalty) {
    const C = model.classes, pen = changePenalty == null ? 3.0 : changePenalty;
    const lp = new Float32Array(frames * C);
    for (let t = 0; t < frames; t++) {
      let mx = -Infinity; for (let c = 0; c < C; c++) mx = Math.max(mx, lg[t * C + c]);
      let z = 0; for (let c = 0; c < C; c++) z += Math.exp(lg[t * C + c] - mx);
      const lz = mx + Math.log(z); for (let c = 0; c < C; c++) lp[t * C + c] = lg[t * C + c] - lz;
    }
    let score = lp.slice(0, C); const back = new Int16Array(frames * C);
    for (let t = 1; t < frames; t++) {
      let best = 0; for (let c = 1; c < C; c++) if (score[c] > score[best]) best = c;
      const ns = new Float32Array(C);
      for (let c = 0; c < C; c++) {
        const stay = score[c], jump = score[best] - pen;
        if (stay >= jump) { ns[c] = stay; back[t * C + c] = c; } else { ns[c] = jump; back[t * C + c] = best; }
        ns[c] += lp[t * C + c];
      }
      score = ns;
    }
    let c = 0; for (let i = 1; i < C; i++) if (score[i] > score[c]) c = i;
    const path = new Int16Array(frames);
    for (let t = frames - 1; t >= 0; t--) { path[t] = c; c = back[t * C + c]; }
    const dt = HOP / SR, segs = [];
    for (let s = 0, t = 1; t <= frames; t++) if (t === frames || path[t] !== path[s]) {
      const lab = label(path[s], C);
      segs.push({start: +(s * dt).toFixed(3), end: +(t * dt).toFixed(3), label: lab === "X" ? "N" : lab}); s = t;
    }
    return segs;
  }

  const BTC = {SR, HOP, label, features, estimateTuning, parseWeights, logits, decode,
    chords(model, y22k, onProgress) {      // y: mono Float32Array at 22050 Hz
      const p = onProgress || (() => {});
      const tuning = estimateTuning(y22k);
      const feat = features(y22k, f => p(0.3 * f), tuning);
      const lg = logits(model, feat, f => p(0.3 + 0.7 * f));
      return decode(model, lg, feat.frames);
    }};
  if (typeof module !== "undefined") module.exports = BTC; else root.BTC = BTC;
})(typeof self !== "undefined" ? self : this);
