/** In-place iterative radix-2 complex FFT. `re`/`im` length must be a power of two. */
export function fft(re, im, inverse = false) {
    const n = re.length;
    if (n !== im.length || (n & (n - 1)) !== 0)
        throw new Error('fft: length must be a power of two');
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j) {
            let t = re[i];
            re[i] = re[j];
            re[j] = t;
            t = im[i];
            im[i] = im[j];
            im[j] = t;
        }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const ang = ((inverse ? 2 : -2) * Math.PI) / len;
        const wr = Math.cos(ang);
        const wi = Math.sin(ang);
        const half = len >> 1;
        for (let i = 0; i < n; i += len) {
            let cr = 1;
            let ci = 0;
            for (let k = 0; k < half; k++) {
                const a = i + k;
                const b = a + half;
                const xr = re[b] * cr - im[b] * ci;
                const xi = re[b] * ci + im[b] * cr;
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
                const t = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = t;
            }
        }
    }
    if (inverse) {
        for (let i = 0; i < n; i++) {
            re[i] /= n;
            im[i] /= n;
        }
    }
}
export function nextPow2(n) {
    let p = 1;
    while (p < n)
        p <<= 1;
    return p;
}
/**
 * Cross-correlation r[k] = sum_n rec[n + k] * ref[n] for lags k = 0 .. maxLag.
 * Computed with one FFT of each signal.
 */
export function xcorr(rec, ref, maxLag) {
    const n = nextPow2(rec.length + ref.length);
    const ar = new Float64Array(n);
    const ai = new Float64Array(n);
    const br = new Float64Array(n);
    const bi = new Float64Array(n);
    for (let i = 0; i < rec.length; i++)
        ar[i] = rec[i];
    for (let i = 0; i < ref.length; i++)
        br[i] = ref[i];
    fft(ar, ai);
    fft(br, bi);
    for (let i = 0; i < n; i++) {
        const r = ar[i] * br[i] + ai[i] * bi[i];
        const m = ai[i] * br[i] - ar[i] * bi[i];
        ar[i] = r;
        ai[i] = m;
    }
    fft(ar, ai, true);
    const out = new Float64Array(Math.min(maxLag + 1, n));
    for (let k = 0; k < out.length; k++)
        out[k] = ar[k];
    return out;
}
/**
 * Impulse response of the path from `ref` to `rec` by regularized spectral
 * division (whitened cross-correlation), lags 0 .. maxLag. Frequencies where
 * `ref` has little energy (below -40 dB of its peak) are suppressed.
 */
export function deconvolve(rec, ref, maxLag) {
    const n = nextPow2(rec.length + ref.length);
    const ar = new Float64Array(n);
    const ai = new Float64Array(n);
    const br = new Float64Array(n);
    const bi = new Float64Array(n);
    for (let i = 0; i < rec.length; i++)
        ar[i] = rec[i];
    for (let i = 0; i < ref.length; i++)
        br[i] = ref[i];
    fft(ar, ai);
    fft(br, bi);
    let peak = 0;
    for (let i = 0; i < n; i++)
        peak = Math.max(peak, br[i] * br[i] + bi[i] * bi[i]);
    const eps = peak * 1e-4;
    for (let i = 0; i < n; i++) {
        const p = br[i] * br[i] + bi[i] * bi[i];
        const w = p > eps ? 1 / p : 0;
        const r = (ar[i] * br[i] + ai[i] * bi[i]) * w;
        const m = (ai[i] * br[i] - ar[i] * bi[i]) * w;
        ar[i] = r;
        ai[i] = m;
    }
    fft(ar, ai, true);
    const out = new Float64Array(Math.min(maxLag + 1, n));
    for (let k = 0; k < out.length; k++)
        out[k] = ar[k];
    return out;
}
