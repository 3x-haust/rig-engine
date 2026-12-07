/** In-place iterative radix-2 complex FFT. `re`/`im` length must be a power of two. */
export declare function fft(re: Float64Array, im: Float64Array, inverse?: boolean): void;
export declare function nextPow2(n: number): number;
/**
 * Cross-correlation r[k] = sum_n rec[n + k] * ref[n] for lags k = 0 .. maxLag.
 * Computed with one FFT of each signal.
 */
export declare function xcorr(rec: ArrayLike<number>, ref: ArrayLike<number>, maxLag: number): Float64Array;
/**
 * Impulse response of the path from `ref` to `rec` by regularized spectral
 * division (whitened cross-correlation), lags 0 .. maxLag. Frequencies where
 * `ref` has little energy (below -40 dB of its peak) are suppressed.
 */
export declare function deconvolve(rec: ArrayLike<number>, ref: ArrayLike<number>, maxLag: number): Float64Array;
