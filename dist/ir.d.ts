/** The parts of an AudioBuffer irGainDb() reads (a real AudioBuffer works). */
export interface ImpulseResponseLike {
    readonly numberOfChannels: number;
    readonly sampleRate: number;
    readonly length: number;
    getChannelData(channel: number): Float32Array;
}
export interface IrGainOptions {
    /** Band edges in Hz. Default 100 and 5000. */
    lowHz?: number;
    highHz?: number;
}
/**
 * Gain in dB that brings a cabinet impulse response to unity mean in-band
 * response. The IR (channels averaged) is transformed with an FFT, its power
 * response is averaged over lowHz..highHz with equal weight per octave, and the
 * returned gain is -10*log10(mean power). Apply it as a GainNode after (or
 * baked into) a ConvolverNode with `normalize = false`.
 */
export declare function irGainDb(buffer: ImpulseResponseLike, options?: IrGainOptions): number;
