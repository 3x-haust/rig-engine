/** Minimal WAV reading and writing (PCM 16/24/32-bit and 32-bit float). */
export interface WavData {
    sampleRate: number;
    channels: Float32Array[];
}
export declare function encodeWav(channels: Float32Array[], sampleRate: number, format?: 'float32' | 'pcm24'): ArrayBuffer;
export declare function decodeWav(buf: ArrayBuffer): WavData;
