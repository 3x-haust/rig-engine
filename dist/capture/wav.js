/** Minimal WAV reading and writing (PCM 16/24/32-bit and 32-bit float). */
export function encodeWav(channels, sampleRate, format = 'float32') {
    const nch = channels.length;
    const n = channels[0]?.length ?? 0;
    const bytes = format === 'float32' ? 4 : 3;
    const data = n * nch * bytes;
    const buf = new ArrayBuffer(44 + data);
    const v = new DataView(buf);
    const str = (o, s) => {
        for (let i = 0; i < s.length; i++)
            v.setUint8(o + i, s.charCodeAt(i));
    };
    str(0, 'RIFF');
    v.setUint32(4, 36 + data, true);
    str(8, 'WAVE');
    str(12, 'fmt ');
    v.setUint32(16, 16, true);
    v.setUint16(20, format === 'float32' ? 3 : 1, true);
    v.setUint16(22, nch, true);
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * nch * bytes, true);
    v.setUint16(32, nch * bytes, true);
    v.setUint16(34, bytes * 8, true);
    str(36, 'data');
    v.setUint32(40, data, true);
    let o = 44;
    for (let i = 0; i < n; i++) {
        for (let c = 0; c < nch; c++) {
            const s = channels[c][i];
            if (format === 'float32') {
                v.setFloat32(o, s, true);
                o += 4;
            }
            else {
                const q = Math.max(-8388608, Math.min(8388607, Math.round(s * 8388608)));
                v.setUint8(o, q & 0xff);
                v.setUint8(o + 1, (q >> 8) & 0xff);
                v.setUint8(o + 2, (q >> 16) & 0xff);
                o += 3;
            }
        }
    }
    return buf;
}
export function decodeWav(buf) {
    const v = new DataView(buf);
    const tag = (o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));
    if (buf.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE')
        throw new Error('WAV 파일이 아니에요');
    let o = 12;
    let fmt = 0;
    let nch = 0;
    let rate = 0;
    let bits = 0;
    while (o + 8 <= buf.byteLength) {
        const id = tag(o);
        const size = v.getUint32(o + 4, true);
        const body = o + 8;
        if (id === 'fmt ') {
            fmt = v.getUint16(body, true);
            nch = v.getUint16(body + 2, true);
            rate = v.getUint32(body + 4, true);
            bits = v.getUint16(body + 14, true);
            if (fmt === 0xfffe && size >= 40)
                fmt = v.getUint16(body + 24, true);
        }
        else if (id === 'data') {
            if (!nch)
                throw new Error('WAV 형식 정보가 없어요');
            const bytes = bits / 8;
            const len = Math.min(size, buf.byteLength - body);
            const n = Math.floor(len / (bytes * nch));
            const ch = Array.from({ length: nch }, () => new Float32Array(n));
            let p = body;
            for (let i = 0; i < n; i++) {
                for (let c = 0; c < nch; c++) {
                    let s;
                    if (fmt === 3 && bits === 32)
                        s = v.getFloat32(p, true);
                    else if (fmt === 3 && bits === 64)
                        s = v.getFloat64(p, true);
                    else if (bits === 16)
                        s = v.getInt16(p, true) / 32768;
                    else if (bits === 24)
                        s = (v.getUint8(p) | (v.getUint8(p + 1) << 8) | (v.getInt8(p + 2) << 16)) / 8388608;
                    else if (bits === 32)
                        s = v.getInt32(p, true) / 2147483648;
                    else
                        throw new Error(`${bits}비트 WAV는 읽을 수 없어요`);
                    ch[c][i] = s;
                    p += bytes;
                }
            }
            return { sampleRate: rate, channels: ch };
        }
        o = body + size + (size & 1);
    }
    throw new Error('WAV에 소리 데이터가 없어요');
}
