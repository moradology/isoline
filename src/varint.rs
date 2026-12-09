//! Private LEB128 varint helpers used by the MVT protobuf writer.

/// Encode an unsigned `u64` as LEB128 varint bytes, appending to `out`.
#[inline]
pub(crate) fn encode_varint_u64(mut v: u64, out: &mut Vec<u8>) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7F) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Encode an unsigned `u32` as LEB128 varint bytes, appending to `out`.
#[inline]
pub(crate) fn encode_varint_u32(v: u32, out: &mut Vec<u8>) {
    encode_varint_u64(u64::from(v), out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_known_vectors() {
        let enc = |v: u64| {
            let mut o = Vec::new();
            encode_varint_u64(v, &mut o);
            o
        };
        assert_eq!(enc(0), [0]);
        assert_eq!(enc(127), [0x7F]);
        assert_eq!(enc(128), [0x80, 0x01]);
        assert_eq!(enc(300), [0xAC, 0x02]);
        assert_eq!(enc(u64::MAX).len(), 10);
        let mut o = Vec::new();
        encode_varint_u32(u32::MAX, &mut o);
        assert_eq!(o, [0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);
    }
}
