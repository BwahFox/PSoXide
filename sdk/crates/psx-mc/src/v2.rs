// SPDX-License-Identifier: GPL-2.0-or-later
//! v2 payload decoding for the card container.
//!
//! v2 is the game's LZSS variant: a 4 KiB window, matches of 3..=274 bytes,
//! literals and length symbols sharing one canonical Huffman tree and distances
//! in a second one. The writer lives in the game (`fastlz_v2`); this module is
//! the reader, so a save the game compresses decodes while it streams off the
//! card -- `dst` is the output and the match window, so no scratch is needed.
//!
//! Stream layout (numbers little-endian):
//!
//! * 4 bytes: decoded length;
//! * 1 byte: format version, `2`;
//! * 140 bytes: literal/length code lengths, two 4-bit nibbles a byte;
//! * 6 bytes: distance code lengths, same packing;
//! * the bit stream, LSB-first within each byte, codes MSB-first.
//!
//! The decoded length must equal the container's `raw_len`; the caller decodes
//! into exactly that many bytes of its own buffer.

/// Literal symbols are 0..=255, 256..=271 are lengths 3..=18, and 272..=278
/// are seven graded length classes.
pub const SYMS: usize = 279;
/// Distance symbols: twelve geometric buckets plus raw low bits.
pub const DIST: usize = 12;
/// Bytes before the bit stream.
pub const HEADER: usize = 4 + 1 + (SYMS + 1) / 2 + (DIST + 1) / 2;
/// Deepest Huffman code the format allows.
const MAX_BITS: usize = 15;

/// First length of each graded class, for symbols 272..=278.
const LEN_BASE: [u16; 7] = [19, 23, 27, 35, 51, 83, 147];
/// Extra raw bits for each graded class.
const LEN_BITS: [u32; 7] = [2, 2, 3, 4, 5, 6, 7];
/// First distance of each bucket.
const DIST_BASE: [u16; DIST] = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 513, 1025];
/// Raw low bits carried by each bucket.
const DIST_BITS: [u32; DIST] = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12];

/// Decode a v2 stream into `dst`; returns the number of bytes written.
pub fn decompress(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    let mut i = 0;
    decompress_from(
        || {
            let b = src.get(i).copied();
            if b.is_some() {
                i += 1;
            }
            b
        },
        dst,
    )
}

/// Streaming decode: pull stream bytes from `next` and write into `dst`,
/// stopping once the stream's declared length has been produced. Returns the
/// number produced, or `None` on a malformed or truncated stream.
pub fn decompress_from<F: FnMut() -> Option<u8>>(mut next: F, dst: &mut [u8]) -> Option<usize> {
    let mut hdr = [0u8; HEADER];
    for b in hdr.iter_mut() {
        *b = next()?;
    }
    let want = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as usize;
    if hdr[4] != 2 || want > dst.len() {
        return None;
    }
    let mut lens = [0u8; SYMS];
    let mut dlens = [0u8; DIST];
    let dist_at = 5 + (SYMS + 1) / 2;
    unpack(&hdr[5..dist_at], &mut lens);
    unpack(&hdr[dist_at..], &mut dlens);
    let lit = Huff::<SYMS>::build(&lens)?;
    let dist = Huff::<DIST>::build(&dlens)?;

    let mut r = Bits {
        next,
        cur: 0,
        left: 0,
    };
    let mut op = 0usize;
    while op < want {
        let sym = lit.symbol(&mut r)? as usize;
        if sym < 256 {
            dst[op] = sym as u8;
            op += 1;
            continue;
        }
        let len = if sym < 272 {
            sym - 256 + 3
        } else {
            let k = sym - 272;
            if k >= LEN_BASE.len() {
                return None;
            }
            LEN_BASE[k] as usize + r.bits(LEN_BITS[k])? as usize
        };
        let k = dist.symbol(&mut r)? as usize;
        if k >= DIST {
            return None;
        }
        let d = DIST_BASE[k] as usize + r.bits(DIST_BITS[k])? as usize;
        if d > op || op + len > want {
            return None;
        }
        for _ in 0..len {
            dst[op] = dst[op - d];
            op += 1;
        }
    }
    Some(op)
}

/// Split a nibble-packed code-length table into one byte per symbol.
fn unpack(src: &[u8], out: &mut [u8]) {
    for (k, o) in out.iter_mut().enumerate() {
        let byte = src[k / 2];
        *o = if k % 2 == 0 { byte & 15 } else { byte >> 4 };
    }
}

/// Bit reader over a byte source: bits arrive LSB-first within each byte, and
/// `bits` assembles its value MSB-first, which is how the codes are written.
struct Bits<F> {
    next: F,
    cur: u8,
    left: u8,
}

impl<F: FnMut() -> Option<u8>> Bits<F> {
    fn bit(&mut self) -> Option<u32> {
        if self.left == 0 {
            self.cur = (self.next)()?;
            self.left = 8;
        }
        let b = (self.cur & 1) as u32;
        self.cur >>= 1;
        self.left -= 1;
        Some(b)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Some(v)
    }
}

/// Canonical Huffman decode state: how many codes of each length and the
/// symbols in canonical order.
struct Huff<const N: usize> {
    count: [u32; MAX_BITS + 1],
    order: [u16; N],
    total: usize,
}

impl<const N: usize> Huff<N> {
    fn build(lens: &[u8; N]) -> Option<Self> {
        let mut h = Huff {
            count: [0; MAX_BITS + 1],
            order: [0; N],
            total: 0,
        };
        for &l in lens.iter() {
            if l != 0 {
                if l as usize > MAX_BITS {
                    return None;
                }
                h.count[l as usize] += 1;
            }
        }
        for bits in 1..=MAX_BITS {
            for (s, &l) in lens.iter().enumerate() {
                if l as usize == bits {
                    if h.total == N {
                        return None;
                    }
                    h.order[h.total] = s as u16;
                    h.total += 1;
                }
            }
        }
        Some(h)
    }

    fn symbol<F: FnMut() -> Option<u8>>(&self, r: &mut Bits<F>) -> Option<u16> {
        let mut code = 0u32;
        let mut first = 0u32;
        let mut index = 0usize;
        for depth in 1..=MAX_BITS {
            code = (code << 1) | r.bit()?;
            let c = self.count[depth];
            if code.wrapping_sub(first) < c {
                let pick = index + (code - first) as usize;
                if pick >= self.total {
                    return None;
                }
                return Some(self.order[pick]);
            }
            index += c as usize;
            first = (first + c) << 1;
        }
        None
    }
}
// Host tests: fixture streams produced by the game's encoder
// (`fastlz_v2::compress_v2`) decode here, and the card container round-trips
// payloads the caller compressed with either codec.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Card, Codec, Error, RamCard, DATA_BLOCKS};

    /// 1500 bytes of repeated English text -> 189 stream bytes.
    const TEXT_STREAM: &[u8] = &[
        0xdc, 0x05, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x50, 0x55, 0x55, 0x55, 0x55, 0x55, 0x55,
        0x46, 0x66, 0x65, 0x56, 0x66, 0x66, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x60, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x60,
        0x03, 0x00, 0x00, 0x10, 0x01, 0x00, 0x00, 0x47, 0xf2, 0xd8, 0x66, 0xb6,
        0x15, 0x66, 0xc8, 0xb5, 0x20, 0xc8, 0x8d, 0x32, 0xfb, 0xba, 0x43, 0x4e,
        0x3f, 0xf0, 0xb9, 0xa6, 0xdf, 0x07, 0x4e, 0xa2, 0x02, 0x7f, 0x0d, 0x7f,
        0x0d, 0x7f, 0x0d, 0x7f, 0x0d, 0x7f, 0xcd, 0x8f, 0x37,
    ];
    /// 3000 mostly-zero bytes with a byte every 97 -> 236 stream bytes.
    const SPARSE_STREAM: &[u8] = &[
        0xb8, 0x0b, 0x00, 0x00, 0x02, 0x66, 0x06, 0x66, 0x06, 0x66, 0x06, 0x66,
        0x60, 0x66, 0x60, 0x76, 0x70, 0x77, 0x70, 0x07, 0x77, 0x07, 0x77, 0x07,
        0x77, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x23, 0x00, 0x00, 0x72,
        0x00, 0x01, 0x00, 0x10, 0x00, 0x00, 0x00, 0xc5, 0x9f, 0x35, 0x93, 0xdc,
        0x6e, 0x24, 0xb7, 0x3a, 0xd1, 0x63, 0x23, 0xb9, 0x3d, 0x49, 0x6e, 0x5d,
        0xa2, 0xc7, 0x91, 0xe4, 0xf6, 0x21, 0xb9, 0x8d, 0x89, 0x1e, 0x17, 0x92,
        0x5b, 0x49, 0x72, 0x5b, 0x12, 0x3d, 0xee, 0x24, 0xb7, 0x86, 0xe4, 0xb6,
        0x27, 0x7a, 0xbc, 0x48, 0x6e, 0x3d, 0xc9, 0xed, 0x94, 0xe8, 0xf1, 0x25,
        0xb9, 0x4d, 0x24, 0xb7, 0x6b, 0xa2, 0x47, 0x45, 0x72, 0x5b, 0x49, 0x6e,
        0x8f, 0x44, 0x8f, 0x96, 0xe4, 0x76, 0x20, 0xb9, 0xbd, 0x13, 0x3d, 0x06,
        0x92, 0xdb, 0x99, 0xe4, 0xf6, 0x4b, 0xb4, 0x02,
    ];
    /// 29 bytes of repeated `hello ` -> 154 stream bytes, longer than the input.
    const SHORT_STREAM: &[u8] = &[
        0x1d, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x03, 0x00, 0x02,
        0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x30, 0x00, 0x00,
        0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x00, 0x8d, 0x8e, 0x43,
    ];

    const NAME: &str = "BASLUS-99999V2TEST01";

    fn text(out: &mut [u8]) {
        let unit = b"the quick brown fox jumps over the lazy dog. ";
        for (i, b) in out.iter_mut().enumerate() {
            *b = unit[i % unit.len()];
        }
    }

    fn sparse(out: &mut [u8]) {
        for b in out.iter_mut() {
            *b = 0;
        }
        let mut i = 0;
        while i < out.len() {
            out[i] = (i % 41) as u8;
            i += 97;
        }
    }

    fn short(out: &mut [u8]) {
        let unit = b"hello ";
        for (i, b) in out.iter_mut().enumerate() {
            *b = unit[i % unit.len()];
        }
    }

    #[test]
    fn the_text_fixture_decodes() {
        let mut want = [0u8; 1500];
        text(&mut want);
        let mut got = [0u8; 1500];
        assert_eq!(decompress(TEXT_STREAM, &mut got), Some(want.len()));
        assert_eq!(got, want);
    }

    #[test]
    fn the_sparse_fixture_decodes() {
        let mut want = [0u8; 3000];
        sparse(&mut want);
        let mut got = [0u8; 3000];
        assert_eq!(decompress(SPARSE_STREAM, &mut got), Some(want.len()));
        assert_eq!(got, want);
    }

    #[test]
    fn the_short_fixture_decodes() {
        let mut want = [0u8; 29];
        short(&mut want);
        let mut got = [0u8; 29];
        assert_eq!(decompress(SHORT_STREAM, &mut got), Some(want.len()));
        assert_eq!(got, want);
    }

    #[test]
    fn a_truncated_stream_is_refused() {
        let mut out = [0u8; 1500];
        for cut in [0usize, 1, 4, HEADER, HEADER + 32] {
            assert_eq!(decompress(&TEXT_STREAM[..cut], &mut out), None, "cut {cut}");
        }
    }

    #[test]
    fn a_stream_claiming_another_version_is_refused() {
        let mut s = [0u8; 189];
        s.copy_from_slice(TEXT_STREAM);
        s[4] = 3;
        let mut out = [0u8; 1500];
        assert_eq!(decompress(&s, &mut out), None);
    }

    #[test]
    fn a_destination_that_is_too_small_is_refused() {
        let mut out = [0u8; 1499];
        assert_eq!(decompress(TEXT_STREAM, &mut out), None);
    }

    #[test]
    fn the_decode_stops_at_the_declared_length() {
        let mut padded = [0u8; 2000];
        padded[..TEXT_STREAM.len()].copy_from_slice(TEXT_STREAM);
        let mut out = [0u8; 1500];
        assert_eq!(decompress(&padded, &mut out), Some(1500));
    }

    fn card() -> Card<RamCard> {
        let mut c = Card::new(RamCard::new());
        c.format().unwrap();
        c
    }

    #[test]
    fn a_v2_payload_round_trips_through_a_card() {
        let mut data = [0u8; 3000];
        sparse(&mut data);
        let mut c = card();
        c.write_packed_in_place(NAME, "V2", &data, SPARSE_STREAM, Codec::V2)
            .unwrap();
        // 236 stored bytes is one block, well under the 7,920 a block holds.
        assert_eq!(c.free_blocks().unwrap(), DATA_BLOCKS - 1);
        let mut out = [0u8; 3000];
        assert_eq!(c.read(NAME, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
        c.validate_filesystem().unwrap();
    }

    #[test]
    fn a_failed_v2_stream_is_reported_by_the_reader() {
        let mut data = [0u8; 3000];
        sparse(&mut data);
        let mut c = card();
        c.write_packed_in_place(NAME, "V2", &data, &SPARSE_STREAM[..100], Codec::V2)
            .unwrap();
        let mut out = [0u8; 3000];
        assert!(matches!(c.read(NAME, &mut out), Err(Error::Compression)));
    }

    #[test]
    fn a_stream_that_is_not_smaller_is_not_used() {
        let data = [0x5au8; 64];
        let mut c = card();
        c.write_packed_in_place(NAME, "RAW", &data, &[], Codec::V2)
            .unwrap();
        let mut out = [0u8; 64];
        assert_eq!(c.read(NAME, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
    }

    #[test]
    fn a_caller_compressed_v1_payload_still_round_trips() {
        let mut data = [0u8; 3000];
        sparse(&mut data);
        let mut v1 = [0u8; 4096];
        let mut tables = crate::compress::Tables::new();
        let n = crate::compress::compress_with(&data, &mut v1, &mut tables).unwrap();
        let mut c = card();
        c.write_packed_in_place(NAME, "V1", &data, &v1[..n], Codec::V1)
            .unwrap();
        let mut out = [0u8; 3000];
        assert_eq!(c.read(NAME, &mut out).unwrap(), data.len());
        assert_eq!(out, data);
    }
}
