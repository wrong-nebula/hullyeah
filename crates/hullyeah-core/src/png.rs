//! Zero-dependency pure-Rust PNG encoder (adaptive Paeth/Sub/Up filtering + LZ77 Fixed-Huffman
//! DEFLATE) and full RFC 1951 PNG decoder (stored, fixed & dynamic Huffman) for embedded glTF textures.

use crate::mesh::Texture2D;

const MAX_PNG_DIM: u32 = 8192;
const MAX_PNG_BYTES: usize = 64 * 1024 * 1024;

/// Encode tightly-packed RGB8 (`width * height * 3`) into a compressed PNG.
pub fn encode_png_rgb(rgb: &[u8], width: u32, height: u32) -> Vec<u8> {
    encode_png(rgb, width, height, 3)
}

/// Encode tightly-packed RGBA8 (`width * height * 4`) into a compressed PNG.
pub fn encode_png_rgba(rgba: &[u8], width: u32, height: u32) -> Vec<u8> {
    encode_png(rgba, width, height, 4)
}

fn encode_png(rgb: &[u8], width: u32, height: u32, bpp: usize) -> Vec<u8> {
    let w = width as usize;
    let h = height as usize;
    let stride = w * bpp;
    let mut filtered = Vec::with_capacity((stride + 1) * h);

    let mut prev_row = vec![0u8; stride];
    let mut cand_sub = vec![0u8; stride];
    let mut cand_up = vec![0u8; stride];
    let mut cand_paeth = vec![0u8; stride];

    for y in 0..h {
        let row = &rgb[y * stride..(y + 1) * stride];
        let mut s_none = 0usize;
        let mut s_sub = 0usize;
        let mut s_up = 0usize;
        let mut s_paeth = 0usize;

        for x in 0..stride {
            let cur = row[x];
            let a = if x >= bpp { row[x - bpp] } else { 0 };
            let b = prev_row[x];
            let c = if x >= bpp { prev_row[x - bpp] } else { 0 };

            let d_sub = cur.wrapping_sub(a);
            let d_up = cur.wrapping_sub(b);
            let d_paeth = cur.wrapping_sub(paeth_predictor(a, b, c));

            cand_sub[x] = d_sub;
            cand_up[x] = d_up;
            cand_paeth[x] = d_paeth;

            s_none += (cur as i8).unsigned_abs() as usize;
            s_sub += (d_sub as i8).unsigned_abs() as usize;
            s_up += (d_up as i8).unsigned_abs() as usize;
            s_paeth += (d_paeth as i8).unsigned_abs() as usize;
        }

        if s_paeth <= s_sub && s_paeth <= s_up && s_paeth <= s_none {
            filtered.push(4);
            filtered.extend_from_slice(&cand_paeth);
        } else if s_sub <= s_up && s_sub <= s_none {
            filtered.push(1);
            filtered.extend_from_slice(&cand_sub);
        } else if s_up <= s_none {
            filtered.push(2);
            filtered.extend_from_slice(&cand_up);
        } else {
            filtered.push(0);
            filtered.extend_from_slice(row);
        }
        prev_row.copy_from_slice(row);
    }

    let zlib = zlib_compress_fixed(&filtered);
    let mut out = Vec::with_capacity(zlib.len() + 64);
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, if bpp == 4 { 6 } else { 2 }, 0, 0, 0]); // 8-bit RGB or RGBA
    write_png_chunk(&mut out, b"IHDR", &ihdr);
    write_png_chunk(&mut out, b"IDAT", &zlib);
    write_png_chunk(&mut out, b"IEND", &[]);
    out
}

/// Decode a standard 8-bit PNG (Gray, RGB, Indexed/PLTE, GrayAlpha, RGBA; non-interlaced) to RGBA8.
pub fn decode_png(bytes: &[u8]) -> Result<Texture2D, String> {
    if bytes.len() < 33 || &bytes[0..8] != &[137, 80, 78, 71, 13, 10, 26, 10] {
        return Err("invalid PNG signature".into());
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat: Vec<u8> = Vec::new();

    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
        let kind = &bytes[pos + 4..pos + 8];
        pos += 8;
        if pos + len + 4 > bytes.len() {
            return Err("truncated PNG chunk".into());
        }
        let data = &bytes[pos..pos + len];
        pos += len + 4; // skip CRC

        match kind {
            b"IHDR" => {
                if data.len() < 13 {
                    return Err("invalid PNG IHDR".into());
                }
                width = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
                height = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
                let bit_depth = data[8];
                color_type = data[9];
                let interlace = data[12];
                if width == 0 || height == 0 || width > MAX_PNG_DIM || height > MAX_PNG_DIM {
                    return Err(format!("unsupported PNG dimensions {width}x{height}"));
                }
                if bit_depth != 8 || interlace != 0 {
                    return Err(format!("unsupported PNG bit_depth={bit_depth} interlace={interlace}"));
                }
            }
            b"PLTE" => {
                for ch in data.chunks_exact(3) {
                    palette.push([ch[0], ch[1], ch[2]]);
                }
            }
            b"IDAT" => idat.extend_from_slice(data),
            b"IEND" => break,
            _ => {}
        }
    }

    if width == 0 || height == 0 || idat.is_empty() {
        return Err("PNG missing IHDR or IDAT".into());
    }

    let bpp: usize = match color_type {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        other => return Err(format!("unsupported PNG color_type {other}")),
    };
    let stride = (width as usize) * bpp;
    let expected = (stride + 1).checked_mul(height as usize).ok_or("PNG overflow")?;
    if expected > MAX_PNG_BYTES {
        return Err("PNG exceeds safety limit".into());
    }

    let raw = zlib_decompress(&idat, expected)?;
    if raw.len() < expected {
        return Err("truncated decompressed PNG scanlines".into());
    }

    let mut prev = vec![0u8; stride];
    let mut cur = vec![0u8; stride];
    let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);

    for y in 0..(height as usize) {
        let row_off = y * (stride + 1);
        let filter = raw[row_off];
        let src = &raw[row_off + 1..row_off + 1 + stride];
        match filter {
            0 => cur.copy_from_slice(src),
            1 => {
                for x in 0..stride {
                    let a = if x >= bpp { cur[x - bpp] } else { 0 };
                    cur[x] = src[x].wrapping_add(a);
                }
            }
            2 => {
                for x in 0..stride {
                    cur[x] = src[x].wrapping_add(prev[x]);
                }
            }
            3 => {
                for x in 0..stride {
                    let a = if x >= bpp { cur[x - bpp] as u16 } else { 0 };
                    let b = prev[x] as u16;
                    cur[x] = src[x].wrapping_add(((a + b) >> 1) as u8);
                }
            }
            4 => {
                for x in 0..stride {
                    let a = if x >= bpp { cur[x - bpp] } else { 0 };
                    let b = prev[x];
                    let c = if x >= bpp { prev[x - bpp] } else { 0 };
                    cur[x] = src[x].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            f => return Err(format!("unsupported PNG filter {f}")),
        }

        match color_type {
            0 => {
                for &g in &cur {
                    rgba.extend_from_slice(&[g, g, g, 255]);
                }
            }
            2 => {
                for px in cur.chunks_exact(3) {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
            3 => {
                for &idx in &cur {
                    let c = palette.get(idx as usize).copied().unwrap_or([255, 0, 255]);
                    rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
                }
            }
            4 => {
                for px in cur.chunks_exact(2) {
                    rgba.extend_from_slice(&[px[0], px[0], px[0], px[1]]);
                }
            }
            6 => rgba.extend_from_slice(&cur),
            _ => unreachable!(),
        }
        prev.copy_from_slice(&cur);
    }

    Ok(Texture2D { width, height, rgba })
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let ia = a as i32;
    let ib = b as i32;
    let ic = c as i32;
    let p = ia + ib - ic;
    let pa = (p - ia).abs();
    let pb = (p - ib).abs();
    let pc = (p - ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

const fn make_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut n = 0usize;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[n] = c;
        n += 1;
    }
    t
}

const CRC_TABLE: [u32; 256] = make_crc_table();

fn write_png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in kind.iter().chain(data.iter()) {
        crc = CRC_TABLE[((crc ^ byte as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for chunk in data.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

// ============================================================================
// Pure-Rust RFC 1951 DEFLATE Encoder (LZ77 + Fixed Huffman, BTYPE=01)
// ============================================================================

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

struct BitWriter {
    out: Vec<u8>,
    bit_buf: u64,
    bit_cnt: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self { out: Vec::with_capacity(cap), bit_buf: 0, bit_cnt: 0 }
    }
    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        self.bit_buf |= (val as u64) << self.bit_cnt;
        self.bit_cnt += n;
        while self.bit_cnt >= 8 {
            self.out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
        }
    }
    #[inline]
    fn write_huff(&mut self, code: u32, bits: u32) {
        // Huffman codes are transmitted MSB-first in DEFLATE (1-cycle hardware RBIT!)
        let rev = code.reverse_bits() >> (32 - bits);
        self.write_bits(rev, bits);
    }
    fn write_fixed_litlen(&mut self, sym: u16) {
        if sym <= 143 {
            self.write_huff(0x30 + sym as u32, 8);
        } else if sym <= 255 {
            self.write_huff(0x190 + (sym - 144) as u32, 9);
        } else if sym <= 279 {
            self.write_huff((sym - 256) as u32, 7);
        } else {
            self.write_huff(0xC0 + (sym - 280) as u32, 8);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.bit_cnt > 0 {
            self.out.push((self.bit_buf & 0xFF) as u8);
        }
        self.out
    }
}

fn zlib_compress_fixed(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(data.len() / 2 + 32);
    // Zlib header: CMF=0x78 (DEFLATE, 32K window), FLG=0x01 (check bits valid)
    bw.out.push(0x78);
    bw.out.push(0x01);

    // Single final fixed-Huffman block: BFINAL=1, BTYPE=01
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);

    const HASH_SIZE: usize = 1 << 15;
    let mut head = vec![u32::MAX; HASH_SIZE];
    let n = data.len();
    let mut i = 0usize;

    #[inline]
    fn hash3(b: &[u8], idx: usize) -> usize {
        let v = ((b[idx] as usize) << 16) ^ ((b[idx + 1] as usize) << 8) ^ (b[idx + 2] as usize);
        ((v.wrapping_mul(0x1E35_A7BD)) >> 17) & (HASH_SIZE - 1)
    }

    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;

        if i + 3 <= n {
            let h = hash3(data, i);
            let prev = head[h];
            head[h] = i as u32;

            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist <= 32768 {
                    let max_l = (n - i).min(258);
                    let mut l = 0usize;
                    while l < max_l && data[p + l] == data[i + l] {
                        l += 1;
                    }
                    if l >= 3 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }

        if best_len >= 3 {
            // Emit length symbol
            let mut l_code = 0usize;
            while l_code + 1 < 29 && LEN_BASE[l_code + 1] as usize <= best_len {
                l_code += 1;
            }
            bw.write_fixed_litlen(257 + l_code as u16);
            let le = LEN_EXTRA[l_code];
            if le > 0 {
                bw.write_bits((best_len - LEN_BASE[l_code] as usize) as u32, le as u32);
            }
            // Emit distance symbol (5-bit fixed MSB-first)
            let mut d_code = 0usize;
            while d_code + 1 < 30 && DIST_BASE[d_code + 1] as usize <= best_dist {
                d_code += 1;
            }
            bw.write_huff(d_code as u32, 5);
            let de = DIST_EXTRA[d_code];
            if de > 0 {
                bw.write_bits((best_dist - DIST_BASE[d_code] as usize) as u32, de as u32);
            }
            // Update hash for skipped positions (up to 8 entries for speed)
            let end_skip = (i + best_len).min(n.saturating_sub(2));
            for j in (i + 1)..end_skip.min(i + 9) {
                head[hash3(data, j)] = j as u32;
            }
            i += best_len;
        } else {
            bw.write_fixed_litlen(data[i] as u16);
            i += 1;
        }
    }

    // End-of-block symbol (256)
    bw.write_fixed_litlen(256);
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

// ============================================================================
// Pure-Rust RFC 1951 DEFLATE Decoder (Stored, Fixed & Dynamic Huffman)
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }
    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err("unexpected EOF in DEFLATE stream".into());
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }
    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }
    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
    fn read_u16_aligned(&mut self) -> Result<u16, String> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            if l as usize >= 16 {
                return Err("invalid Huffman code length".into());
            }
            if l > 0 {
                counts[l as usize] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for b in 1..16 {
            offsets[b] = total;
            total += counts[b] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                symbols[offsets[l as usize]] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in DEFLATE".into())
    }
}

fn zlib_decompress(zlib: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
    if zlib.len() < 6 {
        return Err("truncated zlib stream".into());
    }
    let cmf = zlib[0];
    let flg = zlib[1];
    if (cmf & 0x0F) != 8 || (((cmf as u16) << 8 | flg as u16) % 31) != 0 {
        return Err("invalid zlib header".into());
    }
    let start = if (flg & 0x20) != 0 { 6 } else { 2 };
    if start >= zlib.len() {
        return Err("truncated zlib data".into());
    }

    let mut br = BitReader::new(&zlib[start..]);
    let mut out = Vec::with_capacity(max_out.min(1024 * 1024));

    let fixed_lit = {
        let mut lens = vec![0u8; 288];
        for l in &mut lens[0..144] { *l = 8; }
        for l in &mut lens[144..256] { *l = 9; }
        for l in &mut lens[256..280] { *l = 7; }
        for l in &mut lens[280..288] { *l = 8; }
        HuffTable::from_lengths(&lens)?
    };
    let fixed_dist = HuffTable::from_lengths(&[5u8; 32])?;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let len = br.read_u16_aligned()? as usize;
                let nlen = br.read_u16_aligned()?;
                if (len as u16) != !nlen {
                    return Err("corrupt stored DEFLATE block".into());
                }
                if out.len() + len > max_out + 65536 {
                    return Err("DEFLATE output exceeds limit".into());
                }
                for _ in 0..len {
                    out.push(br.read_bits(8)? as u8);
                }
            }
            1 => decode_huff_block(&mut br, &fixed_lit, &fixed_dist, &mut out, max_out)?,
            2 => {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                const CL_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tab = HuffTable::from_lengths(&cl_lens)?;
                let mut all_lens = Vec::with_capacity(hlit + hdist);
                while all_lens.len() < hlit + hdist {
                    let sym = cl_tab.decode(&mut br)?;
                    match sym {
                        0..=15 => all_lens.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *all_lens.last().ok_or("bad repeat in DEFLATE")?;
                            for _ in 0..rep { all_lens.push(prev); }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep { all_lens.push(0); }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep { all_lens.push(0); }
                        }
                        _ => return Err("invalid code-length symbol".into()),
                    }
                }
                if all_lens.len() < hlit + hdist {
                    return Err("short Huffman length table".into());
                }
                let lit_tab = HuffTable::from_lengths(&all_lens[..hlit])?;
                let dist_tab = HuffTable::from_lengths(&all_lens[hlit..hlit + hdist])?;
                decode_huff_block(&mut br, &lit_tab, &dist_tab, &mut out, max_out)?;
            }
            _ => return Err("invalid DEFLATE block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

fn decode_huff_block(
    br: &mut BitReader,
    lit: &HuffTable,
    dist: &HuffTable,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), String> {
    loop {
        let sym = lit.decode(br)?;
        if sym < 256 {
            if out.len() > max_out + 65536 {
                return Err("DEFLATE output exceeds limit".into());
            }
            out.push(sym as u8);
        } else if sym == 256 {
            break;
        } else {
            let l_idx = (sym - 257) as usize;
            if l_idx >= 29 {
                return Err("invalid length symbol".into());
            }
            let length = LEN_BASE[l_idx] as usize + br.read_bits(LEN_EXTRA[l_idx] as u32)? as usize;
            let d_idx = dist.decode(br)? as usize;
            if d_idx >= 30 {
                return Err("invalid distance symbol".into());
            }
            let distance = DIST_BASE[d_idx] as usize + br.read_bits(DIST_EXTRA[d_idx] as u32)? as usize;
            if distance == 0 || distance > out.len() {
                return Err("invalid LZ77 back-reference distance".into());
            }
            if out.len() + length > max_out + 65536 {
                return Err("DEFLATE output exceeds limit".into());
            }
            for _ in 0..length {
                let b = out[out.len() - distance];
                out.push(b);
            }
        }
    }
    Ok(())
}
