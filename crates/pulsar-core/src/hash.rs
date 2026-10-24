//! BLAKE3 helpers with explicit domain separation.

pub type Hash32 = [u8; 32];

/// Hash `parts` under a domain label so hashes from different roles never collide.
pub fn hash_parts(domain: &str, parts: &[&[u8]]) -> Hash32 {
    let mut h = blake3::Hasher::new_derive_key(domain);
    for p in parts {
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Deterministic byte stream keyed by `key`, labelled and indexed. The verifier calls this
/// for only the rows and columns it needs, which is what keeps ticket checks cheap.
pub fn xof(key: &Hash32, label: &[u8], index: u64, out: &mut [u8]) {
    xof_at(key, label, index, 0, out);
}

/// The same stream from byte `offset` on: BLAKE3 output seeks, so a verifier that needs one
/// chunk of a long row pays for that chunk only.
pub fn xof_at(key: &Hash32, label: &[u8], index: u64, offset: u64, out: &mut [u8]) {
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(label);
    h.update(&index.to_le_bytes());
    let mut reader = h.finalize_xof();
    reader.set_position(offset);
    reader.fill(out);
}

pub fn u32_stream(key: &Hash32, label: &[u8], index: u64, count: usize) -> Vec<u32> {
    let mut bytes = vec![0u8; count * 4];
    xof(key, label, index, &mut bytes);
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
