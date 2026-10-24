//! BLS12-381 signatures (blst, min-pk: 48-byte keys, 96-byte signatures).
//!
//! Used for consensus votes, aggregate certificates, committee handoffs, and as a VRF:
//! BLS signatures are unique for a key and message, so H(sig) is a verifiable random value.

use blst::min_pk::{AggregatePublicKey, AggregateSignature, PublicKey, SecretKey, Signature};
use blst::BLST_ERROR;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

const DST: &[u8] = b"BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_NUL_";

pub type PkBytes = [u8; 48];
pub type SigBytes = [u8; 96];

#[derive(Clone)]
pub struct Keypair {
    sk: SecretKey,
    pub pk: PkBytes,
}

impl Keypair {
    /// Deterministic key from 32+ bytes of seed material. Devnet test keys only.
    pub fn from_seed(seed: &[u8]) -> Self {
        let mut ikm = [0u8; 32];
        ikm.copy_from_slice(&blake3::hash(seed).as_bytes()[..32]);
        let sk = SecretKey::key_gen(&ikm, b"pulsar devnet").expect("ikm is 32 bytes");
        let pk = sk.sk_to_pk().compress();
        Self { sk, pk }
    }

    pub fn sign(&self, msg: &[u8]) -> SigBytes {
        self.sk.sign(msg, DST, &[]).compress()
    }

    /// VRF output and proof: proof is the signature, output is its hash.
    pub fn vrf(&self, msg: &[u8]) -> ([u8; 32], SigBytes) {
        let proof = self.sign(msg);
        (vrf_output(&proof), proof)
    }
}

pub fn vrf_output(proof: &SigBytes) -> [u8; 32] {
    *blake3::Hasher::new_derive_key("pulsar v0 vrf output").update(proof).finalize().as_bytes()
}

/// Decompressing a key and checking its subgroup costs about as much as a signature check,
/// and nodes see the same few committee keys on every vote, so parsed keys are cached.
/// Bounded: cleared when full, so unknown keys can't grow it without limit.
const PK_CACHE_MAX: usize = 100_000;

fn pk_cache() -> &'static Mutex<HashMap<PkBytes, PublicKey>> {
    static CACHE: OnceLock<Mutex<HashMap<PkBytes, PublicKey>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn pk(bytes: &PkBytes) -> Option<PublicKey> {
    if let Some(p) = pk_cache().lock().unwrap().get(bytes) {
        return Some(*p);
    }
    let parsed = PublicKey::uncompress(bytes).ok().filter(|p| p.validate().is_ok())?;
    let mut cache = pk_cache().lock().unwrap();
    if cache.len() >= PK_CACHE_MAX {
        cache.clear();
    }
    cache.insert(*bytes, parsed);
    Some(parsed)
}

fn sig(bytes: &SigBytes) -> Option<Signature> {
    Signature::uncompress(bytes).ok()
}

pub fn verify(pk_bytes: &PkBytes, msg: &[u8], sig_bytes: &SigBytes) -> bool {
    match (pk(pk_bytes), sig(sig_bytes)) {
        (Some(p), Some(s)) => s.verify(true, msg, DST, &[], &p, false) == BLST_ERROR::BLST_SUCCESS,
        _ => false,
    }
}

pub fn verify_vrf(pk_bytes: &PkBytes, msg: &[u8], proof: &SigBytes) -> Option<[u8; 32]> {
    verify(pk_bytes, msg, proof).then(|| vrf_output(proof))
}

/// Sum of signatures. Parts are not subgroup-checked one by one: every aggregate is
/// subgroup-checked when it is verified, which is all a certificate needs.
pub fn aggregate(sigs: &[SigBytes]) -> Option<SigBytes> {
    let parsed: Vec<Signature> = sigs.iter().map(sig).collect::<Option<_>>()?;
    let refs: Vec<&Signature> = parsed.iter().collect();
    AggregateSignature::aggregate(&refs, false).ok().map(|a| a.to_signature().compress())
}

/// Sum of public keys: a committee's aggregate key, which a light client keeps instead of
/// the committee's member list.
pub fn aggregate_pks(pks: &[PkBytes]) -> Option<PkBytes> {
    let parsed: Vec<PublicKey> = pks.iter().map(pk).collect::<Option<_>>()?;
    let refs: Vec<&PublicKey> = parsed.iter().collect();
    AggregatePublicKey::aggregate(&refs, false).ok().map(|a| a.to_public_key().compress())
}

/// `total − Σ parts` in G1: the signers' key, from a committee's aggregate key and the keys
/// of the members that did not sign. The result is subgroup-checked when it is used.
pub fn subtract_pks(total: &PkBytes, parts: &[PkBytes]) -> Option<PkBytes> {
    use blst::{blst_p1, blst_p1_add_or_double, blst_p1_affine, blst_p1_cneg, blst_p1_compress, blst_p1_from_affine, blst_p1_uncompress};
    let point = |b: &PkBytes| -> Option<blst_p1> {
        let mut a = blst_p1_affine::default();
        let mut p = blst_p1::default();
        // SAFETY: `b` is 48 bytes, the compressed G1 size; outputs are owned locals.
        unsafe {
            if blst_p1_uncompress(&mut a, b.as_ptr()) != BLST_ERROR::BLST_SUCCESS {
                return None;
            }
            blst_p1_from_affine(&mut p, &a);
        }
        Some(p)
    };
    let mut acc = point(total)?;
    for part in parts {
        let mut neg = point(part)?;
        let prev = acc;
        // SAFETY: all pointers are to initialised owned points; no aliasing between in and out.
        unsafe {
            blst_p1_cneg(&mut neg, true);
            blst_p1_add_or_double(&mut acc, &prev, &neg);
        }
    }
    let mut out = [0u8; 48];
    // SAFETY: `out` has room for a compressed G1 point.
    unsafe { blst_p1_compress(out.as_mut_ptr(), &acc) };
    Some(out)
}

/// All `pks` signed the same `msg`; `agg` is their aggregate.
pub fn verify_aggregate(pks: &[PkBytes], msg: &[u8], agg: &SigBytes) -> bool {
    let parsed: Option<Vec<PublicKey>> = pks.iter().map(pk).collect();
    match (parsed, sig(agg)) {
        (Some(p), Some(s)) if !p.is_empty() => {
            let refs: Vec<&PublicKey> = p.iter().collect();
            s.fast_aggregate_verify(true, msg, DST, &refs) == BLST_ERROR::BLST_SUCCESS
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_verify_aggregate_and_vrf() {
        let keys: Vec<Keypair> = (0..5u8).map(|i| Keypair::from_seed(&[i; 8])).collect();
        let msg = b"view 7 block abc";
        let sigs: Vec<SigBytes> = keys.iter().map(|k| k.sign(msg)).collect();
        assert!(verify(&keys[0].pk, msg, &sigs[0]));
        assert!(!verify(&keys[1].pk, msg, &sigs[0]));
        let agg = aggregate(&sigs).unwrap();
        let pks: Vec<PkBytes> = keys.iter().map(|k| k.pk).collect();
        assert!(verify_aggregate(&pks, msg, &agg));
        assert!(!verify_aggregate(&pks[..4], msg, &agg));
        let all = aggregate_pks(&pks).unwrap();
        assert!(verify(&subtract_pks(&all, &[pks[4]]).unwrap(), msg, &aggregate(&sigs[..4]).unwrap()), "committee key minus the absent key verifies the signers");
        assert!(!verify(&subtract_pks(&all, &[pks[3]]).unwrap(), msg, &aggregate(&sigs[..4]).unwrap()));
        let (out, proof) = keys[2].vrf(b"jury 3");
        assert_eq!(verify_vrf(&keys[2].pk, b"jury 3", &proof), Some(out));
        assert_eq!(keys[2].vrf(b"jury 3").0, out, "VRF output is unique per key and message");
        assert!(verify_vrf(&keys[3].pk, b"jury 3", &proof).is_none());
    }
}
