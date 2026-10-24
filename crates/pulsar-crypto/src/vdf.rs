//! A Sloth verifiable delay function (Lenstra and Wesolowski, 2015) over the Mersenne prime
//! p = 2^127 − 1, for the orbit beacon.
//!
//! Each step is a modular square root. Because p ≡ 3 (mod 4), a root is x^((p+1)/4) =
//! x^(2^125): 125 sequential squarings to evaluate, one squaring to check. Exactly one of x and
//! −x is a square, so a step takes the root of whichever is, and the root's parity records
//! which: an even root came from x, an odd one from −x. That makes every step a permutation,
//! so the output is unique and verification runs the steps backwards.
//!
//! Sequentiality is a conjecture: no known method takes square roots modulo a prime much
//! faster than exponentiation, but faster hardware shortens the delay by its speedup.

const P: u128 = (1 << 127) - 1;

fn reduce(x: u128) -> u128 {
    let r = (x & P) + (x >> 127);
    if r >= P { r - P } else { r }
}

/// a·b mod p for a, b < p: the 254-bit product folds as hi·2^127 + lo ≡ hi + lo.
fn mul(a: u128, b: u128) -> u128 {
    let (a0, a1) = (a as u64 as u128, a >> 64);
    let (b0, b1) = (b as u64 as u128, b >> 64);
    let (lo, mid, hi) = (a0 * b0, a0 * b1 + a1 * b0, a1 * b1);
    // product = hi·2^128 + mid·2^64 + lo, with mid < 2^128 since a1, b1 < 2^63.
    let (low, carry) = lo.overflowing_add(mid << 64);
    let high = hi + (mid >> 64) + carry as u128;
    // 2^128 ≡ 2 (mod p): product ≡ 2·high + low.
    reduce(reduce(high << 1) + reduce(low))
}

fn neg(x: u128) -> u128 {
    if x == 0 { 0 } else { P - x }
}

/// Root of x or of −x, whichever is a square, with the parity marking which.
fn step(x: u128) -> u128 {
    let mut r = x;
    for _ in 0..125 {
        r = mul(r, r);
    }
    let from_x = mul(r, r) == x;
    let other = neg(r);
    // Even root ↔ x was the square.
    let even = if r.is_multiple_of(2) { r } else { other };
    if from_x { even } else { neg(even) }
}

/// The inverse of `step`: one squaring.
fn unstep(y: u128) -> u128 {
    let sq = mul(y, y);
    if y.is_multiple_of(2) { sq } else { neg(sq) }
}

/// Map a seed into the field, away from the fixed points 0 and 1.
fn start(seed: &[u8; 32]) -> u128 {
    let x = reduce(u128::from_le_bytes(seed[..16].try_into().unwrap()) & P);
    x.max(2)
}

/// Each step also adds its index, so no orbit of the permutation repeats within a run.
fn tweak(x: u128, i: u64) -> u128 {
    reduce(x + i as u128 + 1)
}

fn untweak(x: u128, i: u64) -> u128 {
    reduce(x + P - (i as u128 + 1))
}

/// Evaluate `steps` sequential square roots from `seed`; the output is 16 bytes.
pub fn evaluate(seed: &[u8; 32], steps: u64) -> [u8; 16] {
    let x = (0..steps).fold(start(seed), |x, i| step(tweak(x, i)));
    x.to_le_bytes()
}

/// Check an output by running the steps backwards: one squaring each.
pub fn verify(seed: &[u8; 32], steps: u64, output: &[u8; 16]) -> bool {
    let y = u128::from_le_bytes(*output);
    if y >= P {
        return false;
    }
    (0..steps).rev().fold(y, |x, i| untweak(unstep(x), i)) == start(seed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_multiplication_matches_wide_arithmetic() {
        // Against a slow reference: double-and-add mod p.
        let mulmod = |a: u128, mut b: u128| {
            let (mut acc, mut x) = (0u128, a);
            while b > 0 {
                if b & 1 == 1 {
                    acc = reduce(acc + x);
                }
                x = reduce(x << 1);
                b >>= 1;
            }
            acc
        };
        for (a, b) in [(2, 3), (P - 1, P - 1), (P - 2, 12345), (1 << 126, 1 << 126), (0x1234_5678_9abc_def0_1122_3344_5566_7788 % P, P - 99)] {
            assert_eq!(mul(a, b), mulmod(a, b), "{a} · {b}");
        }
    }

    #[test]
    fn a_step_is_a_permutation_and_unstep_inverts_it() {
        for x in [2u128, 3, 5, 1 << 100, P - 1, P - 2, 0x0bad_cafe_dead_beef_0123_4567_89ab_cdef] {
            assert_eq!(unstep(step(x)), x, "x = {x}");
        }
    }

    #[test]
    fn outputs_verify_and_tampering_fails() {
        let seed = [7u8; 32];
        let y = evaluate(&seed, 200);
        assert!(verify(&seed, 200, &y));
        assert!(!verify(&seed, 199, &y), "a different number of steps");
        assert!(!verify(&[8u8; 32], 200, &y), "a different seed");
        let mut bad = y;
        bad[0] ^= 1;
        assert!(!verify(&seed, 200, &bad));
        assert!(!verify(&seed, 200, &u128::MAX.to_le_bytes()), "out of the field");
    }
}
