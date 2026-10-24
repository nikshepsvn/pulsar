//! Pulsar slice-ticket core: the useful-work puzzle and its cheap verifier.

pub mod hash;
pub mod matrix;
pub mod merkle;
pub mod mine_cpu;
pub mod noise;
pub mod params;
pub mod slice;
pub mod telescoped;
pub mod ticket;

pub use hash::Hash32;
pub use params::{NoiseKind, SliceParams};
pub use ticket::{verify, MinerJob, Ticket, VerifyError};
