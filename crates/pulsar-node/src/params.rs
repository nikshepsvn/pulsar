//! Chain parameters, devnet identities and genesis.
//!
//! Devnet keys are derived from fixed seeds so every process agrees on genesis. They are
//! throwaway test keys that never hold anything of value: not wallets.

use crate::types::{AccountId, Hash, ValidatorId};
use pulsar_core::{NoiseKind, SliceParams};
use pulsar_crypto::bls::{Keypair, PkBytes};
use pulsar_crypto::line::{hash_to_scalar, id_commitment};
use pulsar_crypto::Scalar;
use serde::{Deserialize, Serialize};
use serde_big_array::BigArray;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChainParams {
    /// Views per orbit (the slow clock).
    pub orbit_views: u64,
    /// Views per jury checkpoint.
    pub checkpoint_views: u64,
    /// Blocks over which a ticket reward vests (gravity decays to zero over this span).
    pub vesting_blocks: u64,
    pub ticket_reward: u64,
    pub genesis_gravity: u64,
    /// Tickets the difficulty controller aims for per orbit, network-wide.
    pub tickets_per_orbit: u64,
    pub initial_target: u64,
    /// Expected jury seats per checkpoint (λ) and the quorum as a fraction of λ.
    pub jury_lambda: f64,
    pub jury_quorum_frac: f64,
    /// Fraction of a job fee burned (β) and the bonus paid to a routed server.
    pub fee_burn: f64,
    pub job_bonus: u64,
    /// Finalized blocks after routing that a job may stay open before the fee is refunded.
    /// Counted in blocks, not time, so a stall can't refund a job its server never saw.
    pub job_timeout_blocks: u64,
    /// Verified jobs: blocks after the sketch during which a fraud proof can land, the
    /// server's bond as a multiple of the fee, and rows of C the chain audits itself.
    pub fraud_window_blocks: u64,
    /// Checkpoints a server sits out of job routing after letting a routed job lapse.
    pub routing_bench_checkpoints: u64,
    pub job_bond_per_fee: u64,
    pub job_audit_rows: usize,
    /// Base view timeout. A node doubles it (up to 8×) when a view it voted for fails to
    /// certify in time right after another failed view, and trims it 10% per notarized
    /// view, so it outgrows an unknown delay.
    pub view_timeout_ms: u64,
    /// Checkpoints a leader stays benched after a view it led was skipped (leader
    /// reputation), doubled for each further strike until it next leads a finalized block.
    pub bench_checkpoints: u64,
    pub min_block_ms: u64,
    pub max_txs_per_block: usize,
    /// Sequential steps of the beacon VDF. Its evaluation must outlast the window in which the
    /// last leaders of an orbit decide whether to withhold a block (about a view timeout), so
    /// they can't see the beacon either choice leads to, and fit inside one orbit, during
    /// which some node evaluates it and posts the output.
    pub vdf_steps: u64,
    pub slice: SliceParams,
}

impl ChainParams {
    /// Small parameters for a laptop devnet: 150-view orbits (~30 s at 200 ms views).
    pub fn devnet() -> Self {
        Self {
            orbit_views: 150,
            checkpoint_views: 15,
            vesting_blocks: 1500,
            ticket_reward: 1_000,
            genesis_gravity: 10_000,
            tickets_per_orbit: 40,
            initial_target: u64::MAX / 400,
            jury_lambda: 24.0,
            jury_quorum_frac: 0.66,
            fee_burn: 0.10,
            job_bonus: 50,
            job_timeout_blocks: 150,
            fraud_window_blocks: 30,
            routing_bench_checkpoints: 20,
            job_bond_per_fee: 2,
            job_audit_rows: 8,
            view_timeout_ms: 1_500,
            bench_checkpoints: 10,
            min_block_ms: 150,
            max_txs_per_block: 400,
            // About 3.2 s on one M3 core (pulsar-bench vdf): over twice the 1.5 s view timeout,
            // a ninth of a 30 s orbit.
            vdf_steps: 1 << 22,
            // s a multiple of 32 so the GPU miner tiles Construction T's correction layers.
            slice: SliceParams { n: 512, t: 64, r: 256, s: 288, noise: NoiseKind::PermPath },
        }
    }

    pub fn orbit_of(&self, view: u64) -> u64 {
        view / self.orbit_views
    }

    pub fn checkpoint_of(&self, view: u64) -> u64 {
        view / self.checkpoint_views
    }

    pub fn checkpoints_per_orbit(&self) -> u64 {
        self.orbit_views / self.checkpoint_views
    }
}

/// Everything a node knows about one devnet validator.
#[derive(Clone)]
pub struct Identity {
    pub id: ValidatorId,
    pub key: Keypair,
    /// Secret identity scalar for the jury line. Its hash is public; the scalar is not.
    pub juror_secret: Scalar,
    pub juror_commit: Hash,
    /// Miner identity bound into ticket seeds (hash of the validator key).
    pub miner_id: Hash,
}

pub fn identity(id: ValidatorId) -> Identity {
    let key = Keypair::from_seed(format!("pulsar devnet validator {id}").as_bytes());
    let juror_secret = hash_to_scalar("pulsar devnet juror secret", &[&id.to_le_bytes()]);
    Identity { id, juror_commit: id_commitment(&juror_secret), miner_id: miner_id(&key.pk), key, juror_secret }
}

pub fn miner_id(pk: &PkBytes) -> Hash {
    crate::types::hash_of("pulsar v0 miner id", &[pk])
}

pub fn user_key(account: AccountId) -> Keypair {
    Keypair::from_seed(format!("pulsar devnet user {account}").as_bytes())
}

/// STUB: one devnet-wide attester key replaces the zero-knowledge seal proof. The attester
/// checks a seal's private witness (VRF proof, weight, identity) and signs. Its key being
/// shared is what makes this a stub: it models a sound proof, it is not one.
pub fn attester() -> Keypair {
    Keypair::from_seed(b"pulsar devnet attester STUB")
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenesisValidator {
    pub id: ValidatorId,
    #[serde(with = "BigArray")]
    pub pk: PkBytes,
    pub juror_commit: Hash,
    pub miner_id: Hash,
    pub gravity: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GenesisAccount {
    pub id: AccountId,
    #[serde(with = "BigArray")]
    pub pk: PkBytes,
    pub balance: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Genesis {
    pub params: ChainParams,
    pub validators: Vec<GenesisValidator>,
    pub accounts: Vec<GenesisAccount>,
    /// Merkle roots of whitelisted model weight matrices (routed jobs must use one).
    pub models: Vec<Hash>,
    pub beacon: Hash,
}

/// Validators 0..n get `gravity_of(id)` genesis gravity; accounts 0..n are the validators'
/// own, then `users` extra funded test accounts follow.
pub fn devnet_genesis(params: ChainParams, n: u16, users: u32, gravity_of: impl Fn(u16) -> u64) -> Genesis {
    let validators: Vec<GenesisValidator> = (0..n)
        .map(|i| {
            let ident = identity(i);
            GenesisValidator { id: i, pk: ident.key.pk, juror_commit: ident.juror_commit, miner_id: ident.miner_id, gravity: gravity_of(i) }
        })
        .collect();
    let accounts = (0..n as u32 + users)
        .map(|a| {
            let pk = if a < n as u32 { identity(a as u16).key.pk } else { user_key(a).pk };
            GenesisAccount { id: a, pk, balance: 1_000_000 }
        })
        .collect();
    let beacon = crate::types::hash_of("pulsar v0 genesis beacon", &[&(n as u64).to_le_bytes()]);
    let models = vec![model_root(0, &params.slice)];
    Genesis { params, validators, accounts, models, beacon }
}

/// Weights of a whitelisted demo model (model `model`), as the A matrix of a job.
pub fn model_weights(model: u32, p: &SliceParams) -> Vec<i8> {
    pulsar_core::matrix::sample_matrix(p.n, 9_000 + model as u64)
}

/// Merkle root of the demo model's weights; routed jobs must commit to it.
pub fn model_root(model: u32, p: &SliceParams) -> Hash {
    pulsar_core::matrix::commit_a(&model_weights(model, p), p).root()
}
