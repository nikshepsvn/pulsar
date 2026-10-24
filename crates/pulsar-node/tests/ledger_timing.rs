use pulsar_node::ledger::{Grant, JobStatus, Ledger, LedgerEvent};
use pulsar_node::params::{devnet_genesis, identity, model_root, user_key, ChainParams, Genesis};
use pulsar_node::types::*;
use pulsar_core::matrix::{commit_b, sample_matrix};

/// The root a job's input must carry: its commitment to the input the seed expands.
fn input_root_of(g: &Genesis, input_seed: u64) -> Hash {
    commit_b(&sample_matrix(g.params.slice.n, input_seed), &g.params.slice).root()
}

fn genesis() -> Genesis {
    devnet_genesis(ChainParams::devnet(), 4, 2, |_| 10_000)
}

/// A finalized block as the ledger sees it: proposed by the view's leader, valid VRF, any
/// transactions.
fn block(g: &Genesis, l: &Ledger, view: u64, txs: Vec<Tx>) -> Block {
    let orbit = g.params.orbit_of(view);
    let proposer = l.leader(view).unwrap_or(0);
    let beacon = l.beacon(orbit).unwrap_or([0; 32]);
    let beacon_vrf = identity(proposer).key.sign(&beacon_vrf_message(orbit, view, &beacon));
    let header = Header { height: view, view, parent: [0; 32], parent_view: 0, proposer, tx_root: [0; 32], time_ms: view, beacon_vrf };
    Block { header, txs }
}

fn apply(g: &Genesis, l: &mut Ledger, view: u64, txs: Vec<Tx>) -> Vec<LedgerEvent> {
    let b = block(g, l, view, txs);
    l.apply_block(&b)
}

#[test]
fn committees_are_frozen_before_the_vrfs_that_pick_from_them() {
    let g = genesis();
    let mut l = Ledger::genesis(&g);
    let genesis_committee = l.committee(2).unwrap().members.clone();
    apply(&g, &mut l, 5, vec![]);
    // Gravity changes late in orbit 0 (as tickets in its last block would)...
    l.validators[1].grants.push(Grant { amount: 50_000, start: 0, span: 1_000_000 });
    apply(&g, &mut l, g.params.orbit_views, vec![]);
    // ...move committee(3), frozen at orbit 1's start, but not committee(2), whose beacon
    // mixes orbit 0's VRFs: that one was fixed before orbit 0 began.
    assert_eq!(l.committee(2).unwrap().members, genesis_committee);
    assert!(l.committee(3).unwrap().weight_of(1) > l.committee(2).unwrap().weight_of(1));
}

#[test]
fn routing_waits_for_later_vrfs_and_refunds_count_blocks_not_time() {
    let g = genesis();
    let mut l = Ledger::genesis(&g);
    let cpv = g.params.checkpoint_views;
    let poster = 4u32; // first user account after the four validators
    let input_root = input_root_of(&g, 1);
    let sig = user_key(poster).sign(&job_post_message(poster, 0, 0, 1_000, &input_root, 1));
    apply(&g, &mut l, 1, vec![Tx::JobPost { poster, nonce: 0, model: 0, fee: 1_000, input_root, input_seed: 1, sig }]);
    let job = job_id(poster, 0, &input_root);

    // A long gap with no blocks: many beats pass, but no new VRFs, so nothing is routed.
    let mut view = 30 * cpv;
    apply(&g, &mut l, view, vec![]);
    assert_eq!(l.jobs[&job].status, JobStatus::Open, "an empty stretch must delay routing, not decide it");

    // Half a checkpoint of later blocks, then the next beat routes it.
    for _ in 0..cpv / 2 {
        view += 1;
        apply(&g, &mut l, view, vec![]);
    }
    view = (view / cpv + 1) * cpv;
    apply(&g, &mut l, view, vec![]);
    assert!(matches!(l.jobs[&job].status, JobStatus::Routed(_)));

    // Another long gap: one block jumps many checkpoints ahead, but only one block passed.
    view += 40 * cpv;
    apply(&g, &mut l, view, vec![]);
    assert!(matches!(l.jobs[&job].status, JobStatus::Routed(_)), "a stall must not refund a job its server never saw");

    // The refund comes after `job_timeout_blocks` finalized blocks.
    let balance = l.accounts[poster as usize].balance;
    let mut refunded = false;
    for _ in 0..g.params.job_timeout_blocks {
        view += 1;
        refunded |= apply(&g, &mut l, view, vec![]).iter().any(|e| matches!(e, LedgerEvent::JobRefunded { .. }));
    }
    assert!(refunded);
    assert_eq!(l.jobs[&job].status, JobStatus::Refunded);
    assert_eq!(l.accounts[poster as usize].balance, balance + 1_000);
}

#[test]
fn a_slash_reaches_every_committee_that_is_frozen_but_not_yet_in_use() {
    let g = genesis();
    let mut l = Ledger::genesis(&g);
    let signed = |block: Hash| {
        let sig = identity(2).key.sign(&vote_message(VoteKind::Notarize, 3, &block));
        Vote { kind: VoteKind::Notarize, view: 3, block, voter: 2, sig }
    };
    let evidence = Tx::Evidence(Evidence::DoubleVote(signed([1; 32]), signed([2; 32])));
    let events = apply(&g, &mut l, 5, vec![evidence]);
    assert!(events.iter().any(|e| matches!(e, LedgerEvent::Slashed { validator: 2, .. })));
    // Orbit 0 is in use and orbit 1 may already be voting: both keep it, as before the
    // freeze. Orbit 2 was frozen early; it must not.
    assert!(l.committee(1).unwrap().index_of(2).is_some());
    assert!(l.committee(2).unwrap().index_of(2).is_none());
    assert_eq!(l.committee(2).unwrap().total, 30_000);
}

/// Finalize every view in `views` except those `absent` was due to lead; returns how many
/// it missed and who proposed the blocks that were finalized.
fn run_without(g: &Genesis, l: &mut Ledger, views: std::ops::Range<u64>, absent: ValidatorId) -> (u32, Vec<ValidatorId>) {
    let (mut missed, mut proposers) = (0, Vec::new());
    for v in views {
        if l.leader(v) == Some(absent) {
            missed += 1;
            continue;
        }
        proposers.push(block(g, l, v, vec![]).header.proposer);
        apply(g, l, v, vec![]);
    }
    (missed, proposers)
}

#[test]
fn leaders_of_skipped_views_are_benched_longer_for_each_strike() {
    let g = genesis();
    let mut l = Ledger::genesis(&g);
    let cpv = g.params.checkpoint_views;
    let x = l.leader(3).unwrap();
    // x is offline for the first two checkpoints, which have no bench yet: every view it
    // is due to lead is skipped. One outage, one strike.
    let (missed, _) = run_without(&g, &mut l, 1..2 * cpv, x);
    assert!(missed >= 2);
    assert_eq!(l.strikes[x as usize], 1);
    // Benched for `bench_checkpoints` after its last miss, though back online.
    let back = |l: &Ledger| l.last_miss[x as usize].unwrap() / cpv + (g.params.bench_checkpoints << (l.strikes[x as usize] - 1)) + 2;
    let first_return = back(&l);
    for k in 2..first_return {
        let (_, led) = run_without(&g, &mut l, k * cpv..(k + 1) * cpv, ValidatorId::MAX);
        assert!(!led.contains(&x) && l.benches[&k].contains(&x), "x led in checkpoint {k}");
    }
    assert!(!l.benches[&first_return].contains(&x));
    // It fails again on its return: a second strike, twice as long out.
    let mut k = first_return;
    while run_without(&g, &mut l, k * cpv..(k + 1) * cpv, x).0 == 0 {
        assert!(k < first_return + 10, "x was never due to lead");
        k += 1;
    }
    // Still offline through the checkpoint the bench lags behind: the same episode.
    run_without(&g, &mut l, (k + 1) * cpv..(k + 2) * cpv, x);
    assert_eq!(l.strikes[x as usize], 2);
    let second_return = back(&l);
    assert!(second_return - k >= 2 * g.params.bench_checkpoints);
    for k in k + 2..second_return {
        let (_, led) = run_without(&g, &mut l, k * cpv..(k + 1) * cpv, ValidatorId::MAX);
        assert!(!led.contains(&x), "x led in checkpoint {k}");
    }
    // Leading a finalized block again clears its record.
    let mut k = second_return;
    while !run_without(&g, &mut l, k * cpv..(k + 1) * cpv, ValidatorId::MAX).1.contains(&x) {
        assert!(k < second_return + 10, "x never led again");
        k += 1;
    }
    assert_eq!(l.strikes[x as usize], 0);
}

/// Two whitelisted models; every validator serves both at genesis.
fn two_models() -> Genesis {
    let mut g = genesis();
    g.models.push(model_root(1, &g.params.slice));
    g
}

fn declare(validator: u16, seq: u64, models: Vec<u32>) -> Tx {
    let sig = identity(validator).key.sign(&serve_models_message(validator, seq, &models));
    Tx::ServeModels { validator, seq, models, sig }
}

fn post(g: &Genesis, poster: AccountId, nonce: u64, model: u32) -> (Tx, Hash) {
    let input_seed = nonce + 1;
    let input_root = input_root_of(g, input_seed);
    let sig = user_key(poster).sign(&job_post_message(poster, nonce, model, 1_000, &input_root, input_seed));
    (Tx::JobPost { poster, nonce, model, fee: 1_000, input_root, input_seed, sig }, job_id(poster, nonce, &input_root))
}

/// Finalize empty blocks from `view` until `stop` returns true for an event (at most `max`).
fn run_until(g: &Genesis, l: &mut Ledger, view: &mut u64, max: u64, stop: impl Fn(&LedgerEvent) -> bool) -> bool {
    for _ in 0..max {
        *view += 1;
        if apply(g, l, *view, vec![]).iter().any(&stop) {
            return true;
        }
    }
    false
}

#[test]
fn a_job_goes_only_to_a_server_that_serves_its_model() {
    let g = two_models();
    let mut l = Ledger::genesis(&g);
    apply(&g, &mut l, 1, vec![declare(0, 1, vec![0]), declare(1, 1, vec![0]), declare(2, 1, vec![0]), declare(3, 1, vec![1])]);
    let (post1, job1) = post(&g, 4, 0, 1);
    let (post0, job0) = post(&g, 4, 1, 0);
    apply(&g, &mut l, 2, vec![post1, post0]);
    let mut view = 2;
    assert!(run_until(&g, &mut l, &mut view, 100, |e| matches!(e, LedgerEvent::JobRouted { .. })));
    assert_eq!(l.jobs[&job1].status, JobStatus::Routed(3), "only validator 3 serves model 1");
    assert!(matches!(l.jobs[&job0].status, JobStatus::Routed(s) if s != 3));
    // A replayed or out-of-order declaration changes nothing.
    let events = apply(&g, &mut l, view + 1, vec![declare(3, 1, vec![0, 1])]);
    assert!(events.iter().any(|e| matches!(e, LedgerEvent::TxRejected { reason } if reason.contains("stale"))));
    assert_eq!(l.validators[3].serves, vec![1]);
}

#[test]
fn a_job_nobody_serves_is_refunded_and_a_lapsing_server_is_benched() {
    let g = two_models();
    let mut l = Ledger::genesis(&g);
    apply(&g, &mut l, 1, vec![declare(0, 1, vec![0]), declare(1, 1, vec![0]), declare(2, 1, vec![0]), declare(3, 1, vec![1])]);
    // Validator 3 is routed a model-1 job and never commits: refunded, and 3 sits out.
    let (tx, job) = post(&g, 4, 0, 1);
    apply(&g, &mut l, 2, vec![tx]);
    let mut view = 2;
    assert!(run_until(&g, &mut l, &mut view, 100, |e| matches!(e, LedgerEvent::JobRouted { .. })));
    assert!(run_until(&g, &mut l, &mut view, g.params.job_timeout_blocks + 1, |e| matches!(e, LedgerEvent::JobRefunded { .. })));
    assert_eq!(l.jobs[&job].status, JobStatus::Refunded);
    assert!(l.validators[3].routing_bench_until > l.next_beat);
    // With its only server benched, the next model-1 job finds nobody and is refunded.
    let balance = l.accounts[4].balance;
    let (tx, job) = post(&g, 4, 1, 1);
    view += 1;
    apply(&g, &mut l, view, vec![tx]);
    let routed = run_until(&g, &mut l, &mut view, g.params.job_timeout_blocks + 40, |e| matches!(e, LedgerEvent::JobRouted { .. }));
    assert!(!routed, "a benched server is not routed jobs");
    assert_eq!(l.jobs[&job].status, JobStatus::Refunded);
    assert_eq!(l.accounts[4].balance, balance);
}

#[test]
fn a_declaration_takes_effect_two_checkpoints_after_inclusion() {
    // The leader of the block before a routing beat knows that beat's randomness, so a
    // declaration it includes must not change who is eligible at that beat.
    let g = two_models();
    let mut l = Ledger::genesis(&g);
    apply(&g, &mut l, 1, vec![declare(3, 1, vec![1])]);
    // Beats run before a block's transactions: the declaration's checkpoint's beat has run.
    let effective = l.next_beat + 1;
    assert_eq!(l.validators[3].serves, vec![0, 1], "not yet");
    let mut view = 1;
    while l.next_beat <= effective {
        view += 1;
        apply(&g, &mut l, view, vec![]);
        if l.next_beat <= effective {
            assert_eq!(l.validators[3].serves, vec![0, 1], "not before the second beat after it");
        }
    }
    assert_eq!(l.validators[3].serves, vec![1]);
    assert!(l.validators[3].pending_serves.is_empty());
}

#[test]
fn a_later_declaration_cannot_cancel_a_pending_one() {
    // The leader before the beat where a declaration takes effect knows that beat's
    // randomness; replacing the pending declaration then would choose, at the last moment,
    // whether it applies.
    let g = two_models();
    let mut l = Ledger::genesis(&g);
    apply(&g, &mut l, 1, vec![declare(3, 1, vec![1])]);
    let effective = l.next_beat + 1;
    let mut view = 1;
    // The last view before the beat that applies the first declaration.
    while g.params.checkpoint_of(view + 2) < effective {
        view += 1;
        apply(&g, &mut l, view, vec![]);
    }
    view += 1;
    apply(&g, &mut l, view, vec![declare(3, 2, vec![0])]);
    assert_eq!(l.next_beat, effective, "the beat hasn't run yet");
    view += 1;
    apply(&g, &mut l, view, vec![]);
    assert_eq!(l.validators[3].serves, vec![1], "the first declaration still takes effect");
    while !l.validators[3].pending_serves.is_empty() && view < 200 {
        view += 1;
        apply(&g, &mut l, view, vec![]);
    }
    assert_eq!(l.validators[3].serves, vec![0], "then the second");
}

#[test]
fn a_job_whose_input_does_not_match_its_root_burns_the_fee() {
    // Otherwise a poster could have honest servers benched for a job nobody can serve.
    let g = genesis();
    let mut l = Ledger::genesis(&g);
    let (poster, bogus) = (4, [7u8; 32]);
    let sig = user_key(poster).sign(&job_post_message(poster, 0, 0, 1_000, &bogus, 1));
    let (balance, burned) = (l.accounts[poster as usize].balance, l.burned);
    let events = apply(&g, &mut l, 1, vec![Tx::JobPost { poster, nonce: 0, model: 0, fee: 1_000, input_root: bogus, input_seed: 1, sig }]);
    assert!(events.iter().any(|e| matches!(e, LedgerEvent::TxRejected { reason } if reason.contains("fee burned"))));
    assert!(l.jobs.is_empty());
    assert_eq!(l.accounts[poster as usize].balance, balance - 1_000);
    assert_eq!(l.burned, burned + 1_000);
}
