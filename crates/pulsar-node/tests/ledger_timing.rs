use pulsar_node::ledger::{Grant, JobStatus, Ledger, LedgerEvent};
use pulsar_node::params::{devnet_genesis, identity, user_key, ChainParams, Genesis};
use pulsar_node::types::*;

fn genesis() -> Genesis {
    devnet_genesis(ChainParams::devnet(), 4, 2, |_| 10_000)
}

/// A finalized block as the ledger sees it: valid VRF for its view, any transactions.
fn block(g: &Genesis, l: &Ledger, view: u64, txs: Vec<Tx>) -> Block {
    let orbit = g.params.orbit_of(view);
    let proposer = (view % 4) as u16;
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
    let input_root = [9u8; 32];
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
