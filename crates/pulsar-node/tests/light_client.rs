use pulsar_node::light::{build_handoff, tx_proof, LightClient};
use pulsar_node::sim::{Sim, SimConfig};
use pulsar_node::types::{committee_digest, encode, Absent, Tx};

#[test]
fn light_client_follows_handoffs_and_checks_payments_and_work() {
    let mut cfg = SimConfig::small(5);
    cfg.duration_ms = 75_000; // ~3 orbits at ~6.6 views/s
    let mut sim = Sim::new(cfg);
    sim.run();
    let node = &sim.nodes[0];
    let mut lc = LightClient::from_genesis(&sim.genesis);
    let certs: Vec<_> = node.handoff_certs.values().cloned().collect();
    assert!(certs.len() >= 2, "nodes should have formed handoff certificates");
    for c in &certs {
        lc.follow(c).expect("valid handoff");
    }
    let sizes: Vec<usize> = certs.iter().map(|c| encode(c).len()).collect();
    println!("followed {} handoffs, bytes {}, per handoff {sizes:?}, absent {:?}", certs.len(), lc.bytes, certs.iter().map(|c| c.absent.len()).collect::<Vec<_>>());
    assert!(certs.iter().all(|c| c.absent.is_empty()), "with every validator online the whole committee signs");

    // Tampering with the next committee's digest breaks the signature.
    let mut bad = LightClient::from_genesis(&sim.genesis);
    let mut forged = certs[0].clone();
    forged.next.total += 1;
    assert!(bad.follow(&forged).is_err());

    // Claiming signers were absent shrinks the signed weight below 2/3 or breaks the key
    // subtraction; claiming a non-member is absent fails its Merkle path.
    let members = sim.nodes[0].ledger.committee(1).unwrap().members.clone();
    let tree = pulsar_node::types::committee_tree(&members);
    let mut padded = certs[0].clone();
    padded.absent.push(Absent { index: 0, member: members[0].clone(), path: tree.path(0) });
    assert!(LightClient::from_genesis(&sim.genesis).follow(&padded).is_err(), "a signer listed as absent breaks the key");
    let mut stranger = certs[0].clone();
    let mut outsider = members[1].clone();
    outsider.weight += 5;
    stranger.absent.push(Absent { index: 1, member: outsider, path: tree.path(1) });
    assert!(LightClient::from_genesis(&sim.genesis).follow(&stranger).is_err(), "an absent member must be in the committee");

    // A certificate built from too few signatures is not built at all.
    let few: std::collections::BTreeMap<u16, [u8; 96]> = std::collections::BTreeMap::new();
    assert!(build_handoff(1, &members, certs[0].next, certs[0].ticket_root, &few).is_none());

    // Rollback and rogue keys are refused when skipping.
    let committee = |o: u64| sim.nodes[0].ledger.committee(o).unwrap().members.clone();
    let mut skipper = LightClient::from_genesis(&sim.genesis);
    for c in &certs {
        skipper.follow(c).unwrap();
    }
    let last = certs.last().unwrap().clone();
    let trusted = committee(skipper.orbit);
    assert!(skipper.skip(&trusted, &committee(1), &certs[0]).is_err(), "older handoff must not roll the client back");
    let mut fresh = LightClient::from_genesis(&sim.genesis);
    fresh.follow(&certs[0]).unwrap();
    let mut rogue_prev = committee(2);
    rogue_prev[0].pk = pulsar_crypto::bls::Keypair::from_seed(b"rogue").pk;
    assert!(fresh.skip(&committee(2), &rogue_prev, &certs[1]).is_err(), "unregistered key must be refused");
    // A genuine skip from orbit 2 straight to the last handoff works.
    let skip_from = committee(2);
    assert_eq!(committee_digest(&skip_from), fresh.committee);
    assert!(fresh.skip(&skip_from, &committee(last.orbit), &last).is_ok());
    assert_eq!(fresh.orbit, skipper.orbit);

    // A payment in a finalized block of the client's current orbit.
    let (view, hash, _, _) = node.chain.iter().rev().find(|c| lc.history.contains_key(&sim.genesis.params.orbit_of(c.0)) && node.finalized_certs.contains_key(&c.0)).copied().expect("a finalized block in a verified orbit");
    let block = node.block(&hash).unwrap().clone();
    let cert = node.finalized_certs[&view].clone();
    let orbit = sim.genesis.params.orbit_of(view);
    let mut wrong = committee(orbit);
    wrong[0].weight += 1;
    assert!(!lc.verify_finality(&block.header, &cert, &wrong), "a member list must match the verified digest");
    assert!(lc.verify_finality(&block.header, &cert, &committee(orbit)));
    if let Some((i, tx)) = block.txs.iter().enumerate().find(|(_, t)| matches!(t, Tx::Transfer { .. })) {
        assert!(lc.verify_inclusion(&block.header, tx, i, block.txs.len(), &tx_proof(&block, i)));
    }

    // Work for the past: sample a ticket from an orbit whose root the client accepted.
    let (orbit, _) = lc.ticket_roots.iter().find(|(o, r)| *r != [0u8; 32] && node.ledger.tickets_in_orbit.contains_key(o)).copied().expect("an orbit with tickets");
    let count = node.ledger.tickets_in_orbit[&orbit].len();
    let (bytes, path) = node.ledger.ticket_proof(orbit, count / 2).unwrap();
    assert!(lc.sample_ticket(orbit, &bytes, count / 2, count, &path));
}
