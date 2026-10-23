use pulsar_node::light::{tx_proof, LightClient};
use pulsar_node::sim::{Sim, SimConfig};
use pulsar_node::types::{encode, Tx};

#[test]
fn light_client_follows_handoffs_and_checks_payments_and_work() {
    let mut cfg = SimConfig::small(5);
    cfg.duration_ms = 75_000; // ~3 orbits at ~6.6 views/s
    let mut sim = Sim::new(cfg);
    sim.run();
    let node = &sim.nodes[0];
    let mut lc = LightClient::from_genesis(&sim.genesis);
    let certs: Vec<_> = node.handoff_certs.values().cloned().collect();
    assert!(!certs.is_empty(), "nodes should have formed handoff certificates");
    for c in &certs {
        lc.follow(c).expect("valid handoff");
    }
    println!("followed {} handoffs, bytes {}, per handoff {:?}", certs.len(), lc.bytes, certs.iter().map(|c| encode(c).len()).collect::<Vec<_>>());

    // Tampered handoff is rejected.
    let mut bad = LightClient::from_genesis(&sim.genesis);
    let mut forged = certs[0].clone();
    forged.next[0].weight += 1;
    assert!(bad.follow(&forged).is_err());

    // Rollback and rogue keys are refused when skipping.
    let mut skipper = LightClient::from_genesis(&sim.genesis);
    for c in &certs {
        skipper.follow(c).unwrap();
    }
    assert!(skipper.skip(&certs[0].next, &certs[0]).is_err(), "older handoff must not roll the client back");
    let mut rogue_prev = certs[1].next.clone();
    rogue_prev[0].pk = pulsar_crypto::bls::Keypair::from_seed(b"rogue").pk;
    let mut fresh = LightClient::from_genesis(&sim.genesis);
    fresh.follow(&certs[0]).unwrap();
    assert!(fresh.skip(&rogue_prev, &certs[1]).is_err(), "unregistered key must be refused");

    // A payment in a finalized block of the client's current orbit.
    let (view, hash, _, _) = node.chain.iter().rev().find(|c| lc.history.contains_key(&sim.genesis.params.orbit_of(c.0)) && node.finalized_certs.contains_key(&c.0)).copied().expect("a finalized block in a verified orbit");
    let block = node.block(&hash).unwrap().clone();
    let cert = node.finalized_certs[&view].clone();
    assert!(lc.verify_finality(&block.header, &cert));
    if let Some((i, tx)) = block.txs.iter().enumerate().find(|(_, t)| matches!(t, Tx::Transfer { .. })) {
        assert!(lc.verify_inclusion(&block.header, tx, i, block.txs.len(), &tx_proof(&block, i)));
    }

    // Work for the past: sample a ticket from an orbit whose root the client accepted.
    let (orbit, _) = lc.ticket_roots.iter().find(|(o, r)| *r != [0u8; 32] && node.ledger.tickets_in_orbit.contains_key(o)).copied().expect("an orbit with tickets");
    let count = node.ledger.tickets_in_orbit[&orbit].len();
    let (bytes, path) = node.ledger.ticket_proof(orbit, count / 2).unwrap();
    assert!(lc.sample_ticket(orbit, &bytes, count / 2, count, &path));
}
