use pulsar_node::sim::{Latency, Sim, SimConfig};

#[test]
fn seven_honest_nodes_finalize_agree_and_rotate_orbits() {
    let mut cfg = SimConfig::small(7);
    cfg.latency = Latency::Constant(50);
    cfg.duration_ms = 40_000;
    let mut sim = Sim::new(cfg);
    sim.run();
    let r = sim.report();
    println!("{}", serde_json::to_string_pretty(&r).unwrap());
    assert_eq!(r.safety_violations, 0);
    assert!(r.min_finalized_height > 50, "chain should make progress");
    assert!(r.finality_ms.p50 >= 150 && r.finality_ms.p50 <= 200, "3 hops of 50 ms");
    assert!(r.orbits_started >= 1);
    assert!(r.tickets_accepted > 0);
    assert!(r.checkpoints_dark_final > 0, "the dark jury should seal checkpoints");
}
