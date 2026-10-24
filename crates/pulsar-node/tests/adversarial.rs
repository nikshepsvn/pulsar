use pulsar_node::node::Behavior;
use pulsar_node::sim::{Latency, Sim, SimConfig};

fn run(cfg: SimConfig) -> (Sim, pulsar_node::sim::SimReport) {
    let mut sim = Sim::new(cfg);
    sim.run();
    let r = sim.report();
    (sim, r)
}

#[test]
fn equivocating_minority_is_slashed_and_safety_holds() {
    let mut cfg = SimConfig::small(7);
    cfg.behaviors[3] = Behavior::Equivocate;
    cfg.duration_ms = 30_000;
    let (_, r) = run(cfg);
    println!("{}", serde_json::to_string_pretty(&r).unwrap());
    assert_eq!(r.safety_violations, 0);
    assert!(r.slashed.iter().any(|s| s.contains("validator: 3") && s.contains("consensus double vote")), "{:?}", r.slashed);
    assert!(r.min_finalized_height > 30);
}

#[test]
fn double_voting_juror_is_unmasked_and_slashed() {
    let mut cfg = SimConfig::small(7);
    cfg.behaviors[5] = Behavior::JurorDoubleVote;
    cfg.duration_ms = 35_000;
    let (_, r) = run(cfg);
    println!("{:?}", r.slashed);
    assert!(r.slashed.iter().any(|s| s.contains("validator: 5") && s.contains("unmasked")), "{:?}", r.slashed);
    assert_eq!(r.safety_violations, 0);
}

#[test]
fn silent_node_does_not_stop_the_chain() {
    let mut cfg = SimConfig::small(7);
    cfg.behaviors[2] = Behavior::Silent;
    cfg.latency = Latency::Uniform { min: 30, max: 90 };
    cfg.duration_ms = 30_000;
    let (sim, r) = run(cfg);
    let nullified: usize = sim.honest().iter().map(|i| sim.nodes[*i].metrics.nullified_views).sum();
    println!("height {} nullified {}", r.min_finalized_height, nullified);
    assert!(nullified > 0, "views led by the silent node must be nullified");
    assert!(r.min_finalized_height > 30);
    assert_eq!(r.safety_violations, 0);
}

#[test]
fn routed_jobs_settle_with_burn() {
    let mut cfg = SimConfig::small(5);
    cfg.users = 3;
    cfg.job_posts_per_s = vec![0.3, 0.3, 0.0];
    cfg.duration_ms = 40_000;
    let (sim, r) = run(cfg);
    let l = &sim.nodes[0].ledger;
    println!("settled {} burned {} jobs {}", r.jobs_settled, l.burned, l.jobs.len());
    assert!(r.jobs_settled > 0);
    assert!(l.burned > 0);
    // Routing waits two checkpoints and at least one block VRF after the post.
    let routed: Vec<_> = l.jobs.values().filter(|j| j.server.is_some()).collect();
    assert!(routed.iter().all(|j| j.routed_checkpoint >= j.posted_checkpoint + 2));
    let wait: Vec<u64> = routed.iter().map(|j| j.routed_checkpoint - j.posted_checkpoint).collect();
    println!("checkpoints from post to route: {wait:?}");
    assert!(wait.iter().all(|w| *w <= 3), "routing should take two checkpoints, not an orbit");
}

#[test]
fn a_lossy_network_stays_safe_and_live() {
    // 5% of all messages vanish: proposals are re-fetched, certificates arrive from many
    // peers, and stalled views re-send their nullify votes until they resolve.
    let mut cfg = SimConfig::small(7);
    cfg.latency = Latency::Uniform { min: 30, max: 90 };
    cfg.drop_rate = 0.05;
    cfg.duration_ms = 30_000;
    let (sim, r) = run(cfg);
    println!("dropped {} of {} messages, height {}, finality p50 {} p99 {}", sim.dropped, sim.dropped + sim.messages, r.min_finalized_height, r.finality_ms.p50, r.finality_ms.p99);
    assert!(sim.dropped > 1_000);
    assert_eq!(r.safety_violations, 0);
    assert!(r.min_finalized_height > 30, "the chain keeps finalizing with 5% loss");
}

#[test]
fn a_server_that_returns_a_wrong_product_is_caught_and_slashed() {
    // Validator 4 commits to products with one wrong entry; users check every row of what
    // they receive and post a fraud proof. Honest servers keep getting paid.
    let mut cfg = SimConfig::small(5);
    cfg.behaviors[4] = Behavior::WrongResult;
    cfg.users = 3;
    cfg.job_posts_per_s = vec![0.5, 0.5, 0.0];
    cfg.duration_ms = 60_000;
    let (sim, r) = run(cfg);
    let events = &sim.nodes[0].metrics.ledger_events;
    let frauds = events.iter().filter(|e| e.starts_with("JobFraud")).count();
    println!("settled {} frauds {frauds} reported {}", r.jobs_settled, sim.frauds_reported);
    assert!(frauds > 0, "the wrong product must be proven");
    assert!(events.iter().all(|e| !e.starts_with("JobFraud") || e.contains("server: 4")), "only the lying server");
    assert!(r.slashed.iter().any(|e| e.contains("validator: 4") && e.contains("wrong job result")));
    assert!(r.jobs_settled > 0, "honest servers are still paid");
    assert_eq!(r.safety_violations, 0);
}

#[test]
fn an_unworked_ticket_is_neither_kept_nor_relayed() {
    use pulsar_core::slice::{score, ticket_hash};
    use pulsar_core::ticket::MinerJob;
    use pulsar_node::node::{Node, Out};
    use pulsar_node::params::{devnet_genesis, identity, ChainParams};
    use pulsar_node::types::{Msg, Tx};

    let g = devnet_genesis(ChainParams::devnet(), 4, 0, |_| 10_000);
    let mut node = Node::new(0, &g, Behavior::Honest);
    node.start(0);
    // Validator 1 commits to all-zero inputs and claims a winning fold it never computed.
    let p = g.params.slice;
    let job = MinerJob::new(p, node.ledger.beacon(0).unwrap(), identity(1).miner_id, vec![0; p.n * p.n], vec![0; p.n * p.n]);
    let mut t = job.ticket(0, 0, 0);
    let target = node.ledger.targets[&0];
    t.fold = (0u32..).map(|k| (k, 1)).find(|f| score(&ticket_hash(&t.seed(), 0, 0, 0, *f)) < target).unwrap();
    let outs = node.submit_tx(10, Tx::Ticket { miner: 1, bytes: t.to_bytes() });
    assert!(!outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Tx(_)))), "an unworked ticket must not be relayed");
}

#[test]
fn routed_jobs_are_mined_and_only_their_correction_wins_tickets() {
    use pulsar_core::matrix::sample_matrix;
    use pulsar_core::telescoped::CorrTicket;
    use pulsar_core::ticket::{MinerJob, Ticket};
    use pulsar_node::params::identity;

    // Proof of useful work end to end: a routed job's multiply wins main and correction
    // tickets, and its server commits to the product of that same mining pass. Fallback
    // mining on beacon inputs, which produces nothing useful, wins main tickets only.
    let mut cfg = SimConfig::small(5);
    cfg.users = 3;
    cfg.job_posts_per_s = vec![0.3, 0.3, 0.0];
    cfg.duration_ms = 30_000;
    let (sim, r) = run(cfg);
    let l = &sim.nodes[0].ledger;
    let p = l.params.slice;
    let tickets: Vec<&Vec<u8>> = l.ticket_bytes.values().collect();
    let job_main = tickets.iter().filter(|b| Ticket::from_bytes(b, &p).is_some_and(|t| t.nonce == 0)).count();
    let fallback = tickets.iter().filter(|b| Ticket::from_bytes(b, &p).is_some_and(|t| t.nonce > 0)).count();
    let corr: Vec<CorrTicket> = tickets.iter().filter_map(|b| CorrTicket::from_bytes(b)).collect();
    println!("accepted: {fallback} fallback, {job_main} job main, {} job correction; {} jobs settled", corr.len(), r.jobs_settled);
    assert!(r.jobs_settled > 0 && job_main > 0 && !corr.is_empty() && fallback > 0, "every kind of work wins tickets");
    assert_eq!(job_main + fallback + corr.len(), r.tickets_accepted);
    assert!(corr.iter().all(|t| l.jobs.values().any(|j| j.input_root == t.root_b && j.input_seed == t.input_seed)), "correction tickets name their job");

    // An honestly computed ticket on inputs the miner chose is refused: a miner that knows its
    // product could derive one layer from the others.
    let orbit = l.params.orbit_of(l.last_view);
    let beacon = l.beacon(orbit).unwrap();
    let chosen = MinerJob::new(p, beacon, identity(1).miner_id, sample_matrix(p.n, 5), sample_matrix(p.n, 6));
    let err = l.check_ticket(1, &chosen.ticket(0, 0, 0).to_bytes(), orbit).unwrap_err();
    assert!(err.contains("not bound"), "{err}");
    // So is a correction ticket for inputs that no job routed to the miner names.
    let tel = pulsar_core::telescoped::telescope(&chosen);
    let err = l.check_corr_ticket(1, &chosen.corr_ticket(&tel, 0, 0, 0, 6).to_bytes(), orbit).unwrap_err();
    assert!(err.contains("routed"), "{err}");
}
