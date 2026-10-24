use pulsar_core::matrix::sample_matrix;
use pulsar_core::merkle::MerkleTree;
use pulsar_core::ticket::MinerJob;
use pulsar_node::freivalds;
use pulsar_node::ledger::{JobStatus, Ledger, LedgerEvent};
use pulsar_node::params::{devnet_genesis, identity, model_weights, user_key, ChainParams, Genesis};
use pulsar_node::types::*;

const POSTER: AccountId = 4;
const CHALLENGER: AccountId = 5;
const FEE: u64 = 1_000;

fn genesis(audit_rows: usize) -> Genesis {
    let mut params = ChainParams::devnet();
    params.job_audit_rows = audit_rows;
    devnet_genesis(params, 4, 2, |_| 10_000)
}

/// A finalized block proposed by the view's leader, with a valid VRF.
fn apply(g: &Genesis, l: &mut Ledger, view: u64, txs: Vec<Tx>) -> Vec<LedgerEvent> {
    let orbit = g.params.orbit_of(view);
    let proposer = l.leader(view).unwrap_or(0);
    let beacon = l.beacon(orbit).unwrap_or([0; 32]);
    let beacon_vrf = identity(proposer).key.sign(&beacon_vrf_message(orbit, view, &beacon));
    let header = Header { height: view, view, parent: [0; 32], parent_view: 0, proposer, tx_root: [0; 32], time_ms: view, beacon_vrf };
    l.apply_block(&Block { header, txs })
}

/// A chain with one job routed to its server: (ledger, next view, job, server).
fn routed(g: &Genesis) -> (Ledger, u64, Hash, ValidatorId) {
    let mut l = Ledger::genesis(g);
    let b = sample_matrix(g.params.slice.n, 1);
    let input_root = pulsar_core::matrix::commit_b(&b, &g.params.slice).root();
    let sig = user_key(POSTER).sign(&job_post_message(POSTER, 0, 0, FEE, &input_root, 1));
    apply(g, &mut l, 1, vec![Tx::JobPost { poster: POSTER, nonce: 0, model: 0, fee: FEE, input_root, input_seed: 1, sig }]);
    let job = job_id(POSTER, 0, &input_root);
    for view in 2.. {
        for ev in apply(g, &mut l, view, vec![]) {
            if let LedgerEvent::JobRouted { server, .. } = ev {
                return (l, view + 1, job, server);
            }
        }
    }
    unreachable!()
}

/// What an honest server computes: its job ticket and the product C = A·B.
fn served(g: &Genesis, l: &Ledger, server: ValidatorId) -> (Vec<u8>, Vec<i32>) {
    let p = g.params.slice;
    let (a, b) = (model_weights(0, &p), sample_matrix(p.n, 1));
    let beacon = l.beacon(l.known_orbit).unwrap_or([0; 32]);
    let ticket = MinerJob::new(p, beacon, identity(server).miner_id, a.clone(), b.clone()).ticket(0, 0, 0).to_bytes();
    (ticket, freivalds::product(&a, &b, p.n))
}

/// Commit to `c`, then finalize empty blocks until the challenge is drawn.
fn commit_and_wait(g: &Genesis, l: &mut Ledger, mut view: u64, job: Hash, server: ValidatorId, ticket: Vec<u8>, c: &[i32]) -> (u64, MerkleTree) {
    let tree = freivalds::commit_rows(c, g.params.slice.n);
    let sig = identity(server).key.sign(&job_commit_message(&job, server, &tree.root()));
    apply(g, l, view, vec![Tx::JobCommit { job, server, c_root: tree.root(), ticket, sig }]);
    assert_eq!(l.jobs[&job].status, JobStatus::Committed(server));
    loop {
        view += 1;
        if apply(g, l, view, vec![]).iter().any(|e| matches!(e, LedgerEvent::JobChallenged { .. })) {
            return (view + 1, tree);
        }
    }
}

/// The sketch an honest server posts for the drawn challenge, over its committed `c`.
fn open_tx(g: &Genesis, l: &Ledger, job: Hash, server: ValidatorId, c: &[i32], tree: &MerkleTree) -> Tx {
    let n = g.params.slice.n;
    let seed = l.jobs[&job].challenge.unwrap();
    let r = freivalds::challenge_vector(&seed, n);
    let z = freivalds::mat_vec(&sample_matrix(n, 1), &r, n);
    let y = freivalds::mat_vec(&model_weights(0, &g.params.slice), &z, n);
    let rows: Vec<RowOpening> = freivalds::audit_rows(&seed, n, g.params.job_audit_rows)
        .into_iter()
        .map(|i| RowOpening { index: i as u32, row: c[i * n..(i + 1) * n].to_vec(), path: tree.path(i) })
        .collect();
    let sig = identity(server).key.sign(&job_open_message(&job, server, &z, &y, &rows));
    Tx::JobOpen { job, server, z, y, rows, sig }
}

fn fraud_tx(job: Hash, c: &[i32], tree: &MerkleTree, i: usize, n: usize) -> Tx {
    let row = RowOpening { index: i as u32, row: c[i * n..(i + 1) * n].to_vec(), path: tree.path(i) };
    let sig = user_key(CHALLENGER).sign(&job_fraud_message(&job, CHALLENGER, &row));
    Tx::JobFraud { job, challenger: CHALLENGER, row, sig }
}

#[test]
fn an_honest_product_is_paid_once_its_fraud_window_closes() {
    let g = genesis(8);
    let (mut l, view, job, server) = routed(&g);
    let start = l.accounts[server as usize].balance;
    let (ticket, c) = served(&g, &l, server);
    let (mut view, tree) = commit_and_wait(&g, &mut l, view, job, server, ticket, &c);
    let open = open_tx(&g, &l, job, server, &c, &tree);
    assert!(apply(&g, &mut l, view, vec![open]).contains(&LedgerEvent::JobOpened { job, server }));
    let mut settled = false;
    for _ in 0..g.params.fraud_window_blocks {
        view += 1;
        settled |= apply(&g, &mut l, view, vec![]).iter().any(|e| matches!(e, LedgerEvent::JobSettled { .. }));
    }
    assert!(settled);
    assert_eq!(l.jobs[&job].status, JobStatus::Done);
    let paid = FEE - (FEE as f64 * g.params.fee_burn) as u64 + g.params.job_bonus;
    assert_eq!(l.accounts[server as usize].balance, start + paid, "fee and bonus paid, bond returned");
}

#[test]
fn one_wrong_entry_is_proven_by_its_row_and_an_honest_row_proves_nothing() {
    // No audit rows: only someone holding C (the user) can catch the error.
    let g = genesis(0);
    let n = g.params.slice.n;
    let (mut l, view, job, server) = routed(&g);
    let (ticket, mut c) = served(&g, &l, server);
    c[3 * n + 7] += 1;
    let (view, tree) = commit_and_wait(&g, &mut l, view, job, server, ticket, &c);
    let open = open_tx(&g, &l, job, server, &c, &tree);
    assert!(apply(&g, &mut l, view, vec![open]).contains(&LedgerEvent::JobOpened { job, server }));
    // A correct row cannot frame the server.
    let framed = apply(&g, &mut l, view + 1, vec![fraud_tx(job, &c, &tree, 0, n)]);
    assert!(framed.iter().any(|e| matches!(e, LedgerEvent::TxRejected { reason } if reason.contains("agrees"))));
    let (poster, challenger) = (l.accounts[POSTER as usize].balance, l.accounts[CHALLENGER as usize].balance);
    let events = apply(&g, &mut l, view + 2, vec![fraud_tx(job, &c, &tree, 3, n)]);
    assert!(events.contains(&LedgerEvent::JobFraud { job, server, challenger: Some(CHALLENGER) }));
    assert!(events.iter().any(|e| matches!(e, LedgerEvent::Slashed { validator, .. } if *validator == server)));
    assert_eq!(l.jobs[&job].status, JobStatus::Fraud);
    // The bounty goes to the poster, so copying a broadcast proof earns its submitter nothing.
    assert_eq!(l.accounts[POSTER as usize].balance, poster + FEE + FEE * g.params.job_bond_per_fee / 2);
    assert_eq!(l.accounts[CHALLENGER as usize].balance, challenger);
}

#[test]
fn audit_rows_catch_a_wrong_product_in_the_opening_itself() {
    let g = genesis(8);
    let n = g.params.slice.n;
    let (mut l, view, job, server) = routed(&g);
    let (ticket, mut c) = served(&g, &l, server);
    (0..n).for_each(|i| c[i * n] += 1); // every row wrong
    let (view, tree) = commit_and_wait(&g, &mut l, view, job, server, ticket, &c);
    let open = open_tx(&g, &l, job, server, &c, &tree);
    let events = apply(&g, &mut l, view, vec![open]);
    assert!(events.contains(&LedgerEvent::JobFraud { job, server, challenger: None }));
    assert_eq!(l.jobs[&job].status, JobStatus::Fraud);
}

#[test]
fn a_server_that_never_opens_forfeits_its_bond() {
    let g = genesis(8);
    let (mut l, view, job, server) = routed(&g);
    let start = l.accounts[server as usize].balance;
    let poster = l.accounts[POSTER as usize].balance;
    let (ticket, c) = served(&g, &l, server);
    let (mut view, _) = commit_and_wait(&g, &mut l, view, job, server, ticket, &c);
    let mut forfeited = false;
    for _ in 0..=g.params.job_timeout_blocks {
        forfeited |= apply(&g, &mut l, view, vec![]).contains(&LedgerEvent::JobForfeited { job, server });
        view += 1;
    }
    assert!(forfeited);
    assert_eq!(l.accounts[server as usize].balance, start - FEE * g.params.job_bond_per_fee);
    assert_eq!(l.accounts[POSTER as usize].balance, poster + FEE);
}

#[test]
fn a_malformed_sketch_is_fraud_not_a_crash() {
    let g = genesis(8);
    let (mut l, view, job, server) = routed(&g);
    let (ticket, c) = served(&g, &l, server);
    let (view, tree) = commit_and_wait(&g, &mut l, view, job, server, ticket, &c);
    let Tx::JobOpen { rows, .. } = open_tx(&g, &l, job, server, &c, &tree) else { unreachable!() };
    // A short y must not be indexed by the audit rows.
    let (z, y) = (vec![0; g.params.slice.n], vec![0; 3]);
    let sig = identity(server).key.sign(&job_open_message(&job, server, &z, &y, &rows));
    let events = apply(&g, &mut l, view, vec![Tx::JobOpen { job, server, z, y, rows, sig }]);
    assert!(events.contains(&LedgerEvent::JobFraud { job, server, challenger: None }));
}
