use pulsar_node::ledger::Ledger;
use pulsar_node::node::{Behavior, Node, Out, TimerKind};
use pulsar_node::params::{devnet_genesis, identity, ChainParams};
use pulsar_node::types::*;

fn proposal(outs: &[Out]) -> Option<(Block, [u8; 96])> {
    outs.iter().find_map(|o| match o {
        Out::Broadcast(Msg::Propose { block, sig }) => Some((block.clone(), *sig)),
        _ => None,
    })
}

fn notarizes(outs: &[Out]) -> bool {
    outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Vote(v)) if v.kind == VoteKind::Notarize))
}

#[test]
fn a_proposal_with_a_wrong_beacon_vrf_gets_no_vote() {
    let g = devnet_genesis(ChainParams::devnet(), 4, 0, |_| 10_000);
    let mut nodes: Vec<Node> = (0..4).map(|i| Node::new(i, &g, Behavior::Honest)).collect();
    let leader = nodes[0].leader(1).unwrap() as usize;
    let at = nodes[leader]
        .start(0)
        .iter()
        .find_map(|o| match o {
            Out::Timer { at_ms, kind: TimerKind::Propose(1) } => Some(*at_ms),
            _ => None,
        })
        .expect("the view-1 leader schedules a proposal");
    let (block, sig) = proposal(&nodes[leader].on_timer(at, TimerKind::Propose(1))).unwrap();
    let voter = (leader + 1) % 4;
    nodes[voter].start(0);

    // Correctly signed header, but its VRF signs another orbit's beacon: a ground beacon.
    let key = identity(leader as u16).key;
    let mut forged = block.clone();
    forged.header.beacon_vrf = key.sign(&beacon_vrf_message(7, 1, &[0; 32]));
    let forged_sig = key.sign(&forged.header.hash());
    assert!(!notarizes(&nodes[voter].on_message(at + 1, Msg::Propose { block: forged, sig: forged_sig })));
    assert!(notarizes(&nodes[voter].on_message(at + 2, Msg::Propose { block, sig })));
}

#[test]
fn the_beacon_takes_a_vdf_of_older_vrfs_and_ignores_block_contents() {
    let mut params = ChainParams::devnet();
    params.vdf_steps = 1 << 10; // the delay doesn't matter here, only what fixes the beacon
    let g = devnet_genesis(params, 4, 2, |_| 10_000);
    let (b0, b1) = (Ledger::genesis(&g).beacon(0).unwrap(), Ledger::genesis(&g).beacon(1).unwrap());
    let ov = g.params.orbit_views;
    let block = |proposer: u16, view: u64, beacon: Hash, time_ms: u64, txs: Vec<Tx>| {
        let orbit = g.params.orbit_of(view);
        let beacon_vrf = identity(proposer).key.sign(&beacon_vrf_message(orbit, view, &beacon));
        let header = Header { height: view, view, parent: [0; 32], parent_view: 0, proposer, tx_root: [0; 32], time_ms, beacon_vrf };
        Block { header, txs }
    };
    // Orbit 0's VRFs feed the VDF whose input is fixed when orbit 1 starts; a node posts the
    // output during orbit 1, and beacon(3) is fixed from it when orbit 2 starts.
    let beacon3 = |orbit0: &[Block], opener: u16, post: bool| {
        let mut l = Ledger::genesis(&g);
        orbit0.iter().for_each(|b| {
            l.apply_block(b);
        });
        l.apply_block(&block(opener, ov, b1, 9_999, vec![]));
        let b2 = l.beacon(2).unwrap();
        let (due, input) = l.pending_beacon().expect("a VDF input awaits its output");
        assert_eq!(due, 2);
        let output = pulsar_crypto::vdf::evaluate(&input, g.params.vdf_steps);
        let mut wrong = output;
        wrong[0] ^= 1;
        if post {
            // Only one output is checked per block: a second one is refused unchecked.
            let post = |output: [u8; 16]| Tx::Beacon { orbit: due, output, poster: opener, sig: identity(opener).key.sign(&beacon_post_message(due, &output)) };
            let events = l.apply_block(&block(opener, ov + 1, b1, 10_000, vec![post(wrong), post(output)]));
            let reasons: Vec<String> = events.iter().map(|e| format!("{e:?}")).collect();
            assert!(reasons.iter().any(|r| r.contains("wrong VDF output")) && reasons.iter().any(|r| r.contains("one beacon output per block")), "{reasons:?}");
            l.apply_block(&block(opener, ov + 2, b1, 10_001, vec![post(output)]));
            assert!(l.pending_beacon().is_none_or(|(o, _)| o != due), "posted");
        }
        l.apply_block(&block(0, 2 * ov, b2, 20_000, vec![]));
        l.beacon(3).unwrap()
    };
    let base = beacon3(&[block(1, 5, b0, 100, vec![]), block(2, 6, b0, 200, vec![])], 3, true);
    // Changing a block (here a timestamp) is free for a leader; it doesn't move the beacon.
    assert_eq!(base, beacon3(&[block(1, 5, b0, 100, vec![]), block(2, 6, b0, 201, vec![])], 3, true));
    // Nor does the leader that opens the next orbit get a say.
    assert_eq!(base, beacon3(&[block(1, 5, b0, 100, vec![]), block(2, 6, b0, 200, vec![])], 0, true));
    // Every earlier block's VRF counts, not only the last one.
    assert_ne!(base, beacon3(&[block(0, 5, b0, 100, vec![]), block(2, 6, b0, 200, vec![])], 3, true));
    // With no output posted for a whole orbit, the fallback still fixes a beacon: the chain
    // never waits for the VDF.
    assert_ne!(base, beacon3(&[block(1, 5, b0, 100, vec![]), block(2, 6, b0, 200, vec![])], 3, false));
}

#[test]
fn a_node_checks_each_validators_beacon_post_once_and_refuses_forgeries() {
    // The VDF check costs tens of milliseconds, so a node runs it at most once per validator
    // and orbit, after the signature, and not at all once it holds a valid output.
    let mut params = ChainParams::devnet();
    params.vdf_steps = 1 << 10;
    let g = devnet_genesis(params, 4, 0, |_| 10_000);
    let mut node = Node::new(0, &g, Behavior::Honest);
    let b1 = node.ledger.beacon(1).unwrap();
    let vrf = identity(1).key.sign(&beacon_vrf_message(1, g.params.orbit_views, &b1));
    let header = Header { height: 1, view: g.params.orbit_views, parent: [0; 32], parent_view: 0, proposer: 1, tx_root: [0; 32], time_ms: 1, beacon_vrf: vrf };
    node.ledger.apply_block(&Block { header, txs: vec![] });
    let (orbit, input) = node.ledger.pending_beacon().unwrap();
    let output = pulsar_crypto::vdf::evaluate(&input, g.params.vdf_steps);
    let mut wrong = output;
    wrong[0] ^= 1;
    let post = |by: u16, signer: u16, output: [u8; 16]| Tx::Beacon { orbit, output, poster: by, sig: identity(signer).key.sign(&beacon_post_message(orbit, &output)) };
    let relayed = |outs: Vec<Out>| outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Tx(Tx::Beacon { .. }))));
    // A forgery in validator 2's name doesn't spend validator 2's try.
    assert!(!relayed(node.submit_tx(10, post(2, 3, wrong))));
    // Validator 2's wrong output costs its one check; its later right one is refused unchecked.
    assert!(!relayed(node.submit_tx(11, post(2, 2, wrong))));
    assert!(!relayed(node.submit_tx(12, post(2, 2, output))));
    // Validator 3's right output is kept and relayed; another validator's copy is not checked.
    assert!(relayed(node.submit_tx(13, post(3, 3, output))));
    assert!(!relayed(node.submit_tx(14, post(1, 1, output))));
}

#[test]
fn unsigned_junk_cannot_use_up_a_blocks_beacon_check() {
    // A leader could put junk ahead of the real output to bury it; only a validly signed post
    // uses the block's one VDF check, so the real output still lands.
    let mut params = ChainParams::devnet();
    params.vdf_steps = 1 << 10;
    let g = devnet_genesis(params, 4, 0, |_| 10_000);
    let mut l = Ledger::genesis(&g);
    let b1 = l.beacon(1).unwrap();
    let ov = g.params.orbit_views;
    let block = |view: u64, txs: Vec<Tx>| {
        let beacon_vrf = identity(1).key.sign(&beacon_vrf_message(1, view, &b1));
        Block { header: Header { height: view, view, parent: [0; 32], parent_view: 0, proposer: 1, tx_root: [0; 32], time_ms: view, beacon_vrf }, txs }
    };
    l.apply_block(&block(ov, vec![]));
    let (orbit, input) = l.pending_beacon().unwrap();
    let output = pulsar_crypto::vdf::evaluate(&input, g.params.vdf_steps);
    let junk = Tx::Beacon { orbit, output: [7; 16], poster: 2, sig: identity(3).key.sign(&beacon_post_message(orbit, &[7; 16])) };
    let real = Tx::Beacon { orbit, output, poster: 2, sig: identity(2).key.sign(&beacon_post_message(orbit, &output)) };
    l.apply_block(&block(ov + 1, vec![junk, real]));
    assert!(l.pending_beacon().is_none_or(|(o, _)| o != orbit), "the real output landed behind the junk");
}
