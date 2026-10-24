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
fn the_next_beacon_mixes_last_orbits_vrfs_and_ignores_block_contents() {
    let g = devnet_genesis(ChainParams::devnet(), 4, 2, |_| 10_000);
    let b0 = Ledger::genesis(&g).beacon(0).unwrap();
    let b1 = Ledger::genesis(&g).beacon(1).unwrap();
    let block = |proposer: u16, view: u64, beacon: Hash, time_ms: u64| {
        let orbit = g.params.orbit_of(view);
        let beacon_vrf = identity(proposer).key.sign(&beacon_vrf_message(orbit, view, &beacon));
        let header = Header { height: view, view, parent: [0; 32], parent_view: 0, proposer, tx_root: [0; 32], time_ms, beacon_vrf };
        Block { header, txs: vec![] }
    };
    // Orbit 0's blocks fix beacon(2), which the ledger derives when orbit 1's first block lands.
    let beacon2 = |orbit0: &[Block], opener: u16| {
        let mut l = Ledger::genesis(&g);
        orbit0.iter().for_each(|b| {
            l.apply_block(b);
        });
        l.apply_block(&block(opener, g.params.orbit_views, b1, 9_999));
        l.beacon(2).unwrap()
    };
    let base = beacon2(&[block(1, 5, b0, 100), block(2, 6, b0, 200)], 3);
    // Changing a block (here a timestamp) is free for a leader; it doesn't move the beacon.
    assert_eq!(base, beacon2(&[block(1, 5, b0, 100), block(2, 6, b0, 201)], 3));
    // Nor does the leader that opens the new orbit get a say: it is already fixed.
    assert_eq!(base, beacon2(&[block(1, 5, b0, 100), block(2, 6, b0, 200)], 0));
    // Every earlier block's VRF counts, not only the last one.
    assert_ne!(base, beacon2(&[block(0, 5, b0, 100), block(2, 6, b0, 200)], 3));
}
