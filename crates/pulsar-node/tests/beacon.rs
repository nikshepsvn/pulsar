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
    forged.header.beacon_vrf = key.sign(&beacon_vrf_message(7, &[0; 32]));
    let forged_sig = key.sign(&forged.header.hash());
    assert!(!notarizes(&nodes[voter].on_message(at + 1, Msg::Propose { block: forged, sig: forged_sig })));
    assert!(notarizes(&nodes[voter].on_message(at + 2, Msg::Propose { block, sig })));
}

#[test]
fn the_next_beacon_depends_on_the_vrf_not_on_block_contents() {
    let g = devnet_genesis(ChainParams::devnet(), 4, 2, |_| 10_000);
    let orbit = 1;
    let beacon = Ledger::genesis(&g).beacon(orbit).unwrap();
    let block = |proposer: u16, time_ms: u64| {
        let beacon_vrf = identity(proposer).key.sign(&beacon_vrf_message(orbit, &beacon));
        let header = Header { height: 1, view: g.params.orbit_views, parent: [0; 32], parent_view: 0, proposer, tx_root: [0; 32], time_ms, beacon_vrf };
        Block { header, txs: vec![] }
    };
    let next = |b: &Block| {
        let mut l = Ledger::genesis(&g);
        l.apply_block(b);
        l.beacon(orbit + 1).unwrap()
    };
    // Changing the block (here its timestamp) is free for a leader; it no longer moves the beacon.
    assert_eq!(next(&block(2, 1_000)), next(&block(2, 1_001)));
    assert_ne!(next(&block(2, 1_000)), next(&block(3, 1_000)), "another leader's VRF gives another beacon");
}
