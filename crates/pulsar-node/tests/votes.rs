use pulsar_node::node::{Behavior, Node, Out, TimerKind};
use pulsar_node::params::{devnet_genesis, identity, ChainParams};
use pulsar_node::types::*;

const BLOCK: Hash = [5; 32];

fn vote(voter: u16, block: Hash) -> Vote {
    let sig = identity(voter).key.sign(&vote_message(VoteKind::Notarize, 1, &block));
    Vote { kind: VoteKind::Notarize, view: 1, block, voter, sig }
}

/// Signed by the wrong key: a peer impersonating `voter`.
fn forged(voter: u16) -> Vote {
    Vote { sig: identity(9).key.sign(&vote_message(VoteKind::Notarize, 1, &BLOCK)), ..vote(voter, BLOCK) }
}

fn cert_signers(outs: &[Out]) -> Option<Vec<u8>> {
    outs.iter().find_map(|o| match o {
        Out::Broadcast(Msg::Cert(c)) if c.kind == VoteKind::Notarize && c.block == BLOCK => Some(c.signers.clone()),
        _ => None,
    })
}

fn receiver() -> Node {
    // Four equal validators: a quorum is any three.
    let g = devnet_genesis(ChainParams::devnet(), 4, 0, |_| 10_000);
    Node::new(0, &g, Behavior::Honest)
}

fn feed(node: &mut Node, votes: Vec<Vote>) -> Vec<Out> {
    votes.into_iter().flat_map(|v| node.on_message(10, Msg::Vote(v))).collect()
}

#[test]
fn a_forged_vote_cannot_make_or_block_a_certificate() {
    let mut node = receiver();
    // The forgery fills the third slot of the quorum: the aggregate fails, it is dropped.
    assert_eq!(cert_signers(&feed(&mut node, vec![forged(1), vote(2, BLOCK), vote(3, BLOCK)])), None);
    // The genuine vote from the impersonated validator still counts afterwards.
    let signers = cert_signers(&feed(&mut node, vec![vote(1, BLOCK)])).expect("three genuine votes certify");
    assert_eq!(signers, vec![0b1110]);
}

#[test]
fn a_forgery_that_arrives_first_does_not_shadow_the_genuine_vote() {
    let mut node = receiver();
    let outs = feed(&mut node, vec![forged(1), vote(1, BLOCK), vote(2, BLOCK), vote(3, BLOCK)]);
    assert_eq!(cert_signers(&outs), Some(vec![0b1110]));
}

#[test]
fn two_signed_blocks_in_one_view_still_produce_evidence() {
    let mut node = receiver();
    let outs = feed(&mut node, vec![vote(2, BLOCK), vote(2, [6; 32])]);
    assert!(outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Tx(Tx::Evidence(Evidence::DoubleVote(..)))))));
    // A forged second block is not evidence: an impersonator can't get validators slashed.
    let mut node = receiver();
    let fake = Vote { sig: identity(9).key.sign(&vote_message(VoteKind::Notarize, 1, &[6; 32])), ..vote(2, [6; 32]) };
    let outs = feed(&mut node, vec![vote(2, BLOCK), fake]);
    assert!(!outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Tx(Tx::Evidence(_))))));
}

fn nullifies(outs: &[Out]) -> bool {
    outs.iter().any(|o| matches!(o, Out::Broadcast(Msg::Vote(v)) if v.kind == VoteKind::Nullify && v.view == 1))
}

#[test]
fn a_view_no_block_can_win_is_nullified_before_its_timeout() {
    let mut node = receiver();
    node.start(0);
    // Two blocks with one vote each: either could still reach three of four.
    assert!(!nullifies(&feed(&mut node, vec![vote(1, BLOCK), vote(2, [6; 32])])));
    // A forged third block changes nothing: it is checked before the view is given up.
    let fake = Vote { sig: identity(9).key.sign(&vote_message(VoteKind::Notarize, 1, &[7; 32])), ..vote(3, [7; 32]) };
    assert!(!nullifies(&feed(&mut node, vec![fake])));
    // A genuine third block leaves every block short of a quorum: nullify now.
    assert!(nullifies(&feed(&mut node, vec![vote(3, [7; 32])])));
}

fn timeout_rearmed_at(outs: &[Out]) -> Option<u64> {
    outs.iter().find_map(|o| match o {
        Out::Timer { at_ms, kind: TimerKind::ViewTimeout(1) } => Some(*at_ms),
        _ => None,
    })
}

fn nullify_votes(view: View, voters: &[u16]) -> Vec<Msg> {
    voters
        .iter()
        .map(|&i| {
            let sig = identity(i).key.sign(&vote_message(VoteKind::Nullify, view, &[0; 32]));
            Msg::Vote(Vote { kind: VoteKind::Nullify, view, block: [0; 32], voter: i, sig })
        })
        .collect()
}

fn proposal_of(outs: Vec<Out>) -> Msg {
    outs.into_iter()
        .find_map(|o| match o {
            Out::Broadcast(m @ Msg::Propose { .. }) => Some(m),
            _ => None,
        })
        .expect("the leader proposes")
}

#[test]
fn the_timeout_grows_only_when_views_it_voted_for_fail_back_to_back() {
    let g = devnet_genesis(ChainParams::devnet(), 4, 0, |_| 10_000);
    let base = g.params.view_timeout_ms;
    let mut nodes: Vec<Node> = (0..4).map(|i| Node::new(i, &g, Behavior::Honest)).collect();
    nodes.iter_mut().for_each(|n| {
        n.start(0);
    });
    let (l1, l2) = (nodes[0].leader(1).unwrap() as usize, nodes[0].leader(2).unwrap() as usize);
    // The voter sees every proposal; the observer sees none.
    let voter = (0..4).find(|i| *i != l1 && *i != l2).unwrap();
    let observer = (0..4).find(|i| *i != l1 && *i != l2 && *i != voter).unwrap_or(l1);
    let p1 = proposal_of(nodes[l1].on_timer(g.params.min_block_ms, TimerKind::Propose(1)));
    nodes[voter].on_message(g.params.min_block_ms + 1, p1);
    // One failed view, even one it voted for, could be staged by its leader: no change.
    for i in [voter, observer] {
        assert_eq!(timeout_rearmed_at(&nodes[i].on_timer(base, TimerKind::ViewTimeout(1))), Some(2 * base));
    }
    // View 1 is nullified everywhere; view 2 fails too.
    let t = base + 10;
    for n in nodes.iter_mut() {
        nullify_votes(1, &[0, 1, 2, 3]).into_iter().for_each(|m| {
            n.on_message(t, m);
        });
    }
    let p2 = proposal_of(nodes[l2].on_timer(t + g.params.min_block_ms, TimerKind::Propose(2)));
    if voter != l2 {
        nodes[voter].on_message(t + g.params.min_block_ms + 1, p2);
    }
    let fire = |n: &mut Node| {
        n.on_timer(t + base, TimerKind::ViewTimeout(2)).iter().find_map(|o| match o {
            Out::Timer { at_ms, kind: TimerKind::ViewTimeout(2) } => Some(*at_ms - (t + base)),
            _ => None,
        })
    };
    // Back to back, and it voted: the network may be slow, so wait twice as long.
    assert_eq!(fire(&mut nodes[voter]), Some(2 * base));
    // Back to back with no proposal seen says nothing about the network.
    assert_eq!(fire(&mut nodes[observer]), Some(base));
}
