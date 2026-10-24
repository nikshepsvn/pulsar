use pulsar_node::node::{Behavior, Node, Out};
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
