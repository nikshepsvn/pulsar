//! Binary BLAKE3 Merkle tree over matrix blocks.

use crate::hash::{hash_parts, Hash32};
use rayon::prelude::*;

const LEAF: &str = "pulsar v0 merkle leaf";
const NODE: &str = "pulsar v0 merkle node";

pub fn leaf_hash(bytes: &[u8]) -> Hash32 {
    hash_parts(LEAF, &[bytes])
}

fn node_hash(left: &Hash32, right: &Hash32) -> Hash32 {
    hash_parts(NODE, &[left, right])
}

/// All levels of the tree, leaves first. Odd levels are padded by repeating the last node.
pub struct MerkleTree {
    levels: Vec<Vec<Hash32>>,
}

impl MerkleTree {
    pub fn from_leaves(leaves: Vec<Hash32>) -> Self {
        assert!(!leaves.is_empty(), "merkle tree needs at least one leaf");
        let mut levels = vec![leaves];
        while levels.last().map(|l| l.len()).unwrap_or(0) > 1 {
            let prev = levels.last().unwrap();
            let next: Vec<Hash32> = prev
                .par_chunks(2)
                .map(|pair| node_hash(&pair[0], pair.get(1).unwrap_or(&pair[0])))
                .collect();
            levels.push(next);
        }
        Self { levels }
    }

    pub fn root(&self) -> Hash32 {
        self.levels.last().unwrap()[0]
    }

    pub fn path(&self, mut index: usize) -> Vec<Hash32> {
        let mut out = Vec::with_capacity(self.levels.len() - 1);
        for level in &self.levels[..self.levels.len() - 1] {
            let sibling = index ^ 1;
            out.push(*level.get(sibling).unwrap_or(&level[index]));
            index /= 2;
        }
        out
    }
}

/// Path length for a tree with `leaves` leaves (levels above the leaves).
pub fn depth_for(leaves: usize) -> usize {
    leaves.max(1).next_power_of_two().trailing_zeros() as usize
}

/// Strict check for untrusted proofs: the index must be a real leaf and the path must have
/// exactly the tree's depth. Without this, odd-level padding (the last node paired with
/// itself) would let a proof for the last leaf also verify at a phantom index past the end.
pub fn verify_path_exact(root: &Hash32, leaf: &Hash32, index: usize, path: &[Hash32], leaves: usize) -> bool {
    index < leaves && path.len() == depth_for(leaves) && verify_path(root, leaf, index, path)
}

pub fn verify_path(root: &Hash32, leaf: &Hash32, mut index: usize, path: &[Hash32]) -> bool {
    let mut acc = *leaf;
    for sibling in path {
        acc = if index % 2 == 0 { node_hash(&acc, sibling) } else { node_hash(sibling, &acc) };
        index /= 2;
    }
    &acc == root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_verify_for_every_leaf_including_odd_sizes() {
        for count in [1usize, 2, 3, 5, 8, 13] {
            let leaves: Vec<Hash32> = (0..count).map(|i| leaf_hash(&[i as u8])).collect();
            let tree = MerkleTree::from_leaves(leaves.clone());
            for (i, leaf) in leaves.iter().enumerate() {
                assert!(verify_path(&tree.root(), leaf, i, &tree.path(i)));
            }
            if count > 1 {
                assert!(!verify_path(&tree.root(), &leaves[0], 1, &tree.path(1)));
            }
        }
    }

    #[test]
    fn strict_check_rejects_phantom_index_and_wrong_depth() {
        let leaves: Vec<Hash32> = (0..3u8).map(|i| leaf_hash(&[i])).collect();
        let tree = MerkleTree::from_leaves(leaves.clone());
        // The padded tree pairs leaf 2 with itself, so index 3 verifies loosely...
        assert!(verify_path(&tree.root(), &leaves[2], 3, &tree.path(2)));
        // ...but not under the strict check.
        assert!(!verify_path_exact(&tree.root(), &leaves[2], 3, &tree.path(2), 3));
        assert!(verify_path_exact(&tree.root(), &leaves[2], 2, &tree.path(2), 3));
        let mut short = tree.path(1);
        short.pop();
        assert!(!verify_path_exact(&tree.root(), &leaves[1], 1, &short, 3));
        assert_eq!(depth_for(1), 0);
        assert_eq!(depth_for(1024), 10);
        assert_eq!(depth_for(1025), 11);
    }
}
