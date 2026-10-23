# Landing page notes

## Inventory (things only Pulsar has)
1. The name: a pulsar is a spinning neutron star whose beam sweeps past us like a lighthouse; millisecond pulsars keep time about as well as atomic clocks.
2. The binary pulsar PSR B1913+16 (Hulse and Taylor, 1974, Arecibo): one system, two clocks, a 59 ms spin and a 7.75 h orbit. This is Pulsar's architecture (fast spin = blocks, slow orbit = GPU work).
3. The first pulsar, CP 1919, found by Jocelyn Bell Burnell in 1967: a pulse every 1.337 s on a paper chart.
4. The Pioneer plaque (1972): a map of 14 pulsars with their periods written in binary tick marks. The printed artefact of this world.
5. Real measured numbers: ticket 33,550 bytes; verify ~0.2 ms on one core; devnet finality ~0.2 s p50 (7 processes); cheapest attack after the fixes 1.004× honest work.
6. The slice: a 64×64 block of a matrix product over one 256-wide chunk. Tiles of a matrix are the material.
7. The constraint: research prototype on one MacBook Air; hardness unproven; no token, no network.
8. Gravity: power that vests over 14 days and can't be bought.
9. The dark jury: jurors invisible until they vote once; a second vote reveals a second point on a line and unmasks them.
10. Arecibo, the Crab and Vela pulsars: the observatories and objects of this world (public-domain imagery exists).

## The idea
On this page, **the pulsar's beam (one sweep = one finalized block)** becomes **the word in the sentence**.
Competitor test: "Every [beam] is a block" doesn't work for Solana or Pearl; it only works for a chain named after, and built like, a binary pulsar.

## The live thing
Check a real 33.5 KB slice ticket on this device: the page runs the verifier (BLAKE3, Merkle openings, noise regeneration, one 64×64×256 product, fold, hash) and reports the verdict and the time it took. Examples tamper with it: flip one input byte, claim a different slice, change the beacon. Fallback without script: the measured numbers.

## Redraws
- Type: Sentient (Fontshare) → Newsreader (Google Fonts). Reason: the Artifact CSP allows fonts only from Google Fonts.
- Palette: mustard flood → near-black ground, starlight ink, one ice-blue accent. Reason: the owner prefers accent colour on a readable neutral surface over a full flood (saved preference), and the subject's own colours are the night sky.

## Argument (claim → proof)
- Hero: every pulse of the beam is a final block → measured devnet finality.
- Intro: one system can keep two clocks → the binary pulsar (Arecibo, 1974) → the two-clock design.
- Showcase: a phone can check GPU work → the live verifier on a real ticket.
- How it works: four stages from GPU to final block → product fragments per stage.
- Features: earned power, invisible jury, priced demand, light client → each with its number.
- Stats: the measured and simulated numbers, aligned.
- FAQ: what's unproven, what's stubbed, what it can't do yet.
- CTA: read the whitepaper.

## Redraw 3
- Showcase: headline-you-can-type → input-half-output-half. Reason: the product's input is a 33.5 KB
  ticket, not a typed phrase; the split shows the ticket (editable fields) on the dark half and the
  verifier's verdict on the light half.

## What was built
- Hero strip: a canvas replaying 381 blocks that node 0 of the 7-node devnet finalized, at the
  times they finalized (docs/results/devnet_n7_regions/node-0.json). Shutter opens it on load.
- Live thing: `src/verify.js`, a line-for-line JS port of the Rust verifier, checks a real
  design-size ticket (n = 4096, 33,550 B) in the browser. Cross-checked against
  `cargo run --example dump_ticket` at every intermediate (seed, A′, B′, entries, fold, hash,
  score, encoding). Four forgeries: change one input (A opening fails), claim the next chunk
  (A opening fails at that index), replay next epoch and steal as another miner (noise seed
  changes, so the product, fold and hash change; above target).
- Every figure on the page is filled by `build.py` from docs/results; nothing is typed by hand.

## Critique (round 3, desktop 1440 / tablet 768 / phone 390)
- Idea and live thing carry the page: the sentence's missing word is a real trace of blocks, and
  the showcase lets a visitor break a real ticket. Phone restacks hero as word / strip / words.
- Weakest: the intro photographs are modest in size beside the pinned statement; the features'
  explanatory paragraphs are small against their phrases; 11 type sizes, of which the extras are
  interface-fragment sizes (verifier, stage cards).
- Inspector: 0 FAIL; WARN size-count (defended above).
