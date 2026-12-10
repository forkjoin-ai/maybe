# Spectacle — the statistic has no vessel

> **The names.**
>
> - **Spectacle** is the federation pattern: a statistic whose soul is a meeting,
>   not a vessel, after Debord's *La Société du spectacle*.
> - **Derive** (French *dériver de*: to come from, originate, or drift; *la
>   dérive*: the Situationist drift) is the 16-byte share channel and the act of
>   deriving the statistic from the shares. The windows drift; the aggregate is
>   derived. This is the Debord word, not a breeze.
> - **Vent** is the gap `|claimed - recomputed|`, zero at the closure; *vent* is
>   also the French word for wind.
>
> The arithmetic is McNemar's; the names are the architecture.

Parent: [Buleyean probability](./BULEYEAN_PROBABILITY.md) ·
Doctrine: [HORCRUX](../../../docs/BUSINESS%20BINDER/HORCRUX.md) ·
Memo: [NOMEMORY](../../../docs/BUSINESS%20BINDER/NOMEMORY.md) ·
Hearth: [HESTIA](../../../docs/BUSINESS%20BINDER/HESTIA.md) ·
Carrier: [NONETWORK](../../../docs/BUSINESS%20BINDER/NONETWORK.md) ·
Frame: [FRAME10](../../../docs/BUSINESS%20BINDER/FRAME10.md) ·
Code: [`src/derive.ts`](../src/derive.ts) ·
Tests: [`src/derive.test.ts`](../src/derive.test.ts)

> **The inversion.** A Potter horcrux hides a soul fragment in an object. The
> nonetwork horcrux hides the soul in a *meeting*. This page applies the same
> move to the McNemar sufficient state: the count is not stored on either
> machine, only a one-time-pad share of it. The statistic exists for the length
> of the meeting and is dropped.

## 1. The arithmetic

McNemar's whole state is `(b, c)` — treatment-only and control-only pairs. Split
it component-wise mod `2^64`:

```
left   <- uniform 64-bit, twice (b and c)
right  =  (b, c) - left   mod 2^64
```

`splitCounters` does this; `combineShares` meets them. Each share is **16 bytes**
(two big-endian u64), and each is uniform over `[0, 2^64)`, so one share alone
is a one-time pad: a machine that intercepts it learns nothing about `(b, c)`.
`n-1` shares are uniform; this is **n-of-n**, not a threshold.

The split is a homomorphism for the streaming merge:

```
meet(mergeShares(a.left, b.left), mergeShares(a.right, b.right))
  = merge(a, b)
```

So distributed A/B shards can each keep one share, send the other to a meeting
point, and the meeting reconstructs the sum. `assertShareMergeHomomorphism`
checks the finite cases; the TypeScript is the executable surface (this is a
distribution property, not a kernel theorem — see §4).

## 2. The nonetwork shape

| HORCRUX | this |
|---|---|
| vessel carries no share | the wire carries a share, never the count |
| shares are a private side channel | the 16-byte share is the private side channel |
| the scalar is reconstructed and dropped | `(b, c)` is reconstructed, read, dropped |
| a meeting is an appointment | the hearth is the meeting point; the slot is the appointment |
| `k` of `n` reconstruct the key | `n` of `n` reconstruct the statistic |

**Hestia** is the resident hearth: warm, content-addressed, one accept rule
(`sha256(bytes) == name`). A uniform share has no stable content address, so it
is **not** a Hestia artifact under that rule — it is the private side channel,
exactly as HORCRUX says the shares are not the nonetwork's business. If the
share is stored in the hearth, it is stored as bytes under the digest of those
bytes (the digest is the address; the share is the payload), and the reader
re-hashes it. The *count* is never the payload.

**NOMEMORY** is the honest memo: a restart is a cold hearth, and the counter
share can be recomputed from the local stream rather than restored. Losing the
memo costs a recompute, not an answer.

## 3. Measured on the live hearth (`10.0.0.250:8099`)

The router runs `hestia-ambient -udp 9000 -http 8099 -iface 10.0.0.250`. A
16-byte share was split from `(b, c) = (17, 9)` with `R = 20`, PUT to
`/heat/<key>/<digest>`, read back on the Mac and on the router itself
(`127.0.0.1:8099`), and met:

| observation | result |
|---|---|
| split | `(17, 9)`, weight `13`, p `0.168637`, share **16 B** |
| Mac PUT `/heat/<key>/<digest>` | `201`, `a0.heat.v1`, admitted |
| Mac GET `/blob/<digest>` | `200`, 16 B, `sha256` matches |
| router `wget 127.0.0.1:8099/blob/<digest>` | 16 B, `sha256` matches |
| meet (combine left + fetched right) | `(17, 9)`, weight `13`, p `0.168637` |
| DELETE `/heat/<key>/<digest>` | `405 method must be GET, HEAD or PUT` |

The write was accepted **without a token** on this LAN hearth (the Go source's
documented default for a segment-local appliance). Reads are open and
content-addressed, so a reader cannot be poisoned by a write; the write boundary
is the token, and this deployment has none. The test artifact (16 B) was left in
place because the running binary refused the artifact DELETE even though the
source's `heatRoute` lists it — a source/running-build difference worth fixing
before relying on retirement.

## 4. What this is not

1. **Not a threshold scheme.** `k < n` meetings are impossible here; that needs
   Shamir/Feldman over a field, which HORCRUX does for the signing key.
2. **Not authenticated.** Shares are malleable: a holder can add a chosen delta
   and shift the reconstructed count. The wire has no signature; XOR0's witness
   is a separate mechanism.
3. **Not differential privacy.** The count is hidden from a single share, but
   the meeting sees it, and repeated meetings on overlapping windows can be
   differenced. Noise and accounting are a separate layer.
4. **Not a randomness guarantee.** The `random` callback must be a CSPRNG; a
   reused or biased pad breaks the hiding claim. Tests pass a deterministic
   source; production must not.
5. **Not kernel-checked for the mod arithmetic.** The batch and streaming
   kernels prove the count laws (`Gnosis.McNemar`, `Gnosis.McNemarStream`); the
   one-time-pad and merge-homomorphism properties here are executable, with
   finite tests, and are labeled as such.

## 5. Reproduce the split

```ts
const pair = splitCounters(state, csprng);          // (17, 9) -> two 16-byte shares
const bytes = encodeShare(pair.right);              // 16 bytes
// PUT /heat/<key>/<sha256(bytes)>; reads are open at /blob/<sha256(bytes)>
const fetched = new Uint8Array(await (await fetch(`${hearth}/blob/${digest}`)).arrayBuffer());
const decoded = decodeShare(fetched);
if (!decoded.ok) throw new Error(decoded.detail);
const meeting = combineShares(pair.left, decoded.share, 20);
// meeting.state = { firstOnly: 17, secondOnly: 9, ... }
```

The measured artifact is digest
`c3ed490f68d3a009f23048d560c2b438fea837b42b9af849c4f83cee9b271671`
(16 B); at the time of writing it was still served, because the running binary
refused the artifact DELETE. The write key is irrelevant to a reader: the digest
is the address.

## 6. Federated Hestiae

Hestia is federated — host, router, station, durable fleet host — so the next
question is what happens when the hearths talk to each other. The federation
splits the **aggregate** into `n` additive shares (one per hearth); the meeting
sums the `n` 16-byte shares and meets the statistic. No `n - 1` of the shares
determine the aggregate.

- **Exact and order-invariant.** Component-wise addition mod `2^64`; the tests
  shuffle the readings and get the same meeting.
- **Duplicate refusal.** The monoid is exact but **not idempotent**: adding the
  same hearth's share twice silently doubles that hearth. Every reading is keyed
  by `(hearth, epoch)`, and a duplicate is refused rather than picked. This is
  the federation's load-bearing discipline, not a nicety.
- **Short federation is a miss.** If the caller knows `n`, a smaller set is
  `short-federation`, not a smaller truth — the same distinction HORCRUX makes
  between a short quorum and a denial.
- **Homomorphism.** When the aggregate is the sum of the local counters, the
  share meeting equals `federateCounters` of those counters (finite test).
- **Receipt.** `spectacle.federation.v1` carries `{ hearths, bytes, b, c, weight, p }`;
  the shares are not in it. Three hearths are 48 bytes on the wire.

**The phase caveat.** Summing hearths that see different seasons can cancel the
very band the windowed spectrum is meant to show. A federated DFT reading needs
aligned slots (the 420-wheel appointment) or a per-hearth spectrum that is
aggregated after the transform, not a single sum of misaligned windows. That is
an open measurement, not a claim.

**What it is not.** Not threshold (`n` of `n`, no `k < n` meeting); not
authenticated (a hearth id is a string); not secure aggregation (the meeting
sees the aggregate — the split hides it from an intercepted frame and from any
`n - 1` hearths, not from the meeting itself).

## 7. No trust, and the Debord rung

The [NOTRUST](../../../docs/BUSINESS%20BINDER/NOTRUST.md) rule is that a name
identifies a speaker but never authorizes bytes; the verdict is arithmetic. The
[Debord closure](../../../docs/FEDERATION_VISION.md) is the temporal form of the
same rule: `present := (past + future) / 2`, one update to the fixed point, and
the *vent* is zero when there is nothing left to bargain over. The federation
receipt is the same shape:

| Debord | federation |
|---|---|
| `past` | the commitments published before the epoch |
| `future` | the shares revealed at the epoch |
| `present` | the receipt `(b, c, weight)` |
| the update | one fold: `sum(shares) mod 2^64` |
| the vent | `|claimed - recomputed|` on the counters |
| the fixed point | `verifyFederation` returns `vent = 0` |

No hearth asks another for permission, and no two hearths need to negotiate:
each publishes a committed share, any peer folds the set and recomputes the
receipt. A hearth that changes its share after committing produces a
commitment mismatch; a hearth that reports a different aggregate produces a
positive vent. The record is the only source, and the closure is one step.

This is the same reason work can be shuffled around the pin stations without
the stations talking: each station recomputes the placement from the shared
record, and a proposal that does not reproduce is refuted by arithmetic rather
than by a vote. The counter federation is that pattern applied to a statistic.

**The honest limit.** The closure proves the *aggregate is the recomputation*;
it does not prove the *inputs are true*. In workload placement the input
(capacity, placement) is independently measured by the rod, so a lie is a
finding. A local A/B count is not independently observable, so a hearth can
commit to a false count and the vent stays zero. The mechanism makes deviation
*detectable after the fact* (the commitment binds) and *unnecessary for
coordination* (no negotiation), but "everybody behaves optimally" is an
assumption about the input layer, not a theorem of this module. A payment or
redundancy layer would have to make honesty dominant; that is not claimed here.

## 8. Where the code lives

| Artifact | Path |
|---|---|
| Derive: share split/meet, wire, homomorphism | [`src/derive.ts`](../src/derive.ts) |
| Derive tests | [`src/derive.test.ts`](../src/derive.test.ts) |
| Streaming state and merge | [`src/mcnemar-stream.ts`](../src/mcnemar-stream.ts) |
| Kernel count laws | [`Gnosis/McNemarStream.lean`](../../gnosis-math/Gnosis/McNemarStream.lean) |
| Federated hearths | [`src/spectacle-federation.ts`](../src/spectacle-federation.ts) |
| Federation tests | [`src/spectacle-federation.test.ts`](../src/spectacle-federation.test.ts) |
| Commitment + vent verdict | `commitShare`, `verifyFederation` in the same module |
| Run | `a0 run @a0n/maybe:test:derive`; `a0 run @a0n/maybe:test:spectacle-federation` |

## 9. Two real hearths, one statistic

The live meeting is not a single-machine demo. The aggregate `(b, c) = (23, 14)`
was split into two 16-byte shares (one per hearth), committed by `sha256`, PUT
to two real bodies, fetched back, and met:

| hearth | bytes | PUT | GET | commitment |
|---|---:|---:|---:|---|
| `http://10.0.0.250:8099` (OpenWrt router) | 16 | 201 | 200 | `79e39e1f…` |
| `http://65.108.158.166:9089` (durable fleet hearth) | 16 | 201 | 200 | `311df5b1…` |

```json
{
  "schema": "spectacle.federation.v1",
  "hearths": 2,
  "bytes": 32,
  "firstOnly": 23,
  "secondOnly": 14,
  "weight": 12,
  "p": 0.187741
}
```

`verifyFederation` recomputed the receipt from the two commitments and returned
`{ "ok": true, "vent": 0 }`: the receipt is the recomputation of 2 commitments.
Neither hearth held the count; the meeting did, for one read, and dropped it.

**The write boundary is per-host.** The router accepted the 16-byte PUT without
a token; the durable hearth answered `401 token-required`, and the token was
sent **only** on the retry to that host (never to the open router). That is the
HORCRUX share-channel rule: the bytes are the private side channel, not the
vessel.

## 10. The a0 federation gate

The control plane now has the presence/capacity surface:

```
$ a0 nonetwork federation
hestia federation: GREEN (2/2 hearths)
  http://10.0.0.250:8099       up 200 hestia.ambient.v1   16ms  cap=—
  http://65.108.158.166:9089   up 200 hestia.ambient.v1  382ms  free=1.89GiB/2.00GiB
  wall=775ms serial=790ms speedup=1.02x write=http://65.108.158.166:9089
```

- Every rung is probed concurrently; `serialMs` includes both the health and
  `/stats` reads, so the speedup is honest.
- A rung that does not publish `heatMaxBytes`/`heatBytes` has **unknown**
  capacity, not free capacity. The selector skips known-full rungs and keeps
  unknown ones as a fallback; the router's 413 is why unknown is not trusted as
  headroom.
- `a0 nonetwork federation --require-write` is the **provisioning gate**: exit 1
  unless at least one rung has the configured headroom (1 MiB).
- The artifact publish path now orders the ladder by `orderHearthsByHeadroom`
  before writing, skips known-full rungs, and reports `full-federation` or
  `short-federation` by name when it must refuse. It no longer spends a 413
  round trip on a full router.

**Falsifiers for this section.** A publish to a known-full rung (the test tracks
`/heat` calls on the full base); a receipt with a non-zero vent that is accepted;
a `--require-write` exit 0 with no headroom; a capacity read that treats an
unpublished `heatMaxBytes` as free.
