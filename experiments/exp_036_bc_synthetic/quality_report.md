# Synthetic branch quality report

## Audited passing artifacts

- `branches_v3.npz`: 400 same-snapshot groups; all stored branch actions pass
  the model `action_mask` check.
- `branches_v4final_{train,val,test}.npz`: 500 combat groups with template
  held-out splits. The low-HP bait template intentionally constructs response
  conditioned rank swaps; it is not an estimate of natural swap frequency.
- `v5_{train,val,test}.npz`: the prior export is not accepted as a delivery
  dataset. Its delivery rows were rejected because the observed exit target
  was not reliably a decoder-selectable public candidate.

## Contested-gear status

No contested-gear dataset is claimed here. The earlier gear-choice fixture
used a hero-only engine and therefore did not have a competing mouse. It is
not labeled or treated as contested. A valid contested fixture must place a
real rival mouse in the same engine snapshot, issue the identical rival
command for every branch, decode both branch actions through the public action
decoder, and verify realized pickup/ownership outcomes.

Delivery is covered by the independently audited fixture in
`experiments/exp_038_group_rollouts/pickup_delivery_fixture.py`.
