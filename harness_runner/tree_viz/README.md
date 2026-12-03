# tree_viz — the harness-evolution search tree, in a browser

Static viewer for a memory root produced by `rlhevo_training/harness_evolution/evolve.py`.
Two files do the work: `build_tree_data.py` reads the tree once into `data.json`, and
`index.html` renders it with no build step, no dependencies and no network access.

## Use it

```bash
cd harness_runner/tree_viz

python3 build_tree_data.py ../../C_harness_evolution_step0/memory_tree
python3 -m http.server 8777 --bind 127.0.0.1 --directory .
```

Then from your laptop:

```bash
ssh -N -L 8777:127.0.0.1:8777 USER@203.0.113.0   # aiprover-agents-vm
```

and open <http://localhost:8777>. `--bind 127.0.0.1` keeps the port off the network; the
tunnel is the only way in.

Point `build_tree_data.py` at any memory root — the page reads whatever `data.json` holds,
so a later run needs only a rebuild and a refresh.

## What you are looking at

Every circle is one harness, produced by one round.

- **Filled circle, solid edge** — accepted: it beat the best fitness anywhere in memory and
  became selectable as a parent.
- **Dashed outline, dashed edge** — rejected: kept in the tree as evidence for later rounds,
  never built on. Several rejected nodes still beat their own parent.
- The **ringed** node is the best harness found. The heavy edges trace the accepted chain
  from the seed to it.

The two layouts show the same 16 nodes and the same 15 parent edges; only what the
coordinates mean changes, so a selection survives switching between them.

- **Fitness tree** (default) — across: the round it was tried. Up: the fitness it scored.
  Lineage and progress become one picture: the rising chain is the accepted line, and every
  branch that drops away was a rejected attempt. The dashed rule marks the seed's score.
- **Structure tree** — across: depth in the lineage, i.e. how many mutations from the seed.
  Down: siblings in round order. This is shape only — vertical position carries no score, so
  use it to see how wide or deep the search went, not how well anything did.

Click any node — or any table row — for its mechanism, the failure it targeted, the outcome
histogram with its change against the parent, per-domain fitness, tool-call mix and cost.

## Design notes

- Accept/reject is carried by **shape first** (filled vs dashed outline) and colour second.
  The obvious encoding — green vs red — fails colour-vision separation badly (ΔE 4.1 for
  deuteranopia, against a floor of 8), so it is not used.
- The outcome bars are one hue with direct labels: a six-step single-hue ordinal ramp cannot
  clear the lightness-gap floor on a light surface, and bar length carries the value anyway.
- Dark mode is a selected set of steps for the dark surface, not an inversion. It follows the
  OS setting and the in-page toggle overrides it.
- The y-axis is zoomed to the observed range rather than anchored at zero: the nodes span
  about 0.09, so a full-range axis would flatten the whole search into a smear.
