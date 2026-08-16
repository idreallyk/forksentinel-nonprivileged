# NWPCA thresholds used by `pallet_damage.py`

Source: **NWPCA, *Uniform Standard for Wood Pallets*, 2025 edition.**
<https://cdn.ymaws.com/woodpackglobal.org/resource/collection/E8AADDDE-7CBA-4298-8341-C7F29D0C14FF/Uniform-Standard-Wood-Pallets-2025.pdf>

The standard is copyrighted and is **not** redistributed here.  What follows is
the short list of numbers the damage injector actually consumes, recorded so
the code can be audited without re-deriving them, with the clause each comes
from.  Read the standard itself for the definitions and the figures.

## §5.1.4.3 — stringer notches (the fork opening)

| quantity | value | tolerance |
|---|---|---|
| opening depth to top of notch | 2 in / 51 mm | ±1/8 in / ±3 mm |
| notch length | 9 in / 229 mm | ±1/8 in / ±3 mm |
| notch location (from stringer end) | — | ±3/8 in / ±9.5 mm |
| fillet radius | 1/2–1 1/2 in / 13–38 mm | square notches not acceptable |

Worth stating plainly next to this project's results: the pickup head's
measured cross-track error (1.54 mm RMSE) is **smaller than the pallet's own
±3 mm manufacturing tolerance**, and an order below the ±9.5 mm allowed on
notch position.  Docking precision is not the limiting term; the pallet is.

## §7.1 — conditions requiring repair

Each clause below is one entry in `pallet_damage.build_catalogue()`.

| clause | condition |
|---|---|
| 7.1.1 | missing deckboards, stringers, blocks, or stringerboards |
| 7.1.2 | broken deckboards, stringers, stringer foot, blocks or stringerboards |
| 7.1.3 | splits in deckboards/stringerboards > 1/2 length, if not securely fastenable |
| 7.1.4 | splits in stringers/blocks > 1/2 height or width **and** > 1/2 length |
| 7.1.5 | full-width splits of any length in stringer notches |
| 7.1.6 | missing wood at more than two connections of the same component, exposing ≥1 shank |
| 7.1.7 | missing wood > 1/4 board width **and** > 1/2 board length |
| 7.1.8 | missing wood at any one connection exposing ≥2 shanks (≥1 for 3 1/2 in / 89 mm boards) |
| 7.1.9 | missing wood on panel decks, up to 1 in / 25 mm deep × 10 in / 254 mm long at one edge |
| 7.1.10 | delamination removing > 1/3 of panel thickness |
| 7.1.11 | block twist overhanging pallet sides or ends by 1/2 in / 12.7 mm |

## Table 3 — the severity ladder

Splits, checks and shake are graded by the fraction of the part they run
through.  This is where the four severity levels come from; they are not a
scale invented for this project.

| component grade | split limit |
|---|---|
| Select | 1/4 of part length |
| Premium | 1/3 |
| Standard | 1/2 |
| Utility | 3/4 |
| Economy | must not completely separate the part |

Table 3 note (c): splits are **not permitted at all** in the notch area — which
is why §7.1.5 admits a split "of any length".

## §7.2.7.1 — repair components (not injected, recorded for completeness)

Companion stringers (full length, half, notched, C-block, plug).  Companion
components must be within 1/4 in / 6 mm of the repaired component's height.
C-blocks run ~14–15 in / 356–381 mm; plugs ~4–18 in / 102–457 mm; a notched
block keeps two feet of at least 4 in / 102 mm either side of the notch.

A repaired pallet is visually distinct from both a sound and a damaged one, so
these are worth modelling if "this pallet has been repaired before" ever
becomes a class worth detecting.
