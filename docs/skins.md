# Skins and lettering

Lessons from matching the [beach volleyball net](https://github.com/timbergeron/quake-beach-volleyball)
to broadcast footage in QSS-M.

## Leave room for the light

QSS-M's vertex lighting can raise a skin above its painted colour. On that
sunlit beach, faces toward the sun showed about 1.5 times the paint and shaded
ones about 0.76. A red of 214 therefore clipped at 255 in the sun, and its
painted creases vanished. A red of 152 rendered at about 238.

- Measure the gain on a sunlit and a shaded face of your own map, then keep the
  paint below `255 / gain`.
- Luminance hides this for saturated colours. That clipped red has a luma of
  only 65, so `max_p95_luma` passes it. Use `max_p95_channel` for team colours,
  pads and flags. It is a percentile over UV vertices, so a small bright part of
  a mostly dark atlas can still slip through.
- Compare sunlit and shaded faces with a reference separately. An average hides
  a clipped side behind a dark one.

## Keep neighbours out of small mip levels

At mip level *n*, one texel averages a square of 2ⁿ × 2ⁿ. A thin white tape near
a red pad in the atlas picked up red lines at a distance, though it was clean up
close.

- Inset the UVs of thin parts, and fill the gutter with the colour of the part
  most likely to be seen small. Pale gutters suit white parts.
- Raise `uv_gutter`'s `radius` to `2ⁿ` for the smallest mip you expect to see.
  Lettering near a UV vertex also counts as a sharp jump, so allow for it in
  `max_bleed`. Confirm with a distant capture.

## Lettering on both sides

Extruding one strip around an object mirrors its print on one side. Give each
side its own UVs, and list the print's atlas boxes in `readable_uv` so a later
change cannot flip them.

## Counts and collision

- Report counts from the exported file. `add_cull_bounds` adds eight vertices
  and three triangles, so the source mesh reads slightly low.
- A model has no collision of its own shape. When game code holds a simplified
  shape, keep its numbers beside the generator and test them against the posed
  vertices. The net's pads were 10–15 cm wider than their collision until such a
  test existed.
