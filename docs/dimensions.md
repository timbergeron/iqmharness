# Checking a model's real size

Pick one scale for the whole game and convert every rulebook figure with it.
The [beach volleyball mod](https://github.com/timbergeron/quake-beach-volleyball)
uses 32 units per metre, so 1.97 m is 63.1 units.

## Measure the pose the player sees

`dimensions` in a contract compares the **bind mesh** only. An athlete's bind
pose stands upright, while the game shows bent knees and a lowered head. The
volleyball athlete, cap included, measures 1.97 m in the bind pose and 1.84 m
in its first ready frame. State which one a height refers to.

`size_checks` measures the drawn vertices of a chosen pose:

```json
{
  "size_checks": [
    {"name": "standing height", "frame": "bind", "axis": [0, 0, 1], "min": 62.4, "max": 63.7},
    {"name": "ready height", "frame": "ready000", "axis": [0, 0, 1], "min": 57, "max": 60}
  ]
}
```

- `frame` is `"bind"`, a frame name or a zero-based frame number.
- `axis` is the direction to measure along, in model axes. Its length is ignored.
- `meshes` is an optional list of mesh names or globs. Use it to leave out a
  cap or measure an antenna by itself.
- Give `min`, `max` or both, in model units.

A failure is a `scale.pose` error. The report lists every result under `sizes`.
The invisible culling helper is never counted.

Each listed pose is skinned once. One pose of the 30,000-vertex athlete takes
under a second in pure Python; skinning all 1,024 ran past two minutes. Name
the poses that matter. For the reach of the whole library, read the pose bounds
stored in the file, which are conservative.

## Compare the eyes with the game camera

In first person the camera sits at `origin + view_ofs`, whatever the model does.
Measure the eyes in the idle pose with a [pose check](motion.md):

```json
{
  "clips": [{"name": "ready", "start": 0, "count": 3}],
  "pose_checks": [
    {"name": "eyes at camera height", "clip": "ready",
     "points": [{"joint": "head", "offset": [3.3, 0, 4.12]}],
     "axis": [0, 0, 1], "min": 26, "max": 28}
  ]
}
```

The offset belongs to that rig; find your own from the eye vertices. This
example fails on the volleyball athlete: its eyes are about 30.7 units above the
origin and `view_ofs` is 27. With soles at −24, that is 1.71 m against 1.59 m.
A gap can be a design choice, such as keeping the view below the net tape at
the top of a jump. Record it as one.

## Check against the rules, then against footage

- Take sizes from the published rules, with the edition and rule number. Many
  give a range: a beach volleyball is 66 to 68 cm around, so test both ends.
- Measure the exported file. A constant in the generator can be right while the
  mesh is not.
- Measure round things by their widest vertices. A faceted ball is narrower
  between vertices.
- Game code often repeats a size, such as a ball radius or net height. Compare
  it with the model in a test, since either can change alone.
- Players on film are rarely upright. Heights measured from a broadcast came out
  between 1.88 and 1.97 m, so footage supports a height but cannot set it.
