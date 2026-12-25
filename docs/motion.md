# Checking contact poses and clip transitions

A volleyball pass can start and end with straight arms while the elbows buckle
halfway through. The wrists can also line up at a clip change while the shoulders
twist. The two checks below catch different parts of that problem.

Use `--contract` with `iqmharness check`, or pass the same dictionary to `check` or `export`.

```json
{
  "clips": [
    {"name": "swing", "start": 0, "count": 5},
    {"name": "finish", "start": 18, "count": 8}
  ],
  "pose_checks": [
    {"name": "extended arm", "clip": "swing",
     "points": ["shoulder", "elbow", "wrist"], "min": 145},
    {"name": "joined wrists", "clip": "finish", "first": 0, "last": 3,
     "points": ["wrist", "other_wrist"], "min": 1.6, "max": 2.6},
    {"name": "palm forward", "clip": "finish", "last": 0,
     "points": ["wrist", {"joint": "wrist", "offset": [0, 0, -1]}],
     "axis": [1, 0, 0], "min": 0.9}
  ],
  "transitions": [
    {"from": "swing", "to": "finish", "max_dist": 0.02, "max_deg": 0.1}
  ]
}
```

Replace the example landmark names, ranges, axes and thresholds with those of
your own model. Frames are zero-based. Clip names must be unique. The optional
`first` and `last` indices are inclusive and relative to the clip. Omitting both
checks the entire clip. Each measurement needs at least one inclusive limit.

A string names a joint. An object such as
`{"joint":"thumb","offset":[1,0,0]}` locates a point in that joint’s local frame.
Use an offset from the joint pivot to measure a fingertip. The checker uses
absolute decoded transforms. It evaluates every specified frame even when
`--poses` samples only a few meshes.

| Points | Measurement |
| --- | --- |
| Two | Distance in model units |
| Three | Angle in degrees at the middle point. A straight limb measures 180°. |
| One with `axis` | Signed position along the normalized model axis |
| Two with `axis` | Signed displacement from the first to the second along that axis |

The palm example assumes local −Z faces out of the palm and model +X points
forward. A unit offset makes its projected length a cosine. Signed displacements
also distinguish a side step to the left from one to the right.

A transition compares the final frame of `from` with the first of `to`,
even when the clips are stored far apart. Set both thresholds.
Distances compare joint origins, and angles compare complete joint rotations,
including twist about a straight limb. The invisible bounds helper is excluded.

Reports include `motion_checks` counts. A `motion.pose` error identifies the
rule, clip and frame. A `motion.transition` error identifies both frames and
the worst offending landmark for each failed limit. These checks measure the
stored samples. Review the in-game blend and contact timing separately.
