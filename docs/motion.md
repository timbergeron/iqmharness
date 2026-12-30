# Checking contact poses, planted feet and clip transitions

A volleyball pass can start and end with straight arms while the elbows buckle
halfway through. The wrists can also line up at a clip change while the shoulders
twist. The checks below catch different parts of that problem.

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

## Branching at contact

By default a transition compares the final frame of `from` with the first of
`to`, even when the clips are stored far apart. Set `from_frame` or `to_frame`
to select a different sample in either clip. Both indices are zero-based and
relative to their own clip. A blocker can branch into a wrist fold while the
arms are still extended. Comparing the last frame would check the landing.

```json
{"from": "block_l", "from_frame": 8, "to": "fold_l_r", "to_frame": 0,
 "max_dist": 0.02, "max_deg": 0.1}
```

Set both thresholds. Distances compare joint origins, and angles compare complete joint rotations,
including twist about a straight limb. The invisible bounds helper is excluded.

Reports include `motion_checks` counts. A `motion.pose` error identifies the
rule, clip and frame. A `motion.transition` error identifies both frames and
the worst offending landmark for each failed limit. These checks measure the
stored samples. Review the in-game blend and contact timing separately.

## Checking a plant through a loop

A walking animation plays in place while the game moves the entity. To detect
sliding, add the entity's travel back to a point on the foot. This example
checks a trailing foot in a 30-sample shuffle covering 60 units to the left.

```json
{
  "clips": [{"name": "shuffle_l", "start": 110, "count": 30, "loop": true}],
  "plant_checks": [
    {"name": "trailing foot", "clip": "shuffle_l",
     "point": {"joint": "foot.R", "offset": [5, 0, -2.5]},
     "first": 21, "last": 0, "step": [0, 2, 0], "max_drift": 0.6}
  ]
}
```

`step` is the translation per sample in model axes. Divide the stride vector
by the sample count for a loop with no duplicated endpoint. Use a zero vector
for stationary support.

Use an offset from the ankle to the ball of the foot. The ankle itself
moves when the heel rises. Allow for the actual toe angle on the exported rig.

The checker compares each corrected point with the first point, so gradual
sliding accumulates. A plant spans at least two samples. The inclusive range
defaults to the entire clip. Only a clip marked `"loop": true` can have
`first > last`. Here the checker visits 21 through 29, then 0, with 18 units
of travel at sample 0. `max_drift` is a nonnegative 3D distance in model units.
A `motion.plant` error gives the absolute anchor and failing frame and the drift.
The report counts `plants` and `plant_samples`, including the anchors.

## Limbs that shrink between poses

Every stored pose can be right while the motion between them is wrong. QSS-M
averages matrices over 0.1 seconds, so an arm that swings a long way in one
update cuts across the arc and shortens. `blend_checks` repeats that arithmetic
at the halfway point, where a single turn shrinks most.

```json
{
  "clips": [{"name": "swing", "start": 0, "count": 17}],
  "blend_checks": [
    {"name": "hitting arm", "clip": "swing", "points": ["shoulder", "wrist"],
     "advance": 1, "max_shrink": 0.03}
  ]
}
```

`advance` is how many poses the game moves on per update, 1 by default. A clip
stored at 60 poses a second but sent every 0.1 seconds advances 6. `max_shrink`
is a fraction of the shorter of the two stored distances. A looping clip also
checks the blend from its end to its start, unless `first` or `last` is given.
Limit the range to poses the game really shows. A `motion.blend` error names the
worst pair of frames.

The volleyball athlete shows the difference. The figures are the greatest
shoulder-to-wrist shortening in each clip:

| Clip | Stored rate | Sent every 0.1 s | Every pose sent |
| --- | ---: | ---: | ---: |
| Spike | 60/s | 29.8% | 0.5% |
| Approach | 60/s | 36.1% | 1.0% |
| Forearm pass swing | 24/s | 2.3% | 0.6% |

So give fast swings and sprints a pose for every server step, and send a new
frame each step. Each blend then covers little ground, about one step behind.
Slow clips can stay at 24 a second with a new frame every 0.1 seconds, which
saves poses for the 1,024 limit. When a dense clip follows an unrelated pose,
send a frame 0.1 seconds ahead and hold it until that first blend ends.

## Keep speed through a key

Easing in and out between every pair of keys brings the limb to rest at each
one. A swing then pauses at the layback and again at contact. Use a curve that
keeps its speed through a key, and let it rest only where the motion turns or
holds. Carry the speed across clips that join, too. Matching the joining poses
with `transitions` does not check speed. The volleyball tests require the hand
to reach contact at 90% or more of its top speed and to leave at a similar one.

## Building footwork from motion capture

The [volleyball gaits](https://github.com/timbergeron/quake-beach-volleyball/blob/v0.8.0/player_assets.py)
started from keyed steps and were rebuilt from the
[CMU motion capture database](https://mocap.cs.cmu.edu). What carried over:

- **Check the cadence first.** The old run covered 60 units per stride, so at
  170 units/s it took 2.8 strides a second. The captured runs took 1.25 to 1.5,
  with strides of 2.6 to 3.1 leg lengths. A longer stride fixed the pattering
  that no change to the pose could.
- **Store a cycle, not a take.** Cut each take from one foot strike to the next,
  divide lengths by leg or arm length, and average several strides and runners.
  The run needed only 24 samples of a few curves.
- **Let the capture drive the swing and the game drive the stance.** Fix the ball
  of the planted foot to the ground at the entity's exact travel. Join the
  captured swing at the same position *and* speed, or the foot snaps.
- **Leave a flight.** Each foot was down for 27% of the run and 34% of the jog.
  At 50% or more a run becomes a fast walk.
- **Stay inside the leg's reach.** Inverse kinematics locks the knee when a
  trailing foot goes too far, then pops as it returns. Ease toward full length.
- **Land the same foot at the same phase in every gait.** A jog can then open
  into a run mid-stride. Use separate speeds for changing up and down.
- **Measure what a plant check misses.** A side step with no sliding still
  brought the feet too close and locked the trailing knee. Add `pose_checks`
  for the gap between the feet and for knee angles from the capture.
- **Read the licence.** CMU allows commercial use and asks for an
  acknowledgment. LAFAN1 is CC BY-NC-ND, which rules out most adapted game models.

Compare the result with footage of the sport. The clean captures needed more
lean, knee drive and bounce to look right on sand.

## Applying the checks to both hitting hands

The [volleyball rigs](https://github.com/timbergeron/quake-beach-volleyball/blob/56d727dcaefbf232fdb886f6efa8a50bd82a318b/motion_contract.py)
share 992 frame numbers between the athlete and the first-person hands.
The hands add 31 frames for a wrist-away cut, leaving one animation slot
under QSS-M's 1,024 limit. Keep the clip table with the binary. A shared
frame number gives both views the same timing, while the camera rig needs
its own reach, palm and visibility limits.

- **Mirror selected clips.** For an attack or serve, exchange paired joints
  and reflect the absolute transforms across Y. With `S = diag(1, -1, 1)`,
  use `S R S` for the rotation and `S p` for the position. Reflect the local
  landmark offsets and signed test axes too. Recompute bounds and check the
  decoded variant. Leave kit lettering, court-relative defense and footwork
  loops unchanged.
- **Check the order of the steps.** In the 37-sample approach, the guide
  foot leads at 4, the hitting foot brakes at 14 and the guide foot closes
  at 20. With +X forward, project the vector from hitting foot to guide foot
  onto X. It should measure at least 12, at most −18, then 4 to 7 units.
  A distance alone would accept the wrong lead. Check the skinned soles
  separately to establish ground contact.
- **Replay the event.** A joint landmark can pass while the surface misses
  the ball. The [game tests](https://github.com/timbergeron/quake-beach-volleyball/blob/56d727dcaefbf232fdb886f6efa8a50bd82a318b/test_mod.py)
  record the impact frame and ball center, then measure the posed hand or
  forearm in the same coordinate system. Exercise both court directions
  and both hitting hands. Review low-speed blends and fast swings in motion.
