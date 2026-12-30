# IQM in QSS-M

These rules come from reading `Mod_LoadIQMModel`, `R_SetupAliasFrame` and the
skeletal vertex shader in QSS-M 1.7.0. Other engines differ.

| Limit | Value | Enforced here |
| --- | ---: | --- |
| Vertices per model, all meshes together | 65,535 | Export error |
| Joints skinned on the GPU | 64 | Check error |
| Joints accepted by the loader | 256 | Export error |
| Influences per vertex | 4 | Export error |
| Animations | 1,024 | Export error |

## Behaviour to plan for

- **An entity frame selects an animation**, not a pose inside one. One-frame
  animations therefore preserve MDL-style frame numbers. The engine still
  blends between consecutive frames.
- **A blend always takes 0.1 seconds** for one-frame animations. The default
  protocol does not send a frame's duration, so changing `nextthink` does not
  speed it up.
- **A new frame restarts the blend from the last frame sent**, not from the pose
  on screen. Interrupting a blend between distant poses makes the model jump.
- **Blending averages matrices**, one parent-relative matrix per joint, without
  normalizing them. A limb that turns 90° in one blend is 29% shorter halfway.
  [`blend_checks`](motion.md#limbs-that-shrink-between-poses) measures this.
- **Skinning is linear.** Matrices are averaged, so a joint that bends or twists
  far loses volume. Put a halfway helper joint at elbows, knees, wrists and
  shoulders. A blend through one helper crosses half the angle each time.
- **Culling uses the bind mesh.** Its bounds must enclose every pose.
  `add_cull_bounds` adds eight vertices on a joint that is scaled to zero.
- **Joint and pose counts must match**, or the skeleton is ignored.
- **Vertex colours multiply the lighting.** They suit baked occlusion.
- **Header flags become model flags** (rocket trail, rotation and so on). The
  exporter leaves them zero.
- **Positions are floats.** MD3's 1/64-unit grid, and the crease repairs it
  needs, do not apply. Animation channels have 16 bits over each channel's range.
- Dedicated servers load positions only; hit tests still use entity boxes.

## Flat marks on the ground

Footprints, scorch marks and other decals can share one IQM. The lessons here
come from the sand prints in
[Quake Beach Volleyball](https://github.com/timbergeron/quake-beach-volleyball/blob/main/prints.py).
The alpha and lighting rules were also read in the QSS-M source in December 2026.

- **Give each mark its own quad and joint.** Every frame leaves one joint at
  scale 1 and shrinks the others to 0.001, so `self.frame` picks the mark. One
  model and one atlas then serve them all. At exactly 0 the check reports
  collapsed faces. The 64-joint limit still applies, and `add_cull_bounds`
  uses one.
- **Set the entity's `alpha` below 1 for soft edges.** The engine finds
  see-through skin pixels by itself only in MD3s. An IQM at full alpha draws
  its skin's transparent pixels solid; `self.alpha = 0.99` turns blending on.
- **Expect a model to look brighter than the floor.** QSS-M's shading
  multiplies the light on an upward face by 1.7, and `gl_overbright_models`
  caps the light and then doubles the result. In full sun a plain dark grey
  skin measured 1.67 times its texture value, against about 1.13 for the sand
  beside it. The prints use 0.68 of the sand's colour to match. Measure with a
  skin dark enough not to clip.
- **Do not turn a mark that has shading painted in.** Its lit side would turn
  with it. Paint one frame per heading instead; the prints use 16.
- **Tilt it to the slope.** For ground rising by `sx` and `sy` per unit along
  X and Y, `angles_x = sx*57.3` and `angles_z = sy*57.3` fit an unturned mark
  on gentle slopes.
- **Budget the count.** 480 blended prints took the mean frame from 0.75 to
  1.81 ms on one Apple silicon Mac.
