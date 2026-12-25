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
