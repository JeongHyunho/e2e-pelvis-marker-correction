# Test data

The 13 test trials of the paper: treadmill walking of the four test participants (P1 to P4) on different days,
without an exoskeleton. `data.zip` from the release unpacks here. `trials.csv` lists the trials.

Each trial folder contains:

| File | Content |
|------|---------|
| `markers.csv` | 14 lower-limb markers and the 4 alternative pelvis markers (`l.f.pelvis`, `r.f.pelvis`, `l.b.pelvis`, `r.b.pelvis`) |
| `grf.csv` | force (N), free moment (N m) and point of application of each foot |
| `coordinates_full_marker.csv` | IK with the pelvis landmark markers (ground truth) |
| `coordinates_no_landmark.csv` | IK with the alternative pelvis markers (uncorrected) |
| `features.csv` | network inputs |
| `strides.csv` | heel strike to the next heel strike of the same foot (s) |
| `model.osim` | OpenSim model scaled to the participant |

The tables are sampled at 100 Hz and start with a `time` column (s). Units are m and rad. The lab frame has X
forward, Y up and Z to the right.

Input features, all from the no-landmark IK pose:

- `res_*`: residual of each alternative pelvis marker (measured minus model marker) in the pelvis frame, divided by
  the mean distance between the four markers.
- `thigh_*_r6d_*`: orientation of each femur relative to the pelvis (first two columns of the rotation matrix).
- `knee_angle_*`: knee flexion angles.

Processing:

- Markers: gap filling, spike removal, 6 Hz zero-lag fourth-order Butterworth filter.
- Ground reaction: the 2000 Hz force plate signals were sampled at the marker frames, 16 ms after each frame to
  align them with the kinematics, without filtering, and set to zero outside stance.
- Stance and strides: stance when the vertical force, filtered at 15 Hz, exceeds 50 N for 0.3 to 1.2 s; strides of
  0.6 to 1.6 s.

License: CC BY 4.0. The models are scaled from the OpenSim Gait2354 model (CC BY 3.0), whose credits are kept in
each file.
