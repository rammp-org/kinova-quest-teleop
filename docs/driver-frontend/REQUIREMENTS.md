# Driver-side teleop frontend — minimum requirements

**Audience:** the `kinova-gen3-driver` dev agents/sessions who will implement the
socket-server frontend.

**Goal:** add a UDP socket server to `kinova-gen3-driver` that lets an external
process drive `CartesianImpedanceMode` and read robot feedback. It must be
**byte-for-byte compatible** with the already-built, already-tested Python
supervisor in the `kinova-quest-teleop` repo. The supervisor is the client; this
frontend is the server.

The authoritative contract is the Python module
`kinova_teleop/protocol.py` (in the supervisor repo). A **working reference
implementation** of everything below is preserved here:
- `reference/teleop_protocol.h.ref` — the packet structs (compiles, sizes verified)
- `reference/teleop_socket_server.cpp.ref` — a full draft server (RT wiring + threads)
- `reference/driver-lib-changes.patch` — the minimal library change for `clear_faults`

Treat these as a reference to adopt, adapt, or rewrite — the **hard requirement
is the wire contract and the behaviors**, not this particular code.

---

## 1. The wire protocol (HARD contract — must match exactly)

UDP. Little-endian. Fixed-size, **packed (no padding)** packets. The host is
little-endian (x86_64 / aarch64), matching Python's `<` struct format. Use
`#pragma pack(1)`.

Constants: `magic = 0x4B544C50` ("KTLP"), `version = 1`, `NUM_JOINTS = 7`.

Every packet begins with a 20-byte header:

| field | type | bytes |
|---|---|---|
| magic | u32 | 4 |
| version | u16 | 2 |
| msg_type | u16 | 2 |
| seq | u32 | 4 |
| timestamp_ns | u64 | 8 |

`msg_type`: `POSE_TARGET=1, SET_GAINS=2, CONTROL=3, FEEDBACK=4`.

**These exact total packet sizes are the acceptance check** (header + body).
A `static_assert` on each struct size is required:

| message | total bytes | body layout (after header) |
|---|---|---|
| POSE_TARGET | **84** | `pos[3] f64`, `quat_wxyz[4] f64`, `gripper f32`, `flags u32` |
| SET_GAINS | **157** | `Kx[6] f64`, `Dx[6] f64`, `nullspace_kp f64`, `nullspace_kd f64`, `pinv_damping f64`, `torque_limit f64`, `gain_ramp_s f64`, `nullspace_on u8` |
| CONTROL | **28** | `command u32`, `control_seq u32` |
| FEEDBACK | **261** | `q[7] f64`, `qd[7] f64`, `tau[7] f64`, `ee_pos[3] f64`, `ee_quat_wxyz[4] f64`, `gripper_state f32`, `fault u8`, `frame_id u64`, `last_control_seq u32` |

Semantics:
- **Quaternions are `w, x, y, z`** (Eigen `Quaterniond(w, x, y, z)`). Normalize on receipt.
- **Positions are meters, in the robot base frame.**
- `flags`: bit0 `ENGAGED`, bit1 `FREEZE`.
- `ControlCmd`: `CLEAR_FAULTS=1, REHOME=2, FREEZE=3, SHUTDOWN=4`.
- `Vector6` gain layout is `[x y z | rx ry rz]` (matches `CartesianImpedanceParams`).

## 2. Socket / transport model

- **Single UDP socket**, server binds a configurable port (default **9095**).
- **Latest-wins**: act on the most recent `POSE_TARGET`; no ordering/reliability
  needed for the high-rate stream.
- Learn the client address from inbound packets; stream `FEEDBACK` back to that
  source address. (No separate feedback port / no client-side bind needed.)
- Validate `magic` + `version` + minimum size on every packet; drop malformed.

## 3. Inbound message handling

- **POSE_TARGET** → `mode.set_target(Pose{p, Quaterniond(w,x,y,z)})`. Store the
  `gripper` value (see §6). All `set_target`/`set_gains` calls must come from a
  **single thread** (the mode's setters are single-writer lock-free).
- **SET_GAINS** → fill `CartesianImpedanceParams` from the packet → `mode.set_gains(p)`.
- **CONTROL**:
  - `CLEAR_FAULTS` → runtime fault recovery (see §5).
  - `REHOME` → `mode.set_target(home_pose)`, where `home_pose` is captured once
    at startup as `fk(q)` of the initial feedback. (Compliance + the supervisor's
    own velocity clamp make the approach gentle; no separate ramp needed driver-side.)
  - `FREEZE` → set target to the current EE pose (`fk` of the latest feedback).
  - `SHUTDOWN` → stop the loop.
  - **Always** echo the received `control_seq` into the next FEEDBACK's
    `last_control_seq`. The supervisor resends control messages until it sees
    this ACK, so the echo is required even if the underlying action is a no-op.

## 4. Outbound feedback stream

- Publish at **~100–200 Hz** (the reference uses ~150 Hz / 6 ms).
- Fill from the latest `JointFeedback`: `q`, `qd`, `tau`, `fault`, `frame_id`.
- Compute `ee_pos` / `ee_quat_wxyz` via `Dynamics::fk(q)` on a **non-RT thread
  that owns its own `Dynamics` instance** (`fk` is RT-safe but not safe to share
  across threads).
- `gripper_state` = last commanded gripper until real gripper feedback exists.
- `last_control_seq` = the most recently ACKed control_seq.

## 5. Driver-library changes required

1. **Feedback must escape the RT loop.** Today nothing publishes robot state out
   of `RtExecutor::run` (`CycleSample` is timing-only; `JointFeedback` is a stack
   local). The reference solves this **without touching the driver core** via a
   `Transport` **decorator** (`FeedbackTap`) that snapshots `fb` in
   `exchange()`/`receive()` into a single-writer/single-reader **seqlock**, read
   by the feedback thread. Any equivalent latest-value snapshot is acceptable;
   it must add **no allocation/lock on the RT path**.

2. **Runtime `clear_faults`.** The library only clears faults once at connect.
   Add a default-no-op `virtual void clear_faults() {}` to `Transport` and
   override in `KortexTransport` to call `base->ClearFaults()` and re-enter
   low-level servoing (re-seed). This is the only change to existing library
   files; see `reference/driver-lib-changes.patch`. `SimTransport` inherits the
   no-op.

3. **Gripper (deferred, not required for first bring-up).** No gripper command
   path exists. The protocol already carries a `gripper` field; when wired, add a
   gripper field to `JointCommand` and populate the cyclic
   `interconnect.gripper_command` in `KortexTransport` (the low-level path that
   coexists with `LOW_LEVEL_SERVOING`; do **not** use the high-level
   `SendGripperCommand` while in low-level servoing). Stub in `SimTransport`.

## 6. Threading model

Mirror the existing app pattern (`apps/benchmark_cartesian_impedance.cpp`):
- **Main thread**: `RtExecutor::run(g_stop)` — owns the 1 kHz RT loop (blocks).
- **RX thread**: receive + dispatch; the *only* caller of `set_target`/`set_gains`.
- **Feedback thread**: snapshot → `fk` → send FEEDBACK.
- Seed `home_pose` after `connect()` + `set_servoing_low_level()` via one
  `receive()` + `fk(q)`.

## 7. Build

- New executable target (e.g. `teleop_socket_server`) mirroring the existing app
  CMake block, including the `KINOVA_NO_KORTEX` / `_OS_UNIX` guard so it builds in
  both sim-only and KORTEX modes.
- **Raw POSIX sockets** (`<sys/socket.h>`, `<netinet/in.h>`, `<arpa/inet.h>`) —
  no new dependencies; sockets are in libc on Linux.

## 8. Acceptance criteria

1. **Protocol parity**: `static_assert` sizes are `20 / 84 / 157 / 28 / 261`
   (header/POSE_TARGET/SET_GAINS/CONTROL/FEEDBACK). These already match the
   Python codec's `tests/test_protocol.py`.
2. **Sim bring-up** (`--sim`): the supervisor (`python -m kinova_teleop.run
   --driver udp`) connects, POSE_TARGET is accepted, and the FEEDBACK stream
   parses. (Motion stays frozen — `SimTransport` is echo-only; expected.)
3. **Real-arm** (KORTEX build): the scripted mock drives visible **compliant**
   EE motion; `R_align`, velocity/workspace clamps, deadman freeze, and the
   one-keystroke `CLEAR_FAULTS` + `REHOME` recovery all work.
4. **No RT regression**: cycle-time telemetry unchanged vs. the impedance
   benchmark (the snapshot/seqlock adds only a bounded copy on the RT path).

## 9. Quick cross-check against the supervisor

From the `kinova-quest-teleop` repo, the client side that must interoperate is
`kinova_teleop/driver_client.py` (`DriverClient`) and `kinova_teleop/protocol.py`.
Run its protocol tests for the canonical sizes:

```
python -m pytest tests/test_protocol.py -q
```
