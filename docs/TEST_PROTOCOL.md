# Whole-system test protocol (no Meta Quest)

Validates the full teleop pipeline — supervisor → socket → driver → arm — using a
**software-mocked Quest**. The mock emits scripted controller poses + button
states (`kinova_teleop/scenarios.py`) that are byte-identical, from the driver's
point of view, to what the real headset will send. Run the stages in order; each
gates the next.

```
Stage 0  Unit + protocol parity            (laptop)          ~seconds
Stage 1  Supervisor logic vs LoopbackDriver (laptop)         ~seconds, self-checking
Stage 2  Supervisor ⇄ C++ socket server --sim (Jetson)       protocol/transport, motion FROZEN
Stage 3  Supervisor ⇄ socket server + real arm (Jetson)      on-robot acceptance
```

The scenarios (`--list-scenarios`):

| scenario | exercises | pass criterion |
|---|---|---|
| `demo` | representative on-camera motion + gripper | smooth follow, gripper cycles, no fault |
| `axis_translations` | control-basis rotation `R_align` | EE moves along each base axis in turn |
| `axis_rotations` | rotation mapping + decoupling | EE rotates; **position does not drift** |
| `gripper_cycle` | gripper channel | `gripper_state` closes/opens/closes |
| `jump_glitch` | teleport-on-glitch guard | `rejected > 0`, no EE lurch |
| `workspace_escape` | workspace box clamp | `ws_clamped > 0`, target stays in box |
| `velocity_spike` | velocity clamp | `vel_clamped > 0`, EE speed bounded |
| `clutch_freeze` | deadman + clean re-engage | EE frozen while released, no jump |

---

## Stage 0 — Unit + protocol parity (laptop)

```
python -m pytest -q
```
**Pass:** all green (52+ tests). This includes the protocol round-trip and the
canonical packet sizes (20/84/157/28/261) — the same sizes the C++
`teleop_protocol_test` asserts. Byte-level cross-language parity was additionally
verified by packing in Python and parsing with the C++ structs (both directions).

## Stage 1 — Supervisor logic vs LoopbackDriver (laptop, self-checking)

The `LoopbackDriver` kinematically simulates the impedance response in-process
(the C++ `SimTransport` is echo-only and does not move), so every behavior is
checked here before any hardware.

**Automated:**
```
python -m pytest tests/test_scenarios.py -q
```
**Pass:** all 9 scenario assertions green.

**Manual / visual (any scenario):**
```
python -m kinova_teleop.run --scenario demo --driver loopback --rate 120 --verbose
```
**Pass:** the live monitor prints `ENGAGED` while the clutch is held, the
`target`/`ee` columns track together and return near home, `grip` cycles, and the
end-of-run summary matches the scenario's expectation line. Spot-check the
behavior scenarios (`jump_glitch` → `rej>0`; `workspace_escape` → `wsclamp>0`;
`velocity_spike` → `vclamp>0`).

## Stage 2 — Supervisor ⇄ C++ socket server in --sim (Jetson)

Validates the real wire protocol + UDP transport + the server's threads against
the actual driver build. **Motion stays frozen** — `SimTransport` echoes a static
state — so this stage proves *plumbing*, not motion.

On the Jetson:
```
./teleop_socket_server --sim --urdf ../models/gen3_7dof_2f85.urdf --port 9095
```
From the supervisor host (or the Jetson), pointed at the server:
```
python -m kinova_teleop.run --scenario demo --driver udp \
    --host <jetson-ip> --port 9095 --rate 60 --verbose
```
**Pass:**
- Server logs that it is listening; no parse errors.
- The supervisor's monitor shows a non-`None` `ee` column (FEEDBACK is flowing and
  parsing) and a steady tick rate.
- `ee` stays constant (frozen sim) — expected; `target` advances with the script.
- Ctrl-C on the server exits cleanly (`[teleop-srv] stopped.`).
- Run a `--scenario` that sends control messages (e.g. trigger a `CLEAR_FAULTS`
  via the recovery path) and confirm the supervisor's `send_control` returns
  acknowledged (the server echoes `last_control_seq`).

## Stage 3 — Supervisor ⇄ socket server + real arm (Jetson, KORTEX build)

On-robot acceptance. **Safety first:**
- Physical **e-stop within reach** for the whole session.
- Start in a comfortable workspace envelope, away from joint limits/singularities.
- Consider a reduced first pass: lower `max_lin_step`/`max_ang_step` and softer
  gains in the YAML config, then restore for the demo.

```
./teleop_socket_server --ip <robot-ip> --urdf ../models/gen3_7dof_2f85.urdf --port 9095
python -m kinova_teleop.run --scenario axis_translations --driver udp \
    --host <jetson-ip> --rate 60 --verbose
```

Run scenarios in increasing aggressiveness and observe the arm:

1. **`axis_translations`** — confirm `R_align`: EE moves the *expected* base-frame
   direction for each controller axis. If forward/right/up are swapped or
   mirrored, adjust `r_align_euler_zyx_deg` in the config and re-run. **This is
   the key calibration step.**
2. **`axis_rotations`** — EE reorients without the base position drifting.
3. **`demo`** — smooth compliant motion through the whole path; gripper cycles
   (once the driver's gripper field is wired) or is a no-op stub if not.
4. **`velocity_spike`** / **`workspace_escape`** — confirm the arm stays bounded
   (no fast lunge, stays inside the box) while the monitor shows `vclamp`/`wsclamp`
   incrementing.
5. **`clutch_freeze`** — releasing the clutch freezes the arm in place; re-engage
   does not jump.

**Fault recovery (do this deliberately):** trigger a protective stop (e.g. push
the arm into a soft limit, or tap the e-stop and release), confirm the supervisor
latches the fault (monitor shows `FAULT`, motion halts), then exercise the
one-keystroke recovery — `CLEAR_FAULTS` followed by `REHOME` — and confirm the arm
clears and gently drives back to the home pose under impedance.

**Pass:** every scenario behaves as in Stage 1, on the real arm, with compliant
motion, all safety limits visibly enforced, and fault recovery working.

---

## Notes

- **Fault injection** is only meaningful on the real arm (the sim has no faults).
  The supervisor's fault *handling* is covered by `tests/test_teleop_loop.py`
  using `LoopbackDriver.inject_fault()`.
- **Gripper** on hardware depends on the driver-side cyclic-interconnect gripper
  field (deferred). Until wired, `gripper_cycle` exercises the command path and
  `gripper_state` round-trips, but the physical gripper may not actuate.
- To add a new mock motion, add a builder to `scenarios.py` and register it in
  `SCENARIOS` + `EXPECTATIONS`; it is immediately available to `--scenario` and
  can get a self-checking assertion in `tests/test_scenarios.py`.
