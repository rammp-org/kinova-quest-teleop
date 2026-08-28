# kinova-quest-teleop

VR teleoperation supervisor for a Kinova Gen3 (7-DoF) + Robotiq 2F-85, driven from a
Meta Quest controller. This repo is the **Python supervisor**: it reads controller
poses from the headset, maps them to end-effector targets, enforces safety limits,
and streams targets over UDP to the C++ low-level driver.

```
Quest  ──USB/adb──▶  Mac (this repo)  ──UDP:9095──▶  Jetson: teleop_socket_server  ──▶  Gen3 arm
        controller     mapping +                      1 kHz Cartesian impedance
        pose+buttons   safety
```

The supervisor runs fine with **no robot and no headset** — there is a kinematic
loopback driver and a scripted mock controller — so you can get the whole install
verified before any hardware is involved.

---

## Prerequisites

macOS with [Homebrew](https://brew.sh), Python **3.10+**, and a Quest headset with a
USB-C cable. Verified on macOS 26.5 (Apple Silicon) with Python 3.14.

---

## Install

### 1. adb

```bash
brew install --cask android-platform-tools
adb version   # should print a version, not 'command not found'
```

If you already have Android Studio, you may end up with two `adb` binaries at
different versions, which produces `adb server version (N) doesn't match this
client` — see [Troubleshooting](#troubleshooting).

### 2. git-lfs — do this BEFORE cloning oculus_reader

This is the step that silently breaks everything if you skip it.

`oculus_reader` ships the headset-side Android app (`teleop-debug.apk`, 7.5 MB) through
**Git LFS**. Clone without git-lfs configured and you get a **132-byte text pointer**
where the APK should be. Nothing errors at clone time, nothing errors at install
time — it only fails later, when the reader tries to push the app to the headset.

```bash
brew install git-lfs
git lfs install        # once per user account, not per repo
```

### 3. Clone oculus_reader

```bash
cd ~/atdev    # or wherever you keep repos
git clone https://github.com/rail-berkeley/oculus_reader.git
```

**Verify the APK is real before going further:**

```bash
ls -l oculus_reader/oculus_reader/APK/teleop-debug.apk
# GOOD: 7500599 bytes
# BAD:  132 bytes  -> LFS pointer, see the fix below
```

If you got 132 bytes, the clone is salvageable — no need to re-clone:

```bash
cd oculus_reader && git lfs install && git lfs pull
```

> **Why not `pip install git+https://...`?** Because whether pip's clone runs the LFS
> smudge filter depends on your global git config, and when it doesn't you get the
> pointer file again with no signal that anything is wrong. Cloning explicitly lets
> you check the byte count, which is the only reliable tell.

> **Quest 3 note.** Upstream's README says active development moved to
> [jborbik/oculus_reader](https://github.com/jborbik/oculus_reader). We are on
> `rail-berkeley` `main` and it works on a Quest 3 — if you hit headset-side trouble
> the fork is the first thing to try.

### 4. Clone this repo and install both packages

```bash
cd ~/atdev
git clone <this-repo-url> kinova-quest-teleop
cd kinova-quest-teleop

python3 -m venv .venv
./.venv/bin/pip install --upgrade pip
./.venv/bin/pip install -e ../oculus_reader          # pulls in numpy + pure-python-adb
./.venv/bin/pip install -e ".[dev]"                  # supervisor + pytest
```

Both go in **editable** mode so the checkouts stay the source of truth.

Confirm the wiring:

```bash
./.venv/bin/python -c "
from oculus_reader.reader import OculusReader
from kinova_teleop.pose_source import OculusPoseSource
print('imports OK')"
```

---

## Quest headset setup

### Developer mode (one-time, per headset)

1. Create a Meta developer organization at
   <https://developer.oculus.com/manage/organizations/create/> (or get added to an
   existing one). Developer mode is gated on org membership — this is not optional.
2. In the **Meta Horizon** phone app: select the headset → **Headset settings** →
   **Developer mode** → on.
3. Reboot the headset.

### USB debugging authorization (one-time, per computer)

Plug the headset into the Mac and run `adb devices`. The first time, the serial shows
as `unauthorized` and an **Allow USB debugging?** prompt appears *inside* the headset —
put it on and accept, checking "always allow from this computer".

```bash
adb devices -l
# 2G97C5ZJ3102K0   device usb:32-1.1 product:eureka model:Quest_3
#                  ^^^^^^ must say "device", not "unauthorized" or "no permissions"
```

### Keep it awake

The Quest sleeps the moment it is not being worn, and a sleeping headset stops
tracking — the reader connects fine and streams an identity pose with an empty button
dict, which looks like a code bug and is not one. Defeat the proximity sensor:

```bash
adb shell input keyevent KEYCODE_WAKEUP                          # wake now
adb shell am broadcast -a com.oculus.vrpowermanager.prox_close    # pretend it is always worn
adb shell svc power stayon usb                                    # stay awake on USB
```

Check it took: `adb shell dumpsys power | grep mWakefulness=` should say `Awake`.

`prox_close` does **not** survive a headset reboot — re-run it after each one. To undo:
`adb shell am broadcast -a com.oculus.vrpowermanager.automation_disable`.

---

## Verify the install

Three checks, cheapest first. Each gates the next.

**1. Unit tests — no hardware at all**

```bash
./.venv/bin/python -m pytest -q     # all green (82 tests at time of writing)
```

**2. Supervisor against the loopback driver — still no hardware**

```bash
./.venv/bin/python -m kinova_teleop.run \
    --scenario demo --driver loopback --rate 120 --max-ticks 300 --verbose
```

The `target` and `ee` columns should track each other, `grip` should cycle 0 → 1 → 0,
and the run should end with `rejected=0 vel_clamped=0 ws_clamped=0 faults=0`.

**3. Headset streaming — Quest plugged in and awake**

```bash
./.venv/bin/python -m oculus_reader.reader
```

On the first run this pushes the APK to the headset (`APK installed successfully.`),
launches it, and then prints a `(transforms, buttons)` tuple every 0.3 s. You want a
`'r'` (or `'l'`) key in the transforms dict holding a 4x4 matrix that **changes as you
move the controller**, and a non-empty buttons dict. Ctrl-C to stop.

If transforms is `{}` and buttons is `{}`, the headset is asleep — see above.

---

## Running

The clutch is a **deadman**: hold the **grip** button to engage, release and the arm
latches in place. The **index trigger** (analog, 0..1) drives the gripper.

**Against the loopback driver** — proves the whole Quest → mapping path with no robot:

```bash
./.venv/bin/python -m kinova_teleop.run --source quest --hand r \
    --driver loopback --config config.yaml --rate 60 --verbose
```

**Against the real arm** — start the C++ server on the Jetson first:

```bash
# on the Jetson
cd ~/kinova-gen3-driver/build_kortex
./teleop_socket_server --ip <robot-ip> --urdf ../models/gen3_7dof_2f85.urdf --port 9095

# on the Mac
./.venv/bin/python -m kinova_teleop.run --source quest --hand r \
    --driver udp --host <jetson-ip> --port 9095 --rate 60 --verbose
```

Swap `--ip <robot-ip>` for `--sim` on the server to exercise the wire protocol and
transport with the arm frozen — worth doing once on a new network path.

Prefer a wired connection between the Mac and the Jetson. On WiFi this link is the
loosest part of the chain, and its jitter shows up directly as lag in how the arm
follows your hand.

`--scenario <name>` replaces the headset with a scripted mock controller;
`--list-scenarios` shows the eight of them. See
[`docs/TEST_PROTOCOL.md`](docs/TEST_PROTOCOL.md) for the staged bring-up procedure and
what each scenario proves.

---

## Calibrate `R_align`

`R_align` rotates controller-frame motion into robot-base-frame motion — it is what
makes "hand forward" mean "end-effector forward". The Quest's tracking frame yaw is set
by however the headset happened to be oriented when it booted, so **this is a
per-session calibration**, not a one-time setup. A stale value in `config.yaml` is the
usual reason motion feels rotated or mirrored.

```bash
./.venv/bin/python -m kinova_teleop.calibrate --hand r
```

It walks you through three grip-and-move gestures (forward / left / up), solves for the
rotation, and prints a `r_align_euler_zyx_deg:` line to paste into `config.yaml`. Quest
only — it never touches the arm.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `APK install failed.` | The APK is a 132-byte LFS pointer. `cd oculus_reader && git lfs install && git lfs pull`, then confirm 7500599 bytes. |
| `Device not found. Make sure that device is running and is connected over USB` | `adb devices` is empty. Reseat the cable (use a data cable — charge-only cables enumerate nothing), then `adb kill-server && adb start-server`. |
| `adb devices` shows `unauthorized` | The in-headset **Allow USB debugging** prompt has not been accepted. Put the headset on. |
| `adb devices` shows `no permissions` | Same fix — accept in-headset, then `adb kill-server && adb start-server`. |
| `Device is visible but could not be accessed.` | ppadb reached the device but the shell was refused; almost always the authorization prompt again. |
| Reader connects but transforms/buttons are empty `{}` | Headset asleep. Run the three `adb shell` wake commands above. |
| `adb server version (N) doesn't match this client` | Two adb binaries. `which -a adb`; put the Homebrew one first on `PATH` or delete Android Studio's, then `adb kill-server`. |
| Device vanishes from `adb devices` mid-session | USB dropped — check `system_profiler SPUSBDataType \| grep -i quest`. If macOS does not enumerate it either, it is the cable or the port, not adb. |
| Arm moves in the wrong direction / mirrored | Stale `R_align`. Re-run the calibration above. |
| `unknown source 'quest'` | You are on an older revision — `--source quest` needs the current `run.py`. |

---

## Repo layout

```
src/kinova_teleop/
  run.py            CLI entrypoint; wires source + driver + config into the loop
  teleop_loop.py    the control loop: engage/freeze latching, fault handling
  mapping.py        clutched delta-pose mapping (R_align lives here)
  safety.py         workspace box, velocity clamp, jump rejection
  pose_source.py    MockPoseSource (scripted) and OculusPoseSource (real Quest)
  driver_client.py  UDP DriverClient + in-process LoopbackDriver
  protocol.py       wire format, byte-compatible with the C++ side
  calibrate.py      R_align calibration routine
  scenarios.py      scripted controller motions for hardware-free testing
docs/TEST_PROTOCOL.md   staged bring-up: units -> loopback -> sim -> real arm
config.yaml             R_align, workspace box, gains
```

The C++ driver and `teleop_socket_server` live in a separate repo
(`kinova-gen3-driver`); this README covers only the supervisor side.
