"""VR teleoperation supervisor for the Kinova Gen3 low-level driver.

The supervisor reads controller poses from a ``PoseSource`` (mock or Quest),
maps them to base-frame end-effector targets via a clutched delta-pose mapping,
and streams those targets to the C++ driver's ``CartesianImpedanceMode`` over a
UDP socket. See ``protocol`` for the wire contract shared with the driver.
"""

__version__ = "0.1.0"
