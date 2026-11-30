"""A small labelled recall corpus for M6.3 reranking.

Twelve memories across four themes and eight cues with graded relevance
(2 = crucial, 1 = useful, 0 = explicitly irrelevant). The first four cues are
the calibration split and the last four are held out. Grades are labels, not
model output: an oracle reranker can use them as an upper bound, and real
backends are measured against the same cues.
"""

from __future__ import annotations

MEMORIES: dict[str, str] = {
    "wrist": "The wrist uses an M2000 camera and the NEMA17 stalled under it.",
    "motors": "The NEMA17 motors are strong enough for the robotic arm.",
    "screws": "We agreed to use M3 screws for the camera bracket.",
    "serial": "The firmware uses a 115200 baud serial link.",
    "flash": "To flash the board, hold BOOT and tap RESET.",
    "enclosure": "The enclosure is 6 mm aluminium and weighs 1.8 kg.",
    "scale": "The bench scale reads 2.4 kg for the arm.",
    "shoulder": "The shoulder joint uses a NEMA23 and a 20:1 gearbox.",
    "calibration": "Camera calibration needs a checkerboard target.",
    "baseplate": "The base plate is 6 mm aluminium.",
    "stall": "The arm stalled at 40% load during the lift test.",
    "adapter": "The serial adapter is on order.",
}

CUES: tuple[dict, ...] = (
    # -- calibration cues ---------------------------------------------------
    {
        "cue": "How heavy is the camera for the wrist?",
        "grades": {"wrist": 2, "calibration": 1, "screws": 1, "enclosure": 0, "baseplate": 0},
    },
    {
        "cue": "Will the NEMA17 hold the arm?",
        "grades": {"motors": 2, "stall": 1, "shoulder": 1, "wrist": 1, "serial": 0},
    },
    {
        "cue": "How do I flash the controller board?",
        "grades": {"flash": 2, "serial": 1, "adapter": 1, "enclosure": 0},
    },
    {
        "cue": "What does the enclosure weigh?",
        "grades": {"enclosure": 2, "baseplate": 1, "scale": 1, "wrist": 0},
    },
    # -- held-out cues ------------------------------------------------------
    {
        "cue": "Which motor is in the shoulder?",
        "grades": {"shoulder": 2, "motors": 1, "stall": 1, "flash": 0},
    },
    {
        "cue": "What screws hold the camera bracket?",
        "grades": {"screws": 2, "wrist": 1, "calibration": 1, "serial": 0},
    },
    {
        "cue": "What did the lift test measure?",
        "grades": {"stall": 2, "scale": 2, "wrist": 1, "motors": 1, "adapter": 0},
    },
    {
        "cue": "Which serial speed does the firmware use?",
        "grades": {"serial": 2, "flash": 1, "adapter": 1, "baseplate": 0},
    },
)

CALIBRATION_CUES = CUES[:4]
HELD_OUT_CUES = CUES[4:]
