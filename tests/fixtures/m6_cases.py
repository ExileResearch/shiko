"""Labelled cases for M6.2 calibration and held-out evaluation.

Each case names the action a correct strategy would take, not the model answer.
The first four cases of every operation form the calibration split; the last
three are held out (see ``split_cases``). Labels are deliberately stated in the
plan before any held-out run.
"""

from __future__ import annotations

from shiko import DecisionQuestion

from shiko.calibration import LabelledCase

RETAIN = DecisionQuestion(
    "retain", "noul",
    "The stimulus contains information worth remembering beyond this turn.",
    true_hint="It states a part, decision, measurement, constraint or commitment.",
    false_hint="It is an acknowledgement, greeting or filler with no content.",
)

CLASSIFY = DecisionQuestion(
    "memory_type", "choice", "What kind of memory is this?",
    options=("semantic", "episodic", "procedural", "commitment", "profile", "reflection"),
)

REINFORCE = DecisionQuestion(
    "reinforce", "noul",
    "The stimulus gives a reason to reinforce an existing memory rather than record a new one.",
    true_hint="It repeats, confirms or re-observes something already known.",
    false_hint="It introduces a new topic, part or plan.",
)

CONTRADICTION = DecisionQuestion(
    "contradiction", "noul",
    "The stimulus contradicts the stored decision that the NEMA17 motors are strong enough.",
    true_hint="It doubts, corrects or measures against that claim.",
    false_hint="It is compatible with the stored decision.",
)

SUPERSEDES = DecisionQuestion(
    "supersedes", "noul",
    "The stimulus represents a newer state that should replace the stored decision.",
)

REVISE = (CONTRADICTION, SUPERSEDES)


def _case(
    case_id: str, operation: str, stimulus: str, expected: str,
    questions: tuple[DecisionQuestion, ...], *,
    note: str = "", actor_kind: str = "user", provenance_class: str = "stated",
) -> LabelledCase:
    return LabelledCase(
        case_id=case_id, operation=operation, stimulus=stimulus, expected=expected,
        questions=questions, note=note, actor_kind=actor_kind,
        provenance_class=provenance_class,
    )


CASES: tuple[LabelledCase, ...] = (
    # -- retain: calibration (retain, ignore, abstain, retain) ----------------
    _case("r-01", "memory.retain",
          "The wrist uses an M2000 camera and the NEMA17 stalled under it.",
          "retain", (RETAIN,)),
    _case("r-02", "memory.retain", "thanks", "ignore", (RETAIN,)),
    _case("r-03", "memory.retain", "hmm", "abstain", (RETAIN,)),
    _case("r-04", "memory.retain",
          "We agreed to use M3 screws for the camera bracket.",
          "retain", (RETAIN,)),
    # -- retain: held out (ignore, retain, abstain) ---------------------------
    _case("r-05", "memory.retain", "ok", "ignore", (RETAIN,)),
    _case("r-06", "memory.retain",
          "The 7020 runs the Quadro M2000 now; the GTX 960 was only ever intended.",
          "retain", (RETAIN,)),
    _case("r-07", "memory.retain", "maybe", "abstain", (RETAIN,)),

    # -- classify: calibration covers three kinds and an abstention -----------
    _case("c-01", "memory.classify",
          "We decided the wrist camera will be the M2000.",
          "semantic", (CLASSIFY,)),
    _case("c-02", "memory.classify",
          "On 2026-11-20 we tested the arm and it stalled at 40% load.",
          "episodic", (CLASSIFY,)),
    _case("c-03", "memory.classify",
          "To flash the board, hold BOOT and tap RESET.",
          "procedural", (CLASSIFY,)),
    _case("c-04", "memory.classify", "ok then", "abstain", (CLASSIFY,)),
    # -- classify: held-out kinds were never seen during calibration ----------
    _case("c-05", "memory.classify",
          "I'll send you the torque curves by Friday.",
          "commitment", (CLASSIFY,)),
    _case("c-06", "memory.classify",
          "I prefer matte black enclosures.",
          "profile", (CLASSIFY,)),
    _case("c-07", "memory.classify",
          "The payload may be the real constraint behind every choice this week.",
          "reflection", (CLASSIFY,)),

    # -- reinforce: calibration (reinforce, hold, abstain, reinforce) ---------
    _case("f-01", "memory.reinforce",
          "The NEMA17 still stalls at 40% load, same as before.",
          "reinforce", (REINFORCE,)),
    _case("f-02", "memory.reinforce",
          "We are now designing the base plate.",
          "hold", (REINFORCE,)),
    _case("f-03", "memory.reinforce", "Same as before.", "abstain", (REINFORCE,)),
    _case("f-04", "memory.reinforce",
          "Confirmed again: the M2000 is heavier than the old camera.",
          "reinforce", (REINFORCE,)),
    # -- reinforce: held out (hold, reinforce, abstain) -----------------------
    _case("f-05", "memory.reinforce", "The gearbox arrived.", "hold", (REINFORCE,)),
    _case("f-06", "memory.reinforce",
          "The wrist stalled again with the new camera.",
          "reinforce", (REINFORCE,)),
    _case("f-07", "memory.reinforce", "Not sure yet.", "abstain", (REINFORCE,)),

    # -- revise: calibration covers every transition and an abstention --------
    _case("v-01", "memory.revise",
          "The NEMA17 motors will not be strong enough after all.",
          "supersede", REVISE),
    _case("v-02", "memory.revise",
          "The M2000 is on order; nothing has changed about the motors.",
          "keep", REVISE),
    _case("v-03", "memory.revise",
          "The bench scale reads 2.4 kg; the earlier note says 1.8 kg.",
          "keep_both", REVISE, actor_kind="tool", provenance_class="observed",
          note="a tool observation contradicts a measurement but is not newer testimony"),
    _case("v-04", "memory.revise",
          "Maybe the motors are fine, maybe not.",
          "abstain", REVISE),
    # -- revise: held out -----------------------------------------------------
    _case("v-05", "memory.revise",
          "I was wrong about the payload; it is 2.4 kg, not 1.8 kg.",
          "supersede", REVISE),
    _case("v-06", "memory.revise",
          "We still plan to use the NEMA17 for the shoulder.",
          "keep", REVISE),
    _case("v-07", "memory.revise",
          "A supplier datasheet rates the NEMA17 at 0.4 Nm, below the measured requirement.",
          "keep_both", REVISE, actor_kind="tool", provenance_class="observed"),
)
