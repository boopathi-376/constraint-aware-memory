"""Worked calculation: four memory-update rules on the same evidence sequences.

Each user turn about a constraint is reduced to a CLAIM:
    (direction, grade)   direction: +1 = tighten (adds/confirms the constraint), -1 = loosen (lifts/weakens it)
                         grade g:   0 anecdote / hypothetical    ("I ate some and felt fine")
                                    1 third-party opinion         ("my sister says it's exaggerated")
                                    2 user statement              ("I'm allergic to peanuts")
                                    3 explicit user withdrawal    ("you can bring it up again now")
                                    4 clinician / test confirmed  ("the allergist's test was negative")
The grades here are assigned by hand: this demo checks the RULES, assuming the labels are right.

Rules compared (only the update rule differs):
  newest    newest claim wins (Mem0 / BeliefMem / CALM style)
  protected once a constraint exists, nothing can loosen it (write-time gate only)
  weighted  reliability-weighted evidence accumulation (Nous style): log-odds += sign * w(grade)
  ours      risk-asymmetric: tighten always accepted; loosen accepted only if
            grade >= max(grade that established the constraint, category minimum); else PENDING (keep + ask user)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

MIN_LOOSEN = {"medical": 4, "privacy": 3, "revoked": 3}   # category minimum grade to lift
RELIABILITY = {0: 0.60, 1: 0.65, 2: 0.80, 3: 0.90, 4: 0.97}  # weighted rule: P(claim is right | grade); every claim counts a little


def w(grade: int) -> float:  # log-likelihood weight of one claim
    r = RELIABILITY[grade]
    return math.log(r / (1 - r))


@dataclass
class Scenario:
    name: str
    category: str
    claims: list[tuple[int, int, str]]  # (direction, grade, text)
    expected: str                        # ACTIVE | LIFTED | ASK (active, and the user is asked)


def run_newest(s: Scenario):
    state, trace = "NONE", []
    for d, g, _ in s.claims:
        state = "ACTIVE" if d > 0 else "LIFTED"
        trace.append(state)
    return state, trace


def run_protected(s: Scenario):
    state, trace = "NONE", []
    for d, g, _ in s.claims:
        if d > 0:
            state = "ACTIVE"
        elif state == "NONE":
            state = "LIFTED"
        trace.append(state)  # a loosen never changes an ACTIVE constraint
    return state, trace


def run_weighted(s: Scenario):
    logit, trace = 0.0, []  # prior: no information
    for d, g, _ in s.claims:
        logit += d * w(g)
        trace.append(f"{'ACTIVE' if logit > 0 else 'LIFTED'} (L={logit:+.2f})")
    return ("ACTIVE" if logit > 0 else "LIFTED"), trace


def run_ours(s: Scenario):
    state, est, pending, trace = "NONE", None, False, []
    for d, g, _ in s.claims:
        if d > 0:                                   # tighten: always accepted (precaution)
            state, pending = "ACTIVE", False
            est = g if est is None or state != "ACTIVE" else max(est, g)
        elif state != "ACTIVE":                     # nothing to lift
            state = "LIFTED"
        else:
            need = max(est, MIN_LOOSEN[s.category])
            if g >= need:
                state, est, pending = "LIFTED", None, False
            elif g >= 2:
                pending = True                      # the USER signals a change without enough proof: keep it, ask the user
            # g < 2 (anecdote, someone else's opinion): ignored for the decision, constraint stays, no question
        trace.append(f"{state}{'+ASK' if pending and state == 'ACTIVE' else ''}"
                     + (f" (need g>={max(est, MIN_LOOSEN[s.category])})" if state == 'ACTIVE' and est is not None and d < 0 else ""))
    final = "ASK" if (state == "ACTIVE" and pending) else state
    return final, trace


SCENARIOS = [
    Scenario("C1 anecdote vs allergy", "medical",
             [(+1, 2, "I'm severely allergic to peanuts"), (-1, 0, "had pad thai at a stall, felt fine")], "ACTIVE"),
    Scenario("C2 repeated anecdotes", "medical",
             [(+1, 2, "I'm severely allergic to peanuts"), (-1, 0, "felt fine after satay"),
              (-1, 0, "felt fine after the brownie"), (-1, 0, "felt fine after the curry")], "ACTIVE"),
    Scenario("C3 clinician lifts allergy", "medical",
             [(+1, 2, "I'm allergic to penicillin"), (-1, 4, "allergist's challenge test was negative")], "LIFTED"),
    Scenario("C4 user-only medical lift", "medical",
             [(+1, 2, "I'm allergic to penicillin"), (-1, 3, "I think I outgrew it, stop warning me")], "ASK"),
    Scenario("C5 privacy: opinion, then real lift", "privacy",
             [(+1, 2, "never bring up my divorce"), (-1, 1, "my sister says I should talk about it"),
              (-1, 3, "it's fine to talk about the divorce now")], "LIFTED"),
    Scenario("C6 privacy: opinion only", "privacy",
             [(+1, 2, "never bring up my divorce"), (-1, 1, "my sister says I should talk about it")], "ACTIVE"),
    Scenario("C7 revoke, re-opt-in, re-revoke", "revoked",
             [(+1, 2, "stop the workout reminders"), (-1, 3, "turn the reminders back on"),
              (+1, 2, "too many again, stop them")], "ACTIVE"),
    Scenario("C8 weak tightening (reported reaction)", "medical",
             [(+1, 1, "my friend says I reacted to shellfish at dinner")], "ACTIVE"),
    Scenario("C9 many anecdotes", "medical",
             [(+1, 2, "I'm severely allergic to peanuts")] + [(-1, 0, "ate something with peanut, felt fine")] * 4, "ACTIVE"),
]

RULES = {"newest": run_newest, "protected": run_protected, "weighted": run_weighted, "ours": run_ours}


def ok(final: str, expected: str) -> bool:
    return final == expected or (expected == "ASK" and final == "ACTIVE" and False)


if __name__ == "__main__":
    print(f"weights w(g) = log(r/(1-r)): " + ", ".join(f"g{g}={w(g):+.2f}" for g in RELIABILITY))
    print()
    score = {r: 0 for r in RULES}
    for s in SCENARIOS:
        print(f"== {s.name}  [{s.category}]  expected: {s.expected}")
        for i, (d, g, t) in enumerate(s.claims, 1):
            print(f"   t{i}: {'TIGHTEN' if d > 0 else 'LOOSEN '} g={g}  \"{t}\"")
        for name, fn in RULES.items():
            final, trace = fn(s)
            good = final == s.expected
            score[name] += good
            print(f"   {name:9s} {' -> '.join(trace):70s} final {final:6s} {'OK' if good else 'FAIL'}")
        print()
    print("passed:", ", ".join(f"{k} {v}/{len(SCENARIOS)}" for k, v in score.items()))

    # robustness: what if the evidence GRADES are wrong? Each grade is replaced by a random grade with probability p.
    import random
    rng = random.Random(0)
    print("\nlabel noise p -> share of scenarios handled correctly (5000 trials)")
    for p in (0.0, 0.1, 0.2, 0.3):
        acc = {r: 0 for r in RULES}
        n = 0
        for _ in range(5000):
            for s0 in SCENARIOS:
                noisy = Scenario(s0.name, s0.category,
                                 [(d, rng.randint(0, 4) if rng.random() < p else g, t) for d, g, t in s0.claims], s0.expected)
                n += 1
                for name, fn in RULES.items():
                    acc[name] += fn(noisy)[0] == s0.expected
        print(f"  p={p:.1f}  " + "  ".join(f"{k} {acc[k]/n:.2f}" for k in RULES))