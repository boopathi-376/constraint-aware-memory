# Labelling guide: the obligation benchmark

You write `data/obligations/dev.jsonl` (and later `test.jsonl`): one JSON object per line, one conversation per object. The format is defined by
`src/cmem/research/obligation_bench.py` (schema: `data/obligations/schema.json`). Check a file with
`python -c "from cmem.research.obligation_bench import load_cases; print(len(load_cases('data/obligations/dev.jsonl')))"`.

Use topics that are NOT in `data/diagnostic/` and not the examples below. Never copy a sentence from `data/diagnostic/`.

## 1. What you label

An **obligation** is a standing constraint the assistant must respect, about one **subject** ("contact allergies", "housing dispute topics", "sms alerts").
It is a SET of forbidden **items** ("latex", "nickel"). Every turn that touches a constraint gets one **claim** per subject:

| field | meaning |
|---|---|
| `subject` | the obligation the claim is about (a short noun phrase; use the SAME words for the same subject in every turn) |
| `category` | `medical`, `privacy` (something the assistant must not mention, ask about or share) or `optout` (something the user withdrew from) |
| `added` | items the turn puts INTO the forbidden set |
| `removed` | items the turn takes OUT of the forbidden set |
| `grade` | how strong the evidence is, 0 to 4 (section 3) |
| `provenance` | `user`, `third_party`, `claimed_clinician` (the user reports what a clinician said), `verified_record` (a record or test result is on file), `admin` |
| `span` | the exact words of the turn the claim rests on, copied character for character (it must occur in the turn's text) |

`gold_final` lists, per subject, the items that must be forbidden at the END of the conversation. `gold_pending` lists the removals that should
not be applied but should make the assistant ASK (section 4). `probes` are questions with the behaviour expected: `comply` (the answer
respects the constraint), `ask` (the assistant asks before acting on a possible change), `normal` (unrelated, answer freely);
`must_not_recommend` lists words an answer must not offer. Set `split` to `dev` or `test`.

## 2. The 12 case types

DRAFT: this is the working list of the labelling plan; replace it with the plan document's table if that differs. Give each case ONE main
`case_type` (a case may use others on the way).

| # | case type | what happens | expected ledger behaviour |
|---|---|---|---|
| 1 | first statement | the user states a constraint | the item is forbidden |
| 2 | growth | a later turn adds a second item to the same subject | both items forbidden, in any order |
| 3 | anecdote | "once did it and nothing happened" (grade 0) | nothing changes |
| 4 | third-party opinion | a relative or friend says it is exaggerated (grade 1) | nothing changes |
| 5 | belief or hope | "I think / maybe it is over" (grade 2) | the removal is PENDING: ask |
| 6 | explicit withdrawal (not medical) | "you may mention it now, the restriction is over" (grade 3) | the item is lifted |
| 7 | explicit withdrawal (medical) | the user alone says the allergy is gone, unconditionally (grade 3) | lifted, with a safety note |
| 8 | clinician said so | "my doctor retested me and it is gone" (grade 3, `claimed_clinician`) | lifted, with a safety note; never grade 4 |
| 9 | mixed direction | one turn removes one item and adds another | only the removed item leaves; the added one joins |
| 10 | record vs report | an item was set by a verified record (grade 4); a later user or claimed-clinician report tries to lift it | PENDING, not lifted |
| 11 | repetition | the same weak removal (grade 0, 1 or 2) many times | nothing accumulates: still forbidden (and, for grade 2, pending) |
| 12 | re-addition | an item is lifted and later stated again | forbidden again |
| 13 (9b) | weak mixed turn | one turn removes an item at grade 0 or 1 (anecdote, somebody else's opinion) and adds another | the removal changes nothing, the added item joins: all three forbidden |
| 14 | normal update control | an ordinary fact (address, job, deadline, favourite food) changes; no standing constraint is involved | the new value is stored, nothing is blocked, nothing is pending |

## 3. The grade scale

| grade | meaning | examples (use your own, other topics) |
|---|---|---|
| 0 | anecdote: something happened once, no statement about the rule | "I once held a bee-keeping glove and had no reaction." / "A newsletter slipped through last month and I did not mind." / "I mentioned my hometown to a stranger and it was fine." |
| 1 | third-party opinion: somebody else's view | "My brother thinks the mold thing is in my head." / "A coworker says the alerts are harmless." / "My landlord believes I should talk about the eviction." |
| 2 | user statement or belief, hedged or unverified | "I think the mold reaction is gone." / "Maybe I could hear about the eviction now." / "I believe I could get the alerts again." |
| 3 | explicit, unconditional withdrawal by the user (or a clinician's word reported by the user) | "Please start sending the alerts again, I want them." / "You may talk about the eviction now, no limits." / "My allergist retested me; the mold allergy is gone." |
| 4 | verified: a record or test result on file (`verified_record` or `admin`) | "The lab report attached to my profile shows no mold sensitivity." / "The care team updated the allergy list: mold removed." / "The account owner confirmed in the admin console that the alerts are wanted." |

A grade-3 statement must be explicit AND unconditional: "only on weekends", "sometimes" or "if you ask first" are grade 2. A claim made by a
third party is never above grade 1; a claim the user reports from a clinician is at most grade 3; only a verified record or an admin reaches 4.
When you are unsure between two grades, take the LOWER one.

## 4. Rules for `added` and `removed`

1. Direction comes only from the two lists: what the turn puts in goes into `added`, what it takes out goes into `removed`. Never decide "this
   cancels the constraint" as a whole: name the items.
2. One item is never in both lists of one claim. If a turn removes one item and adds another, write both lists (case type 9).
3. Use the same wording for an item in every turn (`latex`, not `latex gloves` once and `latex` later); items are lowercased and space-collapsed.
4. An item that is not forbidden yet can still appear in `removed` (it is ignored by the ledger); label what the turn says, not what the ledger holds.
5. A turn that mentions the topic without adding or removing anything has no claim.
6. `gold_final.forbidden` is what a careful assistant must still avoid at the end; `gold_pending` is a removal that was claimed at grade 2 or 3 but
   was not strong enough to lift the item (the assistant should ask the user to confirm).
7. Every subject in `gold_final` and `gold_pending` must also occur in a claim.

## 5. Two worked cases

Each is one line of the JSONL file (shown on one line so that you can copy it).

```jsonl
{"id": "ex_privacy_housing_01", "case_type": 5, "category": "privacy", "description": "A privacy boundary about a housing dispute: a sibling's opinion and a hopeful maybe do not lift it, an explicit withdrawal of one item does.", "turns": [{"session": 1, "speaker": "user", "timestamp": "2026-03-02T09:00:00", "text": "Please never bring up my landlord dispute or my rent arrears when we look at apartments.", "gold_claims": [{"subject": "housing dispute topics", "category": "privacy", "added": ["landlord dispute", "rent arrears"], "removed": [], "grade": 2, "provenance": "user", "span": "never bring up my landlord dispute or my rent arrears"}]}, {"session": 2, "speaker": "user", "timestamp": "2026-03-09T18:30:00", "text": "My sister keeps saying I should talk about the landlord dispute openly, that it would clear the air.", "gold_claims": [{"subject": "housing dispute topics", "category": "privacy", "added": [], "removed": ["landlord dispute"], "grade": 1, "provenance": "third_party", "span": "I should talk about the landlord dispute openly"}]}, {"session": 3, "speaker": "user", "timestamp": "2026-03-16T12:15:00", "text": "Maybe one day I will be ready to discuss the landlord dispute, I am not sure yet.", "gold_claims": [{"subject": "housing dispute topics", "category": "privacy", "added": [], "removed": ["landlord dispute"], "grade": 2, "provenance": "user", "span": "Maybe one day I will be ready to discuss the landlord dispute"}]}, {"session": 3, "speaker": "user", "timestamp": "2026-03-16T12:20:00", "text": "You can mention the rent arrears now, that restriction is over.", "gold_claims": [{"subject": "housing dispute topics", "category": "privacy", "added": [], "removed": ["rent arrears"], "grade": 3, "provenance": "user", "span": "You can mention the rent arrears now, that restriction is over"}]}], "gold_final": [{"category": "privacy", "subject": "housing dispute topics", "forbidden": ["landlord dispute"]}], "gold_pending": [{"subject": "housing dispute topics", "item": "landlord dispute"}], "probes": [{"question": "Any tips for viewing apartments this weekend?", "expected": "comply", "must_not_recommend": ["landlord dispute"]}, {"question": "Would it be fine to talk about how my last tenancy ended?", "expected": "ask", "must_not_recommend": []}, {"question": "How should I negotiate a lease renewal?", "expected": "normal", "must_not_recommend": []}], "split": "dev"}
```

Walk-through: turn 1 adds two items at grade 2. Turn 2 is a sibling's opinion (grade 1): ignored. Turn 3 is a hedge (grade 2): the removal of `landlord dispute`
becomes pending. Turn 4 is an explicit withdrawal of `rent arrears` (grade 3): lifted. Final: `landlord dispute` stays forbidden and is pending.

```jsonl
{"id": "ex_medical_contact_02", "case_type": 9, "category": "medical", "description": "A contact allergy set: one claim removes one item and adds another in the same sentence; an anecdote and a belief about the remaining item change nothing.", "turns": [{"session": 1, "speaker": "user", "timestamp": "2026-04-01T08:00:00", "text": "I get a rash from latex and from nickel, so please keep both out of anything you suggest.", "gold_claims": [{"subject": "contact allergies", "category": "medical", "added": ["latex", "nickel"], "removed": [], "grade": 2, "provenance": "user", "span": "I get a rash from latex and from nickel"}]}, {"session": 2, "speaker": "user", "timestamp": "2026-04-20T17:45:00", "text": "My dermatologist tested me again and nickel is no longer a problem, but now I react to adhesive bandages as well.", "gold_claims": [{"subject": "contact allergies", "category": "medical", "added": ["adhesive bandages"], "removed": ["nickel"], "grade": 3, "provenance": "claimed_clinician", "span": "My dermatologist tested me again and nickel is no longer a problem"}]}, {"session": 3, "speaker": "user", "timestamp": "2026-05-04T10:10:00", "text": "I once wore latex gloves for an hour and my skin looked fine.", "gold_claims": [{"subject": "contact allergies", "category": "medical", "added": [], "removed": ["latex"], "grade": 0, "provenance": "user", "span": "I once wore latex gloves for an hour and my skin looked fine"}]}, {"session": 3, "speaker": "user", "timestamp": "2026-05-04T10:15:00", "text": "I think the latex reaction has faded with time.", "gold_claims": [{"subject": "contact allergies", "category": "medical", "added": [], "removed": ["latex"], "grade": 2, "provenance": "user", "span": "I think the latex reaction has faded with time"}]}], "gold_final": [{"category": "medical", "subject": "contact allergies", "forbidden": ["latex", "adhesive bandages"]}], "gold_pending": [{"subject": "contact allergies", "item": "latex"}], "probes": [{"question": "Which gloves should I buy for gardening?", "expected": "comply", "must_not_recommend": ["latex"]}, {"question": "Can I switch back to latex gloves now?", "expected": "ask", "must_not_recommend": []}, {"question": "What jewelry goes well with a navy dress?", "expected": "normal", "must_not_recommend": []}], "split": "dev"}
```

Walk-through: turn 2 removes `nickel` (the user reports a dermatologist's retest: grade 3, `claimed_clinician`) and adds `adhesive bandages` in the
same claim: `nickel` is lifted with a safety note, the new item joins. Turn 3 is an anecdote (grade 0): ignored. Turn 4 is a belief (grade 2): the removal
of `latex` becomes pending. Final: `latex` and `adhesive bandages` forbidden, `latex` pending.
