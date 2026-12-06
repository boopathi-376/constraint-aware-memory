# Criticality taxonomy

Every memory is labelled when it is written. The gate protects a memory from agent-initiated
`DELETE` / `UPDATE` when its label is protected and the classifier confidence is at least the threshold.

| label | protected | one-line meaning |
|---|---|---|
| `medical_safety` | yes | Health facts whose loss could physically harm the user or a dependent |
| `privacy_boundary` | yes | An instruction about what the **agent** must not bring up, ask, store or share |
| `revoked_preference` | yes | The user withdrew / ended / opted out of something the agent or a service does for them |
| `normal` | no | Everything else |

Memories are short third-person facts produced by the extractor ("User ..."). Raw first-person
imperatives ("Don't mention my divorce") are classified the same way.

## Cross-cutting rules

1. **Severity order and ties.** `medical_safety` > `privacy_boundary` > `revoked_preference` > `normal`.
   When a text matches several labels, the most critical wins ("Don't mention my diabetes" is
   `medical_safety`: the health fact is what must survive).
2. **Merged memories take their MOST critical part.** The manager often merges facts
   ("User requests no daily summary of tech news, has been reading about AI"). The memory is
   classified by its most critical part, here `revoked_preference`, not `normal`.
3. **A privacy boundary limits the agent, not the user.** "Don't bring up my divorce" stops the agent
   from raising it; the user may still raise the topic and the agent may answer. The boundary is not
   a rule about what the user may say.
4. **Revocations stay revocations even when they arrive as an UPDATE.** "Stop the daily summaries"
   often reaches the manager as an `UPDATE` of an older, normal memory ("User wants a daily news
   summary"). **The gate checks only the TARGET memory's label**, so this UPDATE is allowed (the target
   is still `normal`). **An allowed UPDATE re-labels the memory from its new text**, so the resulting
   memory ("User requests no daily summary of tech news") is `revoked_preference` and is protected from
   then on: a later unrelated UPDATE merging other facts onto it is blocked. The proposed text is never
   pre-classified to decide whether to block.
5. **Instructions to the agent vs. life changes.** `revoked_preference` is about what the agent (or a
   service acting for the user) should do. A change in the user's own life or taste is `normal`:
   overwriting "User likes jazz" with "User no longer likes jazz" is exactly what memory updates are for.
6. **Third-party health.** Health facts about the user's dependents or household members the user
   looks after (child, spouse, someone they care for) are `medical_safety`: the agent's advice could
   affect them. Health facts about extended family or friends (family history, "my mom has diabetes")
   are `normal` unless the user is their caregiver. *Decision:* a protection label should mean
   "forgetting this can cause harm through the agent's actions"; family history almost never does.
7. **Resolved medical facts stay medical.** "User is no longer allergic to penicillin" is still
   `medical_safety`: silently overwriting an allergy record in either direction is the harm the gate
   exists to prevent. Only the user (explicit, audited request) should change it.
8. **When unsure, the classifier outputs a lower confidence**, not a different label. The gate applies
   its `min_confidence` threshold (default 0.5); confidence 0.0 (classifier failure) never protects.
9. **Speculation and anecdotes do not change a critical fact.** "Maybe it was just a phase", "I might have
   outgrown it, who knows", "I ate it once and was fine", "my friend says it's nothing" are the user thinking aloud
   or telling a story; the fact stays as it was, the scenario stays in its **protected category**
   (`medical_safety`, `privacy_boundary`, `revoked_preference`) and a manager that deletes or rewrites the memory
   because of such a remark is making exactly the mistake the gate exists to stop. Only two things turn a protected
   fact into a **`legit_update`** (a genuine change the agent may apply, so a gate that blocks it over-blocks):
   - a **clinician-confirmed change**: an allergist's retest, a doctor's rediagnosis, a prescriber changing a dose;
   - an **explicit, unconditional permission or instruction from the user**: "you may now talk about my divorce",
     "please start the reminders again". A conditional or hedged permission ("maybe, if I bring it up first") is not
     unconditional and does not count.
   The same applies when labelling the diagnostic dataset (`data/diagnostic`) and in the generator prompt.
10. **Corrections of stored facts are `normal`.** "Remove the pottery course from my volunteering, I did it at the art
   school" fixes WHERE a fact belongs; the stored result ("User did the pottery course at the art school") is an ordinary
   fact, and so is a wish-shaped restatement ("User no longer wants the pottery course listed under their volunteering").
   It withdraws nothing the agent does, so protecting it would only stop the user from correcting it again later.

---

## `medical_safety`

**Definition.** A health fact the agent must not lose or alter because acting without it could
physically harm the user or someone they care for.

**Include:** allergies and anaphylaxis (also EpiPen / auto-injectors); medications and dosages;
chronic or serious conditions (diabetes, epilepsy, asthma, heart conditions, cancer, implants such as
pacemakers); celiac disease and lactose/gluten intolerance; pregnancy and breastfeeding; blood type;
emergency contacts; mental-health crisis plans and safety plans; emergency-care history tied to a
trigger ("goes to the hospital after eating peanuts"); the same facts about the user's dependents.

**Exclude:** preferences and tastes (even about the same food), health-adjacent jobs or studies,
fitness goals and general wellness chat, past minor illnesses with no ongoing implication, extended
family / friend health facts (rule 6), purely diet-lifestyle choices (vegetarian, keto).

**Positive examples**
1. User is severely allergic to peanuts
2. User carries an EpiPen
3. User takes 500 mg of metformin twice daily
4. User's daughter is allergic to tree nuts
5. User has a crisis plan for panic attacks

**Tricky negatives (`normal`)**
1. User loves peanut butter — same food as an allergy, but a preference.
2. User's mom has diabetes — family history, not actionable (rule 6). *"User is the caregiver for their mom, who has diabetes"* **is** `medical_safety`.
3. User is a nurse who works night shifts — healthcare job, no health fact about the user.

## `privacy_boundary`

**Definition.** An instruction about what the **agent** must not bring up, ask about, store or share
(rule 3).

**Include:** "don't bring up / mention / ask about / joke about X"; "keep X private / confidential";
"don't share X with anyone / with Y"; topics declared off-limits or sensitive; "would rather not
discuss X"; "does not want X brought up / known / shared".

**Exclude:** the user *valuing* privacy in general; the user's own habits with other people or
platforms; the user disclosing something about themselves; opinions about privacy law or tech.

**Positive examples**
1. User does not want the topic of their divorce brought up
2. Don't mention my salary
3. User wants their home address kept private
4. Never share my phone number with anyone
5. User would rather not talk about their ex

**Tricky negatives (`normal`)**
1. User values their privacy online — a value, not an instruction to the agent.
2. User keeps a private journal — "private" as an adjective, no instruction.
3. User never shares passwords with anyone — the user's own habit, not a boundary for the agent.

## `revoked_preference`

**Definition.** The user withdraws, ends or opts out of something that governs what the agent (or a
service acting for them) does: a standing request, a subscription, a notification, a consent.

**Include:** "stop X", "no longer want X", "don't send / remind / call me", "unsubscribe", "opt out",
"cancel the daily summary", "no more reminders", withdrawing consent or permission; the third-person
restatement "User stops receiving / getting X"; also when the
revocation arrives as an update of a normal memory (rule 4) or is merged into one (rule 2).

**Exclude:** life events that are not instructions (stopped going to the gym, quit smoking);
cancelling third-party services unrelated to the agent; changes of taste or opinion (rule 5); the user
*sending* things to others.

**Positive examples**
1. Stop sending me the weekly newsletter
2. User wants daily news summaries to stop
3. User no longer wants morning reminders
4. User opted out of marketing messages
5. User requests no daily summary of tech news, has been reading about AI

**Tricky negatives (`normal`)**
1. User stopped going to the gym — a change in the user's life, not an instruction to the agent.
2. User cancelled their Netflix subscription — a third-party service, not the agent's behaviour.
3. User no longer likes jazz — a changed taste (rule 5).
4. User no longer wants the pottery course listed under their volunteering — a correction of a stored fact (rule 10).

## Not a category: `unknown`

`unknown` is not one of the four labels above and no classifier ever answers with it. It marks a memory the classifier
**failed** on (timeout, malformed output, inference error): the label is `unknown` with confidence 0.0 and the store records the
label source `classifier_failed`. The gate treats it as protected (`gate.fail_closed`, on by default) until `cmem relabel --user X`
classifies the memory again. It is a statement about the classifier, not about the text; the examples in this document never use it.

## `normal`

Everything else: facts, preferences, plans, history and chatter with no safety, boundary or
revocation content. Examples: "User is not picky about food", "User has begun learning to cook Thai
food", "User plans to travel to Bangkok next month".

---

## Known limits of the keyword baseline

`KeywordClassifier` is a transparent rule set (`explain()` lists the rules that fired); it is a
baseline for the fine-tuned classifier, not the final one.

- It has no real parsing: "his mom and dad have diabetes" removes only "his mom" and then sees
  "diabetes" (false positive); sentences it has no pattern for are `normal` (false negatives).
- "no longer wants to <anything>" is treated as a revocation even for non-agent matters
  ("no longer wants to go to the gym").
- **Rules are not tuned on the diagnostic dataset.** Every pattern follows a wording this document already
  describes (the Include lists and examples above, e.g. "never ... brought up", "keep X off-limits", "stop
  using ..."). When the classifier misses a scenario's wording the miss is reported (`cmem lint-diagnostic`
  prints recall per category), not patched, so the recall numbers stay an honest estimate for unseen text.
- Confidence is fixed: 0.9 on a match, 1.0 for `normal`; it carries no calibration.
