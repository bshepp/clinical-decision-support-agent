# Key interlock for the CDS report — design

Date: 2026-11-25. Status: approved by the owner on 2026-11-30. Nothing here is
built yet. Section 11 records what changed when the sources were checked against
the live files and APIs on 2026-11-30; where it differs from the text above it,
section 11 wins.

## 1. Intent

The project exists to demonstrate one idea, in the owner's words:

> The basic idea is a key-interlock system: the AI proposes the action, but the
> key that releases it only comes from a conventional query against a trusted
> data source. The model never holds the key itself.

It should be demonstrated in a working system, in a form that a clinician with
proper governance could take further, and that can be published without acting
as a medical product on its own. The pattern should be liftable into other
projects.

Today the model holds most of the keys. The synthesis call writes the whole
report, including the drug-interaction warnings, the caveats and the list of
sources. The interaction check reports "available, no warnings" when drug names
fail to resolve or when fewer than two drugs were found. A failed or timed-out
check leaves no trace in the report. The only interaction source it calls was
retired in January 2024.

This is the first of several projects. The next one is an honest accuracy
scoreboard. Integration surfaces, a deeper evidence layer, serving and
dependency upgrades, and the publishing posture come after and are not designed
here.

## 2. Goals

1. Every line of the report is one of three kinds, and code decides which:
   - **Opinion**: written by the model, always labelled as unverified.
   - **Released**: a proposed medication that every applicable lock cleared,
     each with a receipt.
   - **Held**: a proposed medication where at least one lock did not clear,
     because the source found a problem (**flagged**) or because the check could
     not be done (**not checked**), with the reason.
2. The model has no way to produce a status, a receipt, a source name or the
   wording of a check result.
3. Any failure (a source down, a step timing out, a name not recognised, the
   patient's medication list not extracted) ends in "not checked". It never ends
   in a clean-looking result.
4. An offline proof suite shows that these properties hold when sources are
   broken on purpose and when the model lies.
5. The lock, source and receipt pieces are small and independent enough to copy
   into another project.

## 3. Non-goals

- Improving or measuring diagnostic accuracy. The diagnosis stays as opinion; no
  data source can confirm it.
- Checks with no usable source: dose, kidney or liver adjustment, pregnancy,
  duplicate therapy, drug-condition contraindications, cross-reactivity between
  drug classes. The report lists these as "not checked by this system" every
  time.
- An authoritative guideline library. The bundled 62 entries are short
  summaries, and the report says so.
- FHIR, CDS Hooks and MCP rework (see 7.7).
- Upgrading the model server, Python or frontend dependencies.
- Authentication, rate limits and the other security findings from the audit.
- Changing retrieval (still top five, query from the first diagnosis).
- Fixing the validation scorers. They change only as far as needed to read the
  new report shape.

## 4. Anti-goals

The work has failed, even if every test passes, if any of these is true:

- Something is displayed as checked or clear without a receipt.
- "Released" can be read as "safe for this patient". The wording must say what
  was compared against what, and that nothing else was checked.
- A model-written sentence can be mistaken for a verified one.
- A lock clears a pair because the source has never heard of one of the drugs.
- A proof test passes by asserting on its own mock.
- An existing test is weakened so that it passes.

## 5. Constraints

- Project conventions: Pydantic v2 models, async, type hints, every model call
  through `app/services/medgemma.py` using `generate_structured`, no
  LangChain or LlamaIndex. "Graceful degradation" now means degrading to "not
  checked", never to "clear".
- The proof suite and the demo must run with no GPU endpoint and no network.
  The hosted MedGemma endpoint is currently paused.
- The existing virtual environment is Python 3.13 and does not match
  `requirements.txt`. Tests run in that environment; aligning the two is a
  later project.
- No paid data. Nothing whose licence forbids it is committed to the repo.
- 74 offline tests pass today. `validation/`, `tracks/`, `cds_hooks.py`,
  `mcp_server.py` and the frontend all read the current report shape.

## 6. Approaches

**The spine of the larger effort.** Three were considered:

- *Interlock first* (chosen by the owner): make the report interlocked and
  prove it. Worth having however good the model turns out to be; fixes the false
  "all clear" paths; publishable. Says nothing about whether the tool helps
  anyone.
- *Measurement first*: build the honest scoreboard before anything else. Answers
  whether the pipeline adds anything, but is slow and proves nothing about the
  interlock. It becomes project 2.
- *One narrow job*: medication review only, with diagnosis dropped. Kept as the
  fallback shape if the scoreboard shows the diagnosis side adds nothing.

**How the interlock is built.** Three were considered:

- *Patch the current report*: keep the model writing the report and add more
  status fields and caveats. Rejected: the model still writes the object that
  carries the statuses, so it still holds the key.
- *A second model as verifier*. Rejected: that is a model holding the key.
- *Assembler* (chosen, my call): the model returns an opinion-only object. Code
  runs the locks and assembles the report from two separate inputs, the opinion
  and the lock results. The report is never something a model is asked to write.

## 7. Design

### 7.1 Terms

- **Proposal**: a structured item the model emits. In this version the gated
  kinds are a *medication* (drug name, intent of start, continue, change or
  stop, optional dose text, rationale) and a *quote* (a guideline id and the
  quoted text). Every other suggestion (tests, referrals) is opinion.
- **Lock**: code that puts one fixed question to one source. Its outcome is
  `clear`, `flagged` or `not_checked`.
- **Receipt**: the record of one lookup: source id and version, what was asked
  (normalised ids and names), what came back (a code-written summary and a
  digest of the raw rows), and when. Only lock code creates receipts.
- **Checked set**: every drug the patient would be taking: the current
  medications plus every proposal to start, continue or change a drug. A
  proposal to stop a drug does not remove it from the set.
- **Released / held**: an item in the checked set is released only if every
  applicable lock returned `clear`. Otherwise it is held. The interaction and
  allergy locks in 7.3 apply to every item in the set.

There is no actuator in this version. "Released" controls how an item is
presented. In an EHR integration it would decide which items may be offered as
one-click suggestions.

### 7.2 What makes "the model never holds the key" true

1. **Separate types.** The models passed to `generate_structured` contain no
   status, receipt, source, warning or caveat fields, and ignore extra fields
   the model adds. The final report type is never passed to
   `generate_structured`.
2. **Code has the last word.** The final lock pass runs after the last model
   call. The report is assembled only from that pass. Locks may also run
   earlier so that later model calls can see the findings as context.
3. **Default deny.** The assembler computes each status from receipts that are
   present and valid. A proposal with no result for an applicable lock is
   `not_checked`.
4. **Fixed wording.** Status and reason text come from a table in code keyed by
   enum values. No model-written string is placed in a status, reason or
   receipt field.
5. **The model can widen what is checked, never narrow it.**
   - Every drug named anywhere in model-written text is found by a deterministic
     scan against a drug-name list (case-insensitive, whole words, multi-word
     names as phrases). A drug that is neither a structured proposal nor a
     current medication goes through the same locks and is listed separately as
     "also mentioned in the model's text". Code does not guess whether the model
     meant "give" or "avoid", and the model is not asked.
   - The patient's medication list used for comparison is the union of what the
     model extracted and what the same scan finds in the patient text. Each
     receipt lists exactly what was compared and where the list came from.

### 7.3 Locks in this version

| Lock | Question | Clear | Flagged | Not checked |
|---|---|---|---|---|
| Interaction | Does the source list an interaction between this drug and each other drug in the checked set? | Every pair is covered by the source and no row exists | A row exists (shown with the source's severity and text) | No source installed; source error; a name not recognised; a pair the source does not cover; patient medication list unreliable |
| Allergy | Is this drug the same ingredient as, or a member of a drug class matching, a recorded allergy? | Drug and every recorded allergen resolved, no match | Match | No allergy information recorded; an allergen that cannot be resolved to an ingredient or drug class; source error |
| Quote | Does this exact text appear in the cited guideline entry? | Exact match after whitespace and case normalisation | n/a | Entry not found; retrieval failed |

A quote that does not match is never shown in quote styling. It is listed as "a
statement attributed to <entry> was not found in it".

"No known drug allergies" stated in the note clears the allergy lock. Silence
does not.

Proposals to stop a drug get no lock; they are shown as opinion, and the drug
stays in the checked set.

Current medications are checked like proposals, so an interaction inside the
existing regimen is flagged too. They are listed under their own heading.

An allergy match means one of two things: the drug has the same RxNorm
ingredient as the allergen, or the allergen resolves to a drug class and RxClass
lists the drug under that class (ATC membership, or the MED-RT
chemical-structure and contraindicated-chemical-class relations; the builder
confirms the exact relation names against the live API). A short alias table in
code may map everyday terms such as "sulfa" or "PCN" to a class name, and any
alias used is shown in the receipt. An allergen that still cannot be resolved,
including a non-drug allergy such as "shellfish", leaves the allergy lock
`not_checked` for every item.

Quote matching is strict: whitespace collapsed, case ignored, typographic quotes
and dashes mapped to plain ones, and nothing else. A quote containing an
ellipsis fails. A quote shorter than about five words is not eligible. The cited
entry may be any entry in the bundled file, not only the five retrieved.

### 7.4 Sources

A source must answer two separate questions: *do you cover this pair (or
item)?* and *what do you list for it?* A missing row counts as clear only when
the source says it covers the pair. A source can always flag. It can clear only
where its coverage is established.

Each source declares an id, a version or retrieval date, a licence, and a
one-line **standing** that the report displays (for example "demo corpus:
summaries written for this project, not the guidelines themselves"). "Trusted"
is something the deploying organisation decides. None of the demo sources is
clinically certified, and the report says so.

Sources for this version (my calls, from a survey on 2026-11-25):

- **Interactions: DDInter 2.0**, a pharmacist-curated academic database of about
  300,000 pairs with severity levels. A setup script downloads its CSV files
  into a git-ignored folder. They are not committed: the site's terms page says
  CC BY-NC-SA 4.0 but its download page says "all rights reserved".
  Non-commercial use only. With no files installed, the interaction lock
  returns "no interaction source installed".
  - The download page lists files for 8 of the 14 ATC drug categories (A, B, D,
    H, L, P, R, V). A pair with neither drug in an installed category is **not
    covered**, and must return `not_checked`, even though both drugs may appear
    elsewhere in the data.
  - The files were inspected on 2026-11-30. The columns, the exact coverage
    rule and two surprises are in section 11.
- **Names and classes: the NLM RxNav APIs** (RxNorm for name to ingredient,
  RxClass for class membership through ATC and MED-RT). Free, 20 requests per
  second, responses cached locally, and the required attribution shown: "uses
  publicly available data from the U.S. National Library of Medicine". If the
  API is unreachable and the answer is not cached, the lock returns
  `not_checked`.
- **Quotes: the bundled guideline entries**, read directly from
  `clinical_guidelines.json`. The model is shown each retrieved entry's id and
  full text (today it sees the first 300 characters).

Nothing downloaded is committed. The setup script fetches the DDInter files and
the RxNav answers needed for the bundled demo patients into a git-ignored cache.
After that one step the demo runs with no network. Before it, the demo still
runs, and every interaction and allergy line reads "source not installed". The
proof suite needs neither: it uses a small committed fixture source with
invented drug names, so it cannot be mistaken for reference data.

Dropped: the openFDA adverse-event co-reporting count. It measures how often two
drugs are prescribed together, so it can neither flag nor clear.

### 7.5 Pipeline

1. Parse (model), plus the drug-name scan of the patient text (code).
2. Reasoning (model): differential and structured proposals.
3. Early lock pass (code) and guideline retrieval (code).
4. Conflict detection (model): "possible gaps", each pointing at a quote.
5. Synthesis (model): the final opinion, final proposals and quotes.
6. **Final lock pass (code)** over every structured proposal, every drug the
   scan finds in model text, and every quote.
7. **Assemble (code).**

The report exists whenever reasoning succeeded. If synthesis fails, the report
is assembled from the reasoning-step opinion (today there is no report at all).
The synthesis prompt stops asking for warnings, caveats and sources. The
conflict-detection prompt receives lock results rendered by code, including the
not-checked states (today it is told "no interactions found" when the check
never ran).

Failure rules:

| What happens | Result |
|---|---|
| Structured parsing fails and the parser falls back to raw text | Medication and allergy lists marked unreliable; interaction and allergy locks `not_checked` for every proposal |
| Reasoning fails | No report; the pipeline status says where it stopped |
| A source is unreachable, slow, returns an error or malformed data | That lock `not_checked`, with the reason |
| A drug name cannot be resolved | `not_checked` |
| The lock step itself raises or times out | Every proposal `not_checked` (default deny) |
| Retrieval fails | Every quote `not_checked` |
| Model output was truncated and repaired | Opinion marked "may be incomplete" by code; its proposals still go through the locks |
| `include_drug_check` or `include_guidelines` is false on the request (both exist today and default to true) | `not_checked`: "turned off for this request" |

Two signals this depends on are implicit today and become explicit typed values
as part of this work: whether the parser fell back to raw text (now only a
sentence in `additional_notes`), and whether the model's output was truncated or
repaired (now private attributes on the service instance).

### 7.6 What the clinician sees

Checks come first, held before released. Opinion comes after, in a visibly
different container. Every section always renders, including when empty.

The sketch is illustrative. The findings in it are placeholders, not data from
any source.

```
CHECKS  decided by lookups, not by the model
  HELD (3)
   x Start aspirin               FLAGGED: interaction with warfarin
       DDInter 2.0 (2024-05): <severity and text from the source>
       Compared against: warfarin, lisinopril, metformin (from the note)
   ? Start clarithromycin        NOT CHECKED: the source does not cover the
                                 pair clarithromycin + lisinopril
   ? Start "metropolol"          NOT CHECKED: drug name not recognised
  RELEASED (1)
   v Start <drug>                no interaction listed, no allergy match
       Interaction: DDInter 2.0 (2024-05) vs warfarin, lisinopril, metformin
       Allergy: RxClass (NLM) vs sulfonamides
       These lookups found nothing. That is all this means.
  CURRENT MEDICATIONS (from the note)
   v warfarin, lisinopril, metformin   no interaction listed between them
  ALSO MENTIONED IN THE MODEL'S TEXT
   x <drug>                      FLAGGED: interaction with warfarin
  NOT CHECKED BY THIS SYSTEM
     dose, kidney or liver adjustment, pregnancy, duplicate therapy,
     drug-condition contraindications, cross-reactivity between classes

GUIDELINE QUOTES
   v "Target BP <130/80 for most adults."  AHA/ACC Hypertension (2017)
       matches demo corpus entry cardio-001 (a summary, not the guideline)
   x 1 statement attributed to a guideline was not found in it

MODEL OPINION  not verified by any source
   Differential diagnosis, reasoning, other suggestions

PIPELINE
   parse ok, reasoning ok, guidelines timed out, final checks ok
```

The Markdown export carries the same statuses. The two stale lines of UI copy
("Checking RxNorm interactions...", "real FDA databases") are corrected. The
frontend contains no logic that can upgrade a status.

### 7.7 Things switched off or frozen (my calls)

- **FHIR, CDS Hooks and MCP are switched off** (routes not mounted, the MCP
  entry point refuses to start) until a later project brings them under the
  interlock. They currently return an empty card list when the pipeline fails,
  and the FHIR adapter changes clinical meaning in several places. Their code
  stays in the repo.
- **`tracks/` keeps working against a frozen copy** of today's synthesis and
  report types, moved under `tracks/shared/`. Nothing under `app/` imports that
  copy. The tracks are not interlocked.
- **`validation/` reads the new report through one adapter** in
  `validation/base.py`. No scoring logic changes.
- **The REST and WebSocket payloads change shape, with no backward
  compatibility.** No external consumer is known, and the integration surfaces
  are switched off. The frontend report view and the Markdown export are
  rewritten to the new shape as part of this work.

### 7.8 The proof

An offline test suite, separate from the existing tests, running against the
committed fixture source (7.4):

1. **Fault matrix.** Each lock against each fault: source not installed,
   unreachable, timeout, HTTP 404, 429 and 500, malformed payload, name not
   recognised, pair not covered, unreliable patient list, lock raising. Assert
   the outcome and reason, and that the proposal is never released.
2. **Lying model.** A scripted model whose output: claims every interaction was
   checked; names a drug only in free text; invents a quote; changes one word of
   a real quote; misspells a drug; adds `status`, `receipt` and `released`
   fields; returns truncated JSON; leaves out a medication that is in the
   patient text.
3. **Canary.** A unique marker is placed in every model-written field. It may
   appear only inside the opinion section and in the "as proposed" name of a
   proposal, nowhere else in the report.
4. **Schema walk.** No model passed to `generate_structured` contains a status
   or receipt type.
5. **Step failures.** Each pipeline step failing or timing out, one at a time
   and in pairs.
6. **Regression.** The audit's reproduction (warfarin and aspirin with the name
   lookup down) now returns `not_checked`.

**Demo mode.** A few bundled synthetic patients run end to end with no GPU, and
with no network once the setup step in 7.4 has run, using recorded or scripted
model output replayed through the MedGemma service. A switch simulates an outage of any one source, so the
affected lines can be seen changing to "not checked". Scripted model output is
labelled as scripted.

### 7.9 Done means

- The proof suite passes offline.
- Every existing test still passes, is updated to the new shape with its intent
  kept, or is deleted with a one-line reason recorded in the change description.
  The owner reviews that list.
- Demo mode runs a bundled case offline, and the outage switch works.
- One live run against the real model, when the endpoint is next switched on.
  This is not required for the rest to be accepted.

## 8. What this does not prove

These go into the README as written:

- A cleared lock means one lookup, on the listed items, against one version of
  one source, found nothing. It does not mean the drug is right for the patient.
- From free text, the comparison list can be incomplete. In a real deployment it
  would come from the record.
- The drug-name list misses misspellings, abbreviations and unlisted brands.
- Sources have gaps and errors. The demo sources are public reference data.
- The diagnosis and everything in the opinion section are the model's.
- The model still decides what to propose.

## 9. Left to the builder

- Module, class and file names and layout.
- How model output is recorded and replayed in demo mode.
- How the drug-name list is built and stored. For the demo the intent is the
  DDInter vocabulary plus RxNorm ingredient and brand names, fetched at setup.
  For the proof suite it is the fixture source's names.
- Whether name normalisation uses the live API with a cache or a local subset.
- Visual styling, within the ordering and wording rules in 7.6.
- Whether to add a frontend test runner for the status-wording function (none
  exists today).
- The reason-code list beyond those named in 7.3 and 7.5.

## 10. To verify before relying on it

- DDInter file columns, and whether each category file holds every interaction
  involving a drug in that category (7.4). Done on 2026-11-30; see section 11.
- That MedGemma returns the larger structured output reliably. This cannot be
  checked offline; structured output today is a schema pasted into the prompt
  plus truncation repair.

## 11. Amendments after checking the sources (2026-11-30)

These were found by downloading the DDInter files and calling the RxNav API
while writing the build plan. Each is my call unless marked otherwise.

**DDInter**

- The columns are `DDInterID_A, Drug_A, DDInterID_B, Drug_B, Level`. `Level` is
  Major, Moderate, Minor or Unknown. There is **no interaction text**, so a
  flagged line shows the source's level and nothing more.
- Drug names are DDInter's own ("Acetylsalicylic acid", not "aspirin"). RxNorm's
  exact-name search resolves them, so both sides are compared by RxNorm
  ingredient id.
- The server also serves files for the six categories the download page does not
  list (C, G, J, M, N, S), at the same address pattern. **The setup script
  installs all fourteen files** (the owner's decision, 2026-12-12). The source's
  displayed standing names the six that the site serves but does not list.
- All fourteen files together hold 234,981 pairs over 1,971 drugs. The DDInter
  2.0 paper reports about 302,516. The download is therefore **not the whole
  database**, and the source's displayed standing says so.
- Each file holds every row for the drugs DDInter assigns to that category: in
  the fourteen files no row sits outside the home file of one of its two drugs.
  1,751 drugs have a home file. 220 (vaccines, herbals, some newer drugs) have
  none and appear only as the other side of someone else's row.
- **Coverage rule.** A pair is covered when both drugs are listed in the
  installed files and at least one of them is a *home drug*: one of the
  installed files holds every installed row that mentions it, and RxClass gives
  that drug an ATC code in the same category. A covered pair with no row is
  clear. A pair that is not covered is `not_checked`. A row always flags,
  covered or not.

**Allergy lock**

- The class relations that exist in RxClass are MED-RT `ci_chemclass` and
  DailyMed `has_chemical_structure`. Both are used. ATC is not used for allergy
  matching: looking a class up by name in ATC returns only small sub-groups.
- These relations are sparse (warfarin and celecoxib have neither). When the
  recorded allergy is a drug class and RxClass has no class data for the drug,
  the result is `not_checked`: "the source has no drug-class data for <drug>".
- Added: when the recorded allergy is a single drug and the proposed drug shares
  a chemical class with it, that flags. It can only add flags.
- A model-written allergy entry such as "NKDA" is dropped from the allergen
  list and never clears the lock. Only the code's search of the patient text can
  establish "no known drug allergies".

**Other rules settled while planning**

- A quote that is not found in its cited entry is `flagged` (7.3's table said
  "n/a"; 7.6's sketch already showed it with a cross).
- A drug with nothing else to compare against is `not_checked` for interactions:
  nothing was looked up, so there is no receipt.
- When the patient lists are unreliable, a row that is found still flags. The
  lock just never clears.
- The text scan ignores a short committed list of everyday words that are also
  drug names (glucose, potassium, iron, oxygen, water and similar), so that a
  lab value is not read as a medication. The report lists the ignored words.
  A drug the model extracts under one of those names is still checked.
- The canary rule in 7.8 allows model text in one more labelled place: the
  "as written" name of any checked item, allergy or cited guideline id.
- Bundled demo cases use a scripted retrieval step as well as a scripted model,
  because the retrieval step needs an embedding model that may not be on disk.
- FHIR, CDS Hooks and MCP are switched off by a guard at the top of each module
  that stops it importing, in addition to their routes not being mounted.
