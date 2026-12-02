# Facilitator sheet for the README trial

Invite one student who has never used GridWaveforms. Give them the [exercise](exercise.md) and open the checkout at the [README](../../README.md). Keep this sheet with the observer. Start at the checkout root in a fresh, activated Python 3.12 environment with pip, network access for installation and a writable workspace. Leave package installation and example generation to the student. Use an unused example output directory.

## Run the session

1. Record the checkout revision (`git rev-parse HEAD`), OS and Python version. Start the timer when the student opens the README. Ask the student to work through the printed tasks in order. Let them drive.
2. Mark the **first point the README alone stops being sufficient** when the student asks for guidance, says they cannot continue, or wants to leave the README for another information source, including a guide linked from the README. Record their words and the README location **before** giving a hint. A mistake they correct unaided is an observation. Record an installation or network failure as an environment issue if the evidence supports that diagnosis. After recovery, also record the first documentation difficulty.
3. At this point distinguish independent navigation via a README link, an explicit help request or blockage, and an environment issue. If they follow a README link independently, let them proceed and record their first actual request for help separately. Ask what they expected to find. They may use the resource they chose, take a hint, skip a task or stop. Record the assistance used so a later success remains interpretable. If they stop early, mark the remaining tasks unattempted.

## Blank session record

Copy this section for each session. Use a participant code and short excerpts with local account paths removed.

| Session | Entry |
| --- | --- |
| Participant code, date, first use confirmed | |
| Checkout SHA, OS, Python | |
| First README departure or blockage | Kind, task and elapsed time, or “none observed” |
| First actual request for help | Task, time, student’s words and response, or “none observed” |
| Where they were looking | README heading or last command attempted |
| What they expected or asked | Student’s words |
| What actually happened | Output excerpt, error or observed action |
| Resource requested or hint given | |
| What they did next | |
| Student’s suggested first edit | |

For each task record **README only**, **self-directed with linked guide**, **assisted**, **blocked** or **unattempted**, and the concrete evidence shown.

| Task | Outcome | Evidence or assistance |
| --- | --- | --- |
| Install and run | | |
| Terminal and channels | | |
| Inception and next decision | | |
| Persisted export and global reopen | | |
| Fold assignment | | |

| Follow-up | Entry |
| --- | --- |
| First issue to address and supporting observation | |
| Proposed README wording or environment fix | |
| Retry revision, task and assistance | |
| Retry outcome and remaining difficulty | |

## Reference for interpreting the evidence

* The default example produces 31 global windows of 64 samples and 12 channels. Either terminal is valid. In voltage-first order the currents occupy zero-based columns 3–5, in current-first order 0–2. Each is measured in A, in phase order L1, L2, L3.
* Episode 1, window 14 is `clean` at the 0 ms decision. Its observation ends at inception. Window 15 is `fault_start` at +5 ms. Its observation includes the onset.
* The default public relay export has 62 local rows from the two terminals. Look for the saved raw and Parquet paths in the local manifest and a fresh call to open the global directory after export. Following the README’s relay-guide link independently is self-directed navigation.
* In this fixture `sample_id` is 1 throughout. Assigning that episode to a single fold keeps both terminals and all overlapping windows together. One episode cannot demonstrate an independent train/test evaluation. The participant may demonstrate grouping from the global labels if the export task was blocked.

## Close the loop

After the session, propose one README edit tied to the earliest observed difficulty. Record the proposed wording and the observation that motivated it. If the cause was environmental, record the fix or repeat the affected step before proposing a documentation change. Have the student retry that step from a fresh example directory. Record the revision, assistance needed and outcome. A retry by the same student measures recovery after prior exposure. If no help was needed, record that outcome and any suggestion separately.
