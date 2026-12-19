# Prompt for a teammate's coding agent

Paste the block below into Claude Code, Codex or Cursor, opened in an empty folder or in your existing
`hand_gesture_control` clone. Replace `<NAME>` and `<PART>` (your labelling part from `STATUS.md`).

```text
I am <NAME>, a member of the CENG391 "Hand Gesture Recognition for Device Control" team. Help me join the
model-benchmark work. Do these steps and report back briefly after each:

1. If this folder has no clone yet: git clone https://github.com/BerkayYagizEren/hand_gesture_control.git and cd into it.
   Then: git remote add erdem https://github.com/erdemylmaz/hand_gesture_control.git (skip if it exists), git fetch erdem,
   git switch -c feat/model-benchmark --track erdem/feat/model-benchmark (or git switch feat/model-benchmark && git pull).
2. Read AGENTS.md and STATUS.md and follow AGENTS.md's rules for the whole session. Summarise for me in 5 lines: the goal,
   what is done, what is running, and what the team needs from me now.
3. Set up: python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-models.txt, then run
   .venv/bin/python -m pytest -q and tell me the result line. Do not fix failing tests in files you did not change; report them.
4. Joint labelling is my job, not yours: never place or suggest joint positions. Tell me where to find the pack (joint-labelling-pack.zip,
   a Drive link shared by Erdem), that my part is <PART>, and open label-part-<PART>-of-5.html in my browser
   once I have unzipped it (ask me for the folder). When I say I am done, find the downloaded labels-part-<PART>-*.json in my
   Downloads folder, check it is valid JSON with about 40 results, and tell me to send it to Erdem.
5. Write status/<name in lower case>.md from the template in status/README.md with what I did and what is next, commit only
   that file on a new branch, push it to my own fork, and open a pull request against erdemylmaz/hand_gesture_control branch
   feat/model-benchmark with gh. If I have no fork, show me the text to send to Erdem instead.

Never commit records/, models/weights/, datasets or anything with faces; never push to main; never start training or
Colab sessions; never download HaGRID. Ask me before anything else that writes outside this repo.
```
