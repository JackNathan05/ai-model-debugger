# Outside test: the text to send, and how it is judged

For Phase 3.7, gate question 6 ([ADR-020](ADRs/ADR-020%20Level%203%20Readiness.md)). **Jack sends it.** The tester gets [docs/outside-test.md](../docs/outside-test.md), which has the
tasks and the questions.

## Text to send

> Hi [name],
>
> I'm building a free program that looks inside small AI models and tests why they give a certain answer. So far only I have used it, and I need one person from outside to try it before I can call it finished.
>
> What it takes: you install it, follow one example from the guide, and then try one question of your own. After that there are 12 short questions. I can't tell you how long it takes, because nobody has done it yet. Finding that out is part of the test.
>
> You need a computer with an NVIDIA graphics card (6 GB of memory or more) and about 30 GB of free space. You don't need to know anything about AI, but you should be fine with typing a few commands.
>
> One odd rule: I can't help you while you do it. If you get stuck, just write down where. That is just as useful to me as finishing.
>
> Everything is explained here: https://github.com/JackNathan05/ai-model-debugger/blob/main/docs/outside-test.md
>
> Would you like to try it? No problem at all if not.

If they have no such graphics card, change the third paragraph to: "I'll send you a finished example to open and read, and you answer five of the questions." This is useful, but does not close gate question 6.

## How it is judged

Fixed on 2026-12-30, before anyone was asked.

| | Passed if |
|---|---|
| Walkthrough | Steps 1 to 7 finished without help from Jack or Claude. Steps marked optional do not count |
| Own question | One investigation ended by itself with a report, whatever the conclusion |
| Answers | Questions 1 to 11 answered. "I don't know" is an answer |

- **All three together close gate question 6.** Version 1.0 can then be proposed to Jack.
- **Opinions do not decide it.** "Not useful" does not fail the test, but it is reported with the same weight as "useful".
- **A wrong reading of the result (questions 6 and 7) is a fault of the app**, not of the person. It is written down and fixed.
- If the person gets stuck: fix what stopped them, then try again **with a new person**. After three failed tries, stop and ask Jack (ADR-020 decision 4).
- One person is one person: the result may be called "one person outside the project completed it", not "used by researchers".

## Results

None yet.
