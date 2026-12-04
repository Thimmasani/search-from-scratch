# Video outline: Lesson 0, Data, Metrics, and What a Baseline Means

Record this after you can do the "can you teach it?" list below without notes.
Target length 15 to 20 minutes. Two parts: theory (about 8 minutes), notebook walkthrough (about 10 minutes).

## Can you teach it? (check before recording)
- [ ] Explain the four ESCI labels and why Substitute is worth 0.1, not 0.
- [ ] Work out NDCG@2 for `[b, a]` on paper and get 0.6876.
- [ ] Say why a random ranking scores 0.57 and not near 0.
- [ ] Explain rerank mode vs corpus mode and why the same system scores 0.68 and 0.25.
- [ ] Say what is still uncertain (unjudged results, one tie-break seed, no significance tests).

## Part 1: Theory (on-screen: slides or the article diagrams)

| Time | Point | On screen |
|---|---|---|
| 0:00 | Hook: "A search system scored 0.68 and 0.25. Same code. Why?" | The two numbers |
| 0:30 | What this series builds and why start with evaluation | Roadmap levels 0 to 7 |
| 1:30 | ESCI: queries, products, four labels | One query with E/S/C/I products |
| 3:00 | Split by query, not row; show the 100% leak | Leak output from the notebook |
| 4:00 | DCG and NDCG: discount, ideal DCG, the hand-worked example | The three lines of arithmetic |
| 6:00 | MRR in one sentence; what NDCG rewards that MRR does not | Rank-3 example |
| 7:00 | Floors and ceilings: random, oracle, reverse oracle | Bar chart |

## Part 2: Notebook walkthrough (on-screen: Colab)

| Time | Point | Do on screen |
|---|---|---|
| 8:00 | Setup and the one-line download | Run setup cells; say what is downloaded and the size |
| 9:00 | Look at the data | Run the query display; read the labels aloud |
| 10:00 | Exercise 1 and 2: write `dcg` and `ndcg_at_k` | Live-code or paste your solution, run tests, show PASS |
| 12:00 | Match the library on 500 real queries | Show "0 of 500 disagree" |
| 13:00 | Predict, then run the baselines | Say your guess aloud first, then the table |
| 15:00 | Corpus mode and the unjudged share | Show 72.1% and read two unjudged results |
| 17:00 | Your-turn baseline, then the checkpoint questions | Show your own idea's score |
| 18:00 | Takeaways and Lesson 1 teaser | Takeaways cell |

## Delivery notes
- Say a prediction before every "Predict" cell. It is the best part for a learner.
- Show one failure on screen (a FAIL test, then the fix). Learners trust code that fails first.
- State limits plainly: "I ran one tie-break seed", "corpus numbers are pessimistic".
- Do not read the article. Explain it as if to one colleague.

## After recording
- Put the Colab link and the article link in the description.
- Add chapters from the table above.
- Send me the transcript if you want a check that every number you said matches the repo.
