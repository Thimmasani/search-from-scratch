# Lesson template

Every lesson ships four things and passes the quality gate before release.

## Deliverables
1. `writing/NN_topic.md`: theory article (site).
2. `notebooks/NN_topic.ipynb`: Colab notebook, built from `tools/make_notebook_NN.py`.
3. `solutions/lessonNN.py`: reference solutions for the exercises.
4. `video/NN_topic_outline.md`: script table and a "can you teach it?" checklist.

## Notebook structure
1. Title, Colab badge, "After this lesson you can..." (3 to 4 testable objectives), time, hardware, download size.
2. Setup: clone, standard ESCI download (skips files already present, checks size).
3. Concept in short markdown with one hand-worked example.
4. Exercises: stub, then a test cell with PASS/FAIL. At least one exercise checked against the library on real data.
5. Predict cell before each measured result.
6. Results added to the shared table in `results/results.csv`, on dev first, test once at the end.
7. "Your turn" open exercise.
8. Checkpoint questions, takeaways, pointer to the next lesson.

## Quality gate (all must be true before release)
- [ ] `python3 verify_metrics.py` passes.
- [ ] Solved notebook (`make_notebook_NN.py --solved`) executes top to bottom with zero errors and zero FAIL lines.
- [ ] Learner notebook stops at the first exercise with `NotImplementedError`, not at some earlier cell.
- [ ] Every number in the article appears in a notebook output or `results.csv`.
- [ ] Every claim is marked measured or reasoning. Limits are stated (seeds, sample size, simulated parts).
- [ ] Any third-party implementation (FAISS, LightGBM, ...) is named with the reason it was used.
- [ ] Fixed seeds. Splits by query. Tune on dev, report test once.
- [ ] Colab run-through by a human (cannot be done by the build tooling).
- [ ] You can pass the "can you teach it?" list before recording the video.
