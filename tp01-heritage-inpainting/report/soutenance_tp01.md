# TP1 defense · 10 minutes

| Time | Topic | Evidence to show |
| --- | --- | --- |
| 0:00–1:00 | Explain the restoration task and its use for exploring plausible heritage patterns. | A reference crop, simulated damage, and one completion from the center-mask figure. |
| 1:00–2:30 | Describe licensed sources, grouped splits, and the three coverage levels. | Dataset and split table in the report. Explain the difference between crops, source photos, and site groups. |
| 2:30–4:30 | Contrast Telea's boundary propagation with the GAN and the VQ-VAE + PixelCNN workflow. | Each method's output on the same mask, plus the compositing rule for protecting visible pixels. |
| 4:30–6:30 | Discuss masked fidelity, runtime, and changes with coverage. | Report result tables. Name the best measured method for each metric and explain where fidelity and plausible visual structure can disagree. |
| 6:30–8:30 | Upload the credited example, paint a hole, run the app, and inspect four options. | Local app. Use `demo/demo_tp01.mp4` if the live machine setup is unavailable. |
| 8:30–9:30 | Discuss failure cases and ethical limits. | A large-hole example with broken motif continuity. Explain why a generated fill is a proposal and preserve edit and license records. |
| 9:30–10:00 | Summarize what the comparison measured and how another person can rerun it. | Point to the run configuration, benchmark CSVs, checkpoints, and local setup instructions. |

## Questions to rehearse

- **Why group by source and site?** Related views and crops can expose the same motif across splits and make generalization look stronger than it is.
- **Why use a matched mask set?** Each method gets the same reconstruction problem so differences in mask difficulty do not bias the comparison.
- **Why sample PixelCNN twice in the demo?** An unseen pattern can have several plausible continuations. Different draws make that ambiguity visible.
- **How would you test actual damage next?** Assemble licensed or team-captured examples of wear and fracture, keep site groups separated, and ask a qualified reviewer to assess proposed fills against visible evidence.
