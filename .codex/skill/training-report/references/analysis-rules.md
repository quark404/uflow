# Training evidence and comparison rules

## Read the implementation, not just metric names

For each loss, establish its target representation, mask, reduction denominator,
weight, and aggregation across devices and gradient accumulation. Record whether
the logger samples the last optimizer step or averages an interval. `log_every=100`
does not imply a 100-step average.

Training configuration indicates intent; emitted source counts, runtime configs,
and launch receipts indicate what actually ran. Platform `Running` alone does not
prove optimizer steps. A saved checkpoint alone does not prove a successful
readback. `samples_seen` may count repeated exposure rather than unique examples.

For VLA, distinguish:
- V/L/A modality losses from VQA/trajectory data-domain summaries.
- Clean-state MSE, noise prediction, velocity prediction, and clean prediction
  scored in velocity space; these losses do not share a universal baseline of 1.
- A modality's raw target mean, its mixed-domain-weighted logged value, and its
  final weighted contribution. Verify the total-loss identity on actual records.
- Target groups that are noised and supervised from clean conditioning groups.
  Three supported modalities do not mean every sample predicts all three.
- Native action dimensions from padding dimensions. Low padding loss can conceal
  poor physical-action prediction.

Do not assume these conventions for an unfamiliar repository. In JUICE-style
mixed logs, `loss_V/L/A` can already include domain proportions while excluding
modality weights; `loss_target_*` is a different normalization.

## Convergence and numerical health

Report finite values, spikes, moving windows, dispersion, and gradients/resources
when logged. If the logged norm is before clipping, do not interpret a value above
the clipping threshold as evidence that clipping failed. A successful smoke test
or a single good gradient does not rule out later instability.

Separate a decreasing trend from a plateau, and both from held-out convergence.
Use disjoint windows; show first/last step and observation count. If fewer than
twice the requested window size exist, do not publish an overlapping early/late
comparison as independent evidence. Identify warmup and initialization effects.

Changing samples, tasks, diffusion time, and noise can produce loss fluctuations.
Do not attribute a spike to a specific cause without an isolating check.
Unchanged validation loss with improving training loss is different from both
training and validation improving.

## Baselines and learned ability

Use the same targets, preprocessing, target masks, noise, time distribution, and
loss reduction for model and baseline. Define whether the predictor outputs clean
states, noise, or velocity; returning zero means different things in each space.

Useful denoising controls include copying the noisy input as a clean estimate,
predicting zero, predicting a calibrated mean, and a time-aware linear shrinkage
predictor. Fit any statistics on distinct calibration samples and disclose
overlapping images/episodes and training-source probes. Select stronger baselines
when the actual task warrants them; a trivial baseline win is not a task benchmark.

Report native-action scores separately. Matched per-example comparisons or paired
bootstrap can quantify diagnostic uncertainty, but preserve sample clustering and
state what variation the interval does not cover. A tiny probe does not establish
full-dataset superiority or validation generalization.

Beating condition-free baselines supports useful denoising on those probes. It
does not prove use of image/question/action conditions; condition-shuffle
ablations, held-out evaluation, generation quality, and closed-loop success test
different claims.

## Compare runs fairly

Show the requested axis and at least the confounders needed to interpret it:

| Axis | Establishes | Does not establish by itself |
|---|---|---|
| Same optimizer steps | Progress per parameter update | Equal data exposure or sample efficiency |
| Same sample/token exposure | Data efficiency on that exposure definition | Equal updates or wall-clock cost |
| Same wall time | Time-to-result on those systems | Equal GPU cost |
| Same GPU-hours | Compute-budget trade-off | Equal hardware capability |
| Same fixed evaluation | Capability on that evaluation | Out-of-domain or deployment success |

Use actual elapsed differences to estimate recent throughput. Separate data
preparation, training loop, checkpoint stalls, and queue time. Give ETA as a range
or conditional estimate with an observation time, not a promised completion time.
Do not call a scaling change a causal improvement when batch size, data order,
schedule, updates, or exposure changed with it.

## Provenance and safe reporting

Keep local experiment material local unless external disclosure is authorized.
Use a small source index and claim locators rather than copying full logs or SDK
configs into the report. Record snapshot timestamps in a named timezone.
Existing generated summaries are secondary evidence; trace important numbers
back to logs/configs or mark the source limitation.

Upstream workflow references reviewed 2026-11-02:
- `waybarrios/opencode-power-pack`: modular skill organization, paper evidence
  extraction, and experiment tracking. Tracking is not a technical-report audit.
- `fcakyon/phd-skills`, `plugin/agents/experiment-analyzer.md`: discover →
  compare/debug → report; separate observed behavior from improvement proposals.

These are design references, not runtime dependencies or verified pinned copies.
No upstream agent prompt or install script is required by this skill.
