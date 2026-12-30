#let title = [How Weight Quantization Changes Adaptive Computation in Looped Language Models]
#let archive = "https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization"
#let rev = "d98729600bc1150f74935c527136b2c186810a95"
#let ink = rgb("#182534")
#let teal = rgb("#006665")
#let slate = rgb("#42576a")
#let rust = rgb("#a44320")
#let mist = rgb("#edf3f4")
#let hair = rgb("#bfcccf")
#let small(body) = text(size: 9.75pt, fill: slate, body)
#let source(path, body) = link(archive + "/blob/" + rev + "/" + path, body)
#let cite(n) = link(label("ref" + str(n)))[#box[\[#n\]]]
#let rule = line(length: 100%, stroke: 0.5pt + hair)
#set document(title: title, author: ("Marcus V. Lemes de Oliveira", "Yan Kaled"), date: none)
#set text(font: "Libertinus Serif", lang: "en", size: 11.8pt, fill: ink)
#set page(
  paper: "a4", margin: (x: 24mm, top: 23mm, bottom: 23mm),
  header: context if counter(page).get().first() > 1 [
    #small[Weight quantization and adaptive computation]
    #v(-4pt)#rule
  ] else if counter(page).get().first() == 1 [
    #align(center)[#text(size: 9.75pt, weight: "bold", fill: teal)[Preprint — Not peer reviewed]]
  ],
  footer: context [
    #rule#v(-4pt)
    #small[December 2026 #h(1fr) #counter(page).display() #h(1fr) Research paper]
  ],
)
#set par(justify: true, leading: 0.63em, spacing: 0.92em)
#show link: set text(fill: teal)
#show heading: set text(fill: ink)
#show heading.where(level: 1): set text(size: 17pt)
#show heading.where(level: 2): set text(size: 12.5pt, fill: teal)
#show heading: set block(above: 1.24em, below: 0.64em)
#show raw: set text(size: 0.83em)
#let note(body) = block(width: 100%)[
  #set par(leading: 0.44em, justify: false)
  #small(body)
]
#let caption(tag, body) = note[#text(weight: "bold", fill: ink)[#tag.] #body]
#let data(cols, ..cells) = block(width: 100%)[
  #set text(size: 10.45pt)
  #set par(leading: 0.4em, justify: false)
  #table(
    columns: cols, align: (x, y) => if x == 0 {left} else {right},
    stroke: none, inset: (x: 5pt, y: 5pt),
    fill: (x, y) => if y == 0 {ink} else if calc.even(y) {mist},
    table.header(..cells.pos().slice(0, cols.len()).map(x => text(fill: white, weight: "bold", x))),
    ..cells.pos().slice(cols.len()),
    table.hline(stroke: 0.6pt + hair),
  )
]
#let bars(name, counts) = {
  let n = counts.sum()
  grid(
    columns: (90pt, 1fr, 84pt), align: (left + horizon, left + horizon, right + horizon),
    text(size: 10.45pt, name),
    stack(dir: ltr, ..counts.enumerate().map(((i, k)) =>
      rect(width: (100% * k / n), height: 11pt, stroke: none, fill: (rust, teal, rgb("#a7bac9")).at(i)))),
    text(size: 10.45pt)[#counts.at(0) / #counts.at(1) / #counts.at(2)],
  )
}
#let swatch(color) = box(baseline: 0pt, width: 8pt, height: 8pt, fill: color)

#set par(leading: 0.56em, spacing: 0.74em)
#align(left)[#set par(justify: false)
#text(size: 21.3pt, weight: "bold", hyphenate: false)[#title]]
#v(4pt)
#let marcus_email = "marcus.lemes.oliveira@alumni.usp.br"
#let yan_email = "yan.kaled@alumni.harvard.edu"
#grid(
  columns: (1fr, 1fr), align: center, gutter: 12pt,
  [
    #text(size: 10pt, weight: "bold")[Marcus V. Lemes de Oliveira]\
    #text(size: 9pt)[#link("mailto:" + marcus_email, marcus_email)]
  ],
  [
    #text(size: 10pt, weight: "bold")[Yan Kaled]\
    #text(size: 9pt)[#link("mailto:" + yan_email, yan_email)]
  ],
)
#v(3pt)
#align(center)[#text(size: 9pt)[#link(archive + "/tree/" + rev)[Experiment code and data on GitHub · d987296]]]
#v(3pt)
#rule
== Abstract
A looped language model can spend another pass on a question before answering it. Does a stopping rule calibrated at 16 bits still make the same decisions after weight quantization? We compressed the internal projections of Ouro-1.4B to four bits and kept its learned gate at 16 bits. With unchanged cutoffs, the share of questions that stopped after two passes fell from 38.7% to 0.9% on 3,000 ARC questions. On 900 held-out SciQ questions the drop was 40.0 percentage points (paired 95% interval 36.9 to 43.2). Yet fitting new cutoffs on quantized ARC data gained just two correct answers on ARC and four on SciQ at similar latency. Always taking three passes gave the same 900 SciQ answers as the transferred rule. A separate diagnostic found a much smaller shift with plain rounding than with calibrated clipping. For this checkpoint, the gain from recalibration alone tells us little about how much the stopping decisions changed.

= 1. What survives a change in precision?

Consider a single science question from ARC, #source("results/arc2/test/test-traces.jsonl#L5089-L5090")[#raw("ACTAAP_2008_5_10")]. After two passes the original model favored D. Its stopping score of 0.000881 just cleared the cutoff of 0.000854. At that depth the four-bit model gave B and D exactly the same score, 9.25. Our alphabetical tie-break would have selected B. The model’s stopping score was only 0.0000114, so it took another pass. D then led outright and matched the answer key. Copying the original decision to stop at two would have cost a correct answer. Copying the numerical cutoff preserved it.

The distinction matters whenever a small gate reads the output of a much larger network. Even with unchanged gate weights, compressing that network changes the inputs to the gate. We ask how frequently this changes a decision, what the new depths buy in accuracy, and whether adjusting the cutoffs helps at the same time budget.

#v(3pt)
#block(breakable: false)[
  #small[*Exit depth* #h(12pt) #swatch(rust) Two passes #h(10pt) #swatch(teal) Three #h(10pt) #swatch(rgb("#a7bac9")) Four #h(1fr) Counts in depth order]
  #v(2pt)
  #bars([ARC · BF16], (1162, 1390, 448))
  #v(-3pt)
  #bars([ARC · INT4], (27, 2700, 273))
  #v(0pt)
  #bars([SciQ · BF16], (376, 493, 31))
  #v(-3pt)
  #bars([SciQ · INT4], (16, 884, 0))
  #caption[Figure 1][Where the model stopped under identical cutoffs. Each pair covers the same questions (3,000 ARC or 900 SciQ). INT4 uses the calibrated clipping recipe. Nearly all SciQ requests ended at three passes after quantization.]
]
== Related work

Fang et al. swept a common exit threshold on quantized Ouro-1.4B in LoopQ #cite(5). Their Appendix C.3 reports average depth and accuracy with four-bit weights and activations. Kolawole et al. #cite(6) tested frozen stopping rules on compressed puzzle models and examined retuning a step-size threshold. Here we pair the decisions on each question across precisions, keep activation precision fixed and measure the time taken by the resulting policies.

#pagebreak()
#set par(leading: 0.63em, spacing: 0.92em)

= 2. The model and its stopping rule

Ouro-1.4B #cite(1) reuses a stack of 24 transformer layers up to four times. A *loop* is one pass through that stack and its boundary normalization. We used the base checkpoint, with its original tokenizer and inference code as the reference. Each request asks for a single answer letter. The prompt stays fixed across depths, so we can inspect what each pass would have answered without changing the text seen by the next pass.

== A learned score and two fitted cutoffs

Let $h_t$ denote the sigmoid output of the released gate at the last prompt position on loop $t$. It estimates the chance of stopping at that loop conditional on reaching it. Through loops $t = 1, 2, 3$ the cumulative score is

$ F_t = sum_(i=1)^t h_i product_(j < i) (1-h_j). $

We include the first loop's contribution but allow the earliest exit at loop two. If $F_2 >= tau_2$ we stop there. Otherwise we stop at three if $F_3 >= tau_3$, and force an exit at four. The fourth loop receives all remaining probability mass. We accumulate in 16-bit floating point (BF16), so the final score can differ slightly from one. This is a depth-specific threshold policy on Ouro's native gate. We fit the cutoffs ourselves. No gate or model weights were trained.

#data((1fr, auto, auto, auto),
  [Policy], [Weights], [Loop 2 cutoff], [Loop 3 cutoff],
  [Source], [BF16], [0.000854492], [0.002059937],
  [Transfer], [INT4], [0.000854492], [0.002059937],
  [Refit on ARC], [INT4], [0.000028014], [0.005065918],
)
#caption[Table 1][Cutoffs rounded for display. We copied the #source("results/arc2/fit/design.json")[exact stored values] into both evaluations. The two INT4 policies share the same packed weights.]

== What the four-bit model stores

We packed 168 linear maps, the query, key, value and output projections in attention and three feed-forward projections in each layer. Groups of 128 successive input weights in each output row share a BF16 scale and offset. The input embeddings, normalization parameters, output head and halting gate retain BF16. Activation precision stays fixed, including the original higher-precision operations inside normalization.

For each group, we tried keeping 100%, 95% or 90% of its range about the midpoint. We rounded to the nearest of 16 levels, clipping values outside the range. For input channel $j$, let $m_j$ be the mean squared activation pooled over all four BF16 passes on eight 128-token windows from WikiText-2 #cite(2). We picked the range minimizing $sum_j m_j (w_j - hat(w)_j)^2$, breaking ties toward the wider range. This diagonal approximation ignores correlations between channels.

Our sensitivity check used the full range for every group, with the same rounding, packing and CUDA kernel. We call this *plain rounding* or RTN. The comparison changes how we choose the range. Both recipes use weight-only quantization, commonly called W4A16.

Li #cite(7) showed that fitting quantizers on the first pass alone can miss directions that matter later. LoopQuant #cite(8) also models variation across passes and varies activation precision. We use all four passes for weight calibration while holding the precision of activations fixed. We fit ranges to reconstruct weights. There is no term for preserving the gate score or a particular exit depth.

#pagebreak()

= 3. Fitting and testing the policies

== Two datasets with different jobs

We used four-option science questions from the AI2 Reasoning Challenge (ARC) #cite(3) and SciQ #cite(4). After a zero-shot instruction, the prompt lists the question and four options and ends in #raw("Answer:"). We choose the largest logit among the single tokens for a space followed by A, B, C or D, breaking ties alphabetically. The unrestricted vocabulary winner is recorded separately. We verified the mapping from each source key to the displayed answer text. The keys remain benchmark annotations.

*ARC.* A first screen stopped when full-precision accuracy reached 142/150, above its 90% ceiling. Its two-loop errors and timing estimates informed a separate #source("arc2_protocol.md")[protocol]. We kept those 150 questions out of fitting, validation and testing. In addition to 12 debug items, we used 1,800 questions to fit candidate thresholds, 600 to select among them, and 3,000 held-out questions to test. Each split used two Easy questions for every Challenge question.

*SciQ.* We froze both ARC policies before any SciQ evaluation. We removed support passages, shuffled options and excluded ambiguous order references, duplicates, tokenization failures and prompts over 224 tokens. We screened for near duplicates within SciQ and against ARC at a word-trigram Jaccard similarity of 0.90. We used 10 training items for checks, 300 validation items for diagnostics and 900 of 984 eligible test items. No SciQ labels entered threshold selection.

== Selection on ARC

At each of loops two and three we tried 50 empirical percentiles (0, 2, …, 98) and a never-exit value. We deduplicated the 2,601 pairs by their fit-set decisions. Development timings by length and depth let us shortlist one accurate candidate per range of two-loop exit rates near the time target. We timed each finalist twice per validation question.

The BF16 winner maximized correct answers within 65–75% of measured four-loop BF16 latency. We transferred its cutoffs intact. The INT4 refit had to take 97–100% of measured transfer time and change at least one validation choice. We chose the most accurate eligible refit even if it lost to transfer. Ties favored proximity to the time target, then grid order. The selected refit scored 498/600 against 497/600 for transfer.

== Prespecified comparisons

The primary ARC endpoint was refit accuracy minus transfer accuracy at matched INT4 latency. We required the entire 95% interval for the refit/transfer time ratio to lie in 0.95–1.05. We defined a practical gain as a lower accuracy bound above two percentage points with no increase in mean time. An interval strictly inside ±2 points bounds the effect in both directions for this pair.

The primary SciQ endpoint was the decrease in two-loop exits from BF16 to INT4 under identical cutoffs. The #source("transfer_protocol.md")[replication criterion] required the lower 95% bound to exceed ten percentage points. The ARC shift was already known when we set this criterion. SciQ accuracy and timing were secondary.

We used 10,000 paired percentile bootstrap draws, resampling whole questions for accuracy and exit rates, and ten-question blocks for time ratios. We kept the ARC strata separate. With fewer than 20 correctness reversals we also required a conservative interval. Its endpoints use one-sided exact binomial upper bounds for losses (negated) and wins at error probability 0.0125 each, weighted by stratum size.


#pagebreak()

= 4. What changed on held-out questions?

#data((1fr, auto, auto, auto, auto, auto),
  [Dataset and policy], [Correct], [Accuracy], [Loops], [Lost / gained], [Regret],
  [ARC · BF16 four], [2,705], [90.17%], [4.000], [0 / 0], [0.00],
  [BF16 source], [2,689], [89.63%], [2.762], [49 / 33], [0.53],
  [INT4 four], [2,606], [86.87%], [4.000], [0 / 0], [0.00],
  [INT4 three], [2,389], [79.63%], [3.000], [286 / 69], [7.23],
  [INT4 transfer], [2,451], [81.70%], [3.082], [215 / 60], [5.17],
  [INT4 refit], [2,453], [81.77%], [3.065], [208 / 55], [5.10],
  [SciQ · BF16 four], [822], [91.33%], [4.000], [0 / 0], [0.00],
  [BF16 source], [817], [90.78%], [2.617], [17 / 12], [0.56],
  [INT4 four], [793], [88.11%], [4.000], [0 / 0], [0.00],
  [INT4 three], [770], [85.56%], [3.000], [43 / 20], [2.56],
  [INT4 transfer], [770], [85.56%], [2.982], [43 / 20], [2.56],
  [INT4 refit], [774], [86.00%], [2.899], [41 / 22], [2.11],
)
#caption[Table 2][Answers on the #source("results/transfer/offline.json")[3,000 ARC] and #source("results/transfer/test.json")[900 SciQ] test questions. Loops are means. A harmful exit loses an answer correct at four loops at the same precision. A beneficial exit recovers a wrong one. Regret in percentage points equals 100 times (lost − gained) divided by the number of questions. Values use unrounded counts.]

== Lower precision and stopping early have separate costs

At four loops quantization cost 99 correct answers on ARC (3.30 points) and 29 on SciQ (3.22 points). Applying the original gate cutoffs to INT4 cost another 155 (5.17 points) and 23 (2.56 points), respectively. On ARC the stopping loss alone exceeded the full-depth precision loss. The direction varied by question. Of the 275 ARC answers that changed correctness when we stopped early, 60 improved.

== The two primary tests

*ARC recalibration.* The refit changed 170 depths and 35 answers. It corrected 16 errors, introduced 14 and replaced five wrong answers with other wrong answers. The gain was 0.07 points (95% interval −0.27 to +0.43, exact two-sided McNemar $p=0.856$). It broke even on Easy and gained two on Challenge. Mean request time fell from 82.48 to 82.18 ms, a ratio of 0.9963 (0.9934–0.9992). At matched time the interval excludes a two-point benefit or loss for these cutoffs.

*SciQ replication.* With the same cutoffs, 362 questions that exited at two loops on BF16 went deeper on INT4. Two moved in the opposite direction. The net drop was 360/900, or 40.0 points (36.9–43.2), clearing the ten-point criterion. Across all depths, 395 decisions changed.

On SciQ the ARC refit changed 77 depths and six answers, winning five and losing one. The gain was 0.44 points (bootstrap 0.00 to +1.00, conservative exact bounds −0.71 to +1.41, McNemar $p=0.219$). Its time ratio was 0.9742 (0.9693–0.9788). This secondary comparison met the timing criterion and both accuracy intervals lay inside ±2 points. Small effects remain plausible.

*Sensitivity to ties.* Among choices that changed with refitting, 6 of 35 on ARC and 3 of 6 on SciQ involved a tie for the highest option score at one or both exits. Five of the 30 ARC correctness reversals involved ties. All reported scores use the same prespecified tie-break.

#pagebreak()

= 5. Which questions got the extra work?

Under unchanged cutoffs, 1,645 of 3,000 ARC questions changed depth. Only 26 of the 1,162 BF16 two-loop exits remained there on INT4. One other question moved into that group. The median cumulative score at two loops fell from 0.000236 to 0.00000387.

At loop three the median moved the other way, from 0.0737 to 0.1768 on ARC and from 0.1553 to 0.2832 on SciQ. Of the questions BF16 took to four loops, 384/448 on ARC and 31/31 on SciQ now stopped at three. These medians use every question, even those that would have stopped earlier.

All 27 ARC and 16 SciQ two-loop INT4 transfer exits were correct. All harmful exits occurred at three. A rise in the median score cannot explain every loss. Among the 215 harmful ARC exits, only 49 had run to four on BF16, and 85 had a lower third-loop score on INT4.

== Replaying a decision at another precision

Forcing INT4 from two to three loops increased correct answers from 1,301 to 2,389 on ARC and from 574 to 770 on SciQ. We replayed both gates’ depth decisions on each model’s recorded answers to measure the effect of the change in depth alone.

#data((1fr, auto, auto, auto),
  [Answer scores], [BF16 depths], [INT4 transfer depths], [Change],
  [ARC · BF16], [2,689], [2,679], [−10],
  [ARC · INT4], [2,023], [2,451], [+428],
  [SciQ · BF16], [817], [816], [−1],
  [SciQ · INT4], [713], [770], [+57],
)
#caption[Table 3][Correct answers on all 3,000 ARC and 900 SciQ questions. Each row keeps the answer scores fixed. Replaying decisions on identical prompts does not match latency.]

== What would a shuffle recover?

Imagine shuffling the assigned depths among questions. This preserves the number of exits at each depth. The expected count correct is $sum_(d=2)^4 n_d a_d$, with $n_d$ exits and fixed-depth INT4 accuracy $a_d$ at depth $d$. We sum over the two ARC strata and treat SciQ as one group.

On ARC the shuffle accounts for 403.4 of the 428 additional correct answers. The remaining 24.6 (descriptive 95% interval −7.7 to +57.3) measures the change in how well depths fit individual questions. Shuffling within ten-question length blocks reduces it to 7.3. Resampling such small blocks can bias the estimate.

On SciQ the expected gain was 77.6, leaving a residual of −20.6 (−33.9 to −6.9). Transfer still beat its own shuffle expectation by 3.5 answers. With 884 of 900 questions at three loops, it had little scope to target individual questions.

We chose this analysis after seeing ARC. With unchanged cutoffs, the shift in depths explains much of the gain. Evidence for better targeting is weak. Refitting shows a different pattern. Relative to transfer, the new depth distribution cost 36.3 expected answers on ARC while individual assignments gained 38.3. On SciQ the terms were −16.5 and +20.5. They almost cancel on both datasets.

#pagebreak()

= 6. The letter B and the second position

We rotated each answer through all four positions on 600 ARC validation questions. INT4 picked B on 1,911 of 2,400 presentations at loop two (79.6%) and on 27.9% at four. Relative to BF16, the extra accuracy loss at two versus four was 39.42 points and the excess B preference grew by 47.21 points (#source("results/arc2/rotations.json")[simultaneous 95% lower bounds] 36.58 and 44.79). But B always occupied the second slot. Prior work documents preferences for particular option tokens #cite(9).

For each of 300 separate SciQ validation questions, we crossed four cyclic orders of the answer texts with four cyclic orders of the displayed letters. Each correct text appeared under every letter in every slot. We scored all 16 presentations with each weight recipe, then averaged within question. Unusual letter orders can affect the task. We also checked the four orders that kept the labels alphabetical.

#data((1fr, auto, auto, auto),
  [Measure], [BF16], [INT4 clipping], [INT4 plain],
  [Would exit at two, original cutoff], [48.29%], [0.33%], [43.90%],
  [Chose B at loop two], [26.06%], [51.48%], [25.85%],
  [Chose the second slot at loop two], [25.92%], [22.48%], [25.81%],
  [Correct at two, all orders], [87.29%], [56.63%], [78.06%],
  [Correct at two, alphabetical labels], [91.00%], [64.17%], [84.83%],
  [Correct at four, all orders], [88.10%], [83.17%], [81.73%],
)
#caption[Table 4][#source("results/transfer/diagnostic.json")[SciQ validation diagnostic]. Each rate covers 4,800 presentations per model, except the alphabetical subset (1,200). Choices at a forced depth use all prompts, regardless of whether the gate would exit there. Plain rounding was tested only in this diagnostic in the SciQ study.]

With calibrated clipping, the model picked B more than twice as often as it picked the second position at loop two. Plain rounding brought B selection close to 25%. The ranking by accuracy also depended on depth. Plain rounding led clipping by 21.44 points after two passes. After four, clipping led by 1.44 points. These recipe comparisons are descriptive. Without constraining the answer, the top token at loop two was a valid letter on 84.67% of ARC rotations and 97.65% of SciQ views with clipping.

== Does the gap persist without letters?

We removed the answer list and ranked each answer text by its mean token log probability given the question. At two loops BF16 scored 53.67%, clipped INT4 55.33% and plain INT4 57.00%. At four the rates were 90.00%, 89.67% and 88.67%, respectively. The large lettered deficit was absent. Removing the choices also changed the prompt and the scoring task. It cannot isolate the effect of a single token.

#data((1fr, auto, auto),
  [Change in gap from four loops to two], [INT4 clipping], [INT4 plain],
  [Correct letter], [+25.73 (+22.93)], [+2.85 (+0.76)],
  [B selection], [+25.81 (+23.29)], [+0.06 (−1.42)],
  [Second position], [−4.46 (−6.00)], [−1.40 (−2.96)],
  [Correct text without letters], [−2.00 (−7.33)], [−4.67 (−10.67)],
)
#caption[Table 5][Prespecified contrasts in points for 300 questions, each with 16 lettered presentations and one letterless ranking. We subtract the four-loop gap from the two-loop gap. Accuracy uses BF16 minus INT4 and selection uses INT4 minus BF16. Parentheses give one-sided lower bounds from 10,000 paired question resamples (Bonferroni error 0.05/8 per contrast). Both recipes cleared zero for lettered accuracy. Only clipping cleared zero for B selection.]


#pagebreak()

= 7. How much time did the gate save?

We timed complete, warmed requests on one NVIDIA GeForce RTX 3070 with 8 GiB of memory. The models stayed on the GPU. We ran one request at a time with eager attention and no key/value cache. Every call included tokenization, transfer of inputs, model execution, the stopping decision, scoring and decoding. We synchronized the GPU at both ends. The native policy evaluates the gate during the loop and projects to vocabulary logits only at exit. Fixed depths skip the gate. Full traces project at every depth and were collected outside timing.

We interleaved three repeats in randomized blocks of ten questions of similar length, reversing policy order on alternate questions. We report the mean of per-question medians. On ARC the primary pair covered all 3,000 questions. Extra controls ran on a prescheduled subset of 600. On SciQ we timed four INT4 arms on all 900 questions. BF16 supplied untimed SciQ traces.

#data((1fr, auto, auto, auto, auto),
  [Policy], [ARC correct / 600], [ARC ms], [SciQ correct / 900], [SciQ ms],
  [BF16 four], [534], [80.62], [822], [—],
  [BF16 source], [538], [58.10], [817], [—],
  [INT4 three], [477], [78.30], [770], [57.37],
  [INT4 four], [515], [102.67], [793], [75.00],
  [INT4 transfer], [490], [81.63], [770], [57.69],
  [INT4 refit], [492], [81.60], [774], [56.20],
  [INT4 mix of three and four], [481], [81.93], [—], [—],
)
#caption[Table 6][Paired timing panels. ARC counts and times here use the #source("results/arc2/test_summary.json")[600-question test subset], distinct from validation. The mixture assigned each question a fixed depth before test and uses its measured request at that depth. A dash indicates no measurement.]

== A fixed-depth alternative

On SciQ, transfer ran two loops for 16 questions and three for the other 884. All 16 already had the same letter at three. Fixed three therefore reproduced every transferred choice and took 0.32 ms less per request on average (ratio 0.9945, 95% interval 0.9920–0.9973). Four loops recovered a net 23 correct answers at an additional 17.31 ms per request relative to transfer.

On ARC, fixed three came closest to transfer on validation, although no fixed depth fell within the 3% selection window. Its test time ratio interval (0.945–0.974) extended below the 5% matching window. The assigned mixture met the criterion (0.986–1.021). Its accuracy relative to transfer was −1.50 points (−3.17 to +0.17). This interval allows an advantage for the gate and also a small loss. It extends beyond the two-point band. The full 3,000-question fixed-depth scores in Table 2 have no corresponding full-panel timing.

A second ARC control stopped on the gap between the top two vocabulary logits. It reproduced the four-loop INT4 choices on this panel and got 515 right at 98.29 ms per request. It pays for repeated output projections. A scalar gate cutoff scored 487 at 81.20 ms. The validation procedure retained the transferred settings for both controls.

#pagebreak()

= 8. Interpretation and limits

== What recalibration can change

The transferred rule already sent 2,973 of 3,000 ARC questions past loop two. The refit changed 170 depths, all from three loops. For the 111 questions it moved to two, the correct count fell from 101 to 94. For the 59 it moved to four, the count rose from 37 to 46. A net gain of two hides a seven-answer loss in one group and a nine-answer gain in the other.

The chosen operating point matters. Popescu et al. #cite(10) found that simple confidence scores can rival trained halting gates. Pagadala #cite(11) showed how selection rules can reverse rankings on Ouro. In 2,000 resamples of our ARC validation blocks, the same BF16 finalist won 41.8% of the time. Given that source, the same INT4 refit won 66.9% of the time and no distinct candidate qualified in 8.25%. Our test intervals condition on the chosen policies. Repeating calibration could select another pair.

== Storage, runtime and energy

Including scales and offsets, model state fell from 2.869 to 1.058 GB (decimal), a 63.1% reduction. The models shared some modules during timing, so this measure cannot establish standalone peak memory savings. At four loops on the ARC control panel, INT4 took 27.4% longer per request than BF16. Dividing total estimated request time by correct answers gives 119.62 versus 90.58 ms per correct answer, a 32.1% increase. A smaller model state offered no speed advantage with this kernel at batch one.

We cannot estimate electricity savings. In #source("ENERGY3_RESULTS.md")[separate RTX 3070 measurements], two monitored throughput changes exceeded the 3% limit. An #source("ENERGY4_RESULTS.md")[A100 follow-up] with matching packed weights failed its temperature criterion. Neither study admitted the planned energy comparison.

== What these tasks can establish

Both science datasets predate the model. We checked duplicates and held questions out of our own calibration. Exposure during pretraining is unknown. Answer keys were public, and the split between measurement and scoring was procedural. Scoring a letter tests behavior under a specific prompt. Our crossed orders cannot establish that the model lost the underlying scientific knowledge, or that preferring B caused the gate to move.

In a #source("CONFIRMATION_RESULTS.md")[separate generation study] on 400 GSM8K problems #cite(12), the four-loop INT4 model got only 52 right under an eight-token limit. A different gate policy got 51 with transfer and 50 after refitting. Three correctness reversals give little information about longer answers. A broader #source("DOMAINS_RESULTS.md")[BF16 evaluation] had no four-bit arm. We cannot extend the science findings to those tasks, other architectures, cached decoding or a serving workload.

== Conclusion

On Ouro-1.4B, the original cutoffs and the selected ARC refit gave similar accuracy at comparable latency, even as quantization changed where the model stopped. Check exit depth question by question and time a fixed-depth baseline. On SciQ three passes reproduced all transferred answers slightly faster. On ARC three passes missed the time criterion, and the matched mixture left room for an advantage from adaptive stopping.

#pagebreak()

= 9. Reproducibility

The #link(archive + "/tree/" + rev)[experiment archive at #raw("d987296")] contains the #source("README.md")[replay instructions], environment lock, split manifests, prompt templates and hashes, weight digests and timing records. The instructions reconstruct the science prompts from pinned sources. We used seed 23123, Python 3.12.14, PyTorch 2.11.0 with CUDA 12.8 and Transformers 4.54.1. The #link("https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1")[Ouro-1.4B checkpoint, tokenizer and code] share revision #raw("574fa66c"). SciQ uses the #link("https://huggingface.co/datasets/allenai/sciq/blob/2c94ad3e1aafab77146f384e23536f97a4849815/README.md")[CC BY-NC 3.0 dataset] for noncommercial research. The archive provides retrieval steps for the original text and keys.

For each precision we checked the early-return implementation against the released forward pass at explicit depths. The maximum absolute logit difference on the parity probes was zero (tolerance 0.001). Forced exits at loops two and three executed 48 and 72 layer calls. Packed kernel checks included comparison with dense dequantization. All 36,000 ARC and 10,800 SciQ timed test requests agreed with replay on depth, choice and unrestricted winner. We excluded setup, warmup and traces from request latency. ARC test setup took 31.54 s, including 0.89 s to load, 1.19 s to collect moments and 2.16 s to pack. No compilation or offloading was used.

#note[*Study records.* ARC #source("arc2_protocol.md")[protocol] and #source("results/arc2/fit/design.json")[selection] were frozen in #raw("638edcd") and #raw("8724035"). The SciQ #source("transfer_protocol.md")[protocol] and #source("results/transfer/diagnostic.json")[validation results] were recorded at #raw("7a829d4") and #raw("7d27ab1") before test collection. The archive also records the #source("ARC_FEASIBILITY.md")[stopped ARC screen] and the #source("results/transfer/preflight-vram/stop.json")[SciQ memory preflight] that stopped before loading weights.]

#note[*Writing and review.* AI tools assisted with drafting, editing and checking this manuscript against the archived records. The model-based review was internal. The reported policies and thresholds were fixed before the respective test runs.]

= References

#let bib(n, authors, year, name, id) = [
  #block(above: 6.5pt, below: 6.5pt, width: 100%)[
    #set text(size: 10.45pt)
    #set par(leading: 0.42em, justify: false)
    #grid(columns: (22pt, 1fr), [\[#n\]], [#authors (#year). #link("https://arxiv.org/abs/" + id, name). #small[arXiv:#id.]])
  ]
  #label("ref" + str(n))
]
#bib(1, "R.-J. Zhu et al.", 2025, [Scaling Latent Reasoning via Looped Language Models], "2510.25741")
#bib(2, "S. Merity, C. Xiong, J. Bradbury and R. Socher", 2016, [Pointer Sentinel Mixture Models], "1609.07843")
#bib(3, "P. Clark et al.", 2018, [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge], "1803.05457")
#bib(4, "J. Welbl, N. F. Liu and M. Gardner", 2017, [Crowdsourcing Multiple Choice Science Questions], "1707.06209")
#bib(5, "R. Fang, H.-W. Chen, C.-M. Cheng and M.-S. Chen", 2026, [LoopQ: Quantization for Looped Language Models], "2605.16343v2")
#bib(6, "S. Kolawole, P. Jim, O. M. Busoye, G. Bagai and V. Smith", 2026, [A Tilted Bowl Is Not a Slippery Slope: Compressing Looped Models], "2609.39277v1")
#bib(7, "N. Li", 2026, [Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness], "2609.30820")
#bib(8, "Z. Zhao, Z. Xu, X. Hu, L. Liu, G. Sun and D. Yang", 2026, [LoopQuant: Accurate and Efficient Post-Training Quantization for Looped Transformers], "2610.16368")
#bib(9, "C. Zheng, H. Zhou, F. Meng, J. Zhou and M. Huang", 2023, [Large Language Models Are Not Robust Multiple Choice Selectors], "2309.03882")
#bib(10, "A. C. Popescu, H. Sáez de Ocáriz Borde and P. Liò", 2026, [Adaptive Depth in Looped Transformers: Diagnosing Learned Halting Gates and Trajectory Readouts], "2607.20519")
#bib(11, "M. R. Pagadala", 2026, [When Does Adaptive Halting Win? Selection Rules Matter in Looped Language Models], "2611.02333")
#bib(12, "K. Cobbe et al.", 2021, [Training Verifiers to Solve Math Word Problems], "2110.14168")
