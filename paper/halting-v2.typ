#let title = [How Weight Quantization Changes Adaptive Computation in Looped Language Models]
#let archive = "https://github.com/GambiTechnologies/looped-transformers-halting-rule-quantization"
#let rev = "d98729600bc1150f74935c527136b2c186810a95"
#let rev2 = "24898deb70ba5ce14d8b090ebdf06922fca7f5ca"
#let revfreeze = "0aaa009d100f02f0e1ea47cc8605360ca74f755d"
#let ink = rgb("#182534")
#let teal = rgb("#006665")
#let slate = rgb("#42576a")
#let rust = rgb("#a44320")
#let mist = rgb("#edf3f4")
#let hair = rgb("#bfcccf")
#let small(body) = text(size: 9.75pt, fill: slate, body)
#let source(path, body) = link(archive + "/blob/" + rev + "/" + path, body)
#let source2(path, body) = link(archive + "/blob/" + rev2 + "/" + path, body)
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
#let swatch(color) = box(baseline: 0pt, width: 8pt, height: 8pt, fill: color)

// Zero-centered interval plot of INT4 minus BF16 changes in two-pass exits.
#let domain-lo = -70.0
#let domain-hi = 40.0
#let plot-w = 228pt
#let label-w = 116pt
#let xpos(v) = plot-w * ((v - domain-lo) / (domain-hi - domain-lo))
#let num2(v) = {
  let neg = v < 0
  let scaled = int(calc.round(calc.abs(v) * 100))
  let i = int(scaled / 100)
  let f = scaled - i * 100
  let fs = if f < 10 { "0" + str(f) } else { str(f) }
  (if neg { "−" } else { "" }) + str(i) + "." + fs
}
#let cirow(lbl, est, lo, hi) = {
  let c = if est < 0 { rust } else { teal }
  let xl = xpos(lo)
  let xh = xpos(hi)
  let xe = xpos(est)
  let val = (if est > 0 { "+" } else { "" }) + num2(est) + " [" + num2(lo) + ", " + num2(hi) + "]"
  box(width: 100%, height: 12pt)[
    #place(dx: 0pt, dy: 1.5pt)[#text(size: 8.8pt, fill: ink)[#lbl]]
    #place(dx: label-w, dy: 0pt)[
      #box(width: plot-w, height: 12pt)[
        #place(dx: xl, dy: 5.4pt)[#line(start: (0pt, 0pt), end: ((xh - xl), 0pt), stroke: 0.9pt + c)]
        #place(dx: xl, dy: 3.8pt)[#line(start: (0pt, 0pt), end: (0pt, 3.2pt), stroke: 0.9pt + c)]
        #place(dx: xh, dy: 3.8pt)[#line(start: (0pt, 0pt), end: (0pt, 3.2pt), stroke: 0.9pt + c)]
        #place(dx: xe - 1.8pt, dy: 3.6pt)[#circle(radius: 1.8pt, fill: c, stroke: none)]
      ]
    ]
    #place(dx: label-w + plot-w + 5pt, dy: 1.5pt)[#text(size: 8.8pt, fill: slate)[#val]]
  ]
}
#let ticks = ((-60, "−60"), (-40, "−40"), (-20, "−20"), (0, "0"), (20, "20"), (40, "40"))
#let cipanel(heading, rows) = {
  let n = rows.len()
  let total = n * 12pt + (n - 1) * 2.5pt
  block(width: 100%, breakable: false)[
    #text(size: 10pt, weight: "bold", fill: ink)[#heading]
    #v(2.5pt)
    #box(width: 100%, height: total)[
      #place(dx: label-w + xpos(0), dy: 0pt)[
        #line(start: (0pt, 0pt), end: (0pt, total), stroke: (paint: slate, thickness: 0.7pt, dash: "dashed"))
      ]
      #stack(dir: ttb, spacing: 2.5pt, ..rows)
    ]
    #v(2pt)
    #box(width: 100%, height: 11pt)[
      #place(dx: label-w, dy: 0pt)[
        #box(width: plot-w, height: 11pt)[
          #for pair in ticks {
            place(dx: xpos(pair.at(0)) - 11pt, dy: 0pt)[#box(width: 22pt)[#align(center)[#text(size: 8.2pt, fill: slate)[#pair.at(1)]]]]
          }
        ]
      ]
    ]
  ]
}
#let ci-data-14 = (
  ("Plain RTN · ABCD", 22.25, 17.88, 26.81),
  ("Plain RTN · BCDA", 18.31, 14.69, 22.06),
  ("Plain RTN · CDAB", -21.44, -25.19, -17.38),
  ("Plain RTN · DABC", -25.50, -29.38, -21.50),
  ("Plain RTN · pooled", -9.54, -12.75, -6.17),
  ("Clipped · ABCD", -45.81, -49.88, -41.69),
  ("Clipped · BCDA", -23.31, -26.25, -20.44),
  ("Clipped · CDAB", -57.50, -61.19, -53.75),
  ("Clipped · DABC", -61.44, -65.38, -57.44),
  ("Clipped · pooled", -47.42, -50.58, -44.21),
  ("GPTQ · ABCD", -28.38, -32.00, -24.81),
  ("GPTQ · BCDA", -4.38, -7.19, -1.56),
  ("GPTQ · CDAB", -17.63, -21.06, -14.12),
  ("GPTQ · DABC", -37.31, -40.75, -33.88),
  ("GPTQ · pooled", -19.77, -22.35, -17.25),
)
#let rows-14 = ci-data-14.map(r => cirow(..r))
#let ci-data-48 = (
  ("Plain RTN · ABCD", 20.56, 17.56, 23.63),
  ("Plain RTN · BCDA", 18.00, 14.81, 21.38),
  ("Plain RTN · CDAB", 0.88, -2.44, 4.31),
  ("Plain RTN · DABC", 5.06, 2.06, 8.06),
  ("Plain RTN · pooled", 7.98, 5.46, 10.54),
  ("Clipped · ABCD", -2.81, -5.31, -0.38),
  ("Clipped · BCDA", -12.38, -15.06, -9.69),
  ("Clipped · CDAB", -32.63, -35.69, -29.50),
  ("Clipped · DABC", -34.00, -37.19, -30.69),
  ("Clipped · pooled", -26.33, -28.69, -23.96),
  ("GPTQ · ABCD", -28.88, -32.19, -25.50),
  ("GPTQ · BCDA", -36.25, -39.69, -32.69),
  ("GPTQ · CDAB", -56.94, -60.50, -53.31),
  ("GPTQ · DABC", -49.38, -52.81, -45.88),
  ("GPTQ · pooled", -47.52, -50.31, -44.60),
)
#let rows-48 = ci-data-48.map(r => cirow(..r))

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
#align(center)[#text(size: 9.5pt)[V2 preprint  ·  Experiment archives on GitHub   #link(archive + "/tree/" + rev2)[V2 (24898de)]  ·  #link(archive + "/tree/" + rev)[V1 (d987296)]]]
#v(4pt)
#rule
== Abstract
A looped language model can make several passes through the same layers before answering. Each pass takes time. Does reducing the precision of the model’s weights change when it stops? We kept the stopping rule fixed and measured the two-pass stopping rate, the percentage of question presentations that ended after two passes, the first chance to stop. We tested Ouro-1.4B on 400 multiple-choice science questions. With answers labeled ABCD, plain rounding of the weights in its layers from 16 bits to four raised this rate from 48.19% to 70.44%, an increase of 22.25 percentage points. Across three other label orders, the rate fell by 9.54 points on average. The two changes differed by 31.79 points (95% interval 28.04 to 35.54). Across all four orders, the rate fell just 1.59 points. On Ouro-2.6B, both the ABCD rate and the average for the other orders rose. In a separate test at similar response times, adjusting the stopping rule after rounding gave no observed accuracy gain.

= 1. Which model stops first?

On one multiple-choice science question, the original model chose the third answer after three passes. Its four-bit copy chose the same answer after two. We then changed only the letters beside the answers. Both models still chose the third answer. This time the original finished in two passes and the copy took three.

#block(width: 100%, fill: mist, inset: 12pt, radius: 3pt)[
  #set par(justify: false)
  #text(size: 10pt, fill: slate)[Ouro-1.4B · Same question and answer texts in both rows]
  #v(6pt)
  #grid(columns: (1.24fr, 1fr, 1fr, 1.1fr), row-gutter: 7pt, align: (left, center, center, right),
    [*Labels in order*], [*Original*], [*Four-bit copy*], [*Both chose*],
    [A   B   #text(fill: teal, weight: "bold")[C]   D], [3 passes], [#text(fill: teal, weight: "bold")[2 passes]], [C · third answer],
    [D   A   #text(fill: teal, weight: "bold")[B]   C], [#text(fill: teal, weight: "bold")[2 passes]], [3 passes], [B · third answer],
  )
]
#note[We selected this example after seeing the results. Appendix C gives the scores for SciQ item #raw("train-10206").]

If we had recorded just the answers, these two versions of the model would have looked identical on this question. Counting the passes reveals what changed. The four-bit model saved one pass with the usual ABCD labels and spent one extra pass with DABC.

== Why count passes?

If rounding makes the model stop sooner for one order of the letters and later for another, the average across orders can hide both changes.

Our *two-pass stopping rate* is the percentage of times the model answered at its first opportunity, after two passes. We also asked whether adjusting the stopping rule after compression could improve accuracy at a similar response time.

#pagebreak()
= 2. What changes when we compress the model?

== The decision to take another pass

Ouro #cite(1) reads a question and its four possible answers together. One trip through the layers is a *pass*. The first pass processes the question and options. Each later pass builds on the previous one. A learned part of the model, the *gate*, estimates how likely the model is to stop at each pass. We combine these estimates into a cumulative score. Once that score reaches the cutoff for an allowed pass, the model answers.

#block(fill: mist, width: 100%, inset: 11pt, radius: 3pt)[
  #set text(size: 10.5pt)
  #set par(justify: false)
  #grid(columns: (1fr, 0.8fr, 1fr), rows: 3, align: center + horizon, row-gutter: 6pt,
    [*After pass 2*], [*After pass 3*], [*After pass 4*],
    [Below cutoff →], [Below cutoff →], [Always answer],
    [#text(fill: teal)[*At or above? Answer.*]], [#text(fill: teal)[*At or above? Answer.*]], [],
  )
]
#note[We allow up to four passes. With the original cutoffs on Ouro-2.6B, the model cannot stop after pass three. If it continues past two, it takes all four passes.]

== The same rule can see a different score

The original model uses 16-bit numbers (BF16) for its weights. For the large matrices inside each layer, we replace each weight with the nearest of 16 levels shared by a group of weights. A four-bit integer (INT4) identifies the level. We call this form of *quantization* plain rounding.

#block(width: 100%, inset: 10pt, stroke: 0.5pt + hair, radius: 3pt)[
  #set text(size: 10.5pt)
  #grid(columns: (1fr, auto, 1fr, auto, 1fr), align: center + horizon, column-gutter: 6pt,
    [*Two weights* \ 0.12 and 0.14], [→],
    [*Nearest level* \ 0.10 for both], [→],
    [*Stored value* \ Same four-bit code],
  )
  #v(3pt)
  #align(center)[#small[Illustration with adjacent levels 0.10 and 0.20. Actual levels vary by weight group.]]
]

Rounding can change the signal the gate receives. For the ABCD version of the opening example, the score crossed the cutoff even though the gate and the cutoff stayed the same.

#data((1fr, auto, auto),
 [For the ABCD example on page 1], [Original], [Four-bit copy],
 [Score after pass two], [0.000278], [0.003372],
 [Cutoff after pass two], [0.000854], [0.000854],
 [Decision], [Continue], [*Answer now*],
)
#note[Values rounded for display. These are stopping scores. A score of 0.003372 does not give the probability that the answer is correct.]

We kept the gate at 16 bits. Using its original cutoffs on the compressed model is called *transfer*. Choosing new cutoffs for that model is a *refit*. We chose cutoffs on the ARC science benchmark #cite(3) before testing on a separate dataset, SciQ #cite(4).

== How we isolated the letters

We showed each of 400 SciQ questions with four orders of the letters (ABCD, BCDA, CDAB and DABC). For each order we tried the same four arrangements of the answer texts. We call each version of a question a *presentation*. Each order therefore had 1,600 presentations. To estimate uncertainty, we treated the 400 questions as independent and kept all 16 versions of each question together.

#pagebreak()
= 3. Why the average barely changed

With the labels in ABCD order, the two-pass stopping rate on Ouro-1.4B was 48.19% at 16 bits and 70.44% after plain rounding. The increase was 22.25 percentage points.

The rate also rose for BCDA, but fell for CDAB and DABC. Averaging the four orders equally, the rate went from about 47.6% to 46.0%, a decrease of just 1.59 percentage points.

#block(fill: mist, inset: 10pt, radius: 3pt)[
#let chart-lo = -40.0
#let chart-hi = 40.0
#let chart-w = 190pt
#let chart-x(v) = chart-w * ((v - chart-lo) / (chart-hi - chart-lo))
#let chart-row(r, emphasis: false) = {
  let label = r.at(0).split(" · ").last()
  let weight = if emphasis { "bold" } else { "regular" }
  let est = r.at(1)
  let lo = r.at(2)
  let hi = r.at(3)
  let c = if est < 0 { rust } else { teal }
  box(width: 100%, height: 21pt)[
    #place(dx: 0pt, dy: 6pt)[#text(size: 10pt, weight: weight)[#label]]
    #place(dx: 98pt, dy: 0pt)[#box(width: chart-w, height: 21pt)[
      #place(dx: chart-x(0), dy: 0pt)[#line(start: (0pt, 0pt), end: (0pt, 21pt), stroke: 0.55pt + luma(175))]
      #place(dx: chart-x(lo), dy: 10pt)[#line(start: (0pt, 0pt), end: (chart-x(hi) - chart-x(lo), 0pt), stroke: 1.2pt + c)]
      #place(dx: chart-x(lo), dy: 7.5pt)[#line(start: (0pt, 0pt), end: (0pt, 5pt), stroke: 1pt + c)]
      #place(dx: chart-x(hi), dy: 7.5pt)[#line(start: (0pt, 0pt), end: (0pt, 5pt), stroke: 1pt + c)]
      #place(dx: chart-x(est) - 2.5pt, dy: 7.5pt)[#circle(radius: 2.5pt, fill: c, stroke: none)]
    ]]
    #place(dx: 303pt, dy: 6pt)[#text(size: 10pt, fill: if emphasis {teal} else {ink}, weight: weight)[#(if est > 0 { "+" } else { "" })#num2(est)  (#num2(lo) to #num2(hi))]]
  ]
}
#text(size: 11pt, weight: "bold")[Figure 1. Change in the share stopping after two passes]
#v(3pt)
#text(size: 10pt, fill: slate)[Ouro-1.4B · Plain four-bit rounding minus 16-bit baseline · Percentage points]
#v(3pt)
#box(width: 100%, height: 14pt)[
  #place(dx: 98pt, dy: 0pt)[#box(width: chart-w, height: 14pt)[
    #for tick in (-40, -20, 0, 20, 40) {
      place(dx: chart-x(tick) - 10pt, dy: 0pt)[#box(width: 20pt)[#align(center)[#text(size: 9pt, fill: slate)[#str(tick)]]]]
    }
  ]]
  #place(dx: 0pt)[#small[Label order]]
  #place(dx: 303pt)[#small[Change (95% interval)]]
]
#stack(dir: ttb, spacing: 0pt, ..ci-data-14.slice(0, 4).map(r => chart-row(r)))
#v(2pt)
#rule
#v(2pt)
#stack(dir: ttb, spacing: 0pt,
  chart-row(("Other three", ..ci-data-14.at(4).slice(1))),
  chart-row(("ABCD − other three", 31.79, 28.04, 35.54), emphasis: true),
)
#v(4pt)
#small[The two-pass stopping rate is the share of question presentations ending after two passes. “Other three” is the mean change for BCDA, CDAB and DABC. Each interval comes from paired resampling of the same 400 questions.]
]

== Why compare ABCD with the other three orders?

An earlier analysis of 300 questions suggested a difference between the usual ABCD order and the average of the three rotations. We chose that comparison after seeing those results. To test whether it would hold up on new questions, we #source2("v2_protocol.md")[registered the comparison] before collecting the new predictions.

The three rotations averaged −9.54 points. The gap between the ABCD change and that average was *22.25 − (−9.54) = 31.79 percentage points*. We call this gap the *interaction*. The two changes were on opposite sides of zero, as were their 95% intervals. That met our registered definition of a reversal. BCDA moved in the same direction as ABCD, so the reversal applies to the average of the three rotations.

== Where the result changes

On Ouro-2.6B, plain rounding raised the rate for ABCD (+20.56 points) and the mean rate for the other three orders (+7.98). The gap was smaller and there was no reversal. The larger model also used different cutoffs, so we cannot attribute the difference to model size alone.

The compression method mattered. Limiting the range of weights before rounding, or *clipping*, nearly eliminated two-pass stops on Ouro-1.4B. On both models, clipping and a second method called GPTQ lowered the ABCD rate and the mean rate for the other three orders. Appendix D compares these methods.

#pagebreak()
= 4. What did stopping early cost?

We measured accuracy and response time on 900 SciQ questions, including the 400 above. We used only the original version of each question, so this comparison cannot tell us whether changing the letters improves accuracy or saves time.

With the same stopping rule, plain rounding changed how many passes Ouro-1.4B took on *40.56%* of questions and which answer it chose on *13.44%*. A different answer can still be wrong.

== How much accuracy did each step cost?

#data((1fr, auto, auto),
 [Ouro-1.4B], [Accuracy], [Time per answer],
 [Original, four passes], [90.11%], [73.81 ms],
 [Original, adaptive stopping], [89.11%], [49.73 ms],
 [Four-bit, four passes], [85.11%], [74.00 ms],
 [Four-bit, adaptive stopping], [84.67%], [44.77 ms],
)
#note[Accuracy is the percentage of all 900 questions answered correctly. Adaptive stopping uses the original cutoffs. On one RTX 3070, we timed three runs per question and averaged the median times. Each answer was one letter. We measured each precision in a separate session. Timing comparisons across precisions are descriptive.]

At four passes, plain rounding reduced accuracy by *5.00 percentage points* (95% interval 3.00 to 7.00). Within the four-bit model, stopping early cut response time by *39.5%*. Accuracy fell another *0.44 points*, although the 95% interval spans a loss of 2.22 points to a gain of 1.33. Early stopping turned correct answers into errors on 4.00% of all 900 questions and corrected errors on 3.56%.

== Did new cutoffs help?

We compared new cutoffs with the original ones for three compression methods on each of two models. We counted times as comparable only when the entire 95% interval for the change in response time relative to the original rule fell between −5% and +5%. Five of six comparisons matched. Accuracy changed by −1.00 to 0.00 percentage points in those five. Small gains remain possible.

We tested two simpler rules. One always uses the same number of passes. The other assigns one of two pass counts in advance. Six of 28 comparisons met the same timing criterion relative to these simpler rules. Adaptive stopping scored higher in three, but only one 95% interval lay entirely above zero. On Ouro-2.6B with clipped weights, the original rule beat three fixed passes by 1.44 percentage points (0.22 to 2.67). We did not adjust for multiple comparisons, so this finding needs replication (Appendix J).

== Conclusion

On Ouro-1.4B, averaging across label orders hid large changes in how often the model stopped after two passes. When testing a compressed model, vary the letters and record both the answer and the stopping pass. Compare the original rule with a fixed number of passes at a similar response time before investing in new cutoffs.

#pagebreak()
= Appendices

= A. Models, stopping rule and quantizers

ByteDance’s Ouro-1.4B and Ouro-2.6B #cite(1) repeat a stack of 24 and 48 transformer layers respectively, up to four times. Each pass processes the same prompt using the previous pass’s hidden states. Both checkpoints share a tokenizer and implementation.

== A learned score and fitted cutoffs

The gate estimates a stopping probability at each pass. Its cumulative score adds each pass’s contribution after weighting it by the probability of reaching that pass. We use the score to make a deterministic decision.

Let $h_t$ denote the sigmoid output of the released gate at the last prompt position on pass $t$. Through passes $t = 1, 2, 3$ the cumulative score is

$ F_t = sum_(i=1)^t h_i product_(j < i) (1-h_j). $

We disable the first exit. At pass two or three, we stop if $F_t >= tau_t$. Any remaining request ends at four. For example, a score of 0.001 at pass two clears the 1.4B source cutoff. A score of 0.0008 requires another pass. The learned gate weights stay fixed. Only its two cutoffs are fitted.

#data((1fr, auto, auto),
  [Checkpoint and policy], [Pass 2 cutoff], [Pass 3 cutoff],
  [1.4B source, transferred to all INT4], [0.0008544922], [0.0020599365],
  [1.4B plain RTN refit], [0.0006790161], [0.0012588501],
  [1.4B clipped refit], [0.0000280142], [0.0050659180],
  [1.4B GPTQ refit], [0.0006678772], [0.0010815430],
  [2.6B source, transferred to all INT4], [0.0001239777], [2 (disabled)],
  [2.6B plain RTN refit], [0.0010681152], [0.0064819336],
  [2.6B clipped refit], [0.0029754639], [0.0000743675],
  [2.6B GPTQ refit], [0.0005187988], [0.0184326172],
)
#caption[Table 1][Rounded cutoffs. We transfer each BF16 source pair unchanged to that checkpoint’s INT4 models. A cutoff of 2 exceeds any probability, so the 2.6B source skips the third exit. #source2("results/v2/fit-01/decisions.json")[Exact values].]

== What the four-bit models store

We packed seven projections per layer into four-bit integers (INT4), covering query, key, value and output in attention and the three feed-forward maps. Each group of 128 input weights in one output row shares a scale and offset. Activations, embeddings, norms, the gate, the vocabulary head and packing metadata use the 16-bit bfloat16 format (BF16). We preserved internal FP32 operations.

Plain round-to-nearest (RTN) uses the full group range. For clipping and GPTQ we recorded all four passes over eight 128-token WikiText-2 windows #cite(2). Clipping selects a range factor of 1, 0.95 or 0.90 by minimizing reconstruction error weighted by input second moments.

Our adaptation of GPTQ #cite(13) pools the input cross-products over all 32 visits to each shared projection. We use the original BF16 trajectory, 1% diagonal damping and sequential error feedback in 128-column blocks without reordering channels. GPTQ rounds scales and offsets to BF16 after FP32 error feedback. Plain and clipped RTN do so before choosing codes. Differences between recipes therefore include metadata rounding.

#pagebreak()

= B. Separating answer labels from answer texts

== Independent shifts of the same four options

We drew 900 questions from the SciQ training split #cite(4). We excluded previously selected SciQ IDs, removed support passages and screened for duplicates within SciQ and against ARC at a word-trigram Jaccard similarity of 0.90. After shuffling eligible IDs with seed #raw("23123-v2-sciq"), we took the first 900 for accuracy and timing and the first 400 of those for the rotation test. We cannot rule out exposure during pretraining.

We rotated the four answer texts and the four labels independently. Suppose the correct answer is iron. Moving the texts one place left and the labels two places left changes the correct letter from B to C. Only the letters and option order vary across the 16 presentations.

#data((1fr, 1fr, 1fr, 1fr, 1fr),
 [Example], [First], [Second], [Third], [Fourth],
 [Original], [A. copper], [*B. iron*], [C. lead], [D. tin],
 [Shifted], [*C. iron*], [D. lead], [A. tin], [B. copper],
)

Each prompt ends in #raw("Answer:"). We choose the highest logit among the single tokens for a space followed by A, B, C or D, breaking ties alphabetically. With zero-based letter index $j$, text shift $c$ and label shift $s$, the original option index is $(j-s+c) mod 4$. We checked each mapped key against the source answer text before scoring. We used SciQ’s annotations as ground truth. Each checkpoint and precision yielded 900 original prompts plus 15 additional views of each of 400 questions, or 6,900 traces.

== One primary comparison

For each question and label order, we subtract the BF16 two-pass exit indicator from its plain INT4 counterpart and average over the four text orders. Let $A$ be this change for ABCD and $R$ its mean across BCDA, CDAB and DABC. Our primary estimate is the mean of $A-R$ over 400 questions on Ouro-1.4B. We drew 10,000 paired bootstrap samples of whole questions (seed 23123), keeping all 16 presentations and all models together. The 95% intervals use the 2.5th and 97.5th percentiles.

We required a positive lower limit for the difference to replicate the interaction. To call it a reversal, we also required the interval for the mean of $A$ to lie above zero and that for $R$ below zero. All other comparisons are secondary.

== Choosing the cutoffs before testing

We fit candidates on 1,800 AI2 Reasoning Challenge (ARC) questions #cite(3) and selected among them on 600 validation questions. The most accurate eligible BF16 pair had to take 65–75% of four-pass time. Each INT4 refit had to take 97–100% of transfer time and change at least one validation answer. We retained the original 1.4B BF16 and clipped selections. No SciQ data entered fitting. For each active exit we tried 50 empirical percentiles and a disabled exit, then removed pairs with identical decisions on the fit questions. The #source2("V2_REGISTRATION.md")[execution register] records selection and tie rules.

#pagebreak()

= C. Full primary results on Ouro-1.4B

Under the original cutoffs, Ouro-1.4B stopped after two passes on 48.19% of ABCD presentations in BF16 and 70.44% after plain rounding. Changing the letter order to DABC reversed the direction. The BF16 rate was 61.44% and the four-bit rate was 35.94%.

#data((1fr, auto, auto, auto, auto),
  [Model and weights], [ABCD %], [BCDA %], [CDAB %], [DABC %],
  [1.4B BF16], [48.19], [23.31], [57.56], [61.44],
  [1.4B plain INT4], [70.44], [41.63], [36.13], [35.94],
  [1.4B clipped INT4], [2.38], [0.00], [0.06], [0.00],
  [1.4B GPTQ], [19.81], [18.94], [39.94], [24.13],
  [2.6B BF16], [58.38], [40.31], [68.81], [66.88],
  [2.6B plain INT4], [78.94], [58.31], [69.69], [71.94],
  [2.6B clipped INT4], [55.56], [27.94], [36.19], [32.88],
  [2.6B GPTQ], [29.50], [4.06], [11.88], [17.50],
)
#caption[Table 2][Share of presentations stopping after two passes under each checkpoint’s own BF16 cutoffs, in percent. Each column averages four answer-text orders on each of 400 questions, so a column covers 1,600 presentations and the independent observations are the 400 questions.]

== What the average conceals

For ABCD the increase was 22.25 percentage points (95% interval 17.88 to 26.81). Across the other three orders the mean change was −9.54 points (−12.75 to −6.17). Subtracting the latter from the former gives +31.79 points (28.04 to 35.54). All three intervals cleared zero in the registered directions.

With equal weight on each label order, the overall change was just −1.59 points. The full set of changes appears in Figure 2. BCDA moved in the same direction as ABCD (+18.31 points), while CDAB and DABC fell by 21.44 and 25.50 points. Grouping all nonalphabetical orders together hides this split.

== Does it depend on the selected cutoffs?

We repeated the contrast under the other four eligible BF16 cutoff pairs on 1.4B. All five pairs gave opposite signed point estimates for A and R. Four passed all three interval checks, and the interactions ranged from 19.27 to 34.75 points. At the remaining pair the pooled interval crossed zero.

== Gate scores for the opening example

We selected this illustration after inspection. For SciQ item #raw("train-10206"), we kept the answer texts in place and changed only the letters. With ABCD, the two-pass score crossed the cutoff of 0.00085449 after rounding. With DABC, it crossed in the opposite direction.

#data((1fr, auto, auto, auto, auto),
  [Label order], [BF16 score], [INT4 score], [Passes, BF16 → INT4], [Choice],
  [ABCD], [0.000278], [0.003372], [3 → 2], [C → C],
  [DABC], [0.014526], [0.000052], [2 → 3], [B → B],
)
#note[Both C under ABCD and B under DABC refer to the third answer. The #source2("results/v2/test-02/24-bf16/holdout-traces.jsonl")[BF16] and #source2("results/v2/test-02/24-rtn/holdout-traces.jsonl")[plain INT4] traces record the scores at pass two. This example illustrates a possible switch. The registered estimate uses all 400 questions.]

#pagebreak()

#block(breakable: false)[
  #small[*Change in two-pass exits* #h(8pt) #swatch(rust) decrease #h(8pt) #swatch(teal) increase #h(1fr) Point estimate and paired 95% interval]
  #v(4pt)
  #cipanel([Ouro-1.4B · change in two-pass exits, INT4 minus BF16], rows-14)
  #v(8pt)
  #cipanel([Ouro-2.6B · change in two-pass exits, INT4 minus BF16], rows-48)
  #v(4pt)
  #caption[Figure 2][Change in two-pass exits, INT4 minus BF16 at unchanged cutoffs, in percentage points. Intervals use 10,000 paired resamples of whole questions. The dashed line marks no change. Pooled averages the three rotated label orders. Each panel covers the same 400 questions with four answer-text orders averaged per label order.]
]

#pagebreak()

= D. Comparing models and compression methods

All comparisons in this section are secondary and descriptive.

*Ouro-2.6B showed no reversal.* Plain INT4 raised two-pass exits by 20.56 points under ABCD (17.56 to 23.63) and by 7.98 points on average across the other three orders (5.46 to 10.54). The interaction was +12.58 points (9.46 to 15.73) with both components positive, and both changes remained positive for all six eligible BF16 cutoff pairs. The paired difference between the checkpoints was +19.21 points (14.31 to 24.06) in favor of a larger interaction on 1.4B. The checkpoints use distinct cutoffs, and the selected 2.6B source gate can stop only after two or four passes, so these data cannot isolate the effect of parameter count.

*Comparing compression methods.* On 1.4B the interaction was +1.60 points (−1.40 to 4.67) for clipped INT4 and −8.60 points (−11.79 to −5.42) for GPTQ. On 2.6B it was +23.52 points (20.60 to 26.38) and +18.65 points (15.21 to 22.10). Both of these methods reduced two-pass exits under ABCD and under the average for the other three orders at both sizes, so a large interaction can coexist with changes in the same direction. Table 3 lists paired differences between interactions.

#data((1fr, 1fr, auto, auto),
  [First interaction], [Second interaction], [Difference], [95% interval],
  [1.4B plain], [1.4B clipped], [30.19], [\[27.15, 33.10\]],
  [1.4B plain], [1.4B GPTQ], [40.40], [\[36.73, 43.96\]],
  [1.4B plain], [2.6B plain], [19.21], [\[14.31, 24.06\]],
  [1.4B clipped], [1.4B GPTQ], [10.21], [\[7.65, 12.83\]],
  [1.4B clipped], [2.6B clipped], [−21.92], [\[−26.19, −17.62\]],
  [1.4B GPTQ], [2.6B GPTQ], [−27.25], [\[−31.92, −22.52\]],
  [2.6B plain], [2.6B clipped], [−10.94], [\[−14.37, −7.40\]],
  [2.6B plain], [2.6B GPTQ], [−6.06], [\[−9.96, −2.19\]],
  [2.6B clipped], [2.6B GPTQ], [4.88], [\[1.25, 8.52\]],
)
#caption[Table 3][Paired differences between interaction estimates, in percentage points. Each row subtracts the second interaction from the first within question before resampling. The checkpoint comparison uses each model's own source cutoffs.]

== Measuring inference time

On one RTX 3070, we kept one checkpoint and weight setting resident at a time. Each request used a single prompt, eager attention and no key–value cache. Synchronized timing covered tokenization through decoding, including each gate check and the output projection at the chosen exit. Only untimed traces projected at every pass. We excluded setup, warmup, diagnostic traces and logging.

We interleaved policies within ten-question length blocks, reversed their order on alternate questions and rotated the order of weight settings across three repeats. We report the mean of per-question median times. For time ratios we resampled whole blocks 10,000 times. Cross-precision times come from separate sessions and are descriptive.

#pagebreak()

= E. Accuracy and changed answers

We scored the original presentation of each of the 900 questions. With plain INT4 on 1.4B, the unchanged gate cutoffs produced 365 changes in exit depth and 121 changes in answer relative to BF16. A different answer can still be wrong.

#data((1fr, auto, auto, auto, auto, auto),
  [INT4 setting], [New depth], [New answer], [Full], [Gate], [Refit],
  [1.4B plain], [365], [121], [766], [762], [761],
  [1.4B clipped], [427], [102], [789], [764], [755],
  [1.4B GPTQ], [325], [81], [787], [787], [787],
  [2.6B plain], [246], [41], [834], [834], [834],
  [2.6B clipped], [149], [35], [829], [831], [823],
  [2.6B GPTQ], [309], [44], [831], [830], [829],
)
#caption[Table 4][New depth and new answer compare INT4 with BF16 under identical cutoffs. Full gives correct answers out of 900 at four passes. Gate and Refit give correct answers under the transferred and refitted cutoffs.]

#data((1fr, auto, auto, auto, auto, auto, auto),
  [Model and weights], [Policy], [Correct], [Accuracy], [ms], [Passes], [Harm / benefit],
  [1.4B BF16], [Full], [811], [90.11%], [73.81], [4.00], [0 / 0],
  [1.4B BF16], [Gate], [802], [89.11%], [49.73], [2.59], [19 / 10],
  [1.4B plain INT4], [Full], [766], [85.11%], [74.00], [4.00], [0 / 0],
  [1.4B plain INT4], [Gate], [762], [84.67%], [44.77], [2.29], [36 / 32],
  [1.4B clipped INT4], [Full], [789], [87.67%], [74.20], [4.00], [0 / 0],
  [1.4B clipped INT4], [Gate], [764], [84.89%], [56.91], [2.98], [43 / 18],
  [1.4B GPTQ], [Full], [787], [87.44%], [73.76], [4.00], [0 / 0],
  [1.4B GPTQ], [Gate], [787], [87.44%], [54.24], [2.84], [22 / 22],
  [2.6B BF16], [Full], [838], [93.11%], [143.57], [4.00], [0 / 0],
  [2.6B BF16], [Gate], [839], [93.22%], [104.14], [2.85], [3 / 4],
  [2.6B plain INT4], [Full], [834], [92.67%], [144.10], [4.00], [0 / 0],
  [2.6B plain INT4], [Gate], [834], [92.67%], [90.59], [2.45], [12 / 12],
  [2.6B clipped INT4], [Full], [829], [92.11%], [144.18], [4.00], [0 / 0],
  [2.6B clipped INT4], [Gate], [831], [92.33%], [107.62], [2.94], [2 / 4],
  [2.6B GPTQ], [Full], [831], [92.33%], [143.83], [4.00], [0 / 0],
  [2.6B GPTQ], [Gate], [830], [92.22%], [125.72], [3.46], [1 / 0],
)
#caption[Table 5][Full uses four passes. Gate uses the BF16 thresholds at each size. Harm counts correct full-depth answers lost to stopping, benefit counts errors corrected, both at the same precision. Accuracy regret equals (harm − benefit) / 900. Times average the median of three requests per question.]

At four passes, plain rounding on 1.4B cost 45 correct answers (5.00 points). Early stopping cost four more (0.44 points) as 36 correct answers became errors and 32 errors became correct. On 1.4B GPTQ, 22 losses and 22 gains canceled exactly.

#pagebreak()

= F. Accuracy costs and matched latency

#data((1fr, auto, auto, auto, auto),
  [Model and weights], [Loss in points], [95% interval], [Wins / losses], [McNemar p],
  [1.4B plain INT4], [5.00], [\[3.00, 7.00\]], [66 / 21], [0.00000141],
  [1.4B clipped INT4], [2.44], [\[0.78, 4.11\]], [41 / 19], [0.00622],
  [1.4B GPTQ], [2.67], [\[1.00, 4.33\]], [43 / 19], [0.00316],
  [2.6B plain INT4], [0.44], [\[−0.67, 1.56\]], [16 / 12], [0.572],
  [2.6B clipped INT4], [1.00], [\[−0.22, 2.22\]], [19 / 10], [0.136],
  [2.6B GPTQ], [0.78], [\[−0.56, 2.22\]], [24 / 17], [0.349],
)
#caption[Table 6][BF16 accuracy minus INT4 accuracy at four passes, in percentage points. Paired bootstrap intervals and exact two-sided McNemar tests use the same 900 questions. Wins and losses refer to BF16.]

A latency match requires the entire 95% interval for the time ratio to lie between 0.95 and 1.05. We divide the first policy’s time by the second’s. We treated two percentage points as the practical accuracy margin. With fewer than 20 correctness switches, we used the wider endpoint on each side from the paired bootstrap and conservative exact bounds. All comparisons here are secondary, without adjustment for multiple testing.

*Refitting.* Five refits matched transfer latency. Their accuracy changes ranged from −1.00 to 0.00 points. Three intervals excluded gains or losses of two points. On 2.6B GPTQ, refitting changed 196 depths but just three answers. The 2.6B clipped refit missed the time criterion.

#data((1fr, auto, auto, auto, auto),
  [INT4 setting], [Wins / losses], [Gain (95% CI)], [Time ratio (95% CI)], [Match],
  [1.4B plain INT4], [1 / 2], [−0.11 \[−0.90, 0.71\]], [0.9926 \[0.9888, 0.9960\]], [Yes],
  [1.4B clipped INT4], [2 / 11], [−1.00 \[−2.33, 0.90\]], [0.9690 \[0.9631, 0.9749\]], [Yes],
  [1.4B GPTQ], [0 / 0], [0.00 \[−0.49, 0.49\]], [0.9923 \[0.9889, 0.9954\]], [Yes],
  [2.6B plain INT4], [9 / 9], [0.00 \[−2.03, 2.03\]], [1.0064 \[0.9918, 1.0214\]], [Yes],
  [2.6B clipped INT4], [9 / 17], [−0.89 \[−2.00, 0.22\]], [0.9632 \[0.9476, 0.9796\]], [No],
  [2.6B GPTQ], [1 / 2], [−0.11 \[−0.90, 0.71\]], [1.0056 \[0.9946, 1.0166\]], [Yes],
)
#caption[Table 7][Refit minus transferred gate on the 900 canonical questions. Gain is in percentage points and the time ratio is refit divided by transfer. A match requires the whole 95% ratio interval inside 0.95 to 1.05. Exact McNemar values and separate sparse bounds are in the #source2("results/v2/report.json")[machine-readable report].]

*Fixed controls.* We chose the most accurate fixed depth within 3% of transfer time on ARC validation, or the closest time if none qualified. A second control mixed neighboring depths in a proportion chosen to match that time. We assigned depths before testing, independently of question content.

Only #source2("V2_TABLES.md")[six of 28 comparisons] matched latency. One had a positive lower bound. The transferred 2.6B clipped gate beat three passes by 13 answers (831 vs. 818), or 1.44 points (0.22 to 2.67). It took 107.62 vs. 109.25 ms, a ratio of 0.985 (0.965 to 1.005). The comparison with the mix missed the time criterion. This isolated result warrants replication. No matched comparison established a gain above two points.

#pagebreak()

= G. Interpretation and limits

The reversal concerns the decision to spend another pass. A deployment check based on mean depth or accuracy alone would miss which questions received that extra computation. For a multiple-choice workload, compare the same questions under several label orders and retain each exit depth alongside the answer. The resulting pairs distinguish a changed stopping decision from a changed prediction.

The sign reversal held for plain rounding on one checkpoint. We tested four cyclic orders in a single template. We cannot identify a mechanism or separate model size from the choice of thresholds. The 400 rotation questions belong to the 900-question accuracy sample, so the two analyses share observations. All intervals condition on the frozen policies. In 759 of the #source2("V2_FREEZE.md")[2,000 ARC validation resamples], none of the proposed 2.6B GPTQ refits qualified. Another calibration sample could yield different policies.

Timing covers a single constrained token. In our earlier #source("CONFIRMATION_RESULTS.md")[GSM8K generation study] #cite(12), only three questions switched correctness between transfer and refitting. Neither study establishes a benefit for long answers, batched serving or energy consumption.

= H. Reproducibility and provenance

The first study is pinned at #link(archive + "/tree/" + rev)[#raw("d987296")] and this experiment at #link(archive + "/tree/" + rev2)[#raw("24898de")], with policies, assignments and schedules frozen at #link(archive + "/tree/" + revfreeze)[#raw("0aaa009")] before any new SciQ inference. The archive contains the replay instructions, environment lock, split manifests, prompt templates, hashes, weight digests and timing records. We used seed 23123, Python 3.12.14, PyTorch 2.11.0 with CUDA 12.8 and Transformers 4.54.1. The #link("https://huggingface.co/ByteDance/Ouro-1.4B/tree/574fa66cb8bf5abdc979642d01cf2b79b16bfab1")[Ouro-1.4B] and #link("https://huggingface.co/ByteDance/Ouro-2.6B/tree/1ed04250da1a9936042725d302e81c8fa2ab5abd")[Ouro-2.6B] checkpoints, tokenizers and code are pinned at revisions #raw("574fa66c") and #raw("1ed04250") respectively. SciQ is used under #link("https://creativecommons.org/licenses/by-nc/3.0/")[CC BY-NC 3.0] for noncommercial research.

The #source2("V2_PREFLIGHT.md")[reference checks] found zero maximum absolute logit difference across 858 comparisons and 16 additional forced exits (tolerance 0.001). During evaluation, all 102,600 timed responses matched their diagnostic traces on depth, constrained choice and unrestricted top token. An independent calculation reproduced the results for 38 policies and 76 paired comparisons.

We recorded 26,870 GPU wall seconds (7.46 hours) for calibration and collection, including a launch stopped during loading. A waiting shell later exited while the GPU service completed normally. The #source2("V2_AUDIT.md")[audit record] documents both interruptions, the 55,200 full-depth traces and the CPU verification commands. Setup took 672 seconds across 24 sessions, including 24.6 seconds for loading and 578.9 for calibration and conversion. Warmups took 11.5 seconds. We used eager execution without a separate compilation stage.

#note[*Study records.* The #source("arc2_protocol.md")[ARC] and #source("transfer_protocol.md")[SciQ] protocols cover the original study. The #source2("v2_protocol.md")[follow-up protocol], #source2("V2_REGISTRATION.md")[execution register] and #source2("results/v2/report.json")[scored report] document the new study. The 32.97-point contrast was exploratory.]

#note[*Writing and review.* AI tools assisted with drafting, editing and checking this manuscript against the archived records. The model-based review was internal. The reported policies and thresholds were fixed before the respective test runs.]

#pagebreak()

= I. What motivated the follow-up?

== What we knew before the new test

In V1 we used calibrated clipping on Ouro-1.4B. We specified both tests below before examining their respective test results. On #source("ARC2_RESULTS.md")[3,000 ARC questions], refitting the cutoffs gained two correct answers at matched latency (+0.07 points, 95% interval −0.27 to 0.43). On #source("TRANSFER_RESULTS.md")[900 questions from SciQ’s official test split], the change in two-pass exits was −40.0 points (−43.2 to −36.9). Always taking three passes gave the same 900 answers as the transferred gate. On that particular sample a simple fixed rule could reproduce every choice.

In a separate exploratory analysis, we inspected 300 SciQ validation questions with plain rounding. The ABCD change exceeded the mean change for the other three orders by 32.97 points (28.53 to 37.42). We identified this comparison after inspecting the results. We then #source2("v2_protocol.md")[registered it] for the new test. Its estimate of 31.79 points (28.04 to 35.54) comes from the 400 questions drawn from the training split for V2. No question from those two V1 samples entered V2.

== Related work

LoopQ #cite(5) and LoopQuant #cite(8) address shifts in activations across passes. Kolawole et al. #cite(6) examine when rounding errors accumulate, and Li #cite(7) studies how much of a recurrent trajectory to use in calibration. Other work compares learned gates with alternative stopping rules #cite(10)#cite(11). Findings on multiple-choice bias #cite(9) motivated us to vary the letters independently of the answer positions and examine when the model stops.

= J. Which comparisons matched response time?

The two models each supplied one 16-bit rule and three four-bit settings with two rules each (transfer and refit). Comparing those 14 policies with two controls gave 28 comparisons. The six below met the time criterion. *Fixed* uses the same number of passes each time. *Mix* assigns one of two adjacent depths in advance.

#data((1.25fr, auto, auto),
 [Comparison], [Gain, points (95% CI)], [Time ratio (95% CI)],
 [1.4B clipped · Gate − Fixed], [0.00 [−0.71, 0.71]], [1.0027 [0.9989, 1.0062]],
 [1.4B clipped · Gate − Mix], [−0.89 [−2.03, 0.71]], [0.9588 [0.9524, 0.9652]],
 [1.4B clipped · Refit − Fixed], [−1.00 [−2.47, 1.08]], [0.9716 [0.9644, 0.9788]],
 [1.4B GPTQ · Gate − Fixed], [0.44 [−1.08, 1.73]], [0.9612 [0.9528, 0.9695]],
 [2.6B clipped · Gate − Fixed], [1.44 [0.22, 2.67]], [0.9851 [0.9652, 1.0049]],
 [2.6B clipped · Refit − Mix], [0.89 [−1.41, 2.62]], [1.0025 [0.9886, 1.0165]],
)
#caption[Table 8][Gain is the first policy’s accuracy minus the second’s in percentage points. The time ratio divides the first policy’s time by the second’s. Gate uses transferred cutoffs. The 95% intervals have no multiple-testing adjustment. The #source2("V2_TABLES.md")[complete results] include the 22 comparisons that missed the timing requirement.]

#pagebreak()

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
#bib(13, "E. Frantar et al.", 2022, [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers], "2210.17323")
