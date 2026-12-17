# Speaker notes: Counting the bonds a phage holds, from how it moves

These notes go with `presentation/index.html` (18 slides; arrow keys or space, `#n` jumps to slide n, `?all` shows one long page). For each slide: what to say (about 30–60 seconds), the numbers to have ready, and answers to likely questions. The first three sections are background to read before presenting.

---

## Before you present

### The story in five sentences

1. Phages hold onto a membrane with 1–6 bonds (up to 18 in two conditions), and every bond adds the same drag, so the step size tells you the bond count.
2. A hidden chain model reads the counts off the motion and fits the rates; our first engine, **Scout**, does exactly that and gets 55.8% of counts exactly right.
3. **Exodia** adds five pieces, each fixing one thing we measured in the real data.
4. On bond counts, both engines sit close to what the data allows: Exodia gets 56.7%, and on simulated movies it reaches 99.9% of what a decoder that knows the true rates gets.
5. The pieces pay off in the **rates**: errors drop from about 10% (Scout) to about 2.6% (Exodia), averaged over the four parameters.

### Names

- **Scout** is the deck's name for the `src/` engine (the first engine: EM fitting, then an L-BFGS polish, with a mobility for every track). The code still says `src/`; if someone asks about the repository, it's the same thing.
- **Exodia** is the `pipeline/` engine. The submitted version is **Exodia-Max**: Exodia plus finer quadrature, a calibrated decode, a better regime classifier and the per-condition cut-or-not check.
- The name comes from Exodia the Forbidden One, the Yu-Gi-Oh card that wins once all five of its pieces are in play. Use the reference once, on slide 6, and don't repeat it.

### Why Exodia barely improves the bond score (prepare this one; it will come up)

The bond score is limited by the data, not by the model:

- **Counts change faster than the data can resolve them.** A bond count lasts a median of 7–27 frames, depending on the movie. Telling 3 bonds from 4 nine times out of ten needs about 94 frames of steps; 4 from 5 needs about 150, and 5 from 6 about 220. Most stretches are over before the evidence is in.
- **Both engines are close to the ceiling.** On 9 simulated movies, where the best possible answer can be computed, Exodia reaches 99.86% of a decoder that knows the true rates. It also reaches 89.1% of one that knows every particle's own rates and mobility, information no method can recover from the data.
- **Only three of the five pieces touch the counts at all.** Pieces 3 (short tracks) and 4 (cutting) only change the rates.
- **The engines disagree a lot, but only on close calls.** Between Scout's final guess and Exodia, 13.8% of positions in the demo movie change. 11,028 become right and 9,760 become wrong: those positions sit between two neighbouring counts, and each engine gets roughly half of them right.
- **Where Exodia does pay off: the rates.**

  | Mean error on the 3 movies with known rates | Scout | Exodia | Exodia, neutral prior |
  |---|---:|---:|---:|
  | binding rate `kon` | 6.8% | **1.1%** | 1.1% |
  | release rate `koff` | 20.5% | **2.7%** | 15.1% |
  | cutting rate `kdig` | 8.8% | **1.4%** | 5.7% |
  | anchor diffusion `D_anchor` | **4.7%** | 5.2% | 5.2% |
  | mean of the four | ~10% | **2.6%** | ~7% |

  (Errors are mean |log10 error| converted to percent; source: `HANDOVER.md`, engine comparison.)

**Honest caveat:** the release/cutting split uses a per-phage prior whose width (sd 0.12) was chosen with these three movies in view. With a neutral prior (width estimated from the 75 `data/` movies) Exodia's release error is 15% and cutting 5.7%: still better than Scout, but not by as much. The binding-rate gain doesn't depend on the prior.

**If you get one sentence:** "The bond counts are limited by how fast they change compared with how much a phage moves; both engines are near that limit, and the five pieces mainly fix the rates, where errors fell four-fold."

### The five pieces of Exodia and why each one is there

Every piece starts from something we measured in the real data.

| # | Piece | What we saw in the data | What Exodia does | What it changed |
|---|---|---|---|---|
| 1 | **Bonds change between frames** | On the ~59,000 one-frame steps where the true count changed by one, the step size sits halfway between the two counts' mobilities: 0.505 ± 0.013 of the way through the frame, the common transition types all agreeing. | Scores each step with the mobility averaged over both ends of the frame (a trapezoid/Van Loan emission), instead of assuming the change happened at the start or end. | Bonds +0.04 points. Small, but it removes a systematic error and costs nothing. |
| 2 | **No two phages are alike** | At a fixed bond count, track-to-track spread of step size is wider than noise explains: about 13% extra (σ of ln D ≈ 0.135). | Gives every particle its own mobility *and* its own binding and release rates, integrated out per track (Scout already had per-track mobility). | Bonds **+0.55 points**, the largest single gain; it also removed a ±20% survivorship bias in the rates. |
| 3 | **The tracker hides short tracks** | Across all 156 movies: zero tracks shorter than 5 positions, 838 of length exactly 5. The tracker drops short tracks, and those are the phages that let go fastest. | Fits the rates conditional on a track having at least 5 positions (left-truncation correction). | Loss-rate error **2.6% → 1.0%**. No effect on bond counts. |
| 4 | **Cutting uses up the binding sites** | The tailspikes cut the LPS they bind, and each cut removes a binding site. Cutting and release end a bond the same way, so the only trace of cutting is binding that slows over the hour as sites run out. The old two-step approach (fit, then estimate cutting separately) got the release/cutting split badly wrong. | Models the decline inside the likelihood, splits loss into release and cutting with a per-phage prior, and (Exodia-Max) checks each condition's five movies against each other. | On X6BIQ3, release and cutting went from a factor of 2 off to within 7% and 1%. All 5 mutant (C12) movies called "no cutting", and none of the other 70. |
| 5 | **Decide the way the score counts** | The score rewards exact hits and penalises distance (MAE); the most likely count is not always the best answer under that score. Per-track mobility makes the per-track integral sharp. | Adaptive quadrature: centres the grid of per-track mobilities and rates on each track's own evidence. Bayes decode: for every position, picks the count minimising expected \|k − k̂\| minus the chance of an exact hit. | Bonds +0.18 (quadrature; +0.40 on BWPU3Z, the movie with long tracks) and +0.11 (decode), +0.29 together. |

Together on bonds: +0.88 points (55.8% → 56.7%). On rates: mean error ~10% → 2.6%.

---

## Slide by slide

### 1. Title: the raw movie

**Say:** "Each dot is a bacteriophage, a virus that infects bacteria, sitting on a lipid membrane, filmed for an hour. It holds on with a few bonds to sugar molecules in the membrane, up to six in this movie and up to 18 in others. The camera only gives us where it is. The whole task is to say how many bonds it holds, from how it moves."

**Have ready:** movie 8PXAOX, phage 9NA, condition C09, 100 µm field, 1 frame per second; the slide shows 30 of the 60 minutes.

**Q: What are the bonds, physically?** Tailspike proteins on the phage bind to LPS (lipopolysaccharide) molecules embedded in the membrane. Each bound LPS is an anchor that diffuses in the membrane and drags the phage along.

**Q: Is this real data or simulated?** It's the challenge data. The organisers generated it with their own simulator (we don't know its internals); it looks and behaves like real tracking data, including tracker artefacts (see slide 9).

### 2. The same movie coloured by the truth

**Say:** "Here is the same movie coloured by the true bond count. We got this truth for only three of the 156 movies. Everywhere else the colours have to come from the motion. Notice that the dark dots, with many bonds, barely move."

**Have ready:** colours run green (1 bond) to purple (6). Answers come with 6 movies in total: 3 with true bond counts, 3 with true rates.

**Q: Why these colours?** An ordered green → teal → blue → purple ramp, light to dark, readable with colour-vision deficiency. Lighter means fewer bonds and faster motion.

### 3. More bonds, shorter steps

**Say:** "These are real 25-second stretches from that movie, each at a constant bond count, all drawn at the same scale. Click through: with one bond the phage wanders; with six it barely moves. Every bond ties the phage to one more anchor in the membrane, and every anchor adds drag."

**Have ready:** typical step at 1 bond ≈ 1.35 µm per second, shrinking with every bond (the note under the figure gives the value for each count). Each stretch is the median one among all gap-free 25-step stretches at that count.

**Q: Are these cherry-picked?** No: for each count we take every gap-free stretch of at least 25 steps and show the one with the median step size.

### 4. The drag law

**Say:** "Each bond adds the same drag, so one over D grows by a fixed amount per bond. The dots are measured from the true counts, the line is the law. The first extra bond nearly halves the speed; the sixth slows it by only about a sixth. So high counts look alike, and that's what limits the whole problem. Two of the 15 conditions allow up to 18 bonds, where it gets even harder."

**Have ready:** 1/D(k) = 1/D_body + k/D_anchor. D_body ≈ 2.13 µm²/s (9NA), 3.09 (P22). Ratios for 8PXAOX: ÷1.80, ÷1.42, ÷1.32, ÷1.23, ÷1.19. Measured vs law agree within about 2.5% at every count, in all three movies (use the movie buttons).

**Q: What exactly is D_anchor?** The diffusion coefficient of one bound LPS anchor in the membrane (µm²/s), the fourth parameter we report. Each anchor adds friction kT/D_anchor (Einstein relation), so a smaller D_anchor means each extra bond slows the phage more. On the slides it's called "anchor diffusion"; it is not a drag, it's the inverse of one.

**Q: Where does the law come from?** Friction adds in series: the phage body diffuses with D_body, and each anchor adds friction 1/D_anchor. It's the standard model for a particle tethered to several membrane anchors.

**Q: How is D measured from steps?** Mean squared displacement per frame minus the localisation-noise term, divided by 4Δt: (⟨r²⟩ − 4σ²)/(4Δt).

### 5. The task

**Say:** "156 movies, an hour each. For every position of every track, say how many bonds the phage holds; that's 56 million answers. For every movie, give the binding, release and cutting rates and how fast a single anchor diffuses (D_anchor). Both answers are graded: the counts by the share exactly right, the rates by how far each is from its true value. Only six movies come with answers. 75 come with their experimental condition, and 75 test movies come with nothing."

**Have ready:** 15 conditions (phage 9NA or P22; 6 or 18 binding sites; LPS amount; concentration; frame time 1 s, except 0.2 s in C10 and 5 s in C11), 5 `data/` movies each. 80,681 tracks. Scoring: bonds by share exactly right and mean absolute error; rates by mean |log10 error|.

**Q: How many positions per movie?** About 375,000 on average (56.2 M over 150 movies).

### 6. A hidden chain of bond counts

**Say:** "The model: the bond count is a hidden state that jumps up and down at unknown rates. A new bond forms faster when many sites are free, and one breaks faster when many are held. Every step the camera records is evidence for the current count, through the drag law. We fit the rates, then read off the counts. Our first engine, Scout, is exactly this model with a mobility of its own for every track: 55.8% exactly right. Exodia adds five pieces, named after the card that wins once all five of its parts are in play."

**Have ready:** continuous-time hidden Markov model over k = 1..N. Gain rate kon·(N − k), loss rate kloss·k, where kloss = koff + kdig. Leaving the membrane = losing the last bond. Fitting: Scout uses EM then an L-BFGS polish; Exodia maximises the likelihood with per-particle effects integrated out by quadrature.

**Q: Why not a neural network?** We tried five neural decoders on top (56.18–56.35%); none beat the physics model. With the right physics the posterior is already calibrated, and there's little left to learn. Also, only three labelled movies exist.

**Q: Why continuous time?** Tracks have gaps (blinking), and C10/C11 have different frame times. A continuous-time chain handles any time step exactly.

### 7. Piece 1: bonds change between frames

**Say:** "A bond can form or break at any moment, including between two frames. We checked on the true data: on 59,000 steps where the count changed by one, the phage moved as if the change happened halfway through the frame, for every kind of change. So Exodia scores each step with the mobility averaged over both ends."

**Have ready:** pooled 0.505 ± 0.013; documented 0.5004 ± 0.0123 over 60,005 transitions (slightly different filtering). Gain +0.04 points. The common transition types all sit at about 0.5; the rare 5→6 and 6→5 rows are noisy (0.76 ± 0.12 and 0.43 ± 0.13).

**Q: +0.04 is nothing. Why keep it?** It fixes a systematic bias rather than adding a parameter, it's exact under the model, and it makes the per-track effects in piece 2 estimate cleanly. It's the smallest piece; say so.

### 8. Piece 2: no two phages are alike

**Say:** "At the same bond count, some phages step consistently larger or smaller than others, by more than noise explains. The blue histogram is real; the dashed line is what identical phages would give. The extra spread is about 13%. Scout already gave each track its own mobility; Exodia also gives each particle its own binding and release rates. That's the largest gain, +0.55 points."

**Have ready:** 4,672 track stretches with ≥ 30 steps at one count; observed sd 0.169 vs noise-only 0.103 in ln(mean squared step), so the between-phage sd is 0.134 (documented σ ln D ≈ 0.135). Per-particle rates also removed a ±20% survivorship bias in kon and kloss.

**Q: Why would phages differ?** Different tailspike conformations, local membrane properties, slight differences in particle size or how the anchors are attached. The data says they do; the model doesn't need to know why.

**Q: Isn't this overfitting, with a parameter per track?** No: the per-track values aren't fitted. They're integrated out with a population distribution whose width is fitted (a hierarchical model), so a short track stays close to the population.

### 9. Piece 3: the tracker hides short tracks

**Say:** "In all 156 movies, not one track is shorter than five positions, and 838 are exactly five. The tracker drops short tracks. [Click] Carrying the trend on, roughly 3,700 tracks are missing, and they belong to phages that let go quickly. Ignore that, and you think bonds last longer than they do. Exodia fits only what the tracker kept: loss-rate error went from 2.6% to 1.0%."

**Have ready:** the dashed bars are an estimate (log-linear trend of lengths 5–20 carried on to 1–4). The model doesn't use that estimate: it conditions each track's likelihood on length ≥ 5. Rates only; bond counts unchanged.

**Q: How do you know it's the tracker and not physics?** A physical length distribution would be smooth down to 1; a hard zero below 5 in every one of 156 movies, with the maximum at exactly 5, is a filter.

### 10. Piece 4: cutting uses up the binding sites

**Say:** "The tailspikes also cut the LPS they grip, and every cut removes a binding site. The only trace of cutting is that binding slows during the movie as sites run out, so Exodia models that decline inside the fit. It's never told which movies come from the mutant that cannot cut. On its own it finds no cutting in four of the five mutant movies, and wrongly in two others. [Click] The submitted version compares each condition's five movies and corrects the calls that disagree: all five mutant movies at zero, none of the others."

**Have ready:** C12 = the non-cutting mutant (9NA). Exodia-Max's check: majority vote within the condition plus a combined (Stouffer) z-score of the depletion signal. It changed 3 `data/` movies (88MJZE set to no cutting; H96AER and ZXGGYM set to cutting) and 3 test movies. On X6BIQ3, release went from a factor of 2.0 off to 6.6%, cutting from 1.96× to 1.4%.

**Q: Isn't the consistency check using labels?** It uses only the condition grouping, which is given for `data/` movies. For test movies the condition comes from our own classifier. It never uses the true rates.

**Q: Why is cutting so hard to see?** Cutting and release both end a bond the same way, and the phage looks the same afterwards. The only difference is the site lost to cutting, visible only as slower binding over the hour.

### 11. Piece 5: decide the way the score counts

**Say:** "For every position Exodia has a probability for each count; that's the shading. The black line is the truth, the orange line Exodia's choice. Rather than the single most likely count, it picks the count with the smallest expected error under the challenge's score. It also zooms its grid over each track's own mobility and rates onto where that track's evidence lies. Together: +0.29 points."

**Have ready:** decode minimises E|k − k̂| − λ·P(k = k̂), which balances the two bond metrics. Quadrature +0.18 (+0.40 on BWPU3Z, which has the longest tracks), decode +0.11. This track: 205 positions, 60% chosen right. The orange line lags the truth at changes because the evidence arrives after the change.

**Q: Is the Bayes decode gaming the metric?** It's the textbook answer to "which guess scores best given these probabilities". Scoring by the most likely count would be the arbitrary choice.

### 12. Watching it learn

**Say:** "Left, the truth. Right, what the model believes. We start from rates read off the step sizes: 27% right. Each round of fitting improves the rates and the counts: 30%, 33%, 37%, 45% after 12 rounds, 49% after 40, 51% after the final polish. Exodia gets 52% on this movie, the hardest of the three. Now switch the rings to 'changes from the step before' and click Exodia: about one position in seven changes, but nearly as many become wrong as right. Those are close calls between neighbouring counts. The gap between the engines is real but small because both are near the limit."

**Have ready (movie 8PXAOX, 30 minutes shown, 180,810 positions):**

| step | right (whole movie) | changed vs step before | became right | became wrong |
|---|---:|---:|---:|---:|
| start | 27.4% | | | |
| round 1 | 30.5% | 16.1% | 8,771 | 3,162 |
| round 2 | 33.2% | 9.8% | 6,748 | 1,767 |
| round 4 | 37.3% | 13.6% | 10,684 | 2,726 |
| round 12 | 44.6% | 22.4% | 20,274 | 6,756 |
| round 40 | 49.3% | 20.5% | 18,572 | 9,937 |
| Scout, final | 50.7% | 16.5% | 13,956 | 11,198 |
| Exodia | 51.6% | 13.8% | 11,028 | 9,760 |

**Q: Why is this movie lower than 56.7%?** 8PXAOX has the shortest runs (median 7 frames at one count, vs 27 and 11 in the other two), so less evidence per run. The other movies: BWPU3Z 58.3% (Scout) → 59.6% (Exodia); 9HV39E 58.0% → 58.4%.

**Q: Does the model see the truth while learning?** No. The truth only colours the left panel and scores the right one.

### 13. Close to what the data allows

**Say:** "Here's the ladder. Always guessing the most common count: 30%. A speed estimate over a rolling window: 45%. A basic chain model even handed the true rates: 50%. Scout: 55.8%. Exodia: 56.7%, and 97% within one. Why not higher? A count lasts a median of 7–27 frames, but telling 3 from 4 reliably takes about 94. On simulated movies, where the best possible answer is computable, Exodia gets 99.9% of it. [Click] And the misses almost always land on a neighbouring count."

**Have ready:** frames needed to tell k from k+1 nine times out of ten: 20, 50, 94, 151, 221. Within one: 97.2%; MAE 0.46. Confusion matrix diagonal 71/59/57/58/54/35% for true 1..6. The basic chain model handed the true rates beats nothing fancy: it lacks per-track mobility, which is why Scout, with fitted rates, beats it.

**Q: So the ceiling is ~57%?** For any method using only the motion, roughly yes: our synthetic test says even knowing each particle's own rates and mobility would add only about 3–4 points (Exodia is at 89.1% of that per-particle bound), and that information isn't recoverable.

### 14. A small gain on the counts, a four-fold gain on the rates

**Say:** "This answers the obvious question: why build Exodia if the bond score moves by under a point, from 55.8% to 56.7%? Because the challenge grades the rates too, and that is where the five pieces pay off. On the left, the bond gains per piece: only three pieces touch the counts at all, and the counts are already near the limit. On the right, the rates. Grey is Scout, blue is Exodia: the binding-rate error drops from 7% to 1%, release from 20% to 3%, cutting from 9% to 1.4%. The bottom row is the mean of the four: from 10% to 2.6%, a four-fold drop. The rates are the biology: how fast phages bind, let go and cut."

**Have ready:** see the table in "Why Exodia barely improves". Each row is labelled with its before → after error; the bottom row is the mean of the four (10.0% → 2.6%; 6.6% with a neutral prior). The rates are scored by mean |log10 error| per parameter, so these percentages are the challenge's own measure converted to percent. The hollow circles are Exodia with a neutral prior (release 15%, cutting 5.7%). Anchor diffusion is about 5% off in both engines, because it comes straight from step sizes and both engines measure it the same way.

**Q: Isn't the release/cutting improvement just the tuned prior?** Partly; say so. With a neutral prior Exodia still beats Scout (15% vs 20%, 5.7% vs 8.8%), and the binding-rate improvement (7% → 1%) doesn't involve the prior at all: it comes from the truncation correction and per-particle rates.

### 15. The rates per movie

**Say:** "Per movie, every rate is within about 6% of the truth. Rates average over hundreds of tracks, so they're far easier than single counts. The one caveat, again: the release/cutting split leans on a prior we tuned with these three movies in view."

**Have ready:**

| | binding | release | cutting | anchor diffusion |
|---|---:|---:|---:|---:|
| SAUJ7P (9NA, C09) | +2.0% | +1.8% | −1.6% | +5.6% |
| FZKVZK (9NA, C12) | −0.8% | +0.9% | none (correct) | +5.5% |
| X6BIQ3 (P22, C06) | −0.5% | +5.4% | +2.5% | −4.3% |

**Q: Why is anchor diffusion the worst?** We don't know for sure. Both engines share the same ~5%, and both measure it the same way from step sizes, so the likely source is the shared mobility calibration (the fixed D_body and the localisation-noise correction) rather than either fitting method.

### 16. 75 movies with nothing known

**Say:** "The test movies come without their condition. A classifier names it: right for 97.3% of known-condition movies held out one at a time. Then Exodia fits each movie on its own. Hollow dots are the known movies, blue dots the test movies at their predicted condition: they land among the known movies of the same condition, for every parameter."

**Have ready:** the classifier is a hybrid of HMM features and a physics tie-break, with a soft optimal-transport assignment that prefers about 5 test movies per condition. 13 of 15 conditions got exactly 5 (C06 6, C09 4). Median confidence 99.6%, lowest 61%; 59 of 75 above 95%. Use the buttons to switch parameters.

**Q: What if the classifier is wrong?** The rates are fitted per movie from its own tracks, so a wrong label mostly affects the number of binding sites N and the prior for the release/cutting split.

**Q: Why assume 5 per condition?** The `data/` split has exactly 5 per condition; the assignment prefers balance but doesn't force it (two conditions ended at 6 and 4).

### 17. What we don't know

**Say:** "One open problem. If we thin real 1-second movies to 5 seconds per frame, the fitted rates go up by 5 to 14%. Simulated movies show no such shift, even with wobbling anchors. So the real movies contain something our model lacks, and we haven't found it. And what didn't help: blending the two engines, five neural decoders, and motion-blur corrections all scored at or below Exodia alone."

**Have ready:** JJR17E at 5 s: binding +5.8%, loss +4.6%; XMOURZ at 5 s: +13.5%, +9.3%; at 1 s both within 0.4%. Simulated (C10-like and C11-like, with and without anchor wobble): all within about ±3%, within error. Blend: 56.679% vs Exodia 56.681% (the engines disagree on 9–14% of positions, but blending doesn't help). Neural decoders 56.18–56.35%. Blur: the motion-blur test found no effect (−0.0003 ± 0.0019).

**Q: What do you think it is?** Candidates: anchor motion that isn't simple diffusion (confinement or membrane structure), a frame-time-dependent tracker effect, or time-correlated localisation noise. The anchor-wobble simulation rules out the simplest version of the first.

**Q: Does this affect the submission?** Only C11 has 5-second frames. If the shift is real there, its rates are biased up by roughly 5–14%; the other 14 conditions use 1 s or 0.2 s frames.

### 18. End

**Say:** "To sum up: 56.7% of bond counts exactly right and 97% within one, from motion alone, close to what the data allows. Rates within a few percent of the truth: a mean error of 2.6%, down from 10% in our first engine. 56.2 million positions fitted and submitted. Everything is reproducible from the repository with one command each."

**Have ready:** team Timur Demerci, Gregor Samonig (TU Wien); challenge 2.11 by Horacio Andrés Vargas Guzman (ICMAB). Scores: `py -3.13 -E -m pipeline.run --mode examples --engine exodia`. Slides: `py -3.13 -E -m presentation.build`.

---

## General questions

**Q: Who did what?** Scout (`src/`) is Timur's engine; Exodia (`pipeline/`) is built around Gregor's solver. The two were developed independently and cross-check each other: they land within a point on bond counts.

**Q: How long does it take to run?** The full 150-movie Exodia run took 1,646 s on 58 workers on the ILSB server.

**Q: How do you handle the 18-site conditions?** Same model with the chain running to 18; the regime classifier sets N. No movie with true bond counts has 18 sites, so we can't report a bond score there; expect it to be lower, since high counts are even harder to tell apart.

**Q: Did you use the answers for anything besides scoring?** The six answer movies were used to check the model and to choose the width of the release/cutting prior (the caveat above). Everything else is fitted from each movie's own tracks.

**Q: What would you do with more time?** Find the source of the 5-second rate shift; check the bond score on simulated 18-site movies; replace the tuned prior with one estimated from `data/` only.
