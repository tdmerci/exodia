# Presenter script: slides 7–19

Everything you need to present the second half of the deck: what is on each slide, what to click, what to
say, what every term means, and how to answer the questions that will come. The short version of the same
material is in [SPEAKER_NOTES.md](SPEAKER_NOTES.md).

## The 2-minute version (what we actually present)

Open `presentation/index.html?short`. It shows only five slides, with no sub-steps: full-deck slides 2, 4, 14,
15 and 19. Press forward to move on. For questions, click "full deck at this slide" in the footer: it opens the
full deck at the same slide, so every other slide is one jump away (`#7`, `#9`, `#16` …).

| Short | Full deck | Time | Who (suggested) |
|---|---|---|---|
| 1 | 2: the movie coloured by the truth | 30 s | teammate |
| 2 | 4: the drag law | 25 s | teammate |
| 3 | 14: close to what the data allows | 30 s | you |
| 4 | 15: small gain on counts, four-fold on rates | 35 s | you |
| 5 | 19: end, stays up during questions | – | you |

> **[2]** "Each dot is a phage on a membrane, holding on to it with a few bonds. The colours are the true bond
> counts, but the camera only sees where each phage is. Our task: infer the bond count at every one of 56 million
> positions, and the binding, release and cutting rates of every movie."
>
> **[4]** "The key physics: every bond adds the same drag, so the more bonds, the smaller the steps. That turns
> step sizes into bond counts, through a hidden Markov model of how bonds form and break."
>
> **[14]** "Our engine, Exodia, gets 56.7% of counts exactly right and 97% within one. That's close to the limit:
> counts change every few seconds, faster than the motion can confirm them. On simulated movies we reach 99.9% of
> the best possible decoder."
>
> **[15]** "Exodia adds five pieces to a plain model, each based on something we measured in the data: phages
> differ from each other, bonds change between frames, the tracker hides short tracks, and cutting uses up the
> LPS. On counts they add less than a point, because we're at the limit. On the rates they cut the error
> four-fold, from 10% to 2.6%, and the rates are the biology."
>
> **[19]** "Everything is reproducible with one command. Thank you."

**Where to jump for questions:** "why not higher?" → `#14` then press forward for the confusion matrix; "what is
the model?" → `#7`; a specific piece → `#8`–`#12`; "isn't it your prior?" → `#16`; "the test movies?" → `#17`;
"anything unexplained?" → `#18`; "how does it learn?" → `#13`.

The rest of this file is the full talk for slides 7–19, and the background you need for the questions.

**How this file is organised**

1. [What you must have in your head](#1-what-you-must-have-in-your-head) (read this first; 5 minutes)
2. [Slide by slide](#2-slide-by-slide): on screen, clicks, script, terms, questions, hand-over to the next slide
3. [Glossary](#3-glossary): every term used on slides 7–19
4. [Numbers cheat sheet](#4-numbers-cheat-sheet)
5. [Hard questions](#5-hard-questions)

**Controls.** `?short` gives the 2-minute version above. Arrow keys, space or PageDown go forward, including through the steps inside a slide; a slide's
button does the same as pressing forward. Home and End jump to the first and last slide. `index.html#13` opens
slide 13; `#7.2` opens slide 7 at its second step. Hover over any dot, bar or cell for the exact numbers.

**Timing.** About 15 minutes for slides 7–19 if you use the scripts as written: roughly 2 minutes for slide 7,
2 minutes for slide 13, and about 1 minute for each of the others. Cut the "if time" sentences first.

**The hand-over.** Slide 6 ends with: "Scout, our first engine, is this chain with a mobility of its own for
every track: 55.8% of counts exactly right." You take over from there. A natural first line: "Thanks. Scout
gets us to 55.8%. Our second engine, Exodia, is what we submitted, so let me show you what it is."

---

## 1. What you must have in your head

### The experiment

- A **phage** (bacteriophage) is a virus that infects bacteria. Two kinds here: **9NA** and **P22**.
- The phage sits on a **lipid membrane** (a supported bilayer) that carries **LPS** (lipopolysaccharide), the
  sugar-coated molecule on the outside of bacteria. The outer sugar chain of LPS is the **O-antigen**.
- The phage grabs LPS with its **tailspikes** (6 per phage). Each grip is a **bond**. A phage can hold
  **k = 1 … N** bonds at once: **N = 6** (one per tailspike) in 13 conditions and **N = 18** (three pockets
  per tailspike) in conditions C01 and C03.
- Each LPS molecule floats in the membrane and diffuses. A bound LPS acts as an **anchor**: the phage drags its
  anchors along. More anchors means more drag, so **more bonds means smaller steps**.
- Bonds form, break and get cut:
  - **binding** (rate `kon` per free site, times c(t)): a free tailspike site grabs an LPS.
  - **release** (rate `koff` per bond): the bond lets go, and the LPS is intact.
  - **cutting** or digestion (rate `kdig` per bond): the tailspike cuts the O-antigen. The bond ends, the
    phage's site is free again, but **that LPS molecule is destroyed**. Over the hour the membrane runs out of
    LPS, so binding slows down.
  - `kloss` = `koff` + `kdig` is the total rate at which one bond ends.
  - When the last bond ends (k = 0) the phage leaves and its track ends.

### The data

- 156 movies, each an hour long, 100 µm field, usually 1 frame per second (0.2 s in C10, 5 s in C11).
- A **track** is one phage followed over time; a **position** is one frame of one track. 56 million positions
  in total.
- 15 **conditions** (C01–C15): phage type, N, particle concentration, LPS amount, frame time, noise level.
- Movie groups: 3 with true bond counts (`examples_bonds`), 3 with true rates (`examples_kinetics`), 75 with
  the condition given (`data/`), 75 with nothing given (`test/`).

### The two tasks and how they are scored

1. **Bonds:** the bond count at every position. Scored by **share exactly right** (main) and **mean absolute
   error (MAE)** in bonds.
2. **Rates:** `kon`, `koff`, `kdig`, `D_anchor` for every movie. Scored by **mean |log10 error|**. In the deck
   we convert that to percent: a |log10 error| of 0.0047 means the estimate is off by a factor of
   10^0.0047 = 1.011, so 1.1%.

### The physics in one line

**Mobility law:** 1/D(k) = 1/D_body + k/D_anchor.

- D is the **diffusion coefficient** (µm²/s): how fast something spreads by random motion.
- D_body is the phage's own mobility (fixed: 2.13 for 9NA, 3.09 for P22). D_anchor is how fast a single
  anchored LPS diffuses (fitted per movie).
- Read it as **friction adds up**: the phage's total friction is its body's friction plus one anchor's friction
  for every bond. Friction is kT/D, so adding frictions means adding 1/D.
- The mean squared 2D step in one frame is 4·D·Δt + 4σ², where σ is the **localisation noise** (how precisely
  the microscope finds the phage, about 0.03 µm).

### The model (both engines)

- The bond count is a **hidden Markov chain** in continuous time: at any moment, a bond forms at rate
  `kon`·c(t)·(N − k) and one breaks at rate `kloss`·k. "Markov" means the future depends only on the current
  count, not on the history. "Hidden" means we never see k, only the steps.
- Each observed step is random (Gaussian) with a spread set by D(k). Big step: probably few bonds. Small step:
  probably many.
- **Fitting** means finding the rates that make the observed steps most probable (**maximum likelihood**).
- **Decoding** means, once the rates are known, computing for every position the probability of each count
  (the **posterior**) and picking one count.

### The two engines

- **Scout** (`src/`): the plain chain plus a mobility of its own for every track, fitted by EM. 55.8%.
- **Exodia** (`pipeline/`): **EX**plicit **O**-antigen **D**iffusion **I**nference of **A**nchors. The
  same chain, plus five pieces, each motivated by something we measured in the data. Fitted by direct maximum
  likelihood. **Exodia-Max** is the submitted run: Exodia with a finer final grid, a tuned decision rule, a
  better condition classifier and a per-condition cutting check. 56.7%.

### The story of your half in four sentences

1. Slide 7: here is the whole model Exodia fits and how it is fitted.
2. Slides 8–12: the five pieces, each from a measurement in the data.
3. Slides 13–14: watch it learn, and see that bond counts are close to what the data allows.
4. Slides 15–19: so the real payoff is in the rates (four-fold better), it generalises to the unlabelled test
   movies, one thing is still unexplained, and the summary.

---

## 2. Slide by slide

### Slide 7: The model Exodia fits (2 steps)

**On screen.** The line above the title: "Exodia: Explicit O-antigen Diffusion Inference of Anchors". A table with
one row per part of the model: Bond count, LPS left, Each phage, Observed step, Tracker, Decision. The right
column says which piece adds each row (core, piece 1–5). Button: "How it is fitted".

**Clicks.** Start on step 1. Press forward (or the button) for step 2, which replaces the table with "how it is
fitted": fitted per movie, fixed per phage, measured per movie, then the three stages 1. Start, 2. Optimise,
3. Depletion.

**Script, step 1.**

> "Our engine is called Exodia: Explicit O-antigen Diffusion Inference of Anchors. Explicit, because every term
> is written out physically, nothing is a black box. The O-antigen is the part of the LPS the phage grabs and
> cuts, and every grip anchors the phage to the membrane. Exodia infers those anchors.
>
> This table is the whole model, one row per part. At the core is the bond-count chain from the last slide: a
> bond forms at k-on times c times the free sites, and breaks at k-loss times the bonds held.
>
> c of t is the LPS left on the membrane. It starts at one and falls as LPS is cut.
>
> Every phage gets its own mobility and its own binding and breaking speed. These aren't fitted per phage;
> they're averaged over, around the movie's values.
>
> Each observed step is Gaussian, with the mobility law averaged over the frame plus localisation noise.
>
> The likelihood accounts for the tracker, which only keeps tracks of at least five positions. And the last
> row is how we pick one count per position.
>
> The right column tells you which of the five pieces adds which row. That's the next five slides."

**Script, step 2 ("How it is fitted").**

> "Only four numbers are fitted per movie: the binding rate, the loss rate, anchor diffusion and the depletion
> strength u. Body mobility and the spread between phages are fixed; the number of sites and the noise are
> measured for each movie.
>
> The fit starts from physics: the first steps of every track almost always hold one bond, so they give D of
> one, and with it D-anchor. The two rates start from a generic value. Then we maximise the likelihood with L-BFGS-B, first on 350 tracks, then on all
> of them with everything switched on. Depletion gets five starting values because it's the parameter most
> likely to have several optima. Afterwards the loss rate is split into release and cutting."

**Terms on this slide.**

- **k(t)**: the bond count at time t. **N**: the maximum, 6 or 18.
- **kon·c(t)·(N − k)**: total binding rate. Each of the N − k free sites binds at `kon`·c(t).
- **kloss·k**: total breaking rate. Each of the k bonds ends at `kloss`.
- **c(t) = e^(−u·E(t))**: the LPS left, relative to the start. **E(t)** is the bond-time used so far (summed
  over all phages). **u** is the depletion strength; u = 0 means no cutting.
- **Log-normal, spread 13% and 20%**: each phage's mobility is the movie value times a random factor whose log
  has standard deviation 0.133; each phage's rates get a factor with spread 0.20.
- **Averaged on a grid**: for each track, the likelihood is computed for 5 mobility values × 3 binding factors
  × 3 breaking factors and averaged with their population weights (this is called **integrating out**).
- **Gaussian step**: the x and y displacement are normally distributed with variance 2·D·Δt + 2σ² each.
- **Averaged over the frame / gaps bridged exactly**: see slide 8; if a frame is missing (the phage blinked),
  the chain's transition probabilities for the longer gap are computed exactly (matrix exponential exp(QΔt)).
- **Conditioned on the tracker keeping it**: see slide 10.
- **L-BFGS-B**: a standard gradient-based optimiser for smooth functions with bounds on the parameters.
- **Prior / per-phage prior**: background knowledge about the cutting share, see slide 11.
- **σ from the correlation of consecutive steps**: localisation noise makes consecutive steps negatively
  correlated (an error in one position enters two steps with opposite signs). Measuring that correlation gives
  σ without knowing the bonds.

**If asked.**

- *Do you use multistart?* No: one start per movie. D_anchor starts from physics (the first steps, mostly at one
  bond); the two rates start from a generic 0.01 /s × 6/N. Only u gets five starting values. On simulated movies the fit lands within 0.04 points of a decoder given the true rates,
  which a stuck optimiser wouldn't do. Honest limit: no formal multistart test on the real movies.
- *Why not EM, like Scout?* With per-phage factors and the tracker correction there is no closed-form EM
  update. Direct optimisation of the exact likelihood in four parameters is simpler and fast.
- *Are the per-phage spreads fitted?* No, fixed. The 13% matches what the true counts show (slide 9), so the
  labelled movies informed it. The 20% for the rates matches the challenge description ("about ±20%").
- *Where do D_body values come from?* From fitting the mobility law on the movies with true counts; the law holds
  to about 1% there.
- *How long does it take?* The full 150-movie run took about 27 minutes on 58 workers.

**Hand-over.** "Let's go through the pieces, starting with the smallest."

---

### Slide 8: Piece 1, bonds change between frames

**On screen.** One row per kind of change (1→2, 2→1, …, 6→5) plus "all changes" in blue. The horizontal axis
says when, within the frame, the change seems to have happened, judged from the step's size: start, halfway,
end. Error bars are ±1 standard error.

**Script.**

> "A bond can form or break at any moment, also between two frames. Take a step where the count went from 2
> to 3. If the change happened at the start of the frame, the phage moved the whole second with three bonds; at
> the end, with two. We checked this on the true counts: on 59,000 such steps the phage moved as if the change
> happened halfway through the frame, for every kind of change. So Exodia scores each step with the mobility
> averaged over both ends of the frame. On bond counts that's a small gain, 0.04 points, but it removes a
> systematic error for free."

**Terms.**

- **Frame**: one image of the movie. **Step**: the displacement between two consecutive frames.
- **Edge emission / Van Loan**: the probability of a step depends on the counts at both ends of the frame, not
  just one. Van Loan's method computes the chain's transition probabilities and the time-averaged mobility
  together, exactly.
- **0.505 ± 0.013**: the fitted "halfway" fraction over all changes (0 = start, 1 = end).

**If asked.**

- *0.04 points is nothing. Why keep it?* It fixes a bias instead of adding a parameter, it costs nothing, and
  it lets the per-phage effects of piece 2 be estimated cleanly. It is the smallest piece; say so.
- *Why are 5→6 and 6→5 off?* Few such steps (few phages reach six), and at high counts the mobilities of k and
  k+1 differ very little, so the estimate is noisy (0.76 ± 0.12 and 0.43 ± 0.13). Both are within about two
  standard errors of halfway.
- *Why is halfway expected?* A change is equally likely at any moment within the frame, so on average it sits in
  the middle.

**Hand-over.** "The biggest piece is next."

---

### Slide 9: Piece 2, no two phages are alike

**On screen.** A histogram (blue bars) of 4,672 track stretches, each at least 30 steps long at one true count.
The x axis is the stretch's mean squared step relative to the average for that count (log scale; "average" in
the middle). The dashed orange outline is what you would see if all phages were identical and only randomness
spread them out.

**Script.**

> "At the same bond count, some phages step consistently larger or smaller than others. Each bar counts stretches
> of a track where the true count didn't change for at least 30 seconds. If all phages were identical, they'd
> pile up like the dashed outline, spread only by chance. The real ones are clearly wider. The extra spread is
> about 13% in mobility.
>
> Scout already gave each track its own mobility. Exodia also gives each particle its own binding and release
> speed. That's the largest single gain: plus 0.55 points."

**Why it helps (say this if there's time).** "Without this, a phage that is simply slow looks like a phage with
an extra bond, for its whole track. And phages that stay long tend to be the ones that hold tightly, so a model
that treats them all alike gets the rates wrong by up to about 20%."

**Terms.**

- **Mean squared step**: the average of (step length)² over the stretch. It is proportional to D, so it measures
  the stretch's mobility.
- **Noise only**: the spread expected from randomness alone. Simulated: every stretch is refilled with the same
  number of random steps from identical phages, and the same histogram is drawn.
- **Spread 13%**: standard deviation of ln(mobility) between phages, 0.134 (observed 0.169 vs 0.103 from noise;
  √(0.169² − 0.103²) = 0.134).
- **Heterogeneity / random effect**: a per-particle factor drawn from a population distribution.
- **Survivorship bias**: phages that hold on longer are over-represented among long tracks, so naive averages
  are biased.

**If asked.**

- *Isn't one parameter per track overfitting?* There is no fitted parameter per track. Each track's factor is
  averaged over a fixed population distribution, so a short track stays close to the movie's average.
- *Why would phages differ?* Differences in tailspike shape, in how the anchors sit, local membrane properties.
  The data shows they differ; the model doesn't need the reason.
- *Is the 20% rate spread measured?* It matches the challenge description ("each particle draws its own rates,
  about ±20%"). It is fixed, not fitted.

**Hand-over.** "The next two pieces don't change the counts at all, only the rates."

---

### Slide 10: Piece 3, the tracker hides short tracks (2 steps)

**On screen.** Step 1: a histogram of track lengths (dark bars) from 5 to 30 positions, over all 156 movies. Not a
single track is shorter than 5; 838 are exactly 5. Button: "Show what is missing". Step 2: dashed orange bars at
lengths 1–4, an estimate of the missing tracks ("about 3,700 missing"), and the result: loss-rate error
2.6% → 1.0%.

**Script.**

> "Here are the lengths of all tracks in all 156 movies. Not one is shorter than five positions, and 838 are
> exactly five. The tracker throws away short tracks.
>
> [Click] If you carry the trend on, about 3,700 tracks are missing. And they're not random: a short track is a
> phage that let go quickly. Ignore that, and the model thinks bonds last longer than they really do.
>
> So Exodia fits only what the tracker could have kept: each track's likelihood is conditioned on lasting at
> least five positions. The error in the loss rate fell from 2.6% to 1.0%. The bond counts don't change."

**Terms.**

- **Left truncation**: observations below a threshold (here: shorter than 5) are never recorded at all, not even
  as "short". Different from censoring, where you know something was cut off.
- **Conditioning on L ≥ 5**: dividing each track's probability by the probability that a phage produces a track
  of at least five positions. Then the fit only explains the tracks the tracker could keep.
- **Loss-rate error**: error in `kloss` = `koff` + `kdig`.

**If asked.**

- *How do you know it's the tracker and not physics?* A physical length distribution is smooth down to length 1.
  A hard zero below 5 in all 156 movies, with the maximum exactly at 5, is a filter.
- *Is the 3,700 used in the model?* No, it's only for the picture (a straight-line trend of lengths 5–20 on a log
  scale, carried on to 1–4). The model uses the exact condition "length ≥ 5".
- *Why does it not change the counts?* It changes how much weight the fit puts on short-lived bonds, which shifts
  the rates. Positions in the kept tracks are decoded almost the same way.

**Hand-over.** "Piece four is about the cutting rate, the hardest of the four."

---

### Slide 11: Piece 4, cutting uses up the LPS (2 steps)

**On screen.** Each dot is one `data/` movie's fitted cutting rate (`kdig`, 1/s), grouped by condition, five movies
each. Hollow dots at zero mean "no cutting found". C12 is shaded: the **mutant that cannot cut**. Step 1 note: "On
its own, Exodia finds no cutting in 4 of the 5 mutant movies and in 2 of the 70 others." Button: "Check each
condition's movies against each other". Step 2: the corrected calls in orange (one in C12 set to zero, two in C04
set to cutting) and the X6BIQ3 result.

**Script.**

> "The tailspikes don't only grip LPS, they also cut it. After a cut, the phage's site is free again, just as
> after a release, but that LPS molecule is gone for good. So in the motion, cutting and release look exactly
> the same: a bond ends. The only trace of cutting is that binding slows down over the hour, as the membrane runs
> out of LPS.
>
> So Exodia fits that slowdown inside the model and turns it into a cutting rate. Nobody tells it which movies
> come from the mutant that can't cut. On its own it finds no cutting in four of the five mutant movies, and
> wrongly finds none in two others.
>
> [Click] The submitted version compares the five movies of each condition and corrects the calls that disagree,
> in orange. Now all five mutant movies are at zero and none of the others. On one test movie with known rates,
> this approach took release and cutting from a factor of two off to within a few percent."

**How the cutting rate is computed (know this; explain if asked).**

1. Fit c(t) = e^(−u·E(t)) inside the likelihood. Example, movie CZU2XZ: u = 0.54 ± 0.04, so by the end of the
   movie binding runs at 58% of its starting speed.
2. Convert to a cutting rate: `kdig` = u ÷ (total bond-time) × (size of the LPS pool). The pool size was
   calibrated on simulated movies. For CZU2XZ: 0.0094 /s, 70% of its `kloss` of 0.0134 /s.
3. Decide whether there is cutting at all: a statistical test (Bayes factor plus the movie's z-score and power).
   If the test says no, `kdig` = 0.
4. Combine the movie's own estimate with the **per-phage prior**: cutting is on average 55% of `kloss` for 9NA
   and 77% for P22, with a width of 12% of `kloss`. Each is weighted by its precision. For CZU2XZ: prior
   0.0074 ± 0.0016, own 0.0094 ± 0.0007, combined 0.0091 /s. Then `koff` = `kloss` − `kdig` = 0.0043 /s.
5. Exodia-Max only: within each condition, a majority vote plus a combined z-score (Stouffer's method) overrides
   single movies that disagree with their condition.

**Terms.**

- **Depletion**: the LPS pool shrinking over the movie.
- **Mutant (C12)**: a 9NA variant whose tailspikes cannot cut; its true `kdig` is 0.
- **Prior**: what we expect before seeing a movie. **Empirical Bayes**: the prior is learned from the data
  itself (here, the cutting share pooled over the `data/` movies).
- **Shrinkage**: pulling a noisy estimate towards the prior, more strongly the noisier it is.
- **Bayes factor**: how much more likely the data is under "cutting" than under "no cutting".
- **z-score**: estimate divided by its standard error; |z| above about 2 means a clear signal.
- **Stouffer's method**: combining several movies' z-scores into one (sum divided by √n).

**If asked.**

- *Isn't the condition check using labels?* Only the condition grouping, which is given for `data/` movies; for
  test movies it's our own classifier's grouping. It never uses true rates.
- *Why are the C04 rates so low?* C04's fitted cutting is around 0.0015 /s, near the detection limit, which is
  why single-movie calls there flip between zero and small values.
- *The X6BIQ3 numbers here (within 7% and 1%) don't match slide 16 (+5.4% and +2.5%).* Slide 11's numbers come
  from the experiment that introduced piece 4 (the step-by-step build-up). Slide 16 shows the final submitted
  engine, with all pieces and the final prior. Both are within a few percent; the factor-of-two error before the
  piece is the point.
- *Isn't the release/cutting split mostly the prior?* Partly, and say so (see slide 15 and 16).

**Hand-over.** "The last piece is about how we turn probabilities into one answer."

---

### Slide 12: Piece 5, decide the way the score counts

**On screen.** One real track (track 7 of movie 8PXAOX, 205 seconds). The blue shading is the probability of each
bond count at each moment (darker = more likely). The black line is the true count; the dashed orange line is
Exodia's choice. Caption: 60% chosen right on this track. "Both together: +0.29 points."

**Script.**

> "For every position, Exodia doesn't just have one guess, it has a probability for every count. That's the
> shading. Black is the truth, orange is what Exodia picks.
>
> Two things here. First, which count to pick. The challenge scores both exact hits and how far off you are. The
> single most likely count is not always the best answer under that score, so Exodia picks the count with the
> smallest expected penalty.
>
> Second, the per-phage averaging from piece 2 is done on a grid. Exodia first finds roughly where each track's
> mobility lies, then puts its grid there. Together that's plus 0.29 points.
>
> You can also see why counts are hard: the orange line lags at every change, because the evidence for a change
> only arrives after it has happened."

**Terms.**

- **Posterior**: the probability of each count at a position, given all steps of the track and the fitted rates.
  Computed by the **forward–backward** algorithm.
- **Bayes decode / decision rule**: pick k̂ minimising E|k − k̂| − λ·P(k = k̂). With λ = 0 this is the posterior
  median (best for MAE); with large λ it's the most likely count (best for exact hits). Exodia-Max uses λ = 1.5.
- **Adaptive quadrature**: computing an average (an integral) over the per-phage factors with a few grid points,
  placed where that track's evidence is. Pass 1 uses a grid around the movie average; pass 2 re-centres it on
  each track (5×3×3 points; 9×3×3 in Exodia-Max).
- **+0.18 (quadrature) and +0.11 (decode)**: their separate gains. Quadrature helps most on long tracks (+0.40 on
  BWPU3Z), where the per-track evidence is sharpest.

**If asked.**

- *Isn't the decision rule gaming the metric?* It's the textbook answer to "which guess scores best given these
  probabilities". Picking the most likely count would be the arbitrary choice.
- *Why only 60% on this track?* Many short stays at one count (2→3→2 in a few seconds); the model can't confirm a
  change that reverses before the evidence is in.

**Hand-over.** "Now let's watch the whole thing learn on a real movie."

---

### Slide 13: Watching it learn (interactive)

**On screen.**

- Left panel: the true bond counts of movie 8PXAOX, each phage coloured by its count (light green = 1 bond,
  dark purple = 6).
- Middle panel: what the model believes at the selected step, same colours.
- Right column: a line chart of "share of the movie right" across Scout's fitting rounds, with Exodia as a blue
  dot, plus a short text with the off-by-one and off-by-two shares.
- Bottom left: step buttons: start, 1, 2, 4, 12, 40, "Scout, final", Exodia.
- Bottom right: the "Rings" toggle: "wrong guesses" or "changes from the step before".
  - "Wrong guesses" mode: a **thin grey ring** means off by one, a **thick black ring** off by two or more, and
    no ring means right.
  - "Changes" mode: an orange ring marks positions whose guess changed from the previous step.

**Clicks (suggested order).** Start → 1 → 12 → 40 → "Scout, final" → Exodia. Then switch Rings to "changes from the
step before" and click Exodia once more.

**Script.**

> "Left is the truth, coloured by bond count. In the middle is what the model believes. Neither engine ever
> sees the left panel.
>
> A thin grey ring means the guess is off by one; a thick black ring, off by two or more; no ring, right.
>
> [start] We start from rates read off the step sizes: 27% right, lots of thick rings.
> [1] One round of fitting: 30%. [12] Twelve rounds: 45%. [40] Forty: 49%. [Scout, final] Scout after its
> final polish: 51%. [Exodia] Exodia: 52%. This is the hardest of the three labelled movies.
>
> Watch the thick rings: they almost disappear. The thin ones stay, about 44% of positions from the first guess
> to the last. Telling neighbouring counts apart is exactly what the data can't do.
>
> [switch rings to changes, click Exodia] Between Scout and Exodia, about one position in seven changes. But
> nearly as many become wrong as become right. These are coin flips between neighbouring counts, which is why
> the two engines end up so close."

**What "learning" means here (if asked or if time).** Scout learns by **EM**: (1) with the current rates, compute
each position's probability for every count (E-step); (2) re-fit D_anchor and the noise from the steps weighted by
those probabilities, and `kon` and `kloss` from the expected number of transitions (M-step); repeat. The likelihood
never goes down. Early on the step-size ladder for each count is wrong, so whole stretches land two counts off;
once D_anchor is right, those big misses vanish.

**Terms.**

- **Round**: one E-step plus M-step. **Polish**: a final direct optimisation (L-BFGS) after EM.
- **Off by one / off by two or more**: |guess − truth| = 1, or ≥ 2.
- **Share of the movie right**: over all 180,810 positions in the 30 minutes shown.

**If asked.**

- *Why is this movie at 52% when the headline is 56.7%?* 8PXAOX has the shortest stays at one count (median 7
  frames, versus 27 and 11 in the other two). Other movies: BWPU3Z 58.3% (Scout) → 59.6% (Exodia), 9HV39E
  58.0% → 58.4%.
- *Does the model see the truth while learning?* No. The truth only colours the left panel and scores the middle.
- *Why does it start at 27%?* The starting rates come from the first three steps of each track, a rough physical
  guess; the counts follow from those rates without any fitting yet.

**Hand-over.** "So how good is 56.7%, really?"

---

### Slide 14: Close to what the data allows (2 steps)

**On screen.** Step 1: a ladder of methods by share exactly right on the three labelled movies: always guess the
most common count 30.2%, speed over a rolling 31-frame window 44.8%, a basic chain model handed the true rates
50.4%, Scout 55.8%, Exodia 56.7%. Button: "Where do the misses go?" Step 2: a **confusion matrix**: rows are the
true count, columns the guess, each cell the percentage of that true count. "Misses land almost always on a
neighbouring count."

**Script.**

> "Here's the ladder. Always guessing the most common count gets 30%. Estimating speed over a rolling window and
> reading off the count: 45%. A basic chain model, even handed the true rates: 50%. Scout: 55.8%. Exodia: 56.7%,
> and 97% within one.
>
> Why not higher? A count lasts a median of only 7 to 27 frames, depending on the movie. Telling three bonds from
> four nine times out of ten takes about 94 frames of steps. Most stays are over before the evidence is in.
>
> And on simulated movies, where we can compute the best possible answer, Exodia gets 99.9% of what a decoder that
> knows the true rates gets.
>
> [Click] And where do the misses go? Almost always to a neighbouring count. The diagonal is right; the cells next
> to it are the off-by-one misses; further out is nearly empty."

**Terms.**

- **Rolling 31-frame window**: average the squared step over the 31 frames around a position and pick the count
  whose expected step matches best. No chain, no rates.
- **Basic chain model handed the true rates**: the chain without per-track mobility, given the true `kon`,
  `kloss`, D_anchor. It loses to Scout because per-track mobility matters more than exact rates.
- **Oracle**: a decoder given information we can't have (true rates, or each particle's own factors), used as an
  upper bound.
- **Confusion matrix**: true count versus guessed count. Diagonal: 71, 59, 57, 58, 54, 35% for true 1…6.
- **Within one**: |guess − truth| ≤ 1. 97.2%.

**If asked.**

- *How do you know it's near the limit and not just your model's limit?* Three lines of evidence.
  (1) On simulated movies, Exodia 56.72% vs 56.76% for a decoder handed the true rates; even one that knows every
  particle's own factors gets only 60.1%.
  (2) On the real movies Exodia's confidence is honest: it predicts 56.6% right and gets 56.7%, in every confidence
  band.
  (3) Very different methods plateau at the same level: Scout 55.8%, five neural decoders 56.2–56.4%, a blend of
  both engines 56.68%.
  Caveat: (1) proves it only for data that follows our model; (2) and (3) are strong evidence, not proof.
- *Why is six bonds so bad (35%)?* Few positions are at six, and the mobility at 5 and 6 bonds barely differs
  (typical steps 0.66 vs 0.61 µm), so it needs about 220 frames to tell them apart.
- *The frames needed for k vs k+1?* 20, 50, 94, 151, 221 for 1/2, 2/3, 3/4, 4/5, 5/6.

**Hand-over.** "So if the counts are at the limit, why did we build Exodia at all?"

---

### Slide 15: A small gain on the counts, a four-fold gain on the rates

**On screen.** Left: bond gain per piece (1: +0.04, 2: +0.55, 3: rates only, 4: rates only, 5: +0.29; together
+0.88 points, 55.8% → 56.7%). Right: rate errors on the three movies with known rates, grey = Scout, blue =
Exodia, hollow blue = Exodia with a neutral prior, each row labelled before → after: binding 6.8% → 1.1%, release
20.5% → 2.7%, cutting 8.8% → 1.4%, anchor diffusion 4.7% → 5.2%, mean of the four 10.0% → 2.6%.

**Script.**

> "This answers the obvious question: why build Exodia if the bond score moves by under a point? Because the
> challenge grades the rates too, and that's where the five pieces pay off.
>
> On the left, the bond gains per piece. Only three pieces touch the counts at all, and the counts are already
> near the limit.
>
> On the right, the rates. Grey is Scout, blue is Exodia. The binding-rate error drops from 7% to 1%, release
> from 20% to 3%, cutting from 9% to 1.4%. The bottom row is the mean of the four: from 10% to 2.6%, a four-fold
> drop. And the rates are the biology: how fast these phages bind, let go and cut.
>
> The hollow circles are Exodia with a neutral prior; more on that on the next slide."

**Terms.**

- **Percentage points**: absolute difference between two percentages (55.8% → 56.7% is +0.9 points).
- **Typical error**: mean |log10 error| over the three movies, converted to percent.
- **Neutral prior**: the release/cutting prior with its width taken from the spread between `data/` movies
  (about 18% for 9NA, 27% for P22) instead of the tuned 12%. Then each movie's own measurement counts more.

**If asked.**

- *Isn't the release/cutting gain just the tuned prior?* Partly; say so. The prior's width (12%) was chosen with
  these three movies in view. With a neutral prior Exodia still beats Scout (release 15% vs 20%, cutting 5.7% vs
  8.8%), and the binding-rate gain (7% → 1%) doesn't involve the prior at all: it comes from the tracker
  correction, the per-particle rates and the depletion model.
- *Why is anchor diffusion not better?* It comes straight from step sizes, and both engines measure it the same
  way, so both share the same ~5%. The likely source is the shared calibration (fixed D_body, the noise
  correction), not the fitting.
- *Why are release errors the largest?* Release is what's left after cutting: `koff` = `kloss` − `kdig`. When
  cutting is most of the loss (73% in X6BIQ3), a 10% error in cutting becomes a 27% error in release.

**Hand-over.** "Here are those rates movie by movie."

---

### Slide 16: The rates come out within a few percent

**On screen.** Three panels, one per movie with known rates: SAUJ7P (9NA, C09), FZKVZK (9NA, C12, the mutant),
X6BIQ3 (P22, C06). Each shows Exodia's estimate relative to the truth for binding, release, cutting and anchor
diffusion. All within about ±6%. FZKVZK cutting: "none, correctly".

**Script.**

> "Movie by movie, every rate is within about 6% of the truth. On the mutant movie, Exodia correctly says there's
> no cutting at all.
>
> Rates are much easier than single counts, because each rate averages over hundreds of tracks.
>
> One honest caveat: the split into release and cutting leans on a prior we tuned with these three movies in
> view. With a neutral prior those two errors are about 15% and 6%."

**Terms.**

- **+2.0%**: the estimate is 2.0% above the true value (signed). Slide 15 averages the absolute errors.

**If asked.**

- *Only three movies?* Yes, only three come with true rates. That's why we also check on simulated movies and
  check consistency on the 75 `data/` movies (slide 17).
- *Why is anchor diffusion the worst here?* See slide 15: same ~5% in both engines, likely the shared mobility
  calibration.

**Hand-over.** "All of this was on movies with answers. What about the 75 with nothing?"

---

### Slide 17: 75 movies with nothing known (interactive)

**On screen.** Per condition (C01–C15, labelled with phage · binding sites, and frame time if not 1 s): hollow dots
are the `data/` movies (condition given), blue dots the test movies placed at the condition our classifier
predicted. Y axis: the fitted binding rate on a log scale. Buttons switch to the loss rate or anchor diffusion.

**Clicks.** Show binding rate; then click "loss rate" and "anchor diffusion" to show it holds for every parameter.

**Script.**

> "The 75 test movies come without their condition. A classifier names it: it gets 97.3% right on the
> known-condition movies when we hold each one out in turn. Then Exodia fits every movie on its own.
>
> Hollow dots are the movies whose condition we know, blue dots the test movies at their predicted condition. They
> land among the known movies of the same condition. [click loss rate, anchor diffusion] And that holds for every
> parameter.
>
> And the physics shows up: C08 has six times the LPS and binds about eight times faster; C15 has a sixth of the
> LPS and binds about seven times slower."

**Important: what the hollow dots are.** They are Exodia's *estimates* for the `data/` movies, not true values. So
this slide shows consistency (test movies behave like known movies of the same condition), not accuracy.

**Terms.**

- **Classifier / regime classifier**: predicts each test movie's condition from statistics of its tracks: how many
  phages land, localisation noise, how mobility changes over the movie, how slow the slowest stretches get, how
  long tracks survive, plus a likelihood comparison of N = 6 versus N = 18. Frame time is known for every movie,
  so C10 and C11 are trivial.
- **Leave-one-movie-out (LOMO), 97.3%**: hide one `data/` movie's condition, train on the other 74, predict it;
  repeat for all 75. 73 of 75 right.
- **Optimal-transport assignment**: a soft preference for about five test movies per condition, as in `data/`.
  13 of 15 conditions got exactly five (C06 six, C09 four).

**If asked.**

- *What if the classifier is wrong?* The rates are fitted per movie from its own tracks. A wrong condition mostly
  affects N (6 or 18) and the release/cutting prior (the phage type).
- *Why does particle concentration not change the binding rate (C07, C13 vs C09)?* `kon` is a rate per phage;
  more phages means more tracks, not faster binding per phage.
- *C01 (18 sites) binds slower per site than C09 (6 sites)?* Per site, yes: 0.0072 vs 0.0198 /s. But the total at
  the start is similar: 18 × 0.0072 ≈ 0.13 vs 6 × 0.0198 ≈ 0.12 per second. The same binding capacity, counted in
  finer pockets.
- *How confident is the classifier?* Median 99.6%; 59 of 75 test movies above 95%; lowest 61%.

**Hand-over.** "One thing we can't explain yet."

---

### Slide 18: What we don't know

**On screen.** Change in the fitted binding rate (blue) and loss rate (orange) when a movie is fitted at a coarser
frame time. Top: two real movies (JJR17E, XMOURZ) at 1 s (no change, as expected) and thinned to 5 s (rates up by
5–14%). Bottom: simulated movies thinned from 1 s to 5 s, with and without wobbling anchors: no shift beyond the
error bars (±1 standard error over repeated simulations).

**Script.**

> "One open problem. If we take real one-second movies and keep only every fifth frame, the fitted rates go up by
> 5 to 14%. They shouldn't: the rates are physical constants. On simulated movies, the same test shows no shift,
> even when we add wobbling anchors. So the real movies contain something our model lacks, and we haven't found
> what.
>
> And what didn't help: blending the two engines, five neural decoders, and motion-blur corrections all scored at
> or below Exodia alone."

**Terms.**

- **Thinning / strided copy**: keeping every fifth frame of a 1-second movie to imitate a 5-second movie.
- **Anchor wobble**: the phage jiggling around its anchors rather than moving rigidly with them; the challenge says
  particles do this. Our simulation adds it, and it still shows no shift.
- **Neural decoder**: a neural network that reads Exodia's output and the steps and predicts counts. Best
  56.35%, below Exodia.
- **Blend**: averaging both engines' probabilities. 56.679% vs Exodia's 56.681%.
- **Motion blur**: the camera integrating position over the exposure. Our test found no effect
  (−0.0003 ± 0.0019).

**If asked.**

- *What do you think it is?* Candidates: anchor motion that isn't simple diffusion (confinement, membrane
  structure), a tracker effect that depends on frame time, or time-correlated localisation noise. The wobble
  simulation rules out the simplest version of the first.
- *Does it affect the submission?* Only C11 has 5-second frames. If the shift is real there, its rates may be
  biased up by roughly 5–14%. The other 14 conditions use 1 s or 0.2 s.
- *Why does the unknown matter if the scores are good?* Because a missing piece of physics might also carry
  information about the bond counts; we can't rule that out.

**Hand-over.** "To sum up."

---

### Slide 19: End

**On screen.** Title, the summary sentence, team, challenge, and the two commands to reproduce everything.

**Script.**

> "To sum up: 56.7% of bond counts exactly right and 97% within one, from motion alone, close to what the data
> allows. Rates within a few percent of the truth: a mean error of 2.6%, down from 10% in our first engine. 56.2
> million positions fitted and submitted. And everything is reproducible from the repository with one command
> each. Thank you."

**Have ready.** Team Timur Demerci, Gregor Samonig (TU Wien); challenge 2.11 by Horacio Andrés Vargas Guzman (ICMAB).
Scores: `py -3.13 -E -m pipeline.run --mode examples --engine exodia`. Slides: `py -3.13 -E -m presentation.build`.

---

## 3. Glossary

**Biology and experiment**

| Term | Meaning |
|---|---|
| Phage (bacteriophage) | A virus that infects bacteria. Here 9NA or P22. |
| Tailspike | The phage's protein arms that grab LPS; 6 per phage, each a trimer with 3 binding pockets. |
| LPS (lipopolysaccharide) | The sugar-coated molecule on the outside of bacteria, here embedded in the membrane. |
| O-antigen | The outer sugar chain of LPS; what the tailspikes grip and cut. |
| Bond | One tailspike site holding one LPS. |
| Bond count k | How many bonds a phage holds right now (1 … N). |
| N (maximum multivalency) | Most bonds a phage can hold: 6 (one per tailspike) or 18 (one per pocket; C01, C03). |
| Anchor | A bound LPS molecule; it diffuses in the membrane and the phage drags it along. |
| Binding / release / cutting | A bond forms / ends with the LPS intact / ends by cutting the LPS. |
| Cutting (digestion, cleavage) | The tailspike cuts the O-antigen; the phage's site is free again, the LPS is destroyed. |
| Depletion | The membrane's LPS running out over the hour because of cutting. |
| Mutant (C12) | 9NA variant that cannot cut; true `kdig` = 0. |
| Condition (C01–C15) | Experimental setting: phage, N, particle and LPS concentration, frame time, noise level. |
| Label fraction | Only some phages are fluorescent and tracked; the rest are invisible but still bind and cut. |

**Data**

| Term | Meaning |
|---|---|
| Movie | One hour of one experiment, 100 µm field. |
| Frame / Δt (dt) | One image; time between images (1 s; 0.2 s in C10; 5 s in C11). |
| Track | One phage followed over time. |
| Position | One frame of one track; one bond count to predict. |
| Step | Displacement between two consecutive frames. |
| Gap | Missing frames inside a track (the phage blinked); bridged exactly by the model. |
| `examples_bonds` / `examples_kinetics` | The 3 movies with true counts / the 3 with true rates. |
| `data/` / `test/` | 75 movies with the condition given / 75 with nothing given. |
| Tracker | The software that linked positions into tracks; it drops tracks shorter than 5 positions. |

**Physics**

| Term | Meaning |
|---|---|
| Diffusion coefficient D | How fast random motion spreads, µm²/s. Mean squared 2D step = 4·D·Δt. |
| Mobility | Used loosely for D: how freely the phage moves. |
| D_body | The phage's own mobility with no drag from anchors: 2.13 (9NA), 3.09 (P22) µm²/s. Fixed. |
| D_anchor ("anchor diffusion") | How fast one anchored LPS diffuses; the mobility with one bond is set by it. Fitted. |
| Mobility law | 1/D(k) = 1/D_body + k/D_anchor: frictions add up, one per bond. |
| Friction | kT/D; resistance to motion. |
| Localisation noise σ | How precisely the microscope locates a phage (≈ 0.03 µm). Adds 4σ² to every squared step. |
| Wobble | The phage jiggling around its anchors. |

**Rates**

| Term | Meaning |
|---|---|
| `kon` | Binding rate per free site at the start of the movie (1/s). Total binding = `kon`·c(t)·(N − k). |
| `koff` | Release rate per bond (1/s). |
| `kdig` | Cutting rate per bond (1/s). 0 for the mutant. |
| `kloss` | `koff` + `kdig`: total rate at which one bond ends. The motion alone only shows this sum. |
| c(t) | LPS left, relative to the start: e^(−u·E(t)). |
| u | Depletion strength: how fast c(t) falls per unit of bond-time. |
| E(t) | Bond-time used so far: total time bonds have been held, summed over phages. |
| Per-phage prior | Expected cutting share of `kloss`: 9NA 55%, P22 77%, width 12% (neutral: from the data). |

**Model and statistics**

| Term | Meaning |
|---|---|
| Markov chain | A process where the next state depends only on the current one. |
| Continuous-time | Changes can happen at any moment, not only at frames. |
| Hidden Markov model (HMM) | A Markov chain we don't see directly; we see observations (steps) that depend on it. |
| Generator Q / exp(QΔt) | The matrix of rates; its matrix exponential gives transition probabilities over a time Δt. |
| Emission | The probability of an observed step given the hidden count. |
| Edge emission / Van Loan | The step's probability depends on the counts at both ends of the frame; computed exactly. |
| Likelihood | The probability of all observed steps given the parameters. |
| Maximum likelihood | Choosing the parameters that make the observations most probable. |
| L-BFGS-B | A gradient-based optimiser that supports bounds on parameters. |
| EM (expectation-maximisation) | Alternate: compute the probabilities of hidden counts, then re-fit parameters from them. |
| Forward–backward | The algorithm that computes each position's posterior in an HMM. |
| Posterior | The probability of each count at a position, given the data and the fitted parameters. |
| Log-normal | A positive random factor whose logarithm is normally distributed. |
| Heterogeneity / random effect | Per-particle factors drawn from a population distribution. |
| Integrating out | Averaging over an unknown per-particle factor instead of fitting it. |
| Quadrature | Computing such an average with a small set of grid points. Adaptive: placed where the evidence is. |
| Left truncation | Observations below a threshold are never recorded; the fit must condition on the threshold. |
| Survivorship bias | Long-lived things are over-represented among what you observe. |
| Bayes decode | Pick the count minimising expected penalty, E|k − k̂| − λ·P(k = k̂). |
| Prior / Empirical Bayes | Background expectation / a prior learned from the data itself. |
| Shrinkage | Pulling a noisy estimate towards the prior, weighted by precision (1/variance). |
| Bayes factor | Ratio of how well two hypotheses explain the data. |
| z-score | Estimate ÷ standard error. |
| Stouffer's method | Combining several z-scores into one: their sum ÷ √n. |
| Standard error | The uncertainty of an estimate (one standard deviation of its sampling distribution). |
| Multistart | Running an optimiser from several starting points to avoid local optima. Not used, except for u. |
| Oracle | A decoder given information unavailable in practice (true rates, true per-particle factors); an upper bound. |
| Calibration | Whether predicted probabilities match real frequencies. |
| Confusion matrix | Table of true versus predicted classes. |
| LOMO | Leave-one-movie-out validation. |
| Optimal transport | A method for assigning items to groups while respecting group sizes; used softly by the classifier. |
| Neural decoder | A neural network used to predict counts; tried, not better. |

**Scores**

| Term | Meaning |
|---|---|
| Share exactly right | Fraction of positions where the predicted count equals the truth. Main bond score. |
| MAE | Mean absolute error in bonds. Exodia: 0.46. |
| Within one | Fraction with |error| ≤ 1. Exodia: 97.2%. |
| |log10 error| | Rate score: |log10(estimate / truth)|. As a percentage: 10^x − 1. |
| Percentage points | Absolute difference between two percentages. |

**Our names**

| Term | Meaning |
|---|---|
| Scout | Our first engine (`src/`): chain + per-track mobility, EM. 55.8%. |
| Exodia | Explicit O-antigen Diffusion Inference of Anchors (`pipeline/`): chain + five pieces, direct ML. |
| Exodia-Max | The submitted Exodia run: finer final grid, tuned decision rule (λ = 1.5), better classifier, per-condition cutting check. 56.693%. |
| The five pieces | 1 frame-averaged steps, 2 per-particle mobility and rates, 3 tracker correction, 4 depletion/cutting, 5 adaptive grid + decision rule. |

---

## 4. Numbers cheat sheet

| What | Number |
|---|---|
| Bond score, Exodia-Max | 56.693% exactly right, MAE 0.461, 97.2% within one |
| Bond score, Scout | 55.8% |
| Gains per piece | +0.04, +0.55, rates only, rates only, +0.29 (+0.18 quadrature, +0.11 decode); total +0.88 |
| Rate errors Scout → Exodia | `kon` 6.8 → 1.1%, `koff` 20.5 → 2.7%, `kdig` 8.8 → 1.4%, D_anchor 4.7 → 5.2%, mean 10.0 → 2.6% |
| Neutral prior | `koff` 15.1%, `kdig` 5.7%, mean ~6.6% |
| Piece 1 | 59,031 steps, halfway fraction 0.505 ± 0.013 |
| Piece 2 | 4,672 stretches, extra spread 13% (σ ln D = 0.134) |
| Piece 3 | 0 tracks < 5 positions in 156 movies, 838 of length 5, ≈ 3,700 missing; `kloss` error 2.6 → 1.0% |
| Piece 4 | Single-movie calls: 4/5 mutants zero, 2/70 others wrongly zero; after the check 5/5 and 0/70 |
| Learning (8PXAOX) | 27.4 → 30.5 → 33.2 → 37.3 → 44.6 → 49.3 → 50.7 (Scout) → 51.6% (Exodia) |
| Off by one / by two or more | 43% / 29.8% at the start; 44% / 4.5% for Exodia |
| Ladder | 30.2%, 44.8%, 50.4%, 55.8%, 56.7% |
| Frames to tell k from k+1 (90%) | 20, 50, 94, 151, 221 |
| Median stay at one count | 7–27 frames (8PXAOX 7, 9HV39E 11, BWPU3Z 27) |
| Ceiling (simulated) | Exodia 56.72% vs true-rates decoder 56.76%; per-particle oracle 60.1% |
| Calibration | predicts 56.6%, gets 56.7% |
| Classifier | 97.3% (73/75) leave-one-out; median confidence 99.6% |
| 5 s puzzle | JJR17E +5.8% binding / +4.6% loss; XMOURZ +13.5% / +9.3% |
| Scale | 156 movies, 56.2 million positions submitted |
| Run time | full 150-movie run ≈ 27 min on 58 workers |

---

## 5. Hard questions

**"Exodia barely improves the bond score. Was it worth it?"** Yes, because the challenge grades the rates too.
Bond counts are limited by the data: both engines sit close to the best any method can reach. The five pieces cut
the rate errors four-fold, and the rates are the biology.

**"How do you know the 56.7% is the limit?"** Simulated movies (99.9% of a decoder given the true rates), honest
confidence on the real movies, and many unrelated methods hitting the same plateau. Proof only for data that follows
our model; strong evidence for the real data.

**"Did you use the answers for anything besides scoring?"** Yes, in two places, and we say it openly: the width of
the release/cutting prior (12%) was chosen with the three rate movies in view, and the 13% mobility spread matches
what the true counts show. Everything else is fitted from each movie's own tracks. With a neutral prior Exodia
still beats Scout on every rate except anchor diffusion, where the two are about equal.

**"What about the 18-site movies?"** Same model with the chain up to 18. Even there, phages rarely go above about
10 bonds: in decoded counts of the ten 18-site `data/` movies, 89% of positions are at 1–6 bonds and the highest is
11, because binding and breaking balance around 5–6 bonds. No movie with true counts has 18 sites, so we can't
report a bond score there; expect it to be lower.

**"Isn't the cutting rate mostly your prior?"** For movies with a weak depletion signal, the prior matters a lot;
for strong signals the movie's own measurement dominates (CZU2XZ: prior 0.0074, own 0.0094, combined 0.0091). And
the cut-or-not decision comes from the movie's own signal plus its condition, not from the prior.

**"Why not just use deep learning?"** We tried five neural decoders on top of Exodia: 56.18–56.35%, none better.
Only six movies have answers, and the physics model is already near the limit.

**"What would you do with more time?"** Find the source of the 5-second rate shift; test the bond score on simulated
18-site movies; replace the tuned prior with one estimated from `data/` only.

**"Who did what?"** Scout (`src/`) is Timur's engine; Exodia (`pipeline/`) is built around Gregor's solver. They
were developed independently and cross-check each other.
