# lagp in Blood

An experiment: the core of Robert Gramacy's [laGP](https://bitbucket.org/gramacylab/lagp)
(R and C, LGPL) rewritten in Blood 0.0.24, to see how it performs against the original.

It covers `aGP()` with an isotropic Gaussian kernel: `method = "alc"` and `"nn"`, a fixed nugget, and a
fixed or estimated lengthscale. It does not cover separable lengthscales (`aGPsep`), nugget estimation,
`alcray`, `mspe` or `fish`.

## Results

M1 Pro, N = 40,000 training points, 50 prediction locations, `end = 50`, `close = 1050`, median of 3 runs.
The rival is laGP 1.5-10 from Bitbucket, built with `-O3 -mcpu=apple-m1` and using Accelerate's BLAS.

| Problem | Case | R/C, 1 thread | Blood, same algorithm | Blood, incremental ALC |
|---|---|---:|---:|---:|
| Herbie, 2-D | ALC + MLE | 1177 ms | 682 ms (1.7x) | 45 ms (26x) |
| Herbie, 2-D | ALC, fixed d | 1141 ms | 667 ms (1.7x) | 31 ms (37x) |
| Herbie, 2-D | NN + MLE | 84 ms | 21 ms (4.0x) | |
| Borehole, 8-D | ALC + MLE | 2989 ms | 878 ms (3.4x) | 98 ms (30x) |
| Borehole, 8-D | ALC, fixed d | 2731 ms | 821 ms (3.3x) | 39 ms (70x) |
| Borehole, 8-D | NN + MLE | 257 ms | 51 ms (5.1x) | |

- **Same algorithm** is the comparison of implementations. The gain is not from avoiding BLAS: calling
  Accelerate from Blood for the same steps is 6% to 10% faster still. That leaves distances and exponentials,
  which are vectorized here and scalar in C, as the likely source; they have not been timed on their own.
- **Incremental ALC** is mostly a better algorithm, not a faster language: `O(t)` work per candidate at
  step `t`, where C does `O(t^2)`. The same change would speed up the C code.
- With 8 threads Blood stays 1.8x to 3.0x ahead (same algorithm), 7.6x (NN) and 18x to 65x
  (incremental). R's side there is `mclapply`, since CRAN's macOS build has no OpenMP; its fork overhead counts.

## Why not `pkg/blas`

It was tried. In 0.0.24 its `Blas` service is not `shareable`, so `predict` cannot use it inside `par_for`, and
it has no Cholesky, inverse or vector `exp`. To compare speed anyway, a trial version called Accelerate through
its own shareable service. With 400 locations the kernels here were faster in the modes meant for use:

| Case | 1 thread | 8 threads |
|---|---:|---:|
| Herbie, ALC + MLE | 1.08x | 1.07x |
| Herbie, NN + MLE | 1.06x | 1.06x |
| Borehole, ALC + MLE | 1.11x | 1.11x |
| Borehole, NN + MLE | 1.03x | 1.03x |

These matrices have 50 rows. For much larger ones, such as a full GP, BLAS would be the better choice.

## A million simulator runs

Gramacy's satellite drag problem: emulate the drag on the Hubble telescope in helium from 8 inputs, given up to
990,000 simulator runs, and predict 10,000 held-out ones. A separable GP on 1,000 runs sets the scale of each input,
then every prediction gets its own local GP. The test runs are those of seed 1 in `vecchia/satdrag` in the laGP repository.
Times are for 8 threads.

| Training runs | NN error | NN time | ALC error | ALC time | ALC, nearest 100 | time |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 4.35% | 0.8 s | 5.70% | 2.0 s | 4.57% | 0.9 s |
| 50,000 | 2.21% | 1.0 s | 3.31% | 2.2 s | 2.28% | 1.1 s |
| 100,000 | 1.75% | 1.2 s | 2.58% | 2.5 s | 1.74% | 1.4 s |
| 316,000 | 1.14% | 2.8 s | 1.64% | 3.6 s | 1.12% | 2.7 s |
| 990,000 | 0.83% | 6.2 s | 1.01% | 7.4 s | **0.76%** | 6.6 s |

- Error is root mean squared percentage error. laGP's saved predictions in that repository average 4.7%, 2.7% and 2.1% at the
  first three sizes, with designs of 25 points rather than 50 and another input scaling.
- On 2,000 of the test runs at 990,000, R's laGP takes 7.8 ms (NN) and 15.5 ms (ALC) a prediction on 8 processes, against
  0.63 ms and 0.72 ms: 12x and 21x. No prediction differs by more than 1e-6 standard deviations.
- With R's defaults ALC does worse than NN here, in R as well as in Blood, because it reaches too far. It trusts one smooth
  surface over its whole pool of 1,050 candidates, and its furthest pick is typically 2 to 2.5 times as far as the 50th nearest
  point. Letting it choose only among the 100 nearest fixes that, and so, less well, does designing with a much shorter
  lengthscale. A larger nugget does not. The pool of 100 was chosen on 10,000 training runs held back from a fit to 980,000.
  It pays only with plenty of data: at 100,000 runs or fewer NN is as good or better.
- The global fit takes 2.7 s, or 10.6 s on one thread; laGP.jl finds the same mode in 8.0 s.

```sh
mkdir -p data/satdrag          # then put hstHe.dat there: its address is at the top of tools/satdrag.R
Rscript tools/satdrag.R prepare
blood build lagp.tools.satdrag.main --opt 3 -o bin/satdrag
./bin/satdrag data/satdrag
Rscript tools/satdrag.R race 990000 2000
julia --project=../examples tools/satdrag.jl
```

## Why not a search tree

Like laGP, this measures the distance to every training run for every prediction, which at 990,000 runs is some 85% of the time.
A k-d tree that finds the same points was tried and dropped: laGP has none, and what it buys depends on how many inputs matter.
Finding the 50 nearest of a million uniform points for 1,000 predictions, on 8 threads, fits included:

| Inputs | 2 | 4 | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Every point | 198 ms | 320 ms | 609 ms | 862 ms | 1408 ms | 2964 ms |
| Tree | 5 ms | 7 ms | 35 ms | 247 ms | 1242 ms | 6657 ms |

On the drag problem, with 8 inputs of unequal weight, it took the last line of the table above from 6.6 s to 0.9 s.

## Predictions that stay current

`aGP()` answers once. When another simulator run comes in, laGP starts over. `lagp.Live` instead remembers, for each location, the
points its design is chosen from. An arrival costs one distance to every location, and a refit only where it lands among those points.

```blood
let live = lagp.Live.new(data, xx, opts)?
let change = live.add(row, [z])?          // Change { added: 1, refitted: 0 }
let now = live.predictions()
```

10,000 locations of the drag problem on 8 threads, while its last 11,000 of 990,000 runs arrive:

| | NN | ALC, nearest 100 | ALC |
|---|---:|---:|---:|
| Starting over | 6.7 s | 7.9 s | 8.7 s |
| One arrival, mean | 0.28 ms | 0.43 ms | 4.6 ms |
| 99% of arrivals take less than | 1.0 ms | 1.0 ms | 33 ms |
| Refits per arrival | 0.48 | 1.0 | 10.5 |
| 10,000 arrivals in one call | 0.43 s | 0.66 s | 2.0 s |

- The predictions are those of starting over, to the last bit: none of the 30,000 differs. The tests hold it to that after every
  arrival, on data full of ties too. For this, neighbours are kept in a fixed order, by distance and then by age.
- The gain is the algorithm, not the language: C could do the same.
- If arrivals are spread like the `n` points before them, one refits about `locations * pool / n` locations, whatever the number of
  inputs. With 2,000 locations and 100,000 uniform runs (`bin/dims update`):

  | Inputs | 2 | 4 | 8 | 16 | 32 |
  |---|---:|---:|---:|---:|---:|
  | Refits per arrival | 1.02 | 0.98 | 1.06 | 1.00 | 1.05 |
  | One arrival | 0.21 ms | 0.15 ms | 0.17 ms | 0.16 ms | 0.21 ms |
  | Starting over | 146 ms | 121 ms | 163 ms | 235 ms | 520 ms |

- It is less of a bargain early on, when `n` is small, or when runs are aimed at the locations.
- The scaling of inputs and outputs and the start and bounds of the lengthscale stay as they were given. `lagp.tuned`, below, changes them.
- A `Live` has one owner. To read the map while it grows, use `lagp.explore`, below.

```sh
blood build lagp.tools.live.main --opt 3 -o bin/live
./bin/live data/satdrag          # about a minute
```

## A map that tunes itself

`lagp.tuned` wraps `Live` for data that keep coming. `Live` keeps its scaling and bounds for good; here they are learned again whenever
the data have doubled.

- **Scaling.** A separable GP on a sample of 1,000 finds how much each input matters, as in the drag study.
- **Trend.** The mean of that same GP may come first, with the local GPs fitting only what it leaves over. It stays if it predicts 500
  observations, each left out in turn, better than doing without.
- **Warp.** One scale for an input says it matters equally everywhere. A `Warp` instead stretches the parts of its range where the surface
  changes fast. The stretch is a sum of ten bell curves per input, learned from 2,000 observations as part of a GP on the warped inputs. It
  has to pass the same test as the trend, with a trend or without.
- **Intervals.** One arrival in ten is predicted before it is taken in. The last 500 misses set how wide a 95% interval has to be.
- **Swapping.** `follow` learns in a background task, on a copy, while the old map goes on. The new map then catches up and takes over.
  Between swaps the answers are still those of a fresh map, to the last bit. If a lesson fails, the old map stays.

Error, and share of the truth inside the 95% intervals, averaged over three starts, all with 100 neighbours. *Frozen* maps keep what they
learned at the start, and have neither trend nor warp. Errors are in percent of the surface's spread, or of the drag itself. The last two
error columns both learn from 2,000 observations, so the difference between them is the warp's own.

| Problem | Frozen | Relearned, trend allowed | From 2,000 | Warp allowed too | Warps kept | Intervals hold | By standard errors alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| Every input alike, 8 | 3.14% | 2.02% | 0.90% | 0.58% | 3 of 3 | 95% | 89% |
| 16 | 25.8% | 17.3% | 6.1% | 3.3% | 3 | 95% | 90% |
| 32 | 41.1% | 34.0% | 31.8% | 28.7% | 3 | 96% | 94% |
| Each half as important, 8 | 1.41% | 0.51% | 0.27% | 0.16% | 3 | 95% | 88% |
| 16 | 2.19% | 0.86% | 0.59% | 0.41% | 3 | 95% | 88% |
| 32 | 4.62% | 1.27% | 0.91% | 0.45% | 3 | 95% | 87% |
| Steep front, 8 | 35.0% | 34.1% | 35.1% | 34.1% | 0 | 96% | 94% |
| 16 | 55.9% | 52.9% | 53.2% | 52.1% | 1 | 96% | 95% |
| 32 | 64.6% | 60.8% | 59.4% | 58.4% | 3 | 95% | 92% |
| Hubble drag, 40,000 runs | 2.03% | 1.98% | 1.94% | 1.60% | 3 | 96% | 94% |
| Hubble drag, 320,000 runs | | | 0.82% | 0.73% | 3 | 95% | 94% |

The made-up surfaces go from 300 runs to 12,000, the last lesson at 9,600; the drag from 1,000 to 40,000, the last at 32,000, or from
5,000 to 320,000, the last at the end.

- The warp helps most where the surface is a sum of parts that each depend on an input or two. A front that cuts across all inputs
  is not that, and there the test mostly turns the warp down: used regardless in a trial, warps from 1,000 runs, without a trend, about doubled the error.
- On the drag every warp stretches the angle of the solar panels some four times as much in the middle of its range as at the ends.
- What a warp gains on the drag shrinks as data grow: 18% at 40,000 runs, 11% at 320,000.
- The choice rests on 500 observations. Close calls can go either way.
- Relearning pays when the first tuning had little to go on and the inputs differ in importance. On the drag it hardly matters: 1,000 runs
  had already found the scales.
- Where every input matters and there are many, or behind a steep front, the error stays large. The intervals say so.
- Intervals are honest for locations spread like the arrivals, on average over all of them, not at each. Runs that were chosen
  for being uncertain make them unreliable.
- 100 neighbours in place of 50 took the drag error at 990,000 runs from 0.84% to 0.61%, on 2,000 test runs, in 1.9 times the time.
- Streaming the drag at 100 runs a second into 500 locations, updates came 11 ms apart (median), and the same while a lesson ran; the lesson, begun at
  6,000 runs, took over at 7,807, some 20 seconds later. Without a warp to learn it takes about 4. An arrival refits `locations * 100 / n` places, so a small map with a fast feed can use up the processor, and then
  lessons are late.

The parts are known: warping the inputs ([Booth et al.](https://arxiv.org/abs/2305.19242) survey it), scaling by importance ([Wycoff et al.](https://arxiv.org/abs/2101.06296), [Katzfuss et al.](https://arxiv.org/abs/2005.00386)),
setting intervals by held-out misses ([Allison et al.](https://arxiv.org/abs/2306.14731) do it with one factor), and refitting only the queries an arrival
reaches ([Mouratidis et al.](https://cse.hkust.edu.hk/~dimitris/PAPERS/SIGMOD05-CPM.pdf), for neighbour lists). A search of the literature found nobody
combining them for local GPs, which does not prove that nobody has.

```sh
blood build lagp.tools.tuned.main --opt 3 -o bin/tuned
./bin/tuned made-up 16                       # some fifteen minutes; or 8, or 32; `only=4` runs the warped maps alone
./bin/tuned hubble data/satdrag 1000 40000
./bin/tuned live data/satdrag 3000 9000
```

## Choosing the next run

A map that updates in milliseconds can also say where it needs the next simulator run. `lagp.explore` keeps many simulators going
at once: whenever one finishes, the map takes the result in and sends that simulator to its least certain location. Results may come
back in any order, and anyone can read the latest map from a board meanwhile.

Whether choosing pays was tested on the drag problem: from 2,000 runs to 18,000, 100 at a time, with NN. There is no simulator
here, so the choosers pick among the 990,000 finished runs. Average error in percent over four different starts:

| Runs | 2,000 | 4,000 | 6,000 | 9,000 | 13,000 | 18,000 |
|---|---:|---:|---:|---:|---:|---:|
| **At the 5,000 places on the map** | | | | | | |
| Random order | 8.32 | 6.27 | 5.36 | 4.51 | 3.77 | 3.24 |
| Chosen for the map | 8.32 | 4.51 | 3.76 | 2.98 | 2.43 | **2.02** |
| Chosen all over | 8.32 | 5.23 | 4.57 | 3.96 | 3.54 | 3.13 |
| **At 5,000 other places** | | | | | | |
| Random order | 8.09 | 6.20 | 5.41 | 4.54 | 3.85 | 3.38 |
| Chosen for the map | 8.09 | 5.22 | 4.73 | 4.25 | 3.91 | 3.62 |
| Chosen all over | 8.09 | 5.26 | 4.60 | 4.05 | 3.61 | **3.24** |

- Where the map is, choosing reaches in about 7,800 runs the error that random order needs 18,000 for. **That is less than it looks.** With
  a simulator at hand, 5,000 more runs, one at each of the 5,000 places, would leave nothing there to predict: 7,000 in all.
  Steering by a fixed map makes sense only with far fewer runs than places.
- It is bought with the rest of the space, where such a map ends up worse than random order.
- "All over" compares 1,000 fresh candidates each round. It helps everywhere, but its lead shrinks from 15% at 4,000 runs to 4% at 18,000.
- Uncertainty has to be counted like the error that matters, here in percent of the drag. The first version ranked by the plain standard error.
  Chosen all over that way, the map beats random order in absolute error (3.35% against 3.56% of the mean drag, elsewhere) but loses in
  percentage error (3.84% against 3.38%). The switch was made after seeing the first results, so the ranking was tuned on this problem.
- The scale of each input comes from a fit to 1,000 runs that all the racers share.

**Choosing does not carry over to many inputs.** Growing from 1,000 runs to 6,000 on three made-up surfaces, choosing all over changes the
error by this much against random order. In brackets is random order's own error, in percent of the surface's spread, where 100 is no better than
guessing the mean. Averages of five starts (`bin/dims choose`), without rescaling the inputs:

| Inputs | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| Every input matters alike | +16% (0.03) | -27% (0.19) | -5% (7.8) | +4% (29) | +8% (46) |
| Each matters half as much as the last | +17% (0.03) | -22% (0.20) | -10% (8.6) | 0% (30) | -3% (46) |
| Two flat levels, a steep front between | -63% (0.24) | -33% (16) | +1% (41) | +1% (56) | +5% (66) |

It pays with few inputs and something local to find. By 16 inputs it does nothing or harm, and prediction itself is poor. What an arrival
costs does not depend on any of this, so `Live` is the part to rely on, and `explore` a convenience for keeping simulators busy.

In the live demo 32 pretend simulators take 50 to 250 ms a run. They feed the map 2,000 runs in 12 s, busy 80% of the time, while a
watcher reads it about 100 times a second. Reading typically takes well under 0.1 ms, and once took 14 ms. Slower simulators would idle less.

```sh
blood build lagp.tools.race.main --opt 3 -o bin/race
./bin/race data/satdrag map 0    # half a minute; also random, roam and roam-absolute, repeats 0 to 3
julia --project=../examples tools/race.jl                # needs all sixteen
blood build lagp.tools.explore.main --opt 3 -o bin/explore
./bin/explore data/satdrag
blood build lagp.tools.dims.main --opt 3 -o bin/dims
./bin/dims update
./bin/dims choose                # two to three minutes
```

## Many machines

`lagp.cluster` does the work of `aGP.parallel()` in R, without a master. A job is a directory that every machine can reach.
Its locations are cut into parts, and each worker claims a part, predicts it on all of its cores, saves it, and claims another.

| | laGP | here |
|---|---|---|
| Cores of one machine | OpenMP, each thread a fixed share | tasks that idle cores pick up |
| Many machines | a master sends each worker all the training data with every chunk | workers read the shared files once |
| Sharing out | chunks fixed beforehand, dealt in turn | whoever is free claims the next part |
| A machine dies | the call fails | another worker redoes its part, and finished parts are kept |

```sh
blood build lagp.tools.satdrag.main --opt 3 -o bin/satdrag
blood build lagp.tools.cluster.main --opt 3 -o bin/lagp-cluster
./bin/satdrag data/satdrag job /shared/job 250              # or write job.json and the .bin files yourself
./bin/lagp-cluster work /shared/job first                   # on every machine
./bin/lagp-cluster join /shared/job out.bin
sbatch --nodes=100 tools/cluster.sbatch /shared/job         # or all of it with Slurm
```

Tested with up to 8 workers on one M1 Pro, on 10,000 predictions from 990,000 runs:

- Every split into workers and threads gives the same bytes, also after killing two of four workers, or all of them and
  starting again.
- For 2,000 predictions with 8 single-threaded workers, `aGP.parallel` takes 15.1 s once its cluster is up. This takes 2.1 s,
  counting start-up and reading. One prediction differs by more than 1e-6 standard deviations (2e-4). It is a near tie: changing the
  last bits of its inputs moves R's own answer as much.
- One thread takes 24.5 s, two workers 13.0 s, four 8.4 s, eight 7.8 s; one worker with 8 threads takes 5.9 s. Most of the time goes
  to measuring distances, and the cores probably end up waiting for memory. Prefer one worker a machine: its threads share one
  copy of the data.

Not tested: more than one machine, Slurm, a network disk, or Linux. The Linux build compiles here but needs Linux libraries
to link, so build on the cluster. The shared disk must make "create if absent" atomic, as NFS 3 and later should.
A part should take a machine many seconds, so that claiming it costs nothing by comparison. At the end, idle workers repeat
the parts still being worked on, in case their owners died, which can add up to one part's time.

## Threads

- Predictions: `par_for_chunks_mut` gives each task a slice of the answers and its own buffers.
- The separable fit: covariance, Cholesky, inverse and gradient are split by rows into small tasks that idle cores steal,
  since rows differ in length and cores in speed.
- Nothing is shared but read-only data, so there are no locks, and answers are the same on any number of threads.

## Agreement with R

The tests compare predictions, lengthscales, Newton step counts and chosen designs with recorded R output.
Differences are typically 1e-9 or less. Two exceptions:

- When two candidates tie on ALC, or nearly so, rounding decides, and the designs can differ by a point.
  In one run of 100 locations this moved one prediction by 3e-5 standard deviations of the response.
- When Newton fails and Brent's search takes over, the likelihood is so flat that the lengthscale is only
  determined to about 1e-6.

## Layout

| File | Contents |
|---|---|
| `agp.blood` | `lagp.predict`, `Options`: the entry point |
| `cluster.blood`, `tools/cluster.blood`, `tools/cluster.sbatch` | one job shared by many machines: library, command line, Slurm script |
| `live.blood`, `tools/live.blood` | predictions kept current as data arrive, and their timing on the drag study |
| `warp.blood` | a smooth stretch for each input, learned with the derivatives of the likelihood |
| `tuned.blood`, `tools/tuned.blood` | a map that learns its own settings and checks itself, and what that is worth |
| `explore.blood`, `tools/explore.blood` | a map that steers its own simulators, and the live demo |
| `tools/race.blood`, `tools/race.jl` | does choosing the next run pay: the race, and its chart |
| `tools/dims.blood` | what the updates and the choosing are worth from 2 to 32 inputs |
| `files.blood` | reading and writing the `.bin` files |
| `design.blood` | nearest neighbours and the incremental ALC search |
| `reference.blood` | the ALC search as laGP's C code does it |
| `gp.blood` | the local GP: fit, likelihood, MLE, prediction |
| `gpsep.blood` | the full separable GP: fit, joint MLE of lengthscales and nugget, prediction |
| `simd.blood`, `linalg.blood` | kernels |
| `tools/bench.blood`, `tools/bench.R` | the race against R |
| `dense.blood` | Cholesky and inverse for large matrices, spread over the task pool |
| `tools/satdrag.blood`, `.R`, `.jl` | the Hubble drag study: emulate, prepare and race R, draw |
| `tools/hubble.blood` | the numbers behind the film in [`../hubble`](../hubble/README.md), which explains the drag study |
| `tools/chemical_yield.blood`, `tools/chemical_yield.jl` | the docs' chemical yield example, drawn beside laGP.jl's |

## Running it

```sh
cd blood
blood test
blood build lagp.tools.bench.main --opt 3 -o bin/lagp-bench
Rscript tools/bench.R            # under a minute; [N] [NN] [REPS] to change the size
```

To draw the chemical yield figures from both implementations into `data/chemical_yield/`:

```sh
mkdir -p data/chemical_yield
blood build lagp.tools.chemical_yield.main --opt 3 -o bin/chemical-yield
./bin/chemical-yield data/chemical_yield/run.json
julia --project=../examples tools/chemical_yield.jl data/chemical_yield/run.json data/chemical_yield
```

Add `exact` to both of the last two commands to pin the nugget near zero. The yield has no noise, and the search then
reaches the best point on the grid (95.81%) where the estimated nugget stops at 95.23%.
