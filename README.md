# Recovering a Titan column from camera images

**ER-Clanker · Microscopy Hackathon 3 · Challenge 2.4 · L1, L2 and L3**

**[Inside a virtual Titan](video/ER-Clanker_MLM3_2.4_Titan-Column.mp4)** · [Download MP4](https://raw.githubusercontent.com/ER-Clanker-for-MicroscopyHackathon3/MLM3-2.4-Titan-Column/main/video/ER-Clanker_MLM3_2.4_Titan-Column.mp4) · [English subtitles](video/ER-Clanker_MLM3_2.4_Titan-Column.srt) · 2:00 · 1080p · English narration (Kokoro)

The video shows how a second projection resolves an ambiguous focus and
how we fit the column across multiple images. The scores shown are from
local development simulations, not the organizers’ evaluation.

A strong, narrow magnetic field and a weaker, broader field can focus a beam
onto nearly the same spot. We change which lenses are active, steer the beam
and compare how the camera responds. The same [entry point](solve.py)
fits all three levels with our v6 optical solver using [TemGymCore](https://github.com/TemGym/TemGymCore)
and [JAX](https://github.com/jax-ml/jax). No network weights, training data,
stored observations or runtime downloads are needed.

## Run as the organizers do

Follow the [official environment and interface](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3#submission-and-scoring).
Start in this repository's root in a fresh **Python 3.12** environment.
The organizers provide the evaluation-day versions of EDMORE and
MLM3_Challenges with their dependencies, including the importable
`tem_twin3.column_oracle` client. Install this entry's additional packages
**before** going offline.

```sh
python -m pip install -r requirements.txt
python -m pip check
python check_setup.py
```

The install step requires Git and access to GitHub and the Python package
index. It builds TemGymCore from revision [`702b520`](https://github.com/sk1p/TemGymCore/tree/702b52031e3542335a8084fa81b4584de5714b1c) (branch `titan_gpu_opt` of a fork). On Linux x86-64 it
installs the CUDA 12 extra for JAX. A compatible NVIDIA GPU and driver are
recommended. JAX can also run on CPU, but we have not established that a
complete CPU fit will finish within the time limit. Check the device with
`python -c "import jax; print(jax.devices())"`. On a host without a usable
NVIDIA GPU, JAX may print a CUDA initialization error to stderr and then
continue on CPU. If the device check exits successfully and lists a
`CpuDevice`, the CPU backend is working. For a deliberate CPU-only check
in Bash, set `export JAX_PLATFORMS=cpu` in that shell.

The organizers start the HTTP server in a separate process. With the
matching server running, their command for a practice example is

```sh
python solve.py --level L3 --seed 3 --url http://127.0.0.1:8790 --out L3_3.json --team "ER-Clanker"
```

Substitute the assigned level, seed, endpoint, output path and team. Use a
fresh output path for each run. The server selects the instrument.
The submission uses the public column client over HTTP. It does not choose
per-image seeds. Do not retry a charged session.

**Check the final status on stdout.** A completed fit prints `"status": "ok"`.
Before the first exposure the program writes a nominal fallback, then
updates its acquisition charge. If the fit cannot be accepted, the file
may contain that fallback even when the process exits with code zero.
The solver reserves time inside the 5,400-second server limit by using a
4,800-second internal budget. An accelerator operation can outlast that
budget. The server's charge is authoritative if a reply is lost.

## Tested hardware and operating systems

**For a timed run, use Linux and a recent NVIDIA GPU.** We recommend
a GH200 or comparable accelerator. The RTX 3090 is the lowest GPU on
which we timed a complete L3 fit. Verify that JAX lists a CUDA device
**before** contacting the server.

On a shared RTX 3090 with 24 GB of VRAM, we ran the same L3 practice
case twice, each time with an empty JAX cache. With the [GPU ray-map
optimization](https://github.com/TemGym/TemGymCore/pull/28) pinned here
(`2accb0b`), the solver took 3,416 s, leaving 1,384 s before its cutoff.
With the earlier `5023216` it took 4,721 s. Both runs used 88 images
and returned the same 52 labels. Relative differences in estimates and
uncertainty widths were below 3 × 10⁻¹¹. This single unscored comparison
does not establish a minimum GPU specification or a CPU speedup.

| Environment | Earlier checks with TemGymCore `5023216` |
|---|---|
| GeForce RTX 3090 Ti, 24 GB VRAM, Ubuntu 22.04 on WSL2, Windows 11 host | L1, L2 and L3 completed in 1,904 / 3,136 / 4,168 s on the solver clock. The GPU runs were in Linux, not native Windows. |
| NVIDIA GH200, 144 GB, Linux Arm64 | 64 tests passed, including the numerical gradient check. The test environment also installed `jax[cuda13]==0.10.2`; the CUDA 12 rule in requirements.txt applies only to Linux x86-64. |
| Linux x86-64 CPU | Setup, schedules and HTTP interface checks passed. No complete CPU-only fit has been timed within the challenge limit. |

The timings used the same solver and HTTP adapter as this release.
The tests on different GPUs had different cache conditions. The
test suite alone does not run a full inversion. JAX falling back to
CPU changes the compute device; the solver keeping a nominal JSON
instead of a fit is a separate failure mode. If an accelerator is
expected but only a CPU is listed, fix the JAX installation first.

## Measurements and interpretation

| Level | What is estimated | Quantities | Images | Weighted acquisitions |
|---|---|---:|---:|---:|
| [L1](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L1) | Projection optics | 18 | 36 | 13.528 |
| [L2](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L2) | Also objective and condenser optics | 33 | 60 | 25.960 |
| [L3](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3) | Full column and magnetic hysteresis | 52 | 88 | 45.299 |

These are planned counts before dark-frame retries. The charge depends on
exposure and detector binning. The L3 schedule uses about **1.51% of the
3,000-unit acquisition budget**. This percentage measures cost. The challenge
scores the estimates separately, weighting accuracy by 60% and uncertainty
intervals by 40%. The JSON `acquisitions` field reports the actual weighted
charge. Raw frame counts appear in the terminal summary.

1. Beam motion and spread constrain focusing. A grid and diffraction spots
   give length and angle references. At L2 and L3 we switch off condenser
   lens C3 to isolate the projection optics, then fit C3 separately.
2. We screen starting points with beam moments. Differentiable ray maps
   predict images and beam current. We refine lens groups and compare
   restarts on the same 64 × 64 pixel regions, relative log current and
   prior penalties. At L3 the upper-column fit is held fixed downstream.
3. Each JSON estimate contains a value and a one-standard-deviation width.
   The width divided by its prior scale determines the label. Below 0.10
   is `well`, from 0.10 to below 0.50 is `coarse`, otherwise `not`.

**Limitations.** L3 approaches the same excitation from opposing directions
to probe magnetic hysteresis. We use the public simulator's positive hysteresis
bounds of 0.0005–0.005 and add a quadratic penalty centred at 0.00275.
The fine fit assumes a relative log-current error scale of 150 parts per
million. Neither assumption is an instrument calibration. Field centres
can differ from mechanical positions. Local sensitivities miss competing
solutions and upstream uncertainty, so some intervals can be too narrow.
Real instruments would require independent checks of current noise,
drift and predictions at new settings.

## Reproduce the checks

Outside the judging environment, follow the [organizers' setup](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3#setting-up)
first. For a local practice run on Linux, put the two upstream checkouts
beside this repository. In each shell with the environment active, set

```sh
export EDMORE="$PWD/../EDMORE"
export PYTHONPATH="$PWD/../MLM3_Challenges:$EDMORE/vendor/talos-twin:$EDMORE/vendor/emtwin"
```

Run the install and setup commands above. The setup check verifies file
hashes and all three schedules without starting a server. The full test
suite includes a computationally expensive numerical derivative test on
a simulated nominal column. The optional budget check starts local servers
and deliberately tests fallback handling with two images per level.

```sh
python -m pytest -q -rs tests
python checks/http_budget_smoke.py --practice-budget-test
```

For a complete local practice run, start this server in one shell, then
run the example `solve.py` command in another. Score only practice outputs
with the official tool after checking the final status.

```sh
python -m tem_twin3.column_oracle.server --level L3 --seed 3 --budget 3000 --time-limit 5400
# In the client shell after solve.py has finished
python -m mlm3.column_oracle.score L3_3.json
```

## Contributors and licence

- **Alexander Clausen** (Ernst Ruska-Centre, Forschungszentrum Jülich GmbH) — independent mathematical and code review, machine
  learning experiments and TemGymCore performance work.
- **David Landers** — differentiable Titan optics, staged inversion,
  simulation studies and the HTTP interface.
- **Benjamin Zingsem** (Ernst Ruska Centre, Forschungszentrum Jülich) — project coordination, scientific direction,
  experimental design and evaluation of the physical and ML approaches.

We thank the team members who reviewed the scientific interpretation and
presentation. OpenAI Codex and Anthropic Claude Code assisted with software,
experiments, review and documentation. The challenge was developed by
Christoph Koch, Manish Kumar and Meng Zhao. See [NOTICE](NOTICE) for the
upstream projects and [LICENSE](LICENSE) for GPL-3.0-only terms.
