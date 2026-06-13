# CFD + ML Study Notes
## Justin Hodges' Substack (AI in Engineering) & Cem Pekardan's Physics-AI Evaluation Map

**Date compiled:** 2026-06-12
**Sources:**
1. [Database of Code Benchmarks](https://hodgesj.substack.com/p/database-of-code-benchmarks) — Justin Hodges, PhD
2. [Physics AI Evaluation Map for Engineering Companies](https://cemsecondordernotes.substack.com/p/physics-ai-evaluation-map-for-engineering) — Cem Pekardan
3. [Justin Hodges' Substack archive](https://hodgesj.substack.com/archive) — all recent posts, summarized individually below

*Note: these are study notes written in my own words from the articles; some posts are partially paywalled, so those entries cover the publicly visible content.*

---

# PART 1 — Justin Hodges' Substack: "AI in Engineering, Physics, Aerodynamics"

A newsletter (7,000+ subscribers) sharing papers and runnable code for AI/ML applied to engineering: CFD, FEA, numerical methods, aerodynamics, turbulence modeling. The defining feature is **one-click Google Colab tutorials** for state-of-the-art surrogate models on real engineering datasets.

## 1.1 Database of Code Benchmarks (the hub post)

A curated, growing collection of executable tutorials pairing bleeding-edge ML surrogate models with public engineering datasets, all organized in Google Colab/Drive for one-click runs. Focus areas: CFD, mechanical deformation, physics-informed ML.

| Model family | Dataset(s) | Domain |
|---|---|---|
| Geometry Aware Operator Transformer | AirfRANS | RANS CFD over airfoils |
| Transolver / Transolver++ | HiLiftAeroML, DrivAerML (+ AdaField PIDA) | High-lift & automotive aero |
| AB-UPT (Anchored-Branch Universal Physics Transformer) | HiLiftAeroML, DrivAer | Point-cloud aero surrogates |
| NVIDIA DoMINO (PhysicsNeMo) | DrivAer, SimJEB jet-engine brackets | Automotive aero + structural |
| Mamba-family geometry models | ModelNet10 | Geometric learning / reconstruction |

**Why it matters:** these tutorials are the fastest way to baseline a modern architecture before committing to training on your own data. AirfRANS is the canonical entry-level RANS surrogate benchmark; DrivAer / DrivAerML / HiLiftAeroML are the reference datasets for predicting surface fields (pressure, wall shear) from geometry.

## 1.2 A Beginner's Tutorial: the HiLiftAeroML dataset (May 2026)

- **Dataset:** built on NASA's High-Lift Common Research Model (CRM-HL). **1,800 high-fidelity WMLES simulations across 180 geometry variants x 10 angles of attack**, open license. Contains: CSVs of integrated coefficients (CL, CD, CM) + design variables; boundary archives (~13 GB compressed/case); volume archives (~23 GB compressed/case); STL/STP geometry; wall-shear visualizations.
- **Model:** Transolver++ — a neural PDE solver for irregular, mesh-based data. Its "physics-attention" aggregates mesh points into learned physical states.
- **Two beginner workflows demonstrated:**
  1. **0D KPI surrogate** — predict integrated coefficients (CL, CD, CM) from design variables.
  2. **3D point-cloud surrogate** — predict scalar fields over sampled surface points.
- **Takeaway:** start small and Colab-compatible; accessibility over maximum accuracy; graduate from running notebooks to serious research projects.

## 1.3 Training an AB-UPT Point-Cloud Surrogate on HiLiftAeroML (May 2026)

- AB-UPT = **Anchored-Branched Universal Physics Transformer**, an architecture for point-cloud surrogates on aero data.
- Tutorial connects the AB-UPT paper to a real CFD dataset (sampled boundary data from HiLiftAeroML) with a companion Jupyter notebook.
- Explicitly framed as a learn-by-doing starter project, not publication-grade results. (Full results paywalled.)

## 1.4 Training DoMINO on Simulated Jet Engine Bracket Designs (May 2026)

- **DoMINO** (NVIDIA PhysicsNeMo): neural surrogate for **geometry-conditioned field prediction** — learns shape + position + simulation parameters -> physical response.
- **Dataset:** SimJEB — simulated jet-engine bracket designs with FE meshes and results. Deliberately modest subset: **30 training cases, 3 test cases**, runs on <10 GB VRAM, ~1 hour for 100 epochs on an entry-level GPU.
- Notable: adapts a tool built for aerodynamics to **structural mechanics** (surface displacement and stress from bracket geometry + load case) — the same model family crosses physics domains.
- **Takeaway:** geometry-conditioned surrogates are feasible at small scale; you don't need a datacenter to learn the workflow.

## 1.5 Literature Alert: AdaField (May 2026)

Transfer-learning architecture for **surface pressure fields across cars, trains, and aircraft**.

- **Problem:** neural surrogates trained on one geometry family / flow regime fail on others; data-rich domains (automotive) vs data-scarce domains (trains, aircraft).
- **Architecture (3 components):**
  1. **Point-Transformer backbone** — point-cloud surfaces -> per-node pressure coefficient.
  2. **Semantic aggregation** — smarter geometric downsampling via feature consolidation.
  3. **Flow-conditioned adapter** — parameter-efficient module to adapt to new flow regimes **without retraining the whole network**.
- **Strategy:** pre-train on large public automotive CFD data; fine-tune adapters on the scarce domain.
- **Physics-informed data augmentation** based on scale-velocity invariance of steady incompressible Navier-Stokes (see 1.6).
- **Takeaway:** transfer learning + physics-aware augmentation bridges the generalization gap when your own data is scarce.

## 1.6 Physics-Informed Trick for ML Surrogates — PIDA (Jun 2026)

The single most directly reusable idea in the archive: **Physics-Informed Data Augmentation (PIDA)**, lifted from the AdaField paper and transplanted onto a different model (method transfer).

- **The invariance (steady incompressible flow):**
  - geometry: x -> x / c
  - velocity: v -> c * v
  - pressure coefficient: **Cp unchanged**
- You can generate physically valid training variations **for free** — no new CFD runs — by jointly scaling geometry and velocity. Equivalent to exposing the model to dynamic similarity.
- **Tutorial implementation:** Transolver++ on DrivAerML boundary-surface data (.vtp from Hugging Face) -> preprocess to 128k surface points per case -> **geometry-holdout split** (~50 training cases, 5 diverse eval cases) -> train baseline vs PIDA-augmented model; during PIDA training, random scale factors transform coordinates and velocities while Cp targets stay fixed.
- **Takeaways:**
  1. Physics invariances = free, principled data augmentation.
  2. Use **geometry/condition-holdout splits**, never random point splits (leakage).
  3. Good ideas transfer between architectures — the augmentation isn't tied to AdaField's own network.

## 1.7 Learning the Fidelity Gap: Physics-Informed Graph AI for Marine Propellers (Jun 2026)

Paper by Hubbard et al.: "Fidelity Scaling via Physics-Informed Graph Learning for Marine Propeller Blades."

- **Problem:** high-fidelity cavitating-flow simulations are too expensive for design exploration. Two gaps bridged: non-cavitating -> cavitating physics, and coarse -> fine mesh resolution.
- **Method:**
  - Blade surface as a graph (mesh points = nodes).
  - **UV parameterization** — unfold the blade into 2D surface coordinates, giving coarse and fine meshes a shared reference frame.
  - **Cross-attention decoder** with geometric distance kernels in UV space -> surface-aware coarse-to-fine transfer; predicts at **arbitrary UV locations** (discretization-independent output).
  - **Key physics-informed input: the cheap, coarse, non-cavitating pressure field.** The model learns the cavitation-driven *correction*, not the field from scratch.
- **Data:** ~366,000 graph samples across thousands of propeller variants, operating conditions, cavitation numbers, wake fields, blade positions.
- **Results:** physics-informed beats geometry-only consistently (MSE/MAE/R2); much better data efficiency; better accuracy at pressure peaks and low-pressure leading-edge zones; better integrated thrust coefficients.
- **Takeaways for surrogate builders:**
  1. **Feed low-fidelity solver outputs in as features** — don't learn everything from geometry.
  2. Geometry-aware representations (surface parameterization) beat naive interpolation.
  3. Make outputs discretization-independent.
  4. **Validate on integrated physical quantities** (thrust, lift, dP), not just field error.
  5. Staged workflows: cheap solve + learned correction -> explore widely, then validate winners with high fidelity.

## 1.8 The Next AI Architecture Movement for SciML? Neural-Schwarz Tiling (May 2026)

- **NEST idea:** instead of one global neural surrogate per problem, train **compact local solvers on tiny voxelized patches (3x3x3 voxels)** and reassemble them over any domain with classical **Schwarz domain decomposition / multigrid coupling**.
- Pipeline: geometry -> overlapping subdomains -> tile-local neural solvers -> Schwarz/multigrid coupling -> global assembly -> neural field decoder -> outputs (forces, moments, uncertainty, gradients).
- **Why:** global surrogates work beautifully *inside* a known distribution but strain under arbitrary geometry, high-resolution meshes, and few expensive simulations. Local tiles are reusable across unseen geometries, scale to high resolution, and are data-efficient.
- **Thesis:** the future is "a system" — tiled neural local solvers + classical coupling — not a single monolithic foundation model.

## 1.9 Literature Review: SciML Surrogates in CFD/FEA (Apr 29 - May 13, 2026)

Three papers highlighted:

- **AeroJEPA** — paradigm shift: predict a *flow latent* from a *geometry/condition latent* (with optional continuous decoding) instead of mapping geometry directly to full CFD fields. The latent space gives semantic structure useful for interpolation, optimization, concept arithmetic.
- **RETO** — rotary positional encoding added to transformer operators; measurable gains over the Transolver baseline on DrivAerML (automotive aero).
- **LESnets** — embeds LES equations and wall-model constraints into a factorized Fourier Neural Operator; **no labeled trajectory data needed**, cutting training-data requirements for wall-bounded turbulence.

Overarching theme: **geometry as a central design object**, not a peripheral variable.

## 1.10 Literature Review: The Best ML Models for Learning Geometry (May 2026)

(Partially paywalled.) Frames *why* geometry-learning models matter for industrial ML, where surrogates must handle complex, large, irregular geometries (turbine blades, automotive components):

- **Inverse design** — what coordinates achieve a performance target
- **Uncertainty quantification** — distinguishing similar geometries
- **Optimization** — generating candidate designs
- **Sensitivity analysis** — which region of a shape drives performance
- **Denoising / reconstruction** — messy 3D scans -> CAD-quality models

Mentions the lineage from the "old-school PointNet++ family" to current bleeding-edge models; a code tutorial followed (1.11).

## 1.11 Tutorial: Reconstruction with Mamba-family Geometry Models (May 2026)

- Uses ModelNet10 toilet models: **compress a point cloud to a latent, reconstruct it, and visually inspect** whether bowls/tanks/seats/proportions survive.
- Insight: reconstruction quality is a more interpretable test of geometric understanding than classification accuracy.
- 5 models compared (details paywalled), Mamba family featured.

## 1.12 Zero to Hero: Benchmarks/Datasets for Robotics (May 2026)

Adjacent to CFD but on-theme for *physical AI evaluation*: six benchmarks (VANTAGE-Bench, Artificial Analysis Image-to-Video, PAI-Bench Image2Video, RBench-V, Physics-IQ, RoboLab) testing whether models understand **state, motion, contact, causality, uncertainty, and action** — physical reasoning, not just realistic-looking output. Same evaluation philosophy as Pekardan's map: measure what the model actually gets right physically.

## 1.13 Literature Review: May 13-26, 2026

12 new ML-in-CFD publications reviewed (content paywalled; listed for completeness).

---

# PART 2 — Cem Pekardan: Physics AI Evaluation Map for Engineering Companies

A framework for evaluating AI simulation tools with rigor instead of marketing. The core reframe: stop asking *"does it replace simulation?"* and ask *"what's the evidence level, the validity envelope, and the ready use case?"*

## 2.1 The seven categories of physics-AI products

1. **GPU-accelerated platforms** — speed up *classical* solvers via hardware/cloud. Value = throughput. Risk: confusing faster simulation with a validated AI surrogate.
2. **Simulation-data / model-factory platforms** — generate datasets, train surrogates, deploy for **known design families** (heat sinks, cold plates, brackets). Risk: assuming generalization beyond training scope.
3. **Neural surrogate models** — map geometry/BCs to outputs (temperature, stress, drag). Strong for design sweeps. **Pitfall: low average error masks local failures** (hot spots, stress concentrations).
4. **Physics foundation models** — neural operators + physics-informed training aiming at broad generalization. Risk: the label overstates external validation; demand demonstrated transfer to untested domains.
5. **Engineering copilots** — setup, documentation, result search, reporting. Real value in workflow friction and knowledge reuse; **not** validated physics.
6. **AI design optimization** — search design spaces with surrogates / generative geometry. Strongest in bounded families (heat sinks, cold plates, HVAC ducts). **Critical risk: optimization amplifies model error** by exploiting it at edge cases.
7. **Digital twins** — simulation + sensor data + ML for operational prediction (data centers, asset monitoring). Risk: operational data differs from design simulations; rare events break models.

## 2.2 Marketing-claim decoder

| Claim | The question to ask |
|---|---|
| "CFD in seconds" | Full workflow time or inference only? What accuracy trade-off? |
| "No meshing" | Geometry still gets a numerical representation — what replaced the mesh? |
| "Arbitrary geometry" | Usually a bounded design family. Show out-of-distribution topology tests. |
| "Engineering-grade accuracy" | For which decision, output, tolerance, safety margin? |
| "1000x faster" | Faster than what baseline? Often AI inference vs full solver wall time. |
| "Foundation model" | Show transfer evidence across untested physics regimes. |

## 2.3 Evidence maturity levels (1-6)

1. Demonstration claims only
2. Internal validation on selected cases
3. Public benchmarks with solver details disclosed
4. **Blind validation on unseen customer cases** <- serious evaluation starts here
5. Uncertainty quantification + fallback mechanisms
6. Production deployment with governance and monitoring

## 2.4 Use-case readiness

- **High:** setup/reporting assistance; early design exploration; hybrid AI + classical workflows
- **Medium-high:** design-space optimization within known families; electronics cooling; data-center airflow; cold-plate optimization; external-aero concept *ranking*
- **Medium/lower:** battery thermal screening; turbomachinery (operating-map sensitivity); fatigue/fracture/crash (failure modes are complex and local)
- **Low:** certification-grade validation replacement; "arbitrary CAD + arbitrary physics + instant results"

## 2.5 Red flags vs green flags

**Red flags**
- "Arbitrary geometry" with no out-of-distribution topology testing
- Scalar metrics only — no local field error
- No hot-spot accuracy (thermal) / no stress-concentration accuracy (structural)
- Missing uncertainty quantification or boundary-condition details
- No discussion of failure cases

**Green flags**
- Clear validity envelope, blind benchmarks
- Field-level validation including critical regions
- Out-of-distribution testing
- Uncertainty estimates calibrated against actual error
- Explicit acknowledgment of limitations
- Hybrid fallback to classical CFD/FEA or physical testing
- Transparent end-to-end timing

## 2.6 Recommended adoption path

1. Workflow assistance (setup, search, documentation)
2. Design exploration (ranking concepts, narrowing search)
3. Hybrid optimization with classical validation
4. Monitored production use within known envelopes
5. Validation replacement only in narrow, extensively validated cases

**Core takeaway:** near-term value is AI for exploration, optimization, and uncertainty-aware screening — **with classical solvers and testing remaining the validation backbone** for high-risk decisions. Replace vague universality claims with precise validity envelopes, evidence levels, and use-case boundaries.

---

# PART 3 — Cross-cutting lessons from both authors

1. **Hybrid beats replacement.** Both authors converge: surrogates explore and screen; classical solvers validate. (Pekardan's adoption path; Hodges' fidelity-gap and NEST posts.)
2. **Exploit physics for free data.** Invariances (PIDA scale-velocity), low-fidelity solutions as inputs (propeller paper), and equation constraints (LESnets) all reduce how much expensive CFD you need.
3. **Split by simulation/geometry, never by point.** Random point splits leak; every serious tutorial holds out whole cases or geometries.
4. **Field-level error in critical regions, not just averages.** Low mean error can hide failures exactly where engineering decisions live (peaks, hot spots, concentrations).
5. **Validate integrated quantities.** Predicted fields must reproduce the forces/coefficients/pressure drops that drive decisions.
6. **State your validity envelope and test OOD deliberately.** "Works" means "works within a documented input range, with known behavior outside it."
7. **Uncertainty quantification is the gateway to trust** (Pekardan level 5; GP surrogates and NEST's uncertainty outputs).
8. **Optimization amplifies surrogate error** — always re-simulate optimized candidates.
9. **Start small and runnable.** Hodges' whole catalog is built on modest, Colab-sized versions of big ideas (30 training cases for DoMINO; small Transolver++ on HiLiftAeroML).

---

# PART 4 — Assessment of our CFD-ML pipe-flow project against these notes

**The project:** ANSYS Fluent laminar pipe flow (water, R = 0.025 m, L = 1.0 m, Re ~ 360 baseline), three-phase ML plan: (1) single-snapshot field reconstruction, (2) velocity -> dP scalar surrogate (GP, LOOCV), (3) parametric field surrogate (x, y, z, r, V) -> (W, P) across a 20-point Fluent journal sweep, validated on held-out whole simulations and against Hagen-Poiseuille.

## 4.1 Already in line with the sources

| Practice in our project | Source it matches |
|---|---|
| Fluent generates data, surrogate predicts, physics law cross-checks | Hybrid workflow — Pekardan's #1 recommendation, Hodges throughout |
| Phase 2 = 0D KPI surrogate, Phase 3 = field surrogate | Exactly the two workflows in the HiLiftAeroML beginner tutorial |
| Whole-simulation holdout in Phase 3 ("random cell splits would leak") | Geometry/condition-holdout splits in the PIDA tutorial |
| Gaussian Process with uncertainty for the small-data Phase 2 | Pekardan evidence level 5 (UQ); classic small-data practice |
| Judging U, V targets as physically unlearnable noise | "Judge each target against what is physically learnable" — same spirit as validating against physics |
| Engineered `radius` feature; Hagen-Poiseuille as sanity check | Physics-aware features / validate on integrated quantities |
| Laminar envelope documented (Re < ~2300, V = 0.005-0.05 m/s) | Validity envelope thinking |
| Small, cheap, runnable first; staged phases | Hodges' start-small philosophy |

**Verdict: the project's *methodology* is genuinely in line with what both authors preach.** For a single-geometry, one-parameter laminar case, RF + GP are appropriate tools — the sources would *not* tell you to jump to Transolver here.

## 4.2 Improvements the sources suggest (ordered by value/effort)

1. **Finish the sweep.** `sweep/doe_results.csv` has 15 of 20 points (crash at point 16); the journal is resumable. Incomplete data before anything else.
2. **Check the physics deviation that's already in the data.** dP/V rises from ~23 (V=0.005) to ~37 (V=0.038) — *not* the constant slope Hagen-Poiseuille predicts. This is real physics: entrance length L_e ~ 0.05 Re D; above V ~ 0.015 m/s the development length exceeds the 1 m pipe, so dP includes growing developing-flow losses. Document this instead of expecting a straight line — it is exactly the "validate against physics and understand disagreement" lesson. A surrogate trained on this data is fine; the *Hagen-Poiseuille check* needs the caveat.
3. **Report field-level error in critical regions, not just global R2** (Pekardan red flag: scalar metrics only). For pipe flow: near-wall velocity gradient (wall shear), centerline peak velocity, and the entrance region. Add a per-region error breakdown to the Phase 3 notebook.
4. **Add deliberate OOD tests.** Evaluate the Phase 3 surrogate at velocities outside [0.005, 0.05] and show where it degrades; state the envelope explicitly in the notebook output.
5. **Use the PIDA idea — and its caveat.** Steady incompressible pipe flow has exact dynamic similarity: in nondimensional form (Re, Cp, r/R, z/D) the whole 1-D sweep collapses toward a family of solutions. Two consequences:
   - **Augmentation:** scale-velocity transformed copies of existing snapshots = free training data for the field surrogate.
   - **Honesty check:** nondimensionalizing reveals how low-dimensional the problem really is — a good exercise before claiming the surrogate "learned" anything deep.
6. **Add UQ to Phase 3.** Phase 2's GP has it; Phase 3's random forest can report ensemble variance per prediction (trivial: per-tree spread), or fit a GP on POD coefficients. Calibrate it against actual held-out error (Pekardan green flag).
7. **Multi-fidelity next step (propeller-paper pattern).** The walkthrough already lists "train on coarse cells, predict the rest." Stronger version: run the sweep on a *coarse* mesh too, and train a model that takes the coarse solution as input and predicts the fine-mesh field — the fidelity-gap method at toy scale.
8. **When a second parameter is added (diameter/viscosity), revisit architecture.** Varying geometry is the point where the sources' geometry-aware models (point-cloud / operator-style) start paying off; benchmark first on a free Colab tutorial (AirfRANS + Geometry Aware Operator Transformer) before building one here.
9. **If the surrogate ever drives optimization** (e.g., choose velocity/diameter to hit a dP target), re-simulate the optimum in Fluent — optimization amplifies surrogate error.
10. **Self-assess evidence maturity honestly.** Today the project sits at Pekardan level 2 (internal validation on selected cases). Items 3, 4, and 6 above are what move it to level 4-5 practice: blind holdouts, documented envelope, calibrated UQ.

## 4.3 Bottom line

The project is methodologically sound and follows the same playbook the sources recommend — hybrid CFD+ML, holdout-by-simulation, physics cross-checks, GP uncertainty on small data. The gaps are about **evaluation depth, not approach**: finish the sweep, explain the dP nonlinearity (entrance effects) rather than expecting Hagen-Poiseuille, add region-wise field errors, explicit OOD limits, and UQ on the field surrogate. The cheapest big win borrowed from the articles is PIDA-style nondimensional augmentation, and the most instructive next experiment is the coarse-to-fine multi-fidelity surrogate.
