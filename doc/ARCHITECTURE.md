# BlitzGS Architecture

The architecture preserves historical algorithm iterations and external model
contracts. It intentionally does not preserve obsolete Python import paths or
legacy tuple/dictionary adapters.

## Runtime Flow

```text
train.py
  -> training.engine
  -> scene.manager + scene.sampling
  -> workload registry
  -> distributed renderer registry
  -> loss computation
  -> culling / gradient-sync / redistribution registries
  -> reporting + checkpoint
```

## Ownership

- `training/` owns orchestration, batches, training-only losses, and reporting.
- `scene/manager.py` owns scene loading; `scene/sampling.py` owns camera sampling;
  `scene/gaussian_model.py` owns Gaussian parameters, geometry, and optimizer state.
- `scene/culling.py` owns culling iterations and importance metrics.
- `scene/distribution.py` owns gradient synchronization and redistribution
  iterations.
- `gaussian_renderer/pipeline.py` owns renderer implementations and native
  renderer result contracts.
- `gaussian_renderer/workload/strategies.py` owns historical workload strategies
  and schedulers.
- `utils/runtime_context.py` is the sole owner of mutable process-local runtime
  state. It is constructed at startup and passed explicitly.
- `utils/config_io.py` safely reads and writes the single canonical `cfg_args`
  representation.

## Algorithm Registries

The registered historical implementations are:

- workload: `uniform`, `dynamic_adjustment`, `grid`, `final`;
- workload schedulers: `adaptive_history`, `final`;
- single-view renderers: `standard`, `importance`, `simplified`;
- distributed renderers: `distributed_final`;
- culling: `intersection_sampling`, `intersection_preserving`;
- importance metrics: `outdoor`, `indoor`;
- gradient synchronization: `dense`, `sparse`, `fused_dense`, `fused_sparse`;
- redistribution: `no_redistribute`, `random_redistribute`.

Registries reject duplicate names and report the complete set of valid names for
unknown selections. Existing CLI selectors resolve into these registries. An
algorithm without a CLI selector remains callable directly through its registry.

## Stable External Contracts

- Existing CLI flags and defaults remain stable.
- The canonical dataset contract remains stable.
- Checkpoint tuples, PLY fields, and output directory layout remain stable.
- Refactors must preserve mathematical behavior, random-call order, and
  distributed collective order unless an algorithm change is explicitly intended.

Python module paths and internal function signatures are not compatibility
interfaces. Internal callers use native dataclasses and explicit context instead
of legacy payload conversion or mirrored global state.
