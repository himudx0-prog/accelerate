# Micro-benchmarks

CPU benchmarks of the code that Accelerate runs on every step or when loading a big model:

- `test_operations.py`: nested-batch utilities (`send_to_device`, `convert_to_fp32`, `concatenate`, ...).
- `test_data_loader.py`: iterating prepared data loaders, `skip_first_batches` and `BatchSamplerShard`.
- `test_big_modeling.py`: `init_empty_weights`, device map planning (`infer_auto_device_map`,
  `get_balanced_memory`, `compute_module_sizes`), `load_checkpoint_in_model` and an offloaded forward pass.
- `test_accelerator.py`: `Accelerator.prepare`, a training step with gradient accumulation and `gather_for_metrics`.

They use small inputs so that the time is spent in Accelerate rather than in PyTorch kernels. The device map
benchmarks use a 7B-like model on the `meta` device, so they need no memory for the weights.

They are written with [`pytest-codspeed`](https://codspeed.io/docs/reference/pytest-codspeed) and run in CI by
the [CodSpeed workflow](../../.github/workflows/codspeed.yml), which reports performance changes on each pull request.

## Running

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[test_prod]" pytest-codspeed

# Check that the benchmarks run, without measuring
python -m pytest benchmarks/micro

# Measure them
make benchmark
```

To measure them the way CI does, with the CodSpeed CPU simulation, install the
[CodSpeed CLI](https://codspeed.io/docs/cli) and run:

```bash
codspeed run -m simulation -- make benchmark
```
