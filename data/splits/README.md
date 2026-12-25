# Splits

File lists used in the experiments: file names, listed per class, with the original order preserved.

- `N_ref.txt`, `N_seed.txt`, `N_in.txt`, `A_gen.txt`, `A_test.txt`
- `partition.json`: the same lists with relative paths (for example `train/premium/529.jpg`).
- `generation_manifest.json`: the 1,990 (normal image, reference defect, reference mask, target mask) tuples shared by all generators. It is created by `01b_prepare_generation_inputs` with `default_rng(777)`.

The order of `N_ref.txt` matters, because the nested reference sets are taken from the start of a seeded permutation of this list. `notebooks/01_data_partition` rebuilds the partition with seed 42 and checks that it is identical to these files.
