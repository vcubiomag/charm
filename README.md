# CHARM

A port of CHARM, the head-model pipeline of [SimNIBS](https://github.com/simnibs/simnibs), that runs in a fraction of the time and memory on the CPU alone.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/benchmark-dark.svg">
  <img alt="Run time and peak memory of this port and SimNIBS 4.6 on the ernie head" src="docs/benchmark-light.svg">
</picture>

|             | SimNIBS 4.6 | This port | Change      |
| ----------- | ----------- | --------- | ----------- |
| Run time    | 35.1 min    | 1.9 min   | 18x faster  |
| Peak memory | 10.0 GiB    | 5.8 GiB   | 1.7x lower  |

Full pipeline on the SimNIBS `ernie` example (T1 and T2), median of 3 runs, all 32 threads of a Ryzen 9 9950X3D, CPU only.
Peak memory is the most memory held by all processes of the run at once.

## Changes from SimNIBS

- Faster SAMSEG segmentation from an optimized bundled build
- Native code in place of the slowest NumPy paths
- Parallel remeshing with [tetmorph](https://github.com/srimanachanta/tetmorph) in place of MMG
- Faster CGAL meshing
- A [cyclopts](https://github.com/BrianPugh/cyclopts) command line
- Atlases stored as HDF5 for a smaller wheel
- One self-contained wheel per platform

## Install

Download the wheel for your platform and Python version from [releases](https://github.com/vcubiomag/charm/releases) and install it with pip. Wheels are built for Linux (x86_64) and macOS (arm64), Python 3.11 to 3.14.

```sh
pip install charm-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl
```

## Usage

```sh
charm ernie ernie_T1.nii.gz ernie_T2.nii.gz
```

Results go to `m2m_ernie/`, with a report in `m2m_ernie/charm_report.html`. Run `charm --help` for every option.

## Citation

Cite the original authors:

```bibtex
@article{PUONTI2020117044,
  title = {Accurate and robust whole-head segmentation from magnetic resonance images for individualized head modeling},
  journal = {NeuroImage},
  volume = {219},
  pages = {117044},
  year = {2020},
  issn = {1053-8119},
  doi = {https://doi.org/10.1016/j.neuroimage.2020.117044},
  url = {https://www.sciencedirect.com/science/article/pii/S1053811920305309},
  author = {Oula Puonti and Koen {Van Leemput} and Guilherme B. Saturnino and Hartwig R. Siebner and Kristoffer H. Madsen and Axel Thielscher},
}
```
