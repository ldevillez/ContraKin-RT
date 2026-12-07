# ContraKin-RT

[![DOI](https://zenodo.org/badge/1149863443.svg)](https://doi.org/10.5281/zenodo.18509311)

This repository contains the code for the paper "Real-Time Estimation of Contralateral Hip Kinematics Across Standing, Walking, and Transitions" (submitted).

**Authors:** Louis Devillez and Renaud Ronsse

The code estimates the kinematics of a hip joint based on the kinematics of the contralateral leg using:
- **CLME (Complementary Limb Motion Estimation)** ([paper](https://ieeexplore.ieee.org/abstract/document/4668434))
- **AO (Adaptive Oscillators)** ([paper](https://ieeexplore.ieee.org/abstract/document/6428719))

## Folder Structure
- `datasets/`: Contains the datasets used for evaluation.
- `src/`: Contains the source code for the project.

## Datasets
The datasets used for evaluation are stored in the `datasets/` folder.
The code is made to interface directly with the Devillez dataset: `Devillez, Louis; Ronsse, Renaud, 2026, "IMU-Based Lower-Limb Kinematics Dataset for Treadmill Walking with Gait Transitions", https://doi.org/10.14428/DVN/ZEYMF5, Open Data @ UCLouvain`

To load and use datasets, refer to the [dataset_manager.py](src/dataset_manager.py) script.

## Requirements
Install dependencies with:
```
pip install -r requirements.txt
```

## Main Code Blocks

### Example Script
- [`example.py`](src/example.py): Demonstrates usage of the main estimators, including loading data, running estimations, and plotting results.

### Estimators
- [`ao_estimator.py`](src/ao_estimator.py): Implements the Adaptive Oscillators estimator for hip kinematics.
- [`clme_estimator.py`](src/clme_estimator.py): Implements the Complementary Limb Motion Estimator, including the measured-side calibration of its offset (`calibrate`, `calibrate_on_walking`).
- [`cao_estimator.py`](src/cao_estimator.py): Combines CLME and AO estimators for smooth transitions.
- [`standing_estimator.py`](src/standing_estimator.py): Estimates standing phases using exponential filtering.
- [`standwalk_estimator.py`](src/standwalk_estimator.py): Combines standing and walking estimators for transitions.

### Data Management
- [`dataset_manager.py`](src/dataset_manager.py): Functions to list datasets, subjects, trials, and load data.
- [`data_manager.py`](src/data_manager.py): Classes for loading, accessing, and plotting data; supports iteration over multiple datasets/trials.

### Utilities
- [`tasks.py`](src/tasks.py): Division of the trials into tasks for post processing
- [`parameter_manager.py`](src/parameter_manager.py): Manages estimator parameters (hand-tuned CLME offsets in `parameters.yml`, an alternative to the calibration).
- [`cycler_decomposition.py`](src/cycler_decomposition.py): Cycle-by-cycle decomposition of the walking task.

## Usage

See [`example.py`](src/example.py) for a demonstration of loading data and running estimators:

```python
from data_manager import DataManager
from ao_estimator import AO

dm = DataManager()
dm.load_data("P01", "exp_transition_03-S3_01")
ao = AO(dm)
ao.compute()
fig, axs = ao.complete_plot()
```

### CLME calibration
The only user-specific parameter is the CLME offset. It can be calibrated from the measured leg only, over about ten steady-state gait cycles:
over complete cycles, the mean position of the estimated hip should equal that of the measured hip, and its mean velocity should be zero.

```python
clme = CLME(dm)
clme.calibrate_on_walking(n_cycles=10)   # first ten cycles of the walking task of this trial
# or, for any window of complete gait cycles: clme.calibrate(start_index, end_index)
clme.compute()
```

In the paper, the offset is calibrated on the first trial of each participant and reused for the other trials (see `multiple_SW_errors` in [`example.py`](src/example.py)).

## Real-Time Implementation
No real-time implementation is provided in this repository as it will depend on your specific hardware and software environment. However, the estimators are designed to work in real-time applications. You can adapt the code from the estimators to your real-time system. A transposition was done to work with ROS2.

## Citation
If you use this code, please cite it with its Zenodo DOI ([10.5281/zenodo.18509311](https://doi.org/10.5281/zenodo.18509311), all versions), together with the paper.
The citation metadata are also available in [`CITATION.cff`](CITATION.cff) (GitHub "Cite this repository" button).

## License
This project is licensed under the GNU Lesser General Public License - see the [LICENSE](LICENSE) file for details.
