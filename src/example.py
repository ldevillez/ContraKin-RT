"""
Example script demonstrating on how to use the StandWalk estimator.

Description
-----------
This script shows how to use the StandWalk estimator to combine standing and walking estimations.
It includes functions to demonstrate the estimator on a single trial and to compute errors over multiple trials.
The CLME offset (the only user-specific parameter) is obtained with the measured-side calibration:
it is computed on the first walking cycles of a calibration trial, using measured-leg signals only.

Example
-------
> single_SW_plot()
> multiple_SW_errors()
"""

from matplotlib import pyplot as plt
import numpy as np

from data_manager import DataManager, DS_TYPE, get_populated_dmi

from ao_estimator import AO
from clme_estimator import CLME
from cao_estimator import ClmeAO
from standing_estimator import Standing
from standwalk_estimator import StandWalk

from parameter_manager import set_parameters  # noqa: F401 (alternative to the calibration)


def single_SW_plot() -> None:
    """
    Function to demonstrate the StandWalk estimator on a trial.
    """

    # Define a data manager object and load data
    dm = DataManager()
    res = dm.load_data("P01", "exp_transition_03-S3_01", DS_TYPE.DEVILLEZ)

    # Check if data is loaded
    if not res:
        print("Failed to load data")
        exit(1)

    # define estimator object
    clme = CLME(dm)
    ao = AO(dm)
    clme_ao = ClmeAO(dm, clme, ao)
    standing = Standing(dm)
    sw = StandWalk(dm, standing, clme_ao)

    # Only the CLME requires a user-specific parameter (its offset).
    # Measured-side calibration on the first ten walking cycles of this trial.
    # Alternative: hand-tuned offsets from parameters.yml with set_parameters(clme)
    clme.calibrate_on_walking(n_cycles=10)

    # Compute estimator
    sw.compute()

    # Plot results
    sw.complete_plot()
    plt.show()


def multiple_SW_errors() -> None:
    """
    Function to compute the StandWalk estimator errors over multiple trials.
    """

    # Get iterator object to go over the dataset

    dmi = get_populated_dmi()
    errors = np.full((len(dmi), 2), np.nan)
    offsets = {}  # calibrated CLME offset of each subject
    for idx, (ds_name, subject, trial) in enumerate(dmi):
        dm = DataManager()
        res = dm.load_data(subject, trial, ds_name)
        if not res:
            print(f"Failed to load data for {subject} {trial}")
            continue

        # The first valid trial of each subject is used for the measured-side
        # calibration of the CLME offset, and is not evaluated
        if subject not in offsets:
            offsets[subject] = CLME(dm).calibrate_on_walking(n_cycles=10)
            continue

        # define estimator object
        clme = CLME(dm)
        ao = AO(dm)
        clme_ao = ClmeAO(dm, clme, ao)
        standing = Standing(dm)
        sw = StandWalk(dm, standing, clme_ao)

        # Use the offset calibrated on the first trial of the subject
        clme.set_offset(offsets[subject].copy())

        # Compute estimator
        sw.compute()
        # Compute errors
        sw.errors()
        errors[idx, :] = np.mean(np.abs(sw.error_data), axis=0)

    # Mean error over all trials
    mean_errors = np.nanmean(errors, axis=0)
    print(f"Mean Position Error: {mean_errors[0]:.4f} deg")
    print(f"Mean Velocity Error: {mean_errors[1]:.4f} deg/s")


if __name__ == "__main__":
    single_SW_plot()
    multiple_SW_errors()
