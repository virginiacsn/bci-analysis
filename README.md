## bci-analysis

Analysis code for a brain-computer interface (BCI) study on how visual feedback uncertainty affects neural population dynamics during motor control. Two rhesus macaques performed a BCI-controlled center-out reach task to eight targets under two conditions: a low-uncertainty cursor (CRS) and a high-uncertainty cloud of dots (CLD). The scripts take spike counts from multi-electrode arrays in motor and premotor cortex, together with task and cursor data, and produce figures and statistics comparing the two conditions.

The analyses are part of a larger study published in [Amann et al. (2025)](https://doi.org/10.1038/s41467-025-58738-x) [1].

> The data is not included in this repository.

### Methods

Two independent scripts compare the conditions: one decodes target direction from neural activity, the other measures how well neural activity drives the cursor toward the target.

#### Neural activity classification (`neural_analysis.py`)

Support vector machines (SVMs) decode the instructed reach direction from neural population activity. Accuracy is estimated with 5-fold cross-validation.

- **Within-level classification over time:** sliding-window SVMs are trained and tested on trials from each uncertainty level separately. This shows how information about target direction evolves relative to the go cue.
- **Cross-level classification:** SVMs trained on CRS trials are tested on both CRS and CLD trials, in a fixed window around the go cue (-50 to 150 ms). Lower accuracy on CLD trials than on CRS trials indicates that the neural population code generalizes less well across conditions.

#### Neural progress (`bci_progress.py`)

During the experiments, a velocity-based Kalman filter decoded neural activity into a cursor velocity command in real time. The **neural vector** is the part of this decoded velocity that comes from the current neural activity, projected onto velocity space.

**Neural progress** is the projection of the neural vector onto the cursor-to-target direction at each time step. This single number captures how effectively neural activity drives movement toward the target.

The figure shows how the decoder turns neural activity into cursor velocity (a) and how neural progress is computed (b).

<img src="images/bci_gh.png" alt="Decoding of cursor velocity from neural activity, and neural progress as the projection of the neural vector onto the cursor-to-target direction" width="650">

The main analyses compare CRS and CLD trials on:

- **Progress over time:** neural progress aligned to the go cue.
- **Average progress:** neural progress averaged over time within specific windows.
- **Direct and corrective reaches:** neural progress on reaches with a single movement and on reaches with several submovements.
- **Submovement onset:** neural progress at the start of each submovement, split by whether it was directed toward or away from the target.

### Getting started

**Requirements:** Python 3 with NumPy, pandas, SciPy, scikit-learn, Matplotlib, seaborn and tqdm.

### Project structure

| File / folder         | Description                                                   |
| --------------------- | ------------------------------------------------------------- |
| `neural_analysis.py`  | SVM classification of neural activity                         |
| `bci_progress.py`     | Neural progress analysis                                      |
| `neural_functions.py` | Data loading, trial alignment, decoding and progress metrics  |
| `utils.py`            | File parsing, angles, statistical tests, balancing conditions |
| `images/`             | Figure used in this README                                    |

The main functions in `neural_functions.py` are:

| Function                   | Description                                                         |
| -------------------------- | ------------------------------------------------------------------- |
| `task_selection()`         | Parses task files and keeps successful trials after calibration     |
| `trackers_selection()`     | Extracts cursor position and velocity time series                   |
| `reconstruct_KF()`         | Simulates Kalman filter decoding from spikes and decoder parameters |
| `get_kss()`                | Computes the steady-state Kalman gain                               |
| `extract_trial_data()`     | Aligns spikes to the go cue and returns firing rates per trial      |
| `classify_neural_window()` | Cross-validated SVM over sliding time windows                       |
| `classify_neural_cross()`  | SVM generalization across conditions                                |
| `get_progress_*()`         | Neural progress metrics                                             |
| `get_submov_*()`           | Submovement detection and selection of neighboring time points      |
| `bin_traj()`               | Binning of trajectories by relative time within the trial           |

The main functions in `utils.py` are:

| Function                          | Description                                         |
| --------------------------------- | --------------------------------------------------- |
| `txt2df()`                        | Parses text files                                   |
| `angle_wrap()`, `angle_between()` | Angular math                                        |
| `stat_test()`                     | Statistical tests between conditions                |
| `equal_cond_df()`                 | Keeps only data points available in both conditions |

### Data

<!-- TODO: add the data source and license, if the data are publicly available. -->

- **Location:** data is not included. The scripts expect one folder per monkey, `BMI/pool_py/yod/` and `BMI/pool_py/zep/`, plus `BMI/pool_py/pool/` for merged results, inside the `data_root` folder set at the top of each script.
- **Format:** each session has one file of each type below. Files are matched across types by sorted file name.
- **Cache:** both scripts save processed data as `.pkl` files. In `neural_analysis.py`, set `overwrite = True` to rebuild them.

| File pattern              | Contents                                                        |
| ------------------------- | --------------------------------------------------------------- |
| `*_spikes_s.csv`          | Spike counts in 50 ms bins (time × units, first column is time) |
| `*_BCI_Task.txt`          | Trial-by-trial task data                                        |
| `*_BCI_trackers.txt`      | Cursor position and velocity time series                        |
| `*_calibrated_values.mat` | Kalman filter decoder parameters                                |

### References

1. Amann et al. (2025). [Visual target and task-critical feedback uncertainty impair different stages of reach planning in motor cortex](https://doi.org/10.1038/s41467-025-58738-x). _Nature Communications_ 16, 3372.
