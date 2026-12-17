# score-plotting
Python package to manage plotting and reporting tools for the score suite.
score-plotting leverages the score-db database which uses the PostgreSQL database
system hosted by AWS on an RDS instance (currently administered by PSL).

# Installation and Environment Setup
1. Clone the score-hv, score-db, and score-plotting repos.  All of these repos are required.
score-db is responsible for managing the backend database which stores 
diagnostics data.  score-db has several APIs
to help users insert and collect data from the score-db database.  score-hv,
on the other hand, is responsible for harvesting data from the diagnostic.
score-plotting contains scripts for plotting statistics such as gsi stats and file counts.

```sh
$ git clone https://github.com/noaa-psl/score-hv.git
$ git clone https://github.com/noaa-psl/score-db.git
$ git clone https://github.com/noaa-psl/score-plotting.git
```

2. For testing and development, we recommend creating a new python environment 
(e.g., using [mamba](https://mamba.readthedocs.io/en/latest/index.html) as shown below or other options such as conda). To 
install the required dependencies into a new environment using the micromamba 
command-line interface, run the following after installing mamba/micromamba:

```sh
$ micromamba create -f environment.yml; micromamba activate score-plotting-default-env
```

3. Install score-hv using [pip](https://pip.pypa.io/en/stable/). From the score-hv directory, run the following:

```sh
$ pip install . # default installation into active environment
```

4. Configure the PostgreSQL credentials and settings for the score-db by
creating a `.env` file and by inserting the text shown below (note: this
text is taken straight from the file `.env_example`).  You will need to 
acquire the database password from the administrator. Once you have created
the `.env` file, copy it to `src/score_db/`.

Note: this MUST be done before installing score-db, or your database
credentials will not work.

```
from the score-db repo top level, cat the example file
$ cat .env_example

SCORE_POSTGRESQL_DB_NAME = 'rnr_scores_db'
SCORE_POSTGRESQL_DB_PASSWORD = '[score_db_password]'
SCORE_POSTGRESQL_DB_USERNAME = 'ufsrnr_user'
SCORE_POSTGRESQL_DB_ENDPOINT = 'psl-score-db.cmpwyouptct1.us-east-2.rds.amazonaws.com'
SCORE_POSTGRESQL_DB_PORT = 5432
```

5. Install score-db using [pip](https://pip.pypa.io/en/stable/). From the score-db directory, run the following:

```sh
$ pip install . # default installation into active environment
```

6. Depending on your use case, you can install score-plotting using one of three methods using 
[pip](https://pip.pypa.io/en/stable/),

```sh
$ pip install . # default installation into active environment`
```
```sh
$ pip install -e . # editable installation into active enviroment, useful for development`
```
```sh
$ pip install -t [TARGET_DIR] --upgrade . # target installation into TARGET_DIR, useful for deploying for cylc workflows (see https://cylc.github.io/cylc-doc/stable/html/tutorial/runtime/introduction.html#id3)`
```
# Interacting with score-db
Please reference the score-db repository [documentation](https://github.com/NOAA-PSL/score-db?tab=readme-ov-file#using-the-apis-to-interact-with-score-db)
for more information about how to use the APIs.

# Production figures: experiments, streams, and dates
The schedule that runs them (crontab, batch job submission, movies and the obs
usage dashboard) is described in [`cron/README.md`](cron/README.md).

Experiments and stream date ranges for the production figures (`batch_scripts/*.sbatch`)
are set in one file: [`src/score_plotting/plot_config.yaml`](src/score_plotting/plot_config.yaml).
No Python changes are needed for the common edits below. If score-plotting is not
installed in editable mode (`pip install -e .`), reinstall after editing, or point to
an edited copy with `export SCORE_PLOTTING_CONFIG=/path/to/plot_config.yaml`.

* **Add an experiment** to the conv, radiance, and SOCA figures: add an entry under
  `experiments:` with the score-db experiment name, a `label`, and a unique `color`.
  Use `figures: [conv, radiance, soca]` to restrict which figures it appears on.
* **Change a stream's figure dates**: edit `start`/`stop` under `streams:`. Use the
  optional `soca:` block where the ocean figures need different dates.
* **Add a stream**: add an entry under `streams:`. The sbatch scripts loop over every
  stream and write figures to `<output_dir>_<stream>`.

The surface-pressure time series (`fit_psfc_data`) use common bias and RMS
scales across rows, streams, and GSI stages, with a zero-based count axis per
row. The preview limits are ±1.5 hPa for bias and 0–2.5 hPa for RMS. Before
finalizing them, compare the finite per-cycle values of the full-period
`all` row in O–B and O–A and round outward as needed; do not size the axes
from an individual observation type. Axis labels flag off-scale values,
including those visible only in the per-cycle traces.
Scalar GSI time-series curves use experiment colors, not markers, to
identify experiments. Radiance still uses line patterns for channel usage.

Run one figure type for one stream by hand with:
```sh
$ python -m score_plotting.core_scripts.plot_stream list     # show stream names
$ mpiexec python -m score_plotting.core_scripts.plot_stream {conv,radiance,radiance_daily,soca} STREAM [figure args] OUTPUT_DIR
$ # e.g. plot_stream conv overlap --gsi_stage 2 /path/to/figures_overlap
```
