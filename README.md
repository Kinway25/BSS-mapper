Bipolar signal spatial (BSS)-mapper
=========

Neuroimaging pipeline to describe spatial distribution of signals measured in bipolar configurations.

## Installation

```bash
pip install -e .            # core dependencies
pip install -e ".[gpu]"     # + optional CuPy GPU acceleration
pip install -e ".[dev]"     # + pytest and ruff
```

or with conda: `conda env create -f environment.yml`.

## Usage

### Commands

```bash
# 1. convert Percept recordings (JSON) into a table and add channel coordinates
#    from the Lead-DBS electrode reconstructions (also adds the path2reco column)
python bss_mapper/prepare_table_PL.py <percept_jsons_folder> <leaddbs_dataset_folder> <native|mni> -o <recordings.csv>

# 2. map the recordings
python -m bss_mapper <params.json> <bi|mono> <circular|10-fold|10-fold-subject|LOLO|LOPO|LORO> [--Hemi Right|Left] [--output DIR]

# 3. estimate the signal for (new) lead localizations from a pre-computed 4-D stat. map;
#    if the table contains the actual signal, a misplacement/mislocalization analysis follows
#    from a study folder: <name>_settings.json + one model folder (.npz stat. map, ROI template),
#    or two model folders *_RH / *_LH (rows with both contacts at X < 0 use *_LH);
#    the misplacement check needs S_10CV.csv / S_hat_10CV.csv in the model folder
#    (discovery signal and its 10-fold CV estimates) and is skipped for models without them
python -m bss_mapper.estimate_signal <study_folder> <recordings.csv> [--braindeer] [--output DIR]
```

### Example

The example data in [`tests/data`](tests/data) can be run from that folder:

```bash
cd tests/data
source ../../.venv/bin/activate

# map recordings of one lead (left and right hemisphere leads cannot be fit together)
python3 ../../run_BSS.py sub-JD_settings.json bi LORO

# estimate the signal for the lead localization, optionally compare it with
# the actual signal (misplacement/mislocalization detection)
python3 ../../estimate_signal.py Butenko_et_al_2026 recordings_table_JD.csv
```

## BrainDeer screenshots (optional)

Reports can include screenshots of the recording fields and of the
RF-referenced stat. maps rendered by
[BrainDeer](https://netstim.github.io/braindeer-docs). BrainDeer is not imported:
its screenshot scripts (`<BrainDeer>/scripts/recording_pair_screenshots.py`,
`<BrainDeer>/scripts/recording_statmap_screenshots.py`) run as a subprocess in BrainDeer's
own environment.

**Setup**

1. Clone BrainDeer and create its virtual environment in `<BrainDeer>/.venv`
   (following BrainDeer's installation instructions).
2. Edit [`bss_mapper/braindeer_config.py`](bss_mapper/braindeer_config.py) to
   point to your installation:

   | Variable         | Meaning                                                        |
   | ---------------- | -------------------------------------------------------------- |
   | `BRAINDEER_PATH` | BrainDeer repository; its Python is `BRAINDEER_PATH/.venv/bin/python` |
   | `TEMPLATE`       | template shown as background, e.g. Lead-DBS `templates/space/MNI152NLin2009bAsym/t1.nii` |
   | `MASKS`          | list of anatomical masks (NIfTI), e.g. STN, shown as surfaces / outlines; `[]` for none |

   If any of these files is missing, the screenshots are skipped with a message
   and the remaining results are still written.

**Requirements on the recordings**

- The table must have a `path2reco` column pointing to the Lead-DBS reconstruction file.

## Development

```bash
pytest          # run the test suite
ruff check .    # lint
ruff format .   # format
```

### Dependencies
- See `pyproject.toml` (mirrored in `requirements.txt`)
- GPU (CuPy) parallelization is optional

## License

BSS-mapper is released under the [GNU General Public License v3.0](LICENSE) or later.

## Contact
konstantinmgtu@gmail.com
