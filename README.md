<p align="center">
  <img src="docs/images/priorit_logo.png" alt="PRIoriT logo" width="420">
</p>

# PRIoriT: Predictive identification of origin of transfer

## Summary

The origin of transfer (*oriT*), is the only DNA element required in cis by the plasmid in order to initiate conjugation.
Conjugation is the primary method behind horizontal gene transfer in plasmids, a key process driving the rising rates of 
antibiotic resistance, which pose a significant threat to human health. Furthermore, immediately downstream of the *oriT* 
lies the leading region, which was recently shown to harbor diverse anti-defense islands, vital in the plasmid evasion of 
bacterial immunity during conjugation.  Hence mapping horizontal gene transfer within the mobilome, can improve the 
surveillance of antibiotic resistance spread, enable the discovery of novel anti-defense genes location in the leading 
region and provide avenues for microbiome intervention.

PRIoriT (PRedictive Identification of *oriT*), is a machine learning framework based on gradient boosting, that integrates 
genomic context, secondary structure, and local physicochemical attributes for accurate detection of *oriT* sites across 
the bacterial tree of life. As PRIoriT is not limited to simple sequence similarity, it provides improved recall, 
especially in the context of understudied bacterial hosts.

## Installation

### Getting the code

Clone the repository and enter its root, where all the commands below are run:  
`git clone https://github.com/burstein-lab/PRIoriT.git && cd PRIoriT`

Alternatively, download the ZIP from the GitHub page (Code → Download ZIP), unzip it, and `cd` into the folder.

### Prerequisites

- Linux
- Python 3.12
- conda (or mamba), used to install prokka, BLAST and HMMER in a separate environment
- About 20 GB of disk space for the model and HMM profiles

### Steps

1. Install the package from the repository root:  
`pip install .`

2. Create the `priorit-prokka` conda environment with prokka 1.14.6, BLAST, HMMER and their dependencies:  
`priorit setup`

3. Download the model and HMM profiles (about 18 GB). The directory is remembered for later runs:  
`priorit download --data-dir <data_dir>`

4. Verify the installation:  
`priorit check`

### Docker

We provide support for Windows and macOS as a best effort through a Docker image. Docker itself is the only
prerequisite; all other requirements are handled by `priorit-docker`, which replaces the regular `priorit` command in
this workflow. On Windows, use `priorit-docker.cmd` in the same way.

#### Docker Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/), installed and running.
- About 25 GB of free disk space: 18 GB for the model and HMM profiles, and the rest for the image.

On Apple Silicon Macs the image runs under x86-64 emulation, which needs Rosetta:

1. Install Rosetta, if it is not installed yet:  
`softwareupdate --install-rosetta --agree-to-license`

2. In Docker Desktop, open Settings → General → Virtual Machine Options, select *Apple Virtualization framework*,
turn on *Use Rosetta for x86_64/amd64 emulation on Apple Silicon*, and click *Apply & restart*.

**Note:** QEMU emulation, which the default *Docker VMM* option uses, might not work: the build can fail at
`priorit setup` with `qemu: uncaught target signal 11 (Segmentation fault)`.

#### Docker Image Setup
1. Build the Docker image from the repository root:  
`docker build -t priorit .`

2. Download the model and HMM profiles (about 18 GB), once:  
`./priorit-docker download`

3. Verify the installation:  
`./priorit-docker check`

#### Working With the Docker Image
Use `priorit-docker` wherever you would use `priorit`:  
`./priorit-docker predict my_plasmid.fa --out-dir results`

By default, `priorit` reads and writes files in the directory you run the launcher from. To use another directory,
pass `--mount <directory>` before the command:  
`./priorit-docker --mount ~/plasmids predict my_plasmid.fa --out-dir results`

**Note:** paths given to `priorit` sub-command must be relative to the mounted directory. Absolute paths and paths 
outside it (such as `../other/my_plasmid.fa`) are not visible to `priorit-docker`.

By default, the model and HMM profiles are kept in the Docker volume `priorit-data`. To keep them in a directory
instead, pass `--data-mount <directory>` before the command, on every call including `download`:  
`./priorit-docker --data-mount ~/priorit_data download`

## Usage
The easiest way to use PRIoriT is through the installed CLI.  You can use the `predict` command on a given FASTA file 
to predict *oriT*s within the FASTA:

`priorit predict <input_fasta> --out-dir <out_dir> [--mode <mode>]`

### Examples
1. A run with default annotation mode:  
`priorit predict my_plasmid.fa --out-dir ./results`

2. Running with a higher recall mode:  
`priorit predict my_plasmid.fa --out-dir ./results --mode exploratory`

3. Using a non-default data-dir:  
`priorit predict my_plasmid.fa --out-dir ./results --data-dir ./data`

4. Due to memory constraints PRIoriT is limited to plasmid sequences of up to 500kb; you can override this configuration,
or skip the longer sequences and score the rest:  
`priorit predict my_plasmid.fa --out-dir ./results --allow-long-sequences`  
`priorit predict my_plasmid.fa --out-dir ./results --skip-long-sequences`

5. Advanced: You can also retrain PRIoriT with your own data (see below). In such a case you can predict with the model
you trained:
`priorit predict my_plasmid.fa --out-dir ./results --model ./model/main_model.pkl`

### Modes
`--mode` sets the score threshold a candidate must pass to be reported:

| Mode | Threshold | Use |
| :-- | :-- | :-- |
| `annotation` (default) | 0.35 | Designed for reliable *oriT* annotations. Highest precision. |
| `expansion` | 0.15 | Designed to safely expand on known *oriT* annotations.|
| `exploratory` | 0.05 | Designed for screening for novel *oriT*s. Highest recall.|

Using `--threshold` you can set any other value instead, overriding the mode configuration.

### Training
`priorit train` fits a new model on your own plasmids:  
`priorit train <training_fasta> --orit-hits <known_orits.parquet> --out-dir ./model`

`--orit-hits` is a Parquet table of the known *oriT*s in the training sequences, with at least the columns `seq_id`,
`strand` and `orit_nic_index` (the 1-based *nic* site position). The output directory then holds `main_model.pkl`, to
pass to `priorit predict --model`.

This minimal example runs every step locally on one machine. To train at the scale of the published model, you will 
need to adapt the pipeline to run each step in parallel. This codebase provides the `job` infrastructure implemented in 
[`priorit/util/jobs.py`](priorit/util/jobs.py), which we used on SLURM and you can adapt to your own compute environment.

## Model output

`priorit predict` writes to `<out_dir>`:
- `predictions.tsv`: one row per candidate *oriT* scoring above the threshold.
- `sequences.tsv`: one row per input sequence.
- `run_info.json`: the version, command, input checksum, threshold and tool versions of the run.
- `priorit.log` & `logs/`: Logs for PRIoriT and the annotation tools (prokka, hmmsearch).
- `artifacts/`: intermediate files. Rerunning with the same `<out_dir>` reuses them.

### Column Descriptions

`predictions.tsv`, ordered by sequence and position:

| Column | Description |
| :-- | :-- |
| `seq_id` | The input sequence, as in the FASTA header up to the first whitespace. |
| `start`, `end` | The 200 bp window the candidate was found in, 1-based and inclusive. The *nic* site lies near the window centre, to about ±20 bp. |
| `strand` | `+` or `-`: the strand the window was scored on. |
| `score` | The smoothed model score, rounded to 3 decimals. The threshold is applied to this value. |
| `relaxase_mobility_group` | MOB family of the nearest predicted relaxase on the sequence. Empty when the sequence has none. |
| `relaxase_distance` | Distance in bp from the window to that relaxase, 0 when they overlap. Empty when the sequence has none. |

`sequences.tsv`, in input order:

| Column | Description |
| :-- | :-- |
| `seq_id` | The input sequence. |
| `length` | Its length in bp. |
| `scored` | `yes`, or why it was not scored: `no (shorter than 200 bp)` or `no (no predicted genes)`. |
| `candidates` | Number of candidate *oriT*s on the sequence. |
| `best_score` | Its highest candidate score. Empty when it has no candidates. |

## Troubleshooting
Every run writes a detailed log to `<out_dir>/priorit.log`, and the logs of the annotation tools (prokka, hmmsearch) to
`<out_dir>/logs/`. In case of errors a `-v` flag is provided to generate verbose logs. Installation and environments 
issues can be detected with `priorit check`.

## Contact
For questions about PRIoriT, please contact us:  
Ori Ben-Shir: [oribenshir@mail.tau.ac.il](mailto:oribenshir@mail.tau.ac.il)  
David Burstein: [davidbur@tauex.tau.ac.il](mailto:davidbur@tauex.tau.ac.il)  

When reporting a problem, please attach `priorit.log` and the `logs/` directory of the failed run.

## License
PRIoriT is released under the GNU General Public License v3.0 or later (GPL-3.0-or-later).

## Citation

If you use PRIoriT in your research, please cite our paper:

Ben-Shir O, Burstein D. PRIoriT: Revealing the Origins of Transfer Across the Prokaryotic Tree of Life.
bioRxiv 2026.12.17.774924; doi: [https://doi.org/10.64898/2026.12.17.774924](https://doi.org/10.64898/2026.12.17.774924)

```bibtex
@article{benshir2026priorit,
  author  = {Ben-Shir, Ori and Burstein, David},
  title   = {{PRIoriT}: Revealing the Origins of Transfer Across the Prokaryotic Tree of Life},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.17.774924}
}
```
