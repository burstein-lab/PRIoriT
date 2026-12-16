# Prediction output

When running a prediction flow (`priorit predict input.fna -o OUTDIR`) PRIoriT writes three result files to `OUTDIR`.
Additionally, it writes a log file `priorit.log`, with the dependency tool logs written to a subdirectory `logs/`, and 
the intermediate files saved to `artifacts/`. Note re-running with the same `OUTDIR` will reuse the intermediate files
to save on compute and allow fast recovery.

## predictions.tsv

The `predictions.tsv` store one row per candidate *oriT*, ordered by sequence id and position. Only predictions crossing
the run's threshold are listed.

| Column | Description |
| :-- | :-- |
| `seq_id` | The input sequence, as stored in the fasta header up to the first whitespace. |
| `start`, `end` | The 200 bp window the candidate was found in, 1-based and inclusive. The *nic* site lies near the window centre, to about ±20 bp. |
| `strand` | `+` or `-`: the strand the window was scored on. |
| `score` | The smoothed model score, rounded to 3 decimals. The threshold is applied to this value. |
| `relaxase_mobility_group` | MOB family of the nearest predicted relaxase on the sequence. Empty when the sequence has none. |
| `relaxase_distance` | Distance in bp from the window to that relaxase, 0 when they overlap. Empty when the sequence has none. |

## sequences.tsv

The `sequence.tsv` list one row per input sequence, in input order.

| Column | Description |
| :-- | :-- |
| `seq_id` | The input sequence. |
| `length` | Its length in bp. |
| `scored` | `yes`, or why the sequence was not scored: `no (shorter than 200 bp)` when it is shorter than one window, `no (no predicted genes)` when prokka called no genes on it, `no (longer than 500,000 bp)` when `--skip-long-sequences` left it out. |
| `candidates` | Number of *oriT* predictions detected in the sequence. |
| `best_score` | Its highest candidate score. Empty when it has no candidates. |

## run_info.json

The `run_info.json` stores metadata on the PRIoriT run, so it can be used for tracing and reproduction.

| Key | Description |
| :-- | :-- |
| `priorit_version` | Version of the installed priorit package. |
| `command` | The command line of the run. |
| `started_at`, `finished_at` | Local time, ISO 8601. |
| `input.path`, `input.sha256` | The input fasta and its checksum. |
| `mode` | The `--mode` in effect; `null` when `--threshold` set the threshold. |
| `score_threshold` | The threshold applied to `score`. |
| `data_dir` | Directory the model and HMM profiles were read from. |
| `artifact_sha256` | The registered checksum of each data file; `priorit download --check` verifies the files against them. |
| `annotation_environment.name` | The conda environment prokka and hmmsearch ran in. |
| `annotation_environment.packages` | Installed version of each annotation tool in it; `null` for one that is missing. |
| `results.sequences` | Number of input sequences. |
| `results.sequences_scored` | How many of the sequences were scored. |
| `results.candidates` | Number of *oriT* predictions as saved in `predictions.tsv`. |
