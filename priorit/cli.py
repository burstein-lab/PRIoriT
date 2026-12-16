import argparse
import hashlib
import importlib.metadata
import json
import logging
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import pyfaidx

from priorit.pipeline.prediction import output as prediction_output
from priorit.util import artifacts, atomic, installcheck
from priorit.util import logger as util_logger
from priorit.util.bio import fasta_check
from priorit.util.errors import PrioritError

logger = util_logger.get_logger()


# Operating points chosen by cross-validation, as in DEFAULT_THRESHOLDS_BY_AXIS of
# priorit.pipeline.evaluation.common.report_data.
MODES = {"exploratory": 0.05, "expansion": 0.15, "annotation": 0.35}
DEFAULT_MODE = "annotation"
# The hmmsearch -Z. The published annotation ran on 400-sequence chunks, each searched with its
# own prokka feature count as Z, between 5,000 and 30,000; a user's fasta gets a fixed value in
# that range.
HMM_PROTEINS_DB_SIZE = 20_000
PREDICTIONS_FILE_NAME = "predictions.tsv"
SEQUENCES_FILE_NAME = "sequences.tsv"
RUN_INFO_FILE_NAME = "run_info.json"
LOG_FILE_NAME = "priorit.log"

DEFAULT_PROKKA_ENV = "priorit-prokka"
PROKKA_SPECS = [
    "prokka=1.14.6",
    "blast=2.9.0",
    "aragorn=1.2.38",
    "barrnap=0.9",
    "infernal=1.1.5",
    "hmmer=3.4",
]


def cmd_setup(args) -> int:
    """Create the conda environment prokka runs in."""
    if shutil.which("conda") is None:
        logger.error("conda is not on PATH, so the annotation environment cannot be created")
        return 1

    name = args.prokka_env
    logger.info(f"Creating conda environment {name} with {' '.join(PROKKA_SPECS)}")
    created = subprocess.run(
        [
            "conda",
            "create",
            "-y",
            "-n",
            name,
            "-c",
            "conda-forge",
            "-c",
            "bioconda",
            *PROKKA_SPECS,
        ],
        check=False,
    )
    if created.returncode != 0:
        logger.error(f"Could not create the conda environment {name}")
        return 1

    # The shipped indexes may come from a newer BLAST than the pinned one, which cannot read them
    logger.info(f"Indexing the prokka databases in {name}")
    indexed = subprocess.run(["conda", "run", "-n", name, "prokka", "--setupdb"], check=False)
    if indexed.returncode != 0:
        logger.error(f"Could not index the prokka databases in {name}")
        return 1

    print(f"Annotation environment ready: {name}")
    print("Run 'priorit check' to confirm, once the data directory is populated.")
    return 0


def cmd_check(args) -> int:
    sections, failed = installcheck.run(args.data_dir, args.prokka_env)
    print(installcheck.report(sections).lstrip("\n"))

    print()
    if failed:
        print("Some checks failed. A prediction will not complete until they are resolved.")
        broken = {section.title for section in sections if section.failed}
        data = {title for title in broken if title.startswith(("priorit artifacts", "model"))}
        if data:
            try:
                root = artifacts.data_dir(args.data_dir)
                print(f"Missing data:  run 'priorit download --data-dir {root}'.")
            except artifacts.DataDirNotSet:
                print("Missing data:  run 'priorit download --data-dir DIR'.")
        if any(title.startswith("annotation environment") for title in broken):
            print(
                f"Annotation:    run 'priorit setup' to create the {args.prokka_env} environment."
            )
        if broken - data - {t for t in broken if t.startswith("annotation environment")}:
            print("Missing tools: reinstall priorit with pip, which provides them.")
        return 1
    print("Everything a prediction needs is present.")
    return 0


def cmd_download(args) -> int:
    """Fetch the data files a prediction reads."""
    try:
        root = artifacts.data_dir(args.data_dir)
    except artifacts.DataDirNotSet as exc:
        logger.error(str(exc))
        return 1
    logger.info(f"Data directory: {root}")

    if args.check:
        status = {
            name: artifacts.verify(artifacts.REGISTRY[name], root)
            for name in artifacts.check(args.only, root)
        }
        for name, ok in status.items():
            print(f"  {'ok' if ok else 'MISSING':>8}  {name}")
        return 0 if all(status.values()) else 1

    try:
        installed = artifacts.fetch(args.only, root, force=args.force)
    except (RuntimeError, ValueError) as exc:
        logger.error(str(exc))
        return 1
    logger.info(f"Installed {len(installed)} artifact(s)" if installed else "Nothing to do")
    artifacts.write_config(root)
    return 0


def _to_absolute_path(path_argument: str) -> Path:
    return Path(path_argument).expanduser().resolve()


def _validate_input(input_fasta: Path, allow_long: bool, skip_long: bool) -> bool:
    report = fasta_check.check_fasta(input_fasta, allow_long=allow_long, skip_long=skip_long)
    if not report.ok:
        for error in report.errors:
            logger.error(f"{input_fasta}: {error}")
        return False
    for warning in report.warnings:
        logger.warning(f"{input_fasta.name}: {warning}")
    return True


def _check_annotation_env(prokka_env: str) -> bool:
    env_section = installcheck.check_prokka_env(prokka_env, include_versions=False)
    if not env_section.failed:
        return True
    problems = [
        f"{result.name} {result.detail}".strip()
        for result in env_section.results
        if result.status == installcheck.FAIL
    ]
    logger.error(
        f"The annotation environment {prokka_env} cannot run a prediction: "
        f"{'; '.join(problems)}. Run 'priorit setup', and 'priorit check' for details."
    )
    return False


def _priorit_version() -> Optional[str]:
    distribution_names = importlib.metadata.packages_distributions().get("priorit", [])
    return importlib.metadata.version(distribution_names[0]) if distribution_names else None


def _file_sha256(path: Path) -> str:
    file_hash = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            file_hash.update(block)
    return file_hash.hexdigest()


def _run_info(
    args,
    input_fasta: Path,
    data_root: Path,
    score_threshold: float,
    started_at: str,
    sequences_df,
    candidate_count: int,
) -> dict:
    annotation_package_names = [spec.split("=")[0] for spec in PROKKA_SPECS] + ["prodigal"]
    return {
        "priorit_version": _priorit_version(),
        "command": shlex.join(["priorit", *args.command_line]),
        "started_at": started_at,
        "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "input": {"path": str(input_fasta), "sha256": _file_sha256(input_fasta)},
        "mode": args.mode if args.threshold is None else None,
        "score_threshold": score_threshold,
        "data_dir": str(data_root),
        "artifact_sha256": {name: entry.sha256 for name, entry in artifacts.REGISTRY.items()},
        "annotation_environment": {
            "name": args.prokka_env,
            "packages": installcheck.env_package_versions(
                args.prokka_env, annotation_package_names
            ),
        },
        "results": {
            "sequences": len(sequences_df),
            "sequences_scored": int((sequences_df["scored"] == prediction_output.SCORED).sum()),
            "candidates": candidate_count,
        },
    }


def _write_tsv(table_df, path: Path) -> None:
    with atomic.atomic_output_path(path) as partial_path:
        table_df.to_csv(partial_path, sep="\t", index=False, na_rep="")


def resolve_threshold(mode: str, threshold: Optional[float]) -> float:
    return threshold if threshold is not None else MODES[mode]


def cmd_predict(args) -> int:
    from priorit.pipeline.prediction import predict as prediction

    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    input_fasta = _to_absolute_path(args.input_fasta)
    if not _validate_input(input_fasta, args.allow_long_sequences, args.skip_long_sequences):
        return 1

    try:
        data_root = artifacts.data_dir(args.data_dir)
    except artifacts.DataDirNotSet as exc:
        logger.error(str(exc))
        return 1

    missing = [name for name, ok in artifacts.check(root=data_root).items() if not ok]
    if missing:
        logger.error(
            f"{len(missing)} artifact(s) missing from {data_root}. Run 'priorit download', or "
            f"pass --data-dir. 'priorit check' lists what is missing."
        )
        return 1

    if not _check_annotation_env(args.prokka_env):
        return 1

    score_threshold = resolve_threshold(args.mode, args.threshold)
    if args.threshold is None:
        logger.info(f"Mode {args.mode}: score threshold {score_threshold}")
    else:
        logger.info(f"Score threshold {score_threshold}, set by --threshold")

    outdir = _to_absolute_path(args.out_dir)
    logger.info(f"Full log: {outdir / LOG_FILE_NAME}")
    logger.info(f"Dependency tool logs (prokka, hmmsearch): {outdir / 'logs'}")

    peaks = prediction.predict_fasta(
        input_fasta=input_fasta,
        artifacts_dir=outdir / "artifacts",
        models_dir=data_root,
        data_dir=data_root,
        work_dir=outdir,
        cross_strand_suppress=True,
        threshold=score_threshold,
        use_slurm=False,
        prokka_conda_env=args.prokka_env,
        hmmer_conda_env=args.prokka_env,
        stock_prokka=True,
        hmm_proteins_db_size=HMM_PROTEINS_DB_SIZE,
        model_path=_to_absolute_path(args.model) if args.model else None,
        max_seq_len=fasta_check.MAX_SEQUENCE_LENGTH if args.skip_long_sequences else None,
    )

    predictions_df = prediction_output.predictions_table(peaks)
    with pyfaidx.Fasta(str(input_fasta)) as fasta:
        seq_lengths = {seq_id: len(fasta[seq_id]) for seq_id in fasta.keys()}
    sequences_df = prediction_output.sequences_table(
        seq_lengths,
        prediction_output.scored_seq_ids(outdir / "artifacts", input_fasta.stem),
        predictions_df,
        skip_long=args.skip_long_sequences,
    )
    _write_tsv(predictions_df, outdir / PREDICTIONS_FILE_NAME)
    _write_tsv(sequences_df, outdir / SEQUENCES_FILE_NAME)
    run_info = _run_info(
        args,
        input_fasta,
        data_root,
        score_threshold,
        started_at,
        sequences_df,
        len(predictions_df),
    )
    with atomic.atomic_output_path(outdir / RUN_INFO_FILE_NAME) as partial_path:
        partial_path.write_text(json.dumps(run_info, indent=2) + "\n")
    logger.info(
        f"Results written to {outdir}: {PREDICTIONS_FILE_NAME}, {SEQUENCES_FILE_NAME} and "
        f"{RUN_INFO_FILE_NAME}"
    )
    if predictions_df.empty:
        modes_with_lower_threshold = [
            f"{mode} ({threshold})"
            for mode, threshold in MODES.items()
            if threshold < score_threshold
        ]
        if modes_with_lower_threshold:
            logger.info(
                f"No oriT candidates passed the score threshold {score_threshold}. A mode with a "
                f"lower threshold may find some: --mode "
                + " or --mode ".join(modes_with_lower_threshold)
            )
    return 0


def cmd_train(args) -> int:
    from priorit.pipeline.features import extract_features as features
    from priorit.pipeline.prediction import predict as prediction
    from priorit.pipeline.training import main_model

    try:
        data_root = artifacts.data_dir(args.data_dir)
    except artifacts.DataDirNotSet as exc:
        logger.error(str(exc))
        return 1

    input_fasta = _to_absolute_path(args.input_fasta)
    dataset_name = input_fasta.stem
    outdir = _to_absolute_path(args.out_dir)
    artifacts_dir = outdir / "artifacts"
    dbs_dir = artifacts_dir / "annotation" / "dbs"
    features_dir = artifacts_dir / "features"
    pre_train_dir = artifacts_dir / "pre_train"

    word2vec = args.word2vec
    embedding_names = ["word2vec_gene_id.model", "word2vec_gene_ko.model"]
    if word2vec and not all((outdir / name).is_file() for name in embedding_names):
        logger.warning(f"{' or '.join(embedding_names)} is not in {outdir}; training without them")
        word2vec = False

    features_path = features_dir / f"{dataset_name}_features.parquet"
    if features_path.exists():
        logger.info(f"Reusing annotation and features of {input_fasta.name} from an earlier run")
    else:
        prediction.run_annotation(
            input_fasta,
            artifacts_dir,
            outdir,
            data_root,
            use_slurm=False,
            prokka_conda_env=args.prokka_env,
            hmmer_conda_env=args.prokka_env,
            stock_prokka=True,
            hmm_proteins_db_size=HMM_PROTEINS_DB_SIZE,
        )
        features.extract_features(
            dbs_dir=dbs_dir, result_dir=artifacts_dir, dataset_name=dataset_name
        )

    # Where the real training found them: the oriTs beside the annotation, as its BLAST step
    # writes them, and the training sequences in train_meta.parquet.
    shutil.copyfile(
        _to_absolute_path(args.orit_hits), dbs_dir / f"{dataset_name}_orit_hits.parquet"
    )
    pre_train_dir.mkdir(parents=True, exist_ok=True)
    with pyfaidx.Fasta(str(input_fasta)) as fasta:
        seq_ids_df = pd.DataFrame({"seq_id": list(fasta.keys())})
    seq_ids_df.to_parquet(pre_train_dir / "train_meta.parquet")

    training_set_path = pre_train_dir / "main_train.parquet"
    if training_set_path.exists():
        logger.info(
            f"Reusing the training set from an earlier run, {training_set_path}; delete it to "
            f"rebuild it from the current input"
        )

    main_model.train_main(
        features_dir=features_dir,
        dbs_dir=dbs_dir,
        pre_train_dir=pre_train_dir,
        models_dir=outdir,
        word2vec=word2vec,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="priorit", description="Predict oriT locations in plasmid sequences."
    )
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    verbosity.add_argument("-q", "--quiet", action="store_true", help="Warnings and errors only")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="Predict oriT locations in a fasta file")
    p.add_argument("input_fasta", help="Fasta file to predict on")
    p.add_argument(
        "-o",
        "--out-dir",
        required=True,
        help=f"Output directory: {PREDICTIONS_FILE_NAME}, {SEQUENCES_FILE_NAME}, "
        f"{RUN_INFO_FILE_NAME}, {LOG_FILE_NAME}, and the annotation and feature files a rerun "
        f"resumes from",
    )
    p.add_argument(
        "--data-dir",
        help="Directory holding the model and hmm_profiles/. Defaults to PRIORIT_DATA_DIR, "
        "then the directory 'priorit download' last installed into.",
    )
    p.add_argument(
        "--mode",
        choices=list(MODES),
        default=DEFAULT_MODE,
        help="Operating point and its score threshold: "
        + ", ".join(f"{mode} ({threshold})" for mode, threshold in MODES.items())
        + f". Defaults to {DEFAULT_MODE}.",
    )
    p.add_argument(
        "--threshold", type=float, help="Minimum smoothed score; overrides --mode when given"
    )
    long_sequences = p.add_mutually_exclusive_group()
    long_sequences.add_argument(
        "--allow-long-sequences",
        action="store_true",
        help="Score sequences longer than 500 kb instead of refusing the input",
    )
    long_sequences.add_argument(
        "--skip-long-sequences",
        action="store_true",
        help="Leave out sequences longer than 500 kb, with a warning, and score the rest",
    )
    p.add_argument(
        "--prokka-env", default=DEFAULT_PROKKA_ENV, help="Conda environment holding prokka"
    )
    p.add_argument("--model", help="Model to score with, instead of the downloaded one")

    t = sub.add_parser("train", help="Train a model on a fasta file and its known oriTs")
    t.add_argument("input_fasta", help="Fasta file to train on")
    t.add_argument(
        "--orit-hits",
        required=True,
        help="Parquet table of the known oriTs, with seq_id, strand and orit_nic_index columns",
    )
    t.add_argument(
        "-o", "--out-dir", required=True, help="Output directory, main_model.pkl included"
    )
    t.add_argument("--data-dir", help="Directory holding hmm_profiles/, as for predict")
    t.add_argument(
        "--word2vec",
        action="store_true",
        help="Embed the nearby genes with word2vec_gene_id.model and word2vec_gene_ko.model, "
        "which must already be in the output directory",
    )
    t.add_argument(
        "--prokka-env", default=DEFAULT_PROKKA_ENV, help="Conda environment holding prokka"
    )

    d = sub.add_parser("download", help="Fetch the model and HMM profiles")
    d.add_argument(
        "--only", action="append", metavar="NAME", help="Fetch just this one; repeatable"
    )
    d.add_argument(
        "--data-dir",
        help="Where to install. Defaults to PRIORIT_DATA_DIR, then the last directory used. "
        "The choice is remembered, so later commands need no path.",
    )
    d.add_argument("--check", action="store_true", help="Verify what is present, download nothing")
    d.add_argument("--force", action="store_true", help="Re-download even if present")

    c = sub.add_parser("check", help="Report what is installed and what is missing")
    c.add_argument(
        "--data-dir",
        help="Directory holding the model and hmm_profiles/. Defaults to PRIORIT_DATA_DIR, "
        "then the directory 'priorit download' last installed into.",
    )
    c.add_argument(
        "--prokka-env", default=DEFAULT_PROKKA_ENV, help="Conda environment holding prokka"
    )

    s = sub.add_parser("setup", help="Create the conda environment prokka runs in")
    s.add_argument(
        "--prokka-env", default=DEFAULT_PROKKA_ENV, help="Name for the environment to create"
    )

    return parser


def _run_command(args) -> int:
    handler = {
        "predict": cmd_predict,
        "train": cmd_train,
        "check": cmd_check,
        "setup": cmd_setup,
        "download": cmd_download,
    }
    try:
        return handler[args.command](args)
    except PrioritError as exc:
        logger.debug("Traceback", exc_info=True)
        logger.error(str(exc))
        return 1
    except KeyboardInterrupt:
        if args.command == "predict":
            logger.error(f"Interrupted. Rerun the same command to resume from {args.out_dir}")
        else:
            logger.error("Interrupted")
        return 130
    except Exception as exc:
        logger.debug("Traceback", exc_info=True)
        traceback_hint = "Rerun with -v to see the traceback"
        if args.command == "predict":
            traceback_hint += f", or read it in {_to_absolute_path(args.out_dir) / LOG_FILE_NAME}"
        logger.error(f"Unexpected error: {type(exc).__name__}: {exc}. {traceback_hint}")
        return 1


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.command_line = list(sys.argv[1:] if argv is None else argv)
    console_level = logging.INFO
    if args.verbose:
        console_level = logging.DEBUG
    elif args.quiet:
        console_level = logging.WARNING

    log_file = None
    if args.command in ("predict", "train"):
        outdir = _to_absolute_path(args.out_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        log_file = outdir / LOG_FILE_NAME
    util_logger.setup_logger(
        console_level,
        log_file,
        console_stream=sys.stderr,
        console_format=util_logger.CONSOLE_FORMAT,
    )
    logging.captureWarnings(True)
    warnings_logger = logging.getLogger("py.warnings")
    warnings_logger.propagate = False
    for log_handler in logger.handlers:
        warnings_logger.addHandler(log_handler)

    return _run_command(args)


if __name__ == "__main__":
    sys.exit(main())
