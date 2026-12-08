"""Command-line entry point: `python -m spamrobust <command>`.

Pipeline order (see Makefile):
  verify        data checksums + leakage checks          (always first)
  splits        rebuild splits (already done; refuses to overwrite)
  repair-splits fix quote-damaged texts in the existing splits (done once, v2)
  tune          validation-set tuning for one model           step 3
  final-test    clean test scores with the tuned settings     step 4
  perturb       write the perturbed test sets                 step 5
  llm-generate  generate LLM training data (Claude API)       step 6
  llm-pool      clean raw LLM output into the pool            step 6
  review-sheet  sample augmentations for manual review        step 6
  run           main experiment grid                          step 7
  severity      perturbation-severity sweep                   step 7
  import-runs   import verified runs executed elsewhere (GPU) step 7
  analyze       all statistics, tables and figures            step 8
"""
import argparse
import json
import sys

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="spamrobust", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    sp.add_parser("verify")
    sp.add_parser("manifest", help="rewrite data/MANIFEST.sha256 (only after an intended data change)")
    p = sp.add_parser("splits"); p.add_argument("--force", action="store_true")
    sp.add_parser("repair-splits")
    p = sp.add_parser("tune"); p.add_argument("model", choices=config.MODELS)
    p = sp.add_parser("final-test")
    p.add_argument("--split", default="test", choices=["test", "val"])
    p.add_argument("--models", nargs="+", default=config.MODELS, choices=config.MODELS)
    sp.add_parser("perturb")
    p = sp.add_parser("llm-generate")
    p.add_argument("--jobs", nargs="+"); p.add_argument("--model", default="claude-opus-5-5")
    p.add_argument("--batch", type=int, default=50); p.add_argument("--out-dir", default="raw_api")
    p.add_argument("--dry-run", action="store_true")
    p = sp.add_parser("llm-pool"); p.add_argument("--raw-dir", default=str(config.LLM_RAW))
    sp.add_parser("review-sheet")
    p = sp.add_parser("run")
    p.add_argument("--models", nargs="+", default=["logreg", "svm", "charlr"], choices=config.MODELS)
    p.add_argument("--sizes", nargs="+", type=int, default=config.TRAIN_SIZES)
    p.add_argument("--conditions", nargs="+", default=config.ALL_CONDITIONS, choices=config.ALL_CONDITIONS)
    p.add_argument("--seeds", nargs="+", type=int, default=config.TRAIN_SEEDS)
    p = sp.add_parser("severity")
    p.add_argument("--models", nargs="+", default=["logreg", "svm", "charlr"], choices=config.MODELS)
    p.add_argument("--sizes", nargs="+", type=int, default=[10, 100])
    sp.add_parser("analyze")
    p = sp.add_parser("import-runs", help="import complete runs + predictions executed elsewhere (verified)")
    p.add_argument("runs_csv"); p.add_argument("preds_dir")
    p.add_argument("--models", nargs="+", choices=config.MODELS)
    args = ap.parse_args(argv)

    if args.cmd == "verify":
        from .integrity import check_leakage, verify_manifest
        problems = verify_manifest() + check_leakage()
        print("\n".join(problems) if problems else "OK: data matches manifest; no leakage found")
        return 1 if problems else 0
    if args.cmd == "manifest":
        from .integrity import write_manifest
        print(write_manifest(), "files hashed")
    elif args.cmd == "splits":
        from .data import make_splits
        make_splits(force=args.force)
    elif args.cmd == "repair-splits":
        from .data import repair_splits
        print(repair_splits())
    elif args.cmd == "tune":
        from .experiments.tuning import tune
        print(tune(args.model))
    elif args.cmd == "final-test":
        from .experiments.tuning import final_test
        final_test(args.split, args.models)
    elif args.cmd == "perturb":
        from .data import load_splits
        from .perturb import make_perturbed_tests
        make_perturbed_tests(load_splits()[2])
    elif args.cmd == "llm-generate":
        from .augment.llm_generate import generate
        generate(args.jobs, args.model, args.batch, args.out_dir, dry_run=args.dry_run)
    elif args.cmd == "llm-pool":
        from .augment.llm_pool import build_pool
        print(json.dumps(build_pool(args.raw_dir), indent=2))
    elif args.cmd == "review-sheet":
        from .review import make_review_sheet
        print(make_review_sheet().round(3).to_string(index=False))
    elif args.cmd == "run":
        from .experiments.grid import run_grid
        run_grid(args.models, args.sizes, args.conditions, args.seeds)
    elif args.cmd == "severity":
        from .experiments.severity import run_severity
        run_severity(args.models, args.sizes)
    elif args.cmd == "import-runs":
        from .experiments.importer import import_runs
        n, skipped = import_runs(args.runs_csv, args.preds_dir, args.models)
        print(f"imported {n} complete runs; skipped incomplete: {skipped}")
    elif args.cmd == "analyze":
        from .analysis import run_all
        run_all()
        print("wrote results/*.csv, figures/, report/tables/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
