#!/usr/bin/env python
"""Command-line entry point. Everything it writes goes under results/.

    python main.py data consolidate [--refresh] | data summarize | data all
    python main.py list | status [model]
    python main.py tune <model|all> [--retune] [--from-legacy]
    python main.py run  <model|all> [--seed S | --sweep {5,25,50}] [--resume] [--retune]
    python main.py run  exonet --variant real_validation [--seed S | --sweep N] [--resume]
    python main.py diagnostics <model|all>
    python main.py compare --sweep N [--models a,b,c] [--include-exonet]
    python main.py compare-variants exonet [--reference V] [--candidate V] --sweep N [--allow-partial]
    python main.py parity <model|all|comparison>

Exit codes: 0 ok, 1 completed with failures, 2 usage/compatibility error, 130 interrupted.
Heavy imports happen inside the command that needs them.
"""
import argparse
import logging
import sys

from models.registry import CLASSICAL_KEYS, MODEL_KEYS, MODELS, VARIANTS, get_spec, variants_of
from utils.logging_setup import setup_logging

log = logging.getLogger("main")

EXIT_OK, EXIT_FAILURES, EXIT_USAGE, EXIT_INTERRUPTED = 0, 1, 2, 130
SWEEP_CHOICES = (5, 25, 50)
DEFAULT_SEED = 42
VARIANT_CHOICES = tuple(dict.fromkeys(v for vs in VARIANTS.values() for v in vs))
VARIANT_RNG = {"baseline": "explicit", "baseline_notebookrng": "notebook",
               "real_validation": "explicit"}
VARIANT_TAGS = {"baseline_notebookrng": " (nb rng)", "real_validation": " (real val)"}


def build_parser():
    parser = argparse.ArgumentParser(prog="main.py", description="Exoplanet habitability models.")
    commands = parser.add_subparsers(dest="command", required=True)
    model_or_all = [*MODEL_KEYS, "all"]

    data = commands.add_parser("data", help="data pipeline and its summaries")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    consolidate = data_commands.add_parser("consolidate", help="catalogs -> consolidated CSV")
    summarize = data_commands.add_parser("summarize", help="preprocessing summaries")
    both = data_commands.add_parser("all", help="consolidate, then summarize")
    for p in (consolidate, both):
        p.add_argument("--refresh", action="store_true", help="re-download the catalogs")
    for p in (summarize, both):
        p.add_argument("--seed", type=int, default=DEFAULT_SEED)

    commands.add_parser("list", help="models and what exists for each")
    status = commands.add_parser("status", help="seeds, failures and hashes")
    status.add_argument("model", nargs="?", choices=MODEL_KEYS)

    tune = commands.add_parser("tune", help="hyperparameter tuning only")
    run = commands.add_parser("run", help="tune if needed, diagnostics, then seeds")
    for p in (tune, run):
        p.add_argument("model", choices=model_or_all)
        p.add_argument("--retune", action="store_true",
                       help="archive the existing results and tune again")
        p.add_argument("--from-legacy", action="store_true",
                       help="use the old notebooks' tuned values instead of searching")
    what = run.add_mutually_exclusive_group()
    what.add_argument("--seed", type=int, help=f"one split (default {DEFAULT_SEED})")
    what.add_argument("--sweep", type=int, choices=SWEEP_CHOICES, help="splits 0..N-1")
    run.add_argument("--resume", action="store_true", help="continue an existing sweep")
    run.add_argument("--skip-diagnostics", action="store_true")
    run.add_argument("--device", help="exonet only (default cpu)")
    run.add_argument("--rng-mode", choices=("explicit", "notebook"), help="exonet only")
    run.add_argument("--variant", choices=VARIANT_CHOICES,
                     help="exonet only: baseline (default), baseline_notebookrng or "
                          "real_validation (own results folder)")

    diagnose = commands.add_parser("diagnostics", help="(re)write model diagnostics")
    diagnose.add_argument("model", choices=model_or_all)

    compare = commands.add_parser("compare", help="cross-model tables from saved sweeps")
    compare.add_argument("--sweep", type=int, choices=SWEEP_CHOICES, required=True)
    compare.add_argument("--models", help="comma-separated keys (default: the 12 classical)")
    compare.add_argument("--include-exonet", action="store_true")

    variants = commands.add_parser(
        "compare-variants", help="two variants of one model, from saved sweeps")
    variants.add_argument("model", choices=tuple(VARIANTS))
    variants.add_argument("--reference", choices=VARIANT_CHOICES, default="baseline")
    variants.add_argument("--candidate", choices=VARIANT_CHOICES, default="real_validation")
    variants.add_argument("--sweep", type=int, choices=SWEEP_CHOICES, required=True)
    variants.add_argument("--allow-partial", action="store_true",
                          help="compare the seeds both variants have completed and list the rest")

    parity = commands.add_parser("parity", help="compare with the pre-restructure results")
    parity.add_argument("target", choices=[*model_or_all, "comparison"])
    return parser


def _over_models(target, action):
    """Run `action(key)` for one model or all; `all` continues past failures."""
    keys = MODEL_KEYS if target == "all" else (target,)
    table = []
    for key in keys:
        if target != "all":
            problems = action(key)
        else:
            try:
                problems = action(key)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                from utils.data.identity import IdentityAlignmentError
                if isinstance(exc, IdentityAlignmentError):
                    raise                       # never carry on with misaligned planets
                log.error("[%s] %s: %s", key, type(exc).__name__, exc)
                problems = [f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"]
        table.append((key, problems))
    if target == "all":
        log.info("Summary:\n%s", "\n".join(
            f"  {key:<8} {'ok' if not p else 'FAILED: ' + '; '.join(p)}" for key, p in table))
    else:
        for problem in table[0][1]:
            log.error("[%s] %s", table[0][0], problem)
    return EXIT_FAILURES if any(p for _, p in table) else EXIT_OK


def cmd_data(args):
    from utils.engine import data_reports
    if args.data_command in ("consolidate", "all"):
        data_reports.consolidate(refresh=args.refresh)
    if args.data_command in ("summarize", "all"):
        data_reports.summarize(seed=args.seed)
    return EXIT_OK


def _status_rows(keys):
    from utils.engine.workflow import model_status
    for key in keys:
        for variant in variants_of(key):
            status = model_status(key, variant)
            if variant == "baseline" or status["tuned"]:
                yield key, status


def cmd_list(args):
    print(f"{'key':<8} {'model':<20} {'family':<9} {'tuned':<7} {'seeds':>5}  sweeps")
    for key, s in _status_rows(MODEL_KEYS):
        name = MODELS[key].display_name
        name += VARIANT_TAGS.get(s["variant"], "")
        sweeps = ", ".join(f"n{n}:{state}" for n, state in s["sweeps"].items()) or "-"
        print(f"{key:<8} {name:<20} {MODELS[key].family:<9} {s['tuned'] or 'no':<7} "
              f"{len(s['seeds_completed']):>5}  {sweeps}")
    return EXIT_OK


def cmd_status(args):
    for key, s in _status_rows((args.model,) if args.model else MODEL_KEYS):
        print(f"{key} [{s['variant']}]")
        print(f"  tuned:            {s['tuned'] or 'no'}")
        print(f"  diagnostics:      {'yes' if s['diagnostics'] else 'no'}")
        print(f"  seeds completed:  {len(s['seeds_completed'])} {s['seeds_completed']}")
        print(f"  seeds failed:     {s['seeds_failed'] or '-'}")
        print(f"  sweeps:           {s['sweeps'] or '-'}")
        print(f"  compat hash:      {s['compat_hash'] or '-'}")
    return EXIT_OK


def cmd_tune(args):
    from utils.engine import workflow
    datasets = workflow.DatasetCache()

    def action(key):
        from utils.engine.tuning import load_params
        from utils.paths import variant_dir
        spec = get_spec(key)
        if args.model == "all" and not args.retune \
                and load_params(variant_dir(spec.key, spec.variant)) is not None:
            log.info("[%s] already tuned; skipping", key)
            return []
        workflow.tune_model(spec, datasets, retune=args.retune, from_legacy=args.from_legacy)
        return []

    return _over_models(args.model, action)


def cmd_run(args):
    from utils.engine import workflow
    if args.rng_mode is not None and args.model != "exonet":
        raise workflow.UsageError("--rng-mode only applies to `run exonet`.")
    if args.variant is not None and args.model != "exonet":
        raise workflow.UsageError("--variant only applies to `run exonet`.")
    rng_mode = args.rng_mode
    if args.variant is not None:
        implied = VARIANT_RNG[args.variant]
        if rng_mode is not None and rng_mode != implied:
            raise workflow.UsageError(
                f"--variant {args.variant} uses the {implied} RNG mode and cannot be combined "
                f"with --rng-mode {rng_mode}. The notebook random stream is its own variant: "
                "--variant baseline_notebookrng (or --rng-mode notebook).")
        rng_mode = rng_mode or (implied if implied != "explicit" else None)
    if args.device is not None and args.model not in ("exonet", "all"):
        raise workflow.UsageError("--device only applies to exonet.")
    if args.resume and args.retune:
        raise workflow.UsageError("--resume and --retune contradict each other.")
    seed = args.seed if args.sweep is None else None
    if args.sweep is None and seed is None:
        seed = DEFAULT_SEED
    datasets = workflow.DatasetCache()

    def action(key):
        spec = get_spec(key, args.variant if key == "exonet" else None)
        if key == "exonet":
            spec.configure(device=args.device, rng_mode=rng_mode)
        return workflow.run_model(
            spec, datasets, seed=seed, n_sweep=args.sweep, resume=args.resume,
            retune=args.retune, from_legacy=args.from_legacy,
            skip_diagnostics=args.skip_diagnostics)

    return _over_models(args.model, action)


def cmd_diagnostics(args):
    from utils.engine import workflow
    datasets = workflow.DatasetCache()

    def action(key):
        workflow.diagnose_model(get_spec(key), datasets)
        return []

    return _over_models(args.model, action)


def cmd_compare(args):
    from utils.engine.compare import run_comparison
    keys = [k.strip() for k in args.models.split(",") if k.strip()] if args.models else None
    run_comparison(args.sweep, keys, args.include_exonet)
    return EXIT_OK


def cmd_compare_variants(args):
    from utils.engine import workflow
    from utils.engine.compare_variants import run_variant_comparison
    for variant in (args.reference, args.candidate):
        if variant not in variants_of(args.model):
            raise workflow.UsageError(f"{args.model} has no variant {variant!r}; "
                                      f"choose from: {', '.join(variants_of(args.model))}.")
    if args.reference == args.candidate:
        raise workflow.UsageError("--reference and --candidate must differ.")
    run_variant_comparison(args.model, args.reference, args.candidate, args.sweep,
                           allow_partial=args.allow_partial)
    return EXIT_OK


def cmd_parity(args):
    from utils.engine import parity
    if args.target == "comparison":
        return EXIT_OK if parity.check_comparison() else EXIT_FAILURES
    if args.target == "exonet":
        return EXIT_OK if parity.check_exonet() else EXIT_FAILURES

    def action(key):
        return [] if parity.check_model(key) else ["parity failed (see parity.json)"]

    if args.target != "all":
        return _over_models(args.target, action)
    codes = []
    for key in CLASSICAL_KEYS:
        try:
            codes.append(0 if parity.check_model(key) else 1)
        except Exception as exc:
            log.error("[%s] %s", key, exc)
            codes.append(1)
    return EXIT_FAILURES if any(codes) else EXIT_OK


COMMANDS = {
    "data": cmd_data, "list": cmd_list, "status": cmd_status, "tune": cmd_tune,
    "run": cmd_run, "diagnostics": cmd_diagnostics, "compare": cmd_compare,
    "compare-variants": cmd_compare_variants, "parity": cmd_parity,
}
READ_ONLY_COMMANDS = ("list", "status")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command not in READ_ONLY_COMMANDS:
        name = args.command
        target = getattr(args, "model", None) or getattr(args, "data_command", None) \
            or getattr(args, "target", None)
        setup_logging(f"{name}_{target}" if target else name)

    try:
        return COMMANDS[args.command](args)
    except KeyboardInterrupt:
        log.error("Interrupted. Completed seeds are kept; rerun with --resume to continue.")
        return EXIT_INTERRUPTED
    except Exception as exc:
        # Usage, compatibility and missing-input errors carry their own instructions.
        from utils.analysis.loaders import MissingResultsError
        from utils.analysis.paired import PairingError
        from utils.engine.compat import ResumeIncompatibleError
        from utils.engine.workflow import UsageError
        if isinstance(exc, (UsageError, ResumeIncompatibleError, MissingResultsError,
                            PairingError)):
            log.error("%s", exc)
            return EXIT_USAGE
        log.exception("Command failed")
        return EXIT_FAILURES


if __name__ == "__main__":
    sys.exit(main())
