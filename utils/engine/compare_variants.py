"""Two variants of one model, compared from saved sweeps -> results/comparison/variants/.

Reads results only: neither variant is trained, tuned or rerun. The comparison is written
only if `paired.verify_pairing` accepts the two sweeps (same dataset fingerprint, same
held-out planets and labels on every paired split).
"""
import logging
from pathlib import Path

from ..analysis import variants
from ..io import git_info, now, write_csv, write_json
from ..paths import relative, variant_comparison_dir

log = logging.getLogger(__name__)


def run_variant_comparison(model, reference, candidate, n, *, allow_partial=False, root=None,
                           out_root=None):
    """Verify, compare and write. Returns the output directory."""
    pair = variants.load_variant_pair(model, reference, candidate, n,
                                      allow_partial=allow_partial, root=root)
    pairing = pair.pairing
    metrics = variants.metric_comparison(pair)
    habitable = variants.habitable_comparison(pair)
    selection = variants.selection_behaviour(pair)
    selection_diff = variants.selection_differences(pair)

    out = variant_comparison_dir(model, reference, candidate, n, partial=pairing.is_partial,
                                 root=out_root)
    (out / "manifest.json").unlink(missing_ok=True)
    write_csv(out / "pairing.csv", pairing.report())
    write_csv(out / "metrics_paired.csv", metrics)
    write_csv(out / "habitable_paired.csv", habitable)
    write_csv(out / "per_seed_metrics.csv", variants.per_seed_metrics(pair))
    if selection is not None:
        write_csv(out / "selection_summary.csv", selection[0])
        write_csv(out / "selection_facts.csv", selection[1])
    if selection_diff is not None:
        write_csv(out / "selection_differences.csv", selection_diff)
    report = variants.build_report(pair, metrics, habitable, selection, selection_diff)
    (out / "report.md").write_text(report, encoding="utf-8")
    write_json(out / "manifest.json", {           # last: marks the comparison complete
        "created_at": now(), "model": model, "reference": reference, "candidate": candidate,
        "n_requested": n, "dataset_sha256": pairing.dataset_fingerprint,
        "seeds_paired": pairing.seeds, "seeds_excluded": {
            "only_in_candidate": pairing.excluded_a_only,
            "only_in_reference": pairing.excluded_b_only},
        "partial": pairing.is_partial,
        "compat_hash": {reference: pair.reference_manifest["compat_hash"],
                        candidate: pair.candidate_manifest["compat_hash"]},
        "verified": ["dataset fingerprints equal", "split seeds unique", "planet identifiers "
                     "present and unique", "held-out planet sets equal", "labels equal per "
                     "planet", "rows aligned by identity", "confusion matrices consistent"],
        "caveats": list(variants.CAVEATS),
        "git": git_info(),
    })
    mcc = metrics.set_index("column").loc["mcc"]
    log.info("%s: %s vs %s over %d split(s) (excluded: %s) -> %s\n  MCC %s %.4f, %s %.4f, "
             "difference %+.4f", model, candidate, reference, len(pairing.seeds),
             pairing.excluded_text(), relative(Path(out)), candidate, mcc["candidate_mean"],
             reference, mcc["reference_mean"], mcc["mean_difference"])
    return out
