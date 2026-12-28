"""Command-line entry point for running a BSS mapping (also called from MATLAB).

Usage::

    python -m bss_mapper <params.json> <bi|mono> <cv_mode> [--Hemi Right|Left] [--output DIR]

Arguments:
    params.json: full path to the JSON parameter file.
    bi|mono: mapping mode (bipolar or "monopolar").
    cv_mode: ``circular`` for the full-cohort pipeline, otherwise the k-fold
        cross-validation mode passed on as ``cv_folds``: ``10-fold`` (folds of leads), ``10-fold-subject``
        (folds of patients), ``LOLO``
        (leave-one-lead-out), ``LOPO`` (leave-one-patient-out) or ``LORO``
        (leave-one-recording-out).
    --Hemi: optional, ``Right`` or ``Left``; analyze only recordings whose
        ``Hemi`` column has this value.
    --output: optional folder for all results (created if needed); default
        ``mapping_results_<YYYYmmdd_HHMMSS>`` in the current directory.
"""

import argparse
import json
from functools import partial

import pandas as pd

from bss_mapper.output_dir import absolute_input_paths, run_in_output_dir


def run(params: dict, mapping_mode: str, cv_mode: str) -> list[pd.DataFrame]:
    """Run the selected pipeline for every recording type in ``params``.

    Returns the per-recording results of each recording type.
    """
    recording_types = params["signal_params"]["recording_types"]

    if cv_mode == "circular":
        if mapping_mode == "bi":
            from bss_mapper.pipelines.bss import run_biMapper_mapping as run_pipeline
        else:
            from bss_mapper.pipelines.mono import run_monoMapper_mapping as run_pipeline
    else:
        if mapping_mode == "bi":
            from bss_mapper.pipelines.bss_kfold import (
                run_biMapper_kFold_mapping as run_pipeline,
            )
        else:
            from bss_mapper.pipelines.mono_kfold import (
                run_monoMapper_kFold_mapping as run_pipeline,
            )
        run_pipeline = partial(run_pipeline, cv_folds=cv_mode)

    recording_results = []
    for recording_type in recording_types:
        results = run_pipeline(params, recording_type)
        recording_results.append(results.assign(recording_type=recording_type))

    if params["postprocessing"]["plot_result"]:
        from bss_mapper.braindeer import braindeer_available, braindeer_screenshots
        from bss_mapper.plotting_light import plot_results_light

        stat_params = params["stat_params"]
        report_file = (
            f"{'_'.join(recording_types)}_{stat_params['test_type']}_"
            f"{stat_params['test_against']}_results_light_{mapping_mode}_{cv_mode}_"
            f"{params['Nmap_thresholding']['NmapThreshold']}_"
            f"{params['threshold_factor']}.html"
        )
        # With at most two leads (one patient, as BrainDeer shows a single
        # reconstruction, path2reco),
        # visualize recording fields and stat. maps with BrainDeer (before the
        # reports, so that their points can link to the recording-field screenshots)
        # and write one report per lead with its screenshots.
        all_results = pd.concat(recording_results, ignore_index=True)
        leads = all_results.groupby(["ID", "Hemi"]).ngroups
        screenshots = None
        if (
            params["recording_fields"]["export_RFs"]
            and cv_mode == "circular"
            and mapping_mode == "bi"
            and leads <= 2
            and braindeer_available()
        ):
            screenshots = braindeer_screenshots(
                params, recording_types, recording_results
            )

        plot_results_light(
            recording_results,
            report_file=report_file,
            title=(
                f"BSS mapping results: {', '.join(recording_types)} "
                f"({stat_params['test_type']}, {mapping_mode}polar, {cv_mode})"
            ),
            cv_mode=cv_mode,
        )

        if screenshots is not None:
            for (lead_id, hemi), lead_results in all_results.groupby(["ID", "Hemi"]):
                lead = f"{lead_id}_{hemi}"
                plot_results_light(
                    lead_results,
                    report_file=report_file.replace(".html", f"_{lead}.html"),
                    title=(
                        f"BSS mapping results, lead {lead}: "
                        f"{', '.join(recording_types)} "
                        f"({stat_params['test_type']}, {mapping_mode}polar, {cv_mode})"
                    ),
                    images=screenshots.get(lead, []),
                    cv_mode=cv_mode,
                )

        # from bss_mapper.plotting import plot_results

        # plot_results(
        #     params,
        #     recording_types,
        #     DBS_cohort=False,
        #     color_by_channel=True,
        #     find_match=True,
        #     trasparency_threshold=0.9,
        #     mapping_mode=mapping_mode,
        # )

    return recording_results


def main(argv: list[str] | None = None) -> None:
    """Parse ``argv`` (defaults to ``sys.argv[1:]``) and run the mapping."""
    parser = argparse.ArgumentParser(
        prog="bss_mapper",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("params_file", help="full path to the JSON parameter file")
    parser.add_argument("mapping_mode", choices=["bi", "mono"])
    parser.add_argument(
        "cv_mode",
        help="'circular', '10-fold', '10-fold-subject', 'LOLO', 'LOPO' or 'LORO'",
    )
    parser.add_argument(
        "--Hemi",
        choices=["Right", "Left"],
        default=None,
        help="analyze only recordings from this hemisphere",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="folder for all results (created if needed); "
        "default: ./mapping_results_<timestamp>",
    )
    args = parser.parse_args(argv)

    with open(args.params_file) as fp:
        params = json.load(fp)
    params["hemisphere"] = args.Hemi
    absolute_input_paths(params)

    with run_in_output_dir(args.output):
        run(params, args.mapping_mode, args.cv_mode)


if __name__ == "__main__":
    main()
