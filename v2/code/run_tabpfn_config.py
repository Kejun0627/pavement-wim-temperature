"""Execute one already-declared TabPFN configuration as an independent job.

This is an execution scheduler, not a model/configuration search.
"""
import argparse,hashlib,json,sys
from pathlib import Path
import run_tabpfn as experiment


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--configuration',required=True)
    args,remaining=parser.parse_known_args()
    all_configs=list(experiment.CONFIGS)
    chosen=[c for c in all_configs if c['name']==args.configuration]
    if not chosen:raise ValueError('Only a predeclared configuration can be scheduled')
    output_parser=argparse.ArgumentParser(add_help=False)
    output_parser.add_argument('--output',type=Path,required=True)
    output_args,_=output_parser.parse_known_args(remaining)
    output_args.output.mkdir(parents=True,exist_ok=True)
    (output_args.output/'execution_selection.json').write_text(json.dumps(dict(
        reason='Parallel execution of an unchanged predeclared model; no result-based selection',
        chosen=chosen,all_predeclared=all_configs,
        wrapper_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf8')
    experiment.CONFIGS=chosen
    sys.argv=[sys.argv[0],*remaining]
    experiment.main()
