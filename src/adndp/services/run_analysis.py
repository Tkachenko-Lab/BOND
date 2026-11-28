"""Read a calculation, localize its density, and write the results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from adndp.config.models import AnalysisConfig
from adndp.exporters.csv_export import export_bonds_csv
from adndp.exporters.json_export import export_json
from adndp.exporters.mkl_export import export_mkl
from adndp.exporters.molden_export import export_molden
from adndp.exporters.report import render_report
from adndp.methods.adndp import AdNDPMethod
from adndp.parsers.autodetect import get_parser
from adndp.services.history import append_history
from adndp.services.project_io import ensure_output_dir, to_jsonable, write_text



def run_analysis(input_path: Path, config: AnalysisConfig):
    """Run the analysis workflow from parse to artifact export."""
    input_path = input_path.resolve()
    parser_cls = get_parser(input_path)
    parsed_job = parser_cls.parse(input_path)
    with input_path.open('rb') as source:
        parsed_job.metadata['source_sha256'] = hashlib.file_digest(source, 'sha256').hexdigest()

    method = AdNDPMethod()
    bundle = method.run(parsed_job, config)

    output_dir = ensure_output_dir(input_path, config.output_dir)
    bundle.artifacts["output_dir"] = str(output_dir)

    if config.exports.write_report:
        write_text(output_dir / "report.md", render_report(bundle))
    if config.exports.write_json:
        export_json(output_dir / "results.json", bundle)
    if config.exports.write_csv:
        export_bonds_csv(output_dir / "bonds.csv", bundle)
    if config.exports.write_molden:
        export_molden(output_dir / "visualization" / "orbitals.molden", bundle)
    if config.exports.write_mkl:
        export_mkl(output_dir / "visualization" / "orbitals.mkl", bundle)

    trace_lines = [json.dumps(to_jsonable(event)) for event in bundle.trace]
    write_text(output_dir / "trace.jsonl", "\n".join(trace_lines) + ("\n" if trace_lines else ""))

    append_history(bundle, output_dir)
    return bundle
