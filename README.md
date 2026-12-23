# PDF Synthetic Chart Forensics

Agent skill (`SKILL.md`) and standalone zero-dependency Python scanner (`scripts/pdf_chart_forensics.py`) for auditing PDF papers to detect charts whose plotted data is synthetically generated via pseudo-random number generators (PRNGs) or parametric formulas.


> [!WARNING]
> NOTE: A false positive is likely due to random jitter, on-grid plot, toy examples, etc. ALWAYS USE A HUMAN TO CHECK FOR THE FINAL RESULTS TO CLAIM AGAINST A SPECIFIC PAPER.


## Requirements

- Python 3.8+
- `numpy`

No external PDF libraries are required for vector PDF streams (uses standard library `zlib` + regex stream extraction).

## Usage

### Standalone CLI

```bash
python3 scripts/pdf_chart_forensics.py /path/to/paper.pdf
```

Options:
- `--deep-prng`: expand seed search bank (`0..500` plus common seeds)
- `--stream-len <N>`: number of sequential PRNG draws per stream to scan (default: `3000`)
- `--obj <id>`: restrict audit to a specific PDF object ID
- `--json-out <path>`: save structured JSON report

### Install as an Antigravity Skill

Clone this repository into `~/.gemini/config/skills/pdf-synthetic-chart-forensics` (global) or `.agents/skills/pdf-synthetic-chart-forensics` (workspace-local).
