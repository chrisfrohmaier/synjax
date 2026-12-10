"""Point every SYN++ control file here at this machine's ES data.

SYN++ needs full paths to its line lists (opacity: line_dir, ref_file), so the
control files carry the path of the machine they were written on. Run this once on
a new machine, from the repository's root:

    .venv/bin/python validation/synpp/set_es_paths.py

It finds the data as synjax does (SYNJAX_ES_DATA, else ~/local/share/es) and rewrites
only those two lines. To keep the edited files out of git on that machine:

    git update-index --skip-worktree validation/synpp/*.yaml
"""
import re
from pathlib import Path

from synjax.atomic import find_es_data

data = find_es_data()
for f in sorted(Path(__file__).resolve().parent.glob("*.yaml")):
    text = f.read_text()
    new = re.sub(r"(line_dir:\s*)\S+", rf"\g<1>{data / 'lines'}", text)
    new = re.sub(r"(ref_file:\s*)\S+", rf"\g<1>{data / 'refs.dat'}", new)
    if new != text:
        f.write_text(new)
        print(f"{f.name}: now uses {data}")
