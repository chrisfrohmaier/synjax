---
name: write-tutorial
description: Write or update a synjax tutorial notebook in notebooks/. Use this whenever library code in src/synjax is added or changed, whenever the user asks for documentation, a tutorial, a notebook or an explanation of how part of the code works, and before finishing any task that touched the physics. The project rule is that every part of the library has a beginner-friendly teaching notebook.
---

# Writing a synjax tutorial notebook

The notebooks teach how the library works. They are aimed at a beginner (a new PhD student, say) and are meant to be read like a well-written blog article with runnable code. The library holds the code; the notebook explains it.

## Structure of each section

For every idea, in this order:

1. **Physics in plain words.** What is happening and why it matters, before any symbols. Use a concrete picture (a beam of light, a slice of gas).
2. **The equation**, in LaTeX in a markdown cell using `$...$` and `$$...$$`. Define every symbol in the sentence around it.
3. **The code**, in small cells. Each cell does one thing. Comments say why, not what.
4. **A runnable example** with a plot or printed numbers, and a sentence saying what the reader should see.

Explain any JAX feature (`jit`, `grad`, `vmap`, `lax.scan`, sigmoid edges) the first time it appears, and why the model needs it.

Where synjax departs from SYN++, or picks one of several valid conventions (for example the first-order wavelength-to-speed mapping in tutorial 1, section 3), say so in the text, say why, and give the size of the effect. These notes should agree with "Differences from SYN++" in `docs/PLAN.md`.

Check every number quoted in the text (a dip at 6138 Å, a 9% gain) against the executed notebook. Text that quotes old numbers is the commonest way a tutorial drifts out of date.

## Whole notebook

- Title `# Tutorial N: ...` and a short opening paragraph on what the reader will build.
- Numbered `##` sections.
- The tutorial may define functions inline so the reader sees them grow; a final section must import `synjax` and check the library gives the same result (print the largest difference).
- End with a table mapping sections to library modules, and a short "next steps" list.
- Name files `notebooks/NN_short_name.ipynb`.

## Writing style

Follow the user's Orwell rules: no worn metaphors, short plain words, cut every needless word, active voice, concrete over abstract. Say "we" for the reader and author working together.

## Building and checking

Generate notebooks with `nbformat` from a script rather than hand-editing JSON. To change an existing notebook, write a short script that edits cells by index, and assert each cell's opening text before replacing it, so a shifted index fails loudly. Then run every code cell before finishing, using the project venv:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute notebooks/NN_name.ipynb --output /tmp/check.ipynb
```

Fix any failure, and read the printed outputs: the final library check should show a difference near machine precision. Do not commit executed outputs unless the user asks; save the edited notebook with no outputs.

## After writing

- Update the module table in `README.md` and the build order in `docs/PLAN.md` if the change affects them.
- If the change touches the physics, also run the `validate-against-synpp` skill.
- Earlier tutorials stay accurate: if a library change alters behaviour they describe, update them too.
