# Reports

> build multi-page PDF reports, publish custom reports to ReportStore, and attach/link reports to any artifact (DataSource, FeatureSet, Model, Endpoint)

A **report** is a document someone forwards to a colleague who was not in the room; `plotting`
covers one figure answering one question on screen. Build one when the user asks for a report,
a PDF, or something to share.

## Where it goes

A report is a file on someone's disk, so the path is the user's call. Their report directory
(the Workspace block of your system prompt) is the default; with none set, ask. Name the file
before building and check it does not exist:

```python
report_dir = ConfigManager().get_config("BOSCO_REPORT_DIR")  # None if not configured — ask the user
out_pdf = os.path.join(report_dir, "mouse_pk_intake.pdf")
print(out_pdf, "| exists already?", os.path.exists(out_pdf))
```

`report.save` refuses to replace a file without `overwrite=True`. On success, give the user the
full path and size. Save the script that built the report next to it, under the same name.

## ReportStore Naming Convention

Standard artifact-first layout (so `report_store.list(prefix="/models/<name>")` lists every report for an artifact):

- **Auto reports** (Workbench-owned, never overwrite with custom reports):
  - `/data_sources/<name>/auto/data_quality`
  - `/feature_sets/<name>/auto/data_quality`
  - `/models/<name>/auto/model_performance`
- **Artifact-specific custom reports**:
  - `/<artifact_type>/<artifact_name>/custom/<report_name>`
  - e.g. `/models/percent-f-mouse-po-reg-chemprop-1-dt/custom/percent_f_dose_feature_report`
  - e.g. `/feature_sets/percent_f_mouse_po_cmpd_f1/custom/percent_f_model_readiness`
- **Multi-artifact / shared project reports** (linked to several artifacts via `add_report()`):
  - `/shared/<topic>/<report_name>` (e.g. `/shared/percent_f_model/percent_f_data_quality`)

## Publishing a Custom Report to an Artifact

When a user asks to **publish** or **attach** a custom report to an artifact (e.g. *"publish report xyz to model abc"*), follow a simple **two-step process**:

1. **Step 1 — Make sure the report is in `ReportStore`**
   - Check `report_store.list()` first in case the report is already uploaded.
   - Otherwise find the source: check the user's REPL namespace for a `Report` object, or search `BOSCO_REPORT_DIR` recursively (`Path(report_dir).rglob("*.pdf")`), since report repos organize reports in per-topic subdirectories (e.g. `percent_f_model/percent_f_mouse_model.pdf`).
   - Use `/<artifact_type>/<artifact_name>/custom/<report_name>` for a single-artifact report, or `/shared/<topic>/<report_name>` if the report will be linked across multiple artifacts (never overwrite `.../auto/...`). Check `report_store.check(loc)` first; if it already exists, confirm before overwriting (per Safety).
   - Upload with `loc = report_store.upsert(loc, source)` (accepts a `Report`, local `.pdf` path, or `bytes`).
2. **Step 2 — Associate the link with the artifact**
   - Verify the target artifact (`DataSource`, `FeatureSet`, `Model`, or `Endpoint`) exists, then attach via `artifact.add_report(loc)`.
   - The link appears automatically under **Reports** on that artifact's Dashboard details panel (labeled by the basename, e.g. `percent_f_dose_feature_report`).

```python
from pathlib import Path
from workbench.api import DataSource, FeatureSet, Model, Endpoint
from workbench.utils.config_manager import ConfigManager
from workbench.utils.dashboard_utils import report_dashboard_url

# Step 1: find the PDF (in report_store or recursively under BOSCO_REPORT_DIR) and ensure it is stored
report_dir = ConfigManager().get_config("BOSCO_REPORT_DIR")
matches = sorted(Path(report_dir).rglob("*xyz*.pdf")) if report_dir else []
pdf_path = matches[0]  # confirm with the user if multiple matches

model = Model("abc")
assert model.exists(), "Check exact artifact name before linking"

loc = f"/models/{model.name}/custom/{pdf_path.stem}"             # or /shared/<topic>/<stem> if multi-artifact
if not report_store.check(loc):                                  # if True, confirm before overwriting
    loc = report_store.upsert(loc, pdf_path)                     # accepts Report, PDF path, or bytes

# Step 2: associate the ReportStore link with the artifact
model.add_report(loc)

print("Published:", loc)
print("Linked reports:", model.get_reports())
print("Dashboard link:", report_dashboard_url(loc))              # None if DASHBOARD_URL is unset
```

Managing links:
- **Inspect links**: `artifact.get_reports()`
- **Unlink from one artifact** (keeps the PDF in `ReportStore`): `artifact.remove_report(loc)`
- **Delete PDF from `ReportStore`** (confirm first — irreversible): `report_store.delete(loc)`

## ReportStore and Auto Reports

`ReportStore` mirrors `DFStore` (rooted under `s3://<WORKBENCH_BUCKET>/reports/`). Both `ReportStore`
and a ready-to-use `report_store` instance are pre-loaded in the REPL, and `show()` opens any PDF
cross-platform (macOS, Windows, Linux):

```python
pdf = report_store.get("/data_sources/f_percent_assay_processed_ds_raw/auto/data_quality")
show(pdf)                                                # accepts PDF bytes, local .pdf path, or Report

report_store.list(prefix="/models/abc")                  # all auto + custom reports for model abc
report_store.summary(prefix="/models")
```

To share a report, give the recipient its location: anyone with Workbench access can `get()` and
`show()` it.

- **Auto Reports** run automatically on `onboard()` (and can be refreshed via
  `artifact.generate_auto_report()`):
  - `DataSource` & `FeatureSet` -> **Auto Data Quality** (`/data_sources/<name>/auto/data_quality`,
    `/feature_sets/<name>/auto/data_quality`), pulling up to 100k rows and auto-resolving a regression
    target from `workbench_target` or downstream models to include Model Readiness.
  - `Model` -> **Auto Model Performance** (`/models/<name>/auto/model_performance`), from
    `default_inference_run()` -> `"validation"` -> `"training"`, including High-Residual &
    Neighborhood (HTG) analysis when SMILES or numeric features are present.
  - `Endpoint` -> no auto report (supports attaching custom reports via `add_report()`).
- **Page 1 Input provenance (`InputInfo`)**: pass `input_info=InputInfo(...)` to `Report(...)`
  to show an Input summary box on Page 1 with an optional clickable PDF link to the upstream
  artifact's report (Auto Reports populate this automatically across `Model -> FeatureSet -> DataSource`).

## Report and sections

`workbench.reports` composes a report from sections. Each turns an analysis result into pages
and carries the rows behind every count:

```python
from workbench.reports import Report, sections
from workbench.utils.pandas_utils import compare_keyed, data_quality

report = Report("Mouse PK intake", summary="The collected arms match the DataSource; 15 are new.")
report.add(sections.comparison(compare_keyed(collected, existing, on="batch"), "Archive", "DataSource"))
report.add(sections.data_quality(data_quality(collected, key="batch"), title="Archive data quality", about="Archive"))
report.add(sections.performance(pred_df, "cmax", by="project", key="batch", log=True, unit="ng/mL"))
report.save(out_pdf)
```

| section | takes | shows |
|---|---|---|
| `sections.comparison` | `compare_keyed(left, right, on=...)` | how rows were compared, a Venn of the overlap, what is fine and what needs a look, then the rows to look at |
| `sections.data_quality` | `data_quality(df, key=...)` | findings worst first beside a box plot per column with outliers, the target's noise floor, model readiness (OOF scatter, learning curve, suspect compounds), then the rows behind each warning |
| `sections.bateman_quality` | `bateman_quality(df, ...)` | hero Bateman manifold plot (`y = e^-x`), findings table, and color-coded row triage (`unit_mismatch`, `impossible_shape`, `multi_compartment`, `prolonged_abs`, `flip_flop`, `mass_balance_mismatch`) |
| `sections.performance` | a predictions frame | metric tiles, residual-colored predicted vs measured (±1/±2 RMSE or fold bands + OLS + stats inset), tail-colored error histogram, breakout by a column, largest errors, and High-Residual & Neighborhood (HTG) triage when SMILES or `features` are present |
| `sections.archive` | `Archive.read(...)` | where the Archive is, files read and unreadable, the reasons |

- `Report(title, name=None, summary=None, filters=None, notes=None)`. `summary` is the one
  sentence only a person can write; `filters` lists what the numbers are limited to (species,
  route, rows left out and why), shown on page 1; `notes` see below.
- Page 1 is always a summary: the sentence, the filters, general notes, then one card per
  section. A report with no summary and no cards is refused.
- The PDF navigates: a card opens its section, every later page has a `SUMMARY` link back, and
  the sections are the PDF's bookmarks.
- `report.save(path, overwrite=False, publish=True)` lints every page, writes the PDF, and
  publishes each section's frames to `/reports/<name>/<frame>` in the `DFStore`, replacing the
  previous run's. Tables of rows say how many are shown and where all of them are; a closing
  page lists the frames. `publish=False` skips the store.
- Every section starts on a fresh page; a page that overflows continues with the same headline
  marked "Continued".

Section options worth knowing:

- `comparison(..., locations={"Archive": "s3://bucket/prefix"})` prints where each side lives,
  under its name on the Venn and in full in the method table. `by="year"` draws the one-sided
  rows broken down by a column beside the Venn. `max_rows` caps the rows shown per bucket.
- `compare_keyed(..., scope=["route"], rtol=0.02, repeats="values")`: rows whose scope values
  the other side never holds are set aside as "not expected"; `repeats="values"` judges a key
  held by several rows on its values, for raw data where row counts are loose.
- `performance(..., log=True)` is for positive quantities such as PK parameters: log axes,
  metrics on log10 values, GMFE and the share within 2x, 3x and 10x.
- `data_quality(..., target=..., replicate_key=..., log_scale=...)` estimates the target's noise
  floor: the pooled SD of repeat measurements of one `replicate_key` (default `key`), with the
  RMSE and R² no model can beat on data that noisy. Set `replicate_key` to what was measured
  (the compound, not the row id) and `log_scale` to the scale a model is fit on; it defaults to
  log10 for a positive, skewed target, which can double the R² ceiling. `noise_floor(df, target,
  replicate_key)` and `noise_floor_comparison(df, target, replicate_key, condition_cols=...)` in
  `pandas_utils` give the same estimate alone (plus `NoiseFloor.scattered()` for per-key variance
  share). When the target is positive, `data_quality` attaches the alternate scale at `noise.alt`,
  and `sections.data_quality` renders a linear-vs-log10 comparison table alongside
  `replicate_spread` and `replicate_ceiling_curve` (`max_r2_of_mean(n)`).
- `data_quality(..., target=..., features=..., smiles_col=..., metadata_cols=...)` also runs
  `model_readiness` automatically when `features` or a `smiles` column is present (`N >= 25`),
  grouping CV folds by `replicate_key` when keys repeat. It adds a **Model readiness** subsection
  with XGBoost MSE/Huber, Ridge, and kNN probes, the empirical chemical **semivariogram**
  (`readiness_variogram`, anchored against the replicate floor at similarity 1.0), learning curve,
  metadata residual shifts, and a hero **Compound triage** OOF scatter with color-coded category
  sections below. Published frames: `<name>_readiness_findings`, `<name>_readiness_probes`,
  `<name>_readiness_rows`, `<name>_readiness_suspects`, `<name>_readiness_metadata`, and
  `<name>_readiness_variogram`. Call `model_readiness(df, target, ...)` in
  `workbench.algorithms.models.model_readiness` for the analysis alone, or pass `readiness=False`
  to skip it.
- `about=` on `data_quality` and `performance` names the artifact the frame came from, so the
  report's notes on it show there. Keep section `title=` concise (~40 chars) and put full
  artifact names in `about=` or `filters=`. A comparison is about both its sides.

One-call helpers:
- `model_performance_report(endpoint_name, df, out_pdf, by=..., key=...)` from `workbench.reports.model_performance`
- `data_quality_report(df, out_pdf, key=..., target=..., features=...)` from `workbench.reports.data_quality`

## Notes

A note says what the sections cannot: a caveat specific to this data.

```python
from workbench.reports import Note

note = Note("10 arms in the Upload sheets carry another arm's values.", severity="serious",
            about="Archive", details=corrected_arms)
report = Report("Mouse PK intake", notes=[note])
```

- `severity` is `serious`, `warning` or `info`; the note's `NOTE [n]` badge is red, dark yellow
  or green.
- A note `about` an artifact is printed once, in the section about that artifact alone (else
  the first to involve it). Every other section involving it gets a badged line that links to
  it, and their cards carry the badge; a serious note makes them read "Needs a look". A note
  with no `about` is printed on the summary page. A note about something no section covers is
  refused.
- `details` is a frame of the rows the note is about: the first 10 are tabled under the note,
  and all of them are published as `note_<n>`.

## Cards

Each section's card is a `Summary(label, headline, stats, chart, hero, needs_action, size)`.
`hero` is the one number it leads with and what it counts; `needs_action` gives it a "Needs a
look" or "Fine" status. `size` is `"full"`, `"half_width"` (two side by side, no chart) or
`"half_height"` (full width, hero and stats only); `sections.archive(..., card_size=...)` picks
its own, half height by default.

## Archive: a client's pile of files

`workbench.utils.archive.Archive` owns where a client's files are, a local copy, and running a
reader over each. The reader is the client's code: one file in, that file's rows out, raising
on a file it cannot read.

```python
from workbench.utils.archive import Archive

archive = Archive("s3://bucket/pk_studies", read_upload, pattern="*.zip")
archive.files()                                        # path within the Archive, name, key, size, modified
archive.fetch("~/work/datasets/pk_studies")            # copies an S3 Archive locally, skipping what is there
result = archive.read("~/work/datasets/pk_studies", workers=8)
result.rows, result.unreadable                         # rows with source_file (its path) and source_row
report.add(sections.archive(result, archive))
```

- The location is an S3 prefix (a whole bucket works) or a local or network directory, which
  is read in place. The local copy keeps each file's path within the Archive. Pass `boto3_session=` when the Workbench role cannot read the bucket.
- `name` (default "Archive") is what the comparison labels it and what `Note(about=...)` names;
  pass `locations={archive.name: archive.location}` to the comparison.
- With `workers > 1` the reader must be a module-level function.

## A section of your own

A section is a function that lays its blocks down with a `Paginator` and returns its pages.
Wrap it in a `Section` to give it frames, a card and the artifacts it is about:

```python
from workbench.reports import Paginator, Panel, Section, Summary

def method(report):
    flow = Paginator(report, "How the archive was read", "413 workbooks.")
    flow.notes(["Archive"])
    flow.tiles([("Workbooks", "413"), ("Unreadable", "2")])
    flow.para("Each workbook carries its parameters twice ...")
    flow.charts(0.2, Panel(0.2, 0.6, lambda ax: ax.hist(sizes)))
    flow.label("Unreadable workbooks")
    flow.table(["workbook", "reason"], rows, frame="unreadable", count=len(unreadable))
    return flow.figs

card = Summary("Method", "413 workbooks were read.", [("Workbooks", 413)], hero=("413", "workbooks"))
report.add(Section(pages=[method], frames={"unreadable": unreadable}, summary=card, about=["Archive"]))
```

The paginator turns the page when the next block does not fit, splits a table by rows (never
leaving fewer than three on a page), and keeps a `label` with the block it heads. Blocks:
`tiles`, `para`, `lines`, `label`, `heading` (a sub-part with a rule), `table` (with `frame=` and
`count=` it prints the rows line), `where`, `charts(height, *Panel(x0, width, draw))` for a row of
charts at one height, `notes`, `gap`, and `block(height, draw)` for anything else, where
`draw(fig, y)` draws at the cursor and returns the `y` to continue at. Footer, page number, axes
fit and save are done by the report.

The section charts work on their own, each taking an optional `ax`:
`workbench.utils.plots.performance` (`pred_vs_actual`, `residuals`, `breakout_bars`,
`residual_triage_scatter`, `error_vs_similarity`, `error_vs_htg`) and
`workbench.utils.plots.data` (`overlap_venn`, `one_sided_bars`, `quality_list`, `outlier_box`,
`replicate_spread`, `replicate_ceiling_curve`, `readiness_oof`, `readiness_learning_curve`,
`readiness_variogram`, `bateman_manifold`).

## Writing a report that reads

- **Lead with the answer.** Page 1 should let a reader stop there usefully informed; caveats
  next, method late, detail last.
- **Lead with a picture.** A section opens with a chart; a table backs it up.
- **Every count has its rows.** Publish the frame behind it; the sections do.
- **Table length rule (15 / 10):** If a table has 15 or fewer rows, show the whole table. If it
  has more than 15 rows, show only 10 rows and print the `DFStore` location for the full table
  underneath (`flow.table(..., frame=..., count=len(df))`).
- **Missing data severity:** Highlight missing values as `warn` only when they directly or
  indirectly impact modeling (keys, target, SMILES, features, units, assay conditions, source/batch
  metadata); report missingness on carried-along non-modeling columns (comments, graphs, salts,
  unrelated sibling endpoints) concisely as `info`.
- **State every filter** in `filters=`; a reader who does not know one was applied reads every
  count wrong.
- **Define every metric in the document**, with a sentence on how to read a value ("GMFE 1.5
  means the typical point is off by 50% either way"). When a report uses domain, PK, or statistical
  jargon (`dex`, `GMFE`, `mpk`, `gmean`, `Butina`, `ABT`, etc.) that a lay reader may not know,
  add a **Definitions** page at the end as `Section(pages=[...], frames={}, summary=None)` — it
  gets a bookmark without crowding Page 1's summary cards, and stays out of `DFStore` (`DFStore`
  is for data frames, not static prose).
- **Render equations as mathtext.** Never leave formulas in prose or tables as raw ASCII carets
  and slashes (`10^MAE`, `F = (AUC_po / Dose_po) / ...`); render display equations in STIX with
  `report.equation(fig, y, tex)` (wrapped in `flow.block(...)` inside a `Paginator`) and use
  mathtext for mathematical axis labels.
- **Titles state conclusions**, left-aligned: "Fit quality degrades with flag load", not
  "GMFE vs flags".
- **Avoid text walls — write for skimmers.** Humans do not read dense multi-paragraph prose blocks
  packed with numbers. Keep any `flow.para()` to 2–3 lines max, never stack two dense paragraphs
  back-to-back, and break multi-point findings, caveats, or metric walk-throughs into scannable
  bullets (`flow.lines`), sub-headings (`flow.heading`), KPI tiles (`flow.tiles`), highlighted
  table rows (`hl_row=`), callouts/color accents, or visuals.
- Exemplars: one clean and one broken, not two clean.

## Page craft (`workbench.utils.plots.report`)

The look and the low-level helpers the sections are built on. `report.theme()` sets fonts,
STIX maths and the softened palette (`INK BODY MUTED RULE HAIRLINE ACCENTS`); the margins are
`L R`. Helpers take and return the `y` cursor: `new_page`, `head`, `sec`, `para`, `equation`,
`table`, `stat_row`, `stat_tiles`, `panel`, `badge`, `rule`, `footer`; `tidy(ax, title)` styles
an axes, `text_width` measures, `navigate` adds links and bookmarks to a written PDF, and
`audit` / `save` lint and write a hand-built report.

Facts that bite:

- **Fonts.** `theme()` resolves a preference chain (Avenir Next, Helvetica Neue, ... DejaVu
  Sans) and returns what it got, so a report renders on a machine without the Mac faces.
  Headings are drawn bold explicitly: newer matplotlib registers every weight of a `.ttc` and
  would otherwise pick the regular one.
- **Equations.** Use mathtext (`report.equation(fig, y, report.EQ["gmfe"])`), never carets and
  slashes. STIX ships with matplotlib, so maths renders everywhere; `usetex=True` needs LaTeX on
  every machine.
- **Missing glyphs.** Nice faces lack `->` and `<-`; matplotlib draws a box without complaint.
  The text helpers swap the known offenders, and `audit` reports the rest.
- **Tables** take no column positions: every cell is measured, numeric columns range right, and
  a table too wide for the page is set smaller, then its longest cells trimmed.
- **Measure, do not eyeball.** `text_width(s, size, font)` gives a string's width in figure
  units; a guessed column pitch collides the moment the data changes.
- **Lint.** `audit` finds text hitting text and missing glyphs, not content off the page; the
  paginator keeps blocks above the page floor. `fit_axes` shrinks an axes until its titles and
  tick labels clear the text around it.
- **`loc="left"` titles** are `ax._left_title`, not `ax.title`, which stays empty; code reading
  a title back must check both.
- Pass `rasterized=True` to a scatter with thousands of points; it keeps the PDF small.
