# Workbench Report Storage

## Why Report Storage?
Reports (PDFs built by `workbench.reports` or external scripts) need a shared, addressable home alongside DataSources, FeatureSets, Models, and Endpoints. `ReportStore` mirrors `DFStore` for PDF reports, storing them under `s3://<WORKBENCH_BUCKET>/reports/` in any logical namespace so they can be linked to Workbench artifacts and viewed directly inside the Workbench Dashboard.

## Examples

```py title="Using Report Store"
from workbench.api import Model, ReportStore

report_store = ReportStore()

# Store a PDF from a local path, bytes, or a workbench.reports.Report object
loc = report_store.upsert("/harmony/cmax/cmax_model", "cmax_model.pdf", metadata={"author": "briford"})

# List and inspect reports
report_store.list(prefix="/harmony")
report_store.summary()
report_store.metadata(loc)

# Retrieve raw PDF bytes or download to disk
pdf_bytes = report_store.get(loc)
report_store.get(loc, dest_path="/tmp/cmax_model.pdf")

# Link to any Workbench artifact (appears as a PDF link in the Dashboard)
Model("aqsol-regression").add_report(loc)

# Delete a report
report_store.delete(loc)
```

For full guides on Auto Reports, report sections (`Data Quality`, `Model Readiness`, `Model Performance`, `Data Comparison`, `Bateman PK Quality`, `Archive Intake`), and Dashboard display, see the **[Reports](../reports/index.md)** documentation.

::: workbench.api.report_store
