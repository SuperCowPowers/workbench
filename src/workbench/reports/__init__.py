"""PDF reports composed from sections: model performance, data quality, data comparison, archive reads."""

from workbench.reports import sections
from workbench.reports.auto_report import auto_report_location, build_auto_report, publish_auto_report
from workbench.reports.paginator import Paginator, Panel
from workbench.reports.report import InputInfo, Note, Report, Section, Summary

__all__ = [
    "InputInfo",
    "Note",
    "Paginator",
    "Panel",
    "Report",
    "Section",
    "Summary",
    "auto_report_location",
    "build_auto_report",
    "publish_auto_report",
    "sections",
]
