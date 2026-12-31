from __future__ import annotations

from django.contrib import admin
from django.urls import path

from webapp.analysis_views import (
    analysis_export,
    analysis_page,
    analysis_run_page,
    benchmark_csv,
    run_findings_csv,
)
from webapp.document_views import (
    document_page,
    document_pdf,
    document_text,
    document_view_page,
    ground_truth_file,
    ground_truth_values,
    rendition_page,
)
from webapp.model_views import models_page
from webapp.prompt_views import (
    prompt_set_download,
    prompt_set_page,
    prompt_set_restore,
    prompt_set_trial,
    prompt_set_upload,
    prompt_set_version_page,
    prompt_sets_upload,
    prompt_sets_zip,
    prompts_page,
)
from webapp.views import home, home_numbers, monitor, monitor_models, monitor_services

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", home, name="home"),
    path("numbers/", home_numbers, name="home_numbers"),
    path("monitor/", monitor, name="monitor"),
    path("monitor/services/", monitor_services, name="monitor_services"),
    path("monitor/models/", monitor_models, name="monitor_models"),
    path("models/", models_page, name="models"),
    path("document/", document_page, name="documents"),
    path("document/ground-truth/file", ground_truth_file, name="ground_truth_file"),
    path(
        "document/ground-truth/values/<path:doi>",
        ground_truth_values,
        name="ground_truth_values",
    ),
    path("document/view/<path:doi>/", document_view_page, name="document_view"),
    path("document/pdf/<path:doi>", document_pdf, name="document_pdf"),
    path("document/text/<str:rendition>/<path:doi>", document_text, name="document_text"),
    path("document/rendition/<str:rendition>/<path:doi>/", rendition_page, name="rendition"),
    path("analysis/", analysis_page, name="analysis"),
    path("analysis/benchmark.csv", benchmark_csv, name="benchmark_csv"),
    path("analysis/export.csv", analysis_export, name="analysis_export"),
    path("analysis/runs/<str:run_id>/", analysis_run_page, name="analysis_run"),
    path("analysis/runs/<str:run_id>/findings.csv", run_findings_csv, name="analysis_run_csv"),
    path("prompts/", prompts_page, name="prompts"),
    path("prompts/download.zip", prompt_sets_zip, name="prompt_sets_zip"),
    path("prompts/upload.zip", prompt_sets_upload, name="prompt_sets_upload"),
    path("prompts/<str:prop>/", prompt_set_page, name="prompt_set"),
    path("prompts/<str:prop>/download", prompt_set_download, name="prompt_set_download"),
    path("prompts/<str:prop>/upload", prompt_set_upload, name="prompt_set_upload"),
    path("prompts/<str:prop>/trial", prompt_set_trial, name="prompt_set_trial"),
    path(
        "prompts/<str:prop>/versions/<int:number>/",
        prompt_set_version_page,
        name="prompt_set_version",
    ),
    path(
        "prompts/<str:prop>/versions/<int:number>/restore",
        prompt_set_restore,
        name="prompt_set_restore",
    ),
]
