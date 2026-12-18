from __future__ import annotations

from django.contrib import admin
from django.urls import path

from webapp.analysis_views import analysis_page, analysis_run_page, benchmark_csv, run_findings_csv
from webapp.corpus_views import corpus_export, corpus_page
from webapp.document_views import document_page, ground_truth_download, rendition_page
from webapp.model_views import models_page
from webapp.prompt_views import prompt_set_page, prompts_page
from webapp.views import home, monitor

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", home, name="home"),
    path("monitor/", monitor, name="monitor"),
    path("models/", models_page, name="models"),
    path("document/", document_page, name="document"),
    path("document/ground-truth.xlsx", ground_truth_download, name="ground_truth_download"),
    path("document/rendition/<str:rendition>/<path:doi>/", rendition_page, name="rendition"),
    path("analysis/", analysis_page, name="analysis"),
    path("analysis/benchmark.csv", benchmark_csv, name="benchmark_csv"),
    path("analysis/runs/<str:run_id>/", analysis_run_page, name="analysis_run"),
    path("analysis/runs/<str:run_id>/findings.csv", run_findings_csv, name="analysis_run_csv"),
    path("corpus/", corpus_page, name="corpus"),
    path("corpus/export.csv", corpus_export, name="corpus_export"),
    path("prompts/", prompts_page, name="prompts"),
    path("prompts/<str:prop>/", prompt_set_page, name="prompt_set"),
]
