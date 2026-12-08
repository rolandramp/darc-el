from __future__ import annotations

from django.contrib import admin
from django.urls import path

from webapp.analysis_views import analysis_page, analysis_run_page, benchmark_csv, run_findings_csv
from webapp.views import document_page, home, model_interaction, monitor

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", home, name="home"),
    path("monitor/", monitor, name="monitor"),
    path("document/", document_page, name="document"),
    path("model/", model_interaction, name="model_interaction"),
    path("analysis/", analysis_page, name="analysis"),
    path("analysis/benchmark.csv", benchmark_csv, name="benchmark_csv"),
    path("analysis/runs/<str:run_id>/", analysis_run_page, name="analysis_run"),
    path("analysis/runs/<str:run_id>/findings.csv", run_findings_csv, name="analysis_run_csv"),
]
