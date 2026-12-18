"""Template filters for Model Parameters."""

from django import template

from webapp.model_parameters import parameter_cells

register = template.Library()

register.filter("parameter_cells", parameter_cells)
