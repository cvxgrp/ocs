# Configuration file for the Sphinx documentation builder.
#
# For the full list of options see
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import re
from pathlib import Path

# -- Project information -----------------------------------------------------

project = "OCS"
copyright = "2026, Miria Feng and Stephen Boyd"
author = "Miria Feng and Stephen Boyd"

# The version is read from the package, so the site never disagrees with it.
_init = Path(__file__).resolve().parents[2] / "ocs" / "__init__.py"
__version__ = re.search(r'^__version__\s*=\s*"([^"]+)"', _init.read_text(), re.M).group(1)

release = __version__
version = __version__

# -- General configuration ---------------------------------------------------

extensions = ["sphinx.ext.mathjax", "sphinx.ext.autosectionlabel", "myst_parser",
              "sphinx_rtd_theme"]

# Section titles are labels, prefixed by their page, e.g. guide:Accuracy.
autosectionlabel_prefix_document = True

# The user guide and the transport page are the Markdown files in docs/,
# included by the pages of the same name here, so they stay the single source.
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3

# MathJax 4 breaks long inline formulas by default, which splits the symbols
# of the variable and data tables on a phone.  Keep inline math on one line.
mathjax4_config = {"output": {"linebreaks": {"inline": False}}}

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

pygments_style = "default"

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"


def setup(app):
    app.add_css_file("css/ocs_theme.css")


html_title = "OCS"
html_logo = "_static/ocs_wordmark.svg"
html_favicon = "_static/favicon.ico"
html_theme_options = {
    "logo_only": True,
}

html_static_path = ["_static"]
