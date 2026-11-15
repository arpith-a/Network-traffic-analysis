"""
src/nta/__init__.py
-------------------
Package initialiser for the 'nta' (Network Traffic Analyzer) package.

What it does:
  Marks this directory as a Python package so that statements like
  'import nta' and 'from nta.config import get_config' work correctly
  after the package is installed with 'pip install -e .'.

Why it's (almost) empty:
  Keeping __init__.py minimal is a best practice. It avoids circular
  imports and means the package loads instantly. Each sub-module
  (config, logger, etc.) is imported only when it is actually needed.
"""

__version__ = "0.1.0"
__author__ = "Network Traffic Analyzer Team"
