"""podrun -- rent a GPU, ship a job to it, get results back, stop paying.

Laptop side is stdlib-only and runs on stock macOS python3. The same package
is shipped to the instance, where `podrun.client` is what user code imports.
"""
__version__ = "0.2.0"
