"""``python -m chatmux``: same as the ``chatmux`` console script (cli.main).

Handy when the venv's Scripts/bin directory is not on PATH. Note that ``chatmux mcp`` speaks MCP over stdout,
so nothing may print to stdout on that path.
"""

from .cli import main

main()
