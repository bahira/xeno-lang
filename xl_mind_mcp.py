#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Thin executable facade for the XENO-MIND zero-dependency MCP 2025-06-18 server."""
from __future__ import annotations

from xlc_core.mcp_mind import McpMindServer, main, print_client_config

__all__ = ["main", "McpMindServer", "print_client_config"]

if __name__ == "__main__":
    raise SystemExit(main())
