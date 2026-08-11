"""Request-scoped accessors for the objects the app owns.

State lives on `app.state`, created once in the lifespan, so a test can build an
app with its own settings and data source without touching module globals.
"""

from __future__ import annotations

from fastapi import Request

from cslapi.config import Settings
from cslapi.engine import SignalEngine
from cslapi.feed import Hub, LiveFeed


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_engine(request: Request) -> SignalEngine:
    return request.app.state.engine


def get_hub(request: Request) -> Hub:
    return request.app.state.hub


def get_feed(request: Request) -> LiveFeed:
    return request.app.state.feed
