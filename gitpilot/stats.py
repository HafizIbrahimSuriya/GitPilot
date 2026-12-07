"""Repo statistics. GitHub only exposes the LAST 14 DAYS of traffic, so every refresh is merged into a
local per-day store (~/.gitpilot/stats) and 'total views' keeps growing over time."""
from __future__ import annotations

import json

from . import config, gh


def _file(full):
    return config.STATS_DIR / (full.replace("/", "__") + ".json")


def _load(full) -> dict:
    try:
        return json.loads(_file(full).read_text("utf-8"))
    except Exception:
        return {"views": {}, "clones": {}}


def refresh(full: str) -> dict:
    info = gh.api(f"repos/{full}")
    data = _load(full)
    row = {"repo": full, "private": info.get("private"), "stars": info.get("stargazers_count", 0),
           "forks": info.get("forks_count", 0), "watchers": info.get("subscribers_count", 0),
           "open_issues": info.get("open_issues_count", 0), "traffic": "ok"}
    try:
        v, c = gh.traffic(full, "views"), gh.traffic(full, "clones")
        for it in v.get("views", []):
            data["views"][it["timestamp"][:10]] = {"count": it["count"], "uniques": it["uniques"]}
        for it in c.get("clones", []):
            data["clones"][it["timestamp"][:10]] = {"count": it["count"], "uniques": it["uniques"]}
        row.update(views_14d=v.get("count", 0), visitors_14d=v.get("uniques", 0),
                   clones_14d=c.get("count", 0))
        _file(full).write_text(json.dumps(data), "utf-8")
    except gh.GhError as e:
        row["traffic"] = "no access" if "403" in str(e) or "push access" in str(e).lower() else "unavailable"
        row.update(views_14d=0, visitors_14d=0, clones_14d=0)
    row["views_total"] = sum(d["count"] for d in data["views"].values())
    row["clones_total"] = sum(d["count"] for d in data["clones"].values())
    row["tracking_since"] = min(data["views"]) if data["views"] else ""
    return row


def totals(owner: str | None = None, limit: int = 100, include_forks: bool = False, progress=None) -> dict:
    repos = [r for r in gh.list_repos(owner, limit) if include_forks or not r["isFork"]]
    rows = []
    for i, r in enumerate(repos):
        if progress:
            progress(f"{i + 1}/{len(repos)} {r['nameWithOwner']}")
        try:
            rows.append(refresh(r["nameWithOwner"]))
        except gh.GhError:
            continue
    keys = ["stars", "forks", "watchers", "open_issues", "views_14d", "clones_14d", "views_total", "clones_total"]
    tot = {k: sum(x.get(k, 0) or 0 for x in rows) for k in keys}
    tot["repos"] = len(rows)
    return {"totals": tot, "repos": sorted(rows, key=lambda x: -(x["views_total"] + x["stars"]))}
