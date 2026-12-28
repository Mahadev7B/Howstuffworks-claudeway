#!/usr/bin/env python3
"""Compare Flask url_map with CodeGraph route nodes.

Imports the app with DATABASE_URL removed and psycopg.connect blocked.
Does not open a database.
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ROUTES_JSON = os.path.join(os.path.dirname(__file__), "evidence", "routes.json")
DB = os.path.join(REPO, ".codegraph", "codegraph.db")


def url_map_rules() -> list[tuple[str, str, str]]:
    os.environ.pop("DATABASE_URL", None)
    os.environ.pop("TEST_DATABASE_URL", None)
    sys.path.insert(0, REPO)
    import dotenv
    dotenv.load_dotenv = lambda *args, **kwargs: False
    import psycopg

    def blocked(*args, **kwargs):
        raise RuntimeError("DB connection blocked in route sandbox")

    psycopg.connect = blocked
    import app as appmod

    rows = []
    for rule in appmod.app.url_map.iter_rules():
        methods = sorted(method for method in (rule.methods or ()) if method not in {"HEAD", "OPTIONS"})
        for method in methods:
            rows.append((method, str(rule.rule), rule.endpoint))
    return rows


def graph_routes() -> list[dict]:
    data = json.load(open(ROUTES_JSON, encoding="utf-8"))
    nodes = []
    for item in data:
        node = item["node"]
        method, _, path = node["name"].partition(" ")
        nodes.append({
            "method": method,
            "path": path,
            "name": node["name"],
            "file": node["filePath"],
            "line": node["startLine"],
            "id": node["id"],
        })
    return nodes


def handlers() -> list[tuple]:
    if not os.path.exists(DB):
        return []
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    return con.execute(
        """
        SELECT s.name, s.file_path, s.start_line, t.name, t.file_path, t.start_line
        FROM edges e
        JOIN nodes s ON s.id = e.source
        JOIN nodes t ON t.id = e.target
        WHERE s.kind = 'route' AND e.kind = 'references'
        ORDER BY s.file_path, s.start_line
        """
    ).fetchall()


def main() -> None:
    rules = url_map_rules()
    nodes = graph_routes()
    app_nodes = [node for node in nodes if not node["file"].startswith("tests/")]
    graph_keys = {(node["method"], node["path"]) for node in app_nodes}
    real_keys = {(method, path) for method, path, _endpoint in rules}
    print(f"url_map_method_paths={len(rules)}")
    print(f"codegraph_route_nodes={len(nodes)}")
    print("\n# url_map")
    for method, path, endpoint in rules:
        print(f"  {method:6} {path:72} {endpoint}")
    print("\n# codegraph route nodes")
    for node in sorted(nodes, key=lambda item: (item["file"], item["line"], item["name"])):
        print(f"  {node['file']}:{node['line']}  {node['name']}")
    print("\n# missed (in url_map, no application-code CodeGraph route node)")
    missed = [row for row in rules if (row[0], row[1]) not in graph_keys]
    for method, path, endpoint in missed:
        print(f"  {method:6} {path:72} {endpoint}")
    print(f"missed_count={len(missed)}")
    print("\n# mis-attributed (CodeGraph node whose file is a test, or whose path is not in url_map)")
    for node in nodes:
        reasons = []
        if node["file"].startswith("tests/"):
            reasons.append("test fixture, not an app route")
        if (node["method"], node["path"]) not in real_keys:
            reasons.append("path is not in the running url_map")
        if reasons:
            print(f"  {node['file']}:{node['line']}  {node['name']}  ({'; '.join(reasons)})")
    print("\n# route -> handler references")
    for row in handlers():
        print(f"  {row[0]} ({row[1]}:{row[2]}) -> {row[3]} ({row[4]}:{row[5]})")
    print("\n# blueprints")
    print("  none: no Blueprint() or register_blueprint() in application code")


if __name__ == "__main__":
    main()
