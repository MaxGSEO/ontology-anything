"""Verify public CLI output through an in-process FastMCP client."""
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

from fastmcp import Client
from auto_ontology_mcp.config import Settings
from auto_ontology_mcp.server import build_server


async def check(scratch):
    home = scratch / "store"
    settings = replace(Settings.from_env(), home=home, store_path=home / "ontology.db",
                       vault=None, token=None, semantic_search=False)
    async with Client(build_server(settings)) as client:
        async def call(tool, **args):
            response = await client.call_tool(tool, args)
            return json.loads(response.content[0].text)

        await call("ingest_ontology_anything", payload=(scratch / "repairs.json").read_text())
        query = "SELECT name, approved FROM repairs"
        for clause, expect_warning in [("", True), (" WHERE approved = TRUE", True),
                                       (" WHERE approved = FALSE", False)]:
            for tool in ("validate_sql", "run_sql"):
                result = await call(tool, datasource="knowledge", sql=query + clause + " ORDER BY name",
                                    question="미승인 수리")
                warned = any("repairs.approved = 0" in w for w in result["warnings"])
                assert warned == expect_warning, (tool, clause, result)
                if tool == "run_sql" and not clause:
                    assert result["rows"] == [["brake", 0], ["pump", 1], ["valve", None]], result
                if tool == "run_sql" and not expect_warning:
                    assert result["rows"] == [["brake", 0]], result

        payload = (scratch / "contracts.json").read_text()
        for _ in range(2):
            await call("ingest_ontology_anything", payload=payload)
        for stamp, value, locator, evidence in [
            ("2026-01-31T00:00:00Z", 100, "chars 49-108",
             "C7,100,2026-01-01,2026-01-05T00:00:00Z,2026-02-10T00:00:00Z"),
            ("2026-02-10T00:00:00Z", 120, "chars 109-147",
             "C7,120,2026-01-01,2026-02-10T00:00:00Z"),
        ]:
            result = await call("read_fact", entity="Contract", keys={"name": "C7"},
                                field="amount", valid_at="2026-01-15", known_at=stamp)
            assert result["status"] == "confirmed", result
            assert [(f["value"], f["source"], f["locator"], f["evidence"])
                    for f in result["facts"]] == [(value, "contracts.csv", locator, evidence)], result

        async def stored_source(payload):
            imported = await call("ingest_ontology_anything", payload=payload)
            result = await call("get_source", source=str(imported["source_id"]))
            return result["source"]

        uri = "https://wiki.example.com/team"
        files = {}
        ids = set()
        for line in (scratch / "files.jsonl").read_text().splitlines():
            row = json.loads(line)
            source = await stored_source(json.dumps(row["ontology"]))
            files[row["file"]] = (source["title"], source["uri"])
            ids.add(source["id"])
        assert files == {"Meeting.md": ("Meeting", uri + "/Meeting.md"),
                         "Archive/Meeting.md": ("Archive/Meeting.md", uri + "/Archive/Meeting.md")}, files
        assert len(ids) == 2, ids
        source = await stored_source((scratch / "merged.json").read_text())
        assert (source["title"], source["uri"]) == ("Reports", uri), source
        assert source["id"] not in ids, source


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1])))
