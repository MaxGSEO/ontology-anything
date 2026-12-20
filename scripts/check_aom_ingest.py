"""Verify public CLI output through an in-process FastMCP client."""
import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

from fastmcp import Client
from fastmcp.exceptions import ToolError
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

        v1_raw = (scratch / "manual_v1.json").read_text()
        v2_raw = (scratch / "manual_v2.json").read_text()
        v1_doc = json.loads(v1_raw)
        v2_doc = json.loads(v2_raw)
        v1_by_heading = {p["heading"]: p for p in v1_doc["passages"]}
        v2_by_heading = {p["heading"]: p for p in v2_doc["passages"]}
        v1_short = v1_by_heading["Overview"]
        v1_long = v1_by_heading["Escalation Procedure"]
        v2_long = v2_by_heading["Escalation Procedure"]
        assert len(v1_short["text"]) <= 600, v1_short
        assert len(v1_long["text"]) > 600 and "tailmarkerv1" in v1_long["text"][600:], v1_long
        assert len(v2_long["text"]) > 600 and "tailmarkerv2" in v2_long["text"][600:], v2_long

        imported_v1 = await call("ingest_ontology_anything", payload=v1_raw)
        manual_id = imported_v1["source_id"]

        short_search = await call("search_text", query="briefmarker", kinds=["passage"])
        short_hit, = short_search["hits"]
        assert short_hit["truncated"] is False, short_hit
        assert short_hit["text"] == v1_short["text"], short_hit
        assert short_hit["passage_ref"], short_hit

        long_search = await call("search_text", query="escalationbeacon", kinds=["passage"])
        long_hit, = long_search["hits"]
        assert long_hit["truncated"] is True, long_hit
        assert long_hit["text"] == v1_long["text"][:600] + "…", long_hit
        assert "tailmarkerv1" not in long_hit["text"], long_hit
        v1_ref = long_hit["passage_ref"]
        assert v1_ref, long_hit

        opened = await call("get_source", source=f"source:{manual_id}", passage_ref=v1_ref)
        passage = opened["passage"]
        assert passage["text"] == v1_long["text"] and "tailmarkerv1" in passage["text"], opened
        assert passage["heading"] == "Escalation Procedure", opened
        assert passage["locator"] == v1_long["locator"] and passage["locator"].startswith("lines "), opened
        assert passage["passage_kind"] == "quote", opened
        assert passage["passage_ref"] == v1_ref, opened
        assert passage["fact_status"] == "unverified", opened
        assert opened["warnings"] == [], opened

        async def expect_reopen_error(**args):
            try:
                await client.call_tool("get_source", args)
            except ToolError as exc:
                msg = str(exc)
                assert "search_text" in msg, msg
                for fragment in ("escalationbeacon", "tailmarkerv1", "tailmarkerv2"):
                    assert fragment not in msg, msg
                return
            raise AssertionError(f"expected ToolError for {args}")

        await expect_reopen_error(source="Operations Manual", passage_ref=v1_ref)

        imported_v2 = await call("ingest_ontology_anything", payload=v2_raw)
        assert imported_v2["source_id"] == manual_id, (imported_v2, manual_id)
        await expect_reopen_error(source=f"source:{manual_id}", passage_ref=v1_ref)

        long_search_v2 = await call("search_text", query="escalationbeacon", kinds=["passage"])
        long_hit_v2, = long_search_v2["hits"]
        assert long_hit_v2["truncated"] is True, long_hit_v2
        assert long_hit_v2["text"] == v2_long["text"][:600] + "…", long_hit_v2
        assert "tailmarkerv2" not in long_hit_v2["text"], long_hit_v2
        v2_ref = long_hit_v2["passage_ref"]
        assert v2_ref and v2_ref != v1_ref, (v2_ref, v1_ref)

        opened_v2 = await call("get_source", source=f"source:{manual_id}", passage_ref=v2_ref)
        passage_v2 = opened_v2["passage"]
        assert passage_v2["text"] == v2_long["text"] and "tailmarkerv2" in passage_v2["text"], opened_v2
        assert passage_v2["heading"] == "Escalation Procedure", opened_v2
        assert passage_v2["locator"] == v2_long["locator"] and passage_v2["locator"].startswith("lines "), opened_v2
        assert passage_v2["passage_kind"] == "quote", opened_v2
        assert passage_v2["passage_ref"] == v2_ref, opened_v2
        assert passage_v2["fact_status"] == "unverified", opened_v2
        assert opened_v2["warnings"] == [], opened_v2


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1])))
