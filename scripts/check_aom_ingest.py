"""Verify public CLI output through an in-process FastMCP client."""
import asyncio
import json
import sqlite3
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

        # AOM-281 multi-source discovery and cross-source SQL validation/execution parity.
    xs_home = scratch / "store_xs"
    xs_settings = replace(
        Settings.from_env(),
        home=xs_home,
        store_path=xs_home / "ontology.db",
        vault=None,
        token=None,
        semantic_search=False,
    )
    async with Client(build_server(xs_settings)) as xs_client:
        async def call(tool, **args):
            response = await xs_client.call_tool(tool, args)
            return json.loads(response.content[0].text)

        await call("ingest_ontology_anything", payload=(scratch / "xs_contracts.json").read_text())
        billing_db = scratch / "billing.sqlite"
        with sqlite3.connect(billing_db) as con:
            con.executescript(
                """
                CREATE TABLE invoices (
                    invoice_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    billed_amount INTEGER NOT NULL
                );
                INSERT INTO invoices (invoice_id, name, billed_amount)
                VALUES (1, 'C7', 120), (2, 'C8', 80);
                """
            )
        await call("add_datasource", name="billing", url=f"sqlite:///{billing_db}")
        await call(
            "save_table_terms",
            table="invoices",
            terms=[
                {
                    "name": "Invoice",
                    "description": "Billing invoice linked to a contract by name.",
                    "columns": [
                        {"column": "invoice_id", "display_name": "Invoice ID"},
                        {"column": "name", "display_name": "Contract Name"},
                        {"column": "billed_amount", "display_name": "Billed Amount"},
                    ],
                }
            ],
            datasource="billing",
        )

        search_all = await call("search_ontology", query="contract", datasource="*")
        assert {"billing", "knowledge"} <= set(search_all["datasources"]), search_all
        assert search_all["hits"], search_all
        assert all(h.get("datasource") in search_all["datasources"] for h in search_all["hits"]), search_all
        assert {"billing", "knowledge"} <= {h["datasource"] for h in search_all["hits"]}, search_all
        if search_all.get("text_hits"):
            assert all(th.get("datasource") in search_all["datasources"] for th in search_all["text_hits"]), search_all

        ans = await call(
            "check_answerable",
            question="Compare invoice billed amount with contract amount",
            entities=["Invoice", "Contract"],
            datasource="*",
        )
        assert ans["verdict"] == "answerable", ans
        by_entity = {e["entity"]: e for e in ans["entities"]}
        assert by_entity["Invoice"]["datasource"] == "billing", ans
        assert by_entity["Contract"]["datasource"] == "knowledge", ans
        cross_links = [lnk for lnk in ans["links"] if lnk["state"] == "cross_source"]
        assert cross_links, ans
        assert any(
            "billing.invoices.name" in c["on"] and "knowledge.contracts.name" in c["on"]
            for lnk in cross_links
            for c in lnk["candidates"]
        ), ans

        ctx = await call(
            "get_query_context",
            terms=["billing.Invoice", "knowledge.Contract"],
            datasource="billing,knowledge",
        )
        assert ctx["dialect"] == "sqlite", ctx
        assert ctx["datasources"] == ["billing", "knowledge"], ctx
        qualified = {t["name"]: t["qualified_table"] for t in ctx["terms"]}
        assert qualified == {
            "Invoice": "billing.invoices",
            "Contract": "knowledge.contracts",
        }, ctx
        name_join = next(
            (
                j
                for j in ctx["cross_source_joins"]
                if "billing.invoices.name" in j["on"] and "knowledge.contracts.name" in j["on"]
            ),
            None,
        )
        assert name_join is not None, ctx
        assert any("fan-out" in c.lower() for c in name_join["cautions"]), name_join
        assert any(
            "knowledge.contracts" in w and "superseded" in w for w in ctx.get("warnings", [])
        ), ctx

        cross_sql = (
            "SELECT i.name, SUM(c.amount) AS contract_total "
            "FROM billing.invoices i "
            "JOIN knowledge.contracts c ON c.name = i.name "
            "GROUP BY i.name"
        )
        val = await call(
            "validate_sql",
            datasource="billing",
            sql=cross_sql,
            question="Compare invoice billed amount with contract amount",
        )
        assert val["valid"] is True, val
        assert {"Invoice", "Contract"} <= {t["term"] for t in val["grounding"]["terms"]}, val
        assert val["applied_joins"], val
        assert val["term_review_status"], val
        assert val["verification_questions"], val
        assert any("contracts" in w and "superseded" in w for w in val["warnings"]), val

        ran_all = await call("run_sql", datasource="billing", sql=cross_sql, current=False)
        assert ran_all["rows"] == [["C7", 220]], ran_all
        assert {"Invoice", "Contract"} <= {t["term"] for t in ran_all["grounding"]["terms"]}, ran_all
        assert ran_all["applied_joins"], ran_all
        assert any("contracts" in w and "superseded" in w for w in ran_all["warnings"]), ran_all

        ran_curr = await call("run_sql", datasource="billing", sql=cross_sql, current=True)
        assert ran_curr["rows"] == [["C7", 120]], ran_curr
        assert not any("superseded" in w for w in ran_curr["warnings"]), ran_curr

        ran_report = await call("run_sql", datasource="billing", sql=cross_sql, policy="report")
        assert ran_report.get("authorized_only") is True, ran_report
        assert ran_report["rows"] == [], ran_report

        ran_empty = await call(
            "run_sql",
            datasource="billing",
            sql=(
                "SELECT i.name, c.amount "
                "FROM billing.invoices i "
                "JOIN knowledge.contracts c ON c.name = i.name "
                "WHERE c.amount > 999999"
            ),
        )
        assert ran_empty["rows"] == [], ran_empty
        assert any(
            "999999" in w and ("range" in w.lower() or "matches no row" in w.lower())
            for w in ran_empty["warnings"]
        ), ran_empty


if __name__ == "__main__":
    asyncio.run(check(Path(sys.argv[1])))
