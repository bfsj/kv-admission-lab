import asyncio
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("aiohttp"), "optional HTTP probe dependency")
class LoadProbeTests(unittest.IsolatedAsyncioTestCase):
    def test_failed_200_and_rejections_have_distinct_denominators(self):
        from experiments.stream_load_probe import summarize
        rows = [dict(status=200, outcome="done", ttft_ms=10, elapsed_ms=100),
                dict(status=200, outcome="error", ttft_ms=None, elapsed_ms=20),
                dict(status=429, outcome="rejected", elapsed_ms=3)]
        result = summarize(rows)
        self.assertEqual((result["accepted_http_200"], result["completed"], result["errors"]), (2, 1, 1))
        self.assertEqual(result["completed_ttft_ms"]["p99"], 10)
        self.assertEqual(result["rejected_elapsed_ms"]["p95"], 3)
        self.assertEqual(result["rejected_fraction"], 1/3)

    async def test_burst_and_service_recovery_over_http(self):
        from aiohttp import web
        from aiohttp.test_utils import TestServer
        from checks.check_stream_load import verify_requests, verify_recovery
        from experiments.stream_load_probe import run
        active = completed = 0

        async def metrics(request):
            return web.json_response(dict(active=active, completed=completed, cancelled=0, healthy=True,
                                          replicas=[dict(waiting=0, running=active, pinned=active,
                                                         free=2-active)]))

        async def generate(request):
            nonlocal active, completed
            await request.json()
            if active == 2:
                raise web.HTTPTooManyRequests(text="full")
            active += 1
            await asyncio.sleep(0.06)
            active -= 1
            completed += 1
            return web.Response(text='event: token\ndata: {"token_id":1}\n\n'
                                'event: done\ndata: {"reason":"length","generated":1}\n\n',
                                content_type="text/event-stream")

        app = web.Application()
        app.router.add_get("/metrics", metrics)
        app.router.add_post("/generate", generate)
        async with TestServer(app) as server:
            report = await run(str(server.make_url("/")).rstrip("/"), 1, 4, 2, 1, 0.01)
        self.assertTrue(report["passed"])
        self.assertEqual([r["size"] for r in report["rounds"]], [1, 4, 4, 1])
        for r in report["rounds"]:
            verify_requests(r, report)
            verify_recovery(r)
            self.assertEqual(r["summary"]["rejected_429"], max(0, r["size"]-2))
            self.assertTrue(r["recovered"])
            self.assertEqual(len(r["rows"]), r["size"])
        final = report["rounds"][-1]
        final["summary"]["completed_ttft_ms"]["p99"] = -1
        with self.assertRaisesRegex(ValueError, "wrong completed_ttft_ms p99"):
            verify_requests(final, report)
