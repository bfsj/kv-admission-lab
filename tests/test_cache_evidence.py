import unittest

from checks.check_cache_factorial import page_evidence


class WorkerPageAuditTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(steps=4, rows=[dict(id=0, first_page_ids=[]), dict(id=1, first_page_ids=[3])],
                         worker_page_checks=[dict(id=1, step=2, physical_pages=[3], cached_tokens=256),
                                             dict(id=0, step=0, physical_pages=[], cached_tokens=0)])

    def test_worker_can_finish_requests_out_of_order(self):
        page_evidence(self.case)

    def test_correct_hit_count_does_not_hide_wrong_physical_page(self):
        self.case["worker_page_checks"][0]["physical_pages"] = [0]
        with self.assertRaisesRegex(ValueError, "mismatch"):
            page_evidence(self.case)

    def test_duplicate_request_cannot_substitute_for_missing_record(self):
        self.case["worker_page_checks"][0]["id"] = 0
        with self.assertRaisesRegex(ValueError, "duplicate or missing"):
            page_evidence(self.case)
