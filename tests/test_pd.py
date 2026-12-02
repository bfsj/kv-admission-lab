"""Offline regression tests for request, page and first-token accounting."""

from copy import deepcopy
import unittest

from checks.pd_check import make_stats


class PDSamples(unittest.TestCase):
    def setUp(self):
        self.jobs = [dict(id=0, prompt=[7]*257, outputs=2)]
        transfer = dict(direction="export", bytes=514, table=[2,0], ms=2, sha256="a")
        self.case = dict(mode="pd", audit=True, start_ns=1, end_ns=20000001,
                         rows=[dict(id=0,prompt_tokens=257,events=[
                             dict(id=0,index=0,token=15,worker=0,emitted_ns=10,received_ns=20,reference=15),
                             dict(id=0,index=1,token=11,worker=1,emitted_ns=100,received_ns=120,reference=11)
                         ])], steps=[
                             dict(id=0,role="prefill",worker=0,first=15,slot=0,start_ns=2,end_ns=21,transfer=transfer),
                             dict(id=0,role="decode",worker=1,slot=0,start_ns=24,end_ns=140,
                                  transfer=dict(transfer,direction="import",table=[1,3]))
                         ])

    def test_transfer_charged_once_and_first_emission_has_own_worker(self):
        metrics, outputs, pages = make_stats(self.case,self.jobs,2)
        self.assertEqual(metrics["kv_payload_bytes"],514)
        self.assertEqual(outputs[0],[15,11])
        self.assertEqual(pages[0]["destination"], [1,3])

    def test_corrupt_page_or_duplicate_first_token_rejected(self):
        for label in ("hash", "first", "duplicate", "repeated_page"):
            with self.subTest(label=label):
                case = deepcopy(self.case)
                if label == "hash":
                    case["steps"][1]["transfer"]["sha256"] = "b"
                elif label == "first":
                    case["steps"][0]["first"] = 9
                elif label == "repeated_page":
                    case["steps"][1]["transfer"]["table"].append(1)
                else:
                    case["rows"][0]["events"][1]["index"] = 0
                with self.assertRaises(AssertionError):
                    make_stats(case,self.jobs,2)


if __name__ == "__main__":
    unittest.main()
