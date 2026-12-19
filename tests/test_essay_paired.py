import copy
import json
import unittest

from turingbench.essay_fact_check import prediction
from turingbench.io import Invalid
from turingbench.paired_review import make_pack, validate


class PairedEssayTest(unittest.TestCase):
    def setUp(self):
        self.text = "我去看他。只听人说书店关了门。"
        self.common = {"materials":["叙述者去看一位朋友。"]}
        self.raw = {"checks":{"M1":["covered","S0001","去看朋友"],"era":["pass","S0001","合乎时代"],
                              "pov":["pass","S0001","第一人称"],"coherence":["pass","S0002","衔接自然"]},
                    "watch":{"S0002":["defect","书店停业缺少材料支持"]},"other":[]}
        row = {"objective":{"passed":True},"text":"我沿河走了一段。","q":{}}
        self.pack,self.key = make_pack("fixed",[{"id":"hidden-coordinator-id","human":self.text,"conditions":self.common}],
                                       {"hidden-coordinator-id":row})
        self.pid = self.pack["blind"]["pairs"][0]["id"]

    def checked(self,raw):
        return prediction(json.dumps(raw,ensure_ascii=False),self.common,self.text)

    def test_actual_offsets_and_overall_decision(self):
        q=self.checked(self.raw)
        self.assertEqual(q["status"],"defect")
        e=q["claims"][0]["evidence"]
        self.assertEqual(self.text[e["start"]:e["end"]],"只听人说书店关了门。")

    def test_missing_locator_and_duplicate_claim_rejected(self):
        for part in ("checks","watch","other"):
            with self.subTest(part=part):
                bad=copy.deepcopy(self.raw)
                if part=="checks": bad[part]["M1"][1]=["S0001","S0002"]
                if part=="watch": bad[part].clear()
                if part=="other": bad[part]=[["S0002","detail","重复"]]
                with self.assertRaises(Invalid): self.checked(bad)

    def test_blind_pack_has_no_key_and_binds_both_texts(self):
        self.assertNotIn("hidden-coordinator-id",json.dumps(self.pack))
        p=self.pack["blind"]["pairs"][0]
        for side in ("A","B"):
            self.assertEqual(self.key[p["id"]][side]=="human",p[side]==self.text)
        self.assertFalse({"mapping","source","prediction","label"} & p.keys())

    def test_partial_and_locked_review(self):
        r={"schema":"paired-essay-review/1","version":self.pack["version"],"alias":"fixture","exposure":"unseen",
           "blind":{self.pid:{"source":"unsure"}},"facts":{},"locked":False,"sealed_at":None}
        self.assertEqual(validate(r,self.pack)["blind_pairs_completed"],0)
        for key,value in (("version","other"),("locked",True),("facts",{"x":{"verdict":"detail"}})):
            with self.subTest(key=key), self.assertRaises(Invalid):validate({**r,key:value},self.pack)
        r.update(locked=True,sealed_at="2026-12-12T05:12:00.000Z")
        r["blind"][self.pid].update(preference="tie",familiar="none",qualityA="unsure",qualityB="pass",fairness="fair")
        self.assertEqual(validate(r,self.pack)["blind_pairs_completed"],1)
        tampered=copy.deepcopy(self.pack);tampered["blind"]["pairs"][0]["A"]="换过的文本"
        with self.assertRaises(Invalid):validate(r,tampered)
