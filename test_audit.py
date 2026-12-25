import unittest
from audit import audit, synthetic


class FeatureTimingTests(unittest.TestCase):
    def test_damaged_scores(self):
        frame = synthetic()
        original = list(audit(frame))
        frame["risk_score"] = frame.risk_score.astype(str)
        frame.loc[0, "risk_score"] = "13.520.000.000.000.000"
        actual = list(audit(frame))
        self.assertEqual(len(actual), 8)
        self.assertEqual(actual[0][0], "no_risk_score")
        self.assertEqual(original[-4:], actual[-4:])

    def test_restricted_invariance(self):
        frame = synthetic()
        before = list(audit(frame))
        for col in ["repayment_delay_days", "missed_payments", "risk_score", "customer_segment"]:
            frame[col] = frame[col].iloc[::-1].to_numpy()
        self.assertEqual(before[-2:], list(audit(frame))[-2:])

    def test_repeated_ids(self):
        frame = synthetic()
        frame.loc[1, "user_id"] = frame.loc[0, "user_id"]
        with self.assertRaises(ValueError):
            list(audit(frame))


if __name__ == "__main__":
    unittest.main()
