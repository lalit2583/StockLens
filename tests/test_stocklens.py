import unittest
from src.tools.market import fetch_stock_data, format_inr_crore
from src.rag.hybrid_retriever import expand_financial_query

class TestStockLens(unittest.TestCase):

    def test_currency_formatting(self):
        """Verify Indian Lakh Crore currency formatting."""
        self.assertEqual(format_inr_crore(1e12), "₹1.00 Lakh Cr")
        self.assertEqual(format_inr_crore(2.5e12), "₹2.50 Lakh Cr")
        self.assertEqual(format_inr_crore(1e7), "₹1.00 Cr")
        self.assertEqual(format_inr_crore(50000), "₹50,000.00")

    def test_financial_query_expansion(self):
        """Verify conversational financial keywords expand to corporate jargon."""
        q = "What is the employee headcount?"
        expanded = expand_financial_query(q)
        self.assertTrue("workforce" in expanded or "associates" in expanded)
        self.assertTrue("hiring" in expanded)

    def test_market_data_schema(self):
        """Verify market data tool returns required schema."""
        data = fetch_stock_data("TCS")
        self.assertIn("name", data)
        self.assertIn("price", data)
        self.assertIn("pe", data)
        self.assertIn("market_cap", data)
        self.assertIn(data["currency"], ["INR", "USD"])

if __name__ == "__main__":
    unittest.main()
