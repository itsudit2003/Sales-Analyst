"""Create 4 dummy company policy PDFs in data/docs/.  Usage: python data/generate_docs.py
All content is invented. Rules match the dummy sales data (discounts up to 20%, returns within 30 days)."""
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).with_name("docs")

DOCS = {
    "kpi_definitions.pdf": ("KPI Definitions Handbook", [
        ("1. Purpose", ["This handbook defines the official KPIs used in all sales reports. If a report and this handbook disagree, this handbook is correct."]),
        ("2. Revenue", ["Revenue is the sum of quantity x unit price x (1 - discount) for all order items.",
                        "Revenue is reported before returns. Refunds for returned items are tracked separately in the Returns KPI."]),
        ("3. Profit", ["Profit is revenue minus the cost of goods sold. Cost of goods sold is quantity x unit cost for each order item.",
                       "Profit is reported before returns."]),
        ("4. Profit Margin", ["Profit margin is profit divided by revenue, shown as a percentage. A healthy margin is above 25 percent."]),
        ("5. Average Order Value (AOV)", ["AOV is total revenue divided by the number of distinct orders in the same period."]),
        ("6. Return Rate", ["Return rate is the number of returned order items divided by the number of order items sold, shown as a percentage.",
                            "The company target for return rate is below 6 percent."]),
        ("7. Discount Rate", ["Discount rate is the average discount given across order items, shown as a percentage."]),
        ("8. Reporting Periods", ["Monthly figures use the order date. Quarters follow the calendar year: Q1 is January to March."]),
    ]),
    "discount_policy.pdf": ("Discount Policy", [
        ("1. Scope", ["This policy applies to all sales staff and all customer segments: Consumer, Corporate and Small Business."]),
        ("2. Approved Discount Levels", ["Standard discount levels are 0, 5, 10, 15 and 20 percent.",
                                         "No order item may be discounted by more than 20 percent under any circumstances."]),
        ("3. Approval Rules", ["Discounts up to 10 percent can be given by the salesperson without approval.",
                               "Discounts above 10 percent and up to 15 percent need approval from the regional manager.",
                               "Discounts above 15 percent and up to 20 percent need approval from the Head of Sales."]),
        ("4. Corporate Customers", ["Corporate customers may receive a volume discount of 5 percent extra on orders with more than 3 items, but the total discount still cannot exceed 20 percent."]),
        ("5. Seasonal Campaigns", ["During the festive season campaign, from 1 October to 31 December, discounts follow the same limits. Campaigns do not raise the 20 percent cap."]),
        ("6. Violations", ["Discounts given without the required approval are reported to the Sales Director and may be reversed."]),
    ]),
    "returns_policy.pdf": ("Returns Policy", [
        ("1. Return Window", ["Customers may return an item within 30 days of the order date.",
                              "Returns requested after 30 days are rejected unless the item is damaged on arrival."]),
        ("2. Accepted Reasons", ["The recorded return reasons are: Damaged, Wrong item, Not as described and Changed mind."]),
        ("3. Refunds", ["Approved refunds are paid to the original payment method within 7 business days of receiving the item.",
                        "For Damaged and Wrong item returns, the company pays the return shipping."]),
        ("4. Changed Mind Returns", ["For Changed mind returns, the customer pays the return shipping and a restocking fee of 10 percent of the item price.",
                                     "Office Supplies items are not eligible for Changed mind returns."]),
        ("5. Furniture", ["Furniture returns need a scheduled pickup. Pickup is arranged by customer support within 5 business days."]),
        ("6. Return Rate Monitoring", ["The returns team reviews the return rate every month. A return rate above 6 percent in any region triggers a review."]),
    ]),
    "regional_targets.pdf": ("Regional Sales Targets 2026", [
        ("1. Overview", ["These are the official annual targets for 2026. All amounts are in company currency units."]),
        ("2. Revenue Targets", ["North: 330 million. South: 310 million. East: 290 million. West: 320 million. Central: 300 million.",
                                "The total company revenue target for 2026 is 1,550 million."]),
        ("3. Profit Margin Targets", ["All regions must reach a profit margin of at least 28 percent.",
                                      "The Central region has a lower interim margin target of 25 percent for the first half of 2026."]),
        ("4. Return Rate Targets", ["All regions must keep the return rate below 6 percent."]),
        ("5. Bonus Rule", ["Regional managers earn a bonus when the revenue target is met and the return rate stays below 6 percent."]),
        ("6. Review Schedule", ["Targets are reviewed each quarter by the Head of Sales. Targets are changed only in the Q2 review."]),
    ]),
}


def build(filename: str, title: str, sections: list) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, title, new_x="LMARGIN", new_y="NEXT")
    for heading, paragraphs in sections:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        for text in paragraphs:
            pdf.multi_cell(0, 6, text, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)
    pdf.output(OUT / filename)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, (title, sections) in DOCS.items():
        build(name, title, sections)
        print("created", OUT / name)