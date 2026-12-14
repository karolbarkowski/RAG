"""Generate the derived sample data for the Fernhill Apparel demo.

Handwritten sources (kept in git, edited by hand):
    data/raw/text/*.md, data/raw/json/*.json, data/raw/csv/reviews.csv

Generated here (deterministic, safe to re-run):
    data/raw/csv/customers.csv, inventory.csv, orders.csv
    data/raw/pdf/sustainability_report_2025.pdf, supplier_handbook.pdf

Run from the project root:  python scripts/generate_sample_data.py
"""

from __future__ import annotations

import csv
import json
import random
from datetime import date, timedelta
from pathlib import Path

from fpdf import FPDF

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SEED = 42

FIRST_NAMES = [
    "Anna", "Bram", "Clara", "Daan", "Elif", "Finn", "Greta", "Hugo", "Ines",
    "Jonas", "Katja", "Lars", "Marta", "Niels", "Oona", "Pedro", "Rosa",
    "Sven", "Tess", "Ugo", "Vera", "Wim", "Xenia", "Yara", "Zeno",
]
LAST_NAMES = [
    "Bakker", "Costa", "Dubois", "Eriksen", "Fischer", "Garcia", "Hansen",
    "Jansen", "Keller", "Lindqvist", "Moreau", "Nunes", "O'Brien", "Peeters",
    "Ribeiro", "Schmidt", "Silva", "Visser", "Weber", "de Vries",
]
COUNTRIES = ["Netherlands", "Germany", "Portugal", "France", "Sweden", "Ireland", "Spain", "Belgium"]
COUNTRY_WEIGHTS = [5, 4, 3, 3, 2, 1, 2, 2]


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"wrote {path.relative_to(RAW.parent.parent)} ({len(rows)} rows)")


def sku_for(product_id: str, color: str, size: str) -> str:
    return f"{product_id}-{color.replace(' ', '')[:3].upper()}-{size}"


def all_skus(products: list[dict]) -> dict[str, list[tuple[str, str, str]]]:
    """product_id -> [(sku, color, size)]"""
    return {
        p["id"]: [
            (sku_for(p["id"], v["color"], s), v["color"], s)
            for v in p["variants"]
            for s in v["sizes"]
        ]
        for p in products
    }


def build_customers(rng: random.Random) -> list[list]:
    rows = []
    for i in range(1, 26):
        joined = date(2022, 1, 1) + timedelta(days=rng.randrange(0, 1500))
        rows.append([
            f"C-{i:03d}",
            f"{FIRST_NAMES[i - 1]} {rng.choice(LAST_NAMES)}",
            rng.choices(COUNTRIES, COUNTRY_WEIGHTS)[0],
            joined.isoformat(),
            rng.choices(["Member", "Silver", "Gold"], [6, 3, 1])[0],
        ])
    return rows


def build_inventory(rng: random.Random, skus: dict) -> list[list]:
    rows = []
    for product_id, variants in skus.items():
        for sku, color, size in variants:
            stock = 0 if rng.random() < 0.08 else rng.randrange(1, 61)
            rows.append([
                sku, product_id, color, size, stock,
                rng.choice(["Rotterdam", "Porto"]),
                rng.choice([5, 10, 15]),
            ])
    return rows


def build_orders(rng, products, skus, customers, reviews) -> list[list]:
    price = {p["id"]: p["price_eur"] for p in products}
    country = {c[0]: c[2] for c in customers}
    lines: list[tuple[date, str, str, str]] = []  # (date, customer, product, status)

    # Every review is backed by a delivered order placed shortly before it.
    for r in reviews:
        placed = date.fromisoformat(r["date"]) - timedelta(days=rng.randrange(7, 21))
        lines.append((placed, r["customer_id"], r["product_id"], "delivered"))

    start, span = date(2026, 5, 1), 183  # May through October 2026
    product_ids = list(price)
    for _ in range(110):
        placed = start + timedelta(days=rng.randrange(span))
        status = rng.choices(["delivered", "returned", "cancelled"], [85, 11, 4])[0]
        if placed > date(2026, 10, 24):
            status = rng.choice(["processing", "shipped"])
        lines.append((placed, rng.choice(customers)[0], rng.choice(product_ids), status))

    lines.sort(key=lambda l: (l[0], l[1]))
    rows, order_no, previous = [], 10000, None
    for placed, customer_id, product_id, status in lines:
        # Lines by the same customer on the same day belong to one order.
        if (placed, customer_id) != previous:
            order_no += 1
            previous = (placed, customer_id)
        sku = rng.choice(skus[product_id])[0]
        qty = rng.choices([1, 2, 3], [80, 16, 4])[0]
        rows.append([
            f"ORD-{order_no}", placed.isoformat(), customer_id, product_id, sku,
            qty, price[product_id], qty * price[product_id],
            country[customer_id], status,
        ])
    return rows


# --- PDFs -------------------------------------------------------------------
# Core PDF fonts are Latin-1 only, so the text below avoids the euro sign and
# typographic quotes and dashes.

class Report(FPDF):
    def __init__(self, title: str) -> None:
        super().__init__()
        self.doc_title = title
        self.set_auto_page_break(auto=True, margin=18)

    def header(self) -> None:
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Fernhill Apparel - {self.doc_title}", align="R",
                  new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")

    def h1(self, text: str) -> None:
        self.set_font("Helvetica", "B", 18)
        self.multi_cell(0, 10, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(3)

    def h2(self, text: str) -> None:
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def para(self, text: str) -> None:
        self.set_font("Helvetica", "", 10.5)
        self.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def grid(self, rows: list[list[str]]) -> None:
        self.set_font("Helvetica", "", 9.5)
        with self.table() as table:
            for row in rows:
                cells = table.row()
                for value in row:
                    cells.cell(value)
        self.ln(3)


def build_sustainability_report(path: Path) -> None:
    pdf = Report("Sustainability Report 2025")
    pdf.add_page()
    pdf.h1("Sustainability Report 2025")
    pdf.para(
        "This report covers the calendar year 2025 and describes the environmental and "
        "social footprint of Fernhill Apparel: what our clothes are made of, who makes "
        "them, how much carbon they cause and what we intend to change by 2030."
    )
    pdf.h2("1. Summary of the year")
    pdf.para(
        "In 2025 we sold 184,000 garments, 9 percent more than in 2024, while total "
        "greenhouse gas emissions rose by only 2 percent to 2,310 tonnes of CO2 equivalent. "
        "Emissions per garment therefore fell from 13.4 kg to 12.6 kg. Ninety-six percent "
        "of the fabric we bought carried a third-party certification, up from 91 percent."
    )
    pdf.para(
        "Our repair service handled 3,870 garments, of which 82 percent were returned to "
        "their owners in wearable condition. The most common repairs were zip replacements "
        "on rain shells and elbow darning on merino knitwear."
    )
    pdf.h2("2. Material mix")
    pdf.para(
        "The table shows each material's share of total fabric volume by weight in 2025, "
        "the mill that supplies it and the certification it carries."
    )
    pdf.grid([
        ["Material", "Share of volume", "Supplier", "Certification"],
        ["Organic cotton", "34%", "Tecidos Minho (SUP-01)", "GOTS"],
        ["Merino wool", "18%", "Lanificio Alpino (SUP-02)", "Responsible Wool Standard"],
        ["Linen", "14%", "Tecidos Minho (SUP-01)", "OEKO-TEX Standard 100"],
        ["Recycled polyester", "13%", "Nordvik Tekstil (SUP-03)", "Global Recycled Standard"],
        ["Recycled nylon", "9%", "Saigon Performance Fabrics (SUP-06)", "Global Recycled Standard"],
        ["Denim (organic cotton)", "6%", "Anatolia Denim (SUP-04)", "GOTS"],
        ["Lambswool", "4%", "Highland Yarn Co. (SUP-05)", "None"],
        ["Cashmere", "2%", "Highland Yarn Co. (SUP-05)", "Good Cashmere Standard"],
    ])
    pdf.para(
        "Lambswool is the only material without certification. Highland Yarn Co. buys it "
        "from small farms in the Scottish Borders that are not yet audited under the "
        "Responsible Wool Standard; certification is planned for 2027."
    )

    pdf.add_page()
    pdf.h2("3. Carbon footprint by product category")
    pdf.para(
        "Figures are cradle-to-gate averages per item, including raw material, fabric "
        "production, garment making and transport to our warehouses."
    )
    pdf.grid([
        ["Category", "kg CO2e per item", "Change vs 2024"],
        ["T-Shirts", "4.1", "-6%"],
        ["Shirts", "6.3", "-4%"],
        ["Knitwear", "14.8", "-2%"],
        ["Trousers", "11.2", "-5%"],
        ["Dresses", "9.7", "-3%"],
        ["Jackets", "27.5", "+1%"],
        ["Accessories", "2.2", "-8%"],
    ])
    pdf.para(
        "Jackets are the only category whose footprint grew. The Tundra Insulated Parka "
        "was introduced in 2025 and uses considerably more material than any other style. "
        "Knitwear remains carbon intensive because of methane emissions from sheep farming."
    )
    pdf.h2("4. Supplier audits")
    pdf.para(
        "Every mill is audited by an independent firm on labour conditions, chemical "
        "management and energy use. A score below 70 triggers a corrective action plan."
    )
    pdf.grid([
        ["Supplier", "Country", "Last audit", "Score / 100", "Main finding"],
        ["Tecidos Minho", "Portugal", "2025-03-12", "94", "No major findings"],
        ["Lanificio Alpino", "Italy", "2025-05-20", "91", "Overtime records incomplete"],
        ["Nordvik Tekstil", "Norway", "2025-02-04", "97", "No major findings"],
        ["Anatolia Denim", "Turkey", "2025-09-18", "78", "Wastewater sampling gaps"],
        ["Highland Yarn Co.", "United Kingdom", "2025-06-30", "88", "Fire drill overdue"],
        ["Saigon Performance Fabrics", "Vietnam", "2025-10-09", "68", "Excessive overtime in peak season"],
    ])
    pdf.para(
        "Saigon Performance Fabrics scored below the threshold for the first time. A "
        "corrective action plan was agreed in November 2025, with a follow-up audit due "
        "in April 2026. We have moved 15 percent of peak-season orders earlier in the "
        "year to reduce pressure on working hours."
    )

    pdf.add_page()
    pdf.h2("5. Water and chemicals")
    pdf.para(
        "Anatolia Denim's closed-loop dye house recycled 85 percent of its process water "
        "in 2025. All waterproof fabrics from Nordvik Tekstil have been free of "
        "perfluorinated chemicals (PFCs) since 2023; the durable water-repellent finish "
        "is now wax based and needs to be reactivated with gentle heat after washing."
    )
    pdf.h2("6. Targets for 2030")
    pdf.para(
        "Target 1: reduce emissions per garment to 9.0 kg CO2e, a 33 percent cut from the "
        "2024 baseline. Target 2: reach 100 percent certified fabric by 2027. Target 3: "
        "repair 10,000 garments a year. Target 4: have every supplier score 85 or above "
        "in independent audits. Target 5: take back worn-out Fernhill garments in all "
        "stores and recycle at least half of the fibre into new yarn."
    )
    pdf.h2("7. Giving")
    pdf.para(
        "One percent of revenue, 212,000 EUR in 2025, went to restoration projects: dune "
        "planting on Texel in the Netherlands, cork oak replanting in the Alentejo region "
        "of Portugal and peatland rewetting in the Scottish Flow Country."
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    print(f"wrote {path.relative_to(RAW.parent.parent)} ({pdf.page_no()} pages)")


def build_supplier_handbook(path: Path) -> None:
    pdf = Report("Supplier Handbook")
    pdf.add_page()
    pdf.h1("Supplier Handbook")
    pdf.para(
        "This handbook sets out what Fernhill Apparel expects from the mills and garment "
        "makers it works with, and what they can expect from Fernhill in return. It "
        "applies to all purchase orders issued from 1 January 2026."
    )
    pdf.h2("1. Code of conduct")
    pdf.para(
        "Suppliers must comply with the conventions of the International Labour "
        "Organization. Employment is freely chosen. No worker may be younger than 16. "
        "The regular working week may not exceed 48 hours, and overtime is voluntary, "
        "paid at a premium and limited to 12 hours a week. Wages must at least meet the "
        "local living wage benchmark published by the Global Living Wage Coalition."
    )
    pdf.para(
        "Subcontracting any part of a Fernhill order requires written approval in "
        "advance. Unauthorised subcontracting is grounds for ending the relationship."
    )
    pdf.h2("2. Ordering terms")
    pdf.para(
        "Minimum order quantities and standard lead times are agreed per supplier. Lead "
        "time runs from purchase order confirmation to goods leaving the mill."
    )
    pdf.grid([
        ["Supplier", "Minimum order", "Lead time", "Payment terms"],
        ["SUP-01 Tecidos Minho", "500 m per colour", "35 days", "30 days net"],
        ["SUP-02 Lanificio Alpino", "200 kg yarn", "60 days", "30 days net"],
        ["SUP-03 Nordvik Tekstil", "1,000 m per colour", "75 days", "45 days net"],
        ["SUP-04 Anatolia Denim", "800 m per wash", "50 days", "30 days net"],
        ["SUP-05 Highland Yarn Co.", "150 pieces per style", "90 days", "30 days net"],
        ["SUP-06 Saigon Performance Fabrics", "1,500 m per colour", "85 days", "60 days net"],
    ])
    pdf.para(
        "Fernhill commits to forecast volumes six months ahead and to pay on time. If we "
        "cancel a confirmed order we pay for all fabric already produced."
    )

    pdf.add_page()
    pdf.h2("3. Quality requirements")
    pdf.para(
        "Each fabric delivery is inspected using the four-point system. A roll with more "
        "than 20 penalty points per 100 square metres is rejected."
    )
    pdf.grid([
        ["Test", "Requirement", "Applies to"],
        ["Shrinkage after wash", "Max 3% in length and width", "All woven and knitted fabric"],
        ["Colour fastness to washing", "Grade 4 or higher", "All dyed fabric"],
        ["Pilling resistance (Martindale)", "Grade 3-4 after 5,000 rubs", "Knitwear"],
        ["Hydrostatic head", "Min 20,000 mm (shells), 10,000 mm (parkas)", "Waterproof laminates"],
        ["Seam strength", "Min 150 N", "Trousers and jackets"],
        ["Abrasion resistance", "Min 30,000 rubs", "Hiking trousers"],
    ])
    pdf.h2("4. Restricted substances")
    pdf.para(
        "All materials must meet the Fernhill Restricted Substances List, which follows "
        "the ZDHC Manufacturing Restricted Substances List version 3.1. Perfluorinated "
        "chemicals, azo dyes that release carcinogenic amines, and chlorine bleaching are "
        "prohibited without exception."
    )
    pdf.h2("5. Packaging and shipping")
    pdf.para(
        "Fabric rolls are shipped on recycled cardboard tubes and wrapped in paper. "
        "Finished garments are packed flat in cartons of no more than 15 kg, without "
        "individual plastic bags. Shipments within Europe travel by road or rail; air "
        "freight requires approval from Fernhill's operations director."
    )
    pdf.h2("6. Raising concerns")
    pdf.para(
        "Workers and suppliers can report concerns confidentially to "
        "speakup@fernhill.example. Reports are handled by an independent ombudsperson "
        "and are never shared with the supplier's management without consent."
    )
    pdf.output(str(path))
    print(f"wrote {path.relative_to(RAW.parent.parent)} ({pdf.page_no()} pages)")


def main() -> None:
    rng = random.Random(SEED)
    products = json.loads((RAW / "json" / "products.json").read_text(encoding="utf-8"))
    with (RAW / "csv" / "reviews.csv").open(encoding="utf-8", newline="") as f:
        reviews = list(csv.DictReader(f))
    skus = all_skus(products)

    customers = build_customers(rng)
    write_csv(RAW / "csv" / "customers.csv",
              ["customer_id", "name", "country", "joined_date", "loyalty_tier"], customers)
    write_csv(RAW / "csv" / "inventory.csv",
              ["sku", "product_id", "color", "size", "stock", "warehouse", "reorder_level"],
              build_inventory(rng, skus))
    write_csv(RAW / "csv" / "orders.csv",
              ["order_id", "order_date", "customer_id", "product_id", "sku", "quantity",
               "unit_price_eur", "total_eur", "country", "status"],
              build_orders(rng, products, skus, customers, reviews))

    build_sustainability_report(RAW / "pdf" / "sustainability_report_2025.pdf")
    build_supplier_handbook(RAW / "pdf" / "supplier_handbook.pdf")


if __name__ == "__main__":
    main()
