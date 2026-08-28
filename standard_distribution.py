import pandas as pd

file = "complaints.csv"

product_mapping = {
    "Credit reporting": "Credit Reporting",
    "Credit reporting or other personal consumer reports": "Credit Reporting",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit Reporting",

    "Bank account or service": "Checking/Savings Account",
    "Checking or savings account": "Checking/Savings Account",

    "Money transfers": "Money Transfer",
    "Money transfer, virtual currency, or money service": "Money Transfer",

    "Payday loan": "Payday/Personal Loan",
    "Payday loan, title loan, or personal loan": "Payday/Personal Loan",
    "Payday loan, title loan, personal loan, or advance loan": "Payday/Personal Loan",

    "Credit card": "Credit Card",
    "Credit card or prepaid card": "Credit Card/Prepaid Card",

    "Mortgage": "Mortgage",
    "Debt collection": "Debt Collection",
    "Student loan": "Student Loan",
    "Vehicle loan or lease": "Vehicle Loan/Lease",
    "Prepaid card": "Prepaid Card",
    "Consumer Loan": "Consumer Loan",
    "Debt or credit management": "Debt/Credit Management",
    "Other financial service": "Other Financial Service",
    "Virtual currency": "Virtual Currency",
}

product_counts = {}

for chunk in pd.read_csv(
    file,
    usecols=["Product", "Consumer complaint narrative"],
    chunksize=100_000,
    low_memory=False
):

    narrative = (
        chunk["Consumer complaint narrative"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    valid = chunk[narrative != ""].copy()

    valid["Standard Product"] = (
        valid["Product"]
        .map(product_mapping)
        .fillna("Other")
    )

    counts = valid["Standard Product"].value_counts()

    for product, count in counts.items():
        product_counts[product] = (
            product_counts.get(product, 0) + count
        )

total = sum(product_counts.values())

print("\nSTANDARTLAŞTIRILMIŞ PRODUCT DAĞILIMI")
print("=" * 80)

for product, count in sorted(
    product_counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    percentage = count / total * 100
    print(
        f"{count:>10,}  "
        f"{percentage:6.2f}%  "
        f"{product}"
    )

print("=" * 80)
print(f"Toplam metinli kayıt: {total:,}")
print(f"Standart kategori sayısı: {len(product_counts)}")
