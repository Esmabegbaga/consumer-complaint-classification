import pandas as pd

file = "complaints.csv"

product_years = {}

for chunk in pd.read_csv(
    file,
    usecols=["Date received", "Product", "Consumer complaint narrative"],
    chunksize=100_000,
    low_memory=False
):
    # Sadece metni bulunan kayıtlar
    narrative = (
        chunk["Consumer complaint narrative"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    valid = chunk[narrative != ""].copy()

    # Tarihten yıl çıkar
    valid["Year"] = pd.to_datetime(
        valid["Date received"],
        errors="coerce"
    ).dt.year

    for product, group in valid.groupby("Product"):
        years = group["Year"].dropna().astype(int).unique()

        if product not in product_years:
            product_years[product] = set()

        product_years[product].update(years)


print("\nPRODUCT KATEGORİLERİNİN YILLARI")
print("=" * 80)

for product, years in sorted(product_years.items()):
    print(f"\n{product}")
    print(f"Yıllar: {min(years)} - {max(years)}")
