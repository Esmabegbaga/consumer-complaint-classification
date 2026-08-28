import pandas as pd

file = "complaints.csv"

total_rows = 0
narrative_rows = 0
empty_narrative_rows = 0
product_counts = {}

for chunk in pd.read_csv(
    file,
    usecols=["Product", "Consumer complaint narrative"],
    chunksize=100_000,
    low_memory=False
):
    total_rows += len(chunk)

    # Narrative kolonunu güvenli şekilde string'e çevir
    narrative = chunk["Consumer complaint narrative"].fillna("").astype(str).str.strip()

    # Metni bulunan kayıtları seç
    valid = chunk[narrative != ""]

    narrative_rows += len(valid)
    empty_narrative_rows += len(chunk) - len(valid)

    # Sadece metni bulunan kayıtların Product dağılımı
    counts = valid["Product"].value_counts()

    for product, count in counts.items():
        product_counts[product] = product_counts.get(product, 0) + count


print("\n" + "=" * 60)
print("VERİ PROFİLİ")
print("=" * 60)

print(f"Toplam kayıt           : {total_rows:,}")
print(f"Metni bulunan kayıt    : {narrative_rows:,}")
print(f"Metni bulunmayan       : {empty_narrative_rows:,}")

print("\n" + "=" * 60)
print("METNİ BULUNAN KAYITLARIN PRODUCT DAĞILIMI")
print("=" * 60)

for product, count in sorted(
    product_counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    percentage = count / narrative_rows * 100
    print(f"{count:>10,}  {percentage:6.2f}%  {product}")
