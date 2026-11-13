# Question Bank Generator

`QuestionBankGenerator` membuat bank pertanyaan evaluasi LLM berdasarkan
product knowledge dari dokumen PDF. Class ini mengambil konteks dari vector
database FAISS, lalu meminta OpenAI menghasilkan pertanyaan untuk setiap
kategori.

## Prasyarat

- Python dengan dependency proyek: `openai`, `pandas`, `python-dotenv`,
  `faiss-cpu`, `numpy`, dan `pypdf`.
- Untuk ekspor Excel, pasang juga `openpyxl`.
- API key OpenAI dengan akses ke model embedding dan model yang digunakan
  aplikasi.
- Vector DB FAISS yang sudah dibuat, atau file PDF untuk membangunnya.

Pasang dependency jika belum tersedia:

```bash
pip install openai pandas python-dotenv faiss-cpu numpy pypdf openpyxl
```

Simpan API key di file `.env` pada root proyek:

```env
OPENAI_API_KEY=isi_api_key_anda
```

Jangan masukkan file `.env` atau API key ke repository.

## Siapkan vector database

`QuestionBankGenerator` secara default memuat vector DB dari folder
`vector_db/`. Folder tersebut harus berisi `index.faiss`, `documents.pkl`, dan
`metadata.pkl`. Jika vector DB belum tersedia atau ingin membangunnya ulang,
jalankan dari root proyek:

```python
from services.chunking import PDFVectorDB

pdf_paths = [
    "data/PRODUCT_SEC_CERTIFICATES.pdf",
    "data/PRODUCT_SEC_BLANKO TRANSKRIP.pdf",
    "data/PRODUCT_SEC_BLANKO IJAZAH.pdf",
]

vector_db = PDFVectorDB()
vector_db.build(pdf_paths)
vector_db.save("vector_db")
```

Proses build membaca PDF dan membuat embedding melalui OpenAI API. Pastikan
PDF dapat diekstrak sebagai teks; PDF hasil scan mungkin memerlukan OCR
terlebih dahulu. Embedding dikirim otomatis dalam beberapa batch dengan batas
konservatif 250.000 token per request agar tidak melewati limit API.

## Menghasilkan pertanyaan untuk satu produk

Buat file Python di root proyek, misalnya `generate_questions.py`:

```python
from services.question_bank_generator import QuestionBankGenerator

generator = QuestionBankGenerator()

questions = generator.generate_for_product(
    product="CERTIFICATES",
    questions_per_category=10,
)

print(questions.head())
print(f"Jumlah pertanyaan: {len(questions)}")
```

Nama produk sebaiknya cocok dengan nama sumber dokumen PDF. Contohnya,
`PRODUCT_SEC_CERTIFICATES.pdf` cocok dengan `CERTIFICATES`; awalan
`PRODUCT_SEC_` dan ekstensi file diabaikan saat pencocokan.

Secara default ada 8 kategori:

- Direct Fact
- Multi Field
- Missing Data
- Comparison
- False Premise
- Ambiguous
- Recommendation
- Pricing

Jumlah yang diminta adalah per kategori. Jadi, `questions_per_category=10`
meminta hingga 80 pertanyaan untuk satu produk. Hasil aktual dapat lebih
sedikit apabila API tidak mengembalikan cukup pertanyaan.

## Simpan hasil langsung ke Excel

```python
from services.question_bank_generator import QuestionBankGenerator

generator = QuestionBankGenerator()

questions = generator.generate_and_save(
    product="CERTIFICATES",
    output_path="output/certificates_questions.xlsx",
    questions_per_category=10,
    sheet_name="detail",
)
```

Pastikan folder `output/` sudah ada sebelum menjalankan contoh ini.
`generate_and_save` juga mengembalikan hasil sebagai `pandas.DataFrame`.

## Beberapa produk

Untuk menghasilkan satu DataFrame gabungan bagi beberapa produk:

```python
from services.question_bank_generator import QuestionBankGenerator

generator = QuestionBankGenerator()

questions = generator.generate_for_products(
    products=["CERTIFICATES", "BLANKO TRANSKRIP", "BLANKO IJAZAH"],
    questions_per_category=10,
)

questions.to_excel("output/all_questions.xlsx", index=False)
```

Seperti contoh Excel sebelumnya, buat folder `output/` terlebih dahulu.

## Hasil

DataFrame berisi kolom:

| Kolom | Isi |
| --- | --- |
| `No` | Nomor urut pertanyaan |
| `Pertanyaan` | Pertanyaan yang dihasilkan |
| `Product` | Nama produk yang diberikan |
| `Jenis Pertanyaan` | Salah satu dari 8 kategori |

Generator memanggil OpenAI API untuk pencarian embedding konteks dan pembuatan
pertanyaan. Penggunaan dapat menimbulkan biaya API; jumlah panggilan dan biaya
bertambah sesuai jumlah produk, kategori, serta permintaan tambahan saat hasil
suatu kategori belum mencapai target. Log aplikasi ditulis ke console dan
`logs/app.log`.
