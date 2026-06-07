PENTING!!!!

TAMBAHAKAN PDF YANG KURANG YAITU :
- kelas_4_ilmu_pengetahuan_sosial_budi_sutrisno_daimatu_rokhmah_sukadi_sri_lestari_bustanul_arifin
- kelas_6_ilmu_pengetahuan_alam_dan_sosial_amalia_fitri

TIDAK BISA DI PUSH DI REPO KARENA TERLALU BESAR

Cara menggunakan :

* pastikan versi python 3.12.0
* pastikan semua file python dan folder pdf dalam satu path

* buat file .env dalam path yang sama

dalam file .env pastikan membuat :

GROQ_API_KEY = paste Groq key
PDF_FOLDER= paste alamat folder dimana pdf di simpan. contoh (./daftar_buku_pdf_ips)

*install
- groq
- dotenv
- chromadb
- PyPDF2
- fastapi
- uvicorn
- python-multipart
- python-dotenv

cara install:
- Dalam terminal masukan command :

pip install fastapi uvicorn python-multipart groq dotenv chromadb PyPDF2 python-dotenv

- atau masukan command satu persatu seperti :
pip install fastapi
pip install groq
...

*cara menjalankan :

cukup jalakankan file app.py

command : python app.py
