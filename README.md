# AMD Inference Harness

Gateway lokal untuk `llama-server` dan alat ukur untuk AMD Strix Halo. Target awalnya GEEKOM A9 Mega dengan Ryzen AI Max+ 395 dan Radeon 8060S (`gfx1151`). Implementasi memakai Python async. Build HIP dan Vulkan tetap dikelola oleh llama.cpp.

## Coba satu respons sekarang

Di Linux x86_64 (termasuk WSL2 x86_64), jalankan dari checkout repo. Dibutuhkan Python 3.11+ dengan venv/pip, curl, tar, sha256sum, dan flock.

```sh
bash scripts/demo.sh --check
```

Perintah ini mengunduh build CPU llama.cpp b12800 dan SmolLM2-135M-Instruct Q4_K_M (sekitar 130 MB total), memeriksa SHA-256, lalu mengirim satu prompt melalui gateway. Tes berhasil setelah menerima teks dari model dan penanda akhir stream. Proses backend dan gateway kemudian berhenti. Untuk mengirim pertanyaan sendiri dan tetap memakai API, jalankan contoh berikut.

```sh
bash scripts/demo.sh --prompt "Write one sentence about the ocean."
```

Gateway tersedia di `http://127.0.0.1:8081/v1` dengan model ID `local`. Ctrl+C menghentikan keduanya. Aset unduhan dipakai kembali pada peluncuran berikutnya. Build dan model demo tersedia di [rilis llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12800) dan [repositori GGUF SmolLM2](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c).

Untuk A9 Mega di Linux dengan driver Radeon Vulkan yang sudah terpasang, gunakan perintah berikut.

```sh
bash scripts/demo.sh --vulkan --check
```

Script mengambil build Vulkan b12800 dan memilih GPU AMD dari daftar device llama.cpp. Jika tidak ada Radeon yang terdeteksi, proses keluar dengan status gagal. Hilangkan `--check` untuk memakai API setelah tes.

## Pakai GGUF dan backend AMD sendiri

Setelah instalasi editable di bawah, pilih device dari `llama-server --list-devices`. Contoh ini menjalankan satu server Vulkan dan satu gateway. Ganti path binary, GGUF, dan nama device mengikuti instalasimu.

```sh
amd-harness-run --server /path/to/build-vulkan/bin/llama-server \
  --model /path/to/model.gguf --device Vulkan0 --slots 2 --context 8192
```

Untuk HIP, berikan binary HIP dan nama device yang dilaporkan build tersebut. Gunakan `--check` untuk tes sekali jalan.

## Jalankan gateway untuk backend yang sudah aktif

Butuh Python 3.11+ dan `llama-server` yang sudah bisa melayani satu model.

```sh
git clone https://github.com/catur7/amd-inference-harness.git
cd amd-inference-harness
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
amd-harness --upstream http://127.0.0.1:8080 --port 8081 --slots 4
```

```sh
curl -fsS http://127.0.0.1:8081/v1/models
curl -fsS http://127.0.0.1:8081/health
curl -NsS http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Harness-Class: interactive' \
  -d '{"model":"local","messages":[{"role":"user","content":"Jelaskan prefilling dalam dua kalimat."}],"stream":true,"max_tokens":128}'
```

Ganti `local` dengan ID model dari `/v1/models`, atau gunakan alias di contoh peluncuran di bawah. Request dapat memakai streaming atau respons JSON biasa. Default class adalah `interactive`. Kirim `X-Harness-Class: batch` untuk dokumen dan pekerjaan latar belakang. Header `Authorization` diteruskan ke upstream. Gunakan loopback untuk pemakaian lokal.

| Mode | Saat ada slot kosong |
| --- | --- |
| `fixed` | Ambil request menurut urutan kedatangan. |
| `priority` | Dahulukan interaktif. Batch yang menunggu melampaui `--batch-age` mendapat giliran berikutnya. |
| `adaptive` | Pakai prioritas yang sama. Saat tekanan memori aktif, admission batch dibatasi oleh `--pressure-batch-slots`. |

Default adaptive menghentikan **batch baru** saat `MemAvailable` ≤ 2.048 MiB atau Linux memory PSI `some avg10` ≥ 2%. Sinyal pulih saat memori ≥ 4.096 MiB dan PSI ≤ 0,5%, untuk sinyal yang tersedia. Batch yang sudah aktif berjalan sampai selesai. Queue penuh mengembalikan HTTP 429. Waktu tunggu antrean habis mengembalikan HTTP 503. Kedua ambang ini bisa diatur dari CLI. `/health` melaporkan liveness gateway, tekanan memori, dan antrean. Kesiapan model bisa dicek pada `/health` milik `llama-server` secara langsung.

Model tetap berada di backend yang dipilih saat peluncuran. Gateway memakai sinyal kapasitas dan stall memori dari Linux. Pengukuran bandwidth CPU/iGPU dan pengendalian request di tengah prefill/decode perlu instrumentasi tambahan.

## Build Vulkan dan HIP di Strix Halo

AMD mencantumkan kombinasi Ubuntu dan kernel untuk Ryzen iGPU di [matriks ROCm](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html). Jalankan perbandingan HIP/Vulkan pada host dan OS yang sama. Untuk Debian, mulai dengan Vulkan + Mesa RADV. Cek driver dan toolchain sesuai [panduan build llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

Jalankan dari checkout llama.cpp. Gunakan satu commit untuk kedua build dan simpan SHA yang dipakai.

```sh
git rev-parse HEAD

cmake -S . -B build-vulkan -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vulkan --config Release -j

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build-hip -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DCMAKE_BUILD_TYPE=Release
cmake --build build-hip --config Release -j

./build-vulkan/bin/llama-bench --list-devices
./build-hip/bin/llama-bench --list-devices
```

| Model | Peran |
| --- | --- |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Kontrol dense. Siapkan satu GGUF dan pakai file yang sama di kedua backend. |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | Kontrol MoE. [AMD menyediakan contoh GGUF W4A16](https://rocm.blogs.amd.com/artificial-intelligence/quark-strix-halo/README.html). |
| [Qwen3.8-Flash-Next](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF) | Uji batas memori. Mulai dari satu sesi, konteks pendek, dan periksa ruang RAM sebelum menaikkan beban. |

### Ukur engine

Jalankan dari repo harness. Ganti path dan nama device sesuai output `--list-devices`. Untuk GGUF multi-shard, berikan nama shard pertama.

```sh
amd-harness-profile \
  --bin /path/to/llama.cpp/build-vulkan/bin/llama-bench \
  --model /path/to/model.gguf --device Vulkan0 \
  --repetitions 5 --model-sha256 --out results/vulkan-moe
```

Ulangi dengan binary HIP, nama device HIP yang terdeteksi, dan folder keluaran baru. Profil menyimpan hasil mentah prefill 512/2.048/8.192 token, decode 128 token, dan satu run gabungan. Ia juga menyimpan daftar device, argumen, kernel, data memori AMDGPU yang tersedia, dan checksum opsional. Angka GTT dan VRAM di Strix Halo mengacu pada alokasi dalam RAM yang sama. Hindari menjumlahkannya sebagai kapasitas fisik.

### Tuning microbatch dan profiling HIP

Materi publik ROCm Certified Associate membahas setup ROCm, arsitektur Instinct, pustaka AI, porting CUDA ke HIP, dan profiling. Pada Strix Halo, mulai dengan memverifikasi device yang akan menjalankan model, lalu ukur durasi kernel dan salinan memori untuk workload yang sama. Arsitektur memori terpadu Radeon membuat angka bandwidth atau occupancy dari lab Instinct perlu diukur lagi pada mesin ini. Pustaka GPU dan port HIP sudah tersedia lewat build llama.cpp. [Kurikulum AMD](https://developer.amd.com/rocm-certified/) dan [panduan tracing AMD](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.14.0/how-to/using-rocprofv3.html)

Gunakan nama dari `llama-bench --list-devices`. Contoh berikut menguji tiga ukuran microbatch fisik dengan batch logis 512. Satu GGUF, satu binary, dan lima pengulangan dipakai untuk setiap kombinasi.

```sh
amd-harness-profile --bin /path/to/build-hip/bin/llama-bench \
  --model /path/to/model.gguf --device ROCm0 --model-sha256 \
  --batch-size 512 --ubatch 128,256,512 --repetitions 5 \
  --hip-trace 256 --out results/hip-sweep
```

- `devices.txt`, `metadata.json`, serta output `rocminfo` dan `hipconfig --version` bila tersedia, merekam lingkungan yang dipakai.
- `comparison.json` mengurutkan token/detik untuk setiap panjang prefill, decode, dan beban gabungan. Lihat juga simpangan baku dan sampel mentah di `bench.json`. Ulangi kandidat yang selisihnya kecil dengan urutan dibalik.
- `--hip-trace 256` menjalankan ulang dua proses dengan rocprofv3, satu untuk prefill terpanjang dan satu untuk decode. Masing-masing mencakup startup dan warmup proses. File `prefill/summary.json` dan `decode/summary.json` mengurutkan kernel serta arah transfer menurut akumulasi waktu. Dispatch pada antrean berbeda bisa tumpang tindih. Gunakan durasi ini untuk memilih operasi yang perlu diperiksa.
- Hapus `--hip-trace 256` untuk mengukur throughput saja, termasuk lewat Vulkan. Tracing membutuhkan rocprofv3 yang cocok dengan runtime dan device. Jika dispatch kosong, perintah berakhir dengan error dan menyimpan hasil benchmark serta log yang sudah terkumpul.

Untuk uji HTTP, teruskan kandidat ke launcher, misalnya `amd-harness-run --server /path/to/build-hip/bin/llama-server --model /path/to/model.gguf --device ROCm0 --batch-size 512 --ubatch 256`. Gunakan replay di bawah untuk melihat dampaknya pada TTFT dan request sukses.

Contoh yang sudah dijalankan menggunakan SmolLM2 pada CPU, 2 thread, batch logis 256, dan microbatch 32, 64, 128. Ada 12 kombinasi dan 5 pengulangan per kombinasi. [Hasil mentah](benchmarks/microbatch-cpu/bench.json) dan [perbandingan](benchmarks/microbatch-cpu/comparison.json).

### Ukur request melalui HTTP

Jalankan backend dengan pengaturan yang sama untuk semua mode gateway. Contoh berikut memakai empat slot dan 32.768 token konteks total. Periksa log startup untuk penempatan layer, device, dan konteks efektif tiap slot. Jalankan satu backend pada satu waktu agar bobot model dan buffer dari dua proses tidak ikut memengaruhi hasil.

```sh
/path/to/llama.cpp/build-vulkan/bin/llama-server \
  -m /path/to/model.gguf --alias local --host 127.0.0.1 --port 8080 \
  --device Vulkan0 -ngl 999 -c 32768 -np 4 --no-cache-prompt --metrics
```

Di terminal terpisah, jalankan tiga mode. Jika backend dijalankan dengan satu atau dua slot, samakan `--slots` di ketiga gateway.

```sh
amd-harness --port 8081 --slots 4 --mode fixed
amd-harness --port 8082 --slots 4 --mode priority
amd-harness --port 8083 --slots 4 --mode adaptive
```

Setelah model siap, lakukan satu replay pendek untuk pemanasan. Lalu jalankan pengukuran.

```sh
amd-harness-bench --model local --target direct=http://127.0.0.1:8080 \
  --target fixed=http://127.0.0.1:8081 --target priority=http://127.0.0.1:8082 \
  --target adaptive=http://127.0.0.1:8083 --requests 120 --rps 2 --seed 42 \
  --interactive-slo-ms 3000 --telemetry --out results/vulkan-moe-http.json
```

Runner mengirim request sesuai jadwal yang ditentukan seed, walau request sebelumnya masih berjalan. Setiap target menerima campuran chat pendek dan ringkasan dokumen sintetis yang sama secara bergiliran. JSON menyimpan hash trace, hasil tiap request, dan sampel gateway per detik saat `--telemetry` aktif. TTFT dimulai saat request dikirim dan berakhir pada delta pertama yang membawa isi, reasoning, atau tool call. Waktu keluaran yang terlihat dan jeda antarchunk dilaporkan tersendiri. Satu request gagal membuat CLI keluar dengan status 1 setelah menyimpan laporan. Kegagalan dipisah dari persentil request sukses dan tetap dihitung dalam denominator SLO.

Ulangi dengan urutan target dibalik dan setidaknya tiga seed. Ukur saat host idle dan saat workload latar belakang yang sama aktif. Catat BIOS/UMA, kernel, driver, profil daya, commit llama.cpp, dan konfigurasi server. Pastikan trace telemetry menunjukkan tekanan yang dimaksud benar-benar terjadi. Nilai adaptive dari p95 TTFT, persentase interaktif yang memenuhi SLO, request sukses per detik, serta kegagalan batch. Baseline `priority` mengisolasi kontribusi sinyal memori dari kontribusi prioritas.

## Verifikasi lokal

```sh
python -m unittest discover -v
```

Tes menjalankan gateway dan backend HTTP simulasi. Pengukuran kinerja HIP/Vulkan memerlukan mesin AMD target.

Pengujian end-to-end pada Debian 13 x86_64 memakai llama.cpp b12800 CPU, SmolLM2-135M-Instruct Q4_K_M, dua thread, dua slot, dan konteks total 16.384 token. Replay seed 42 menghasilkan empat respons lengkap melalui backend langsung dan empat melalui gateway adaptif. Sampel kecil ini memverifikasi jalur HTTP, streaming, dan pencatatan hasil. [Laporan mentah CPU](benchmarks/cpu-smoke.json)
