# MHOT: khảo sát hệ số phân nhánh k và SIMD

Bản sửa đổi của crate `persistent-hot` trong artifact của bài MHOT
(Xie et al., USENIX Security 2026; Zenodo DOI 10.5281/zenodo.20338741).

Mục tiêu: chạy k = 16 / 32 / 64 (feature `k16`, mặc định k32, `k64`) và thêm đường SIMD AVX-512.
Trạng thái: đang làm, nhánh `param-k`.

## Cách dùng

Repo chỉ chứa crate `persistent-hot`. Tải artifact gốc từ Zenodo, thay thư mục
`asb-authdb/persistent-hot` bằng repo này, rồi chạy:

    export CMAKE_POLICY_VERSION_MINIMUM=3.5
    cargo test --release --lib config
    cargo test --release --lib config --features k16
    cargo test --release --lib config --features k64

## Nguồn gốc

Mã gốc thuộc nhóm tác giả bài MHOT; `Cargo.toml` khai báo giấy phép MIT.
Phần sửa đổi trong repo này: tham số hóa k và SIMD.
