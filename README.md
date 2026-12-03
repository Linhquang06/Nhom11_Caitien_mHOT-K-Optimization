# mHOT – Cải tiến Persistent HOT

## 1. Giới thiệu

Dự án cải tiến Persistent HOT, hỗ trợ ba hệ số phân nhánh:

- K16: Fanout 16.
- K32: Fanout 32 (mặc định).
- K64: Fanout 64.

## 2. Yêu cầu môi trường

- Ubuntu trên WSL2 hoặc Linux x86_64.
- CPU hỗ trợ AVX2 và BMI2.
- Git.
- Rust nightly 2023-01-20.
- GCC, G++, CMake.
- Các thư viện: build-essential, pkg-config, libssl-dev.

## 3. Cài đặt môi trường

Cài đặt công cụ hệ thống:

    sudo apt update
    sudo apt install -y build-essential cmake git curl pkg-config libssl-dev

Cài đặt Rust:

    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
    source "$HOME/.cargo/env"
    rustup toolchain install nightly-2023-01-20

Kiểm tra phiên bản:

    rustc --version
    cargo --version
    cmake --version
    gcc --version

## 4. Chuẩn bị mã nguồn

Repository này sử dụng dependency và cấu hình từ ASB workspace gốc, do đó cần tải artifact ASB trước:

https://doi.org/10.5281/zenodo.20338741

Giải nén artifact, truy cập thư mục workspace:

    cd authenticated-storage-benchmarks-paper-artifact-v1.0.0

Thay thế Persistent HOT gốc bằng repository cải tiến:

    mv asb-authdb/persistent-hot asb-authdb/persistent-hot-original
    git clone https://github.com/Linhquang06/Nhom11_Caitien_mHOT-K-Optimization.git asb-authdb/persistent-hot

Lưu ý: Thực hiện trên workspace mới giải nén, không chạy lệnh thay thế trên thư mục dự án đang sử dụng nếu chưa sao lưu.

## 5. Chạy kiểm thử

Chạy tại thư mục gốc ASB workspace:

    export CMAKE_POLICY_VERSION_MINIMUM=3.5

K32 – Cấu hình mặc định:

    cargo test -p persistent-hot --release --lib

K16 – Fanout 16:

    cargo test -p persistent-hot --release --lib --features k16

K64 – Fanout 64:

    cargo test -p persistent-hot --release --lib --features k64

Các lệnh trên chạy unit test của Persistent HOT theo từng cấu hình.

## 6. Lưu ý

- Sử dụng Rust nightly 2023-01-20 theo cấu hình workspace.
- Chạy lệnh Cargo tại thư mục gốc ASB workspace.
- CPU cần hỗ trợ AVX2 và BMI2 do cấu hình biên dịch của workspace.
- K32 là cấu hình mặc định khi không bật k16 hoặc k64.
- Kiểm thử thành công sẽ hiển thị test result: ok.
- Thời gian chạy có thể khác nhau tùy phần cứng.

## 7. Giấy phép

MIT License.
