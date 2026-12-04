# DS102.R11.CNVN - Bài tập thực hành 4

## 1. Giới thiệu

Dự án được thực hiện trong khuôn khổ môn học **Học Máy Thống Kê**.

Mục tiêu của dự án là xây dựng và đánh giá các mô hình Support Vector Machine (SVM) phục vụ bài toán phân loại văn bản tin tức. Dữ liệu được thu thập từ trang báo điện tử VnExpress và sử dụng xuyên suốt các bài tập.

Dự án triển khai bốn phương pháp xây dựng mô hình SVM:

- **Assignment 1:** Hard-margin SVM sử dụng thuật toán SMO, tự cài đặt bằng NumPy.
- **Assignment 2:** Soft-margin SVM sử dụng thuật toán SMO, tự cài đặt bằng NumPy.
- **Assignment 3:** Soft-margin SVM sử dụng Stochastic Gradient Descent (SGD), tự cài đặt bằng NumPy.
- **Assignment 4:** SVM sử dụng thư viện Scikit-learn (`sklearn.svm.SVC`).

Các mô hình được huấn luyện và đánh giá trên cùng một bộ dữ liệu nhằm so sánh hiệu quả giữa các phương pháp.

## 2. Công nghệ sử dụng

| Công nghệ | Mục đích |
|---|---|
| Python | Ngôn ngữ lập trình chính |
| NumPy | Xử lý dữ liệu số và tự cài đặt thuật toán SVM |
| SciPy | Lưu trữ và xử lý ma trận dữ liệu thưa |
| Scikit-learn | Tiền xử lý văn bản và xây dựng mô hình SVC |
| Joblib | Lưu mô hình đã huấn luyện |
| JSON | Lưu trữ dữ liệu bài viết và kết quả đánh giá |
| TF-IDF | Chuyển đổi văn bản thành vector đặc trưng |

## 3. Thu thập và xây dựng bộ dữ liệu

### 3.1. Nguồn dữ liệu

Dữ liệu được thu thập từ trang web: https://vnexpress.net/

Bộ dữ liệu ban đầu gồm **700 bài viết thuộc 10 chuyên mục**, mỗi chuyên mục có 70 bài viết.

Đối với các bài tập SVM, dự án chỉ lựa chọn hai chuyên mục để thực hiện bài toán phân loại văn bản nhị phân:

- Thể thao (Label 6).
- Giải trí (Label 7).

Như vậy, bộ dữ liệu sử dụng trong thực nghiệm gồm 140 bài viết, với 70 bài viết cho mỗi lớp.

### 3.2. Các lớp dữ liệu

| Nhãn gốc | Chuyên mục | Nhãn SVM |
|---:|---|---:|
| 6 | Thể thao | -1 |
| 7 | Giải trí | +1 |

Việc chuyển đổi nhãn sang -1 và +1 phù hợp với cách biểu diễn nhãn trong các thuật toán SVM.

Mỗi bài viết được lưu trữ với các thông tin như tiêu đề, mô tả, nội dung, đường dẫn, ngày đăng và nhãn phân loại.

### 3.3. Tiền xử lý dữ liệu

Dữ liệu sau khi thu thập được xử lý trước khi đưa vào các mô hình Machine Learning.

Các bước chính:

1. Đọc dữ liệu bài viết từ file JSON.
2. Lựa chọn các bài viết thuộc hai chuyên mục Thể thao và Giải trí.
3. Kết hợp tiêu đề, mô tả và nội dung bài viết thành văn bản đầu vào.
4. Chuyển đổi nhãn gốc 6 và 7 thành -1 và +1.
5. Chia dữ liệu thành các tập Train, Validation và Test theo tỷ lệ 70%, 15% và 15%.
6. Sử dụng TF-IDF để chuyển đổi văn bản thành vector đặc trưng.

### 3.4. Chia tập dữ liệu

Bộ dữ liệu gồm 140 bài viết được chia như sau:

| Tập dữ liệu | Số lượng | Tỷ lệ |
|---|---:|---:|
| Train | 98 | 70% |
| Validation | 21 | 15% |
| Test | 21 | 15% |
| **Tổng cộng** | **140** | **100%** |

Việc chia dữ liệu được thực hiện theo phương pháp phân tầng (Stratified Split), nhằm duy trì tỷ lệ các lớp trong từng tập dữ liệu.

Quá trình chia tập được thực hiện trước khi xây dựng TF-IDF. Bộ từ vựng và trọng số IDF chỉ được học từ tập Train để tránh rò rỉ thông tin từ Validation và Test.

### 3.5. Vector hóa văn bản

Sử dụng phương pháp TF-IDF để biểu diễn văn bản dưới dạng vector số.

Cấu hình chính:

- Số lượng đặc trưng tối đa (`max_features`): 5.000.
- N-gram: `(1, 2)`, bao gồm unigram và bigram.
- Sử dụng `sublinear_tf=True`.

Kích thước dữ liệu sau khi vector hóa:

| Tập dữ liệu | Kích thước |
|---|---|
| Train | 98 × 5.000 |
| Validation | 21 × 5.000 |
| Test | 21 × 5.000 |

Các ma trận TF-IDF được lưu dưới dạng file `.npz`, còn nhãn được lưu dưới dạng file `.npy` trong thư mục `SVM/Data/`.

## 4. Cấu trúc thư mục dự án

```text
24521595_DS102.R11.CNVN.1_BTTH4/
├── DataCollection/                  # Thu thập và kiểm tra dữ liệu từ VnExpress
│   ├── config.py                    # Cấu hình các thông số và danh mục thu thập dữ liệu
│   ├── extract_article.py           # Trích xuất nội dung bài viết từ trang báo
│   ├── crawler.py                   # Thu thập các bài viết thuộc 10 danh mục
│   ├── validate_data.py             # Kiểm tra tính hợp lệ và chất lượng dữ liệu
│   ├── inspect_data.py              # Thống kê, kiểm tra và quan sát dữ liệu đã thu thập
│   ├── preprocess_data.py           # Làm sạch và tiền xử lý dữ liệu văn bản
│   └── split_data.py                # Chia dữ liệu thành Train, Validation và Test
│
├── Data/                            # Lưu trữ dữ liệu phục vụ cả 3 Assignment
│   ├── Raw/                         # Dữ liệu thô ban đầu
│   │   └── DataReceived.json        # Dữ liệu bài viết được thu thập từ VnExpress
│   │
│   ├── Processed/                   # Dữ liệu sau khi tiền xử lý
│   │   └── ProcessedData.json       # Dữ liệu đã làm sạch và chuẩn hóa văn bản
│   │
│   ├── Splits/                      # Dữ liệu được chia thành các tập
│   │   ├── train.json               # Tập huấn luyện mô hình (Train)
│   │   ├── validation.json          # Tập kiểm định mô hình (Validation)
│   │   └── test.json                # Tập kiểm tra mô hình (Test)
│   │
│   └── Vectorized/                  # Dữ liệu văn bản sau khi chuyển thành vector
│       ├── vocabulary.json          # Danh sách từ vựng được xây dựng từ tập Train
│       ├── vectorizer_config.json   # Cấu hình của quá trình vector hóa TF-IDF
│       └── tfidf_data.npz           # Các ma trận TF-IDF của Train, Validation và Test
│
├── SVM/
│   ├── Data/                        # Dữ liệu đầu vào cho các mô hình SVM
│   │   ├── X_train.npz              # Ma trận TF-IDF của tập Train
│   │   ├── X_val.npz                # Ma trận TF-IDF của tập Validation
│   │   ├── X_test.npz               # Ma trận TF-IDF của tập Test
│   │   ├── y_train.npy              # Nhãn của tập Train
│   │   ├── y_val.npy                # Nhãn của tập Validation
│   │   └── y_test.npy               # Nhãn của tập Test
│   │
│   ├── Results/                     # Lưu mô hình và kết quả thực nghiệm
│   │   ├── assignment1_model.npz    # Mô hình Hard-margin SVM
│   │   ├── assignment1.json         # Kết quả Assignment 1
│   │   ├── assignment2_model.npz    # Mô hình Soft-margin SVM (SMO)
│   │   ├── assignment2.json         # Kết quả Assignment 2
│   │   ├── assignment3_model.npz    # Mô hình Soft-margin SVM (SGD)
│   │   ├── assignment3_loss.npy     # Lịch sử hàm mục tiêu Assignment 3
│   │   ├── assignment3.json         # Kết quả Assignment 3
│   │   ├── assignment4_model.pkl    # Mô hình Scikit-learn SVC
│   │   └── assignment4.json         # Kết quả Assignment 4
│   │
│   ├── Assignment1/
│   │   └── train.py                 # Hard-margin SVM sử dụng SMO
│   │
│   ├── Assignment2/
│   │   └── train.py                 # Soft-margin SVM sử dụng SMO
│   │
│   ├── Assignment3/
│   │   └── train.py                 # Soft-margin SVM sử dụng SGD
│   │
│   ├── Assignment4/
│   │   └── train.py                 # SVM sử dụng Scikit-learn
│   │
│   ├── prepare_data.py              # Lọc dữ liệu, chia tập và vector hóa TF-IDF
│   └── svm_utils.py                 # Các hàm dùng chung cho các Assignment
│
└── README.md                        # Giới thiệu và hướng dẫn sử dụng dự án
```

## 5. Nội dung thực hiện các Assignment

### Assignment 1 - Hard-margin SVM sử dụng NumPy và SMO

Mục tiêu: Tự cài đặt thuật toán Hard-margin SVM để giải quyết bài toán phân loại văn bản thành hai lớp.

Các nội dung triển khai:

- Sử dụng NumPy để xử lý dữ liệu và thực hiện các phép toán.
- Xây dựng mô hình Hard-margin SVM với Linear Kernel.
- Chuyển bài toán tối ưu về dạng đối ngẫu (Dual Optimization).
- Sử dụng thuật toán Sequential Minimal Optimization (SMO) để tối ưu các hệ số Lagrange.
- Xác định các Support Vectors.
- Tính toán trọng số và Bias của mô hình.
- Kiểm tra điều kiện KKT và ràng buộc của bài toán.
- Đánh giá mô hình trên Validation và Test.
- Tính các chỉ số Accuracy, Precision, Recall và F1-score.
- Lưu mô hình và kết quả thực nghiệm.

### Assignment 2 - Soft-margin SVM sử dụng NumPy và SMO

Mục tiêu: Tự cài đặt thuật toán Soft-margin SVM nhằm xử lý bài toán phân loại trong trường hợp dữ liệu có thể không phân tách tuyến tính hoàn toàn.

Các nội dung triển khai:

- Sử dụng NumPy để xây dựng mô hình Soft-margin SVM.
- Sử dụng Linear Kernel.
- Bổ sung tham số C để kiểm soát mức độ phạt đối với các mẫu vi phạm Margin.
- Xây dựng bài toán tối ưu đối ngẫu với ràng buộc \(0 \leq \alpha_i \leq C\).
- Sử dụng thuật toán SMO để tối ưu các hệ số Lagrange.
- Xác định Support Vectors và các Support Vectors nằm tại giới hạn C.
- Kiểm tra điều kiện KKT và ràng buộc của bài toán.
- Đánh giá mô hình trên Validation và Test.
- Tính các chỉ số Accuracy, Precision, Recall và F1-score.
- Lưu mô hình và kết quả thực nghiệm.

### Assignment 3 - Soft-margin SVM sử dụng NumPy và SGD

Mục tiêu: Tự cài đặt Soft-margin SVM theo hướng tối ưu trực tiếp hàm mục tiêu nguyên thủy bằng Stochastic Gradient Descent.

Các nội dung triển khai:

- Sử dụng NumPy để xây dựng mô hình SVM.
- Xây dựng hàm Hinge Loss.
- Xây dựng hàm mục tiêu kết hợp Regularization và Hinge Loss.
- Tính Gradient theo từng mẫu dữ liệu.
- Cập nhật trọng số và Bias bằng Stochastic Gradient Descent.
- Sử dụng Early Stopping để kiểm soát quá trình huấn luyện.
- Theo dõi giá trị hàm mục tiêu trong quá trình huấn luyện.
- Đánh giá mô hình trên Validation và Test.
- Tính các chỉ số Accuracy, Precision, Recall và F1-score.
- Lưu mô hình, lịch sử hàm mục tiêu và kết quả thực nghiệm.

### Assignment 4 - SVM sử dụng thư viện Scikit-learn

Mục tiêu: Sử dụng thư viện Scikit-learn để xây dựng và đánh giá mô hình Support Vector Machine.

Các nội dung triển khai:

- Sử dụng `sklearn.svm.SVC` để xây dựng mô hình SVM.
- Sử dụng Linear Kernel.
- Thiết lập tham số C = 1.0.
- Huấn luyện mô hình trên tập Train.
- Xác định số lượng Support Vectors.
- Đánh giá mô hình trên Validation và Test.
- Tính các chỉ số Accuracy, Precision, Recall và F1-score.
- Lưu mô hình bằng Joblib.
- Đọc kết quả từ ba Assignment trước để xây dựng bảng so sánh hiệu quả giữa bốn phương pháp.

## 6. Cài đặt môi trường

Mở Terminal tại thư mục gốc dự án.

### 6.1. Cài đặt các thư viện cần thiết

Dự án sử dụng NumPy để tự cài đặt các thuật toán, Scikit-learn để tiền xử lý dữ liệu và xây dựng mô hình SVC, cùng một số thư viện hỗ trợ khác.

Cài đặt các thư viện:

```bash
pip install numpy scipy scikit-learn joblib
```

Lưu ý: Nếu các thư viện đã được cài đặt trước đó thì không cần cài đặt lại.

## 7. Cách chạy chương trình

### 7.1. Thu thập và xử lý dữ liệu từ VnExpress

Dự án sử dụng dữ liệu bài viết được thu thập từ trang báo điện tử VnExpress (https://vnexpress.net/).

Bộ dữ liệu ban đầu gồm 700 bài viết thuộc 10 chuyên mục, mỗi chuyên mục có 70 bài viết. Để thực hiện các bài tập SVM, chương trình chỉ sử dụng hai chuyên mục Thể thao và Giải trí.

Nếu muốn tự thu thập và xây dựng lại bộ dữ liệu, thực hiện các bước sau tại Terminal ở thư mục gốc dự án.

**Bước 1: Thu thập dữ liệu**

Chạy chương trình crawler:

```bash
python DataCollection/crawler.py
```

Chương trình sẽ truy cập VnExpress, thu thập các bài viết thuộc 10 chuyên mục đã được cấu hình và lưu dữ liệu vào thư mục dữ liệu thô.

**Bước 2: Kiểm tra dữ liệu đã thu thập**

```bash
python DataCollection/validate_data.py
```

Chương trình kiểm tra tính hợp lệ của dữ liệu, bao gồm các thông tin thiếu, bài viết trùng lặp và các điều kiện chất lượng dữ liệu.

**Bước 3: Kiểm tra và thống kê dữ liệu**

```bash
python DataCollection/inspect_data.py
```

Chương trình hiển thị thống kê và thông tin tổng quan về bộ dữ liệu đã thu thập.

**Bước 4: Tiền xử lý dữ liệu**

```bash
python DataCollection/preprocess_data.py
```

Chương trình thực hiện làm sạch và chuẩn hóa nội dung bài viết, sau đó lưu dữ liệu đã xử lý vào thư mục `Data/Processed/`.

**Lưu ý:**

- Cần cài đặt các thư viện cần thiết trước khi chạy chương trình.
- Chỉ thu thập lại dữ liệu khi thực sự cần thiết.
- Việc thu thập và xử lý lại dữ liệu có thể làm thay đổi số lượng bài viết cũng như kết quả thực nghiệm.
- Sau khi chuẩn bị dữ liệu thành công, có thể tiến hành chạy lần lượt bốn Assignment theo hướng dẫn bên dưới.

### 7.2. Chuẩn bị dữ liệu

Dự án đã có sẵn dữ liệu bài viết đã tiền xử lý trong thư mục `SVM/Data`.

Để tạo lại dữ liệu phục vụ các bài tập SVM, chạy lệnh sau tại thư mục gốc:

```bash
python SVM/prepare_data.py
```

Chương trình sẽ thực hiện:

1. Đọc dữ liệu từ `Data/Processed/ProcessedData.json`.
2. Lọc các bài viết thuộc hai lớp Thể thao và Giải trí.
3. Chuyển đổi nhãn thành -1 và +1.
4. Chia dữ liệu thành Train, Validation và Test.
5. Xây dựng TF-IDF từ tập Train.
6. Lưu các ma trận đặc trưng và nhãn vào `SVM/Data/`.

Lưu ý: Chỉ chạy lại bước chuẩn bị dữ liệu khi thực sự cần thiết. Việc tạo lại dữ liệu có thể làm thay đổi kết quả thực nghiệm.

### 7.3. Chạy Assignment 1

```bash
python -m SVM.Assignment1.train
```

### 7.4. Chạy Assignment 2

```bash
python -m SVM.Assignment2.train
```

### 7.5. Chạy Assignment 3

```bash
python -m SVM.Assignment3.train
```

### 7.6. Chạy Assignment 4

```bash
python -m SVM.Assignment4.train
```

Assignment 4 sẽ tự động đọc kết quả JSON của Assignment 1, 2 và 3 để hiển thị bảng so sánh bốn mô hình.

Lưu ý: Cần chạy và lưu kết quả của Assignment 1, 2 và 3 trước khi chạy Assignment 4.

## 8. Kết quả thực nghiệm

Các kết quả của từng Assignment được lưu trong thư mục `SVM/Results/`.

Các loại kết quả bao gồm:

- File JSON chứa thông tin cấu hình và kết quả đánh giá.
- File mô hình đã huấn luyện (`.npz` hoặc `.pkl`).
- Lịch sử hàm mục tiêu của Assignment 3 (`.npy`).

### 8.1. Bảng so sánh kết quả

Kết quả thực nghiệm sau khi huấn luyện bốn mô hình:

| Assignment | Phương pháp | Validation F1 | Test F1 | Validation Accuracy | Test Accuracy |
|---|---|---:|---:|---:|---:|
| Assignment 1 | Hard-margin SVM - SMO | 1.0000 | 1.0000 | 100% | 100% |
| Assignment 2 | Soft-margin SVM - SMO | 1.0000 | 1.0000 | 100% | 100% |
| Assignment 3 | Soft-margin SVM - SGD | 0.9565 | 0.9474 | 95.24% | 95.24% |
| Assignment 4 | Scikit-learn SVC | 1.0000 | 1.0000 | 100% | 100% |

### 8.2. Nhận xét kết quả

- **Assignment 1:** Hard-margin SVM sử dụng SMO đạt kết quả hoàn hảo trên cả Validation và Test.
- **Assignment 2:** Soft-margin SVM sử dụng SMO cũng đạt kết quả hoàn hảo tương tự.
- **Assignment 3:** Soft-margin SVM sử dụng SGD đạt Validation Accuracy 95.24% và Test Accuracy 95.24%. Kết quả thấp hơn một chút so với các phương pháp còn lại.
- **Assignment 4:** SVC của Scikit-learn đạt kết quả tương đương Assignment 1 và Assignment 2.

Trong lần thực nghiệm này, ba phương pháp Hard-margin SVM, Soft-margin SVM sử dụng SMO và Scikit-learn SVC có kết quả tốt nhất trên bộ dữ liệu kiểm tra.

Lưu ý: Tập Test chỉ gồm 21 bài viết. Kết quả Accuracy 100% tương ứng với việc phân loại đúng cả 21 bài viết, chưa đủ để khẳng định mô hình có khả năng tổng quát hóa hoàn hảo trên các dữ liệu mới.

## 9. Kết luận

Dự án đã xây dựng và đánh giá được bốn phương pháp phân loại văn bản bằng Support Vector Machine trên bộ dữ liệu tin tức thu thập từ VnExpress.

Thông qua bốn Assignment, dự án đã thực hiện việc tự cài đặt Hard-margin SVM và Soft-margin SVM bằng thuật toán SMO, xây dựng Soft-margin SVM theo hướng tối ưu bằng Stochastic Gradient Descent, đồng thời sử dụng thư viện Scikit-learn để huấn luyện mô hình SVC.

Các mô hình được đánh giá trên cùng bộ dữ liệu với các chỉ số Accuracy, Precision, Recall và F1-score, qua đó hỗ trợ so sánh hiệu quả giữa các phương pháp tối ưu và cách triển khai khác nhau.

Dự án giúp củng cố kiến thức về xử lý dữ liệu văn bản, biểu diễn văn bản bằng TF-IDF, bài toán tối ưu trong SVM, thuật toán SMO, Stochastic Gradient Descent và đánh giá hiệu quả các mô hình Machine Learning.