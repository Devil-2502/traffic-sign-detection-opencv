# Phát hiện và nhận dạng biển báo giao thông trong video (OpenCV)

Đồ án cuối kỳ môn **Nhập môn Xử lý ảnh số (505060)**, Trường Đại học Tôn Đức Thắng.
GVHD: ThS. Trịnh Hùng Cường.

Chương trình đọc video quay từ xe đang chạy, tìm mọi biển báo giao thông xuất hiện, theo dõi từng biển qua các frame rồi nhận dạng nội dung biển (ví dụ cấm đi ngược chiều, cấm dừng đỗ, biển chỉ dẫn...). Kết quả được vẽ khung và nhãn trực tiếp lên video đầu ra.

Toàn bộ dùng xử lý ảnh cổ điển với OpenCV + NumPy, **không dùng deep learning**.

![Demo: phát hiện và nhận dạng biển báo](docs/demo.gif)

## Thành viên

Nguyễn Văn Tâm · Phạm Nguyễn Tuấn Kiệt · Lê Trung Bảo · Trần Trung Tín

**Phần tôi phụ trách (Lê Trung Bảo):** theo dõi đối tượng qua các frame (tracking) và xử lý video đầu vào/đầu ra.

## Cách hoạt động

1. **Tách màu theo HSV**: tạo mặt nạ cho các màu đỏ, xanh dương, vàng, trắng đặc trưng của biển báo.
2. **Tìm ứng viên theo hình dạng**: biển tròn (đánh giá độ tròn), biển tam giác (viền đỏ, nền vàng) và biển chữ nhật (biển chỉ dẫn nền xanh).
3. **Lọc ứng viên**: loại bỏ theo kích thước, vị trí trong khung hình và đặc trưng màu bên trong.
4. **Theo dõi qua thời gian (tracking)**: nối các phát hiện giữa các frame thành track, cho phép mất dấu vài frame, gộp các track bị che khuất và chỉ giữ những biển to dần khi xe tiến lại gần.
5. **Nhận dạng nội dung**: chuẩn hóa ảnh biển về 48×48 rồi phân tích ký hiệu bên trong; nhãn cuối cùng được bỏ phiếu trên các frame biển đủ lớn.
6. **Xuất video**: lượt đọc thứ hai vẽ khung và nhãn lên từng frame, ghi ra file `.mp4`.

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
pip install -r requirements.txt
```

## Cách chạy

```bash
python traffic_sign_detection.py video1.mp4 video2.mp4
```

Nếu không truyền tham số, chương trình mặc định đọc `video1.mp4` và `video2.mp4` trong thư mục hiện tại. Mỗi video đầu vào tạo ra một file `<tên video>_<MSSV nhóm>.mp4`, đồng thời terminal in danh sách biển tìm được kèm thời điểm xuất hiện.

> Video đầu vào không được đưa lên repo vì dung lượng lớn.
