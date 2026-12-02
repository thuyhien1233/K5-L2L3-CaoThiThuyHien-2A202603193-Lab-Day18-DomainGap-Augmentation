# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603193
Link fork GitHub: https://github.com/thuyhien1233/K5-L2L3-CaoThiThuyHien-2A202603193-Lab-Day18-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (CPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả chạy lệnh `labels` trên hai tập ảnh thật sau khi rà soát như sau:
- Tập `test` (`test_real`, 24 ảnh): 108 `car`, 26 `person` — so với nhãn gán sẵn: giữ nguyên 134, chỉnh 0, thêm 0, xóa 9.
- Tập `train` (`real_train`, 30 ảnh): 137 `car`, 11 `person` — so với nhãn gán sẵn: giữ nguyên 148, chỉnh 0, thêm 0, xóa 29.

Khi rà từng ảnh, hai lỗi gán nhãn sơ bộ của YOLO26x xuất hiện nhiều nhất là: (1) gán nhầm người đang đạp xe trên vỉa hè/lề đường thành `person`, ví dụ hai người đi xe đạp bên phải dưới tán cây trong `r011.jpg` và người đi xe đạp áo trắng bên trái trong `r025.jpg`; (2) gán nhầm phần nắp capo và phản chiếu kính lái của chính xe gắn camera ở sát mép dưới khung hình (`y` khoảng 268–300) thành `car`, xuất hiện hàng loạt ở `r019.jpg`, `r030.jpg`, `r045.jpg` và `r047.jpg`. Trường hợp khó quyết định nhất là các ô tô nối đuôi nhau ở rất xa dưới nắng ngược sáng hoặc bóng cây (như dãy xe phía chân trời trong `r019.jpg` và `r045.jpg`), khi kích thước phần nhìn thấy xấp xỉ ngưỡng 12×12 pixel và bị xe trước che khuất phần lớn thân xe.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 66.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 45.0 | 61.2 | 28.7 | 78.6 |
| synth_only | 33.2 | 42.7 | 23.8 | 99.8 |

Mô hình `synth_only` đạt AP50 gần tuyệt đối trên `test_synth` (`99.8`) nhưng giảm mạnh xuống `33.2` trên `test_real` (Recall chỉ đạt `27.6%`), tạo ra khoảng cách miền (domain gap) lớn tới `66.6` điểm AP50. Quan sát `results/synth_only_misses.jpg`, trong ảnh `r011.jpg` mô hình chỉ bắt được chiếc xe mui trần ở gần nhưng bỏ sót hoàn toàn chiếc xe tải thùng trắng lớn (Penske) ngay kế bên cùng nhóm người đi bộ đứng chờ sang đường; tương tự ở `r015.jpg` và `r028.jpg`, hàng loạt ô tô đỗ nối đuôi sát lề và người đi bộ dưới bóng cây râm đều bị bỏ sót (khung đỏ). Nguyên nhân chính là ảnh CARLA có bề mặt đồ họa sạch nét, xe cộ tách rời trên làn đường rộng, trong khi ảnh thật có hiện tượng chói ngược sáng, phản chiếu kính chắn gió, bóng râm cây loang lổ và mật độ xe đỗ che khuất nhau dày đặc hơn nhiều.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi thực hiện tuần tự 5 lượt thử nghiệm từ `thu1` đến `thu5`, mỗi lượt kiểm chứng một giả thuyết trước khi kết hợp:

- **`thu1` (Trộn 30 ảnh thật + 200 ảnh synthetic ngẫu nhiên, không augmentation)**: Giả thuyết rằng bổ sung 200 ảnh CARLA giúp tăng lượng mẫu cho hai lớp hơn hẳn 30 ảnh thật đơn lẻ. Kết quả AP50 thật tăng từ `45.0` lên `50.3` (`car` lên `67.3`, `person` lên `33.3`). Tuy nhiên tập synthetic gốc có tới một nửa là ảnh ban đêm và sương mù (`night=1`, `fog=1`) lệch xa tập ảnh thật ban ngày, nên tôi quyết định lọc điều kiện thời tiết và giảm tỷ lệ synthetic ở lượt sau.
- **`thu2` (Trộn 30 ảnh thật + 100 ảnh synthetic lọc `night=0, fog=0`)**: Giả thuyết rằng giữ 100 ảnh CARLA ban ngày, không sương mù sẽ giảm nhiễu miền và tăng độ chính xác. Kết quả Precision trên ảnh thật tăng từ `78.9%` lên `82.1%` và AP50 lớp `person` nhích lên `33.8`, dù AP50 chung giảm nhẹ xuống `49.0` do tổng số ảnh giảm. Tôi giữ tập 100 ảnh ban ngày sạch này làm nền để thử augmentation.
- **`thu3` (Chỉ bật augmentation đơn giản lúc train)**: Giả thuyết rằng lật ngang (`fliplr=0.5`), biến đổi màu nhẹ (`hsv_h=0.015, hsv_s=0.5, hsv_v=0.4`) và dịch/thu phóng (`scale=0.3, translate=0.1`) giúp mô hình bền vững hơn với ánh sáng và kích thước vật thể thật. Kết quả AP50 thật tăng vọt lên `55.8` (`+6.8` điểm so với `thu2`), đặc biệt lớp `person` tăng mạnh từ `33.8` lên `44.6`. Quyết định giữ bộ augmentation đơn giản này và bổ sung tiếp kỹ thuật thu hẹp lệch màu miền ở lượt `thu4`.
- **`thu4` (Thêm augmentation nâng cao offline FDA `style="fda"`, `copies=1` cho 100 ảnh synthetic)**: Giả thuyết rằng chuyển biên độ tần số thấp từ ảnh `real_train` sang ảnh CARLA bằng FDA sẽ kéo phân bố màu và độ sáng của ảnh mô phỏng gần ảnh đường thật hơn. Kết quả AP50 thật tiếp tục tăng lên `56.2` (`car` đạt `69.1`, Recall tăng từ `53.0%` lên `55.2%`). Kiểm tra `results/thu4_augmented.jpg` cho thấy bản sao bên phải đã mang sắc độ ánh sáng gần ảnh thật hơn bản gốc CARLA bên trái nhưng ranh giới xe và người đi bộ vẫn sắc nét, không làm sai lệch box.
- **`thu5` (Kết hợp lặp ảnh thật `real=3`, FDA, dán vật thể nhỏ `paste_car=2, paste_person=2`, `mosaic=0.5` và `iterations=600`)**: Vì ở `thu4` lớp `person` (`43.3`) vẫn thấp hơn nhiều so với `car` (`69.1`) và nhiều vật nhỏ ở xa còn bị sót, tôi giả thuyết rằng lặp 3 lần ảnh thật (90 ảnh thật cân bằng với 100 synth gốc + 100 synth biến đổi), dán thêm ô tô/người cỡ nhỏ theo phối cảnh đường kết hợp ghép `mosaic=0.5` trong 600 bước sẽ cải thiện mạnh khả năng bắt vật nhỏ. Kết quả AP50 thật bứt phá lên `61.8` (`person` tăng vọt lên `53.4`, `car` đạt `70.1`, Recall đạt `59.0%`). Kiểm tra `results/thu5_batch.jpg` (các ô `m060_c1.jpg`, `m072_c1.jpg`, `train-s-04-0071_c1.jpg`, `r052.jpg`) xác nhận các vật thể dán thêm và ghép mosaic vẫn nhận diện rõ ràng, khung nhãn bám sát đúng vật thể.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 45.0 | 61.2 | 28.7 | 50.0 | 72.0 | 78.6 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 33.2 | 42.7 | 23.8 | 27.6 | 90.2 | 99.8 |
| thu5 | 90+100+100 | 600 | 480 | 10 | 61.8 | 70.1 | 53.4 | 59.0 | 76.0 | 100.0 |
| thu4 | 30+100+100 | 400 | 480 | 10 | 56.2 | 69.1 | 43.3 | 55.2 | 75.5 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.8 | 67.0 | 44.6 | 53.0 | 78.0 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 50.3 | 67.3 | 33.3 | 53.0 | 78.9 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.0 | 64.2 | 33.8 | 51.5 | 82.1 | 99.6 |

Cấu hình cuối cùng được chọn là **`thu5`**, đạt **AP50 thật = `61.8`**, tăng **`+16.8` điểm AP50** so với baseline `real_only` (`45.0`), trong đó lớp `car` tăng `+8.9` điểm (`61.2` → `70.1`) và lớp `person` tăng `+24.7` điểm (`28.7` → `53.4`). Kết quả cho thấy chỉ trộn dữ liệu mô phỏng thô mới giúp cải thiện vừa phải (`+5.3` điểm ở `thu1`), còn sự kết hợp giữa lọc ảnh CARLA ban ngày, cân bằng tỷ lệ lặp ảnh thật (`real=3`), chuyển phong cách màu FDA, dán thêm vật thể nhỏ và augmentation hình học/màu sắc mới là yếu tố quyết định thu hẹp domain gap.

Giới hạn của bằng chứng hiện tại là tập `test_real` chỉ gồm 24 ảnh (108 `car` và vỏn vẹn 26 `person`), nên cỡ mẫu nhỏ khiến chỉ số AP50 nhạy cảm với từng dự đoán đúng hoặc sai đơn lẻ. Hơn nữa, việc dùng chung tập 24 ảnh `test_real` để quan sát lỗi và lựa chọn cấu hình qua nhiều lượt liên tiếp tạo ra thiên lệch chọn lọc (selection bias / nguy cơ overfitting lên tập đánh giá), nên mức tăng AP50 thực tế trên tập chấm độc lập hoàn toàn mới của Coach có thể chênh lệch so với con số `+16.8` điểm này.
