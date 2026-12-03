# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Cấu hình train mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, 108 box gồm 84 `car`, 11 `truck`, 13 `pedestrian`. Bốn ảnh test không có vật nào đạt chiều cao tối thiểu 16 px (`d19_035`, `d19_068`, `d19_139`, `d19_267`). Mã băm test: `7c6b3818...dda8b`, đã commit trước khi train.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Danh sách do `python tools/al.py init --seed 42` gợi ý được giữ nguyên, không thay ảnh nào. Công cụ chọn trải đều theo các đoạn ghi: 20 ảnh thuộc 7 trong 10 đoạn ghi (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 2 ảnh), hai ảnh cùng đoạn cách nhau từ 3 giây. Lý do giữ nguyên: vòng 0 chưa có thông tin về model nên chọn trải đều là phương án ít thiên lệch, và giúp so sánh với các ảnh do model chọn ở vòng sau. Kết quả của cách chọn này: một số ảnh không có vật nào đạt 16 px (`d19_039`, `d19_155`, `d19_195`, `d19_278` có 0 box), và `d19_007` với `d19_047` gần như cùng một cảnh.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh):
  - Xe tải tiện ích có giá lồng sắt hoặc thùng dụng cụ: gán `truck`. Ảnh: test `d19_070`, `d19_272`; vòng 0 `d19_007`, `d19_047`; vòng 1 `d19_051`, `d19_060`, `d19_228`.
  - Pickup thùng thấp: gán `car`, kể cả khi có giá nóc (box bao cả giá nóc). Ảnh: test `d19_037`, `d19_084`, `d19_184`, `d19_220`; vòng 1 `d19_051`, `d19_060`, `d19_129`, `d19_188`.
  - Van chở hàng thân kín: gán `truck`. Ảnh: test `d19_024`, `d19_084`; vòng 2 `d19_008`. Van có nhiều cửa kính (minivan chở người): gán `car`.
  - Đầu kéo (semi): box chỉ bao cabin, không bao thùng kéo. Ảnh: test `d19_168`.
  - Nhà xe RV: gán `truck`. Guideline chưa có mục này. Ảnh: test `d19_272`.
  - Xe bị che một phần: gán nếu phần nhìn thấy cao từ 16 px (ví dụ xe sau hàng rào `d19_253`, xe sau xe khác `d19_007`, `d19_060`); bỏ nếu phần nhìn thấy dưới 16 px (ví dụ SUV trắng `d19_145`, xe sau bụi `d19_168`).
  - Ca sát ngưỡng 16 px: đo bằng cách đếm hàng pixel. Giữ khi từ 16 px trở lên (`d19_212`, `d19_253`), bỏ khi dưới 16 px (`d19_145`, `d19_266`, `d19_035`).
  - Người đứng sau cửa cốp mở, chỉ thấy đầu và vai: vẫn gán `pedestrian` (`d19_266`).
  - Các đối tượng bị bỏ theo guideline: xe buýt (`d19_084`, `d19_184`, vòng 2 `d19_093`), rơ-moóc (`d19_168`, `d19_220`), người đạp xe (`d19_253`), thùng rác (vòng 2 `d19_101`) và nắp capo xe ghi hình.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.654 | 0.837 | 0.759 | 0.796 | 0.910 | 0.334 | 0.717 |
| round0 | 20 | 0.683 | 0.872 | 0.759 | 0.812 | 0.931 | 0.477 | 0.642 |
| round1 | 35 | 0.714 | 0.861 | 0.806 | 0.833 | 0.943 | 0.482 | 0.717 |
| round2 | 50 | 0.755 | 0.889 | 0.815 | 0.850 | 0.960 | 0.547 | 0.758 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Cả ba lớp đều có nhãn trong bộ test nên bảng không có dấu `–`. Số bỏ sót và nhận nhầm ở conf 0,25 (trên 108 box nhãn): baseline 26 bỏ sót, 16 nhận nhầm; round2 20 bỏ sót, 11 nhận nhầm.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 / 0 / 1 / 9 / 5 | `d19_188` (0,915), `d19_271` (0,891), `d19_060` (0,887). Các ảnh này có nhiều xe đỗ sát nhau, xe trong bóng râm hoặc bị che một phần, và xe pickup hoặc xe tiện ích nhìn từ phía sau. Giả thuyết: confidence của nhiều box nằm quanh 0,5 vì model sau 20 ảnh train chưa gặp đủ các dạng xe đỗ chồng nhau và xe đặc biệt. |
| round2 | 15 / 15 | 32 / 8 / 1 / 5 / 2 | `d19_088` (0,718), `d19_012` (0,714), `d19_157` (0,665). Các ảnh này có nhiều xe nhỏ ở xa (cao 17 đến 25 px), xe trong bóng cây hoặc ngược sáng. Giả thuyết: xe nhỏ gần ngưỡng 16 px nên model chỉ nhận ra với độ tin cậy trung bình. |

Hai ảnh `d19_057` và `d19_061` ở vòng 2 được duyệt với 0 box; điểm bất định của chúng là 0,5 do model không đưa ra box nào. Danh sách ảnh gợi ý cho vòng 3 đã được tạo (`selections/round3.txt`, ví dụ `d19_133` và `d19_202`) nhưng vòng 3 không được thực hiện.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,654 lên 0,755 (+0,101). AP50 theo lớp: `car` 0,910 → 0,960 (+0,050), `truck` 0,334 → 0,547 (+0,213), `pedestrian` 0,717 → 0,758 (+0,041). Precision tăng từ 0,837 lên 0,889, recall từ 0,759 lên 0,815. Số bỏ sót giảm từ 26 xuống 20, số nhận nhầm giảm từ 16 xuống 11.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?** `truck` cải thiện nhiều nhất (+0,213). Ở baseline, 9 dự đoán `truck` là nhận nhầm. Một giả thuyết là baseline COCO chưa phân biệt tốt xe thường với xe tải theo định nghĩa của bài, và dữ liệu train (17 box `truck` qua ba vòng) đã điều chỉnh phần nào. `truck` vẫn có AP50 thấp nhất (0,547) với recall 0,45; số mẫu train ít và gồm nhiều dạng xe khác nhau. `pedestrian` có recall thấp nhất (0,38, bỏ sót 8 trong 13 người); người trong ảnh cao khoảng 16 đến 30 px và rộng khoảng 7 đến 10 px. `pedestrian` giảm ở round0 (0,717 → 0,642) khi bộ train có 6 box người, rồi phục hồi ở vòng 1 và 2 sau khi thêm 6 box người.
- **Lỗi theo ID ảnh** (bỏ sót và nhận nhầm):
  - Bỏ sót: `d19_272`, ba nhà xe RV hoặc xe thùng (nhãn `truck`) không được phát hiện. Giả thuyết: ảnh train vòng 0 đến 2 không có nhà xe RV nào (17 box `truck`, chủ yếu là xe tải tiện ích và xe thùng), trong khi nhãn RV là `truck` theo quy ước riêng của báo cáo này. Ví dụ khác: `d19_084`, hai người đi bộ nhỏ (cao 21 và 25 px, rộng khoảng 8 px) cạnh xe buýt không được phát hiện.
  - Nhận nhầm: `d19_184`, model dự đoán `truck` (conf 0,54) trên xe buýt, đối tượng bị bỏ theo guideline. Giả thuyết: bộ train không có ví dụ nào dạy rằng xe buýt không thuộc lớp nào, và thân xe dài có nét giống xe tải. Tương tự ở `d19_084` có một box `truck` (conf 0,30, cao 159 px) bao xe buýt bên trái. Ở `d19_024`, model dự đoán cả `car` lẫn `truck` trên cùng một xe van chở hàng (nhãn `truck`), cho thấy ranh giới `car`/`truck` của dạng van còn chưa rõ.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Ảnh vòng 0 do seed chọn, trải đều theo đoạn ghi, gồm cả ảnh gần như không có vật (4 ảnh 0 box) và ảnh trùng cảnh (`d19_007`/`d19_047`). Ảnh model chọn ở vòng 1 nghiêng về cảnh có nhiều xe đỗ sát nhau, bị che hoặc thiếu sáng, với 3 đến 11 box ứng viên mỗi ảnh; ba ảnh `d19_051`, `d19_060`, `d19_228` cùng thuộc một giao lộ có xe tải tiện ích. Vòng 2 chọn nhiều ảnh có xe nhỏ ở xa hoặc ngược sáng. Đây là quan sát trên ba vòng, không có thí nghiệm đối chứng (ví dụ train với ảnh chọn ngẫu nhiên cùng số lượng), nên chưa đủ cơ sở so sánh active learning với chọn ngẫu nhiên.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Bộ test có 11 box `truck` và 13 box `pedestrian`, nên mỗi box đổi kết quả làm recall của lớp đó thay đổi khoảng 0,08 đến 0,09 và AP50 từng lớp dao động mạnh. Chênh lệch nhỏ giữa các vòng (ví dụ `truck` 0,477 → 0,482 giữa round0 và round1) không đủ cơ sở để kết luận. Mỗi vòng chỉ train một lần (seed 19), chưa đo độ biến thiên giữa các lần chạy. Nhãn test và nhãn train cùng quy ước, do cùng một nguồn gán, nên số đo có thể cao hơn so với khi dùng nhãn từ người khác. Mô hình dùng `yolo26n.pt`, chưa thử `yolo26s.pt`.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Dừng ở vòng 2 (50 ảnh train), là số vòng tối thiểu theo yêu cầu bài; vòng 3 là tuỳ chọn và không được thực hiện. Nếu có thêm hai giờ, các việc đề xuất theo thứ tự: (1) gán vòng 3 (15 ảnh đã chọn sẵn) và đo lại; (2) bổ sung ảnh có `truck` và `pedestrian` để cân bằng lớp, vì hai lớp này có kết quả thấp hơn; (3) thống nhất quy ước cho nhà xe RV và van chở hàng, rồi nhờ người khác gán lại một phần để đo độ đồng thuận; (4) chạy mỗi vòng thêm vài lần với seed khác để đo độ biến thiên; (5) so sánh với phương án chọn ảnh ngẫu nhiên cùng số lượng.
