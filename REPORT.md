# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), dùng chung cho baseline và cả ba vòng. Cấu hình train mặc định của notebook: 50 epoch, ảnh 640, `freeze=23`, seed 19.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh test, 108 box gồm 84 `car`, 11 `truck`, 13 `pedestrian`. Có 4 ảnh test không có vật nào đạt chiều cao tối thiểu 16 px (`d19_035`, `d19_068`, `d19_139`, `d19_267`). Mã băm test: `7c6b3818...dda8b`, đã commit trước khi train.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** dùng nguyên danh sách do `python tools/al.py init --seed 42` gợi ý, không đổi ảnh nào. Công cụ chọn trải đều theo các đoạn ghi: 20 ảnh nằm trong 7 trên 10 đoạn ghi (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh; R10 2 ảnh), hai ảnh cùng đoạn cách nhau từ 3 giây. Lý do giữ nguyên: vòng 0 là điểm xuất phát chưa có thông tin về model, nên chọn trải đều là cách ít thiên lệch nhất, và để so sánh công bằng với các ảnh model tự chọn ở vòng sau. Hệ quả: một số ảnh gần như không có vật nào đạt 16 px (`d19_039`, `d19_155`, `d19_195`, `d19_278` có 0 box), và `d19_007` với `d19_047` là gần như cùng một cảnh.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh):
  - Xe tải tiện ích có giá lồng sắt hoặc thùng dụng cụ gán `truck`: test `d19_070`, `d19_272`; round0 `d19_007`, `d19_047`; vòng 1 `d19_051`, `d19_060`, `d19_228`.
  - Pickup thùng thấp gán `car`, kể cả khi có giá nóc (box ôm cả giá nóc): test `d19_037`, `d19_220`; test `d19_084`, `d19_184`; vòng 1 `d19_051`, `d19_060`, `d19_129`, `d19_188`.
  - Van chở hàng thân kín gán `truck`: test `d19_024`, `d19_084`; vòng 2 `d19_008`. Van có nhiều cửa kính (minivan chở người) gán `car`.
  - Đầu kéo (semi): box chỉ ôm cabin, không gán thùng kéo: test `d19_168`.
  - Nhà xe RV gán `truck` (guideline không có mục này): test `d19_272`.
  - Xe bị che một phần vẫn gán nếu phần nhìn thấy cao từ 16 px (ví dụ xe sau hàng rào `d19_253`, xe sau xe khác `d19_007`, `d19_060`). Xe bị che còn dưới 16 px thì bỏ (ví dụ SUV trắng `d19_145`, xe sau bụi `d19_168`).
  - Ca sát ngưỡng 16 px: dùng đếm hàng pixel. Giữ khi từ 16 px trở lên (`d19_212`, `d19_253`), bỏ khi dưới 16 px (`d19_145`, `d19_266`, `d19_035`).
  - Người đứng sau cửa cốp mở, chỉ thấy đầu và vai, vẫn gán `pedestrian` (`d19_266`).
  - Xe buýt (`d19_084`, `d19_184`, vòng 2 `d19_093`), rơ-moóc (`d19_168`, `d19_220`), người đạp xe (`d19_253`), thùng rác (vòng 2 `d19_101`) và nắp capo xe ghi hình đều bị bỏ, theo guideline.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.654 | 0.837 | 0.759 | 0.796 | 0.910 | 0.334 | 0.717 |
| round0 | 20 | 0.683 | 0.872 | 0.759 | 0.812 | 0.931 | 0.477 | 0.642 |
| round1 | 35 | 0.714 | 0.861 | 0.806 | 0.833 | 0.943 | 0.482 | 0.717 |
| round2 | 50 | 0.755 | 0.889 | 0.815 | 0.850 | 0.960 | 0.547 | 0.758 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

Cả ba lớp đều có nhãn trong bộ test nên không có dấu `–`. Số bỏ sót và nhận nhầm ở conf 0,25: baseline 26 bỏ sót / 16 nhận nhầm, round2 20 bỏ sót / 11 nhận nhầm (trên 108 box nhãn).

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 63 / 0 / 1 / 9 / 5 | `d19_188` (0,915), `d19_271` (0,891), `d19_060` (0,887). Đây là cảnh có nhiều xe đỗ sát nhau, xe nằm trong bóng râm hoặc bị che một phần, và xe pickup/xe tiện ích nhìn từ phía sau. Giả thuyết: confidence của các box quanh 0,5 vì model COCO đã train 20 ảnh chưa thấy đủ các dạng xe đỗ chồng lên nhau và xe đặc biệt. |
| round2 | 15 / 15 | 32 / 8 / 1 / 5 / 2 | `d19_088` (0,718), `d19_012` (0,714), `d19_157` (0,665). Đây là cảnh có nhiều xe nhỏ ở xa (cao 17 đến 25 px), xe nằm trong bóng cây hoặc ngược sáng. Giả thuyết: xe nhỏ gần ngưỡng 16 px nên model chỉ nhận ra với độ tin cậy trung bình. |

Hai ảnh `d19_057` và `d19_061` ở vòng 2 được duyệt với 0 box, điểm bất định 0,5 vì model không thấy box nào. Ảnh gợi ý vòng 3 đã có sẵn (`selections/round3.txt`, ví dụ `d19_133` và `d19_202`) nhưng tôi không gán.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** mAP50 tăng từ 0,654 lên 0,755 (+0,101). AP50 theo lớp: `car` 0,910 → 0,960 (+0,050), `truck` 0,334 → 0,547 (+0,213), `pedestrian` 0,717 → 0,758 (+0,041). Precision tăng từ 0,837 lên 0,889 và recall từ 0,759 lên 0,815. Số bỏ sót giảm từ 26 xuống 20 và nhận nhầm giảm từ 16 xuống 11.
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao:** `truck` cải thiện nhiều nhất (+0,213). Baseline COCO gọi nhiều xe thường là `truck` (9 nhận nhầm ở baseline) và chưa quen xe tải tiện ích, nên train trên nhãn của bài (17 box `truck` qua ba vòng) sửa được phần lớn. Tuy vậy `truck` vẫn là lớp yếu nhất theo AP50 (0,547, recall 0,45): bộ train quá ít xe tải và có nhiều dạng khác nhau. `pedestrian` có recall thấp nhất (0,38, bỏ sót 8 trên 13 người): người cao 16 đến 30 px, rộng khoảng 7 đến 10 px nên model khó thấy. Lưu ý `pedestrian` giảm ở round0 (0,717 → 0,642) vì lúc đó chỉ có 6 box người, rồi phục hồi ở vòng 1 và 2 nhờ thêm 6 box người nữa.
- **Lỗi theo ID ảnh:**
  - Bỏ sót: `d19_272`, ba nhà xe RV/xe thùng (nhãn `truck`) không được nhận ra. Giả thuyết: đây là quy ước riêng của tôi, không có RV nào trong ảnh train (vòng 0 đến 2 chỉ có 17 box `truck`, đa phần xe tải tiện ích và xe thùng), nên model không có cơ sở nhận ra chúng là `truck`. Ca khác: `d19_084`, hai người đi bộ nhỏ (cao 21 và 25 px, rộng khoảng 8 px) cạnh xe buýt, model bỏ sót.
  - Nhận nhầm: `d19_184`, model dự đoán `truck` (conf 0,54) trên xe buýt mà tôi loại theo guideline. Giả thuyết: model chưa học rằng xe buýt không thuộc lớp nào, và hình dạng thân dài giống xe tải. Tương tự `d19_084` có box `truck` conf 0,30 cao 159 px trùm xe buýt bên trái. Ở `d19_024`, model đưa ra cả `car` lẫn `truck` trên cùng một xe van chở hàng (nhãn `truck`), cho thấy biên giới `car`/`truck` của van vẫn mờ.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** ảnh vòng 0 do seed chọn trải đều theo đoạn ghi nên có cả ảnh rỗng (4 ảnh 0 box) và ảnh trùng cảnh (`d19_007`/`d19_047`). Ảnh model chọn ở vòng 1 thiên về cảnh đông xe đỗ sát nhau, bị che và tối, với 3 đến 11 box ứng viên mỗi ảnh. Model cũng chọn lặp lại cùng một cảnh giao lộ có xe tải tiện ích (`d19_051`, `d19_060`, `d19_228`), vì cảnh này khó. Vòng 2 chọn nhiều ảnh xe nhỏ ở xa và ngược sáng. Chênh lệch này chỉ là quan sát trên ba vòng, không có thí nghiệm đối chứng (ví dụ train với ảnh chọn ngẫu nhiên cùng số lượng) nên chưa kết luận được active learning tốt hơn chọn ngẫu nhiên.

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Chỉ có 11 box `truck` và 13 box `pedestrian`, nên mỗi box đổi kết quả một lần sẽ làm recall của lớp đó thay đổi khoảng 0,08 đến 0,09, và AP50 từng lớp dao động mạnh. Chênh lệch nhỏ giữa các vòng (ví dụ `truck` 0,477 → 0,482 giữa round0 và round1) không đủ để kết luận. Chỉ có một lần train mỗi vòng (seed 19), chưa đo độ lệch giữa các lần chạy. Ba đoạn ghi trong test và cùng một người gán cho test và train nên nhãn có cùng quy ước, có thể làm số đo cao hơn so với nhãn do người khác gán. Mô hình dùng `yolo26n.pt`, chưa thử `yolo26s.pt`.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở vòng 2 (50 ảnh train), là số vòng tối thiểu của bài, và không làm vòng 3 tuỳ chọn. Với hai giờ nữa tôi sẽ: (1) gán vòng 3 (15 ảnh đã chọn sẵn) và đo lại; (2) thêm ảnh có `truck` và `pedestrian` để cân bằng lớp, vì hai lớp này còn yếu; (3) thống nhất quy ước nhà xe RV và van chở hàng, rồi nhờ người khác gán lại một phần để đo độ đồng thuận; (4) chạy mỗi vòng thêm vài lần với seed khác để biết độ dao động; (5) thử so sánh với việc chọn ảnh ngẫu nhiên cùng số lượng.
