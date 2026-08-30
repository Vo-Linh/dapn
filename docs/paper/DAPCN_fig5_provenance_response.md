# Fig. 5 — trả lời 3 vấn đề (provenance của GT boundary, độ dày biên, biên đường)

Tài liệu trả lời các câu hỏi từ buổi trao đổi với nhóm thầy Hùng.
Tất cả số liệu dưới đây **đo trên toàn bộ 4447 ảnh val OpenEarthMap**
(`tools/eval_road.py`), không phải chọn ảnh đẹp.

Hình mới: `work_dirs/qual2_fig5_provenance/` (script `tools/visualize_boundary_5model_zoom.py`).

---

## Vấn đề 1 — "GT boundary có phải lấy từ ảnh RGB không?"

**Không.** GT boundary là **bản đồ cạnh của nhãn** (label-polygon edge map),
hoàn toàn không đụng tới pixel RGB. Cụ thể, `compute_boundary_gt()`
(`mmseg/models/utils/dapcn_utils.py:101`) so sánh chỉ số lớp của mỗi pixel với
pixel bên phải và bên dưới:

```
diff_h = label[i, j] != label[i, j+1]
diff_v = label[i, j] != label[i+1, j]
boundary = (diff_h OR diff_v) * valid_mask
```

Input duy nhất là `seg_label` (ma trận chỉ số lớp 0–8). Không có gradient ảnh,
không Canny, không Sobel trên RGB.

### Cách hình mới chứng minh điều này

Layout đổi từ 2×5 → **2×6**, chèn cột **GT Label** vào giữa Image và GT Boundary:

| | col 0 | col 1 | col 2 | col 3 | col 4 | col 5 |
|---|---|---|---|---|---|---|
| **Boundary** | Image (RGB) | **GT Label** | GT Boundary = ∂(Label) | Baseline | +DAPCN | Boundary agreement |
| **Segmentation** | Image (RGB) | **GT Label** | **GT Boundary ⊕ Label** | Baseline | +DAPCN | Outperformance |

Ba thứ trả lời câu hỏi, theo thứ tự sức thuyết phục tăng dần:

1. **Cột Label nằm ngay cạnh GT Boundary**, tiêu đề cột GT Boundary in đỏ:
   *"← label-edge extraction — GT Boundary = ∂(Label), NOT from the RGB"*.
2. **Panel `GT Boundary ⊕ Label`** (row 2, col 2) — biên trắng vẽ đè lên bản đồ
   nhãn. Đây là bằng chứng mạnh nhất: **mọi đường trắng đều bám đúng cạnh một
   polygon nhãn, và không đường nào bám theo bóng đổ / kết cấu trong ảnh RGB.**
   Một mũi tên có thể bị reviewer bỏ qua, sự trùng khớp pixel-perfect thì không.
3. Vẫn **giữ ảnh RGB** ở cột 0. Bỏ RGB đi là né câu hỏi chứ không trả lời nó,
   và reviewer cần RGB để đánh giá độ khó của cảnh.

> Về đề xuất "thay ảnh RGB bằng ảnh Label": không nên. Câu trả lời đúng là
> **thêm** Label, không phải **bỏ** RGB.

Về chuyện "ảnh label đen thui": ảnh nhãn gốc lưu chỉ số lớp 0–8 nên trông gần
như đen khi mở bằng image viewer. Hình đã tô màu qua bảng màu 9 lớp
(`get_palette()`), nên panel Label hiện lên đầy đủ màu.

---

## Vấn đề 2 — "Biên của DAPCN dày hơn baseline, so sánh không công bằng"

**Đây từng là bug thật trong script, đã sửa.** Nhận xét của thầy là chính xác
với hình cũ.

| | Hình cũ (sai) | Hình mới (đã sửa) |
|---|---|---|
| GT boundary | label-edge, 1 px | label-edge, 1 px |
| Biên dự đoán | **Sobel trên logits** → dải dày nhiều px | label-edge trên argmax, 1 px |
| So sánh | Không công bằng | Cùng một toán tử, cùng loại input |

Hai bên đo bằng hai cách khác nhau nên biên dự đoán bị dày giả tạo, và thống kê
boundary agreement bị thổi phồng: trên `aachen_1` nó ra
`+DAPCN-only 70.1% | base-only 0.3%`. Sau khi sửa, vẫn trên `aachen_1`:
`19.5% | 8.3%` (`--bd-dilate 0`). Các con số này là **theo từng ảnh**, không
phải toàn tập — số toàn val là boundary F1 ở §Vấn đề 3.

### Kiểm chứng độ dày (mean horizontal run-length, px, `--bd-dilate 0`)

| Ảnh | GT | baseline | +DAPCN |
|---|---|---|---|
| aachen_1 | 2.95 | 3.93 | 3.86 |
| aachen_10 | 3.81 | 4.27 | 4.42 |
| aachen_11 | 2.77 | 3.46 | 3.48 |
| aachen_13 | 3.78 | 4.36 | 4.60 |
| aachen_15 | 2.88 | 3.50 | 3.60 |
| aachen_16 | 3.09 | 3.94 | 4.04 |
| aachen_21 | 2.95 | 3.89 | 3.87 |
| aachen_24 | 3.84 | 4.17 | 4.24 |

**Chênh lệch baseline vs +DAPCN < 0.2 px** — độ dày đã bằng nhau. Phần chênh
còn lại là do DAPCN phân mảnh vùng mịn hơn (nhiều cạnh hơn), không phải nét dày
hơn: trên toàn val, tổng pixel biên là baseline 96.73M, +DAPCN 99.72M, GT 86.91M
— tức DAPCN chỉ nhiều hơn baseline 3.1%, và **precision của DAPCN vẫn cao hơn**
(87.14% vs 85.69%), nghĩa là các cạnh thêm ra chủ yếu là cạnh đúng, không phải nhiễu.

Về chuyện "GT quá mảnh": có `--bd-dilate` để làm dày biên cho dễ nhìn khi in,
**áp dụng giống hệt nhau cho cả GT, baseline và +DAPCN** nên không tạo lợi thế
cho model nào. Nhưng **mặc định để 0** và Fig.5 render ở 0: giãn 1 px sẽ bịt mất
khe đen của mọi con đường hẹp dưới 5 px (xem §Vấn đề 3b) — cái giá đó lớn hơn
lợi ích dễ nhìn. Muốn đường mảnh dễ thấy thì **zoom**, đừng làm dày.

---

## Vấn đề 3 — "Biên con đường mảnh, hai vệt song song: baseline thể hiện được, DAPCN thì không"

**Ngược lại.** Nhận xét này đúng với hình cũ (dải Sobel dày đã bôi nhòe hai mép
đường thành một khối), nhưng sai với hình đã sửa. Đo trên toàn bộ val:

### Per-class IoU (%) — 4447 ảnh val, 9 lớp, inference 512×512

| Lớp | baseline | +DAPCN | Δ |
|---|---|---|---|
| unknown | 84.54 | 95.05 | +10.51 |
| bareland | 32.99 | 43.46 | +10.47 |
| rangeland | 57.54 | 58.69 | +1.15 |
| developed | 54.02 | 55.94 | +1.92 |
| **road** | **63.42** | **64.90** | **+1.48** |
| tree | 70.39 | 71.71 | +1.32 |
| water | 77.07 | 84.06 | +6.99 |
| agri | 77.51 | 79.61 | +2.10 |
| building | 78.53 | 79.78 | +1.25 |
| **mIoU** | **66.22** | **70.35** | **+4.13** |

### Boundary F1 (dung sai 2 px)

| | Precision | Recall | F1 |
|---|---|---|---|
| baseline | 85.69 | 85.98 | 85.84 |
| +DAPCN | **87.14** | **88.42** | **87.78** |

### Nhưng IoU tổng KHÔNG đủ để trả lời

Nhận định của anh nói về **tính liên tục của ribbon**, mà road IoU không đo được
điều đó: một model hoàn toàn có thể phủ **nhiều** pixel biên đường hơn nhưng lại
**bẻ chúng thành các đoạn ngắn hơn**. Nên phải đo riêng — `tools/eval_road_ribbon.py`,
chỉ xét **biên giáp lớp road**, trên **bản đồ biên 1 px thô** (`--bd-dilate 0`;
nếu giãn 1 px thì chính thao tác giãn sẽ vá các khe 1–2 px và tự tạo ra kết quả
mình đang muốn kiểm tra):

| | P | R | F1 | **đoạn liền dài nhất** | **số mảnh vỡ /100px** |
|---|---|---|---|---|---|
| baseline | 90.75 | 89.99 | 90.37 | 63.88% | 0.404 |
| **+DAPCN** | **91.42** | **91.83** | **91.62** | **69.92%** | **0.349** |

- *đoạn liền dài nhất*: với mỗi thành phần liên thông của biên đường GT, đoạn
  được phủ liên tục dài nhất chiếm bao nhiêu % chiều dài. 100% = một nét liền
  không đứt. **DAPCN cao hơn 6.04 điểm.**
- *số mảnh vỡ*: số đoạn đứt trên mỗi 100 px biên GT. **DAPCN thấp hơn 13.6%.**

**Cả độ phủ lẫn tính liên tục đều nghiêng về +DAPCN.** Nếu nhận định đúng thì
baseline phải có `đoạn liền dài nhất` cao hơn và `số mảnh vỡ` thấp hơn — đo ra
ngược lại.

### Cơ chế: ai nuốt mất dải phân cách?

Hai nét song song của con đường chỉ tồn tại khi model **giữ được dải phân cách /
vỉa hè** (lớp `developed`) nằm giữa. Nếu model nuốt dải đó thành `road` thì hai
nét gộp làm một — đó mới là nguyên nhân thật, nằm ở **segmentation**, không phải
ở khâu trích biên.

| | GT developed → đoán road | GT road → đoán developed |
|---|---|---|
| baseline | **6,812,908** px | 6,710,517 px |
| +DAPCN | **5,816,302** px | 6,739,308 px |

**Baseline nuốt nhiều hơn ~1.0 triệu pixel `developed` vào `road` (−14.6% ở
DAPCN)** — tức chính baseline mới là bên có xu hướng làm mất dải phân cách và
gộp hai nét thành một.

### Xem tận mắt

Ở 512×512 thì hai nét biên chỉ rộng 1 px nên in ra là biến mất — đó là lý do ấn
tượng "DAPCN mất ribbon" tồn tại được. `tools/zoom_road_crop.py` cắt vùng có
**mật độ biên-giáp-đường cao nhất** rồi phóng to 4× bằng NEAREST:
`~/Downloads/dapcn_fig5/roadzoom/`.

- `houston_31_roadzoom.png` — lưới đường giữa các khối `developed`: GT là các
  cặp nét song song; DAPCN bám sát hơn, baseline vặn vẹo và dính cục nhiều hơn.
- `chicago_26_roadzoom.png` — đúng ca anh mô tả (các làn road/developed song
  song xen kẽ). Ở crop này hai bên **xấp xỉ nhau**, không bên nào rõ ràng hơn.

Nói thẳng: **từng crop riêng lẻ thì thắng thua qua lại**, có crop nhìn baseline
mượt hơn. Kết luận chỉ dựa trên số đo toàn bộ 4447 ảnh val, nơi cả 4 chỉ số
(P, R, đoạn liền, số mảnh vỡ) đều nghiêng về DAPCN. **Không nên lập luận bằng
một ảnh chọn tay theo cả hai hướng.**

Lưu ý tiêu chí cắt crop: chọn theo **mật độ biên giáp đường**, không phải diện
tích đường. Chọn theo diện tích sẽ rơi vào giữa lòng đường — nơi không có biên
nào cả (thấy rõ ở `vegas_17`, crop 93% road nhưng gần như trống trơn).

---

## Vấn đề 3b — làm sao hiển thị đường hẹp thành **trắng │ đen │ trắng**

Đây mới đúng là câu hỏi: con đường hẹp thì hai nét biên hai bên (trắng) và phần
lòng đường ở giữa (đen) phải nhìn thấy được. Đây là **vấn đề render**, không phải
vấn đề model.

### Thủ phạm chính là `--bd-dilate 1` — chính tham số tôi thêm vào lần trước

Đo trên 400 ảnh val, tỉ lệ pixel lòng đường **giữ được màu đen** (không bị đánh
dấu là biên), chia theo bề rộng con đường:

**`--bd-dilate 1` (cấu hình cũ — đã bỏ)**

| bề rộng (px) | 0–3 | 3–5 | 5–8 | 8–12 | >12 |
|---|---|---|---|---|---|
| GT | **0.0** | **0.0** | 100 | 100 | 100 |
| baseline | **0.0** | **0.0** | 100 | 100 | 100 |
| +DAPCN | **0.0** | **0.0** | 100 | 100 | 100 |

**`--bd-dilate 0` (mặc định hiện tại — Fig.5 đã render lại ở chế độ này)**

| bề rộng (px) | 0–3 | 3–5 | 5–8 | 8–12 | >12 |
|---|---|---|---|---|---|
| GT | 27.3 | **100** | 100 | 100 | 100 |
| baseline | **13.7** | **100** | 100 | 100 | 100 |
| +DAPCN | **13.7** | **100** | 100 | 100 | 100 |

Ba kết luận:

1. **Giãn 1 px xoá sạch khe đen của mọi con đường hẹp dưới 5 px — kể cả GT
   (0.0%).** Nên **không hình nào hiện tại có thể cho ra cảnh "GT có khe, DAPCN
   không"**. Cảnh đó chỉ tồn tại ở hình cũ, nơi GT là nét 1 px còn model là dải
   Sobel dày — vẫn đúng cái bug đã sửa.
2. Ở `--bd-dilate 0`, **đường rộng ≥3 px thì cả GT, baseline và +DAPCN đều giữ
   100% khe đen.** Không cần làm gì thêm.
3. Ở dải <3 px, **baseline và +DAPCN bằng nhau đúng bằng nhau: 13.7% = 13.7%.**
   Không có khiếm khuyết nào riêng của DAPCN. (Đừng trích cặp `GT 27.3` vs
   `model 13.7` như một phép so sánh sạch — hàng GT tính bề rộng trên vùng road
   của GT, hàng model tính trên vùng road **model dự đoán**, nên mẫu số khác
   nhau. Con số đáng nói là 13.7 = 13.7.)

### Giới hạn vật lý, không render được

Đường **dưới 3 px thì về mặt cấu trúc không thể có khe**: theo định nghĩa của
`compute_boundary_gt`, một con đường rộng 2 px gồm đúng hai pixel biên nằm sát
nhau — **không còn pixel lòng đường nào để tô đen**. Không cách render nào tạo
ra được. Ở độ phân giải gốc 1000×1000 thì cùng con đường đó rộng gấp đôi, nên
tỉ lệ pixel đường rơi vào vùng "bất khả thi" này giảm còn khoảng một nửa
(29.6% → 15.2% pixel đường), nhưng không biến mất.

### Cách render đúng

```bash
# 1. Sinh panel với biên 1 px THÔ (bắt buộc — giãn là mất khe)
python tools/visualize_boundary_5model_zoom.py ... --bd-dilate 0 \
  --out-dir work_dirs/qual2_roadzoom --images houston_31 chicago_26

# 2. Zoom 10x vào crop 64 px có mật độ biên-giáp-đường cao nhất
python tools/zoom_road_crop.py --panels-dir work_dirs/qual2_roadzoom/panels \
  --ann-dir .../annotations/val --out-dir work_dirs/qual2_roadzoom/zoom64 \
  --crop 64 --zoom 10
```

Kết quả: `~/Downloads/dapcn_fig5/roadzoom64/`. Ở `chicago_26_roadzoom.png`
(đúng ca làn hẹp song song) **cả GT lẫn baseline lẫn +DAPCN đều hiện rõ
trắng │ đen │ trắng.**

> **Mặc định `--bd-dilate` đã đổi thành 0 và Fig.5 đã render lại toàn bộ ở chế
> độ này**, nên chỉ còn một cấu hình duy nhất cho mọi hình. Tiêu đề hình tự đổi
> thành *"raw 1-px label edges, no dilation"*.
>
> Hệ quả cần biết: các con số trên hình được tính lại ở ngưỡng khớp chặt hơn nên
> **khác bản dilate 1**. Ví dụ `chicago_26`: `+DAPCN-only 13.8% | base-only
> 12.5%` và `fix 5.4% (644 regions) | break 5.0%`. Trích số nào thì lấy từ hình
> hiện tại, đừng lấy từ bản cũ.

### Về việc chọn ảnh

`aachen_1` có 73.63% agriculture và chỉ **0.39% road** — về mặt cấu trúc nó
không thể dùng để lập luận về biên đường. Đã thêm tham số `--images` và chọn
tile theo tỉ lệ pixel road đo được:

| Tile | % pixel road |
|---|---|
| austin_6 | 40.38 |
| austin_39 | 39.38 |
| vegas_17 | 38.92 |
| houston_29 | 38.06 |
| chicago_26 | 37.37 |

Khuyến nghị dùng **houston_29** cho luận điểm về đường (xa lộ + đường nhánh, GT
ribbon rất rõ). **Ghi trong caption rằng tile được chọn theo tỉ lệ pixel road**,
không phải chọn ảnh cho đẹp.

---

## Lệnh chạy lại

```bash
ssh aws_temp
cd /home/ubuntu/SatelliteImageSegSupevised && source .venv/bin/activate

# Hình Fig. 5  (--bd-dilate mặc định = 0, biên 1 px thô)
python tools/visualize_boundary_5model_zoom.py \
  --img-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/images/val \
  --ann-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val \
  --out-dir work_dirs/qual2_fig5_provenance \
  --images houston_29 austin_6 vegas_17 chicago_26 houston_31 aachen_1 aachen_13

# Số liệu per-class IoU + boundary F1 toàn val
python tools/eval_road.py

# Kiểm tra riêng ribbon con đường (độ phủ + tính liên tục + cơ chế)
python tools/eval_road_ribbon.py

# Ảnh zoom để xem tận mắt — panel phải sinh ở --bd-dilate 0
python tools/visualize_boundary_5model_zoom.py ... --bd-dilate 0 \
  --out-dir work_dirs/qual2_roadzoom --images houston_31 chicago_26 austin_6
python tools/zoom_road_crop.py \
  --panels-dir work_dirs/qual2_roadzoom/panels \
  --ann-dir /home/ubuntu/data/OpenEarthMap/OpenEarthMap_flat/annotations/val \
  --out-dir work_dirs/qual2_roadzoom/zoom
```

Mỗi ảnh còn được xuất thành từng panel riêng trong `panels/<stem>/` (11 file),
tiện ghép layout tuỳ ý trong LaTeX.

---

## Hai điểm cần xử lý trước khi đưa vào paper

1. **Bảng màu không thống nhất.** `get_palette()` trong script
   (`[0,0,0], [255,255,255], [0,0,255], …`) **khác** `OpenEarthMapDataset.PALETTE`
   trong `mmseg/datasets/openearthmap.py` (`[0,0,0], [128,0,0], [0,128,0], …`),
   và cả hai đều không phải bảng màu chính thức của OEM. Khi cột Label lên
   paper thì đây từ một điểm lệch nội bộ trở thành điểm lệch đã xuất bản → cần
   chọn **một** bảng màu và dùng thống nhất cho mọi hình.
2. **Tên lớp chưa xác thực từ repo.** Repo chỉ lưu `class_0..class_8`. Thứ tự
   tên (unknown, bareland, rangeland, developed, road, tree, water, agriculture,
   building) lấy theo chuẩn OpenEarthMap; mốc neo duy nhất trong repo là comment
   "Bareland (class_1)" ở `configs/unetformer/oem_woxbd_bareland_oversample3x.py`,
   và phân bố pixel val khớp với chuẩn đó. Nên đối chiếu lại với tài liệu OEM
   chính thức trước khi in legend tên lớp.

3. **Số liệu ở đây theo protocol nội bộ** (9 lớp *bao gồm* class 0 "unknown",
   inference toàn ảnh 512×512, tập **val** 4447 ảnh). Không so trực tiếp được
   với số OEM 8 lớp đã công bố — cần ghi rõ nếu trích dẫn cạnh nhau.

4. **Cần đối chiếu với bảng số trong bản thảo.** Số đo được ở đây khớp với
   `best_mIoU` trong training log:

   | | log `best_mIoU` | đo lại ở đây |
   |---|---|---|
   | baseline | 66.35 | 66.22 |
   | +DAPCN | 70.64 | 70.35 |

   (lệch 0.13 / 0.29 do log dùng test pipeline của config, còn script này resize
   toàn ảnh về 512×512 — chấp nhận được.)

   Nhưng `docs/section_4_7_quantitative_research_draft.md` (Table §4.7.2) ghi
   **58.42 → 64.13**. Delta thì gần nhau (+5.71 so với +4.13/+4.29) nhưng **giá
   trị tuyệt đối lệch ~8 điểm**. Bản thảo ghi là đo trên "OEM test, 2000 tiles"
   nên có thể do khác split; tuy nhiên §4.7 đã từng được đánh dấu là số **chưa
   được đo thật**. Phải xác định bảng nào là bảng chuẩn **trước khi** hình này
   và bảng đó cùng xuất hiện trong paper — nếu không sẽ có hai bộ số cho cùng
   một cặp checkpoint.
