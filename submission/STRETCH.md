# Phần mở rộng (Stretch) · Lab Day 28 (`t4d28`) — Đinh Quốc Việt, MSHV 2A202603885

Mã đặt tại `stretch/` (chạy từ thư mục gốc lab, dùng đúng môi trường `.venv`):

```bash
.venv/Scripts/python stretch/cluster_bootstrap.py   # ST1
.venv/Scripts/python stretch/cem_hunter.py          # ST2
```

## ST1 (+5) · Scene-Cluster Bootstrap so với bootstrap theo lượt — `stretch/cluster_bootstrap.py`

**Thiết kế:** chạy lại 60 kịch bản ghép cặp trên trình mô phỏng, nhóm sẵn 15 cụm cảnh (`cluster_id`, mỗi cụm 4 lượt tương quan sinh từ cùng một đoạn phố), so sánh độ rộng khoảng tin cậy 95 % của ba phương pháp: (1) Wilson lý thuyết (giả định 60 lượt độc lập), (2) episode bootstrap (resample từng lượt — vẫn giả định độc lập), (3) scene-cluster bootstrap (resample có hoàn lại theo CẢ CỤM, tái dùng `scene_cluster_bootstrap_ci` của CP4, `n_boot=2000`, `seed=0`).

**Kết quả đo trên dữ liệu MSHV `2A202603885`:**

| Cấu hình | Thành công | Wilson 95 % | Episode bootstrap 95 % | Scene-cluster bootstrap 95 % |
|---|---|---|---|---|
| `v2_patched` (PercMLP_plus + det-v2 đã vá) | 59/60 = 0,9833 | [0,9114; 0,9971] rộng 0,0856 | [0,9500; 1,0000] rộng 0,0500 | [0,9500; 1,0000] rộng 0,0500 |
| `v1` (SafeRule + det-v1, bản đang chạy) | 51/60 = 0,8500 | [0,7389; 0,9190] rộng 0,1802 | [0,7500; 0,9333] rộng 0,1833 | **[0,7333; 0,9500] rộng 0,2167** |

**Đọc kết quả (trung thực theo số đo):** trên cấu hình `v1` — nơi thất bại KHÔNG ngẫu nhiên mà dồn vào các cụm lượt gắn với lát cắt `night_rain` bị det-v1 bỏ sót — khoảng theo cụm cảnh rộng hơn khoảng theo lượt **1,18 lần** (0,2167 so với 0,1833). Đây chính là hiện tượng ST1 muốn chứng minh: các lượt trong cùng một cụm tương quan với nhau, giả định độc lập làm phương sai bị underestimate và khoảng tin cậy hẹp giả tạo; khi báo cáo trên Phiếu phát hành, khoảng theo cụm phản ánh đúng rủi ro "cả cụm cảnh cùng trượt". Trên cấu hình `v2_patched` đã vá, hai khoảng trùng nhau (0,0500) vì thành công gần bão hoà — chỉ 1 lượt lỗi trên 60, các cụm gần như tất định nên resample theo cụm không thêm phương sai; khoảng Wilson rộng hơn cả hai vì công thức bảo thủ ở biên p → 1. Kết luận an toàn khi phát hành phải lấy **cận dưới thấp nhất trong các phương pháp** (trường hợp này là Wilson [0,9114; 0,9971] cho v2_patched) — vừa bảo thủ vừa rẻ tính.

## ST2 (+5) · Săn biên va chạm hiếm bằng Cross-Entropy Method — `stretch/cem_hunter.py`

**Thiết kế:** CEM với phân phối Gaussian đầy đủ (mean/std theo từng trục), không gian `(v_init ∈ [1,4; 2,0] m/s, gap_cut ∈ [1,2; 3,4] m, extra_delay_s ∈ [0,0; 0,8] s)` — dải trễ được mở rộng lên 0,4–0,8 s như gợi ý của đề, vì ở dải ≤ 0,2 s trễ gần như vô hại trên hành lang này. Hàm nguy hiểm: va chạm = 1,0; không va chạm nhưng `min_ttc < 0,4 s` được điểm tỷ lệ `(0,4 − ttc)/0,4` (cho CEM gradient để bò về phía biên). Ngân sách **120 lượt** gọi `run_episode`; đợt đầu 36 mẫu, sau đó 28 mẫu/lượt, elite 8 mẫu, std sàn 0,03–0,05 chống sụp phương sai. Đối chứng: Monte Carlo ngẫu nhiên đều trong cùng không gian, cùng ngân sách 120, cùng seed.

**Kết quả đo (`PercMLP_plus`, 120 lượt mỗi phương pháp):**

| Phương pháp | Ca xấu nhất tìm được | Va chạm phát hiện |
|---|---|---|
| CEM | `v_init=1,63 m/s · gap_cut=1,65 m · trễ thêm=0,67 s` → danger 1,000 | **55/120 lượt** |
| Monte Carlo đều | `v_init=1,54 m/s · gap_cut=1,86 m · trễ thêm=0,70 s` → danger 1,000 | 20/120 lượt |

**Đọc kết quả (trung thực theo số đo):** cả hai phương pháp đều tìm được ca va chạm thực sự của `PercMLP_plus` — nhưng chỉ khi trễ thêm nằm ở dải 0,5–0,8 s; trong dải trễ 0–0,2 s (dải ngưỡng R6 của lab) không tìm được ca nào, xác nhận lại kết luận CP5 rằng 200 ms nằm trong biên an toàn của planner và đường cong R6 phẳng là thật chứ không phải do ngân sách đo ít. CEM hiệu quả hơn rõ rệt về **mật độ phát hiện lỗi**: 55 ca va chạm trên 120 lượt so với 20/120 của lấy mẫu đều (≈ 2,75 lần) — CEM hội tụ nhanh về vùng nguy hiểm `gap_cut ≈ 1,6–1,9 m` (vùng gap sát mà 90 đoạn log tự nhiên bỏ trống, khớp kết luận CP3 về độ bao phủ 45 %), trong khi lấy mẫu đều "cháy" ngân sách vào vùng an toàn rộng lớn. Trên planner đã bù vòng kín như `PercMLP_plus`, vùng thất bại không quá hẹp nên MC đều vẫn dò được; hiệu quả CEM sẽ thể hiện đậm hơn nữa khi vùng thất bại nhỏ và hiếm.
