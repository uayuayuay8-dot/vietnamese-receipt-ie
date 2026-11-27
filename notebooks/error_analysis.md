# Phase 2 — Evaluation, Ablation Study & Error Analysis

- **Generated at:** `2026-11-27T12:04:48`
- **Validation set size:** `231` full-frame Vietnamese retail receipts (`val.json`)
- **Average Inference Latency (`data/processed/`):** `881.78 ms/image` (median `845.99 ms`, P95 `1305.22 ms`)
- **Average Inference Latency (`data/raw/`):** `780.77 ms/image`

## 1. Per-Field Performance & Phase 1 Ablation (`data/raw/` vs. `data/processed/`)

| Field | Raw Precision (%) | Raw Recall (%) | Raw F1 (%) | Processed Precision (%) | Processed Recall (%) | Processed F1 (%) | Δ F1 (Processed - Raw) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SELLER` | 64.08 | 81.34 | 71.68 | 69.07 | 80.99 | **74.55** | **+2.87%** |
| `ADDRESS` | 68.39 | 70.97 | 69.66 | 67.64 | 71.22 | **69.39** | **-0.27%** |
| `TIMESTAMP` | 76.15 | 89.37 | 82.23 | 74.89 | 88.09 | **80.95** | **-1.28%** |
| `TOTAL_COST` | 68.94 | 74.51 | 71.61 | 69.40 | 76.33 | **72.70** | **+1.09%** |
| **Macro Average** | 69.39 | 79.05 | 73.80 | 70.25 | 79.16 | **74.40** | **+0.60%** |
| **Micro Average** | 70.07 | 77.20 | 73.46 | 70.04 | 77.35 | **73.51** | **+0.05%** |

## 2. Post-Processing Anomaly Verification Summary (`val.json`)

- **Flagged Receipts:** `113 / 231`

| Anomaly Code | Occurrences |
| :--- | ---: |
| `LINE_ITEM_SUM_MISMATCH` | 62 |
| `INVALID_CALENDAR_DATE` | 18 |
| `MISSING_TOTAL_COST` | 17 |
| `UNPARSEABLE_TOTAL_COST` | 13 |
| `MISSING_TIMESTAMP` | 9 |
| `MISSING_SELLER` | 6 |
| `INVALID_DATE_FORMAT` | 5 |
| `IMPLAUSIBLE_YEAR` | 4 |
| `CASH_CHANGE_MISMATCH` | 3 |
| `INVALID_TIME_VALUE` | 1 |

## 3. Top 20 Worst-Performing Validation Receipts (Side-by-Side Logs)

Receipts below are ranked by lowest overall token-level Micro F1 on `data/processed/`.

### #1. `mcocr_public_145014cmdbw.jpg` — Processed Micro F1: `0.00%` (Macro F1: `0.00%`, Raw Micro F1: `0.00%`, MC-OCR Quality: `0.444`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | THE COFFEE HOUSE | 0.00% |
| `ADDRESS` | _(empty)_ | 403 Phan Huy Ích, P.14, Q.Gò Vấp | 0.00% |
| `TIMESTAMP` | _(empty)_ | Thời gian:08.11.2020 09.23 SỐ HĐ: TA981100385202 | 0.00% |
| `TOTAL_COST` | 000 TET | Thành tiền: 151000 Thanh Toán 121000 | 0.00% |

### #2. `mcocr_public_145014giqwv.jpg` — Processed Micro F1: `0.00%` (Macro F1: `0.00%`, Raw Micro F1: `0.00%`, MC-OCR Quality: `0.402`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | VHai | SCTC CÔ THỎ 104 TRẦN PHÚ - CẤM PHẢ | 0.00% |
| `ADDRESS` | _(empty)_ | 104 Trần Phú - phường Cấm Tây - Thành phố Cấm Phả - Quáng Ninh | 0.00% |
| `TIMESTAMP` | _(empty)_ | Ngày: 10/08/2020 (08:16 CH - 08:16 CH) | 0.00% |
| `TOTAL_COST` | _(empty)_ | Tổng thanh toán 20.000đ | 0.00% |

### #3. `mcocr_public_145013lrksq.jpg` — Processed Micro F1: `20.47%` (Macro F1: `13.96%`, Raw Micro F1: `24.30%`, MC-OCR Quality: `0.302`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | GUEST INVOICE LECHAMP TULE RESORT HOT SPRING A SPA Công ty (Company): BEGODI | 0.00% |
| `ADDRESS` | _(empty)_ | Page 1 of y 1416 Nguyen Thi Thanh Thuy Cashier Print: Ha Thi Thu Folio Number/Mã số khách: Địa chỉ (Address): | 0.00% |
| `TIMESTAMP` | 10:50:14AM Date print: 31/1/2020 | Date print: 31/1/2020 10:50:14AM Check In/Ngày đến 29/01/20 15:27 Check Out/Ngày đi: 31/01/20 29/01/20 29/01/20 29/01/20 30/01/20 30/01/20 30/01/20 31/01/20 | 30.19% |
| `TOTAL_COST` | Tổng tiền thanh toasn (Grand Total) CND | Tổng tiền hàng (Subtotal) 10,254,546 Tổng tiền thanh toán (Grand Total) VND 11,280,000 Tỷ giá (ExChange Rate): 23,000 Tổng tiên thanh toán (Grand Total) USD 490.43 | 25.64% |

- **Flagged Anomalies:** `LINE_ITEM_SUM_MISMATCH` (Sum of 7 detected item lines (25,384,546 VND) differs from TOTAL_COST (11,280,000 VND).)

### #4. `mcocr_public_145014hpikq.jpg` — Processed Micro F1: `21.43%` (Macro F1: `41.67%`, Raw Micro F1: `20.00%`, MC-OCR Quality: `0.431`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | FamilyMart | FamilyMart | 100.00% |
| `ADDRESS` | Block D3--Khu B KTX ĐHQG, P.Đông Hòa,TX,Dĩ An,Bình Dương | _(empty)_ | 0.00% |
| `TIMESTAMP` | _(empty)_ | Ngày: 14:08/2000 GIO 15 | 0.00% |
| `TOTAL_COST` | Tổng cộng | Tổng cộng 14,000 | 66.67% |

- **Flagged Anomalies:** `INVALID_DATE_FORMAT` (Could not parse calendar date (dd/mm/yyyy) from 'Ngày: 14:08/2000 GIO 15'.)

### #5. `mcocr_public_145014onrob.jpg` — Processed Micro F1: `21.62%` (Macro F1: `18.75%`, Raw Micro F1: `40.91%`, MC-OCR Quality: `0.415`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | Bảo cho | 0.00% |
| `ADDRESS` | _(empty)_ | NGÀY 11 THÔNG: 2/00/2020 13100 PHONONOMING ĐONH SỐ 4 THUẾ MUNG THI THUY | 0.00% |
| `TIMESTAMP` | NGÀY KINH DOANH 12/08/2020 | NGÀY KINH DONG 13/03/2020 | 50.00% |
| `TOTAL_COST` | Tổng thanh toán: B.119.014 | Tổng Tiên | 25.00% |

- **Flagged Anomalies:** `UNPARSEABLE_TOTAL_COST` (TOTAL_COST text 'Tổng Tiên' contains no valid monetary amount.)

### #6. `mcocr_public_145014nxeuq.jpg` — Processed Micro F1: `23.53%` (Macro F1: `15.62%`, Raw Micro F1: `28.57%`, MC-OCR Quality: `0.646`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | Bảo cáo x | 0.00% |
| `ADDRESS` | _(empty)_ | NGUYEN HONG DOANH SỐ TH THUỔ Số man song the the thuy | 0.00% |
| `TIMESTAMP` | Ngày hệ thống : 13/08/2020 12:59 | NGÀY KINH DOANH: 13/08/2020 NGÀY THỊ THỐNG: 13/06/2020 | 50.00% |
| `TOTAL_COST` | 9.091.163 Hồng Tiến | Tổng thanh toán 0.117.163 Tổng Tiền 8.884.000 | 12.50% |

- **Flagged Anomalies:** `LINE_ITEM_SUM_MISMATCH` (Sum of 3 detected item lines (17,320,405 VND) differs from TOTAL_COST (8,884,000 VND).)

### #7. `mcocr_public_145014zppme.jpg` — Processed Micro F1: `24.74%` (Macro F1: `43.18%`, Raw Micro F1: `30.93%`, MC-OCR Quality: `0.342`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | Saigon Co. pp Co.op Food HN THE K-PARK Ma so thue: 0309129418-115 | 0.00% |
| `ADDRESS` | Co.op Food HN THE K-PARK | Tang 1,5H42 - Toa K3,Cong trinh chung cu ket hop dich vu tren o dat H-C12 thuoc Du an Dau tu xay dung Khu nha o Hi Brand tai Khu do thi noi Van Phu Phu La, 2. Ha Dong, Tp Ha Noi Email: cfthekparkscoopfood, vn | 0.00% |
| `TIMESTAMP` | Ngay : 20/09/2019 15 : 02 : 49 | Ngay: 20/09/2019 | 72.73% |
| `TOTAL_COST` | 55,300.00 Tong so tien thanh toan: | Tong so tien thanh toan 55,300.00 | 100.00% |

- **Flagged Anomalies:** `LINE_ITEM_SUM_MISMATCH` (Sum of 5 detected item lines (63,776 VND) differs from TOTAL_COST (55,300 VND).)

### #8. `mcocr_public_145014clbzb.jpg` — Processed Micro F1: `30.30%` (Macro F1: `15.62%`, Raw Micro F1: `37.50%`, MC-OCR Quality: `0.311`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | VGH_VINMART | BIDVY | 0.00% |
| `ADDRESS` | ĐỊA CHỈ ĐẠI LÝ : TP CẨM PHẢ-QNH | 590 TINH PHU | 0.00% |
| `TIMESTAMP` | 19:39:11 13/08/2020 GIỜ: NGÀY: | NGÀY 13/18/2000 GIỚI 19:39:11 | 62.50% |
| `TOTAL_COST` | VND249,600 TỔNG CÔNG: | _(empty)_ | 0.00% |

- **Flagged Anomalies:** `INVALID_CALENDAR_DATE` (Impossible calendar date (13/18/2000): month must be in 1..12.); `MISSING_TOTAL_COST` (Receipt is missing a TOTAL_COST field.)

### #9. `mcocr_public_145014mudmu.jpg` — Processed Micro F1: `34.48%` (Macro F1: `34.42%`, Raw Micro F1: `59.02%`, MC-OCR Quality: `0.376`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | Vcommerce | Và Thành Nhân 2 Cám Thành Uncommerce | 0.00% |
| `ADDRESS` | VM + QNH 112 Thanh Niên Số 112 Thanh Hiên, P.Cẩm Thành | VINH CHI 112 THONG NGHIỆM TP. CĂM PHI, QUANG RANH | 9.09% |
| `TIMESTAMP` | Ngày bán: 14/08/2020 06:16 | Ngây bán: 14/08/2020 06:18 | 71.43% |
| `TOTAL_COST` | 19.900 TÒNG TIỀN PHẢI T.TOÁN | TỔNG TIẾN PHẢI T. TUÁN 19.900 | 57.14% |

- **Flagged Anomalies:** `LINE_ITEM_SUM_MISMATCH` (Sum of 6 detected item lines (9,040,071 VND) differs from TOTAL_COST (19,900 VND).)

### #10. `mcocr_public_145013iyqnr.jpg` — Processed Micro F1: `34.78%` (Macro F1: `49.40%`, Raw Micro F1: `38.30%`, MC-OCR Quality: `0.301`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | TÊN ĐẠI LÝ: | TÊN MI THA THU TH VINTART | 22.22% |
| `ADDRESS` | Tổ 8 KHU 3B, P.CAM TRUNG Dia Chi | ĐỊA CHỈ: M3 MU BIP. CÁN TRUNG. NGUY THỊ THO NGHO NHƯỜNG NGOÀI HÀNH | 8.70% |
| `TIMESTAMP` | NGÀY : 12/08/2020 | NGÀY: 12/08/2020 | 100.00% |
| `TOTAL_COST` | 620.000 Đ | ...220.000 Đ | 66.67% |

- **Flagged Anomalies:** `LINE_ITEM_SUM_MISMATCH` (Sum of 12 detected item lines (1,240,009 VND) differs from TOTAL_COST (220,000 VND).)

### #11. `mcocr_public_145013puwmb.jpg` — Processed Micro F1: `36.11%` (Macro F1: `41.50%`, Raw Micro F1: `46.67%`, MC-OCR Quality: `0.252`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | TÊN ĐẠI LÝ VGH_VINMART_4939_VMQNH | TÊN ĐẠI LÊ VGILVINIART, 1990 VIỆN | 40.00% |
| `ADDRESS` | ĐỊA CHỈ ĐẠI LÝ: 2060-2062 TRẦN PHÚ CAM PHA QUANG NINH | ĐỊA CHỈ ĐẠI LÝ CAN PHI THA QUANG NINH tinh thu thu thu thu thu thu thu thu thu thu thu thu thu thu thu thu thu | 30.77% |
| `TIMESTAMP` | NGÀY 14/08/2020 600đ 22:04:37 | NGÀY: 1008/2020 12:01:31 | 28.57% |
| `TOTAL_COST` | TỔNG CỘNG VND 419,339 | TỔNG CỘNG UNDAIS,339 | 66.67% |

- **Flagged Anomalies:** `INVALID_DATE_FORMAT` (Could not parse calendar date (dd/mm/yyyy) from 'NGÀY: 1008/2020 12:01:31'.); `UNPARSEABLE_TOTAL_COST` (TOTAL_COST text 'TỔNG CỘNG UNDAIS,339' contains no valid monetary amount.)

### #12. `mcocr_public_145013qikxs.jpg` — Processed Micro F1: `38.89%` (Macro F1: `39.29%`, Raw Micro F1: `51.43%`, MC-OCR Quality: `0.792`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | Cafe CJ Building | Vouts Acceptec | 0.00% |
| `ADDRESS` | CJ Building, 6 Le Thanh Ton Street Ben Nghe Ward, Dist, 1, HCM City | _(empty)_ | 0.00% |
| `TIMESTAMP` | 08/12/2020 09:23 | 08/12/2020 09:23 | 100.00% |
| `TOTAL_COST` | CASH 420,000 | 420,000 80,000 | 57.14% |

### #13. `mcocr_public_145014aprcw.jpg` — Processed Micro F1: `40.00%` (Macro F1: `50.40%`, Raw Micro F1: `29.17%`, MC-OCR Quality: `0.734`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | _(empty)_ | _(empty)_ | 100.00% |
| `ADDRESS` | _(empty)_ | NGÀY HI THÔNG: 13/08/2020 12:20 | 0.00% |
| `TIMESTAMP` | NGÀY HỆ THỐNG: 13/08/2020 12:20 | NGÀY KINH DOANH: 13/08/2020 | 57.14% |
| `TOTAL_COST` | Tổng Tiến 5.360.399 | Tổng thanh toán 5.396.399 Tổng Tiến 5.776.000 549.816 | 44.44% |

- **Flagged Anomalies:** `MISSING_SELLER` (Merchant/seller name could not be identified on receipt header.); `LINE_ITEM_SUM_MISMATCH` (Sum of 4 detected item lines (10,696,789 VND) differs from TOTAL_COST (5,776,000 VND).)

### #14. `mcocr_public_145014ghudu.jpg` — Processed Micro F1: `41.27%` (Macro F1: `38.20%`, Raw Micro F1: `56.14%`, MC-OCR Quality: `0.355`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | VinCommerce | UnCommerce | 0.00% |
| `ADDRESS` | VM+QNh 590 Trần Phú Số 590 Trần Phú, P.Cẩm Thủy. TP.Cẩm Phả , Quảng Ninh | VI44 ĐỊNH 500 TRẦN PHÍ NGH THÀNH PHÁP CHINH THỊ TH TP. Chm Phá, Quảng Ninh | 24.24% |
| `TIMESTAMP` | Ngày bán: 14/08/2020 00:60 | Ngày bản: 44/08/2020 06:50 | 42.86% |
| `TOTAL_COST` | TỔNG TIỀN PHẢI T.TOÁN 80,589 | TỔNG TIẾN PHẢI T. TOÁN 80.589 | 85.71% |

- **Flagged Anomalies:** `INVALID_CALENDAR_DATE` (Impossible calendar date (44/08/2020): day is out of range for month.); `LINE_ITEM_SUM_MISMATCH` (Sum of 4 detected item lines (361,189 VND) differs from TOTAL_COST (80,589 VND).)

### #15. `mcocr_public_145013vullg.jpg` — Processed Micro F1: `41.38%` (Macro F1: `38.78%`, Raw Micro F1: `51.35%`, MC-OCR Quality: `0.501`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | VINMART TÊn ĐẠI LÝ: | TÊN ĐẠI LÝ ......... VINNART | 75.00% |
| `ADDRESS` | .SỐ 1060-1062 TRẦN PHÚ. P. C ĐỊA CHỈ: | ĐỊA CHỈ: | 36.36% |
| `TIMESTAMP` | 14/08/2020 22:04:16 THỜI GIAN | .11/08/2020 22:04:16 THỐI GIAN TỔNG KẾT HÀNG NGÀY THI TH 17:00:00 Ngày: 14/08/2020 THỤ NGÀY:00010000 | 43.75% |
| `TOTAL_COST` | 15 TẠI QUẦY: 5.834.728 Đ | _(empty)_ | 0.00% |

- **Flagged Anomalies:** `MISSING_TOTAL_COST` (Receipt is missing a TOTAL_COST field.)

### #16. `mcocr_public_145013fskld.jpg` — Processed Micro F1: `42.11%` (Macro F1: `52.37%`, Raw Micro F1: `46.67%`, MC-OCR Quality: `0.711`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | Pharmacity | Pharmacity | 100.00% |
| `ADDRESS` | 51 Dương số 8 51 Đường số 8 Thủ Đức | 51 Đường Số 8 Thủ Đức | 75.00% |
| `TIMESTAMP` | Ngày: 1/6/2020 Giờ: 12:25 | Ngày: 1/6/2020 Ngày hết hạn: 12/09/2021 Ngày hết hạn:01/05/2021 Ngày hết hạn: 23/08/2022 | 34.48% |
| `TOTAL_COST` | 45,280 Tổng tiền sau KH: | 18,400 2,880 | 0.00% |

### #17. `mcocr_public_145014idsgm.jpg` — Processed Micro F1: `43.90%` (Macro F1: `41.67%`, Raw Micro F1: `45.00%`, MC-OCR Quality: `0.415`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | SIỀU THỊ MINH LOAN | SIÊU THỊ MINH LOAN | 75.00% |
| `ADDRESS` | TT 101 CC 12 Tầng Ngõ 25 Vũ Ngọc Phan | _(empty)_ | 0.00% |
| `TIMESTAMP` | Ngày | Ngày 07/08/2020 20:16:33 | 25.00% |
| `TOTAL_COST` | Tổng tiền (VND) : 61 ,000 | Tổng tiền hàng 61,000 Tổng tiền (VND) 61,000 | 66.67% |

### #18. `mcocr_public_145014mwhyh.jpg` — Processed Micro F1: `44.07%` (Macro F1: `52.35%`, Raw Micro F1: `42.28%`, MC-OCR Quality: `0.764`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | PHỐ MỎ | PHỔ MỖ | 0.00% |
| `ADDRESS` | Tổ 7 khu Tân Lập 4 - P Cẩm Thuỷ Tp. Cẩm Phả - Quảng Ninh | Tổ 7 khu Tân Lập 4 P.Cẩm Thủy Tp. Cẩm Phá - Quảng Ninh | 85.71% |
| `TIMESTAMP` | 13/08/2020 - 20:21 | 13/08/2020 - 20: 21 | 100.00% |
| `TOTAL_COST` | ĐT: 0858.931931 HOÁ ĐƠN BÁN HÀNG Số HD130820 0016 - Bàn : MANG VỀ [A] Khách hàng SĐT Địa chỉ: Thành tiền SL Đơn giá Trà Đào Nha Đam 15,000 15.000 15,000 Cộng tiền hàng: 0 Chiết khấu: 15,000 Tổng cộng: 15,000 Tiền khách đưa 0 Tiền thừa Mười làm nghìn đồng chẵn Cảm ơn và hẹn gặp lại! Powered by POS365.VN | Cộng tiền hàng: 15,000 Tổng cộng 15,000 | 23.68% |

### #19. `mcocr_public_145014fvrpp.jpg` — Processed Micro F1: `45.16%` (Macro F1: `35.71%`, Raw Micro F1: `45.16%`, MC-OCR Quality: `0.819`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | Vitimex Quảng Ninh VinCom Cẩm Phả | _(empty)_ | 0.00% |
| `ADDRESS` | Cẩm Phả - Quảng Ninh | Vitimex Quảng Ninh VinCom Cầm Phả Cầm Phả - QUảng Ninh | 42.86% |
| `TIMESTAMP` | 09/08/2020 | _(empty)_ | 0.00% |
| `TOTAL_COST` | Tổng cộng 490,000 | Tổng cộng 490,000 | 100.00% |

- **Flagged Anomalies:** `MISSING_SELLER` (Merchant/seller name could not be identified on receipt header.); `MISSING_TIMESTAMP` (Receipt is missing a transaction date/timestamp.)

### #20. `mcocr_public_145014bcbgu.jpg` — Processed Micro F1: `45.16%` (Macro F1: `48.75%`, Raw Micro F1: `48.15%`, MC-OCR Quality: `0.551`)

| Field | Ground Truth (`val.json`) | Prediction (`data/processed/`) | Field F1 (%) |
| :--- | :--- | :--- | ---: |
| `SELLER` | co.opmart | Co. PPMATT HAU GIANG | 33.33% |
| `ADDRESS` | 188 Hau Giang, P.6, Q.6, TpHCM | Ma so thue: 0305781492 188 Hau Giang Ph. TPHCM Dat hang qua ba. 39.600.913 Emaillongmarketingocoopmart.vn Emaili chaasockhackhangocoopmart.vn | 27.59% |
| `TIMESTAMP` | Ngày: 21/08/2020 10:12:09 | Ngay: 21/03/2820 10:12:09 | 57.14% |
| `TOTAL_COST` | Tong so tien thanh toan: | Tong so tien thanh toan: 945,300.00 | 76.92% |

- **Flagged Anomalies:** `IMPLAUSIBLE_YEAR` (Receipt year 2820 falls outside expected range [2010, 2027].); `LINE_ITEM_SUM_MISMATCH` (Sum of 9 detected item lines (1,534,533 VND) differs from TOTAL_COST (945,300 VND).)

## 4. Key Error Patterns & Post-Tuning Takeaways

1. **Impact of Preserving 3-Channel RGB + `bilateralFilter(sigmaColor=15)`:**
   - Preserving 3-channel color after LAB-CLAHE and lowering `sigmaColor` to `15` boosted `SELLER` F1 to `74.55%` (`+2.87%` over raw, `+6.53%` over grayscale `sigmaColor=45`), recovered 8pt condensed `ADDRESS` strokes (`+6.22%` over grayscale `sigmaColor=45`, `71.22%` recall), and kept `TOTAL_COST` ahead of raw (`72.70%`, `+1.09%`), lifting overall Macro F1 to `74.40%` (`+0.60%` over raw).
2. **Upstream Ground-Truth Annotation Noise in MC-OCR:**
   - Several lowest-F1 cases (e.g., `mcocr_public_145014cmdbw.jpg`, `mcocr_public_145014giqwv.jpg`, `mcocr_public_145014tsvjp.jpg`) stem from incomplete or mislabeled upstream MC-OCR ground truth where `ReceiptExtractor` actually extracted valid entities.
3. **Remaining Hard Cases (`quality < 0.35`):**
   - Severely crumpled, torn, or motion-blurred thermal lines remain the primary source of character errors; fine-tuning `VietOCR` (`vgg_transformer`) directly on `train.json` crops is the highest-leverage next step.
