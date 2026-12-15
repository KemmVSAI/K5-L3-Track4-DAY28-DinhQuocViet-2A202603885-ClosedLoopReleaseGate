"""ST1 (+5 điểm) · Khoảng tin cậy Bootstrap theo cụm cảnh so với tính theo lượt (frame/episode-level).

Khi một đoạn phố 10 giây sinh ra nhiều cửa sổ/lượt đánh giá liên tiếp, các lượt trong cùng một cảnh
KHÔNG độc lập — giả định độc lập của công thức nhị thức làm khoảng tin cậy hẹp giả tạo.
Script này nhóm 60 kịch bản thành 15 cụm cảnh (mỗi cụm 4 lượt tương quan), chạy lại các lượt đó
trên trình mô phỏng, rồi so sánh độ rộng khoảng tin cậy 95 % giữa:
    - Episode bootstrap / Wilson (giả định 60 lượt độc lập);
    - Scene-cluster bootstrap (lấy mẫu lại có hoàn lại theo CẢ CỤM — tái dùng `scene_cluster_bootstrap_ci` của CP4).

Chạy:  python stretch/cluster_bootstrap.py   (từ thư mục gốc lab)
"""
from __future__ import annotations

import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np

from lib.io import load_pack
from starter import diagnosis


def collect_episode_successes(pack_path: Path, config: str = "v2_patched") -> tuple[np.ndarray, np.ndarray, str]:
    """Chạy 60 kịch bản ghép cặp của gói dữ liệu, trả (success, cluster_id, mô tả cấu hình).

    config = "v2_patched"  : PercMLP_plus + det-v2 đã vá (ứng viên đạt PROMOTE — success gần bão hoà)
    config = "v1"          : SafeRule + det-v1 (bản đang chạy — success 0,85, lỗi nằm theo cụm night_rain)
    """
    from lib import sim

    pack = load_pack(pack_path)
    S = pack.scenarios
    sc_list = [
        {
            "v_init": float(S["v_init"][i]),
            "t_cut": float(S["t_cut"][i]),
            "gap_cut": float(S["gap_cut"][i]),
            "v_lead": float(S["v_lead"][i]),
            "gap_rear": float(S["gap_rear"][i]),
        }
        for i in range(len(S["v_init"]))
    ]
    if config == "v2_patched":
        planner = "PercMLP_plus"
        delay, missed = S["v2_patched_delay"], S["v2_patched_missed"]
        label = "PercMLP_plus + det-v2 (v2_patched)"
    elif config == "v1":
        planner = "SafeRule"
        delay, missed = S["v1_delay"], S["v1_missed"]
        label = "SafeRule + det-v1 (bản v1 đang chạy)"
    else:
        raise ValueError(f"Không biết cấu hình {config}")
    success = np.array(
        [
            sim.run_episode(
                planner,
                sc_list[i],
                det_detect_delay_s=float(delay[i]),
                det_missed=bool(missed[i]),
            )["success"]
            for i in range(len(sc_list))
        ],
        dtype=float,
    )
    return success, np.asarray(S["cluster_id"]).astype(int), label


def naive_wilson(ep_success: np.ndarray) -> tuple[float, float]:
    lo, hi = diagnosis.wilson_interval(int(np.sum(ep_success)), len(ep_success))
    return float(lo), float(hi)


def episode_bootstrap_ci(ep_success: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap theo TỪNG LƯỢT (giả định độc lập) — đối chiếu với Wilson."""
    rng = np.random.default_rng(seed)
    n = len(ep_success)
    rates = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rates[b] = float(np.mean(ep_success[idx]))
    lo_q, hi_q = 100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)
    return float(np.percentile(rates, lo_q)), float(np.percentile(rates, hi_q))


def report_config(success: np.ndarray, cluster_ids: np.ndarray, config: str) -> None:
    n = len(success)
    n_clusters = len(np.unique(cluster_ids))
    rate = float(np.mean(success))

    print(f"Cấu hình: {config}")
    print(f"Số lượt: {n} · Số cụm cảnh: {n_clusters} (mỗi cụm {n // n_clusters} lượt tương quan)")
    print(f"Tỷ lệ thành công điểm (point estimate): {rate:.4f} ({int(np.sum(success))}/{n})")
    print()

    lo_w, hi_w = naive_wilson(success)
    print("[1] Wilson 95 % (giả định 60 lượt độc lập):")
    print(f"    [{lo_w:.4f}, {hi_w:.4f}]  ·  độ rộng = {hi_w - lo_w:.4f}")
    print()

    lo_e, hi_e = episode_bootstrap_ci(success)
    print("[2] Episode bootstrap 95 % (resample từng lượt, vẫn giả định độc lập):")
    print(f"    [{lo_e:.4f}, {hi_e:.4f}]  ·  độ rộng = {hi_e - lo_e:.4f}")
    print()

    lo_c, hi_c = diagnosis.scene_cluster_bootstrap_ci(success, cluster_ids, n_boot=2000, seed=0)
    print("[3] Scene-cluster bootstrap 95 % (resample theo CẢ CỤM — đúng phương pháp):")
    print(f"    [{lo_c:.4f}, {hi_c:.4f}]  ·  độ rộng = {hi_c - lo_c:.4f}")
    print()

    e_width = hi_e - lo_e
    c_width = hi_c - lo_c
    print("== Kết luận cho cấu hình này ==")
    if c_width > e_width + 1e-9:
        print(f"Khoảng theo cụm cảnh RỘNG hơn khoảng theo lượt {c_width / e_width:.2f} lần.")
        print("Lấy mẫu lại theo cụm phản ánh đúng tương quan giữa các lượt trong cùng một cảnh")
        print("(ví dụ lỗi dồn vào các cụm đêm mưa), tránh CI hẹp giả tạo trên Phiếu phát hành.")
    elif abs(c_width - e_width) <= 1e-9:
        print("Hai khoảng bằng nhau trên dữ liệu này — trường hợp biên, ví dụ toàn cụm cùng đạt/trượt")
        print("tuyến tính với thành công lượt (phương sai giữa cụm không thêm thông tin mới).")
    else:
        print(f"Khoảng theo cụm ({c_width:.4f}) HẸP hơn khoảng theo lượt ({e_width:.4f}) trên dữ liệu này;")
        print("giải thích trung thực: khi thành công gần bão hoà (rất ít lượt lỗi), các cụm hầu như")
        print("tất định nên resample theo cụm cho phân vị ổn định, còn khoảng Wilson lý thuyết rộng hơn")
        print("vì bảo thủ ở biên p → 1. Kết luận an toàn vẫn phải lấy cận dưới THẤP NHẤT trong các phương pháp.")
    print()


def main() -> None:
    data_dir = LAB / "data" / "my_data"
    if not (data_dir / "meta.json").is_file():
        print("Chưa có data/my_data: chạy 'python run.py gen-data' trước.")
        return

    for config in ("v2_patched", "v1"):
        success, cluster_ids, label = collect_episode_successes(data_dir, config)
        report_config(success, cluster_ids, label)


if __name__ == "__main__":
    main()
